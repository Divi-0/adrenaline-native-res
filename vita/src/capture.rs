//! The capture thread: reads the event ring the nativeres.prx PSP plugin
//! writes (`nativeres_core::event_ring`), passes each event to the core's
//! `Capture`, logs one line of statistics per frame (`log`), and records
//! frames for the display thread (`frames`) while the renderer is on.
//!
//! It also keeps the PSP plugin's VRAM copy requests up to date
//! (`nativeres_core::vram_requests`) and records frame dumps for the PC
//! replay on request (`dump_file`).
//!
//! If the plugin isn't loaded the ring never gets its magic value and the
//! thread just sleeps.

use core::ffi::c_void;
use core::fmt::Write;
use core::ptr::{addr_of, addr_of_mut, read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, Ordering};

use nativeres_core::block_cache::{BlockCache, BlockSource, BlockStore, KeepClocks, BLOCK_SIZE, BLOCK_WORDS, CAPTURE_BLOCKS};
use nativeres_core::capture::{Capture, Event};
use nativeres_core::debug_hooks;
use nativeres_core::draw_stream;
use nativeres_core::event_ring::{self, Next, RawEvent, Ring, RingHeader, RingReader, RingSource};
use nativeres_core::frame::{Frame, FrameVertex};
use nativeres_core::memory::{RAM_END, RAM_START};
use nativeres_core::psp_link::{copy_method, SpanTable, VramRequestTable, VRAM_REQUESTS_ADDRESS};
use nativeres_core::early_frame::EarlyBoard;
use nativeres_core::frame_builder::DirectLists;
use nativeres_core::index_memo::IndexMemo;
use nativeres_core::list_memo::ListMemo;
use nativeres_core::vertex_cache::VertexCache;
use nativeres_core::report::{self, TextBuffer};
use nativeres_core::stats::FrameStats;
use nativeres_core::texture_cache::VramState;
use nativeres_core::texture;
use nativeres_core::vram_requests::{Plan, SpanRequests, VramRange, VramRequests, MAX_RANGES, MAX_SPANS, NARROW_SOON, VRAM_SIZE, VRAM_START};

use crate::dump::DumpRecorder;
use crate::{copy_thread, ext, frames, log, platform, recorder_thread, sys, SingleThreaded};

/// How often the ring is checked while a game with the plugin runs.
const POLL_INTERVAL_US: u32 = 1000;
/// How often we look for the plugin when it isn't running.
const IDLE_INTERVAL_US: u32 = 200 * 1000;
const PRIORITY: i32 = 0x70;
/// The core keeps its big state in statics, but per-frame statistics
/// (~1 KiB) are copied around on the stack.
const STACK_SIZE: u32 = 0x10000;

/// Asks the plugin's copy thread for one GE probe
/// of that mode (psp/, probe_ge_on_request; `vram_probe` reads the
/// result).
pub fn request_ge_probe(mode: u32) {
    let table = vram_table();
    // Safe: the table is mapped PSP memory the plugin also uses.
    unsafe {
        write_volatile(addr_of_mut!((*table).ge_probe_result), 0);
        write_volatile(addr_of_mut!((*table).ge_probe_request), mode);
        crate::adrenaline::writeback(table as *mut c_void, core::mem::size_of::<VramRequestTable>() as u32);
    }
}

/// The plugin's copy-method probe: bytes, microseconds
/// per method (`probe_us[method - 1]`, core psp_link), which copied
/// correctly (bits), the method chosen, the DMA lookup that found a function.
pub fn vram_probe(out: *mut u32) {
    let table = vram_table();
    // Safe: the table is mapped PSP memory; the caller passes 17 words.
    unsafe {
        *out = read_volatile(addr_of!((*table).probe_bytes));
        for method in 0..8 {
            *out.add(1 + method) = read_volatile(addr_of!((*table).probe_us[method]));
        }
        *out.add(9) = read_volatile(addr_of!((*table).probe_ok));
        *out.add(10) = read_volatile(addr_of!((*table).probe_chosen));
        *out.add(11) = read_volatile(addr_of!((*table).probe_dma_lookup));
        *out.add(12) = read_volatile(addr_of!((*table).ge_probe_request));
        *out.add(13) = read_volatile(addr_of!((*table).ge_probe_result)) as u32;
        *out.add(14) = read_volatile(addr_of!((*table).ge_probe_qid)) as u32;
        *out.add(15) = read_volatile(addr_of!((*table).ge_probe_state)) as u32;
        *out.add(16) = read_volatile(addr_of!((*table).ge_probe_polls));
    }
}

/// The capture's per-game choices (core `game_quirks`), once a game's title
/// ID (from our PSP plugin) is known or changes: VRAM vertices drawn from the
/// plugin's copy (`raw_arena::VRAM_DIRECT`) unless the game is excluded, raw
/// draws looked through for triangles next to the camera
/// (`near_cut::RAW_DRAWS`) in the games that need it, 565 screen targets
/// (`targets::NARROW_TARGETS`), lists called again taken from their first
/// call (`list_memo::WANTED`), the game's palette pool (`GAME_POOL`), 8-bit
/// blends as the GE's in every frame (`draw::BLEND_8888`), the GE's corner
/// positions (`ge_math::GE_POSITIONS`), the texel cut's mean (`ge_grid::TEXEL_SHIFT`),
/// the GE's bilinear filter (`ge_grid::GE_TEXTURES`). A debug `vramdirect`,
/// `nearcut 2`, `target565`, `screencdram`, `blend8888`, `gepositions`,
/// `texelshift` or `getextures` holds until the next game.
fn apply_game_quirks(title_words: [u32; 2]) {
    let Some(title) = event_ring::unpack_title_id(title_words) else {
        return;
    };
    nativeres_core::raw_arena::VRAM_DIRECT.store(nativeres_core::game_quirks::vram_direct(&title), Ordering::Relaxed);
    nativeres_core::near_cut::RAW_DRAWS.store(nativeres_core::game_quirks::near_cut(&title), Ordering::Relaxed);
    crate::targets::NARROW_TARGETS.store(nativeres_core::game_quirks::narrow_targets(&title), Ordering::Relaxed);
    crate::targets::SCREEN_CDRAM.store(nativeres_core::game_quirks::screen_in_cdram(&title), Ordering::Relaxed);
    nativeres_core::list_memo::WANTED.store(nativeres_core::game_quirks::repeated_lists(&title), Ordering::Relaxed);
    crate::draw::BLEND_8888.store(if nativeres_core::game_quirks::exact_blends(&title) { 2 } else { 1 }, Ordering::Relaxed);
    let ge_positions = nativeres_core::game_quirks::ge_positions(&title);
    let positions = nativeres_core::ge_math::positions::GRID | nativeres_core::ge_math::positions::SAMPLE_LINES;
    nativeres_core::ge_math::GE_POSITIONS.store(if ge_positions { positions } else { 0 }, Ordering::Relaxed);
    nativeres_core::ge_grid::TEXEL_SHIFT.store(nativeres_core::game_quirks::texel_shift(&title), Ordering::Relaxed);
    nativeres_core::ge_grid::GE_TEXTURES.store(nativeres_core::game_quirks::ge_textures(&title), Ordering::Relaxed);
    let pool = nativeres_core::game_quirks::palette_pool(&title).unwrap_or_default();
    GAME_POOL[0].store(pool.offset, Ordering::Relaxed);
    GAME_POOL[1].store(pool.size, Ordering::Relaxed);
}

/// The capture's memo of lists called again in a frame (core `list_memo`,
/// behind the vertex cache's tables: `LIST_MEMO_OFFSET`), used only in the
/// games that want it. Without those tables there is none, and every list is
/// walked: nothing is drawn raw then either.
fn make_list_memo(capture: &mut Capture) {
    let wanted = nativeres_core::list_memo::WANTED.load(Ordering::Relaxed);
    if wanted == capture.has_list_memo() {
        return;
    }
    if !wanted {
        capture.set_list_memo(None);
        return;
    }
    let place = LIST_MEMO_PLACE.load(Ordering::Relaxed);
    if place.is_null() {
        return;
    }
    // Safe: in a block that is never freed; the only reference to it was the
    // capture's, given back above. `init_zeroed` writes all that is read
    // before it is written.
    capture.set_list_memo(Some(unsafe {
        ListMemo::init_zeroed(place);
        &mut *place
    }));
    log::append(b"list memo ready\n");
}

fn vram_table() -> *mut VramRequestTable {
    sys::psp_to_vita(VRAM_REQUESTS_ADDRESS) as *mut VramRequestTable
}

/// A frame is published, its VRAM plan not yet (the bookkeeping after the
/// publish): the display's lookups may come first, and a VRAM texture new to
/// the table then counted as copied, as no request was on its way.
static PLAN_COMING: AtomicBool = AtomicBool::new(false);

/// The VRAM copy state for the display thread's texture cache.
pub fn vram_state() -> VramState {
    let table = vram_table();
    // Before the generation: once it is off, that is the plan's.
    let coming = PLAN_COMING.load(Ordering::Acquire);
    // Safe: the table is mapped PSP memory the plugin also uses; all
    // accesses are volatile.
    unsafe {
        VramState {
            generation: read_volatile(addr_of!((*table).generation)).wrapping_add(coming as u32),
            copied_generation: read_volatile(addr_of!((*table).copied_generation)),
            changes: read_volatile(addr_of!((*table).changes)),
        }
    }
}

/// Time the capture's block copies for the log:
/// the two clock reads per copy cost ~180 us per frame in FF1's menu.
pub static COPY_TIMING: AtomicI32 = AtomicI32::new(0);
/// The frame number of the last frame the capture completed. Texture data
/// copied after it was set may already be newer than what that frame drew.
pub static CAPTURED_FRAME_NUMBER: AtomicU32 = AtomicU32::new(0);
/// Frames the capture has seen end in this session, recorded or not (a
/// recorded frame's `frame_number` is the count before it ended). Equal to
/// `frame_number + 1` of a frame while the game hasn't shown another since.
pub static COMPLETED_FRAME_COUNT: AtomicU32 = AtomicU32::new(0);
/// `COMPLETED_FRAME_COUNT` without the flips since that showed the same
/// picture again (core `frame_gate::RepeatedFlips`): `frame_number + 1` of
/// the frame on the PSP's screen.
pub static PICTURE_FRAME_COUNT: AtomicU32 = AtomicU32::new(0);
/// How many flips showed the picture before again and were left out.
pub static REPEATED_FLIPS: AtomicU32 = AtomicU32::new(0);

/// Whether textured 3D draws are left to the
/// GPU's transform (`Capture::set_gpu_transform`; on by default). Only
/// used once the display side has its program for it
/// (`GPU_TRANSFORM_READY`).
pub static GPU_TRANSFORM_WANTED: AtomicU32 = AtomicU32::new(1);

/// Whether the capture's block cache copies PSP
/// memory a line (256 bytes) at a time as it is read (1, default) or whole
/// 1 KiB blocks (0, as before 2026-11-05; for comparing).
pub static COPY_LINES: AtomicU32 = AtomicU32::new(1);

/// The blocks the walk reads from the plugin's VRAM copy (sub-lists, index
/// buffers) stay in the capture's block store from one event and frame to
/// the next while the plugin's change stamps show no write to them (core
/// block_cache `BlockSource::kept_unchanged`): 1 (default); 0 = every
/// event reads every block again, as before; 2 = check mode, each kept
/// block found unchanged is also read again and compared (capture log
/// `keep=hits/stale/differed`; only in builds with measuring hooks). Debug
/// `walkkeep`. MHF's quest: walk -1.1 ms, game flip -> publish -0.9 ms.
/// Read and set through `walk_keep` / `set_walk_keep`:
/// stored as the mode with its lowest bit flipped, so the default is a zero
/// (in .bss: main memory is short, and a word more in .data cost a page).
static KEEP_WALK_BLOCKS: AtomicU32 = AtomicU32::new(0);

/// The `KEEP_WALK_BLOCKS` mode: 0 off, 1 on (default), 2 check mode.
pub fn walk_keep() -> u32 {
    KEEP_WALK_BLOCKS.load(Ordering::Relaxed) ^ 1
}

pub fn set_walk_keep(mode: u32) {
    KEEP_WALK_BLOCKS.store(mode ^ 1, Ordering::Relaxed);
}

/// Frame ends in a row with the plugin's copy hold active: the plugin
/// stamps every write of changed bytes only while it is, so blocks are kept
/// only from the second such frame end on (until then it may not have read
/// the table yet, and wrote unstamped). A frame end without it also starts
/// a new copy epoch, which drops every kept block.
static HOLD_STEADY_FRAMES: AtomicU32 = AtomicU32::new(0);
const HOLD_STEADY_MIN: u32 = 2;

/// The plugin's `BlockStability::clock` and `stamps`, back to back as in its
/// record, copied at a cache's first kept-block check (`taken`); `clock` is
/// then loaded once more after the copy (see `kept_unchanged`).
#[repr(C, align(16))]
struct WalkStamps {
    clock: u16,
    stamps: [u16; nativeres_core::psp_copy::STABILITY_BLOCKS],
    taken: bool,
    /// Kept blocks since the last log line: found unchanged, read again,
    /// and (check mode) found different from the copy all the same.
    kept_hits: u32,
    kept_stale: u32,
    kept_differed: u32,
    /// Check mode: the first differing block of a log line (`kept_checked`).
    diff: [u32; 9],
}

/// In the capture's phycont block (`CaptureBox::allocate`; null before);
/// capture thread only (`VitaBlocks`).
static WALK_STAMPS: AtomicPtr<WalkStamps> = AtomicPtr::new(core::ptr::null_mut());

/// The walk's stamp snapshot, if the capture's block is made.
fn walk_stamps() -> Option<&'static mut WalkStamps> {
    // Safe: set once by `CaptureBox::allocate` to a zeroed `WalkStamps` of
    // its block (zeroed is valid: nothing taken), used by the capture
    // thread alone, one reference at a time (`VitaBlocks`' methods).
    unsafe { WALK_STAMPS.load(Ordering::Relaxed).as_mut() }
}

/// Whether the recorder thread copies the draws'
/// vertex memory itself (`DrawStream::set_reader`), instead of the capture
/// thread. Only with the recorder thread. Off by default since 2026-11-07:
/// a recorder thread behind the game copied vertices the game had already
/// overwritten (MTX's title menu: torn riders, garbage over the menu).
pub static DEFERRED_COPY_WANTED: AtomicU32 = AtomicU32::new(0);

/// Whether the vertex cache finds runs by their mini
/// hash (`nativeres_core::vertex_cache::QUICK_HITS`).
pub fn set_quick_hits(on: u32) {
    nativeres_core::vertex_cache::QUICK_HITS.store(on != 0, Ordering::Relaxed);
}

/// Whether cached textures get a few-word check at
/// their first use in a frame (`nativeres_core::texture_cache::QUICK_CHECKS`).
pub fn set_quick_checks(on: u32) {
    nativeres_core::texture_cache::QUICK_CHECKS.store(on != 0, Ordering::Relaxed);
}

/// How far the copier thread may fall behind
/// before the capture thread copies the oldest jobs itself
/// (`nativeres_core::draw_stream::COPIER_LAG_JOBS`; at least 2).
pub fn set_copier_lag(jobs: u32) {
    let jobs = jobs.clamp(2, nativeres_core::draw_stream::MAX_JOBS as u32);
    nativeres_core::draw_stream::COPIER_LAG_JOBS.store(jobs, Ordering::Relaxed);
}

/// Note every copied range and check at each frame's
/// end whether the game rewrote it (`nativeres_core::copy_watch`; log
/// `rewritten=`). Off by default. The watch's table (96 KiB) is made the
/// first time it is switched on and kept (since 2026-11-24, to leave room for
/// the depth-writing programs); false if there is no memory for it.
pub fn set_copy_watch(on: u32) -> bool {
    use nativeres_core::copy_watch;
    if on != 0 && !copy_watch::has_table() {
        // Safe: plain system calls; the block is never freed (set_table).
        unsafe {
            let block = sys::alloc_block(
                b"NativeResCopyWatch\0".as_ptr(),
                sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW,
                copy_watch::TABLE_BYTES as u32,
                core::ptr::null_mut(),
            );
            if block < 0 {
                return false;
            }
            let mut base: *mut c_void = core::ptr::null_mut();
            sys::sceKernelGetMemBlockBase(block, &mut base);
            copy_watch::set_table(base as *mut u8);
        }
    }
    copy_watch::ON.store(on != 0, Ordering::Relaxed);
    true
}

/// The running game's title ID as the PSP plugin read it from the disc
/// (`RingHeader::title_id`, `event_ring::unpack_title_id`; 0 if none):
/// Adrenaline's own stays empty for games started by title ID.
pub static GAME_TITLE: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];

/// Main memory the copy watch's table takes once switched on (memcheck).
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_optin_copy_watch: u32 = sys::pages(nativeres_core::copy_watch::TABLE_BYTES);

/// Debug `readwatch`: at the end of every event (the game still held at its
/// GE sync) the lines the walk read through the block cache are read again
/// and compared (`BlockCache::changed_lines`); log `readwatch=changed/
/// checked@first`. Off by default (it reads everything twice).
pub static READ_WATCH: AtomicBool = AtomicBool::new(false);
static READ_CHANGED: AtomicU32 = AtomicU32::new(0);
static READ_CHECKED: AtomicU32 = AtomicU32::new(0);
static READ_FIRST: AtomicU32 = AtomicU32::new(0);

/// Debug `rawhash`: `Frame::raw_draw_hash` of every recorded frame when it
/// is complete (log `rawhash=<frame>:<hash>`) and of every frame the
/// display draws (`note_drawn_hash`; log `drawn=<frame>:<hash>,...`, those
/// drawn since the last line). The same PSP frame hashes the same in every
/// run of a deterministic scene; a one-frame glitch whose recorded hash is
/// off comes from the capture side, one whose drawn hash alone is off from
/// later on. Off by default (it reads the frame's raw data again).
pub static RAW_HASH: AtomicBool = AtomicBool::new(false);
static RECORDED_HASH: AtomicU64 = AtomicU64::new(0);
static RECORDED_HASH_FRAME: AtomicU32 = AtomicU32::new(0);
static RECORDED_PARTS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
const DRAWN_HASHES: usize = 8;
static DRAWN_HASHES_WRITTEN: AtomicU32 = AtomicU32::new(0);
static DRAWN_HASHES_LOGGED: AtomicU32 = AtomicU32::new(0);
static DRAWN_HASH_FRAMES: [AtomicU32; DRAWN_HASHES] = [const { AtomicU32::new(0) }; DRAWN_HASHES];
static DRAWN_HASH_VALUES: [AtomicU64; DRAWN_HASHES] = [const { AtomicU64::new(0) }; DRAWN_HASHES];

/// Debug `skinwatch`: `Frame::longest_skinned_edge` of every recorded
/// frame when it is complete (log `skinwatch=<edge px>@<draw>/<skinned
/// triangles>`): MHF's one-frame streaks are huge triangles of skinned
/// characters. Off by default (it transforms every skinned vertex on the
/// CPU). `dump-glitch` (debug plugin) uses the same measure.
pub static SKIN_WATCH: AtomicBool = AtomicBool::new(false);
static SKIN_EDGE: AtomicU32 = AtomicU32::new(0);
static SKIN_DRAW: AtomicU32 = AtomicU32::new(0);
static SKIN_TRIANGLES: AtomicU32 = AtomicU32::new(0);

/// Display thread, debug `rawhash`: `frame` is about to be drawn.
pub fn note_drawn_hash(frame: &Frame) {
    if !RAW_HASH.load(Ordering::Relaxed) {
        return;
    }
    let slot = DRAWN_HASHES_WRITTEN.load(Ordering::Relaxed) as usize % DRAWN_HASHES;
    DRAWN_HASH_FRAMES[slot].store(frame.frame_number, Ordering::Relaxed);
    DRAWN_HASH_VALUES[slot].store(frame.raw_draw_hash(), Ordering::Relaxed);
    DRAWN_HASHES_WRITTEN.fetch_add(1, Ordering::Release);
}

/// Debug `rawhash` with `gputime 1`: frames whose raw draw hash changed
/// while the GPU drew them (taken again after the GPU finished,
/// `check_drawn_hash`), checked frames, the last changed frame and which
/// parts changed (bits 0-3, `Frame::raw_draw_hash_parts`). Log
/// `afterdraw=`.
static AFTER_CHANGED: AtomicU32 = AtomicU32::new(0);
static AFTER_CHECKED: AtomicU32 = AtomicU32::new(0);
static AFTER_LAST: AtomicU32 = AtomicU32::new(0);
static AFTER_PARTS: AtomicU32 = AtomicU32::new(0);
static BEFORE_PARTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Display thread, debug `rawhash`: `frame`'s parts before its draws
/// (`note_drawn_hash` takes the whole hash; this keeps the parts for
/// `check_drawn_hash`).
pub fn note_parts_before_draw(frame: &Frame) {
    if !RAW_HASH.load(Ordering::Relaxed) {
        return;
    }
    for (slot, part) in BEFORE_PARTS.iter().zip(frame.raw_draw_hash_parts()) {
        slot.store(part, Ordering::Relaxed);
    }
    let (hash, covered) = frame.raw_psp_ram_hash(psp_ram());
    BEFORE_RAM.store(hash, Ordering::Relaxed);
    RAM_COVERED.store(covered, Ordering::Relaxed);
    let slot = frame.frame_number as usize % CAPTURED_RAM;
    let mut stale = false;
    if CAPTURED_RAM_FRAMES[slot].load(Ordering::Acquire) == frame.frame_number {
        STALE_CHECKED.fetch_add(1, Ordering::Relaxed);
        stale = CAPTURED_RAM_HASHES[slot].load(Ordering::Relaxed) != hash;
        STALE_FRAMES.fetch_add(stale as u32, Ordering::Relaxed);
    }
    LAST_STALE.store(stale, Ordering::Relaxed);
}

/// Debug `rawhash`: the drawn frames' texture inputs (`FrameLoop::input_hash`,
/// textures as bound with their colour tables) by frame number (log
/// `inputs=<frame>:<hash>/<own tables>,...`, those since the last line),
/// and frames where they changed while the GPU drew them (`gputime 1`; log
/// `afterdraw=... tex=<changed>`).
const INPUT_HASHES: usize = 8;
static INPUTS_WRITTEN: AtomicU32 = AtomicU32::new(0);
static INPUTS_LOGGED: AtomicU32 = AtomicU32::new(0);
static INPUT_FRAMES: [AtomicU32; INPUT_HASHES] = [const { AtomicU32::new(0) }; INPUT_HASHES];
static INPUT_VALUES: [AtomicU64; INPUT_HASHES] = [const { AtomicU64::new(0) }; INPUT_HASHES];
static INPUT_OWN: [AtomicU32; INPUT_HASHES] = [const { AtomicU32::new(0) }; INPUT_HASHES];
static INPUTS_CHANGED: AtomicU32 = AtomicU32::new(0);

/// Display thread, debug `rawhash`: frame `frame_number`'s texture inputs
/// before its draws.
pub fn note_inputs_before_draw(frame_number: u32, (hash, own): (u64, u32)) {
    if !RAW_HASH.load(Ordering::Relaxed) {
        return;
    }
    let slot = INPUTS_WRITTEN.load(Ordering::Relaxed) as usize % INPUT_HASHES;
    INPUT_FRAMES[slot].store(frame_number, Ordering::Relaxed);
    INPUT_VALUES[slot].store(hash, Ordering::Relaxed);
    INPUT_OWN[slot].store(own + 1000 * LAST_STALE.load(Ordering::Relaxed) as u32, Ordering::Relaxed);
    INPUTS_WRITTEN.fetch_add(1, Ordering::Release);
}

/// Display thread, debug `rawhash` with `gputime 1`: the texture inputs
/// after the GPU finished the frame noted last.
pub fn check_inputs_after_draw(hash: u64) {
    if !RAW_HASH.load(Ordering::Relaxed) {
        return;
    }
    let last = INPUTS_WRITTEN.load(Ordering::Relaxed).wrapping_sub(1) as usize % INPUT_HASHES;
    if INPUT_VALUES[last].load(Ordering::Relaxed) != hash {
        INPUTS_CHANGED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Debug `rawhash`: the zero-copy bytes' hash (`Frame::raw_psp_ram_hash`)
/// when the capture completed each frame, by frame number, and frames
/// whose bytes differed when the display began drawing them (log
/// `afterdraw=... stale=<frames>/<checked>`; per frame `inputs=...` own
/// tables + 1000 if stale).
const CAPTURED_RAM: usize = 16;
static CAPTURED_RAM_FRAMES: [AtomicU32; CAPTURED_RAM] = [const { AtomicU32::new(0) }; CAPTURED_RAM];
static CAPTURED_RAM_HASHES: [AtomicU64; CAPTURED_RAM] = [const { AtomicU64::new(0) }; CAPTURED_RAM];
static STALE_FRAMES: AtomicU32 = AtomicU32::new(0);
static STALE_CHECKED: AtomicU32 = AtomicU32::new(0);
static LAST_STALE: AtomicBool = AtomicBool::new(false);

/// Capture thread, debug `rawhash`: `frame` is complete.
fn note_captured_ram(frame: &Frame) {
    let slot = frame.frame_number as usize % CAPTURED_RAM;
    CAPTURED_RAM_HASHES[slot].store(frame.raw_psp_ram_hash(psp_ram()).0, Ordering::Relaxed);
    CAPTURED_RAM_FRAMES[slot].store(frame.frame_number, Ordering::Release);
}

/// Debug `rawhash`: the zero-copy bytes' hash before the frame's draws
/// (`Frame::raw_psp_ram_hash`), the draws it covered, frames where it
/// changed while the GPU drew them (log `afterdraw=...ram=`).
static BEFORE_RAM: AtomicU64 = AtomicU64::new(0);
static RAM_COVERED: AtomicU32 = AtomicU32::new(0);
static RAM_CHANGED: AtomicU32 = AtomicU32::new(0);

/// PSP RAM as the GPU reads it (empty before zero copy mapped it).
fn psp_ram() -> &'static [u8] {
    let ram = crate::arenas::PSP_RAM_FOR_GPU.load(Ordering::Acquire);
    let bytes = crate::arenas::PSP_RAM_FOR_GPU_BYTES.load(Ordering::Acquire);
    if ram.is_null() {
        return &[];
    }
    // Safe: the mapped block, which stays mapped.
    unsafe { core::slice::from_raw_parts(ram, bytes as usize) }
}

/// Display thread, debug `rawhash`: the GPU has finished `frame`
/// (`gputime 1`): did what its raw draws read change meanwhile?
pub fn check_drawn_hash(frame: &Frame) {
    if !RAW_HASH.load(Ordering::Relaxed) {
        return;
    }
    let after = frame.raw_draw_hash_parts();
    let mut parts = 0;
    for (index, (slot, part)) in BEFORE_PARTS.iter().zip(after).enumerate() {
        if slot.load(Ordering::Relaxed) != part {
            parts |= 1 << index;
        }
    }
    AFTER_CHECKED.fetch_add(1, Ordering::Relaxed);
    if frame.raw_psp_ram_hash(psp_ram()).0 != BEFORE_RAM.load(Ordering::Relaxed) {
        RAM_CHANGED.fetch_add(1, Ordering::Relaxed);
        parts |= 1 << 4;
    }
    if parts != 0 {
        AFTER_CHANGED.fetch_add(1, Ordering::Relaxed);
        AFTER_LAST.store(frame.frame_number, Ordering::Relaxed);
        AFTER_PARTS.store(parts, Ordering::Relaxed);
    }
}

/// Copiers read small ranges until two reads agree
/// (`nativeres_core::draw_stream::STABLE_COPIES`; on by default).
pub fn set_stable_copies(on: u32) {
    nativeres_core::draw_stream::STABLE_COPIES.store(on != 0, Ordering::Relaxed);
}

/// The clock `copy_watch` notes copies with (microseconds, low 32 bits).
fn clock_us() -> u32 {
    sys::now_us() as u32
}

/// Lit draws with lights drawn lit (1, default) or with
/// their vertex colours as they are (0) (`nativeres_core::lighting::LIGHTS_ON`).
pub fn set_lights(on: u32) {
    nativeres_core::lighting::LIGHTS_ON.store(on != 0, Ordering::Relaxed);
}

/// Words a vertex-cache mini hash samples
/// (`nativeres_core::vertex_cache::SAMPLE_COUNT`).
pub fn set_mini_samples(count: u32) {
    let count = (count as usize).clamp(1, nativeres_core::vertex_cache::SAMPLE_WORDS);
    nativeres_core::vertex_cache::SAMPLE_COUNT.store(count, Ordering::Relaxed);
}


/// The recorder thread's way to PSP memory (`DeferredReader`): plain main
/// RAM, copied as the capture's direct reads are (`VitaBlocks::copy_words`).
fn read_psp_ram(address: u32, out: &mut [u32]) -> bool {
    let bytes = 4 * out.len() as u32;
    let source = platform::psp_memory(address, bytes);
    if source.is_null() {
        return false;
    }
    // Safe: `out` holds `bytes` bytes; `source` is mapped PSP RAM
    // (`PspMemory::defer`: main RAM, and VRAM blocks the plugin's copy holds;
    // `psp_memory` leads VRAM to that copy).
    unsafe { platform::psp_copy(out.as_mut_ptr() as *mut u8, source, bytes) };
    true
}
/// The vertex cache's samples of a run (`DeferredReader::sample`): the
/// address translated once, then a load per sample.
fn sample_psp_ram(address: u32, positions: &[usize], out: &mut [u32]) -> bool {
    let Some(&last) = positions.iter().max() else {
        return true;
    };
    let source = platform::psp_memory(address, 4 * (last as u32 + 1)) as *const u32;
    if source.is_null() {
        return false;
    }
    // Consecutive positions (`vertex_cache::SAMPLE_BURSTS`) in one copy:
    // uncached PSP RAM costs per load, and a VLDM burst of up to 64 bytes
    // costs about what one word does.
    let mut index = 0;
    while index < positions.len() {
        let mut end = index + 1;
        while end < positions.len() && positions[end] == positions[end - 1] + 1 {
            end += 1;
        }
        if end - index == 1 {
            // Safe: inside the mapped range just asked for (the game may
            // write it meanwhile: volatile).
            out[index] = unsafe { core::ptr::read_volatile(source.add(positions[index])) };
        } else {
            // Safe: `out[index..end]` holds those words, inside the range.
            unsafe {
                platform::psp_copy(
                    out[index..end].as_mut_ptr() as *mut u8,
                    source.add(positions[index]) as *const u8,
                    4 * (end - index) as u32,
                )
            };
        }
        index = end;
    }
    true
}

/// The copier's copy tasks (`DeferredReader::copy_bytes`, core copy_tasks):
/// `out.len()` bytes at any address into any place of the raw arena. Both
/// word-aligned: straight there (`psp_copy`'s bursts); otherwise the words
/// holding them are read in bursts into a buffer on the stack and the bytes
/// copied out of it (cached memory), as the recorder copied the word ring's
/// words into the arena before.
fn copy_psp_bytes(address: u32, out: &mut [u8]) -> bool {
    const STAGING_BYTES: usize = 2048;
    let skew = (address & 3) as usize;
    let words_bytes = (skew + out.len()).next_multiple_of(4);
    let source = platform::psp_memory(address & !3, words_bytes as u32);
    if source.is_null() {
        return false;
    }
    if skew == 0 && out.as_ptr() as usize & 3 == 0 {
        // Safe: `out` holds its length; `source` is mapped PSP memory of
        // at least that length (the game may write it meanwhile).
        unsafe { platform::psp_copy(out.as_mut_ptr(), source, out.len() as u32) };
        return true;
    }
    // Not zeroed: only the bytes `psp_copy` wrote are read back (a zeroed
    // 2 KiB buffer cost every unaligned task a memset: ~1 in 4 of MTX's).
    let mut staging = core::mem::MaybeUninit::<[u32; STAGING_BYTES / 4]>::uninit();
    let mut done = 0;
    while done < out.len() {
        let from = skew + done; // bytes from the first word
        let lead = from & 3;
        let take = (out.len() - done).min(STAGING_BYTES - lead);
        let read = (lead + take).next_multiple_of(4);
        // Safe: `staging` holds `read` bytes; the words read lie inside the
        // `words_bytes` mapped above.
        unsafe { platform::psp_copy(staging.as_mut_ptr() as *mut u8, source.add(from - lead), read as u32) };
        // Safe to view as bytes: `read` bytes of `staging` were written just now.
        let bytes = unsafe { core::slice::from_raw_parts(staging.as_ptr() as *const u8, read) };
        out[done..done + take].copy_from_slice(&bytes[lead..lead + take]);
        done += take;
    }
    true
}

/// The recorder thread's (and the copier's) way to PSP memory.
const PSP_RAM_READER: nativeres_core::draw_stream::DeferredReader =
    nativeres_core::draw_stream::DeferredReader { read: read_psp_ram, sample: sample_psp_ram, copy_bytes: copy_psp_bytes };

/// Set by the display side (programs.rs) once its 3D vertex program
/// is made: without it, draws in model space couldn't be drawn.
pub static GPU_TRANSFORM_READY: AtomicU32 = AtomicU32::new(0);

/// The vertex cache's arena: main memory the display side
/// allocated and mapped for the GPU (arenas.rs); null until then
/// or if it couldn't.
pub static VERTEX_ARENA: AtomicPtr<FrameVertex> = AtomicPtr::new(core::ptr::null_mut());
pub static VERTEX_ARENA_VERTICES: AtomicU32 = AtomicU32::new(0);

/// The vertex cache's tables (`make_vertex_cache`), for the memory plan:
/// in phycont memory, whose blocks come in whole MiB, since the cache is on
/// by default (2026-11-06) and main memory is short.
const VERTEX_CACHE_TABLE_BYTES: usize = (core::mem::size_of::<VertexCache>() + 0xF_FFFF) & !0xF_FFFF;
/// Where the list memo (`make_list_memo`, ~48 KiB) lies: behind the tables
/// (~1.03 MiB), in the rest of the block's second MiB, which nothing else
/// uses.
const LIST_MEMO_OFFSET: usize = core::mem::size_of::<VertexCache>().next_multiple_of(64);
const _: () = assert!(LIST_MEMO_OFFSET + core::mem::size_of::<ListMemo>() <= VERTEX_CACHE_TABLE_BYTES);
/// The list memo's place, once the block is made.
static LIST_MEMO_PLACE: AtomicPtr<ListMemo> = AtomicPtr::new(core::ptr::null_mut());
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_phycont_vertex_cache_tables: u32 = VERTEX_CACHE_TABLE_BYTES as u32;


/// Capture thread: the vertex cache over the display's arena, made once the
/// arena exists (its tables in phycont memory). `None` if there is no arena
/// yet or the memory for the tables is missing.
fn make_vertex_cache() -> Option<&'static mut VertexCache> {
    let arena = VERTEX_ARENA.load(Ordering::Acquire);
    let vertices = VERTEX_ARENA_VERTICES.load(Ordering::Acquire) as usize;
    if arena.is_null() || vertices == 0 {
        return None;
    }
    let size = VERTEX_CACHE_TABLE_BYTES;
    // Safe: plain system calls; the block is zeroed before use, and the
    // arena is ours alone (the display only reads what frames point at).
    unsafe {
        let block = sys::alloc_block(
            b"NativeResVertexCache\0".as_ptr(),
            sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW,
            size as u32,
            core::ptr::null_mut(),
        );
        if block < 0 {
            return None;
        }
        let mut base: *mut c_void = core::ptr::null_mut();
        sys::sceKernelGetMemBlockBase(block, &mut base);
        core::ptr::write_bytes(base as *mut u8, 0, size);
        LIST_MEMO_PLACE.store((base as *mut u8).add(LIST_MEMO_OFFSET) as *mut ListMemo, Ordering::Relaxed);
        let place = base as *mut VertexCache;
        VertexCache::init_zeroed(place, core::slice::from_raw_parts_mut(arena, vertices));
        // The raw arena, if the display made one (before the vertex arena,
        // so it is there now if at all).
        let raw = RAW_ARENA.load(Ordering::Acquire);
        let raw_bytes = RAW_ARENA_BYTES.load(Ordering::Acquire) as usize;
        if !raw.is_null() && raw_bytes >= nativeres_core::raw_arena::WINDOW_BYTES as usize {
            (*place).set_raw_arena(core::slice::from_raw_parts_mut(raw, raw_bytes));
        }
        // The index ring likewise (made with the raw arena).
        let ring = INDEX_RING.load(Ordering::Acquire);
        let ring_bytes = INDEX_RING_BYTES.load(Ordering::Acquire) as usize;
        if !ring.is_null() && ring_bytes >= nativeres_core::raw_arena::WINDOW_BYTES as usize {
            (*place).set_index_ring(core::slice::from_raw_parts_mut(ring, ring_bytes));
        }
        Some(&mut *place)
    }
}

/// The capture thread's lists for the raw draws it writes itself
/// (`nativeres_core::frame_builder::DirectLists`, ~1.1 MiB), in phycont
/// memory (blocks of whole MiB), made with the vertex cache.
const DIRECT_LISTS_BYTES: usize = (core::mem::size_of::<DirectLists>() + 0xF_FFFF) & !0xF_FFFF;
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_phycont_direct_lists: u32 = DIRECT_LISTS_BYTES as u32;

/// The frame being recorded, as far as the display may draw it already
/// (core `early_frame`, Stage C of the latency plan; published only while
/// `early_frame::ENABLED`): in the direct lists' block, behind the lists
/// (the block's whole MiB has room for it), so it costs no memory of its
/// own. Null until the lists are made.
static EARLY_BOARD: AtomicPtr<EarlyBoard> = AtomicPtr::new(core::ptr::null_mut());
/// Where the board starts in the lists' block.
const EARLY_BOARD_OFFSET: usize = core::mem::size_of::<DirectLists>().next_multiple_of(64);
const _: () = assert!(EARLY_BOARD_OFFSET + core::mem::size_of::<EarlyBoard>() <= DIRECT_LISTS_BYTES);

/// The board of the frame being recorded (`EARLY_BOARD`), once made.
pub fn early_board() -> Option<&'static EarlyBoard> {
    // Safe: set once to a board in a block that is never freed.
    unsafe { EARLY_BOARD.load(Ordering::Acquire).as_ref() }
}

/// Capture thread: the builder's lists, or `None` if the memory is missing
/// (every draw then goes through the job queue, as before step 2). The
/// board (`EARLY_BOARD`) is made behind them.
fn make_direct_lists() -> Option<&'static mut DirectLists> {
    // Safe: plain system calls; the block is zeroed before use and ours alone.
    unsafe {
        let block = sys::alloc_block(
            b"NativeResDirectDraws\0".as_ptr(),
            sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW,
            DIRECT_LISTS_BYTES as u32,
            core::ptr::null_mut(),
        );
        if block < 0 {
            return None;
        }
        let mut base: *mut c_void = core::ptr::null_mut();
        sys::sceKernelGetMemBlockBase(block, &mut base);
        core::ptr::write_bytes(base as *mut u8, 0, DIRECT_LISTS_BYTES);
        let place = base as *mut DirectLists;
        DirectLists::init_zeroed(place);
        // All-zero bytes are an empty board (atomics and null pointers,
        // `EarlyBoard::new`); inside the block (asserted above).
        EARLY_BOARD.store((base as *mut u8).add(EARLY_BOARD_OFFSET) as *mut EarlyBoard, Ordering::Release);
        Some(&mut *place)
    }
}

/// The display's raw arena (arenas.rs `make_raw_arena`): GPU memory for
/// raw PSP vertices (`nativeres_core::raw_arena`), made with the vertex
/// arena when the raw vertex program exists. Null: none.
pub static RAW_ARENA: AtomicPtr<u8> = AtomicPtr::new(core::ptr::null_mut());
pub static RAW_ARENA_BYTES: AtomicU32 = AtomicU32::new(0);

/// The display's index ring (arenas.rs `make_raw_arena`): GPU memory
/// where the capture writes run draws' triangle lists (`Frame::ring_indices`).
/// Null: none (the display builds the lists itself).
pub static INDEX_RING: AtomicPtr<u8> = AtomicPtr::new(core::ptr::null_mut());
pub static INDEX_RING_BYTES: AtomicU32 = AtomicU32::new(0);

/// 3D runs as raw PSP vertices for the GPU
/// (`nativeres_core::raw_arena::ENABLED`), where the draw allows it.
pub fn set_raw_vertices(on: u32) {
    nativeres_core::raw_arena::ENABLED.store(on != 0, Ordering::Relaxed);
}

/// The display's sprite program exists: 3D rectangles may go raw
/// (`nativeres_core::raw_arena::SPRITES`).
pub fn set_raw_sprites(on: u32) {
    nativeres_core::raw_arena::SPRITES.store(on != 0, Ordering::Relaxed);
}

/// The framebuffers the display has render targets for (PSP addresses, 0 =
/// none; targets.rs, updated every drawn frame).
fn display_targets() -> [u32; crate::targets::ALL_TARGETS] {
    crate::targets::DISPLAY_TARGETS.each_ref().map(|target| target.load(Ordering::Relaxed))
}

/// Debug `displaytargets`: no copy is asked for of any texture the display
/// takes from a render target, as its texture cache decides it (1); 0: of
/// whole framebuffers only, and only the first four targets count.
static ALL_TARGETS_COUNT: AtomicBool = AtomicBool::new(false);

pub fn set_all_targets_count(on: bool) {
    ALL_TARGETS_COUNT.store(on, Ordering::Relaxed);
}

/// What the last plan left out so (the display's fallback, `LeftOut`), and
/// how many textures and KiB (capture log `leftout=`).
pub static LEFT_OUT: nativeres_core::vram_requests::LeftOut = nativeres_core::vram_requests::LeftOut::new();
static LEFT_OUT_COUNTS: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// Debug `screentarget`: the shown framebuffer read as a texture only by
/// draws into other framebuffers is not requested from the plugin, as the
/// display samples its target for it (1, default); 0 = requested, as before
/// (Kenka Bancho: ~15-20 ms a frame of change checks in the game's thread).
static SCREEN_FROM_TARGET: AtomicBool = AtomicBool::new(true);

pub fn set_screen_from_target(on: u32) {
    SCREEN_FROM_TARGET.store(on != 0, Ordering::Relaxed);
}

/// Debug `vramspans`: palettes in VRAM asked for as exact spans where the
/// plugin takes them (1, default; core `vram_requests::SpanRequests`); 0 =
/// their 1 KiB blocks, as before (Kenka Bancho's palettes in its
/// framebuffers' padding: ~100 screen blocks a frame in the plugin's change
/// check, ~4-5 ms of the game's thread).
static VRAM_SPANS: AtomicBool = AtomicBool::new(true);

pub fn set_vram_spans(on: u32) {
    VRAM_SPANS.store(on != 0, Ordering::Relaxed);
}

/// Debug `spanwait`: a palette span just requested is waited for in the walk
/// (`VitaBlocks::wait_for_span`; 1, default); 0 = the frame is held back.
static SPAN_WAIT: AtomicBool = AtomicBool::new(true);

pub fn set_span_wait(on: u32) {
    SPAN_WAIT.store(on != 0, Ordering::Relaxed);
}

/// Debug `palettepool 0|1`: the part of VRAM a game keeps its palettes in
/// (`game_quirks::palette_pool`) is copied as a whole (1, default), or each
/// palette as a span of its own (0).
static PALETTE_POOL: AtomicBool = AtomicBool::new(true);

pub fn set_palette_pool(on: u32) {
    PALETTE_POOL.store(on != 0, Ordering::Relaxed);
}

/// The running game's palette pool: offset in VRAM, size (0: none).
static GAME_POOL: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];

/// The span address the requests were last set up for (0: none).
static SPAN_ADDRESS_SEEN: AtomicU32 = AtomicU32::new(0);

/// The plugin's span list, if spans are wanted (`VRAM_SPANS`).
fn span_list() -> Option<*mut SpanTable> {
    plugin_span_list().filter(|_| VRAM_SPANS.load(Ordering::Relaxed))
}

/// The plugin's span list (`VramRequestTable::span_address`), if it has one:
/// an address in PSP RAM (a plugin from before the spans, e.g. a
/// savestate's, never wrote the word).
fn plugin_span_list() -> Option<*mut SpanTable> {
    // Safe: a field of the mapped table.
    let address = unsafe { read_volatile(addr_of!((*vram_table()).span_address)) };
    let physical = address & 0x1FFF_FFFF;
    let fits = (0x0800_0000..0x0C00_0000 - core::mem::size_of::<SpanTable>() as u32).contains(&physical);
    (address & 3 == 0 && fits).then(|| sys::psp_to_vita(address) as *mut SpanTable)
}

/// Before a frame's plan: spans on while the plugin has a span list (a new
/// one, e.g. after Adrenaline restarted the plugin, starts them afresh).
fn update_spans(vram: &mut VramRequests) {
    let address = span_list().map_or(0, |list| list as u32);
    if SPAN_ADDRESS_SEEN.swap(address, Ordering::Relaxed) != address {
        vram.set_spans_on(false);
    }
    vram.set_spans_on(address != 0);
    let [offset, size] = GAME_POOL.each_ref().map(|word| word.load(Ordering::Relaxed));
    vram.set_palette_pool(PALETTE_POOL.load(Ordering::Relaxed).then_some(VramRange { offset, size }));
}

/// Writes `spans` into the plugin's list (`SpanTable`: the sequence odd
/// while the lines go out, each step written back before the next).
///
/// Safety: `list` is the plugin's mapped span list.
unsafe fn write_spans(list: *mut SpanTable, spans: &SpanRequests) {
    use crate::adrenaline::writeback;
    let sequence = addr_of_mut!((*list).sequence);
    let writing = SpanTable::begin_write(read_volatile(sequence));
    write_volatile(sequence, writing);
    writeback(sequence as *mut c_void, 4);
    let entries = addr_of_mut!((*list).spans) as *mut VramRange;
    let mut count = 0;
    for (i, span) in spans.ranges().take(MAX_SPANS).enumerate() {
        write_volatile(entries.add(i), span);
        count += 1;
    }
    write_volatile(addr_of_mut!((*list).count), count as u32);
    writeback(list as *mut c_void, core::mem::size_of::<SpanTable>() as u32);
    write_volatile(sequence, SpanTable::end_write(writing));
    writeback(sequence as *mut c_void, 4);
}

/// Whether the plugin is asked to copy VRAM ranges
/// (textures, display lists in VRAM) for us (1, default). 0 is a measuring
/// aid: the plugin's copies run in the game's own (emulated) CPU time; without
/// them VRAM lists and textures can't be read, so frames come out broken.
static VRAM_REQUESTS_WANTED: AtomicBool = AtomicBool::new(true);

pub fn set_vram_requests(on: u32) {
    VRAM_REQUESTS_WANTED.store(on != 0, Ordering::Relaxed);
}

/// Bytes of the recent VRAM ranges the plugin copies whole at a list's
/// enqueue (`nativeres_core::psp_copy::WHOLE_AT_ENQUEUE_BYTES`; 0: only
/// the change check's samples, as before 2026-11-17).
static VRAM_WHOLE_BYTES: AtomicU32 = AtomicU32::new(nativeres_core::psp_copy::WHOLE_AT_ENQUEUE_BYTES);

pub fn set_vram_whole_bytes(bytes: u32) {
    VRAM_WHOLE_BYTES.store(bytes, Ordering::Relaxed);
}

/// Debug `copyverify`: bit 0: the plugin checks every VRAM copy right after
/// making it (`VramRequestTable::verify_copies`; log `copyverify=bad/checked
/// @last bad offset`); bit 1: the old cache maintenance; bit 2: copies in one
/// interruptible piece (as before); bit 4: under the copy hold every
/// rolling-refresh piece counts as changed (tests the hold); bit 5: under
/// the hold no whole copies at the enqueue (A/B of their timing); bit 6:
/// the plugin compares word by word (the old compare, A/B); bit 7: the
/// whole copies under the hold drop cached lines per piece (A/B); bit 8: a
/// starving copy thread isn't raised (A/B); bit 9: the list words an
/// enqueue or stall update releases aren't copied (`psp_copy::StallCopies`,
/// A/B); bit 10: they are copied at once, not held for the words written
/// after them (`psp_copy::StallHold`, A/B). Off by default.
static VRAM_VERIFY: AtomicU32 = AtomicU32::new(0);

pub fn set_copy_verify(on: u32) {
    VRAM_VERIFY.store(on & 2047, Ordering::Relaxed);
}

/// Debug `copyhold 0|1`: while the GPU draws vertices from the plugin's
/// VRAM copy (`raw_arena::VRAM_DIRECT`), the plugin holds changed bytes back
/// until the GPU is done with the frames that read it (1, the default;
/// `VramRequestTable::hold_active`), or writes them at once (0, A4 stage 1).
static COPY_HOLD: AtomicBool = AtomicBool::new(true);

pub fn set_copy_hold(on: u32) {
    COPY_HOLD.store(on != 0, Ordering::Relaxed);
}

/// Writes a word of the request table that the Vita side owns, if it
/// differs (written back for the plugin, which reads it uncached).
///
/// # Safety
/// `field` must be a field of the mapped request table.
unsafe fn set_table_word(field: *mut u32, value: u32) {
    if read_volatile(field) != value {
        write_volatile(field, value);
        crate::adrenaline::writeback(field as *mut c_void, 4);
    }
}

/// At a recorded frame's end (`published`: its number if it goes to the
/// display): tells the plugin's copy hold that the GPU reads the copy for
/// it (`reads_frame`), the next walk hasn't read it yet (`walk_reads`), and
/// whether to hold at all (`hold_active`). `reads_frame` first: no moment
/// where neither covers the frame.
fn note_copy_reads(published: Option<u32>) {
    let reads = nativeres_core::raw_arena::COPY_READS.swap(false, Ordering::Relaxed);
    let table = vram_table();
    // The hold only protects blocks frames in flight draw from the copy:
    // none placed (God of War, Kenka Bancho: their VRAM data isn't drawn from
    // it), no hold, and the plugin's whole copies need not compare first.
    let placed = publish_placed(true);
    let active = COPY_HOLD.load(Ordering::Relaxed) && nativeres_core::raw_arena::vram_direct_active() && placed;
    if !active {
        // The plugin may now write the copy without stamping what it changes.
        nativeres_core::raw_arena::COPY_EPOCH.fetch_add(1, Ordering::Relaxed);
    }
    let steady = if active { HOLD_STEADY_FRAMES.load(Ordering::Relaxed).saturating_add(1) } else { 0 };
    HOLD_STEADY_FRAMES.store(steady, Ordering::Relaxed);
    // Safe: fields of the mapped table. `hold_active` first: no moment
    // where a published frame that read the copy isn't held for.
    unsafe {
        set_table_word(addr_of_mut!((*table).hold_active), active as u32);
        if let (true, Some(frame)) = (reads, published) {
            set_table_word(addr_of_mut!((*table).reads_frame), frame);
        }
        set_table_word(addr_of_mut!((*table).walk_reads), 0);
    }
}

/// Before the plugin may go on (an event handled): whether the frame being
/// walked has drawn from the copy (`walk_reads`; the plugin counts changed
/// bytes it writes meanwhile).
fn note_walk_reads() {
    if nativeres_core::raw_arena::COPY_READS.load(Ordering::Relaxed) {
        publish_placed(false);
        let active = COPY_HOLD.load(Ordering::Relaxed) && nativeres_core::raw_arena::vram_direct_active();
        // Safe: fields of the mapped table.
        unsafe {
            if active {
                set_table_word(addr_of_mut!((*vram_table()).hold_active), 1);
            }
            set_table_word(addr_of_mut!((*vram_table()).walk_reads), 1);
        }
    }
}

/// The blocks drawn from the plugin's copy by the frames of this epoch and
/// the last (core `psp_copy::PlacedBlocks`; capture thread only).
static PLACED: SingleThreaded<nativeres_core::psp_copy::PlacedBlocks> = SingleThreaded::new(nativeres_core::psp_copy::PlacedBlocks::new());

/// The plugin's `placed` bitmap brought up to date with the blocks the frame
/// being walked drew from the copy so far (`raw_arena::PLACED_FRAME`), before
/// the plugin goes on: at each handled event while the frame reads the copy,
/// and at the frame's end (`frame_end`: the frame's blocks taken, the epoch
/// counted on, before `reads_frame` names the frame). Whether any block is
/// placed.
fn publish_placed(frame_end: bool) -> bool {
    use nativeres_core::psp_copy::STABILITY_WORDS;
    use nativeres_core::raw_arena::PLACED_FRAME;
    // Safe: capture thread only.
    let placed = unsafe { PLACED.get() };
    let table = vram_table();
    // Safe: fields of the mapped table; set_table_word writes only words
    // that changed (new bits are rare after the first frames). Between frame
    // ends only the words with blocks of this frame are looked at.
    unsafe {
        let words = addr_of_mut!((*table).placed) as *mut u32;
        for (index, word) in PLACED_FRAME.iter().enumerate().take(STABILITY_WORDS) {
            let bits = if frame_end { word.swap(0, Ordering::Relaxed) } else { word.load(Ordering::Relaxed) };
            placed.place_word(index, bits);
            if frame_end {
                continue;
            }
            if bits != 0 {
                set_table_word(words.add(index), placed.word(index));
            }
        }
        if frame_end {
            placed.frame_end();
            for index in 0..STABILITY_WORDS {
                set_table_word(words.add(index), placed.word(index));
            }
        }
        set_table_word(addr_of_mut!((*table).stable_only), nativeres_core::raw_arena::STABLE_ONLY.load(Ordering::Relaxed) as u32);
    }
    (0..STABILITY_WORDS).any(|index| placed.word(index) != 0)
}

/// The blocks the game's display lists are written into (core
/// `psp_copy::ListBlocks`; capture thread only).
static LISTS: SingleThreaded<nativeres_core::psp_copy::ListBlocks> = SingleThreaded::new(nativeres_core::psp_copy::ListBlocks::new());

/// Before a list's event is handled: the VRAM it releases to the GE counts
/// as the game's list memory from here on, a flip counts the frames
/// (`raw_arena::LIST_BLOCKS`).
fn note_list_blocks(event: &event_ring::RawEvent) {
    if !nativeres_core::raw_arena::vram_direct_active() {
        return;
    }
    // Safe: capture thread only.
    let lists = unsafe { LISTS.get() };
    let args = event.args;
    match event.event_type {
        event_ring::EVENT_LIST_ENQUEUE | event_ring::EVENT_LIST_ENQUEUE_HEAD => lists.enqueued(args[2] as i32, args[0], args[1]),
        event_ring::EVENT_STALL_UPDATE => lists.stall_moved(args[0] as i32, args[1]),
        event_ring::EVENT_FRAMEBUFFER_FLIP => lists.frame_end(),
        _ => return,
    }
    for (index, word) in nativeres_core::raw_arena::LIST_BLOCKS.iter().enumerate() {
        word.store(lists.word(index), Ordering::Relaxed);
    }
}

/// At a list's enqueue, before its walk: the plugin's unstable blocks
/// (`raw_arena::UNSTABLE`; it marked what it changed at this enqueue before
/// we heard of it). All stable with a plugin that has none (a savestate's).
fn snapshot_unstable() {
    use nativeres_core::raw_arena::UNSTABLE;
    if !nativeres_core::raw_arena::vram_direct_active() {
        return;
    }
    // Safe: a field of the mapped table.
    let address = unsafe { read_volatile(addr_of!((*vram_table()).unstable_address)) };
    // An older plugin (a savestate's) never wrote the word: only an address
    // in PSP main RAM counts (the plugin's own statics lie in kernel RAM).
    let physical = address & 0x1FFF_FFFF;
    let known = address & 3 == 0 && (0x0800_0000..0x0C00_0000 - 256).contains(&physical);
    let bits = sys::psp_to_vita(address) as *const u32;
    // The whole record (flip clock and stamps after the bits) for the
    // display's opaque-check memo (core `opaque_memo`).
    let record_fits = known && physical as usize + nativeres_core::opaque_memo::RECORD_BYTES <= 0x0C00_0000;
    nativeres_core::raw_arena::STABILITY_RECORD.store(if record_fits { bits as usize } else { 0 }, Ordering::Relaxed);
    for (index, word) in UNSTABLE.iter().enumerate() {
        // Safe: the plugin's bitmap of STABILITY_WORDS words in PSP main RAM.
        let value = if known { unsafe { read_volatile(bits.add(index)) } } else { 0 };
        word.store(value, Ordering::Relaxed);
    }
}

/// Display thread: every recorded frame up to `frame` is finished on the
/// GPU and won't be drawn again (`raw_arena::DisplayUse::copy_done`), for
/// the plugin's copy hold.
pub fn note_copy_done(frame: u32) {
    // Safe: a field of the mapped table.
    unsafe { set_table_word(addr_of_mut!((*vram_table()).done_frame), frame) };
}

/// Menu "NativeRes Distant Textures" (Adrenaline config byte
/// MIP_MODE, pushed by the display every frame): see
/// `nativeres_core::texture::MIP_MODE`.
pub fn set_mip_mode(mode: u32) {
    nativeres_core::texture::MIP_MODE.store(mode.min(2) as u8, Ordering::Relaxed);
}

/// The display's alpha-test program exists: textured draws' alpha test is
/// left to its fragment shader (`nativeres_core::blend::ALPHA_TEST_IN_SHADER`).
pub fn set_alpha_test_ready(ready: u32) {
    nativeres_core::blend::ALPHA_TEST_IN_SHADER.store(ready != 0, Ordering::Relaxed);
}

/// Big raw runs drawn by the GPU straight from PSP RAM
/// (`nativeres_core::raw_arena::ZERO_COPY`). Switched on by the display once
/// it has mapped PSP RAM for the GPU (arenas.rs `map_psp_ram_for_gpu`), the
/// default since 2026-11-09.
pub fn set_zero_copy(on: u32) {
    nativeres_core::raw_arena::ZERO_COPY.store(on != 0, Ordering::Relaxed);
}

/// Whether the capture should leave 3D draws to the GPU transform now.
pub fn gpu_transform_wanted() -> bool {
    GPU_TRANSFORM_WANTED.load(Ordering::Relaxed) != 0 && GPU_TRANSFORM_READY.load(Ordering::Relaxed) != 0
}

/// The capture's block copies since the last frame (for the log line).
#[derive(Default)]
struct CopyStats {
    us: u32,
    count: u32,
    /// Of `count`: pieces read straight into their destination
    /// (`copy_words`: vertices, palettes), and their bytes; the rest are
    /// whole 1 KiB blocks (display lists, small reads).
    direct: u32,
    direct_bytes: u32,
}

/// The live capture (~1 MiB with its draw stream rings) and its block
/// cache's store (~130 KiB, more than the capture thread's stack), in a
/// block of phycont memory of their own made when the capture thread starts
/// (main memory is short: the capture was in the module's data, 0.66 MiB of
/// it). Dereferences to the `Capture`; only the capture thread uses it, and
/// only after `allocate`.
pub struct CaptureBox {
    capture: *mut Capture,
    store: *mut BlockStore<CAPTURE_BLOCKS>,
    /// The capture's index memo (`index_memo`), until given to it.
    memo: *mut IndexMemo,
}

/// The words of a frame's palettes read at its enqueue (core
/// `early_palettes::STILL_EARLY`), 14 KiB: the capture's block is full.
static STILL_PALETTES: crate::SingleThreaded<[u32; nativeres_core::early_palettes::STILL_WORDS]> =
    crate::SingleThreaded::new([0; nativeres_core::early_palettes::STILL_WORDS]);

/// Where the store lies in the block: after the capture, on a cache line.
const STORE_OFFSET: usize = (core::mem::size_of::<Capture>() + 63) & !63;
/// Where the walk's stamp snapshot (`WalkStamps`) lies: after the store
/// (main memory is short; the block had the room).
const WALK_STAMPS_OFFSET: usize = (STORE_OFFSET + core::mem::size_of::<BlockStore<CAPTURE_BLOCKS>>() + 63) & !63;
/// Where the index memo (`IndexMemo`, ~300 KiB) lies: after the stamps (the
/// block had ~370 KiB to spare; asserted below).
const INDEX_MEMO_OFFSET: usize = (WALK_STAMPS_OFFSET + core::mem::size_of::<WalkStamps>() + 63) & !63;
/// The block, whole MiB (phycont blocks come in MiB), for the memory plan.
const CAPTURE_BLOCK_BYTES: usize = (INDEX_MEMO_OFFSET + core::mem::size_of::<IndexMemo>() + 0xF_FFFF) & !0xF_FFFF;
// The memo fits the block's spare room: it costs no memory of its own.
const _: () = assert!(CAPTURE_BLOCK_BYTES == 2 * 1024 * 1024);
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_phycont_capture: u32 = CAPTURE_BLOCK_BYTES as u32;

/// The index memo's place (`CaptureBox::allocate`), for `map_index_memo_for_gpu`.
static INDEX_MEMO_PLACE: AtomicPtr<u8> = AtomicPtr::new(core::ptr::null_mut());
/// 0: GXM not ready yet; 1: ready (`make_arenas`); 2: the memo mapped (or tried).
static INDEX_MEMO_MAP: AtomicU32 = AtomicU32::new(0);

/// Maps the index memo for the GPU to read, so draws take its corners in
/// place (`index_memo::GPU_READS`): once both the memo exists and GXM is up
/// (`make_arenas` calls this with `gxm_ready`, the capture thread when it
/// made the memo), whichever comes second. The pages around the memo are
/// the capture block's own (never freed); the GPU only reads.
pub fn map_index_memo_for_gpu_when(gxm_ready: bool) {
    if gxm_ready {
        let _ = INDEX_MEMO_MAP.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire);
    }
    map_index_memo_for_gpu();
}

fn map_index_memo_for_gpu() {
    let place = INDEX_MEMO_PLACE.load(Ordering::Acquire);
    if place.is_null() || INDEX_MEMO_MAP.compare_exchange(1, 2, Ordering::AcqRel, Ordering::Acquire).is_err() {
        return;
    }
    const PAGE: usize = 4096;
    let start = place as usize & !(PAGE - 1);
    let end = (place as usize + core::mem::size_of::<IndexMemo>() + PAGE - 1) & !(PAGE - 1);
    // Safe: whole pages of the capture block, which lives as long as we do.
    let mapped = unsafe { crate::gxm::sceGxmMapMemory(start as *mut c_void, (end - start) as u32, crate::gxm::MEMORY_ATTRIB_READ) } >= 0;
    nativeres_core::index_memo::GPU_READS.store(mapped, Ordering::Release);
    crate::render_log::line(format_args!("index memo: {} for the GPU ({} KiB)\n", if mapped { "mapped" } else { "NOT mapped" }, (end - start) / 1024));
}

impl CaptureBox {
    const NONE: CaptureBox = CaptureBox { capture: core::ptr::null_mut(), store: core::ptr::null_mut(), memo: core::ptr::null_mut() };

    /// Makes the capture in phycont memory (kept until Adrenaline ends).
    /// False if there was no memory for it.
    fn allocate(&mut self) -> bool {
        // Safe: plain system calls; the block is zeroed and ours alone,
        // `init_zeroed` is made for zeroed memory, and a zeroed store is a
        // store (`BlockStore`).
        unsafe {
            let uid = sys::alloc_block(
                b"NativeResCaptureState\0".as_ptr(),
                sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_RW,
                CAPTURE_BLOCK_BYTES as u32,
                core::ptr::null_mut(),
            );
            if uid < 0 {
                return false;
            }
            let mut base: *mut c_void = core::ptr::null_mut();
            sys::sceKernelGetMemBlockBase(uid, &mut base);
            core::ptr::write_bytes(base as *mut u8, 0, CAPTURE_BLOCK_BYTES);
            Capture::init_zeroed(base as *mut Capture);
            self.capture = base as *mut Capture;
            self.store = (base as *mut u8).add(STORE_OFFSET) as *mut BlockStore<CAPTURE_BLOCKS>;
            // Zeroed: none taken.
            WALK_STAMPS.store((base as *mut u8).add(WALK_STAMPS_OFFSET) as *mut WalkStamps, Ordering::Relaxed);
            // Zeroed: an empty memo.
            self.memo = (base as *mut u8).add(INDEX_MEMO_OFFSET) as *mut IndexMemo;
            IndexMemo::init_zeroed(self.memo);
            INDEX_MEMO_PLACE.store(self.memo as *mut u8, Ordering::Release);
        }
        map_index_memo_for_gpu();
        true
    }

    /// The index memo, once (then the builder holds it).
    fn take_index_memo(&mut self) -> Option<&'static mut IndexMemo> {
        let memo = core::mem::replace(&mut self.memo, core::ptr::null_mut());
        // Safe: set by `allocate` to a memo in a block that is never freed,
        // handed out once.
        unsafe { memo.as_mut() }
    }

    /// The capture and its block cache's store, both at once.
    fn with_store(&mut self) -> (&mut Capture, &mut BlockStore<CAPTURE_BLOCKS>) {
        debug_assert!(!self.capture.is_null() && !self.store.is_null());
        // Safe: set by `allocate` before the capture thread uses them; two
        // separate parts of the block; the capture thread alone uses them.
        unsafe { (&mut *self.capture, &mut *self.store) }
    }

    /// The block cache's store.
    fn store(&mut self) -> &mut BlockStore<CAPTURE_BLOCKS> {
        self.with_store().1
    }
}

impl core::ops::Deref for CaptureBox {
    type Target = Capture;
    fn deref(&self) -> &Capture {
        debug_assert!(!self.capture.is_null());
        // Safe: set by `allocate` before the capture thread uses it.
        unsafe { &*self.capture }
    }
}

impl core::ops::DerefMut for CaptureBox {
    fn deref_mut(&mut self) -> &mut Capture {
        debug_assert!(!self.capture.is_null());
        // Safe: as `deref`; the capture thread alone uses it.
        unsafe { &mut *self.capture }
    }
}

/// The draw stream's limits in
/// use (`draw_stream::TRANSFORM_LIMIT` / `JOB_LIMIT`, at most the ring
/// sizes), for A/Bs against the old 64 / 512.
pub fn set_stream_limits(transforms: u32, jobs: u32) {
    draw_stream::TRANSFORM_LIMIT.store(transforms.clamp(2, draw_stream::MAX_TRANSFORMS as u32), Ordering::Relaxed);
    draw_stream::JOB_LIMIT.store(jobs.clamp(2, draw_stream::MAX_JOBS as u32), Ordering::Relaxed);
}

/// Everything the capture thread owns.
pub struct CaptureState {
    pub capture: CaptureBox,
    pub last_frame: FrameStats,
    pub dump: DumpRecorder,
    vram: VramRequests,
    reader: RingReader,
    copies: CopyStats,
    /// The frame being walked, for the walk's stop (`MovedOn`).
    frame_walk: FrameWalk,
}

/// What `MovedOn` knows of the frame being walked.
struct FrameWalk {
    /// The plugin's given-up GE sync waits when the frame started.
    timeouts: u32,
    /// When its first event was handled (`sys::now_us`; 0: none yet).
    started_us: u64,
    /// How far the capture was behind the game at its first event (PSP
    /// time of the ring's newest event minus that event's).
    behind_us: u32,
}

static STATE: SingleThreaded<CaptureState> = SingleThreaded::new(CaptureState {
    capture: CaptureBox::NONE,
    last_frame: FrameStats::new(),
    dump: DumpRecorder::new(),
    vram: VramRequests::new(),
    reader: RingReader::new(),
    copies: CopyStats { us: 0, count: 0, direct: 0, direct_bytes: 0 },
    frame_walk: FrameWalk { timeouts: 0, started_us: 0, behind_us: 0 },
});

/// PSP memory as the capture reads it (see `nativeres_core::block_cache`).
/// While a dump runs, every block copied also goes into the dump.
pub struct VitaBlocks<'a> {
    dump: &'a mut DumpRecorder,
    vram: &'a mut VramRequests,
    copies: &'a mut CopyStats,
    /// Ask `vram` whether a VRAM block is in the plugin's copy (off for
    /// reading a dumped frame's textures: those aren't the capture's).
    check_vram: bool,
    /// Wait right where a read finds its VRAM block not ready
    /// (`VRAM_DATA_WAIT`); `None`: such a read fails.
    wait: Option<DataWait<'a>>,
    /// Stop the walk once the plugin stopped holding the game
    /// (`WALK_STOP`); `None`: never.
    moved_on: Option<MovedOn<'a>>,
}

/// The walk's check whether the game went on (`PspMemory::walk_should_stop`):
/// the plugin counted a GE sync wait it gave up since the frame's
/// recording started, so the frame is torn (`frame_gate`) and the game may
/// be rewriting the lists. Kenka Bancho's word game (2026-12-06): the walk
/// waited for the recorder past the 50 ms, then ran 0.3-2 s through the
/// rewritten list (500,000 commands, garbage targets) with the picture
/// held. The walk asks every `display_list::STOP_CHECK_ROUNDS` rounds; the
/// ring is uncached and the clock a system call (~1 us each): the ring is
/// read at the event's first check (an earlier event of the frame may have
/// found it), then only once the frame's walk is late (`WALK_LATE_US` after
/// its first event, less how far the capture was behind the game then), at
/// every check: no timeout comes earlier, since the plugin waits
/// `event_ring::SYNC_TIMEOUT_US` from the game's GE sync, which follows its
/// enqueue. The clock is read every `WALK_CLOCK_EVERY` checks and after
/// each wait for the draw stream. (A ring read only every ~256 rounds came
/// late: the walk had read ~500 draws of the game's next list.)
struct MovedOn<'a> {
    ring: &'a SharedRing,
    /// The plugin's sync timeouts when the frame's recording started.
    timeouts: u32,
    /// From when on (`sys::now_us`) the ring is read at every check.
    late_at: u64,
    checks: u32,
    stream_waited_us: u32,
    late: bool,
    went_on: bool,
}

/// In checks (each `display_list::STOP_CHECK_ROUNDS` walk rounds): ~256 rounds.
const WALK_CLOCK_EVERY: u32 = 16;
const WALK_LATE_US: u64 = 35_000;

/// Debug `walkstop 0|1`: the walk stops once the plugin stopped holding the
/// game in its GE sync (1, default) or walks on as before (0). Capture log
/// `left_moved_on=`.
pub static WALK_STOP: AtomicBool = AtomicBool::new(true);

impl MovedOn<'_> {
    fn went_on(&mut self) -> bool {
        if self.went_on {
            return true;
        }
        self.checks += 1;
        if !self.late && self.checks != 1 {
            let waited = recorder_thread::producer_waited_us();
            if waited == self.stream_waited_us && self.checks % WALK_CLOCK_EVERY != 0 {
                return false;
            }
            self.stream_waited_us = waited;
            if sys::now_us() < self.late_at {
                return false;
            }
            self.late = true;
        }
        self.went_on = self.ring.sync_timeouts() != self.timeouts;
        self.went_on
    }

    /// `went_on` before PRIMs with many vertices
    /// (`display_list::HEAVY_PRIM_VERTICES`): the ring read at once (~1 us,
    /// rare in a real frame), not only once the walk is late.
    fn went_on_now(&mut self) -> bool {
        if !self.went_on {
            self.went_on = self.ring.sync_timeouts() != self.timeouts;
        }
        self.went_on
    }
}

/// A walk's wait for a VRAM block where it reads it: vertices, indices,
/// palettes, lists (`VRAM_DATA_WAIT`). While the game waits for us in its
/// GE sync, its VRAM is what the GE drew this frame with, so the plugin's
/// copy taken now is the frame's own data.
struct DataWait<'a> {
    ring: &'a SharedRing,
    /// The plugin's sync timeouts when the event started: once it counts
    /// another, it stopped holding the game and nothing is waited for.
    timeouts: u32,
    /// When the event's first wait began (0: none yet): all its waits share
    /// `VRAM_WAIT_LIMIT_US`.
    first_stop: u64,
    /// Blocks never copied are waited for too (`VRAM_DATA_WAIT` 2), not
    /// only distrusted ones.
    never_copied: bool,
}

impl VitaBlocks<'_> {
    /// `VramRequests::block_ready`, and if the block is only distrusted
    /// after a pause (`DISTRUST_FRAMES`: in the copy, maybe stale) and a wait
    /// is allowed, its copy in full requested mid-frame and waited for. Such
    /// a block used to fail every read for up to 3 frames (lists stopped
    /// and waited, data reads didn't), and each of those frames was held
    /// back: Kenka Bancho's Menchi Beam start, 2 frames (100 ms) twice per
    /// beam; with the wait one ~8 ms wait each, every frame shown. Blocks
    /// never copied are waited for only with `VRAM_DATA_WAIT` 2: before the
    /// plugin raised its copy thread at the flip (`FLIP_COPY`), at a scene
    /// start (MHF's intro, 80 blocks) their copy often missed the wait's
    /// limit, the frame was held back anyway and the game held up to 18 ms
    /// longer.
    fn vram_ready(&mut self, block: u32) -> bool {
        if self.vram.block_ready(block) {
            return true;
        }
        let Some(wait) = self.wait.as_mut() else {
            return false;
        };
        if !self.vram.wait_helps(block, wait.never_copied) {
            return false;
        }
        let started = sys::now_us();
        if wait.first_stop == 0 {
            wait.first_stop = started;
        }
        let copied = wait_for_vram_copy(self.vram, wait.ring, wait.first_stop, wait.timeouts, wait.never_copied);
        VRAM_DATA_WAITS.fetch_add(1, Ordering::Relaxed);
        VRAM_DATA_WAIT_US.fetch_add((sys::now_us() - started) as u32, Ordering::Relaxed);
        if copied && self.vram.block_ready(block) {
            // The first read's miss is made good.
            self.vram.set_missing(self.vram.missing().saturating_sub(1));
            return true;
        }
        false
    }
}

impl VitaBlocks<'_> {
    /// A span just requested (`VramRequests::span_ready` said not yet): if
    /// a wait is allowed, the table published mid-frame and its copy waited
    /// for, as for a distrusted block (`vram_ready`). The plugin's copy
    /// thread, woken while the game waits in its GE sync, takes a new span
    /// list in microseconds. Without the wait the frame was held back at the
    /// start of each of Kenka Bancho's hit effects (a palette never read
    /// before, at a new place in the framebuffers' padding; as blocks it lay
    /// in runs already requested).
    fn wait_for_span(&mut self, address: u32, bytes: u32) -> bool {
        if !SPAN_WAIT.load(Ordering::Relaxed) {
            return false;
        }
        let Some(wait) = self.wait.as_mut() else {
            return false;
        };
        let started = sys::now_us();
        if wait.first_stop == 0 {
            wait.first_stop = started;
        }
        let copied = wait_for_vram_copy(self.vram, wait.ring, wait.first_stop, wait.timeouts, false);
        VRAM_DATA_WAITS.fetch_add(1, Ordering::Relaxed);
        VRAM_DATA_WAIT_US.fetch_add((sys::now_us() - started) as u32, Ordering::Relaxed);
        if copied && self.vram.span_ready(address, bytes) == Some(true) {
            // The first read's miss is made good.
            self.vram.set_missing(self.vram.missing().saturating_sub(1));
            return true;
        }
        false
    }
    /// Records the blocks holding the `bytes` at `address`, a span (one
    /// block, or two in the palette pool: `VramRequests::span_ready`), in the
    /// active dump.
    fn record_span_blocks(&mut self, address: u32, bytes: u32) {
        let first = address & !(BLOCK_SIZE - 1);
        for block in (first..address + bytes).step_by(BLOCK_SIZE as usize) {
            self.record_span_block(block);
        }
    }

    fn record_span_block(&mut self, block: u32) {
        let source = platform::psp_memory(block, BLOCK_SIZE);
        if source.is_null() {
            return;
        }
        let mut words = [0u32; BLOCK_WORDS];
        // Safe: both hold BLOCK_SIZE bytes.
        unsafe {
            platform::psp_copy(words.as_mut_ptr() as *mut u8, source, BLOCK_SIZE);
            self.dump.record_block(block, words.as_ptr() as *const u8);
        }
    }
}

impl BlockSource for VitaBlocks<'_> {
    fn walk_should_stop(&mut self) -> bool {
        self.moved_on.as_mut().is_some_and(MovedOn::went_on)
    }

    fn walk_should_stop_now(&mut self) -> bool {
        self.moved_on.as_mut().is_some_and(MovedOn::went_on_now)
    }

    fn copy_block(&mut self, address: u32, out: &mut [u32; BLOCK_WORDS]) -> bool {
        // VRAM is read from the plugin's copy, which may not hold this block
        // yet: it would read as zeros (NOP commands, for a list in VRAM).
        let in_vram = (VRAM_START..VRAM_START + VRAM_SIZE).contains(&address);
        if in_vram && self.check_vram && !self.vram_ready(address) {
            return false;
        }
        let source = platform::psp_memory(address, BLOCK_SIZE);
        if source.is_null() {
            return false;
        }
        let target = out.as_mut_ptr() as *mut u8;
        let timed = COPY_TIMING.load(Ordering::Relaxed) != 0;
        let start = if timed { sys::now_us() } else { 0 };
        // Safe: both hold BLOCK_SIZE bytes.
        unsafe { platform::psp_copy(target, source, BLOCK_SIZE) };
        if timed {
            self.copies.us += (sys::now_us() - start) as u32;
        }
        self.copies.count += 1;
        if self.dump.is_active() {
            // Safe: `out` holds BLOCK_SIZE bytes.
            unsafe { self.dump.record_block(address, target) };
        }
        true
    }

    /// Main RAM, and VRAM whose blocks the plugin's copy holds (noted as
    /// needed, as reading them now would: `VramRequests::block_ready`); not
    /// while a dump runs (the dump must record the blocks).
    fn defer(&mut self, address: u32, bytes: u32) -> bool {
        let Some(end) = address.checked_add(bytes) else {
            return false;
        };
        if self.dump.is_active() {
            return false;
        }
        if address >= RAM_START && end <= RAM_END {
            return true;
        }
        if !self.check_vram || address < VRAM_START || end > VRAM_START + VRAM_SIZE || bytes == 0 {
            return false;
        }
        let mut block = address & !(BLOCK_SIZE - 1);
        while block < end {
            if !self.vram_ready(block) {
                return false;
            }
            block += BLOCK_SIZE;
        }
        true
    }

    /// `defer` for a palette: in VRAM an exact span of the plugin's copy
    /// (`VramRequests::span_ready`, not its blocks) where the plugin takes
    /// spans.
    fn defer_exact(&mut self, address: u32, bytes: u32) -> bool {
        let in_vram = address >= VRAM_START && address.checked_add(bytes).is_some_and(|end| end <= VRAM_START + VRAM_SIZE);
        if in_vram && self.check_vram {
            let ready = match self.vram.span_ready(address, bytes) {
                Some(true) => true,
                Some(false) => self.wait_for_span(address, bytes),
                None => return self.defer(address, bytes),
            };
            // A dump records the span's blocks as the copy holds them: the
            // blocks themselves are not asked of the plugin, so a read through it
            // would find it missing and the dump would lack the palette.
            if ready && self.dump.is_active() {
                self.record_span_blocks(address, bytes);
            }
            return ready;
        }
        self.defer(address, bytes)
    }


    /// The palette store's samples: single loads straight from PSP RAM or
    /// the VRAM copy (as `sample_psp_ram`), where the VRAM blocks are there
    /// (noted as needed, as for `defer`); not while a dump runs (the dump
    /// must record the blocks).
    fn read_samples(&mut self, address: u32, positions: &[usize], out: &mut [u32]) -> bool {
        if self.dump.is_active() {
            return false;
        }
        let last = positions.iter().copied().max().unwrap_or(0) as u32;
        let end = address + 4 * (last + 1);
        if self.check_vram && (VRAM_START..VRAM_START + VRAM_SIZE).contains(&address) {
            let mut block = address & !(BLOCK_SIZE - 1);
            while block < end {
                if !self.vram_ready(block) {
                    return false;
                }
                block += BLOCK_SIZE;
            }
        }
        sample_psp_ram(address, positions, out)
    }

    /// Straight from PSP RAM or the VRAM copy, not while a dump runs (the
    /// dump records whole blocks).
    fn copy_words(&mut self, address: u32, out: &mut [u32]) -> bool {
        if self.dump.is_active() {
            return false;
        }
        let in_vram = (VRAM_START..VRAM_START + VRAM_SIZE).contains(&address);
        if in_vram && self.check_vram && !self.vram_ready(address & !(BLOCK_SIZE - 1)) {
            return false;
        }
        let bytes = 4 * out.len() as u32;
        let source = platform::psp_memory(address, bytes);
        if source.is_null() {
            return false;
        }
        let timed = COPY_TIMING.load(Ordering::Relaxed) != 0;
        let start = if timed { sys::now_us() } else { 0 };
        // Safe: `out` holds `bytes` bytes, and so does `source` (one block).
        unsafe { platform::psp_copy(out.as_mut_ptr() as *mut u8, source, bytes) };
        if timed {
            self.copies.us += (sys::now_us() - start) as u32;
        }
        self.copies.count += 1;
        self.copies.direct += 1;
        self.copies.direct_bytes += bytes;
        true
    }

    const KEEPS: bool = true;

    /// Blocks are kept (`KEEP_WALK_BLOCKS`) while the plugin publishes its
    /// change stamps and has stamped every write for a frame end or two
    /// (`HOLD_STEADY_FRAMES`); not while a dump runs (it records the blocks
    /// it reads) or a savestate is taken or loaded (it rewrites the copy and
    /// the stamps with the PSP's memory; a loaded clock that went back also
    /// drops them, core `BlockStore::forget`). The clocks are read before
    /// any byte of this cache.
    fn keep_clocks(&mut self) -> Option<KeepClocks> {
        use nativeres_core::opaque_memo::CLOCK_OFFSET;
        let Some(stamps) = walk_stamps() else {
            return None;
        };
        stamps.taken = false;
        let record = nativeres_core::raw_arena::STABILITY_RECORD.load(Ordering::Relaxed);
        if walk_keep() == 0
            || record == 0
            || !self.check_vram
            || self.dump.is_active()
            || HOLD_STEADY_FRAMES.load(Ordering::Relaxed) < HOLD_STEADY_MIN
            || crate::adrenaline::savestate_screen()
        {
            return None;
        }
        // Safe: the plugin's `BlockStability` in PSP RAM (the capture checked
        // that all of it lies there), read uncached as the plugin writes it.
        let copy = unsafe { read_volatile((record + CLOCK_OFFSET) as *const u16) };
        Some(KeepClocks { epoch: nativeres_core::raw_arena::COPY_EPOCH.load(Ordering::Relaxed), copy, added: nativeres_core::raw_arena::ADDED_BLOCKS.clock() })
    }

    fn may_keep(&self, address: u32) -> bool {
        (VRAM_START..VRAM_START + VRAM_SIZE).contains(&address)
    }

    /// Unchanged if the block is ready now without a wait (a block
    /// distrusted since is read again, after its wait, as any read would
    /// be), and neither the plugin's stamps nor the capture's added-block
    /// stamps (`raw_arena::ADDED_BLOCKS`, blocks new to the request ranges,
    /// which the plugin copies unstamped) show a write since `filled`
    /// (`opaque_memo::unchanged_since`, the opaque memo's rule).
    ///
    /// The stamps are copied once per cache, the clock loaded *after* them:
    /// every stamp copied is then within the window up to that clock, and a
    /// write the copy missed lands after this check, as it would have after
    /// a read of the copy made now.
    ///
    /// And only a *stable* block: its last stamp at least `STABLE_FLIPS`
    /// flips old, the rule A4 draws from the copy by. The walk's reads are
    /// not held (only the blocks frames draw from are), and check mode found
    /// kept blocks that differed from the copy in MTX's race, all in its two
    /// blocks rewritten every frame (0x154400, 0x154800): 7 in 160 s, most
    /// with a stamp that came during the event, one with none newer than the
    /// fill. A block left alone for 8 flips has no write in
    /// flight; MHF's model lists and index buffers never change.
    fn kept_unchanged(&mut self, address: u32, filled: KeepClocks) -> bool {
        use nativeres_core::opaque_memo::{unchanged_since, CLOCK_OFFSET};
        use nativeres_core::psp_copy::{CHECK_BLOCK_BYTES, STABILITY_BLOCKS, STABLE_FLIPS};
        use nativeres_core::raw_arena::ADDED_BLOCKS;
        let record = nativeres_core::raw_arena::STABILITY_RECORD.load(Ordering::Relaxed);
        let stamps = match walk_stamps() {
            Some(stamps) if record != 0 && self.vram.ready_now(address) => stamps,
            Some(stamps) => {
                stamps.kept_stale += 1;
                return false;
            }
            None => return false,
        };
        if !stamps.taken {
            // Safe: the record's clock and stamps into ours, as many bytes
            // (as the display's opaque memo copies them); then the clock.
            unsafe {
                platform::psp_copy(stamps as *mut WalkStamps as *mut u8, (record + CLOCK_OFFSET) as *const u8, (2 + 2 * STABILITY_BLOCKS) as u32);
                stamps.clock = read_volatile((record + CLOCK_OFFSET) as *const u16);
            }
            stamps.taken = true;
        }
        let block = ((address - VRAM_START) / CHECK_BLOCK_BYTES) as usize & (STABILITY_BLOCKS - 1);
        let stamp = stamps.stamps[block];
        let unchanged = stamps.clock.wrapping_sub(stamp) >= STABLE_FLIPS
            && unchanged_since(filled.copy, stamps.clock, [stamp])
            && unchanged_since(filled.added, ADDED_BLOCKS.clock(), [ADDED_BLOCKS.stamp(block)]);
        if unchanged {
            stamps.kept_hits += 1;
        } else {
            stamps.kept_stale += 1;
        }
        unchanged
    }

    fn check_kept(&self) -> bool {
        // Check mode only in the builds with measuring hooks (main memory is
        // short: its compare would cost the normal build a page).
        nativeres_core::debug_hooks::ENABLED && walk_keep() == 2
    }

    /// Check mode: counts the blocks that differed, and notes the first of a
    /// log line's for it (`keepdiff=`): its address, the clocks it was
    /// filled at, the snapshot's clock and stamp, and its stamp and the
    /// clock read again now (a stamp that moved since the snapshot: a write
    /// that came during the event; one that didn't: a write without a stamp).
    fn kept_checked(&mut self, address: u32, filled: KeepClocks, differed: bool) {
        use nativeres_core::opaque_memo::{CLOCK_OFFSET, STAMPS_OFFSET};
        use nativeres_core::psp_copy::{CHECK_BLOCK_BYTES, STABILITY_BLOCKS};
        use nativeres_core::raw_arena::ADDED_BLOCKS;
        let Some(stamps) = walk_stamps() else {
            return;
        };
        if !differed {
            return;
        }
        stamps.kept_differed += 1;
        let record = nativeres_core::raw_arena::STABILITY_RECORD.load(Ordering::Relaxed);
        if stamps.kept_differed > 1 || record == 0 {
            return;
        }
        let block = ((address - VRAM_START) / CHECK_BLOCK_BYTES) as usize & (STABILITY_BLOCKS - 1);
        // Safe: the plugin's record in PSP RAM, as in `kept_unchanged`.
        let (live_stamp, live_clock) =
            unsafe { (read_volatile((record + STAMPS_OFFSET + 2 * block) as *const u16), read_volatile((record + CLOCK_OFFSET) as *const u16)) };
        stamps.diff = [
            address,
            filled.copy as u32,
            stamps.clock as u32,
            stamps.stamps[block] as u32,
            live_stamp as u32,
            live_clock as u32,
            filled.added as u32,
            ADDED_BLOCKS.stamp(block) as u32,
            ADDED_BLOCKS.clock() as u32,
        ];
    }
}

impl CaptureState {
    fn memory(&mut self, check_vram: bool) -> BlockCache<'_, VitaBlocks<'_>, CAPTURE_BLOCKS> {
        let source =
            VitaBlocks { dump: &mut self.dump, vram: &mut self.vram, copies: &mut self.copies, check_vram, wait: None, moved_on: None };
        BlockCache::new(self.capture.store(), source)
    }

    /// Handles one event; true if it completed a frame (then `last_frame`
    /// holds its statistics). Draws are recorded into `frame` if given.
    /// `ring`: reads that find a VRAM block not ready wait for its copy
    /// (`DataWait`), while the walks wait for VRAM at all
    /// (`Capture::vram_waits`) and `VRAM_DATA_WAIT` is on.
    fn handle(&mut self, event: &RawEvent, frame: Option<&mut Frame>, ring: Option<&SharedRing>) -> bool {
        let Some(parsed) = Event::from_ring(event.event_type, event.args) else {
            return false;
        };
        if self.dump.is_active() {
            self.dump.record_event(event.event_type, &event.args);
        }
        let CaptureState { capture, last_frame, dump, vram, copies, frame_walk, .. } = self;
        let data_wait = VRAM_DATA_WAIT.load(Ordering::Relaxed);
        let wait = ring.filter(|_| capture.vram_waits && data_wait != 0).map(|ring| DataWait {
            ring,
            timeouts: ring.header().sync_timeouts,
            first_stop: 0,
            never_copied: data_wait >= 2,
        });
        let moved_on = walk_stop(ring, frame_walk);
        let (capture, store) = capture.with_store();
        let mut memory = BlockCache::new(store, VitaBlocks { dump, vram, copies, check_vram: true, wait, moved_on });
        memory.whole_blocks = COPY_LINES.load(Ordering::Relaxed) == 0;
        let result = match capture.handle(parsed, &mut memory, frame) {
            Some(stats) => {
                *last_frame = stats;
                true
            }
            None => false,
        };
        if READ_WATCH.load(Ordering::Relaxed) {
            let (changed, checked, first) = memory.changed_lines();
            READ_CHANGED.fetch_add(changed, Ordering::Relaxed);
            READ_CHECKED.fetch_add(checked, Ordering::Relaxed);
            if changed > 0 && READ_FIRST.load(Ordering::Relaxed) == 0 {
                READ_FIRST.store(first, Ordering::Relaxed);
            }
        }
        result
    }

    /// After each frame: updates the plugin's VRAM copy requests for the
    /// recorded `frame` (None when not recording: nothing is requested).
    fn request_vram(&mut self, frame: Option<&Frame>) {
        self.vram.set_pre_refresh(PRE_REFRESH_FRAMES.load(Ordering::Relaxed));
        let table = vram_table();
        // Safe: the table is mapped PSP memory the plugin also uses; all
        // accesses are volatile.
        let copied = unsafe { read_volatile(addr_of!((*table).copied_generation)) };
        nativeres_core::raw_arena::ADDED_BLOCKS.settle(copied);
        let frame = frame.filter(|_| VRAM_REQUESTS_WANTED.load(Ordering::Relaxed));
        update_spans(&mut self.vram);
        let plan = match frame {
            Some(frame) => {
                // Textures the display draws from its own targets need no copy,
                // the shown framebuffer's when only other runs read it (as the
                // frame loop's `screen_from_target`).
                let targets = display_targets();
                let shown = frame.shown_framebuffer;
                let screen_from_target = SCREEN_FROM_TARGET.load(Ordering::Relaxed)
                    && nativeres_core::offscreen::screen_read_only_by_other_runs(frame.draws(), frame.textures(), shown);
                let all = ALL_TARGETS_COUNT.load(Ordering::Relaxed);
                // The list the frame loop gives the texture cache.
                let sampled = targets.map(|target| if target == shown && !screen_from_target { 0 } else { target });
                let from_target = |texture: &nativeres_core::frame::TextureDescriptor| {
                    all && nativeres_core::texture_cache::is_in_vram(texture)
                        && nativeres_core::texture_cache::is_render_target(&sampled, frame.textures(), texture)
                };
                let ranges_of = |texture: &nativeres_core::frame::TextureDescriptor| {
                    nativeres_core::vram_requests::texture_ranges(texture.address, texture::data_size(texture).unwrap_or(0))
                };
                let left_out = LEFT_OUT.publish(frame.textures().iter().filter(|texture| from_target(texture)).flat_map(ranges_of));
                LEFT_OUT_COUNTS[0].store(frame.textures().iter().filter(|texture| from_target(texture)).count() as u32, Ordering::Relaxed);
                LEFT_OUT_COUNTS[1].store(left_out, Ordering::Relaxed);
                let needs_copy = |texture: &&nativeres_core::frame::TextureDescriptor| {
                    if all {
                        !from_target(texture)
                    } else {
                        nativeres_core::vram_requests::texture_needs_copy(texture, &targets[..4], shown, screen_from_target)
                    }
                };
                let mut textures = frame
                    .textures()
                    .iter()
                    .filter(needs_copy)
                    // Textures in a VRAM mirror need the VRAM itself copied,
                    // data past VRAM's end its start too.
                    .flat_map(ranges_of)
                    .filter(|range| range.size != 0);
                self.vram.plan(Some(&mut textures), copied)
            }
            None => self.vram.plan(None, copied),
        };
        self.send_vram_plan(&plan);
    }

    /// After a frame walked without recording while the renderer is on:
    /// no texture ranges added (the requested ones age out as usual), the
    /// blocks the walk read stay requested.
    fn request_vram_keeping_ranges(&mut self) {
        self.vram.set_pre_refresh(PRE_REFRESH_FRAMES.load(Ordering::Relaxed));
        // Safe: as in request_vram.
        let copied = unsafe { read_volatile(addr_of!((*vram_table()).copied_generation)) };
        nativeres_core::raw_arena::ADDED_BLOCKS.settle(copied);
        update_spans(&mut self.vram);
        let plan = if VRAM_REQUESTS_WANTED.load(Ordering::Relaxed) {
            self.vram.plan(Some(&mut core::iter::empty()), copied)
        } else {
            self.vram.plan(None, copied)
        };
        self.send_vram_plan(&plan);
    }

    /// After an event whose walk stopped at a VRAM block
    /// (`Capture::waiting_for_vram`): requests the block's run right away
    /// and waits for the plugin's copy (the game waits in its GE sync for
    /// us meanwhile, where the plugin wakes its copy thread), then resumes
    /// the walk; gives up when nothing new can be requested or after
    /// `VRAM_WAIT_LIMIT_US` for the whole event, or as soon as the plugin
    /// stopped holding the game (its sync wait timed out: the game may be
    /// reusing the list memory, so the walk must not go on; resuming then
    /// read half-rewritten lists as commands and MHF's intro fly-over stayed
    /// black, 2026-11-18). `missing_before`: the frame's unready reads
    /// before the event.
    fn settle_vram_waits(&mut self, ring: &SharedRing, recording: bool, missing_before: u32) {
        let mut missing = missing_before;
        let first_stop = sys::now_us();
        let timeouts = ring.header().sync_timeouts;
        while self.capture.waiting_for_vram().is_some() {
            let at_stop = self.vram.missing();
            let started = sys::now_us();
            let copied = self.wait_for_new_vram(ring, first_stop, timeouts);
            let waited = (sys::now_us() - started) as u32;
            // Safe: the capture thread, recording (frames allocated); used
            // before the frame's publish.
            let frame = if recording { Some(unsafe { frames::building() }) } else { None };
            let CaptureState { capture, dump, vram, copies, frame_walk, .. } = self;
            let moved_on = walk_stop(Some(ring), frame_walk);
            let (capture, store) = capture.with_store();
            let mut memory = BlockCache::new(store, VitaBlocks { dump, vram, copies, check_vram: true, wait: None, moved_on });
            memory.whole_blocks = COPY_LINES.load(Ordering::Relaxed) == 0;
            if copied {
                capture.resume_after_vram(&mut memory, frame, waited);
                // The stop's failed read is made good; later ones count.
                missing += self.vram.missing() - at_stop;
                self.vram.set_missing(missing);
            } else {
                capture.give_up_vram(&mut memory, frame, waited);
                missing = self.vram.missing();
            }
        }
    }

    /// Publishes the table with the blocks the walk just missed and waits
    /// until the plugin has copied it. False if the table didn't change
    /// (the block was requested already and its copy is out) or the copy
    /// didn't come in time. A block distrusted after a pause changes it: it
    /// gets a range of its own, which the plugin copies in full
    /// (`VramRequests::block_ready`, `DISTRUST_FRAMES`).
    fn wait_for_new_vram(&mut self, ring: &SharedRing, first_stop: u64, timeouts: u32) -> bool {
        wait_for_vram_copy(&mut self.vram, ring, first_stop, timeouts, false)
    }

    fn send_vram_plan(&mut self, plan: &Plan) {
        let table = vram_table();
        // Safe: the table is mapped PSP memory the plugin also uses.
        if let Some(generation) = unsafe { publish_vram_plan(table, plan, self.vram.spans()) } {
            self.vram.published(generation);
            VRAM_PLANS.fetch_add(1, Ordering::Relaxed);
        }
        VRAM_AHEAD_BLOCKS.fetch_add(self.vram.take_pre_refreshed(), Ordering::Relaxed);
    }
}

/// The walk's check against the frame's sync timeouts (`MovedOn`), if on.
fn walk_stop<'a>(ring: Option<&'a SharedRing>, frame: &FrameWalk) -> Option<MovedOn<'a>> {
    let ring = ring.filter(|_| WALK_STOP.load(Ordering::Relaxed))?;
    let late_at = (frame.started_us + WALK_LATE_US).saturating_sub(frame.behind_us as u64);
    Some(MovedOn {
        ring,
        timeouts: frame.timeouts,
        late_at,
        checks: 0,
        stream_waited_us: recorder_thread::producer_waited_us(),
        late: false,
        went_on: false,
    })
}

/// Publishes the table with the blocks the walk just missed and waits until
/// the plugin has copied it (`CaptureState::wait_for_new_vram`, `DataWait`).
/// `pending_too`: an unchanged table is waited for as well while a copy
/// asked for earlier is still out (a data read of a block the frame's last
/// plan requested).
fn wait_for_vram_copy(vram: &mut VramRequests, ring: &SharedRing, first_stop: u64, timeouts: u32, pending_too: bool) -> bool {
    let table = vram_table();
    // Safe: as in request_vram.
    let copied = unsafe { read_volatile(addr_of!((*table).copied_generation)) };
    let plan = vram.plan_mid_frame(copied);
    // Safe: the table is mapped PSP memory the plugin also uses.
    match unsafe { publish_vram_plan(table, &plan, vram.spans()) } {
        Some(generation) => vram.published(generation),
        None if pending_too && vram.copy_pending() => {}
        None => return false,
    }
    // The plugin raises its copy thread after the game's next flip while
    // this is set (`VramRequestTable::walk_waits`, debug `flipcopy`).
    let mode = FLIP_COPY.load(Ordering::Relaxed);
    if mode != 0 {
        begin_walk_waits();
    }
    let copied = loop {
        // Safe: as above.
        let copied = unsafe { read_volatile(addr_of!((*table).copied_generation)) };
        let game_moved_on = ring.header().sync_timeouts != timeouts;
        if game_moved_on || sys::now_us() - first_stop >= VRAM_WAIT_LIMIT_US {
            break false;
        }
        if vram.note_copied(copied) {
            break true;
        }
        // Safe: a plain kernel call.
        unsafe { sys::sceKernelDelayThread(50) };
    };
    if mode == 1 {
        end_walk_waits();
    }
    copied
}

/// Debug `flipcopy 0|1|2|3`: while a walk waits for a VRAM copy mid-frame,
/// the plugin raises its copy thread after the game's next flip, for the
/// request being waited for (1) or for the rest of the frame's walk (2:
/// every later request of the frame is copied at once too); 3, default: as
/// 2, and also whenever the frame's walk is still running at the game's
/// flip (from its first list to its end) after a walk that ended before the
/// game's next event, in games whose walk keeps many VRAM blocks of its own
/// (`STANDBY_CAPTURE_BLOCKS`), so a request made after the flip is copied
/// within ~0.1 ms too (MHF's walk of the scene list ends ~4.5 ms after the flip;
/// a block near its end was hit after the flip, and 2 never raised); 0: the
/// copies come when the game next idles, as before. Capture log
/// `vplans=.../.../<raised runs>`.
pub static FLIP_COPY: AtomicU32 = AtomicU32::new(3);
/// `flipcopy 3` stands by only while the capture keeps more VRAM blocks
/// (1 KiB) of its own than this (lists, vertices, palettes in VRAM).
const STANDBY_CAPTURE_BLOCKS: u32 = 64;
/// `walk_waits` is set in the shared table.
static WALK_WAITS_SET: AtomicBool = AtomicBool::new(false);

/// Sets `walk_waits` if not set yet.
fn begin_walk_waits() {
    if !WALK_WAITS_SET.swap(true, Ordering::Relaxed) {
        // Safe: the mapped table.
        unsafe { set_walk_waits(vram_table(), 1) };
    }
}

/// Clears `walk_waits` if set: after the wait (`flipcopy 1`) or when the
/// frame's walk is done (2).
fn end_walk_waits() {
    if WALK_WAITS_SET.swap(false, Ordering::Relaxed) {
        // Safe: the mapped table.
        unsafe { set_walk_waits(vram_table(), 0) };
    }
}

/// # Safety
/// `table` must point to the mapped request table.
unsafe fn set_walk_waits(table: *mut VramRequestTable, value: u32) {
    write_volatile(addr_of_mut!((*table).walk_waits), value);
    crate::adrenaline::writeback(addr_of_mut!((*table).walk_waits) as *mut c_void, 4);
}

/// The blocks the last published ranges cover (capture thread only).
static RANGE_COVERAGE: SingleThreaded<nativeres_core::opaque_memo::RangeCoverage> =
    SingleThreaded::new(nativeres_core::opaque_memo::RangeCoverage::new());

/// Writes `plan` to the shared table if it differs; returns the new
/// generation then. The list is hidden from the plugin (count 0) while it
/// is rewritten.
///
/// # Safety
/// `table` must point to the mapped request table.
unsafe fn publish_vram_plan(table: *mut VramRequestTable, plan: &Plan, spans: &SpanRequests) -> Option<u32> {
    let whole = if plan.samples_only { 0 } else { VRAM_WHOLE_BYTES.load(Ordering::Relaxed) };
    if read_volatile(addr_of!((*table).whole_bytes)) != whole {
        write_volatile(addr_of_mut!((*table).whole_bytes), whole);
        crate::adrenaline::writeback(addr_of_mut!((*table).whole_bytes) as *mut c_void, 4);
    }
    let verify = VRAM_VERIFY.load(Ordering::Relaxed);
    if read_volatile(addr_of!((*table).verify_copies)) != verify {
        write_volatile(addr_of_mut!((*table).verify_copies), verify);
        crate::adrenaline::writeback(addr_of_mut!((*table).verify_copies) as *mut c_void, 4);
    }
    if read_volatile(addr_of!((*table).recent_mask)) != plan.recent_mask {
        write_volatile(addr_of_mut!((*table).recent_mask), plan.recent_mask);
        crate::adrenaline::writeback(addr_of_mut!((*table).recent_mask) as *mut c_void, 4);
    }
    let ranges = addr_of_mut!((*table).ranges) as *mut VramRange;
    let mut changed = read_volatile(addr_of!((*table).range_count)) != plan.count as u32;
    for (i, range) in plan.ranges().iter().enumerate() {
        changed |= read_volatile(ranges.add(i)) != *range;
    }
    // The spans go out first: the plugin takes them with the generation
    // (an empty list too, when spans were turned off).
    let span_list = plugin_span_list().filter(|_| spans.changed());
    if !changed && span_list.is_none() {
        return None;
    }
    if let Some(list) = span_list {
        write_spans(list, spans);
    }
    write_volatile(addr_of_mut!((*table).range_count), 0);
    for (i, range) in plan.ranges().iter().enumerate() {
        write_volatile(ranges.add(i), *range);
    }
    let generation = read_volatile(addr_of!((*table).generation)).wrapping_add(1);
    // Blocks new to the ranges are copied whole, unstamped: stamped here
    // (`raw_arena::ADDED_BLOCKS`, core `opaque_memo::RangeCoverage`).
    // Safe: capture thread only (publishes come from the capture's walk).
    let ranges = plan.ranges().iter().map(|range| (range.offset, range.size));
    nativeres_core::raw_arena::ADDED_BLOCKS.note(RANGE_COVERAGE.get(), ranges, generation);
    write_volatile(addr_of_mut!((*table).generation), generation);
    write_volatile(addr_of_mut!((*table).range_count), plan.count as u32);
    crate::adrenaline::writeback(table as *mut c_void, core::mem::size_of::<VramRequestTable>() as u32);
    Some(generation)
}

/// The ring in PSP memory, read with volatile loads (the plugin writes it
/// at any time).
struct SharedRing(*const Ring);

impl SharedRing {
    /// The plugin's count of GE sync waits it gave up (one volatile load).
    fn sync_timeouts(&self) -> u32 {
        // Safe: the mapped ring, a volatile read.
        unsafe { read_volatile(addr_of!((*self.0).header.sync_timeouts)) }
    }

    /// GE sync (core psp_link): the events read, walked and copied.
    fn set_handled(&self, count: u32) {
        // Safe: the ring is mapped PSP memory we may write (as the VRAM
        // request table next to it); the plugin only reads this field.
        unsafe { write_volatile(addr_of!((*self.0).header.vita_handled) as *mut u32, count) };
    }

    /// Asks the plugin for the GE's own state (`EVENT_GE_STATE`): a request
    /// number different from the last one it answered.
    fn request_ge_state(&self) {
        // Safe: as `set_handled`; the plugin only reads the request.
        unsafe {
            let answered = read_volatile(addr_of!((*self.0).header.state_answered));
            write_volatile(addr_of!((*self.0).header.vita_state_request) as *mut u32, answered.wrapping_add(1));
        }
    }

    /// GE sync: whether the plugin should wait for us.
    fn set_sync_wanted(&self, wanted: bool) {
        let value = if wanted { event_ring::SYNC_WANTED } else { 0 };
        // Safe: as `set_handled`.
        unsafe { write_volatile(addr_of!((*self.0).header.vita_sync_wanted) as *mut u32, value) };
    }

    /// Asks the plugin for GE_SYNC events (the log's `syncs=`).
    fn request_sync_events(&self) {
        // Safe: as `set_handled`.
        unsafe { write_volatile(addr_of!((*self.0).header.vita_sync_events) as *mut u32, event_ring::SYNC_WANTED) };
    }
}

/// Whether the plugin waits in the game's GE sync until
/// the capture has read the lists the game waited for (on by default
/// since 2026-11-08: MTX refilled its HUD buffer for a later frame before
/// our walk reached the HUD). Costs the game time whenever the capture is
/// behind; at most event_ring::SYNC_TIMEOUT_US per sync.
pub static GE_SYNC_WANTED: AtomicU32 = AtomicU32::new(1);

/// How long the capture thread waits for the copier before telling the
/// plugin an event is handled (the copier is microseconds behind).
const COPIES_WAIT_LIMIT_US: u64 = 5_000;

impl RingSource for SharedRing {
    fn header(&self) -> RingHeader {
        // Safe: the ring is mapped PSP memory.
        unsafe { read_volatile(addr_of!((*self.0).header)) }
    }
    fn event(&self, index: u32) -> RawEvent {
        // Safe: index < CAPACITY (RingReader takes it modulo).
        unsafe { read_volatile((addr_of!((*self.0).events) as *const RawEvent).add(index as usize)) }
    }
}

/// Per-frame numbers measured here rather than in the core.
#[derive(Default)]
struct FrameTiming {
    frame_number: u32,
    /// PSP clock at the previous flip.
    last_flip_psp_time: u32,
    /// Vita time spent handling this frame's events.
    vita_time_us: u64,
    /// Thread CPU time at the previous frame.
    last_run_us: u64,
    /// PSP time from this frame's flip to the newest event in the ring when
    /// the capture finished the frame: how far the game had moved on (its
    /// memory for the next frames being written) while we walked.
    behind_us: u32,
    /// The game's GE syncs in this frame (the plugin's GE_SYNC events).
    syncs: GeSyncs,
}

/// What the game's GE syncs in one frame cost it (log `syncs=`), from the
/// plugin's GE_SYNC events and the PSP times of the frame's events.
#[derive(Default)]
struct GeSyncs {
    count: u32,
    /// Waiting for the GE (Sony's sync), then for us (the GE sync handshake).
    ge_us: u32,
    waited_us: u32,
    /// PSP time of the frame's first list enqueue (`enqueued`).
    first_enqueue: u32,
    enqueued: bool,
    /// The last sync: from the first enqueue to its start, and its end.
    enqueue_to_sync_us: u32,
    last_end: u32,
    /// Vita wall time handling the frame's list events (walking, then
    /// waiting for the copier before telling the plugin), and that wait.
    walk_us: u32,
    copies_wait_us: u32,
    /// Of `walk_us`: waiting for the recorder (draw stream rings full).
    stream_wait_us: u32,
}

impl GeSyncs {
    /// Notes an event read from the ring (before it is handled).
    fn note(&mut self, event: &RawEvent) {
        match event.event_type {
            1 | 2 if !self.enqueued => {
                self.first_enqueue = event.psp_time_us;
                self.enqueued = true;
            }
            event_ring::EVENT_GE_SYNC => {
                let (ge_us, waited_us) = (event.args[2], event.args[3]);
                self.count += 1;
                self.ge_us = self.ge_us.wrapping_add(ge_us);
                self.waited_us = self.waited_us.wrapping_add(waited_us);
                let start = event.psp_time_us.wrapping_sub(ge_us).wrapping_sub(waited_us);
                self.enqueue_to_sync_us = if self.enqueued { start.wrapping_sub(self.first_enqueue).min(10_000_000) } else { 0 };
                self.last_end = event.psp_time_us;
            }
            _ => {}
        }
    }
}

/// Recorded frames held back after a new session while the GE's own state
/// hasn't come (`Capture::waiting_for_ge_state`): the plugin answers at the
/// game's next GE sync, normally within the first frame. A plugin that
/// never answers costs this many frames, then the kept registers are used.
const MAX_GE_STATE_FRAMES: u32 = 30;

/// Recorded frames held back while the GE's state asked for after a frame
/// whose walk stopped early (`FrameStats::walk_stopped_early`) hasn't come:
/// the plugin answers at the next GE sync, within the next frame.
const MAX_REPAIR_FRAMES: u32 = 3;

/// How long the capture waits, in all, for the plugin to copy the VRAM
/// blocks one event's walk stopped at (`CaptureState::settle_vram_waits`).
/// The plugin holds the game in its GE sync for at most
/// `event_ring::SYNC_TIMEOUT_US` (50 ms), counted from the sync, which comes
/// after the stop: 30 ms leaves the resumed walk time before the game may
/// reuse its list memory.
const VRAM_WAIT_LIMIT_US: u64 = 30_000;

/// Debug `vramwait 0|1`: walks wait for new VRAM blocks to be copied (1,
/// default) or stop there as before (0).
pub static VRAM_WAIT_WANTED: AtomicBool = AtomicBool::new(true);

/// Debug `vramdatawait 0|1|2`: every capture read that finds its VRAM block
/// not ready (vertices, indices, palettes too, not only lists) waits for its
/// copy where it reads: 2, default = a block never copied (a new scene's
/// first frames) and one distrusted after a pause; 1 = distrusted blocks
/// only; 0 = the read fails (the frame counts as missing VRAM and is held
/// back). Capture log `vdata=<waits>/<us>`.
pub static VRAM_DATA_WAIT: AtomicU8 = AtomicU8::new(2);
/// Reads that waited (`VRAM_DATA_WAIT`) and their time since the last log line.
static VRAM_DATA_WAITS: AtomicU32 = AtomicU32::new(0);
static VRAM_DATA_WAIT_US: AtomicU32 = AtomicU32::new(0);

/// Debug `prerefresh <frames>`: kept VRAM blocks the walk hasn't read for
/// this many frames are copied again in full before they turn stale, so a
/// model back in view is read at once instead of waiting for its copy
/// mid-walk (`VramRequests::set_pre_refresh`; 0 = off). Default 8: MHF's
/// quest field lost its 23-25 ms walk waits (3-4 per 90 s, each a 44-50 ms
/// game frame) with the same bytes read (no copy ahead found a difference).
pub static PRE_REFRESH_FRAMES: AtomicU32 = AtomicU32::new(8);
/// Capture log `vplans=<plans published>/<blocks marked for a copy ahead>`
/// since the last log line, then the plugin's raised copy runs so far
/// (`FLIP_COPY`).
static VRAM_PLANS: AtomicU32 = AtomicU32::new(0);
static VRAM_AHEAD_BLOCKS: AtomicU32 = AtomicU32::new(0);

/// Debug `gestate`: asks the plugin for the GE's state in a running game
/// (no new session). It replaces ours; the log line's `gestate_regdiff=` /
/// `gestate_mtxdiff=` say how far our walk was from it (0 / 0 = exact).
pub static GE_STATE_CHECK: AtomicBool = AtomicBool::new(false);

/// Recorded frames dropped because the plugin gave up waiting in the
/// game's GE sync while they were walked (core `frame_gate`; log `torn=`).
static TORN_FRAMES: AtomicU32 = AtomicU32::new(0);

/// One line per frame, e.g. `frame=12 dt=16.7ms cpu=... lists=1/1 ...`.
/// `sync`: the ring header, for the plugin's GE sync counts (`gesync=`).
/// `vram_counts`: the VRAM requests' capture blocks, unready reads and the
/// first unready address as the frame left them.
fn log_frame(state: &mut CaptureState, timing: &mut FrameTiming, flip: &RawEvent, recorded: bool, sync: &RingHeader, vram_counts: (u32, u32, u32)) {
    // Since the last line: the capture thread waiting for the recorder
    // thread (room in the draw stream, end of the frame), and the recorder
    // thread recording. Which half holds the other up, live.
    let (stream_waited_us, stream_busy_us) = recorder_thread::take_times();
    // Room for debug `rawhash`'s fields too (~400 bytes) after a full line's
    // ~950 (God of War): what doesn't fit is cut off.
    let mut line = [0u8; 1536];
    let mut text = TextBuffer::new(&mut line[..1535]);
    let frame_time = flip.psp_time_us.wrapping_sub(timing.last_flip_psp_time);
    let run_us = crate::threads::run_us();
    let table = vram_table();
    // Safe: volatile reads of the mapped table.
    let (count, last_copy_us, method, sync_checks, last_sync_us, changes, runs, error, mut bytes) = unsafe {
        (
            read_volatile(addr_of!((*table).range_count)),
            read_volatile(addr_of!((*table).last_copy_us)),
            read_volatile(addr_of!((*table).copy_method)),
            read_volatile(addr_of!((*table).sync_checks)),
            read_volatile(addr_of!((*table).last_sync_check_us)),
            read_volatile(addr_of!((*table).changes)),
            read_volatile(addr_of!((*table).copy_thread_runs)),
            read_volatile(addr_of!((*table).copy_thread_error)),
            0u32,
        )
    };
    // Safe: as above. The plugin's change checks at list enqueues.
    let (enqueue_checks, last_enqueue_us) =
        unsafe { (read_volatile(addr_of!((*table).enqueue_checks)), read_volatile(addr_of!((*table).last_enqueue_check_us))) };
    for i in 0..(count as usize).min(MAX_RANGES) {
        // Safe: as above.
        bytes += unsafe { read_volatile((addr_of!((*table).ranges) as *const VramRange).add(i)).size };
    }
    let method = copy_method::name(method);
    let _ = write!(
        text,
        "frame={} rec={} dt={}.{}ms cpu={}us run={}us copy={}us/{}x/{}direct/{}k stream={}waited/{}busy waits={}/{}/{}/{}/{} badread={}@{:08x}+{:x} vram={}x/{}k/{}us/{} sync={}/{}us enq={}/{}us changes={} spans={}/{}us/{} thread={}/{:08x} vramlist={}k/{}missing@{:08x} vdata={}/{}us vplans={}/{}/{} free={}k ours={}k wakes={} copier={}us/{}/{}/{} helped={}/{}/{}/{}/{} gesync={}/{}ms/{} behind={}.{}ms ",
        timing.frame_number,
        recorded as u8,
        frame_time / 1000,
        (frame_time % 1000) / 100,
        timing.vita_time_us,
        run_us.wrapping_sub(timing.last_run_us),
        state.copies.us,
        state.copies.count,
        state.copies.direct,
        state.copies.direct_bytes / 1024,
        stream_waited_us,
        stream_busy_us,
        // Producer waits since the session started, by cause: rings full
        // (jobs/calls/words/transforms), then waiting for an idle consumer.
        draw_stream::WAITS[0].load(Ordering::Relaxed),
        draw_stream::WAITS[1].load(Ordering::Relaxed),
        draw_stream::WAITS[2].load(Ordering::Relaxed),
        draw_stream::WAITS[3].load(Ordering::Relaxed),
        draw_stream::WAITS[4].load(Ordering::Relaxed),
        platform::REFUSED_READS.load(Ordering::Relaxed),
        platform::LAST_REFUSED_ADDRESS.load(Ordering::Relaxed),
        platform::LAST_REFUSED_SIZE.load(Ordering::Relaxed),
        count,
        bytes / 1024,
        last_copy_us,
        method,
        sync_checks,
        last_sync_us,
        enqueue_checks,
        last_enqueue_us,
        changes,
        state.vram.spans().len(),
        // Safe: the mapped table, volatile reads.
        unsafe { read_volatile(addr_of!((*table).last_span_us)) },
        unsafe { read_volatile(addr_of!((*table).span_changes)) },
        runs,
        error,
        vram_counts.0,
        vram_counts.1,
        vram_counts.2,
        VRAM_DATA_WAITS.swap(0, Ordering::Relaxed),
        VRAM_DATA_WAIT_US.swap(0, Ordering::Relaxed),
        VRAM_PLANS.swap(0, Ordering::Relaxed),
        VRAM_AHEAD_BLOCKS.swap(0, Ordering::Relaxed),
        // Safe: the mapped table, a volatile read.
        unsafe { read_volatile(addr_of!((*table).copy_boosts)) },
        crate::blocks::free_user_memory().max(0) / 1024,
        crate::blocks::our_memory() / 1024,
        crate::recorder_thread::WAKES.load(Ordering::Relaxed),
        crate::copy_thread::take_busy_us(),
        crate::copy_thread::WAKES.load(Ordering::Relaxed),
        nativeres_core::draw_stream::PRODUCER_COPIES.load(Ordering::Relaxed),
        nativeres_core::draw_stream::UNSTABLE_READS.load(Ordering::Relaxed),
        // Copy tasks the capture thread copied itself, by cause
        // (`copy_tasks::helped`: VRAM lag, RAM lag, GE sync, frame end, ring full).
        nativeres_core::copy_tasks::PRODUCER_TASKS[0].load(Ordering::Relaxed),
        nativeres_core::copy_tasks::PRODUCER_TASKS[1].load(Ordering::Relaxed),
        nativeres_core::copy_tasks::PRODUCER_TASKS[2].load(Ordering::Relaxed),
        nativeres_core::copy_tasks::PRODUCER_TASKS[3].load(Ordering::Relaxed),
        nativeres_core::copy_tasks::PRODUCER_TASKS[4].load(Ordering::Relaxed),
        sync.sync_waits,
        sync.sync_wait_us / 1000,
        sync.sync_timeouts,
        timing.behind_us / 1000,
        (timing.behind_us % 1000) / 100,
    );
    // Kept VRAM blocks (`KEEP_WALK_BLOCKS`): found unchanged / read again /
    // check mode: differed all the same (must stay 0).
    if let Some(stamps) = walk_stamps() {
        let _ = write!(text, "keep={}/{}/{} ", stamps.kept_hits, stamps.kept_stale, stamps.kept_differed);
        if stamps.kept_differed > 0 {
            let d = stamps.diff;
            let _ = write!(text, "keepdiff={:08x}/{}/{}/{}/{}/{}/{}/{}/{} ", d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8]);
        }
        (stamps.kept_hits, stamps.kept_stale, stamps.kept_differed) = (0, 0, 0);
    }
    // Textures not asked for, as the display has targets for them, and
    // their VRAM (`displaytargets`).
    let [left_textures, left_kib] = LEFT_OUT_COUNTS.each_ref().map(|count| count.load(Ordering::Relaxed));
    if left_textures > 0 {
        let _ = write!(text, "leftout={left_textures}/{left_kib}k ");
    }
    // The game's GE syncs this frame: count / ms waiting for the GE / ms
    // waiting for us / ms from the first enqueue to the last sync's start /
    // ms from its end to the flip.
    let syncs = &timing.syncs;
    let sync_to_flip = if syncs.count > 0 { flip.psp_time_us.wrapping_sub(syncs.last_end).min(10_000_000) } else { 0 };
    let tenths = |us: u32| (us / 1000, (us % 1000) / 100);
    let (ge, waited, enqueue_to_sync, to_flip) =
        (tenths(syncs.ge_us), tenths(syncs.waited_us), tenths(syncs.enqueue_to_sync_us), tenths(sync_to_flip));
    let (walk, copies_wait, stream_wait) = (tenths(syncs.walk_us), tenths(syncs.copies_wait_us), tenths(syncs.stream_wait_us));
    let _ = write!(
        text,
        "syncs={}/{}.{}/{}.{}/{}.{}/{}.{}ms walk={}.{}/{}.{}/{}.{}ms ",
        syncs.count, ge.0, ge.1, waited.0, waited.1, enqueue_to_sync.0, enqueue_to_sync.1, to_flip.0, to_flip.1,
        walk.0, walk.1, copies_wait.0, copies_wait.1, stream_wait.0, stream_wait.1
    );
    let _ = report::write_frame(&mut text, &state.last_frame);
    // Copied ranges the game rewrote before the frame's
    // end (`nativeres_core::copy_watch`): changed/checked, the first one
    // (address+words, ms from its copy), the youngest changed one's age.
    if RAW_HASH.load(Ordering::Relaxed) {
        let _ = write!(text, " rawhash={}:{:016x} ", RECORDED_HASH_FRAME.load(Ordering::Relaxed), RECORDED_HASH.load(Ordering::Relaxed));
        let parts = RECORDED_PARTS.each_ref().map(|part| part.load(Ordering::Relaxed));
        let _ = write!(text, "parts={:08x}/{:08x}/{:08x}/{:08x} ", parts[0], parts[1], parts[2], parts[3]);
        let _ = write!(text, "inputs=");
        let written = INPUTS_WRITTEN.load(Ordering::Acquire);
        let logged = INPUTS_LOGGED.swap(written, Ordering::Relaxed);
        for n in written.saturating_sub(INPUT_HASHES as u32).max(logged)..written {
            let slot = n as usize % INPUT_HASHES;
            let _ = write!(
                text,
                "{}:{:08x}/{},",
                INPUT_FRAMES[slot].load(Ordering::Relaxed),
                INPUT_VALUES[slot].load(Ordering::Relaxed) as u32,
                INPUT_OWN[slot].load(Ordering::Relaxed)
            );
        }
        let _ = write!(text, " ");
        let _ = write!(
            text,
            "afterdraw={}/{}@{}:{:x} tex={} ram={}/{} stale={}/{} ",
            AFTER_CHANGED.load(Ordering::Relaxed),
            AFTER_CHECKED.load(Ordering::Relaxed),
            AFTER_LAST.load(Ordering::Relaxed),
            AFTER_PARTS.load(Ordering::Relaxed),
            INPUTS_CHANGED.load(Ordering::Relaxed),
            RAM_CHANGED.load(Ordering::Relaxed),
            RAM_COVERED.load(Ordering::Relaxed),
            STALE_FRAMES.load(Ordering::Relaxed),
            STALE_CHECKED.load(Ordering::Relaxed)
        );
        let _ = write!(text, "drawn=");
        let written = DRAWN_HASHES_WRITTEN.load(Ordering::Acquire);
        let logged = DRAWN_HASHES_LOGGED.swap(written, Ordering::Relaxed);
        for n in written.saturating_sub(DRAWN_HASHES as u32).max(logged)..written {
            let slot = n as usize % DRAWN_HASHES;
            let _ = write!(text, "{}:{:016x},", DRAWN_HASH_FRAMES[slot].load(Ordering::Relaxed), DRAWN_HASH_VALUES[slot].load(Ordering::Relaxed));
        }
    }
    if VRAM_VERIFY.load(Ordering::Relaxed) & 1 != 0 {
        let table = vram_table();
        // Safe: the table is mapped PSP memory.
        let (checked, bad, last) = unsafe {
            (
                read_volatile(addr_of!((*table).verify_checked)),
                read_volatile(addr_of!((*table).verify_bad)),
                read_volatile(addr_of!((*table).verify_last_bad)),
            )
        };
        let _ = write!(text, " copyverify={bad}/{checked}@{last:06x}");
    }
    if SKIN_WATCH.load(Ordering::Relaxed) {
        let edge = f32::from_bits(SKIN_EDGE.load(Ordering::Relaxed));
        let _ = write!(text, " skinwatch={}@{}/{}", edge as u32, SKIN_DRAW.load(Ordering::Relaxed) as i32, SKIN_TRIANGLES.load(Ordering::Relaxed));
    }
    if READ_WATCH.load(Ordering::Relaxed) {
        let _ = write!(
            text,
            " readwatch={}/{}@{:08x}",
            READ_CHANGED.swap(0, Ordering::Relaxed),
            READ_CHECKED.swap(0, Ordering::Relaxed),
            READ_FIRST.swap(0, Ordering::Relaxed)
        );
    }
    if nativeres_core::copy_watch::ON.load(Ordering::Relaxed) {
        let r = nativeres_core::copy_watch::check(sample_psp_ram);
        let _ = write!(
            text,
            " rewritten={}/{}@{:08x}+{}w/{}.{}ms/{}.{}ms",
            r.changed,
            r.checked,
            r.first_address,
            r.first_words,
            r.first_age_us / 1000,
            (r.first_age_us % 1000) / 100,
            r.youngest_age_us / 1000,
            (r.youngest_age_us % 1000) / 100
        );
    }
    let _ = write!(text, " torn={}", TORN_FRAMES.load(Ordering::Relaxed));
    {
        // The plugin's copy hold (VRAM_DIRECT): waits, their ms, waits given
        // up, changed bytes written while the walk read the copy, pieces
        // found changed by the refresh / new ranges.
        let table = vram_table();
        // Safe: the table is mapped PSP memory; volatile reads.
        let (active, holds, hold_us, timeouts, walk, diffs, free, unstable) = unsafe {
            (
                read_volatile(addr_of!((*table).hold_active)),
                read_volatile(addr_of!((*table).holds)),
                read_volatile(addr_of!((*table).hold_us)),
                read_volatile(addr_of!((*table).hold_timeouts)),
                read_volatile(addr_of!((*table).walk_writes)),
                read_volatile(addr_of!((*table).held_diffs)),
                read_volatile(addr_of!((*table).free_writes)),
                read_volatile(addr_of!((*table).unstable_blocks)),
            )
        };
        // ... then writes that needed no hold (block not drawn from the
        // copy, or unstable) and the plugin's unstable blocks now.
        if active != 0 || holds != 0 {
            let _ = write!(text, " hold={}/{}ms/{}/{}/{}/{}/{}", holds, hold_us / 1000, timeouts, walk, diffs, free, unstable);
        }
    }
    let length = text.len();
    line[length] = b'\n';
    log::append(&line[..=length]);

    if !NARROW_SOON.load(Ordering::Relaxed) {
        state.vram.note_frame_time(frame_time);
    }
    timing.frame_number += 1;
    timing.last_flip_psp_time = flip.psp_time_us;
    timing.vita_time_us = 0;
    timing.last_run_us = run_us;
    timing.syncs = GeSyncs::default();
    state.copies = CopyStats::default();
    // Write to the file about once a second, so little is lost if the app is closed.
    if timing.frame_number % 60 == 0 {
        log::flush();
    }
}

fn renderer_enabled() -> bool {
    crate::options::renderer_enabled() != 0
}

unsafe extern "C" fn capture_thread(_args: u32, _argp: *mut c_void) -> i32 {
    // Safe: this thread is the only user of STATE (and of the building frame).
    let state = STATE.get();
    if !state.capture.allocate() {
        log::append(b"capture: no phycont memory for it, not capturing\n");
        log::flush();
        crate::user_log::line(format_args!("ERROR: not enough memory for the capture: NativeRes is off"));
        crate::user_log::save();
        return 0;
    }
    let have_frames = frames::allocate();
    log::append(if have_frames { b"capture: frames ready\n" } else { b"capture: no memory for frames, not recording\n" });
    log::append(b"capture: waiting for the PSP plugin's event ring\n");
    log::flush();
    if !have_frames {
        crate::user_log::line(format_args!("ERROR: not enough memory for frames: NativeRes draws nothing"));
    }
    crate::user_log::line(format_args!("OK: renderer ready, waiting for the PSP side (nativeres.prx) to start with a game"));
    crate::user_log::save();
    nativeres_core::copy_watch::set_clock(Some(clock_us));
    // Whether the draws' vertices are recorded on another core
    // (recorder_thread.rs; can be switched at run time).
    let mut threaded = false;
    // Whether the draw stream has a reader (the recorder or the copier
    // thread copies deferrable memory), and whether the copier thread copies.
    let mut deferred_copy = false;
    let mut copying = false;
    let ring = SharedRing(sys::psp_to_vita(event_ring::RING_ADDRESS) as *const Ring);
    let mut session = 0;
    let mut capturing = false;
    // Recording into the building frame since the last frame start.
    let mut recording = false;
    // Renderer on, but this frame is walked without recording (behind).
    let mut skipping = false;
    // Whether each recorded frame is shown (core frame_gate).
    let mut gate = nativeres_core::frame_gate::FrameGate::new();
    let mut repeats = nativeres_core::frame_gate::RepeatedFlips::new();
    // The plugin's given-up GE sync waits when the frame being recorded
    // started (set where `recording` is).
    let mut timeouts_at_start = 0u32;
    // Frames completed since the new session while the GE's state hadn't
    // come (see MAX_GE_STATE_FRAMES).
    let mut ge_state_frames = 0u32;
    // How many such frames are held for the request waiting (session start
    // or repair).
    let mut ge_state_limit = MAX_GE_STATE_FRAMES;
    let mut timing = FrameTiming::default();
    let mut vertex_cache_tried = false;
    let mut ring_version_reported = false;
    // The title whose game quirks were applied last (`apply_game_quirks`).
    let mut quirks_title = [0u32; 2];


    loop {
        if recorder_thread::wanted() != threaded {
            threaded = recorder_thread::wanted() && recorder_thread::start();
            if threaded {
                state.capture.set_stream_hooks(Some(&recorder_thread::HOOKS));
                recorder_thread::serve(state.capture.stream());
            } else {
                state.capture.set_stream_hooks(None);
                recorder_thread::serve(core::ptr::null());
            }
        }
        // Who copies the draws' vertex memory: the copier thread right after
        // the walk queues each draw (copy_thread.rs, the
        // default), this thread at walk time ("copythread 0"), or the
        // recorder thread when it records the draw ("copythread 0" and
        // "deferredcopy 1"). The copier and deferred copies need the recorder
        // thread and a reader; the copier is switched off before, and on
        // after, the reader.
        let copier = threaded && copy_thread::wanted() && copy_thread::start();
        if copying && !copier {
            // Waits until the copier has copied (and the recorder recorded)
            // every queued job, then lets the thread go.
            state.capture.set_stream_copier(None);
            copy_thread::serve(core::ptr::null());
            copying = false;
        }
        let reader = copier || (threaded && DEFERRED_COPY_WANTED.load(Ordering::Relaxed) != 0);
        if reader != deferred_copy {
            deferred_copy = reader;
            state.capture.set_stream_reader(if reader { Some(PSP_RAM_READER) } else { None });
        }
        if copier && !copying {
            state.capture.set_stream_copier(Some(&copy_thread::HOOKS));
            copy_thread::serve(state.capture.stream());
            copying = true;
        }

        // Switched any time: each draw is recorded whole one way or the other.
        let gpu_transform = gpu_transform_wanted();
        if gpu_transform != state.capture.gpu_transform() {
            state.capture.set_gpu_transform(gpu_transform);
        }
        // The vertex cache, once the display has made its arena (tried once).
        if gpu_transform && !vertex_cache_tried && !VERTEX_ARENA.load(Ordering::Acquire).is_null() {
            vertex_cache_tried = true;
            let cache = make_vertex_cache();
            let message: &[u8] = if cache.is_some() { b"vertex cache ready\n" } else { b"vertex cache: no memory for its tables\n" };
            log::append(message);
            state.capture.set_vertex_cache(cache);
            let lists = make_direct_lists();
            let message: &[u8] = if lists.is_some() { b"direct draws ready\n" } else { b"direct draws: no memory for their lists\n" };
            log::append(message);
            state.capture.set_early_board(early_board());
            state.capture.set_direct_lists(lists);
            let memo = state.capture.take_index_memo();
            state.capture.set_index_memo(memo);
            // Safe: taken once, here; the capture thread alone uses it.
            state.capture.set_still_palette_room(unsafe { STILL_PALETTES.get() });
        }
        let header = ring.header();
        if header.magic == event_ring::MAGIC {
            GAME_TITLE[0].store(header.title_id[0], Ordering::Relaxed);
            GAME_TITLE[1].store(header.title_id[1], Ordering::Relaxed);
            if header.title_id != quirks_title {
                quirks_title = header.title_id;
                apply_game_quirks(header.title_id);
                make_list_memo(&mut state.capture);
            }
        }
        if header.magic != event_ring::MAGIC || header.version != event_ring::VERSION {
            if header.magic == event_ring::MAGIC && !ring_version_reported {
                // An older or newer PSP plugin: never captured from.
                ring_version_reported = true;
                let mut line = [0u8; 96];
                let mut text = TextBuffer::new(&mut line);
                let _ = writeln!(text, "capture: PSP plugin's event ring is version {}, expected {}", header.version, event_ring::VERSION);
                let length = text.len();
                log::append(&line[..length]);
                log::flush();
                crate::user_log::line(format_args!(
                    "ERROR: the PSP side (nativeres.prx) is another version ({}, expected {}): an old copy in seplugins, or a savestate from an older version",
                    header.version,
                    event_ring::VERSION
                ));
            }
            if capturing {
                log::flush();
                capturing = false;
            }
            sys::sceKernelDelayThread(IDLE_INTERVAL_US);
            continue;
        }

        // A new session means the game (and the plugin) restarted.
        if !capturing || header.session != session {
            session = header.session;
            let title = crate::adrenaline::title_id();
            let length = title.iter().position(|&byte| byte == 0).unwrap_or(title.len());
            log::open(&title[..length], session);
            // The user log's last line: nothing is logged after the game's
            // start (saved by the settings thread, no file write here).
            // Adrenaline's title ID is often still empty here.
            if length == 0 {
                crate::user_log::line(format_args!("OK: PSP side running, a game started"));
            } else {
                crate::user_log::line(format_args!(
                    "OK: PSP side running, game {}",
                    core::str::from_utf8(&title[..length]).unwrap_or("?")
                ));
            }
            crate::user_log::finish();
            state.reader.restart();
            // Keeps the GE registers: a savestate load is a new session too
            // (Capture::start_session); the GE's own come when the plugin
            // answers.
            state.capture.start_session();
            // Every block is new to the plugin's ranges again (its copy and
            // generation may be a savestate's).
            // Safe: capture thread only.
            unsafe { *RANGE_COVERAGE.get() = nativeres_core::opaque_memo::RangeCoverage::new() };
            ring.request_ge_state();
            ge_state_frames = 0;
            ge_state_limit = MAX_GE_STATE_FRAMES;
            timing = FrameTiming::default();
            if have_frames {
                frames::building().clear();
            }
            note_copy_reads(None);
            recording = false;
            skipping = false;
            capturing = true;
        }

        // Whether the plugin should wait for us in the game's GE sync
        // (`GE_SYNC_WANTED`): only while we record frames from it.
        let sync_wanted = GE_SYNC_WANTED.load(Ordering::Relaxed) != 0 && have_frames && renderer_enabled();
        ring.set_sync_wanted(sync_wanted);
        ring.request_sync_events();
        // Walks wait for new VRAM blocks only where the plugin copies them
        // while the game waits for us (not a savestate's older plugin).
        state.capture.vram_waits = sync_wanted
            && ring.header().plugin_features == event_ring::COPIES_AT_SYNC
            && VRAM_REQUESTS_WANTED.load(Ordering::Relaxed)
            && VRAM_WAIT_WANTED.load(Ordering::Relaxed);
        if GE_STATE_CHECK.swap(false, Ordering::Relaxed) {
            ring.request_ge_state();
        }
        let lost = state.reader.catch_up(header.write_count);
        if lost > 0 {
            state.capture.note_dropped_events(lost);
        }
        let mut start_time = sys::now_us();
        loop {
            let event = match state.reader.next(&ring) {
                Next::Empty => break,
                Next::Lost(count) => {
                    state.capture.note_dropped_events(count);
                    continue;
                }
                Next::Event(event) => event,
            };
            // Frames are only recorded while the renderer is on. Switching
            // happens at frame boundaries so no half-recorded frame is shown.
            let frame = if recording { Some(frames::building()) } else { None };
            timing.syncs.note(&event);
            if debug_hooks::hooked(debug_hooks::Point::RingEvent) {
                // A flip's frame: the one ending now.
                let shown = state.capture.frames_completed();
                debug_hooks::call(debug_hooks::Point::RingEvent, event.event_type | shown << 8, event.psp_time_us);
            }
            let handle_start = sys::now_us();
            if state.frame_walk.started_us == 0 {
                // How far the game is ahead now: the capture may have waited
                // for the recorder at the frame before's end (KB's word game:
                // ~45 ms, behind 0.5 ms at that end, ~65 ms at this one's).
                let newest = ring.event(ring.header().write_count.wrapping_sub(1) % event_ring::CAPACITY);
                state.frame_walk.started_us = handle_start;
                state.frame_walk.behind_us = newest.psp_time_us.wrapping_sub(event.psp_time_us).min(10_000_000);
            }
            debug_hooks::call(debug_hooks::Point::FrameEnd, 9, 0);
            let stream_waited_before = recorder_thread::producer_waited_us();
            let missing_before = state.vram.missing();
            if matches!(event.event_type, event_ring::EVENT_LIST_ENQUEUE | event_ring::EVENT_LIST_ENQUEUE_HEAD) {
                snapshot_unstable();
                // Stand by only where it can pay and costs nothing: the walk
                // reads much VRAM of its own (a model back in view can make
                // it wait: MHF's quest keeps 384-448 KiB of capture blocks,
                // God of War ~5 KiB), and the last walk ended before the
                // game's next event (`behind` 0: MHF's quest, every frame).
                // Each poll preempts game work running meanwhile: the
                // plugin's enqueue check, which runs before its event
                // reaches the ring, took +0.7-1 ms in God of War (gameplay
                // with `behind` ~4 ms, a cutscene with `behind` 0).
                if FLIP_COPY.load(Ordering::Relaxed) == 3
                    && timing.behind_us == 0
                    && state.vram.capture_blocks() > STANDBY_CAPTURE_BLOCKS
                {
                    begin_walk_waits();
                }
            }
            note_list_blocks(&event);
            let completed = state.handle(&event, frame, Some(&ring));
            if state.capture.waiting_for_vram().is_some() {
                state.settle_vram_waits(&ring, recording, missing_before);
            }
            // GE sync: the plugin may be waiting in the game's GE sync until
            // we have read (and copied) this far.
            if sync_wanted {
                let started = sys::now_us();
                state.capture.stream().copy_untaken();
                let previous = nativeres_core::phase::enter(nativeres_core::phase::WAIT);
                while !state.capture.stream().copies_complete() && sys::now_us() - started < COPIES_WAIT_LIMIT_US {
                    sys::sceKernelDelayThread(20);
                }
                nativeres_core::phase::leave(previous);
                timing.syncs.copies_wait_us += (sys::now_us() - started) as u32;
            }
            note_walk_reads();
            ring.set_handled(state.reader.consumed());
            if matches!(event.event_type, 1..=3) {
                timing.syncs.walk_us += (sys::now_us() - handle_start) as u32;
                timing.syncs.stream_wait_us += recorder_thread::producer_waited_us().wrapping_sub(stream_waited_before);
            }
            if !completed {
                continue;
            }

            COMPLETED_FRAME_COUNT.store(state.capture.frames_completed(), Ordering::Relaxed);
            // The same picture again: the last frame stays the newest one.
            let repeated = repeats.repeats(state.last_frame.commands, state.last_frame.displayed);
            if repeated {
                REPEATED_FLIPS.fetch_add(1, Ordering::Relaxed);
            } else {
                PICTURE_FRAME_COUNT.store(state.capture.frames_completed(), Ordering::Release);
            }
            if state.capture.waiting_for_ge_state() {
                ge_state_frames += 1;
            }
            let now = sys::now_us();
            timing.vita_time_us += now - start_time;
            start_time = now;
            let newest = ring.event(ring.header().write_count.wrapping_sub(1) % event_ring::CAPACITY);
            timing.behind_us = newest.psp_time_us.wrapping_sub(event.psp_time_us).min(10_000_000);
            if recording && RAW_HASH.load(Ordering::Relaxed) {
                // Safe: the capture thread, the frame complete, before its publish.
                let frame = unsafe { frames::building() };
                RECORDED_HASH.store(frame.raw_draw_hash(), Ordering::Relaxed);
                let parts = frame.raw_draw_hash_parts();
                for (slot, part) in RECORDED_PARTS.iter().zip(parts) {
                    slot.store(part as u32, Ordering::Relaxed);
                }
                RECORDED_HASH_FRAME.store(frame.frame_number, Ordering::Relaxed);
                note_captured_ram(frame);
            }
            if recording && SKIN_WATCH.load(Ordering::Relaxed) {
                // Safe: as above.
                let frame = unsafe { frames::building() };
                let (edge, draw, triangles) = frame.longest_skinned_edge();
                SKIN_EDGE.store(edge.to_bits(), Ordering::Relaxed);
                SKIN_DRAW.store(draw, Ordering::Relaxed);
                SKIN_TRIANGLES.store(triangles, Ordering::Relaxed);
            }
            // Before the frame's VRAM plan, which goes by it.
            if NARROW_SOON.load(Ordering::Relaxed) {
                state.vram.note_frame_time(event.psp_time_us.wrapping_sub(timing.last_flip_psp_time));
            }
            // The log line's VRAM counts as the frame left them (the gate takes
            // `missing`, the next plan sets `capture_blocks`; both come first).
            let vram_counts = (state.vram.capture_blocks(), state.vram.missing(), state.vram.first_missing());
            if recording {
                let frame = frames::building();
                CAPTURED_FRAME_NUMBER.store(frame.frame_number, Ordering::Relaxed);
                // A frame that lost events can lack whole display lists (it
                // showed as a black flash), and one that read VRAM not
                // copied yet lacks what is there: keep showing the last one.
                let missing = state.vram.take_missing();
                // A walk that stopped at a bad address or ran away lacks the
                // rest of its list (MTX's attract demo: the logo and menu
                // overlay at the end; the list had changed under a late
                // walk): held back too, but at most frame_gate::MAX_HELD_BACK in
                // a row, so a game that always ends that way still shows.
                // A frame whose GE sync the plugin gave up waiting in (the
                // game rewrote what the walk read: torn) is never shown.
                let stopped_early = state.last_frame.bad_addresses > 0 || state.last_frame.endless_lists > 0;
                // After a savestate load: the registers of the time before
                // until the GE's own come (the village's fog in MHF's field).
                let without_ge_state = state.capture.waiting_for_ge_state() && ge_state_frames < ge_state_limit;
                let checks = nativeres_core::frame_gate::FrameChecks {
                    dropped_events: state.last_frame.dropped_events,
                    missing_vram: missing,
                    stopped_early,
                    without_ge_state,
                    sync_timeouts: (timeouts_at_start, ring.header().sync_timeouts),
                };
                if gate.should_show(&checks) && !repeated {
                    // Published first, the bookkeeping after it (the next
                    // VRAM plan, a dump, the log line: ~0.45 ms in MHF's
                    // quest), so the display has the frame that much sooner.
                    // The published frame is only read below, and the
                    // producer writes its slot again only two publishes on
                    // (frames.rs, triple buffer).
                    let published: *const Frame = frame;
                    debug_hooks::call(debug_hooks::Point::FrameEnd, 7, 0);
                    PLAN_COMING.store(true, Ordering::Relaxed);
                    frames::publish();
                    // Safe: see above; no reference to the building frame is
                    // used after the publish.
                    let frame = unsafe { &*published };
                    note_copy_reads(Some(frame.frame_number));
                    state.request_vram(Some(frame));
                    PLAN_COMING.store(false, Ordering::Release);
                    ext::dump_finish(state, frame);
                } else {
                    note_copy_reads(None);
                    state.request_vram(Some(frame));
                    ext::dump_finish(state, frame);
                    if checks.sync_timeouts.0 != checks.sync_timeouts.1 {
                        TORN_FRAMES.fetch_add(1, Ordering::Relaxed);
                    }
                    frame.clear();
                }
            } else if skipping {
                // Walked, not recorded: keep the VRAM requests (forgetting
                // them made every recorded frame after a skipped one read
                // uncopied VRAM, and it was never shown).
                state.vram.take_missing();
                state.request_vram_keeping_ranges();
            } else {
                state.vram.take_missing();
                state.request_vram(None);
            }
            // The frame's walk is done: no more waits for the plugin to hurry.
            end_walk_waits();
            log_frame(state, &mut timing, &event, recording, &ring.header(), vram_counts);
            // The walk missed commands the GE ran: get the GE's registers.
            // (Again if an earlier request went unanswered past its limit.)
            let request_open = state.capture.waiting_for_ge_state() && ge_state_frames < ge_state_limit;
            if state.last_frame.walk_stopped_early() && !request_open {
                ring.request_ge_state();
                state.capture.expect_ge_state();
                ge_state_frames = 0;
                ge_state_limit = MAX_REPAIR_FRAMES;
            }
            // Behind the game (recording took longer than its frame): walk
            // the frames that are already over without recording them, and
            // record the newest (RingReader::newer_frame_waiting).
            // A requested dump is recorded anyway.
            let wanted = have_frames && renderer_enabled();
            recording = wanted && (ext::dump_requested() || !state.reader.newer_frame_waiting(&ring));
            timeouts_at_start = ring.header().sync_timeouts;
            state.frame_walk = FrameWalk { timeouts: timeouts_at_start, started_us: 0, behind_us: 0 };
            skipping = wanted && !recording;
            ext::dump_start(state, recording);
            // Stage C: the board names the frame slot the next frame is
            // recorded into, before its first checkpoint (`early_frame`).
            if let Some(board) = early_board() {
                if recording {
                    let bases = state.capture.early_frame_bases();
                    // Safe: the capture thread; only the pointer is kept.
                    let slot = unsafe { frames::building() } as *mut Frame;
                    board.set_frame(slot, state.capture.frames_completed(), bases);
                } else {
                    board.set_frame(core::ptr::null_mut(), 0, nativeres_core::early_frame::FrameBases::NONE);
                }
            }
        }
        timing.vita_time_us += sys::now_us() - start_time;

        if log::waiting() >= log::FLUSH_THRESHOLD {
            log::flush();
        }
        nativeres_core::phase::enter(nativeres_core::phase::IDLE);
        sys::sceKernelDelayThread(POLL_INTERVAL_US);
    }
}

/// Starts the log writer, our options thread and the capture thread
/// (plugin.rs, when Adrenaline starts its own threads).
pub fn start() {
    log::start_writer();
    crate::options::start();
    // Safe: plain system calls with valid arguments.
    unsafe {
        let thread = sys::sceKernelCreateThread(
            b"NativeResCapture\0".as_ptr(),
            capture_thread,
            PRIORITY,
            STACK_SIZE,
            0,
            0,
            core::ptr::null_mut(),
        );
        sys::note_thread(thread);
        if thread >= 0 {
            sys::sceKernelStartThread(thread, 0, core::ptr::null_mut());
        }
    }
}

/// For `dump_file`: the memory view that reads a dumped frame's textures.
pub fn texture_memory(state: &mut CaptureState) -> BlockCache<'_, VitaBlocks<'_>, CAPTURE_BLOCKS> {
    state.memory(false)
}
