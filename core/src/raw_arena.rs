//! GPU memory for raw PSP vertices: runs the GPU reads in the PSP's own
//! layout.
//!
//! Instead of decoding a 3D run's vertices into `FrameVertex`es, the
//! recorder copies its bytes here as they are, and the display draws them
//! with a vertex program whose attribute formats read the PSP fields
//! (nativeres_raw_v.cg). Nothing is hashed, looked up or decoded on the CPU.
//!
//! The arena is a ring of bytes in windows of `WINDOW_BYTES`. A raw draw's
//! 16-bit indices (index runs) count vertices from the start of the window
//! its run lies in (`Draw::first_vertex` holds the window's byte offset), so:
//! - a run never crosses a window's end, and starts a whole number of
//!   strides after the window's start (padding of less than one vertex);
//! - a window holds at most 65,536 of the smallest PSP vertices (3 bytes),
//!   so no index reaches 65,536.
//!
//! Runs are written once per frame and never reused: a recorded frame's
//! runs stay untouched for the next `PROTECTED_FRAMES - 1` recorded frames
//! (frames waiting to be shown, shown, or still on the GPU), as the vertex
//! cache protects its runs. If the ring would overwrite them the run goes the
//! old way (counted in `RawStats::full`).

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

/// Whether 3D runs go to the GPU as raw PSP vertices. On by default since
/// 2026-11-09 (after the live checks: MTX
/// race start ~27.4 fps raw vs ~21.8 the old way, 5-minute soak clean).
/// Without a raw arena (no raw vertex program) runs go the old way anyway.
pub static ENABLED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Zero copy (on on the Vita since 2026-11-09, after the race-start A/B
/// and a soak: the display switches it on once
/// it has mapped PSP RAM for the GPU; off here, so the replay never uses it):
/// big raw runs in main RAM aren't copied at all, neither by the copier nor
/// into this arena; the GPU reads them straight from PSP RAM, which the
/// display maps for it (`draw_flags::RAW_PSP_RAM`). The game is still let
/// go at the walk's end (GE sync), so it may rewrite such a run before the
/// GPU reads it: small ranges, which games rewrite (HUD text, copywatch
/// 2026-11-09: 10-30 words), are copied as before (`ZERO_COPY_MIN_BYTES`).
pub static ZERO_COPY: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Whether raw draws whose vertices lie in PSP VRAM are drawn by the GPU
/// straight from the PSP plugin's copy of VRAM (`psp_link::VRAM_COPY_ADDRESS`,
/// which already holds those bytes: the capture reads them there) instead of
/// being copied out of it into this arena by the copier (plan A4).
/// Monster Hunter Freedom keeps its models in VRAM: ~560 copy
/// tasks, ~1 MiB, a frame (the copier ~12.5 ms of a core, the capture's
/// hand-over ~1.6-2 ms of the walk). The GPU reads the copy up to ~70 ms
/// later; the plugin's copy hold keeps that exact (it holds changed bytes of
/// blocks drawn from the copy until the GPU is done with them, and only
/// blocks unchanged for `psp_copy::STABLE_FLIPS` flips are drawn from it:
/// MTX's race rewrites its VRAM lists every frame, those stay copied). On
/// for every game once its title is known (`game_quirks::vram_direct`).
/// Drawn as `draw_flags::RAW_PSP_RAM` at the copy's PSP address. Needs the
/// copy's memory mapped for the GPU (`VRAM_COPY_GPU`). Debug `vramdirect`.
pub static VRAM_DIRECT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Set by the display once the memory of the plugin's VRAM copy is mapped
/// for the GPU.
pub static VRAM_COPY_GPU: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Set when a draw of the frame being recorded was placed in the plugin's
/// copy (`vram_copy_place`); the capture takes it at the frame's end and
/// tells the plugin which frames the GPU reads the copy for (its copy hold,
/// `psp_link::VramRequestTable::reads_frame`, `walk_reads`).
pub static COPY_READS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Whether VRAM spans are drawn from the plugin's copy now.
pub fn vram_direct_active() -> bool {
    VRAM_DIRECT.load(Relaxed) && VRAM_COPY_GPU.load(Relaxed)
}

/// Whether only stable VRAM blocks are drawn from the plugin's copy
/// (`psp_copy::STABLE_FLIPS`): blocks the plugin wrote changed bytes into
/// lately are copied as without `VRAM_DIRECT`, so the plugin never holds the
/// game for them (MTX rewrites two blocks of lists every frame). Debug
/// `stableonly`; off: every block placed, the plugin holds before each.
pub static STABLE_ONLY: AtomicBool = AtomicBool::new(true);

/// The plugin's unstable bits (`psp_copy::BlockStability::bits`), copied
/// by the capture when it hears of a list's enqueue (the plugin marks the
/// blocks it changes at the enqueue before that).
pub static UNSTABLE: [AtomicU32; crate::psp_copy::STABILITY_WORDS] = [const { AtomicU32::new(0) }; crate::psp_copy::STABILITY_WORDS];

/// The blocks the game's own display lists are written into
/// (`psp_copy::ListBlocks`), kept by the capture: spans there are copied, not
/// drawn from the plugin's copy (`LIST_BLOCKS_COPIED`).
pub static LIST_BLOCKS: [AtomicU32; crate::psp_copy::STABILITY_WORDS] = [const { AtomicU32::new(0) }; crate::psp_copy::STABILITY_WORDS];
/// Debug `listblocks` (1, the default); 0: such spans are drawn from the
/// copy as any other, and the plugin holds the game when they change.
pub static LIST_BLOCKS_COPIED: AtomicBool = AtomicBool::new(true);

/// Bumped by the capture at every frame end with the copy hold off: the
/// plugin may then write the copy without stamping the blocks it changes
/// (`psp_copy::BlockStability`). What the display remembers about the copy's
/// bytes (`opaque_memo::SpanMemo`) is only used within one epoch.
pub static COPY_EPOCH: AtomicU32 = AtomicU32::new(0);

/// The blocks the capture's request publishes added to the ranges, which
/// the plugin copies whole without stamping them (`opaque_memo::AddedBlocks`).
pub static ADDED_BLOCKS: crate::opaque_memo::AddedBlocks = crate::opaque_memo::AddedBlocks::new();

/// The plugin's `BlockStability` record as the Vita reads it (its flip clock
/// and per-block change stamps, uncached), 0 if not known (a plugin without
/// one). Set by the capture.
pub static STABILITY_RECORD: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// The VRAM blocks the frame being recorded draws from the copy (bit per
/// `psp_copy::CHECK_BLOCK_BYTES`); the capture takes them at the frame's
/// end for the plugin (`psp_link::VramRequestTable::placed`). Capture thread
/// only.
pub static PLACED_FRAME: [AtomicU32; crate::psp_copy::STABILITY_WORDS] = [const { AtomicU32::new(0) }; crate::psp_copy::STABILITY_WORDS];

/// Where the GPU reads `bytes` of VRAM at `address` (any VRAM segment or
/// mirror) under `VRAM_DIRECT`: the same offset in the plugin's copy, as a
/// physical PSP address; None if off, not all inside VRAM, (with
/// `STABLE_ONLY`) a block of it changed lately, or (with
/// `LIST_BLOCKS_COPIED`) it lies in memory the game writes its lists into.
pub fn vram_copy_place(address: u32, bytes: u32) -> Option<u32> {
    if !vram_direct_active() || bytes == 0 {
        return None;
    }
    let vram = crate::memory::fold_vram_mirror(crate::memory::physical(address));
    let end = vram.checked_add(bytes)?;
    if !(crate::memory::VRAM_START..crate::memory::VRAM_END).contains(&vram) || end > crate::memory::VRAM_END {
        return None;
    }
    let offset = vram - crate::memory::VRAM_START;
    if STABLE_ONLY.load(Relaxed) && !crate::psp_copy::all_stable(|word| UNSTABLE[word].load(Relaxed), offset, bytes) {
        return None;
    }
    if LIST_BLOCKS_COPIED.load(Relaxed) && !crate::psp_copy::all_stable(|word| LIST_BLOCKS[word].load(Relaxed), offset, bytes) {
        return None;
    }
    Some(crate::psp_link::VRAM_COPY_PHYSICAL + offset)
}

/// A span placed by `vram_copy_place` is drawn from the copy: its blocks
/// into `PLACED_FRAME`.
pub fn note_placed(place: u32, bytes: u32) {
    for block in crate::psp_copy::blocks_of(place - crate::psp_link::VRAM_COPY_PHYSICAL, bytes) {
        let word = &PLACED_FRAME[block / 32];
        // Capture thread only: a plain read and write.
        word.store(word.load(Relaxed) | 1 << (block % 32), Relaxed);
    }
}

/// Whether indexed PRIMs keep their indices as raw draws
/// (`recorder::record_raw_converted`: the vertex span copied once, the
/// indices converted into a triangle list) instead of having every corner's
/// vertex gathered into the arena (`recorder::record_raw_gathered`, kept for
/// sparse spans). Monster Hunter Freedom draws everything indexed.
pub static INDEXED_DRAWS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Indexed draws left in place (zero copy) count their corners from the
/// PRIM's vertex address, not from the span's first vertex
/// (`frame_builder`'s `Writer::indexed`): the same vertex for every corner
/// (the address + index x stride either way), but every draw of one vertex
/// buffer then counts from one place, so neighbours of the same state join
/// into one draw (`frame::Geometry::finish_raw_listed_draw`,
/// `finish_raw_memo_draw`; memo strips across a bridge, `index_memo`).
/// Monster Hunter Freedom's world models: each PRIM's span starts a few
/// vertices further into one buffer, ~200 draws a frame that differed only
/// in that. Debug `vertexbase` (default 1); acts at capture time.
pub static VERTEX_BASE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Whether two places of PSP memory the GPU reads in place lie in one
/// block mapped for it: main RAM below the plugin's VRAM copy, or that
/// copy (as the display maps them, `arenas::psp_ram_for_gpu`). A draw that
/// counts from its vertex address (`VERTEX_BASE`) needs that address in its
/// span's block.
pub fn same_gpu_block(a: u32, b: u32) -> bool {
    let copy = crate::psp_link::VRAM_COPY_PHYSICAL;
    let block = |address: u32| {
        let physical = address & 0x1FFF_FFFF;
        if (copy..copy + crate::vram_requests::VRAM_SIZE).contains(&physical) {
            1
        } else if (0x0800_0000..copy).contains(&physical) {
            2
        } else {
            0
        }
    };
    let block_a = block(a);
    block_a != 0 && block_a == block(b)
}

/// Whether the display can draw raw sprites (`draw_flags::RAW_SPRITES`):
/// set once its sprite program exists (nativeres_render.c); without it 3D
/// rectangles stay on the CPU path.
pub static SPRITES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Runs smaller than this are copied even with zero copy on.
pub const ZERO_COPY_MIN_BYTES: u32 = 1024;

/// Whether a raw batch's vertices (`bytes` at `address`, in `format`) are
/// left in PSP RAM for the GPU (`ZERO_COPY`): main RAM (PSP 0x08000000 ..
/// 0x0A000000, not VRAM) and at least `ZERO_COPY_MIN_BYTES`. (Single-weight
/// formats were left out until 2026-11-16: the CPU read their weights to
/// fold a shared one into the matrix; the program skins them now,
/// `raw_blocks`.)
///
/// Not vertices in the display list's own memory (`ListData`), whatever
/// their size, nor those the game works out itself (`worked_out_by_the_game`),
/// nor any of a light frame (`LightFrames`). Capture thread only; whoever
/// acts on it counts the run (`light_frames::note`).
pub fn zero_copy_wanted(address: u32, bytes: u32, format: crate::vertex::VertexFormat) -> bool {
    zero_copy_possible(address, bytes, format) && !light_frames::copies(bytes)
}

/// `zero_copy_wanted` for a run being placed now, which is counted.
pub fn zero_copy_taken(address: u32, bytes: u32, format: crate::vertex::VertexFormat) -> bool {
    let possible = zero_copy_possible(address, bytes, format);
    let wanted = possible && !light_frames::copies(bytes);
    if possible {
        light_frames::note(bytes);
    }
    wanted
}

/// `zero_copy_wanted` in a heavy frame.
pub fn zero_copy_possible(address: u32, bytes: u32, format: crate::vertex::VertexFormat) -> bool {
    ZERO_COPY.load(Relaxed)
        && zero_copy_suits(address, bytes)
        && !(LIST_DATA_COPIED.load(Relaxed) && list_data::holds(address, bytes))
        && !(WORKED_OUT_COPIED.load(Relaxed) && worked_out_by_the_game(format, bytes))
}

/// Debug `floatcopy` (1, the default): vertices the game works out itself
/// are always copied. 0: by their size alone, as before 2026-12-13.
pub static WORKED_OUT_COPIED: AtomicBool = AtomicBool::new(true);

/// The largest run `worked_out_by_the_game` takes for one, in bytes: 2,730
/// vertices of 24 bytes. A bigger one is a model kept in floats.
const MOST_WORKED_OUT: u32 = 64 * 1024;

/// Whether a run looks like vertices the game's CPU writes anew each frame
/// (shadows, trails, glows): float positions with neither normals nor
/// weights. Such a buffer is rewritten for the next frame before the GPU
/// reads it, as the display list's own data is, only its address doesn't tell.
/// Models are kept in 16 bits, or with normals to be lit: in the dumped
/// scenes of six games the runs of 1 KiB and more in this format are Need
/// for Speed Underground Rivals' shadows and neon lights under the cars (one
/// buffer, over 1 KiB as soon as a second car is near: they trailed behind
/// the cars, 2026-12-13) and four draws (6 KiB in all) of MTX Mototrax, so
/// copying them costs a few KiB a frame.
fn worked_out_by_the_game(format: crate::vertex::VertexFormat, bytes: u32) -> bool {
    format.position_format() == 3 && format.normal_format() == 0 && format.weight_format() == 0 && bytes <= MOST_WORKED_OUT
}

/// Debug `lightcopy` (1, the default): a light frame's vertices are all
/// copied. 0: zero copy for them by their size, as before 2026-12-19.
pub static LIGHT_COPIED: AtomicBool = AtomicBool::new(true);

/// The most a frame may leave in PSP RAM to count as light: about 2 ms of
/// the copier's time (10 us a KiB).
const MOST_LIGHT: u32 = 192 * 1024;

/// How many bytes of vertices this frame and the one before could leave in
/// PSP RAM for the GPU. A frame with few of them is light: they are copied,
/// so nothing the game does to them afterwards shows.
///
/// Zero copy is right only for memory the game leaves alone until the GPU
/// has read it, a few frames later. A model is replaced at some point, often
/// by loading the next one over it, and the last frame drawn with the old one
/// then reads the new one's bytes. Neither its format nor its age tells (it
/// is the last frame that breaks). What tells is what there is to lose: the
/// menus that swap models are light (Kenka Bancho's shop: 153 KiB, the
/// product stretched across its window at every change of it), while the
/// scenes zero copy was made for draw 426 KiB (God of War's title) to 20 MiB
/// (Kenka Bancho's streets) from models that stay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightFrames {
    last: u32,
    now: u32,
}

impl LightFrames {
    pub const NONE: LightFrames = LightFrames { last: 0, now: 0 };

    /// Whether a run of `bytes` is copied: the frame before was light, and
    /// this one still is with it (a heavy scene's first frame copies no more
    /// than a light one).
    pub fn copies(&self, bytes: u32) -> bool {
        self.last <= MOST_LIGHT && self.now.saturating_add(bytes) <= MOST_LIGHT
    }

    /// The frame has a run of `bytes` that could stay in PSP RAM.
    pub fn note(&mut self, bytes: u32) {
        self.now = self.now.saturating_add(bytes);
    }

    pub fn frame_end(&mut self) {
        *self = LightFrames { last: self.now, now: 0 };
    }
}

/// The capture's `LightFrames` (capture thread; per thread in tests).
pub mod light_frames {
    use super::{LightFrames, Relaxed, LIGHT_COPIED};
    #[cfg(not(test))]
    use super::AtomicU32;

    #[cfg(not(test))]
    static LAST: AtomicU32 = AtomicU32::new(0);
    #[cfg(not(test))]
    static NOW: AtomicU32 = AtomicU32::new(0);

    #[cfg(not(test))]
    fn get() -> LightFrames {
        LightFrames { last: LAST.load(Relaxed), now: NOW.load(Relaxed) }
    }
    #[cfg(not(test))]
    fn set(frames: LightFrames) {
        LAST.store(frames.last, Relaxed);
        NOW.store(frames.now, Relaxed);
    }

    #[cfg(test)]
    std::thread_local!(static FRAMES: core::cell::Cell<LightFrames> = const { core::cell::Cell::new(LightFrames::NONE) });
    #[cfg(test)]
    fn get() -> LightFrames {
        FRAMES.get()
    }
    #[cfg(test)]
    fn set(frames: LightFrames) {
        FRAMES.set(frames);
    }

    /// `LightFrames::copies` for the frame being recorded.
    pub fn copies(bytes: u32) -> bool {
        LIGHT_COPIED.load(Relaxed) && get().copies(bytes)
    }

    /// `LightFrames::note` for it.
    pub fn note(bytes: u32) {
        let mut frames = get();
        frames.note(bytes);
        set(frames);
    }

    /// The frame's recording ends.
    pub fn frame_end() {
        let mut frames = get();
        frames.frame_end();
        set(frames);
    }
}

/// Debug `listcopy` (1, the default): vertices in the display list's own
/// memory are always copied. 0: by their size alone, as before 2026-12-12.
pub static LIST_DATA_COPIED: AtomicBool = AtomicBool::new(true);

/// The memory of the frame's display list being walked, as far as it
/// holds data the list jumps over: what sceGuGetMemory gives a game for
/// vertices it works out anew each frame (a JUMP, the bytes, then the
/// commands using them). The game writes its next lists there, so vertices in
/// it are copied, whatever their size: the GPU reads PSP RAM only when the
/// display draws the frame, up to ~100 ms later. Need for Speed Underground
/// Rivals' lamps (one draw, 24 bytes a vertex) were read from a later frame
/// as soon as eleven or more made 1 KiB (`ZERO_COPY_MIN_BYTES`): glows jumped
/// or went missing while driving (2026-12-12). Lists nested deeper don't
/// count (`display_list` `OWN_DATA_DEPTH`): games keep models there, their
/// vertices next to their list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListData {
    start: u32,
    end: u32,
}

/// The most a list jumps over as data of its own, and the most commands
/// between two such places of one list, in bytes.
const MOST_LIST_DATA: u32 = 256 * 1024;

impl ListData {
    pub const NONE: ListData = ListData { start: 0, end: 0 };

    /// The list jumps from `from` to `to`: forward over data of its own, or
    /// to another piece of it (then nothing is known to lie there yet).
    pub fn jumped(&mut self, from: u32, to: u32) {
        let (from, to) = (crate::memory::physical(from), crate::memory::physical(to));
        if to <= from || to - from > MOST_LIST_DATA {
            return;
        }
        let goes_on = from >= self.end && from - self.end <= MOST_LIST_DATA && self.end != 0;
        if !goes_on {
            self.start = from;
        }
        self.end = to;
    }

    /// Whether some of the `bytes` bytes at `address` lie there.
    pub fn holds(&self, address: u32, bytes: u32) -> bool {
        let address = crate::memory::physical(address);
        address < self.end && address.saturating_add(bytes) > self.start
    }
}

/// The walk's `ListData` (capture thread; per thread in tests).
pub mod list_data {
    use super::ListData;
    #[cfg(not(test))]
    use super::{AtomicU32, Relaxed};

    #[cfg(not(test))]
    static START: AtomicU32 = AtomicU32::new(0);
    #[cfg(not(test))]
    static END: AtomicU32 = AtomicU32::new(0);

    #[cfg(not(test))]
    fn get() -> ListData {
        ListData { start: START.load(Relaxed), end: END.load(Relaxed) }
    }
    #[cfg(not(test))]
    fn set(data: ListData) {
        START.store(data.start, Relaxed);
        END.store(data.end, Relaxed);
    }

    #[cfg(test)]
    std::thread_local!(static DATA: core::cell::Cell<ListData> = const { core::cell::Cell::new(ListData::NONE) });
    #[cfg(test)]
    fn get() -> ListData {
        DATA.get()
    }
    #[cfg(test)]
    fn set(data: ListData) {
        DATA.set(data);
    }

    /// `ListData::jumped` for the list walked now.
    pub fn jumped(from: u32, to: u32) {
        let mut data = get();
        data.jumped(from, to);
        set(data);
    }

    /// `ListData::holds` for it.
    pub fn holds(address: u32, bytes: u32) -> bool {
        get().holds(address, bytes)
    }
}

/// `zero_copy_wanted` without the switch.
fn zero_copy_suits(address: u32, bytes: u32) -> bool {
    in_main_ram(address, bytes) && bytes >= ZERO_COPY_MIN_BYTES
}

fn in_main_ram(address: u32, bytes: u32) -> bool {
    let physical = address & 0x1FFF_FFFF;
    (0x0800_0000..0x0A00_0000).contains(&physical) && physical.checked_add(bytes).is_some_and(|end| end <= 0x0A00_0000)
}

/// Whether a raw run that a GE block transfer uploaded this frame is drawn
/// from the transfer's source in main RAM (`ZERO_COPY`), whatever its size:
/// God of War streams its models' sub-lists and vertices from RAM into VRAM
/// (~1.4 MiB of 150-byte runs per frame in the game, 2026-11-22), which
/// filled the arena (6 frames x 1.4 MiB) and sent thousands of draws to the
/// CPU. Small runs stay copied elsewhere because games rewrite small RAM
/// ranges (HUD text); an upload's source is the data the GE copied from.
pub fn zero_copy_upload_wanted(source: u32, bytes: u32) -> bool {
    ZERO_COPY.load(core::sync::atomic::Ordering::Relaxed) && in_main_ram(source, bytes)
}

/// Bytes per window: 65,536 vertices of the smallest PSP vertex (an 8-bit
/// position without anything else, 3 bytes).
pub const WINDOW_BYTES: u32 = 65_536 * 3;

/// Recorded frames whose runs stay put (the current one included) under
/// `Protection::Recent`. The vertex cache keeps 6
/// (`vertex_cache::PROTECTED_FRAMES`): the frame being recorded, the newest
/// finished one, the one shown, the one before it on the GPU, and room to
/// spare. The same here.
pub const PROTECTED_FRAMES: usize = 6;

/// Whether the runs stay put only as long as the display may still read them
/// (`Protection::From`, the display's report `report_display_use`), instead
/// of for the last `PROTECTED_FRAMES` recorded frames (false). On by default
/// since 2026-11-30: Monster Hunter Freedom's quest fields copy ~1,050 KiB of
/// raw runs a frame, so six frames (~6.2 MiB) didn't fit the 6 MiB arena:
/// every sixth frame sent ~300 runs to the CPU path and took 83 ms instead of
/// ~30. The display holds three or four recorded frames at a time.
pub static FOLLOW_DISPLAY: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The display's report (`report_display_use`): the newest recorded frame it
/// took and the oldest one it, or the GPU, may still read
/// (`Frame::frame_number`s). Two words, no 64-bit atomics on the Vita: a read
/// between two reports may mix them, which is safe: the oldest frame only
/// moves forward and any oldest the display ever reported is still at or
/// before every frame it reads now; the taken frame only chooses between
/// the rules.
static DISPLAY_TAKEN: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
static DISPLAY_OLDEST: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
/// Set with the first report: before it, the two words mean nothing.
static DISPLAY_REPORTED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Display thread: it took recorded frame `taken` (the one it draws or keeps
/// showing), and `oldest` is the oldest recorded frame whose runs it or the
/// GPU may still read (`DisplayUse::oldest_in_use`).
pub fn report_display_use(taken: u32, oldest: u32) {
    use core::sync::atomic::Ordering;
    DISPLAY_OLDEST.store(oldest, Ordering::Release);
    DISPLAY_TAKEN.store(taken, Ordering::Release);
    DISPLAY_REPORTED.store(true, Ordering::Release);
}

/// How long a recorded frame's runs stay put (`RawArena::next_frame_with`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    /// The last `PROTECTED_FRAMES` recorded frames, `finished` (the
    /// `Frame::frame_number` of the frame just recorded) included.
    Recent { finished: u32 },
    /// From recorded frame `oldest` on: the display, or the GPU, may still
    /// read it and every frame after it. Frame `finished`, just recorded and
    /// not yet handed over, is always kept.
    From { finished: u32, oldest: u32 },
}

/// The capture thread at the end of recording frame `finished`: how long
/// the runs stay put. `From` the display's oldest frame in use when
/// `FOLLOW_DISPLAY` is on and the display keeps taking frames; else
/// `Recent`. A display that took none of the last `PROTECTED_FRAMES` frames
/// (renderer off, a movie, no report yet, a new game's frame numbers) isn't
/// drawing them: the old rule then, so runs don't pile up and go to the CPU.
pub fn protection(finished: u32) -> Protection {
    use core::sync::atomic::Ordering;
    if !FOLLOW_DISPLAY.load(Ordering::Relaxed) || !DISPLAY_REPORTED.load(Ordering::Acquire) {
        return Protection::Recent { finished };
    }
    let taken = DISPLAY_TAKEN.load(Ordering::Acquire);
    let oldest = DISPLAY_OLDEST.load(Ordering::Acquire);
    protection_from_report(finished, taken, oldest)
}

/// `protection` for a display report of frames `taken` and `oldest`.
fn protection_from_report(finished: u32, taken: u32, oldest: u32) -> Protection {
    let behind = finished.wrapping_sub(taken) as i32;
    if !(0..PROTECTED_FRAMES as i32).contains(&behind) {
        return Protection::Recent { finished };
    }
    Protection::From { finished, oldest }
}

/// Recorded frames whose start the arena remembers for `Protection::From`.
/// The display holds 3-4 (newest taken, the one before on the GPU); a
/// frame older than this keeps the protection where it is.
const STARTS: usize = 16;

/// Display drawings whose recorded frame `DisplayUse` remembers: more than
/// can be on the GPU at once (`frame_pool::fence_frame` keeps it to 2-3).
const DRAWINGS: usize = 8;

/// The display thread's view of which recorded frames it still reads
/// (`report_display_use`): the frame it took last, and the frames of its
/// recent drawings until the GPU has finished them.
pub struct DisplayUse {
    /// (display frame `render_count`, recorded `Frame::frame_number`) of
    /// the last drawings, oldest first.
    drawings: [(u32, u32); DRAWINGS],
    count: usize,
    /// An unfinished drawing was pushed out of `drawings`: the oldest frame
    /// in use is unknown until a newer drawing is known finished.
    lost: bool,
}

impl DisplayUse {
    pub const fn new() -> Self {
        DisplayUse { drawings: [(0, 0); DRAWINGS], count: 0, lost: false }
    }

    /// Display frame `render_count` draws recorded frame `frame`.
    pub fn drawing(&mut self, render_count: u32, frame: u32) {
        if self.count == DRAWINGS {
            self.drawings.copy_within(1.., 0);
            self.count -= 1;
            self.lost = true;
        }
        self.drawings[self.count] = (render_count, frame);
        self.count += 1;
    }

    /// The GPU has finished every display frame up to `finished` (the newest
    /// one whose segment is done, `frame_pool`; GXM finishes scenes in the
    /// order they were submitted, so the older ones too). Forgets them.
    pub fn gpu_finished(&mut self, finished: u32) {
        let newest = self.drawings[..self.count].iter().rposition(|&(render, _)| finished.wrapping_sub(render) as i32 >= 0);
        if let Some(index) = newest {
            self.drawings.copy_within(index + 1..self.count, 0);
            self.count -= index + 1;
            self.lost = false;
        }
    }

    /// For the PSP plugin's copy hold (`psp_link::VramRequestTable::
    /// done_frame`): the newest recorded frame such that it and every one
    /// before it is finished on the GPU and won't be drawn again, with
    /// `taken` the frame the display holds now and `pending` whether it
    /// still draws it (just taken, or waiting for textures). Unlike
    /// `oldest_in_use`, a taken frame already drawn and finished is done:
    /// the display shows its target again without reading the frame
    /// (only a debug redraw of a paused game reads it, and a paused game
    /// changes nothing). None while unknown (`lost`).
    pub fn copy_done(&self, taken: u32, pending: bool) -> Option<u32> {
        if self.lost {
            return None;
        }
        let older = |a: u32, b: u32| if b.wrapping_sub(a) as i32 >= 0 { a } else { b };
        let unfinished = self.drawings[..self.count].iter().map(|&(_, frame)| frame).chain(pending.then_some(taken)).reduce(older);
        Some(unfinished.map_or(taken, |oldest| oldest.wrapping_sub(1)))
    }

    /// The oldest recorded frame still read, with `taken` the frame the
    /// display holds now (drawn next, or shown again: redraws, pauses).
    /// None while it is unknown (`lost`).
    pub fn oldest_in_use(&self, taken: u32) -> Option<u32> {
        if self.lost {
            return None;
        }
        let older = |a: u32, b: u32| if b.wrapping_sub(a) as i32 >= 0 { a } else { b };
        Some(self.drawings[..self.count].iter().fold(taken, |oldest, &(_, frame)| older(oldest, frame)))
    }
}

impl Default for DisplayUse {
    fn default() -> Self {
        Self::new()
    }
}

/// Raw runs of the current recorded frame, for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawStats {
    /// Runs copied into the arena.
    pub runs: u32,
    /// Their bytes (padding included).
    pub bytes: u32,
    /// Runs that didn't fit (recent frames still use the space).
    pub full: u32,
    /// Of all raw runs: lit by the GPU with lights (`raw_vertex::lighting::LIGHTS`).
    pub lit: u32,
    /// Runs left in PSP RAM (zero copy, not in `runs`) and their bytes.
    pub psp_ram: u32,
    pub psp_ram_bytes: u32,
    /// Indexed raw runs: with their indices converted
    /// (`recorder::record_raw_converted`), and gathered vertex by vertex
    /// (`record_raw_gathered`: the switch off, or a sparse span).
    pub converted: u32,
    pub gathered: u32,
    /// Where the arena stood when a run didn't fit: its length, head and
    /// oldest protected position (KiB, positions modulo 4 GiB) and frame.
    pub full_at: [u32; 4],
    /// KiB of runs that stay put after the frame (head to the oldest
    /// protected position, `next_frame_with`): what the frames the display
    /// may still read hold.
    pub kept: u32,
}

/// Where a run was put: its byte offset in the arena and the window it
/// lies in (byte offset of the window's start). Its first vertex is number
/// `(offset - window) / stride` of the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub offset: u32,
    pub window: u32,
}

impl Placed {
    /// The run's first vertex, counted from its window's start.
    pub fn first_vertex(&self, stride: u32) -> u32 {
        (self.offset - self.window) / stride
    }
}

pub struct RawArena {
    /// GPU memory on the Vita (read by the GPU, written only here).
    bytes: &'static mut [u8],
    /// Where the next run goes, as a position that only grows: the byte
    /// offset is `head % len` (the length is a whole number of windows, so
    /// windows start at the same positions in every lap).
    head: u64,
    /// The head at the start of each of the last `PROTECTED_FRAMES` recorded
    /// frames: `frame_starts[frame % PROTECTED_FRAMES]`.
    frame_starts: [u64; PROTECTED_FRAMES],
    /// Counts recorded frames (`next_frame`).
    frame: u64,
    pub stats: RawStats,
    /// Why the last raw draw the recorder turned down was turned down
    /// (`recorder::fallback`: arena or tables full, unreadable, other); set
    /// by the recorder as a draw passes each step, read when it falls back.
    pub refusal: usize,
    /// The head before the newest reservation and the bytes it added
    /// (`undo_last`; 0 bytes: nothing to undo). Plain numbers, not an
    /// `Option`: zeroed memory must read as "no arena" for an
    /// `Option<RawArena>` (`Capture::init_zeroed`), and a nested `Option`
    /// once gave the compiler another way to tell `None` apart.
    last_head: u64,
    last_added: u32,
    /// The newest reservation's length (`last_position`).
    last_length: u32,
    /// The window the head is in (its start position; the head may stand at
    /// its very end) and that start's byte offset in the arena: kept up to
    /// date as runs are reserved, so `reserve` needs no 64-bit division (the
    /// A9 has no divide instruction; `% len` and `/ WINDOW_BYTES` on u64 were
    /// two `__aeabi_uldivmod` calls per run, ~600 cycles with the rest).
    window_start: u64,
    window_offset: u32,
    /// The window state before the newest reservation (`undo_last`).
    last_window_start: u64,
    last_window_offset: u32,
    /// The oldest position no run may overwrite, worked out once per frame
    /// (`next_frame_with`). Only ever moves forward.
    protected: u64,
    /// (`Frame::frame_number`, start position) of the last `STARTS`
    /// recorded frames, oldest first (`Protection::From`).
    starts: [(u32, u64); STARTS],
    starts_count: usize,
    /// The head when the frame being recorded began.
    current_start: u64,
    /// This arena's number among those made (`last_position`; 16 bits).
    epoch: u32,
}

/// Arenas made so far (`RawArena::epoch`).
static EPOCHS: AtomicU32 = AtomicU32::new(0);

impl RawArena {
    /// An empty arena over `bytes` (its length rounded down to whole
    /// windows; at least one window).
    pub fn new(bytes: &'static mut [u8]) -> RawArena {
        let length = bytes.len() / WINDOW_BYTES as usize * WINDOW_BYTES as usize;
        assert!(length > 0, "the raw arena needs at least one window ({WINDOW_BYTES} bytes)");
        RawArena {
            bytes: &mut bytes[..length],
            head: 0,
            frame_starts: [0; PROTECTED_FRAMES],
            frame: 0,
            stats: RawStats::default(),
            refusal: 0,
            last_head: 0,
            last_added: 0,
            last_length: 0,
            window_start: 0,
            window_offset: 0,
            last_window_start: 0,
            last_window_offset: 0,
            protected: 0,
            starts: [(0, 0); STARTS],
            starts_count: 0,
            current_start: 0,
            epoch: (EPOCHS.fetch_add(1, Relaxed).wrapping_add(1)) & 0xFFFF,
        }
    }

    /// The arena's first byte: the recorder thread writes the tiles of curve
    /// jobs into room the capture thread reserved for them
    /// (`FrameBuilder::curve_room`, `recorder::record_curve_job`).
    pub fn base(&mut self) -> *mut u8 {
        self.bytes.as_mut_ptr()
    }

    /// Gives the newest reservation's room back (its run couldn't be read:
    /// `frame_builder`). Nothing if there was none since the last undo.
    pub fn undo_last(&mut self) {
        if self.last_added > 0 {
            self.head = self.last_head;
            self.window_start = self.last_window_start;
            self.window_offset = self.last_window_offset;
            self.stats.bytes -= self.last_added;
            self.stats.runs -= 1;
            self.last_added = 0;
        }
    }

    /// The arena's bytes, for the frame (`Frame::raw_vertices`).
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }

    /// A recorded frame is finished: its runs stay put for the next
    /// `PROTECTED_FRAMES - 1` frames. Returns its statistics.
    pub fn next_frame(&mut self) -> RawStats {
        let finished = self.frame as u32;
        self.next_frame_with(Protection::Recent { finished })
    }

    /// A recorded frame is finished: its runs stay put as `protection` says.
    /// Returns its statistics.
    pub fn next_frame_with(&mut self, protection: Protection) -> RawStats {
        let finished = match protection {
            Protection::Recent { finished } | Protection::From { finished, .. } => finished,
        };
        if self.starts_count == STARTS {
            self.starts.copy_within(1.., 0);
            self.starts_count -= 1;
        }
        self.starts[self.starts_count] = (finished, self.current_start);
        self.starts_count += 1;
        self.current_start = self.head;
        self.last_added = 0;
        self.frame += 1;
        self.frame_starts[(self.frame % PROTECTED_FRAMES as u64) as usize] = self.head;
        let from = match protection {
            Protection::Recent { .. } => Some(self.protected_from()),
            Protection::From { finished, oldest } => self.start_of(finished, oldest),
        };
        // Never back: room past the old mark may hold new runs already.
        if let Some(from) = from {
            self.protected = self.protected.max(from);
        }
        self.stats.kept = ((self.head - self.protected) / 1024) as u32;
        core::mem::take(&mut self.stats)
    }

    /// Where the runs of recorded frame `oldest` (or of the first recorded
    /// frame after it: numbers of unrecorded frames have no runs) begin,
    /// `finished` being the newest recorded frame. None if `oldest` is older
    /// than the frames remembered: the protection then stays where it is
    /// (it was set for a frame at least as old, the display's reports only
    /// move forward).
    fn start_of(&self, finished: u32, oldest: u32) -> Option<u64> {
        // How far a frame lies before `finished` (negative: after it).
        let age = |frame: u32| finished.wrapping_sub(frame) as i32;
        // A report from before `finished` was handed over can't name a
        // newer frame; if it does, keep `finished` anyway.
        let oldest_age = age(oldest).max(0);
        let starts = &self.starts[..self.starts_count];
        if starts.first().is_none_or(|&(frame, _)| age(frame) < oldest_age) {
            return None;
        }
        // The oldest remembered frame at `oldest` or after it.
        starts.iter().find(|&&(frame, _)| age(frame) <= oldest_age).map(|&(_, start)| start)
    }

    /// The oldest position a run may not overwrite: the start of the oldest
    /// frame still protected. Before `PROTECTED_FRAMES` frames, 0.
    fn protected_from(&self) -> u64 {
        let oldest = self.frame.saturating_sub(PROTECTED_FRAMES as u64 - 1);
        if self.frame < PROTECTED_FRAMES as u64 - 1 {
            return 0;
        }
        self.frame_starts[(oldest % PROTECTED_FRAMES as u64) as usize]
    }

    /// Where the newest reservation begins, as a position that only grows,
    /// tagged with this arena's epoch in the top 16 bits (`holds`: a
    /// position of an arena made before never matches).
    pub fn last_position(&self) -> u64 {
        (self.epoch as u64) << 48 | (self.head - self.last_length as u64)
    }

    /// Whether the `length` bytes reserved at `position` (`last_position`)
    /// still hold what was written there: nothing may overwrite them before
    /// the protection passes them, which happens only at a frame's end
    /// (`next_frame_with`). Curves reuse an earlier room's tiles this way
    /// (`patch::CurveMemo`).
    pub fn holds(&self, position: u64, length: u32) -> bool {
        let (epoch, position) = ((position >> 48) as u32, position & ((1 << 48) - 1));
        epoch == self.epoch && position >= self.protected && position + length as u64 <= self.head
    }

    /// Copies a run of `vertices` vertices of `stride` bytes (`bytes` holds
    /// them, the first one at its start) into the arena. `None` if it
    /// doesn't fit (too big for a window, or recent frames still use the
    /// space).
    pub fn put(&mut self, bytes: &[u8], stride: u32) -> Option<Placed> {
        let (placed, out) = self.reserve(bytes.len() as u32, stride)?;
        out.copy_from_slice(bytes);
        Some(placed)
    }

    /// Room for a run of `length` bytes, `stride` bytes per vertex, placed as
    /// `put` places it; the caller fills all of it. `None` as for `put`.
    pub fn reserve(&mut self, length: u32, stride: u32) -> Option<(Placed, &mut [u8])> {
        if length == 0 || stride == 0 || length > WINDOW_BYTES {
            return None;
        }
        let len = self.bytes.len() as u32;
        let (mut window, mut window_offset) = (self.window_start, self.window_offset);
        // The head lies in this window (or at its very end): a 32-bit
        // distance. The run starts a whole number of strides from the
        // window's start (one 32-bit division, the only one left).
        let into = (self.head - window) as u32;
        let remainder = into % stride;
        let mut start = if remainder != 0 { into + (stride - remainder) } else { into };
        if start as u64 + length as u64 > WINDOW_BYTES as u64 {
            // The next window (the arena is a whole number of them).
            window += WINDOW_BYTES as u64;
            window_offset += WINDOW_BYTES;
            if window_offset == len {
                window_offset = 0;
            }
            start = 0;
        }
        let position = window + start as u64;
        if position + length as u64 - self.protected > len as u64 {
            self.stats.full += 1;
            self.stats.full_at = [len / 1024, (self.head / 1024) as u32, (self.protected / 1024) as u32, self.frame as u32];
            return None;
        }
        let offset = window_offset + start;
        let added = (position + length as u64 - self.head) as u32;
        self.stats.bytes += added;
        self.stats.runs += 1;
        self.last_head = self.head;
        self.last_added = added;
        self.last_length = length;
        self.last_window_start = self.window_start;
        self.last_window_offset = self.window_offset;
        self.head = position + length as u64;
        self.window_start = window;
        self.window_offset = window_offset;
        let placed = Placed { offset, window: window_offset };
        Some((placed, &mut self.bytes[offset as usize..(offset + length) as usize]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vertex::VertexFormat;

    /// `VRAM_DIRECT`: a VRAM span maps to the same offset in the plugin's
    /// copy (any segment, the 0x04200000.. mirrors folded), only whole spans
    /// inside VRAM, nothing while off or unmapped. One test: the statics are
    /// shared by the tests' threads.
    #[test]
    fn vram_spans_map_into_the_plugins_copy() {
        use core::sync::atomic::Ordering::Relaxed;
        let copy = crate::psp_link::VRAM_COPY_PHYSICAL;
        assert_eq!(copy, 0x0BE0_0000);
        VRAM_DIRECT.store(false, Relaxed);
        VRAM_COPY_GPU.store(true, Relaxed);
        assert_eq!(vram_copy_place(0x0410_0000, 64), None, "off");
        VRAM_DIRECT.store(true, Relaxed);
        assert_eq!(vram_copy_place(0x0410_0000, 64), Some(copy + 0x10_0000));
        assert_eq!(vram_copy_place(0x4410_0002, 64), Some(copy + 0x10_0002), "uncached segment, odd start");
        assert_eq!(vram_copy_place(0x0460_0000, 16), Some(copy), "mirror 0x04600000 folded to VRAM's start");
        assert_eq!(vram_copy_place(0x041F_FFF0, 16), Some(copy + 0x1F_FFF0), "up to VRAM's end");
        assert_eq!(vram_copy_place(0x041F_FFF0, 17), None, "past VRAM's end");
        assert_eq!(vram_copy_place(0x0890_0000, 4096), None, "main RAM");
        assert_eq!(vram_copy_place(0x0410_0000, 0), None, "empty");
        // Per-block stability: a span with an unstable block is copied.
        let block = 0x10_0400 / crate::psp_copy::CHECK_BLOCK_BYTES as usize;
        UNSTABLE[block / 32].store(1 << (block % 32), Relaxed);
        assert_eq!(vram_copy_place(0x0410_0000, 0x400), Some(copy + 0x10_0000), "the block before");
        assert_eq!(vram_copy_place(0x0410_03FC, 8), None, "reaches the unstable block");
        STABLE_ONLY.store(false, Relaxed);
        assert_eq!(vram_copy_place(0x0410_03FC, 8), Some(copy + 0x10_03FC), "stableonly 0");
        STABLE_ONLY.store(true, Relaxed);
        UNSTABLE[block / 32].store(0, Relaxed);
        // Vertices inside the game's own lists: copied.
        LIST_BLOCKS[block / 32].store(1 << (block % 32), Relaxed);
        assert_eq!(vram_copy_place(0x0410_03FC, 8), None, "in a block of the game's list");
        LIST_BLOCKS_COPIED.store(false, Relaxed);
        assert_eq!(vram_copy_place(0x0410_03FC, 8), Some(copy + 0x10_03FC), "listblocks 0");
        LIST_BLOCKS_COPIED.store(true, Relaxed);
        LIST_BLOCKS[block / 32].store(0, Relaxed);
        // Placed blocks of the frame.
        note_placed(copy + 0x10_03FC, 8);
        assert_eq!(PLACED_FRAME[block / 32].load(Relaxed), 3 << (block % 32 - 1));
        PLACED_FRAME[block / 32].store(0, Relaxed);
        VRAM_COPY_GPU.store(false, Relaxed);
        assert_eq!(vram_copy_place(0x0410_0000, 64), None, "not mapped");
        VRAM_DIRECT.store(false, Relaxed);
    }

    #[test]
    fn zero_copy_suits_big_runs_in_main_ram() {
        assert!(zero_copy_suits(0x0890_0002, 4096));
        assert!(zero_copy_suits(0x4890_0000, 4096), "uncached address");
        assert!(!zero_copy_suits(0x0890_0000, 512), "small: copied");
        assert!(!zero_copy_suits(0x0410_0000, 4096), "VRAM");
    }

    /// NFS UR's shadows and neon lights under the cars (tests/dumps/nfs_ULES00025/
    /// race-traffic.bin): one buffer at 0x08BA6700, 30 vertices a car, written
    /// anew each frame. One car alone is under 1 KiB, four are not.
    #[test]
    fn vertices_a_game_works_out_itself_are_not_left_in_psp_ram() {
        let shadows = VertexFormat(0x19F); // float u, v, 8888 color, float x, y, z
        assert!(worked_out_by_the_game(shadows, 120 * 24));
        assert!(worked_out_by_the_game(VertexFormat(0x19F | 2 << 11), 120 * 24), "indexed");
        for (model, what) in [(0x112, "16-bit road"), (0x142, "16-bit car with normals"), (0x1FF, "float model with normals"), (0x39F, "skinned")] {
            assert!(!worked_out_by_the_game(VertexFormat(model), 120 * 24), "{what}");
        }
        assert!(!worked_out_by_the_game(shadows, MOST_WORKED_OUT + 1), "a world in floats");
    }

    /// Kenka Bancho's shop: 30 runs, 153 KiB; the product's (0x08FF48E8) is
    /// overwritten by the next product's while the GPU still has to draw it.
    /// Its streets leave 20 MiB in place.
    #[test]
    fn a_light_frames_models_are_copied() {
        let frame = |frames: &mut LightFrames, runs: u32, bytes: u32| {
            let copied = (0..runs)
                .filter(|_| {
                    let copied = frames.copies(bytes);
                    frames.note(bytes);
                    copied
                })
                .count();
            frames.frame_end();
            copied
        };
        let mut frames = LightFrames::NONE;
        for _ in 0..3 {
            assert_eq!(frame(&mut frames, 30, 5_222), 30, "the shop: every run copied");
        }
        // Into the street: no more than a light frame's bytes, then none.
        let first = frame(&mut frames, 400, 52_000);
        assert!(first as u32 * 52_000 <= MOST_LIGHT, "a heavy frame after a light one: {first} runs");
        assert_eq!(frame(&mut frames, 400, 52_000), 0, "the street stays in place");
        // Back in the shop: the second frame knows.
        frame(&mut frames, 30, 5_222);
        assert_eq!(frame(&mut frames, 30, 5_222), 30);
    }

    /// NFS UR's race list (tests/dumps/nfs_ULES00025/race-driving.bin): 28 KiB
    /// at 0x08D4B400 with the lamps' 84 vertices in it, the road far away.
    #[test]
    fn vertices_in_the_lists_own_memory_are_known() {
        let mut data = ListData::NONE;
        assert!(!data.holds(0x0000_0000, 4096), "nothing walked yet");
        data.jumped(0x48B3_1080, 0x48D4_B400); // to the frame's piece: nothing jumped over
        assert!(!data.holds(0x08BA_0000, 4096));
        data.jumped(0x48D4_F570, 0x48D4_FD58); // over the lamps
        assert!(data.holds(0x08D4_F578, 84 * 24));
        assert!(data.holds(0x48D4_F578, 84 * 24), "uncached address");
        data.jumped(0x48D4_FD70, 0x48D5_0078);
        assert!(data.holds(0x08D4_F578, 84 * 24), "still, drawn after the next data");
        assert!(!data.holds(0x0969_3ED0, 36_000), "the road");
        // The next frame's list, in another buffer.
        data.jumped(0x48CE_C1F0, 0x48CE_C500);
        assert!(data.holds(0x08CE_C1F8, 1024));
        assert!(!data.holds(0x08D4_F578, 84 * 24));
        // The same buffer walked again from its start.
        data.jumped(0x48CE_C100, 0x48CE_C180);
        assert!(!data.holds(0x08CE_C1F8, 1024));
    }

    fn arena(windows: usize) -> RawArena {
        let bytes: &'static mut [u8] = Box::leak(vec![0u8; windows * WINDOW_BYTES as usize + 100].into_boxed_slice());
        RawArena::new(bytes)
    }

    /// `reserve` without 64-bit divisions places every run exactly where
    /// the plain formula (head, window = head / WINDOW_BYTES, offset = position
    /// % length) placed it: over laps of the arena, with undos and frame ends
    /// mixed in, and strides 3..=60.
    #[test]
    fn reservations_match_the_plain_formula() {
        struct Model {
            head: u64,
            last: Option<u64>,
            frame_starts: [u64; PROTECTED_FRAMES],
            frame: u64,
        }
        impl Model {
            fn protected(&self) -> u64 {
                if self.frame < PROTECTED_FRAMES as u64 - 1 {
                    return 0;
                }
                self.frame_starts[((self.frame - (PROTECTED_FRAMES as u64 - 1)) % PROTECTED_FRAMES as u64) as usize]
            }
            fn reserve(&mut self, length: u32, stride: u32, len: u64) -> Option<Placed> {
                let (length, w) = (length as u64, WINDOW_BYTES as u64);
                let mut position = self.head;
                let mut window = position / w * w;
                let into = (position - window) % stride as u64;
                if into != 0 {
                    position += stride as u64 - into;
                }
                if position + length > window + w {
                    window += w;
                    position = window;
                }
                if position + length - self.protected() > len {
                    return None;
                }
                self.last = Some(self.head);
                self.head = position + length;
                Some(Placed { offset: (position % len) as u32, window: (window % len) as u32 })
            }
        }
        let mut arena = arena(3);
        let len = arena.bytes().len() as u64;
        let mut model = Model { head: 0, last: None, frame_starts: [0; PROTECTED_FRAMES], frame: 0 };
        let mut seed = 0x1234_5678u32;
        let mut next = |limit: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % limit
        };
        for step in 0..20_000 {
            match next(40) {
                0 => {
                    arena.next_frame();
                    model.frame += 1;
                    model.frame_starts[(model.frame % PROTECTED_FRAMES as u64) as usize] = model.head;
                    model.last = None;
                }
                1 => {
                    arena.undo_last();
                    if let Some(head) = model.last.take() {
                        model.head = head;
                    }
                }
                _ => {
                    let stride = 3 + next(58);
                    let limit = if next(10) == 0 { WINDOW_BYTES } else { 4000 };
                    let length = 1 + next(limit);
                    let got = arena.reserve(length, stride).map(|(placed, _)| placed);
                    assert_eq!(got, model.reserve(length, stride, len), "step {step}: {length} bytes, stride {stride}");
                }
            }
        }
        assert!(model.head > 4 * len, "went round the arena a few times");
    }

    #[test]
    fn runs_start_a_whole_number_of_strides_into_their_window() {
        let mut arena = arena(2);
        let a = arena.put(&[1; 12 * 5], 12).unwrap();
        assert_eq!(a, Placed { offset: 0, window: 0 });
        // A 16-byte format after 60 bytes: padded to 64 (4 strides of 16).
        let b = arena.put(&[2; 16 * 3], 16).unwrap();
        assert_eq!(b.offset, 64);
        assert_eq!(b.first_vertex(16), 4);
        assert_eq!(&arena.bytes()[64..112], &[2; 48][..]);
        // A 20-byte run after byte 112: next multiple of 20 is 120.
        let c = arena.put(&[3; 20], 20).unwrap();
        assert_eq!(c.offset, 120);
        assert_eq!(c.first_vertex(20), 6);
    }

    #[test]
    fn a_run_never_crosses_a_window_and_indices_stay_16_bit() {
        let mut arena = arena(2);
        // Fill the first window up to 6 bytes before its end.
        let fill = WINDOW_BYTES as usize - 6;
        arena.put(&vec![0; fill], 1).unwrap();
        let next = arena.put(&[9; 12], 12).unwrap();
        assert_eq!(next, Placed { offset: WINDOW_BYTES, window: WINDOW_BYTES });
        // The last vertex a window can hold, for the smallest stride, is number 65,535.
        assert_eq!((WINDOW_BYTES - 3) / 3, 65_535);
    }

    #[test]
    fn recent_frames_are_not_overwritten() {
        let mut arena = arena(2);
        let run = vec![7u8; WINDOW_BYTES as usize];
        // One window per frame: the arena holds two frames' runs.
        assert!(arena.put(&run, 4).is_some());
        arena.next_frame();
        assert!(arena.put(&run, 4).is_some());
        arena.next_frame();
        // The third would overwrite frame 0's run, still protected.
        assert!(arena.put(&run, 4).is_none());
        assert_eq!(arena.stats.full, 1);
        // Once frame 0 is older than PROTECTED_FRAMES frames, its space is free again.
        for _ in 0..PROTECTED_FRAMES {
            arena.next_frame();
        }
        assert!(arena.put(&run, 4).is_some());
    }

    #[test]
    fn the_display_report_decides_the_rule() {
        // The display took frame 98 and the GPU still reads 97: from 97.
        assert_eq!(protection_from_report(100, 98, 97), Protection::From { finished: 100, oldest: 97 });
        assert_eq!(protection_from_report(100, 100, 100), Protection::From { finished: 100, oldest: 100 });
        // It took none of the last six (renderer off, a movie): the old rule.
        assert_eq!(protection_from_report(100, 94, 94), Protection::Recent { finished: 100 });
        // A report "from the future" (a new game's frame numbers): the old rule.
        assert_eq!(protection_from_report(3, 5000, 4999), Protection::Recent { finished: 3 });
        // Across the counter's wrap.
        assert_eq!(protection_from_report(1, u32::MAX, u32::MAX - 1), Protection::From { finished: 1, oldest: u32::MAX - 1 });
    }

    #[test]
    fn display_use_keeps_drawings_until_the_gpu_finished_them() {
        let mut use_ = DisplayUse::new();
        assert_eq!(use_.oldest_in_use(10), Some(10), "nothing drawn: the frame held");
        use_.drawing(1, 10);
        use_.drawing(2, 12);
        assert_eq!(use_.oldest_in_use(13), Some(10));
        use_.gpu_finished(1);
        assert_eq!(use_.oldest_in_use(13), Some(12));
        // A redraw of the held frame (pause, `drawonly`): still read.
        use_.gpu_finished(2);
        assert_eq!(use_.oldest_in_use(12), Some(12));
        // A finished frame older than every drawing changes nothing.
        use_.drawing(3, 13);
        use_.gpu_finished(2);
        assert_eq!(use_.oldest_in_use(14), Some(13));
        // Drawings the GPU never reports (no segment) pushed out: unknown
        // until a newer one is known finished.
        for render in 4..4 + DRAWINGS as u32 {
            use_.drawing(render, 20 + render);
        }
        assert_eq!(use_.oldest_in_use(40), None);
        use_.gpu_finished(4 + DRAWINGS as u32 - 1);
        assert_eq!(use_.oldest_in_use(40), Some(40));
    }

    /// The copy hold's `done_frame`: a frame is done once every drawing of
    /// it is finished and the display doesn't still have to draw it.
    #[test]
    fn copy_done_counts_drawn_and_finished_frames() {
        let mut use_ = DisplayUse::new();
        assert_eq!(use_.copy_done(10, false), Some(10), "nothing on the GPU: up to the frame held");
        assert_eq!(use_.copy_done(10, true), Some(9), "frame 10 just taken, not drawn yet");
        use_.drawing(1, 10);
        assert_eq!(use_.copy_done(10, false), Some(9), "frame 10 on the GPU");
        use_.drawing(2, 11);
        assert_eq!(use_.copy_done(12, true), Some(9), "the oldest unfinished drawing decides");
        use_.gpu_finished(1);
        assert_eq!(use_.copy_done(12, true), Some(10));
        use_.gpu_finished(2);
        assert_eq!(use_.copy_done(12, true), Some(11), "12 still to be drawn");
        assert_eq!(use_.copy_done(12, false), Some(12), "12 drawn and finished (or left out)");
        // Frame numbers wrap.
        use_.drawing(3, u32::MAX);
        assert_eq!(use_.copy_done(0, true), Some(u32::MAX - 1));
        // Unknown while drawings were pushed out unfinished.
        for render in 4..4 + DRAWINGS as u32 {
            use_.drawing(render, render);
        }
        assert_eq!(use_.copy_done(20, false), None);
    }

    /// One window of runs per frame in a four-window arena: the old rule
    /// keeps six frames, so the fifth frame doesn't fit; following the
    /// display (it reads the newest two) every frame fits.
    #[test]
    fn following_the_display_frees_the_room_of_frames_it_is_done_with() {
        let run = vec![5u8; WINDOW_BYTES as usize];
        let mut recent = arena(4);
        let fits: Vec<bool> = (0..6u32)
            .map(|frame| {
                let fits = recent.put(&run, 4).is_some();
                recent.next_frame_with(Protection::Recent { finished: frame });
                fits
            })
            .collect();
        assert_eq!(fits, [true, true, true, true, false, false], "the old rule: four frames, then full while six are kept");
        let mut follow = arena(4);
        for frame in 0..40u32 {
            assert!(follow.put(&run, 4).is_some(), "frame {frame}");
            let stats = follow.next_frame_with(Protection::From { finished: frame, oldest: frame.saturating_sub(1) });
            assert!(stats.kept <= 2 * WINDOW_BYTES / 1024, "frame {frame}: kept {} KiB", stats.kept);
        }
    }

    /// `holds` (the curve memo's copies, `patch::CurveMemo`): a room is held
    /// until the protection passes it at a frame's end, and never in another
    /// arena (epoch).
    #[test]
    fn a_room_is_held_until_the_protection_passes_it() {
        let run = vec![5u8; WINDOW_BYTES as usize / 2];
        let mut arena = arena(4);
        arena.put(&run, 4).unwrap();
        let first = arena.last_position();
        assert!(arena.holds(first, run.len() as u32));
        assert!(!arena.holds(first, run.len() as u32 + 4), "past the head");
        let other = super::RawArena::new(Box::leak(vec![0u8; WINDOW_BYTES as usize].into_boxed_slice()));
        assert!(!other.holds(first, 4), "another arena's position");
        // The display reads frames 0.. while the next three are recorded.
        for frame in 0..3u32 {
            arena.put(&run, 4).unwrap();
            arena.next_frame_with(Protection::From { finished: frame, oldest: 0 });
            assert!(arena.holds(first, run.len() as u32), "frame {frame}");
        }
        // Done with frames 0 and 1: their room may be written again.
        arena.next_frame_with(Protection::From { finished: 3, oldest: 2 });
        assert!(!arena.holds(first, run.len() as u32));
        let third = arena.last_position();
        assert!(arena.holds(third, run.len() as u32), "frame 2's last run");
    }

    #[test]
    fn a_frame_the_display_still_reads_is_never_overwritten() {
        let run = vec![5u8; WINDOW_BYTES as usize];
        let mut arena = arena(4);
        // The display stays on frame 2 (paused, or slow GPU).
        for frame in 0..10u32 {
            let fits = arena.put(&run, 4).is_some();
            assert_eq!(fits, frame < 4 + 2, "frame {frame}: frames 2.. hold the whole ring from frame 6 on");
            arena.next_frame_with(Protection::From { finished: frame, oldest: frame.min(2) });
        }
        // It moves on: the room comes back.
        arena.next_frame_with(Protection::From { finished: 10, oldest: 10 });
        assert!(arena.put(&run, 4).is_some());
    }

    #[test]
    fn protection_never_moves_back_and_unknown_frames_keep_it() {
        let mut arena = arena(4);
        for frame in 0..30u32 {
            arena.put(&[1; 4000], 4).unwrap();
            arena.next_frame_with(Protection::From { finished: frame, oldest: frame });
        }
        let protected = arena.protected;
        // A frame older than the history (or a stale report): no change.
        arena.put(&[1; 4000], 4).unwrap();
        arena.next_frame_with(Protection::From { finished: 30, oldest: 2 });
        assert_eq!(arena.protected, protected);
        // An older but remembered frame: no step back either.
        arena.put(&[1; 4000], 4).unwrap();
        arena.next_frame_with(Protection::From { finished: 31, oldest: 25 });
        assert_eq!(arena.protected, protected);
        // Unrecorded frame numbers (gaps): the first recorded frame after.
        let mut gaps = super::RawArena::new(Box::leak(vec![0u8; 2 * WINDOW_BYTES as usize].into_boxed_slice()));
        gaps.put(&[1; 100], 4).unwrap();
        gaps.next_frame_with(Protection::From { finished: 10, oldest: 10 });
        gaps.put(&[1; 100], 4).unwrap();
        gaps.next_frame_with(Protection::From { finished: 13, oldest: 10 });
        assert_eq!(gaps.protected, 0);
        gaps.put(&[1; 100], 4).unwrap();
        gaps.next_frame_with(Protection::From { finished: 14, oldest: 12 });
        assert_eq!(gaps.protected, 100, "frame 12 wasn't recorded: from frame 13's start");
    }

    /// A capture that records frames of random size while a display takes
    /// them late, skips some, redraws the one it holds, and a GPU that
    /// finishes its drawings late and in order: no run ever lands on bytes of
    /// a frame still handed over, held, or on the GPU. (The capture follows
    /// the display's report here whatever its lag; `protection`'s fallback
    /// to the old rule is `the_display_report_decides_the_rule`.)
    #[test]
    fn runs_never_overwrite_frames_in_use() {
        let mut seed = 0x9E37_79B9u32;
        let mut next = |limit: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % limit
        };
        let mut arena = arena(3);
        let len = arena.bytes().len() as u64;
        // (frame number, first position, last position + 1) of each recorded frame.
        let mut frames: Vec<(u32, u64, u64)> = Vec::new();
        let mut display = DisplayUse::new();
        let mut report: Option<(u32, u32)> = None; // (taken, oldest)
        let mut published: Option<u32> = None;
        let mut held: Option<u32> = None;
        let mut on_gpu: Vec<(u32, u32)> = Vec::new(); // (render, frame)
        let (mut render, mut gpu_done, mut number) = (0u32, 0u32, 7u32);
        let (mut fitted, mut full) = (0, 0);
        for _ in 0..4000 {
            let start = arena.head;
            for _ in 0..1 + next(6) {
                let length = 1 + next(70_000);
                match arena.reserve(length, 4) {
                    Some(_) => {
                        fitted += 1;
                        let end = arena.head;
                        let in_use = |frame: u32| published == Some(frame) || held == Some(frame) || on_gpu.iter().any(|&(_, f)| f == frame);
                        for &(frame, first, _) in frames.iter().filter(|&&(frame, ..)| in_use(frame)) {
                            assert!(end <= first + len, "frame {number}'s run overwrote frame {frame}");
                        }
                    }
                    None => full += 1,
                }
            }
            frames.push((number, start, arena.head));
            // The frame's end: protected from the display's last report.
            let protection = match report {
                Some((_, oldest)) => Protection::From { finished: number, oldest },
                None => Protection::From { finished: number, oldest: number },
            };
            arena.next_frame_with(protection);
            // Handed over (a newer one replaces one not taken), or held back.
            if next(6) != 0 {
                published = Some(number);
            }
            // The display: takes the newest and draws it, redraws the one it
            // holds, or does nothing this time; it reports after taking.
            match next(5) {
                0 | 1 => {
                    if let Some(frame) = published.take() {
                        held = Some(frame);
                    }
                }
                _ => {}
            }
            if let Some(frame) = held {
                display.gpu_finished(gpu_done);
                if let Some(oldest) = display.oldest_in_use(frame) {
                    report = Some((frame, oldest));
                }
                if next(3) != 0 {
                    render += 1;
                    display.drawing(render, frame);
                    on_gpu.push((render, frame));
                }
            }
            // The GPU finishes drawings in order, late.
            if gpu_done < render && next(3) == 0 {
                gpu_done += 1 + next(render - gpu_done);
                on_gpu.retain(|&(r, _)| r > gpu_done);
            }
            // Some frame numbers aren't recorded.
            number = number.wrapping_add(1 + next(3) / 2);
        }
        // The model's display lags a lot: the small ring fills about half
        // the time, so both cases are exercised.
        assert!(fitted > 1000 && full > 0, "fitted {fitted}, full {full}");
    }

    #[test]
    fn small_frames_wrap_around_the_ring() {
        let mut arena = arena(2);
        for frame in 0..100u32 {
            let placed = arena.put(&[frame as u8; 30_000], 12).unwrap();
            assert_eq!((placed.offset - placed.window) % 12, 0);
            assert!(placed.offset + 30_000 <= placed.window + WINDOW_BYTES);
            arena.next_frame();
        }
    }
}
