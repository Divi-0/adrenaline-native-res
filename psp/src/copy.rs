//! The VRAM copy (protocol: `nativeres_core::psp_link`; decisions: core
//! `psp_copy`, tested there). Sony's emulator keeps PSP VRAM where the Vita
//! side can't read it; we copy the ranges it lists to the copy area and keep
//! them up to date:
//! - ranges new in the list in full (copy thread, after a flip);
//! - at every list enqueue and GE sync, in the game's thread, the recent
//!   ranges' blocks whose samples changed (games load new graphics where
//!   old ones were, MTX rewrites display lists it keeps in VRAM);
//! - in the copy thread the other ranges' changed blocks, and a rolling
//!   refresh for changes the samples miss.
//!
//! **Why the change check is where it is.** When the game has waited for
//! the GE (sceGeDrawSync / sceGeListSync), VRAM holds exactly what the frame
//! was drawn with, and only then may the game change it. Checking at the
//! flip instead was too late: Final Fantasy draws the menu's last frame,
//! loads the field's graphics into VRAM and only then flips, so the copy
//! already held the field's tiles and that menu frame showed them. At a
//! list's enqueue, before the Vita side hears of it: MTX keeps display lists
//! in VRAM (CALL 0x04155000) and rewrites parts of them while driving; the
//! Vita side walks the lists right after the enqueue (2026-11-09). Games
//! that never sync are checked at the flip (copy thread).
//!
//! **Copy methods (2026-11-09).** Reading VRAM through the uncached address
//! costs ~30 us per KiB in the emulator; while driving in MTX the change
//! check after the GE sync copied ~800 KiB in the game's thread (~25 ms). So
//! the methods are timed once against each other (`probe_copy_methods`) and
//! the fastest that copies correctly is used (core `psp_copy::best_method`).
//!
//! **The copy thread.** Woken at every frame flip; the copy used to run in
//! the flip hook (the game's thread), where the copy of new textures (3.3 ms
//! when Final Fantasy's battle appears) made that frame miss its vblank. The
//! PSP has one CPU: with its low priority the thread only gets the time the
//! game spends waiting (usually for the next vblank). If the game leaves it
//! none, the copy arrives late and the Vita side shows the game's own
//! picture meanwhile (it waits for `copied_generation`). `last_copy_us` is
//! wall time, including time the game took in between.
//!
//! **The hold (`VramRequestTable::hold_active`).** Where the GPU draws
//! vertices straight from this copy (core `raw_arena::VRAM_DIRECT`), it reads
//! it up to ~70 ms after the walk. Changed bytes then go in only after the
//! display reports every frame that drew from the copy finished on the GPU
//! (`hold_for_gpu`); identical bytes are never rewritten (the refresh, the
//! whole copies at the enqueue and new ranges over known blocks compare
//! first). The frame being walked can't be waited for: such writes are
//! counted (`walk_writes`). Only blocks the Vita side may draw from hold
//! (core `psp_copy::hold_needed`): it draws only blocks that got no changed
//! bytes for `STABLE_FLIPS` flips (`STABILITY`), so a block the game
//! rewrites every frame (MTX's race lists) is copied and never holds.
//!
//! **Exact spans (`SPANS`).** Besides the ranges, the Vita side lists small
//! spans (palettes in VRAM, core `vram_requests::SpanRequests`) in our
//! `SPAN_LIST`: copied in full when a generation brings them, and all of
//! them again at every list enqueue (a few KiB), never by samples. Kenka
//! Bancho's palettes sit in its framebuffers' padding: as ranges, the screen
//! pixels around them made the change check copy 300-650 blocks a frame.

use core::ffi::c_void;
use core::ptr::{addr_of, read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering::Relaxed};

use nativeres_core::psp_copy::{
    best_method, cache_line_span, copy_pieces, copy_span, ge_probe_list, hold_needed, reached, BlockStability, CopierWatch, CopyHold, KnownRanges, Refresh,
    StallCopies,
    CACHE_LINE_BYTES, CHECK_BLOCK_BYTES, GE_PROBE_LIST_WORDS, HOLD_TIMEOUT_US, REFRESH_BYTES_PER_FRAME,
};
use nativeres_core::psp_link::{copy_method, SpanTable, VRAM_CACHED, VRAM_COPY_ADDRESS, VRAM_COPY_CACHED_ADDRESS, VRAM_UNCACHED};
use nativeres_core::vram_requests::{VramRange, MAX_RANGES, MAX_SPANS, VRAM_SIZE};

use crate::sys::*;
use crate::{add, get, now_us, set, table, without_interrupts, Global, CHECK_AT_FLIP, COPY_WAKEUP, SYNCED_SINCE_FLIP};

/// The copy method in use.
static METHOD: AtomicU32 = AtomicU32::new(copy_method::WORDS);
/// sceDmacMemcpy (0 = not found).
static DMAC_MEMCPY: AtomicUsize = AtomicUsize::new(0);
type DmacMemcpyFn = unsafe extern "C" fn(to: *mut c_void, from: *const c_void, size: u32) -> i32;

fn dmac_memcpy() -> Option<DmacMemcpyFn> {
    let address = DMAC_MEMCPY.load(Relaxed);
    // Safe: the kernel function's address, of this type.
    (address != 0).then(|| unsafe { core::mem::transmute::<usize, DmacMemcpyFn>(address) })
}

fn uncached_vram(offset: u32) -> *const u32 {
    (VRAM_UNCACHED + offset) as *const u32
}

fn cached_vram(offset: u32) -> *const u32 {
    (VRAM_CACHED + offset) as *const u32
}

fn uncached_copy(offset: u32) -> *mut u32 {
    (VRAM_COPY_ADDRESS + offset) as *mut u32
}

fn cached_copy(offset: u32) -> *mut u32 {
    (VRAM_COPY_CACHED_ADDRESS + offset) as *mut u32
}

// The copies below take an offset and size inside VRAM, multiples of 4
// (`copy_vram` and the probe make sure). Volatile accesses keep each a loop
// of word loads and stores as written (the compiler would make the plain
// ones a memcpy call: that is method MEMCPY).

/// Before reading `size` bytes of VRAM at `from` through the cache: the
/// lines covering them written back and invalidated, so the reads come from
/// VRAM (core `psp_copy::cache_line_span`: the plain invalidate refuses
/// word-aligned ranges).
///
/// Safe to call with any range: the kernel call only maintains the cache.
unsafe fn drop_cached_lines(from: *const u32, size: u32) {
    if get!(verify_copies) & 2 != 0 {
        // Debug `copyverify` bit 1: the old call, for A/Bs.
        sceKernelDcacheInvalidateRange(from.cast(), size);
        return;
    }
    let (start, size) = cache_line_span(from as u32, size);
    sceKernelDcacheWritebackInvalidateRange(start as *const c_void, size);
}

/// After writing `size` bytes of the copy at `to` through the cache: the
/// lines covering them written back, whole (core `psp_copy::
/// cache_line_span`), so the Vita side, which reads the copy uncached, sees
/// all of it.
///
/// Safe to call with any range: the kernel call only maintains the cache.
unsafe fn write_back_copy(to: *mut u32, size: u32) {
    if get!(verify_copies) & 2 != 0 {
        // Debug `copyverify` bit 1: the old call, for A/Bs.
        sceKernelDcacheWritebackRange(to.cast(), size);
        return;
    }
    let (start, size) = cache_line_span(to as u32, size);
    sceKernelDcacheWritebackRange(start as *const c_void, size);
}

/// Word by word, both sides uncached: no cache maintenance needed.
fn copy_words(offset: u32, size: u32) {
    let (from, to) = (uncached_vram(offset), uncached_copy(offset));
    for word in 0..(size / 4) as usize {
        // Safe: inside VRAM and the copy area (see above).
        unsafe { write_volatile(to.add(word), read_volatile(from.add(word))) };
    }
}

/// Word by word through the cached addresses: the cache invalidated
/// before, written back after.
fn copy_cached(offset: u32, size: u32) {
    let (from, to) = (cached_vram(offset), cached_copy(offset));
    // Safe: inside VRAM and the copy area.
    unsafe {
        drop_cached_lines(from, size);
        for word in 0..(size / 4) as usize {
            write_volatile(to.add(word), read_volatile(from.add(word)));
        }
        write_back_copy(to, size);
    }
}

/// Cached, 8 words per step: fewer emulated instructions per word (the
/// emulator's cost is per instruction as much as per memory access).
fn copy_unrolled(offset: u32, size: u32) {
    let (from, to) = (cached_vram(offset), cached_copy(offset));
    let words = (size / 4) as usize;
    // Safe: inside VRAM and the copy area.
    unsafe {
        drop_cached_lines(from, size);
        let mut word = 0;
        while word + 8 <= words {
            let mut eight = [0u32; 8];
            for (i, value) in eight.iter_mut().enumerate() {
                *value = read_volatile(from.add(word + i));
            }
            for (i, value) in eight.iter().enumerate() {
                write_volatile(to.add(word + i), *value);
            }
            word += 8;
        }
        while word < words {
            write_volatile(to.add(word), read_volatile(from.add(word)));
            word += 1;
        }
        write_back_copy(to, size);
    }
}

/// VFPU quad loads and stores, 64 bytes per step, the rest word by word.
/// Only in threads whose VFPU state the kernel saves (`thread_has_vfpu`).
fn copy_vfpu(offset: u32, size: u32) {
    let (from, to) = (cached_vram(offset), cached_copy(offset));
    // Safe: inside VRAM and the copy area; nps_vfpu_copy64 needs 16-byte
    // alignment, checked.
    unsafe {
        drop_cached_lines(from, size);
        let mut done = 0;
        if (from as u32) & 15 == 0 && (to as u32) & 15 == 0 {
            nps_vfpu_copy64(from, to, size / 64);
            done = size / 64 * 64;
        }
        for word in (done / 4) as usize..(size / 4) as usize {
            write_volatile(to.add(word), read_volatile(from.add(word)));
        }
        write_back_copy(to, size);
    }
}

/// Cached, the kernel's memcpy.
fn copy_memcpy(offset: u32, size: u32) {
    let (from, to) = (cached_vram(offset), cached_copy(offset));
    // Safe: inside VRAM and the copy area.
    unsafe {
        drop_cached_lines(from, size);
        memcpy(to.cast(), from.cast(), size as usize);
        write_back_copy(to, size);
    }
}

/// The last thread asked whether it has the VFPU, and the answer (the
/// game's thread at its GE syncs, the copy thread).
static VFPU_THREAD: Global<(SceUID, bool)> = Global::new((-1, false));

fn thread_has_vfpu() -> bool {
    // Safe: plain kernel calls; the cache is two words, and a thread
    // switch in between only costs another lookup (as in the C plugin).
    unsafe {
        let thread = sceKernelGetThreadId();
        let known = VFPU_THREAD.get();
        if thread != known.0 {
            let mut info: ThreadInfo = core::mem::zeroed();
            info.size = core::mem::size_of::<ThreadInfo>() as u32;
            let vfpu = sceKernelReferThreadStatus(thread, &mut info) >= 0 && info.attr & THREAD_ATTR_VFPU != 0;
            *known = (thread, vfpu);
        }
        known.1
    }
}

/// Copies with `method`; false if it couldn't.
fn copy_with(method: u32, offset: u32, size: u32) -> bool {
    match method {
        copy_method::CACHED => copy_cached(offset, size),
        copy_method::UNROLLED => copy_unrolled(offset, size),
        copy_method::VFPU => {
            if !thread_has_vfpu() {
                return false;
            }
            copy_vfpu(offset, size)
        }
        copy_method::MEMCPY => copy_memcpy(offset, size),
        copy_method::DMA_CACHED => {
            let Some(dmac) = dmac_memcpy() else { return false };
            let (from, to) = (cached_vram(offset), cached_copy(offset));
            // Safe: inside VRAM and the copy area.
            return unsafe {
                let (start, lines) = cache_line_span(to as u32, size);
                sceKernelDcacheWritebackInvalidateRange(start as *const c_void, lines);
                dmac(to.cast(), from.cast(), size) >= 0
            };
        }
        copy_method::DMA => {
            let Some(dmac) = dmac_memcpy() else { return false };
            // Safe: as above.
            return unsafe { dmac(uncached_copy(offset).cast(), uncached_vram(offset).cast(), size) >= 0 };
        }
        _ => copy_words(offset, size),
    }
    true
}

/// Whether the copy of `size` bytes at `offset` equals VRAM (both read
/// uncached, as the Vita side sees the copy).
fn copy_matches(offset: u32, size: u32) -> bool {
    let (vram, copy) = (uncached_vram(offset), uncached_copy(offset));
    // Safe: inside VRAM and the copy area.
    (0..(size / 4) as usize).all(|word| unsafe { read_volatile(vram.add(word)) == read_volatile(copy.add(word)) })
}

/// The probe copies the top 64 KiB, which games rarely draw into (VRAM
/// there may change while we copy: a method only counts as wrong if a
/// second try also differs).
const PROBE_OFFSET: u32 = VRAM_SIZE - 0x10000;
const PROBE_BYTES: u32 = 0x10000;
const NID_DMAC_MEMCPY: u32 = 0x617F_3FE6;
const NID_DMAC_TRY_MEMCPY: u32 = 0xD97F_94D8;

/// Times each copy method on the same 64 KiB of VRAM (written where its
/// copy belongs, so the copy area only gets fresher) and picks the fastest
/// that copies correctly. Copy thread, once at its start.
fn probe_copy_methods() {
    // sceDmacMemcpy / sceDmacTryMemcpy under the names the firmware may use.
    const LOOKUPS: [(&[u8], &[u8], u32); 6] = [
        (b"sceDMAManager\0", b"sceDmac\0", NID_DMAC_MEMCPY),
        (b"sceDMAManager\0", b"sceDmac\0", NID_DMAC_TRY_MEMCPY),
        (b"sceDMAManager\0", b"sceDmac_driver\0", NID_DMAC_MEMCPY),
        (b"sceDMAManager\0", b"sceDmac_driver\0", NID_DMAC_TRY_MEMCPY),
        (b"sceDmac\0", b"sceDmac\0", NID_DMAC_MEMCPY),
        (b"sceDMACManager\0", b"sceDmac\0", NID_DMAC_MEMCPY),
    ];
    DMAC_MEMCPY.store(0, Relaxed);
    set!(probe_dma_lookup, 0);
    for (i, (module, library, nid)) in LOOKUPS.iter().enumerate() {
        // Safe: NUL-terminated names.
        let found = unsafe { sctrlHENFindFunction(module.as_ptr(), library.as_ptr(), *nid) };
        if found != 0 {
            DMAC_MEMCPY.store(found as usize, Relaxed);
            set!(probe_dma_lookup, i as u32 + 1);
            break;
        }
    }
    set!(probe_bytes, PROBE_BYTES);
    set!(probe_ok, 0);
    let mut us = [0u32; 8];
    let mut ok = 0u32;
    for method in copy_method::DMA..=copy_method::METHODS {
        let index = (method - 1) as usize;
        let mut correct = false;
        let mut took = 0;
        for _attempt in 0..2 {
            let start = now_us();
            let done = copy_with(method, PROBE_OFFSET, PROBE_BYTES);
            took = now_us().wrapping_sub(start);
            correct = done && copy_matches(PROBE_OFFSET, PROBE_BYTES);
            if correct {
                break;
            }
        }
        us[index] = took;
        set_probe_us(index, took);
        if correct {
            ok |= 1 << index;
            set!(probe_ok, ok);
        }
    }
    let best = best_method(&us, ok);
    METHOD.store(best, Relaxed);
    set!(probe_chosen, best);
}

fn set_probe_us(index: usize, us: u32) {
    if index < 8 {
        // Safe: the table is fixed, mapped PSP memory; index checked.
        unsafe { write_volatile((core::ptr::addr_of_mut!((*table()).probe_us) as *mut u32).add(index), us) };
    }
}

/// Copies `size` bytes at `offset` (rounded to words, inside VRAM) with the
/// method in use, word by word where that can't.
fn copy_vram(offset: u32, size: u32) {
    let Some((offset, size)) = copy_span(offset, size) else { return };
    if get!(verify_copies) & 4 != 0 {
        // Debug `copyverify` bit 2: one interruptible copy, as before, for A/Bs.
        copy_piece(offset, size);
    } else {
        // In pieces, each with interrupts off (core `psp_copy::copy_pieces`):
        // the game's thread never runs in the middle of one.
        for (offset, size) in copy_pieces(offset, size) {
            without_interrupts(|| copy_piece(offset, size));
        }
    }
    if get!(verify_copies) & 1 != 0 {
        verify_copy(offset, size);
    }
}

/// `copy_vram`'s copy of one piece.
fn copy_piece(offset: u32, size: u32) {
    let method = METHOD.load(Relaxed);
    if copy_with(method, offset, size) {
        set!(copy_method, method);
    } else {
        copy_words(offset, size);
        set!(copy_method, copy_method::WORDS);
    }
}

/// Debug `copyverify`: the copy just made compared with VRAM, cache line by
/// cache line (both uncached, as the Vita side reads the copy).
fn verify_copy(offset: u32, size: u32) {
    let (vram, copy) = (uncached_vram(0), uncached_copy(0));
    let (start, lines) = cache_line_span(offset, size);
    let mut line = start;
    while line < start + lines {
        let from = line.max(offset);
        let to = (line + CACHE_LINE_BYTES).min(offset + size);
        // Safe: inside VRAM and the copy area (the span is inside both).
        let same = (from / 4..to / 4).all(|word| unsafe { read_volatile(vram.add(word as usize)) == read_volatile(copy.add(word as usize)) });
        add!(verify_checked, 1);
        if !same {
            add!(verify_bad, 1);
            set!(verify_last_bad, line);
        }
        line += CACHE_LINE_BYTES;
    }
}

/// Debug `copyverify` bit 4: every rolling-refresh piece counts as changed
/// under the hold (tests the hold where VRAM never changes).
const VERIFY_FORCE_HOLD: u32 = 16;
/// Debug `copyverify` bit 5: under the hold no whole copies at the enqueue
/// at all, the change check's samples only (for A/Bs of their timing).
const VERIFY_NO_WHOLE_UNDER_HOLD: u32 = 32;
/// Debug `copyverify` bit 6: `copy_differs` compares word by word, the
/// way before the eight-word compare (for A/Bs of its timing).
const VERIFY_WORD_COMPARE: u32 = 64;
/// Debug `copyverify` bit 7: the whole copies under the hold drop the
/// cached lines per piece (`copy_differs`), not once per range (A/B).
const VERIFY_PIECE_DROPS: u32 = 128;

/// The copy hold's state (game threads and the copy thread; two words: a
/// race costs at most one wait more or less).
static HOLD: Global<CopyHold> = Global::new(CopyHold::new());

/// Whether the GPU draws from the copy (`VramRequestTable::hold_active`).
fn hold_active() -> bool {
    get!(hold_active) != 0
}

/// The blocks that got changed bytes lately (core `psp_copy::
/// BlockStability`, `STABLE_FLIPS`), at a fixed address the Vita side reads
/// (`VramRequestTable::unstable_address`). Changed by the game's threads (at
/// enqueues and syncs) and the copy thread, always with interrupts off.
static STABILITY: Global<BlockStability> = Global::new(BlockStability::new());

/// `STABILITY` through its uncached address, as the Vita side reads it.
fn stability() -> *mut BlockStability {
    ((STABILITY.0.get() as u32 & 0x1FFF_FFFF) | 0xA000_0000) as *mut BlockStability
}

/// Publishes where the stability bits are (module start).
pub fn publish_stability() {
    // Safe: the uncached view of our own static.
    let bits = unsafe { core::ptr::addr_of!((*stability()).bits) } as u32;
    set!(unstable_address, bits);
}

/// Changed bytes went into `size` bytes of the copy at `offset`: its blocks
/// are unstable for `STABLE_FLIPS` flips (the Vita side copies them meanwhile
/// instead of drawing them from the copy).
fn mark_changed(offset: u32, size: u32) {
    // Safe: our static, interrupts off (see `STABILITY`).
    without_interrupts(|| unsafe { (*stability()).mark_changed(offset, size) });
}

/// A flip: blocks unchanged for `STABLE_FLIPS` flips are stable again.
fn stability_tick() {
    // Safe: as `mark_changed`.
    let unstable = without_interrupts(|| unsafe { (*stability()).tick() });
    set!(unstable_blocks, unstable);
}

/// Word `index` of the Vita side's placed-blocks bitmap.
fn placed_word(index: usize) -> u32 {
    // Safe: the table is fixed, mapped PSP memory; index < STABILITY_WORDS.
    unsafe { read_volatile((addr_of!((*table()).placed) as *const u32).add(index)) }
}

/// Word `index` of our unstable bits.
fn unstable_word(index: usize) -> u32 {
    // Safe: our static (uncached view); a racing change only makes a block
    // look stable, which can only add a hold.
    unsafe { read_volatile((addr_of!((*stability()).bits) as *const u32).add(index)) }
}

/// Before changed bytes go into `size` bytes of the copy at `offset` while
/// the GPU draws from it: if a frame in flight may draw one of those blocks
/// from the copy (core `psp_copy::hold_needed`: placed by the Vita side and
/// stable), waits until the display reports every frame that drew from the
/// copy finished (`done_frame` reaching `reads_frame`), at most
/// `HOLD_TIMEOUT_US`. The frame being walked can't be waited for (its walk
/// needs the game to go on); writes while it has drawn from the copy are
/// counted (`walk_writes`). Identical bytes need no hold: the GPU reads the
/// same either way. The caller marks the blocks changed after its write.
fn hold_for_gpu(offset: u32, size: u32) {
    if !hold_active() {
        return;
    }
    if !hold_needed(placed_word, unstable_word, get!(stable_only) != 0, offset, size) {
        add!(free_writes, 1);
        return;
    }
    if get!(walk_reads) != 0 {
        add!(walk_writes, 1);
    }
    let reads = get!(reads_frame);
    // Safe: see `HOLD`.
    let hold = unsafe { HOLD.get() };
    if !hold.should_wait(get!(done_frame), reads) {
        return;
    }
    let start = now_us();
    loop {
        // Safe: a plain kernel call.
        unsafe { sceKernelDelayThread(200) };
        if reached(get!(done_frame), reads) || !hold_active() {
            break;
        }
        if now_us().wrapping_sub(start) >= HOLD_TIMEOUT_US {
            hold.timed_out(reads);
            add!(hold_timeouts, 1);
            break;
        }
    }
    add!(holds, 1);
    add!(hold_us, now_us().wrapping_sub(start));
}

/// Whether the copy of `size` bytes at `offset` differs from VRAM, read
/// through the cache (both sides' lines dropped first: VRAM changes under
/// us, and the copy may have been written uncached).
///
/// Eight words per step, their differences (XOR) gathered with OR and one
/// branch per step: the emulator's cost is per instruction as much as per
/// memory access (as `copy_unrolled`), and under the hold this runs over
/// every recent range at each list enqueue, in the game's thread. Exact: a
/// step's OR is 0 only if all its words are equal bit for bit.
fn copy_differs(offset: u32, size: u32) -> bool {
    let Some((offset, size)) = copy_span(offset, size) else { return false };
    drop_both_lines(offset, size);
    lines_differ(offset, size)
}

/// Both sides' cached lines over `size` bytes at `offset` (a `copy_span`)
/// dropped, so the next reads through the cache come from memory.
fn drop_both_lines(offset: u32, size: u32) {
    // Safe: inside VRAM and the copy area (`copy_span`); cache maintenance only.
    unsafe {
        drop_cached_lines(cached_vram(offset), size);
        drop_cached_lines(cached_copy(offset), size);
    }
}

/// `copy_differs` without the cache maintenance: the caller dropped both
/// sides' lines over this span after anything could have read it through
/// the cache.
fn lines_differ(offset: u32, size: u32) -> bool {
    let (vram, copy) = (cached_vram(offset), cached_copy(offset));
    let words = (size / 4) as usize;
    // Safe: inside VRAM and the copy area (the caller's `copy_span`).
    unsafe {
        if get!(verify_copies) & VERIFY_WORD_COMPARE != 0 {
            return (0..words).any(|word| read_volatile(vram.add(word)) != read_volatile(copy.add(word)));
        }
        let mut word = 0;
        while word + 8 <= words {
            let mut difference = 0;
            for i in 0..8 {
                difference |= read_volatile(vram.add(word + i)) ^ read_volatile(copy.add(word + i));
            }
            if difference != 0 {
                return true;
            }
            word += 8;
        }
        (word..words).any(|word| read_volatile(vram.add(word)) != read_volatile(copy.add(word)))
    }
}

/// The rolling refresh's piece: under the hold copied only if it differs
/// (then after the hold), else as always.
fn refresh_piece(offset: u32, size: u32) {
    if hold_active() {
        if get!(verify_copies) & VERIFY_FORCE_HOLD == 0 && !copy_differs(offset, size) {
            return;
        }
        add!(held_diffs, 1);
        hold_for_gpu(offset, size);
        copy_vram(offset, size);
        mark_changed(offset, size);
        return;
    }
    copy_vram(offset, size);
}

/// A range new in the table, copied in full. Under the hold its blocks that
/// the old ranges already held may be drawn from: those are compared and
/// copied (after the hold) only if they differ; the rest in runs.
fn copy_new_range(offset: u32, size: u32) {
    let Some((offset, size)) = copy_span(offset, size) else { return };
    if !hold_active() {
        copy_vram(offset, size);
        return;
    }
    let end = offset + size;
    let (mut at, mut run) = (offset, offset);
    while at < end {
        let next = ((at / CHECK_BLOCK_BYTES + 1) * CHECK_BLOCK_BYTES).min(end);
        if known().in_ranges(at & !(CHECK_BLOCK_BYTES - 1), u32::MAX) {
            if run < at {
                copy_vram(run, at - run);
            }
            if copy_differs(at, next - at) {
                add!(held_diffs, 1);
                hold_for_gpu(at, next - at);
                copy_vram(at, next - at);
                mark_changed(at, next - at);
            }
            run = next;
        }
        at = next;
    }
    if run < end {
        copy_vram(run, end - run);
    }
}

/// The span list the Vita side writes (`psp_link::SpanTable`), published at
/// module start (`VramRequestTable::span_address`).
static SPAN_LIST: Global<SpanTable> = Global::new(SpanTable::new());
/// The copy thread's read of `SPAN_LIST`, checked before it is taken.
static SPAN_STAGING: Global<SpanTable> = Global::new(SpanTable::new());
/// The spans taken: written by the copy thread with interrupts off, read by
/// the game's threads at their enqueues (as `KNOWN`).
static SPANS: Global<SpanTable> = Global::new(SpanTable::new());
/// The generation `SPANS` is from.
static SPAN_GENERATION: AtomicU32 = AtomicU32::new(u32::MAX);

/// `SPAN_LIST` through its uncached address, as the Vita side writes it.
fn span_list() -> *mut SpanTable {
    ((SPAN_LIST.0.get() as u32 & 0x1FFF_FFFF) | 0xA000_0000) as *mut SpanTable
}

/// Publishes where the span list is (module start).
pub fn publish_spans() {
    set!(span_changes, 0);
    set!(last_span_us, 0);
    set!(span_address, span_list() as u32);
}

fn spans() -> &'static [VramRange] {
    // Safe: see `SPANS`.
    let spans = unsafe { SPANS.get() };
    &spans.spans[..(spans.count as usize).min(MAX_SPANS)]
}

/// One span copied: under the hold only if it differs (then after the hold,
/// counted in `span_changes`), else as it is.
fn copy_one_span(offset: u32, size: u32) {
    let Some((offset, size)) = copy_span(offset, size) else { return };
    if !hold_active() {
        copy_vram(offset, size);
        return;
    }
    if copy_differs(offset, size) {
        add!(span_changes, 1);
        hold_for_gpu(offset, size);
        copy_vram(offset, size);
        mark_changed(offset, size);
    }
}

/// Copy thread: takes the Vita side's span list for `generation` if it is
/// new, and copies every span in full. True once `SPANS` is from
/// `generation`; false if the list was being written meanwhile (taken at
/// the next run: `copied_generation` stays where it was).
fn take_spans(generation: u32) -> bool {
    if SPAN_GENERATION.load(Relaxed) == generation {
        return true;
    }
    let list = span_list();
    // Safe: our statics; the shared one read volatile (the Vita side writes
    // it), the staging one by the copy thread only.
    unsafe {
        let staging = SPAN_STAGING.get();
        let before = read_volatile(addr_of!((*list).sequence));
        let count = (read_volatile(addr_of!((*list).count)) as usize).min(MAX_SPANS);
        for i in 0..count {
            staging.spans[i] = read_volatile((addr_of!((*list).spans) as *const VramRange).add(i));
        }
        staging.count = count as u32;
        if !SpanTable::stable_sequence(before, read_volatile(addr_of!((*list).sequence))) {
            return false;
        }
        without_interrupts(|| {
            let spans = SPANS.get();
            spans.count = staging.count;
            spans.spans[..count].copy_from_slice(&staging.spans[..count]);
        });
    }
    for span in spans() {
        copy_one_span(span.offset, span.size);
    }
    SPAN_GENERATION.store(generation, Relaxed);
    true
}

/// At a list's enqueue (game's thread): every span copied again.
fn copy_spans_at_enqueue() {
    if spans().is_empty() {
        return;
    }
    let start = now_us();
    for span in spans() {
        copy_one_span(span.offset, span.size);
    }
    set!(last_span_us, now_us().wrapping_sub(start));
}

/// The ranges copied in full and kept up to date. Written only by the copy
/// thread (or the flip hook when there is none), with interrupts off; the
/// game's threads read it at their GE syncs and enqueues, which run at a
/// higher priority than the copy thread, so a check never sees a half
/// update.
static KNOWN: Global<KnownRanges> = Global::new(KnownRanges::new());
/// The generation `KNOWN` is from.
static KNOWN_GENERATION: AtomicU32 = AtomicU32::new(u32::MAX);
/// The rolling refresh (copy thread only).
static REFRESH: Global<Refresh> = Global::new(Refresh::new());

fn known() -> &'static KnownRanges {
    // Safe: see `KNOWN`.
    unsafe { KNOWN.get() }
}

/// Copies blocks of the recent ranges (`recent`) or of the others whose
/// samples changed, and counts them in `changes`.
fn check_for_changes(recent: bool) {
    check_ranges_for_changes(get!(recent_mask), recent);
}

/// `check_for_changes` with the recent ranges given by `recent_mask`.
fn check_ranges_for_changes(recent_mask: u32, recent: bool) {
    let (vram, copy) = (VRAM_UNCACHED as *const u32, VRAM_COPY_ADDRESS as *const u32);
    let changed = known().changed_blocks(
        recent_mask,
        recent,
        // Safe: blocks inside VRAM and the copy area (changed_blocks stops
        // at VRAM's end), word inside the block.
        |block, word| unsafe {
            let index = (block / 4 + word) as usize;
            read_volatile(vram.add(index)) != read_volatile(copy.add(index))
        },
        |block| {
            hold_for_gpu(block, CHECK_BLOCK_BYTES);
            copy_vram(block, CHECK_BLOCK_BYTES);
            mark_changed(block, CHECK_BLOCK_BYTES);
        },
    );
    if changed != 0 {
        add!(changes, changed);
    }
}

/// At a list's enqueue, before the Vita side hears of it: the recent
/// ranges copied whole while they fit the Vita side's `whole_bytes` (core
/// `psp_copy::WHOLE_AT_ENQUEUE_BYTES`: the change check's samples missed
/// moved vertices), the others' changed blocks (game's thread).
pub fn refresh_before_walk() {
    copy_spans_at_enqueue();
    if known().count == 0 {
        return;
    }
    let start = now_us();
    let recent = get!(recent_mask);
    let whole = if !hold_active() {
        known().copy_recent_whole(recent, get!(whole_bytes), |offset, size| copy_vram(offset, size))
    } else if get!(verify_copies) & VERIFY_NO_WHOLE_UNDER_HOLD == 0 {
        // Under the hold the whole copies compare first and write only the
        // pieces that differ, after the hold (identical bytes stay). As
        // long as the copy itself: MHF's quest ~2.4 ms at each enqueue.
        // Leaving them out frees that time of the game's thread but cost
        // ~10 ms of latency there (GPU-bound; the game's next list
        // then meets our render on the GPU).
        //
        // The cached lines are dropped once per range, not per piece (two
        // kernel calls per 4 KiB before): nothing reads these addresses
        // through the cache between the drop and the compare's own reads,
        // except after a piece that differed, whose copy and hold (the game's
        // other threads run in it) are followed by another drop of the rest.
        let per_piece = get!(verify_copies) & (VERIFY_PIECE_DROPS | VERIFY_WORD_COMPARE) != 0;
        known().copy_recent_whole(recent, get!(whole_bytes), |offset, size| {
            let end = offset + size;
            if !per_piece {
                drop_both_lines(offset, size);
            }
            for (offset, size) in copy_pieces(offset, size) {
                let differs = if per_piece { copy_differs(offset, size) } else { lines_differ(offset, size) };
                if differs {
                    add!(held_diffs, 1);
                    hold_for_gpu(offset, size);
                    copy_vram(offset, size);
                    mark_changed(offset, size);
                    if !per_piece && offset + size < end {
                        drop_both_lines(offset + size, end - offset - size);
                    }
                }
            }
        })
    } else {
        0
    };
    check_ranges_for_changes(recent & !whole, true);
    add!(enqueue_checks, 1);
    set!(last_enqueue_check_us, now_us().wrapping_sub(start));
}

/// Debug `copyverify` bit 9: the list words an enqueue or a stall update
/// releases are not copied (`copy_released`), as before 2026-12-21 (A/B).
const VERIFY_NO_STALL_COPIES: u32 = 512;

/// The lists in VRAM followed for the words they release (core
/// `psp_copy::StallCopies`; game threads, interrupts off).
static STALL_COPIES: Global<StallCopies> = Global::new(StallCopies::new());

/// At sceGeListEnQueue(Head), after the GE took the list as `id`, before
/// the Vita side hears of it: a list in VRAM with a stall is followed, and
/// what its stall already releases is copied.
pub fn list_enqueued(id: i32, list: u32, stall: u32) {
    // Safe: interrupts off (see `STALL_COPIES`).
    let range = without_interrupts(|| unsafe { STALL_COPIES.get() }.enqueued(id, list, stall));
    copy_released(range);
}

/// At sceGeListUpdateStallAddr: the words the GE may run now, from the
/// list's previous stall on, for `copy_released` before the Vita side hears
/// of the update.
pub fn stall_moved(id: i32, stall: u32) -> Option<(u32, u32)> {
    // Safe: as in `list_enqueued`.
    without_interrupts(|| unsafe { STALL_COPIES.get() }.stall_moved(id, stall))
}

/// Debug `copyverify` bit 10: stall updates of lists in VRAM are copied and
/// sent at once, not held for the words written after them (core
/// `psp_copy::StallHold`), as before 2026-12-22 (A/B).
const VERIFY_NO_STALL_HOLD: u32 = 1024;

/// The word before the end of a range `stall_moved` gave, as the GE sees
/// it, for `StallHold::moved`; `None`: the update isn't held (no range, or
/// the A/B switch).
pub fn last_released_word(range: Option<(u32, u32)>) -> Option<u32> {
    let (offset, size) = range.filter(|_| get!(verify_copies) & VERIFY_NO_STALL_HOLD == 0)?;
    // Safe: the range is inside VRAM and at least a word long (core `released`).
    Some(unsafe { read_volatile(uncached_vram(offset + size - 4)) })
}

/// Copies a list's released words into the copy (core
/// `psp_copy::StallCopies`: the walk reads what the GE runs, not the words
/// of the frame before that the enqueue's whole copy holds there). Their
/// blocks count as changed (the walk keeps no older read of them). Under
/// the copy hold only the pieces that differ, each after the hold, as the
/// whole copies at the enqueue.
pub fn copy_released(range: Option<(u32, u32)>) {
    let Some((offset, size)) = range else { return };
    if known().count == 0 || get!(verify_copies) & VERIFY_NO_STALL_COPIES != 0 {
        return;
    }
    if hold_active() {
        for (offset, size) in copy_pieces(offset, size) {
            if copy_differs(offset, size) {
                hold_for_gpu(offset, size);
                copy_vram(offset, size);
                mark_changed(offset, size);
            }
        }
    } else {
        copy_vram(offset, size);
        mark_changed(offset, size);
    }
}

/// At the game's GE sync (its thread): the recent ranges' changed blocks.
pub fn check_at_sync() {
    if known().count == 0 {
        return;
    }
    let start = now_us();
    check_for_changes(true);
    SYNCED_SINCE_FLIP.store(true, Relaxed);
    add!(sync_checks, 1);
    set!(last_sync_check_us, now_us().wrapping_sub(start));
}

/// Copies the VRAM ranges the Vita side asked for: ranges new in its list
/// in full, then the change checks and the rolling refresh.
pub fn copy_requested_vram() {
    let count = (get!(range_count) as usize).min(MAX_RANGES);
    if count == 0 {
        // Safe: see `KNOWN`.
        without_interrupts(|| unsafe { KNOWN.get().count = 0 });
        let generation = get!(generation);
        if take_spans(generation) {
            set!(copied_generation, generation); // no ranges to copy
        }
        return;
    }
    let start = now_us();
    let generation = get!(generation);
    // The spans first: a list being written leaves the whole generation for
    // the next run.
    if generation != KNOWN_GENERATION.load(Relaxed) && take_spans(generation) {
        let mut ranges = [VramRange::default(); MAX_RANGES];
        for (i, range) in ranges.iter_mut().enumerate().take(count) {
            // Safe: the table is fixed, mapped PSP memory; i < MAX_RANGES.
            *range = unsafe { read_volatile((addr_of!((*table()).ranges) as *const VramRange).add(i)) };
            if !known().is_known(range.offset, range.size) {
                copy_new_range(range.offset, range.size);
            }
        }
        // The game's threads may check for changes in between: they must
        // not see half-updated ranges.
        without_interrupts(|| {
            // Safe: see `KNOWN`.
            let known = unsafe { KNOWN.get() };
            known.ranges = ranges;
            known.count = count;
            KNOWN_GENERATION.store(generation, Relaxed);
            // Safe: copy thread only (or the flip hook without one).
            unsafe { *REFRESH.get() = Refresh::new() };
        });
        set!(copied_generation, generation);
        // The checks below needn't keep the game waiting.
        end_raise();
    }
    if CHECK_AT_FLIP.load(Relaxed) {
        check_for_changes(true);
    }
    check_for_changes(false);
    // Safe: copy thread only (or the flip hook without one).
    unsafe { REFRESH.get() }.step(known(), REFRESH_BYTES_PER_FRAME, refresh_piece);
    stability_tick();
    set!(last_copy_us, now_us().wrapping_sub(start));
}

/// GE block transfers (TRXKICK) as a VRAM copy (2026-11-09),
/// measured only, on request
/// (`PspLink::ge_probe_request`), never at boot. Two tries crashed the emulator (C1-2858-3): a
/// list written to an invalid address (0x40000000 | kernel address), then a
/// correct kernel-memory list copying VRAM into the copy area (0x0BE00000,
/// which is also where the emulator keeps its own VRAM translation). So the
/// probe has modes that narrow it down, one per request, all lists in user
/// memory:
///   1 an empty list (FINISH, END)          - is our enqueue accepted at all?
///   2 RAM -> RAM transfer (user memory)    - does the block transfer work?
///   3 VRAM -> RAM transfer (user memory)   - can the GE read VRAM out?
///   4 VRAM -> the copy area (0x0BE00000)   - the emulator's VRAM region?
///   5 a 256 KiB GE copy right after the game's GE sync (MTX's requested
///     list range is ~259 KiB), when the GE is idle: the time a copy at
///     that moment really takes, in the game's thread.
/// The list goes straight to the original sceGeListEnQueue (so the Vita
/// side's capture never sees it), callback id -1 (none), and is waited for
/// by polling with a timeout.
const GE_COPY_TIMEOUT_US: u32 = 50_000;
/// sceGeListSync mode 1 (peek): PSP_GE_LIST_COMPLETED.
const GE_LIST_COMPLETED: i32 = 0;
/// Finished lists are released: asking again gives "invalid ID".
const GE_INVALID_ID: i32 = 0x8000_0100_u32 as i32;
const GE_SCRATCH_BYTES: u32 = 64 * 1024;
const GE_SYNC_PROBE_BYTES: u32 = 256 * 1024;

/// User memory for the GE probe: the list (256 bytes), then the scratch
/// (0 until allocated; copy thread and the game's sync, never at once: a
/// request is for one of them).
static GE_BLOCK_BASE: AtomicU32 = AtomicU32::new(0);

/// Physical address (what the GE takes) of any PSP address.
fn physical(address: u32) -> u32 {
    address & 0x1FFF_FFFF
}

fn ge_user_memory() -> Option<u32> {
    let base = GE_BLOCK_BASE.load(Relaxed);
    if base != 0 {
        return Some(base);
    }
    // Safe: plain kernel calls, a NUL-terminated name.
    let base = unsafe {
        let block = sceKernelAllocPartitionMemory(
            USER_PARTITION,
            b"NativeResGeProbe\0".as_ptr(),
            SMEM_HIGH,
            256 + GE_SCRATCH_BYTES,
            core::ptr::null_mut(),
        );
        if block < 0 {
            return None;
        }
        sceKernelGetBlockHeadAddr(block) as u32
    };
    GE_BLOCK_BASE.store(base, Relaxed);
    (base != 0).then_some(base)
}

/// Builds the list for `mode` in user memory (written uncached) and runs
/// it. 0 when the GE has finished it, else an error.
fn run_ge_probe_list(base: u32, mode: u32, from: u32, to: u32, bytes: u32) -> i32 {
    let (Some(enqueue), Some(sync)) = (crate::original_enqueue(), crate::original_list_sync()) else {
        return -1;
    };
    let mut words = [0u32; GE_PROBE_LIST_WORDS];
    let n = ge_probe_list(mode, from, to, bytes, &mut words);
    let list = (0x4000_0000 | physical(base)) as *mut u32; // user, uncached
    for (i, word) in words.iter().enumerate().take(n) {
        // Safe: our 256-byte list in user memory.
        unsafe { write_volatile(list.add(i), *word) };
    }
    // Safe: the original GE function with our list; no stall, no callback.
    let queue = unsafe { enqueue(0x0800_0000 | (physical(base) & 0x01FF_FFFF), 0, -1, 0) };
    set!(ge_probe_qid, queue);
    set!(ge_probe_state, 0);
    set!(ge_probe_polls, 0);
    if queue < 0 {
        return queue;
    }
    let start = now_us();
    loop {
        // Safe: as above.
        let state = unsafe { sync(queue, 1) };
        set!(ge_probe_state, state);
        add!(ge_probe_polls, 1);
        // "Invalid ID" after an accepted enqueue means done.
        if state == GE_LIST_COMPLETED || (state == GE_INVALID_ID && get!(ge_probe_polls) > 1) {
            return 0;
        }
        if state < 0 {
            return state;
        }
        if now_us().wrapping_sub(start) > GE_COPY_TIMEOUT_US {
            return -2;
        }
        // Safe: a plain kernel call.
        unsafe { sceKernelDelayThread(50) };
    }
}

/// Whether `bytes` at the physical addresses `a` and `b` are equal (read
/// uncached).
fn equal(a: u32, b: u32, bytes: u32) -> bool {
    let (a, b) = ((0x4000_0000 | a) as *const u32, (0x4000_0000 | b) as *const u32);
    // Safe: VRAM, our user memory or the copy area, as the probe chose.
    (0..(bytes / 4) as usize).all(|i| unsafe { read_volatile(a.add(i)) == read_volatile(b.add(i)) })
}

fn ge_probe_done(result: i32, took: u32) {
    set_probe_us((copy_method::GE - 1) as usize, took);
    set!(ge_probe_result, result);
    set!(ge_probe_request, 0);
}

/// The GE probe, mode 1-4, in the copy thread: result 0 = finished and
/// copied correctly, 1 = copied wrongly, < 0 = error (-10 no user memory,
/// -1 no GE functions, -2 timeout, else the GE's error code).
fn probe_ge_on_request() {
    let mode = get!(ge_probe_request);
    if mode == 0 || mode == 5 {
        return; // 5: the game's sync hook runs it
    }
    let mut took = 0;
    let result = if mode > 4 || crate::original_enqueue().is_none() || crate::original_list_sync().is_none() {
        -1
    } else if let Some(base) = ge_user_memory() {
        let scratch = physical(base) + 256;
        let (from, to, bytes) = match mode {
            2 => {
                let half = GE_SCRATCH_BYTES / 2;
                // A pattern to copy.
                let source = (0x4000_0000 | scratch) as *mut u32;
                for i in 0..half / 4 {
                    // Safe: our scratch in user memory.
                    unsafe { write_volatile(source.add(i as usize), 0x9E37_79B9_u32.wrapping_mul(i + 1)) };
                }
                (scratch, scratch + half, half)
            }
            3 => (VRAM_CACHED + PROBE_OFFSET, scratch, GE_SCRATCH_BYTES),
            4 => (VRAM_CACHED + PROBE_OFFSET, physical(VRAM_COPY_ADDRESS) + PROBE_OFFSET, PROBE_BYTES),
            _ => (0, 0, 0),
        };
        let start = now_us();
        let mut result = run_ge_probe_list(base, mode, from, to, bytes);
        took = now_us().wrapping_sub(start);
        if result == 0 && mode != 1 && !equal(from, to, bytes) {
            result = 1;
        }
        result
    } else {
        -10
    };
    ge_probe_done(result, took);
}

/// `geprobe 5`, right after the game's GE sync.
pub fn probe_ge_at_sync() {
    if get!(ge_probe_request) != 5 {
        return;
    }
    let mut took = 0;
    let result = match ge_user_memory() {
        Some(base) => {
            let offset = VRAM_SIZE - GE_SYNC_PROBE_BYTES;
            let start = now_us();
            let mut result =
                run_ge_probe_list(base, 4, VRAM_CACHED + offset, physical(VRAM_COPY_ADDRESS) + offset, GE_SYNC_PROBE_BYTES);
            took = now_us().wrapping_sub(start);
            if result == 0 && !copy_matches(offset, GE_SYNC_PROBE_BYTES) {
                result = 1;
            }
            result
        }
        None => -10,
    };
    ge_probe_done(result, took);
}

/// PSP: a higher number is a lower priority.
const COPY_THREAD_PRIORITY: i32 = 0x70;
const COPY_THREAD_STACK_SIZE: i32 = 0x1000;
/// The copy thread (-1: none).
static COPY_THREAD: AtomicI32 = AtomicI32::new(-1);
/// ThreadManForKernel's sceKernelChangeThreadPriority (`id` 0 = the calling
/// thread) and sceKernelGetThreadCurrentPriority, looked up at the thread's
/// start rather than imported: if the kernel lacks them, the plugin still
/// loads and the copy is just never raised (0 = not found).
static CHANGE_PRIORITY: AtomicUsize = AtomicUsize::new(0);
static CURRENT_PRIORITY: AtomicUsize = AtomicUsize::new(0);
type ChangePriorityFn = unsafe extern "C" fn(thread: SceUID, priority: i32) -> i32;
type CurrentPriorityFn = unsafe extern "C" fn() -> i32;
const NID_CHANGE_THREAD_PRIORITY: u32 = 0x71BC_9871;
const NID_GET_THREAD_CURRENT_PRIORITY: u32 = 0x94AA_61EE;

/// The two priority functions, if both were found.
fn priority_functions() -> Option<(ChangePriorityFn, CurrentPriorityFn)> {
    let (change, current) = (CHANGE_PRIORITY.load(Relaxed), CURRENT_PRIORITY.load(Relaxed));
    // Safe: kernel functions of these types, found by NID.
    (change != 0 && current != 0).then(|| unsafe {
        (core::mem::transmute::<usize, ChangePriorityFn>(change), core::mem::transmute::<usize, CurrentPriorityFn>(current))
    })
}

/// The copy thread runs above the game's thread (`hurry_for_waiting_walk`)
/// while the walk waits (`walk_waits`), and since when (`now_us`).
static BOOSTED: AtomicBool = AtomicBool::new(false);
static BOOSTED_AT: AtomicU32 = AtomicU32::new(0);
/// Raised at most this long per flip, whatever `walk_waits` says (the
/// capture's own wait gives up after 30 ms).
const BOOST_LIMIT_US: u32 = 40_000;
/// While raised with nothing to copy: how often it looks for the walk's
/// next request (each look costs the game's thread a few us).
const BOOST_POLL_US: u32 = 100;

/// The copy thread's progress from flip to flip (flip hook only).
static WATCH: Global<CopierWatch> = Global::new(CopierWatch::new());
/// Debug `copyverify` bit 8: a starving copy thread isn't raised (A/B).
const VERIFY_LET_STARVE: u32 = 256;

/// At the game's flip, before the Vita side hears of it (its next request
/// comes then): the copy thread got no time for the last one
/// (core `psp_copy::CopierWatch`).
pub fn copier_starves() -> bool {
    let pending = get!(generation) != get!(copied_generation);
    // Safe: the flip hook only.
    let starved = unsafe { WATCH.get() }.starved_at_flip(get!(copy_thread_runs), pending);
    starved && get!(verify_copies) & VERIFY_LET_STARVE == 0
}

/// Back below the game's threads, unless a walk waits for more copies.
fn end_raise() {
    if BOOSTED.load(Relaxed) && get!(walk_waits) == 0 {
        BOOSTED.store(false, Relaxed);
        if let Some((change_priority, _)) = priority_functions() {
            // Safe: a plain kernel call on the calling (copy) thread.
            unsafe { change_priority(0, COPY_THREAD_PRIORITY) };
        }
    }
}

/// After the game's flip call (its frame is handed over, so a copy now
/// can't make it miss its vblank): if the Vita side's walk waits for VRAM
/// copies in this frame (`walk_waits`), the copy thread, already woken by
/// the flip, is raised just above the game's thread, so it copies now
/// instead of when the game next idles, and stays raised while
/// `walk_waits` is set, copying each further request as it comes (the
/// Vita side keeps it set for the request being waited for, for the rest
/// of the frame's walk, or from the frame's first list where that pays:
/// debug `flipcopy 1|2|3`). In MHF's quest field
/// the walk reads the scene list after the frame's only GE sync; the copy
/// came ~23 ms after the request and the game then waited 14-17 ms in its
/// next sync for our walk. The copy is the one the thread makes anyway
/// (same ranges, same time window: after the flip, before the game's next
/// GE sync); it only costs the game's next frame those few ms earlier.
///
/// `starved`: the same for a request the thread got no time for since the
/// last flip (`copier_starves`), raised until that one is copied.
pub fn hurry_for_waiting_walk(starved: bool) {
    let thread = COPY_THREAD.load(Relaxed);
    let Some((change_priority, current_priority)) = priority_functions() else {
        return;
    };
    if thread < 0 || (get!(walk_waits) == 0 && !starved) || BOOSTED.load(Relaxed) {
        return;
    }
    // In the game's system call k1 still says "user-mode caller": the
    // kernel would refuse our (kernel) thread.
    let k1 = set_k1(0);
    // Safe: plain kernel calls on our own thread.
    unsafe {
        let game = current_priority();
        BOOSTED_AT.store(now_us(), Relaxed);
        BOOSTED.store(true, Relaxed);
        if game > 1 && change_priority(thread, game - 1) >= 0 {
            add!(copy_boosts, 1);
        } else {
            BOOSTED.store(false, Relaxed);
        }
    }
    set_k1(k1);
}

unsafe extern "C" fn copy_thread(_args: u32, _argp: *mut c_void) -> i32 {
    probe_copy_methods();
    // The game's title ID for the Vita side; if the disc isn't readable
    // yet, again every 64 wake-ups, 16 times at most (homebrew has none).
    let mut has_title = crate::note_title_id();
    let mut title_tries = 1u32;
    let mut wakeups = 0u32;
    loop {
        wakeups = wakeups.wrapping_add(1);
        if !has_title && title_tries < 16 && wakeups % 64 == 0 {
            has_title = crate::note_title_id();
            title_tries += 1;
        }
        // Raised: a request published since the last run is copied
        // straight away (the walk waits for it); with none, look again
        // shortly while the walk still waits, else back to normal.
        let raised_with_work = BOOSTED.load(Relaxed) && get!(generation) != get!(copied_generation);
        if !raised_with_work {
            if BOOSTED.load(Relaxed) {
                let raised_for = now_us().wrapping_sub(BOOSTED_AT.load(Relaxed));
                if get!(walk_waits) != 0 {
                    if raised_for < BOOST_LIMIT_US {
                        sceKernelDelayThread(BOOST_POLL_US);
                        continue;
                    }
                    // A Vita side that stopped clearing it would make every
                    // flip poll for the whole limit: cleared here, it sets
                    // it again at its next wait.
                    set!(walk_waits, 0);
                }
                end_raise();
            }
            let result = sceKernelWaitSema(COPY_WAKEUP.load(Relaxed), 1, core::ptr::null_mut());
            if result < 0 {
                set!(copy_thread_error, result as u32);
                COPY_WAKEUP.store(-1, Relaxed); // the flip hook copies from now on
                return 0;
            }
        }
        copy_requested_vram();
        probe_ge_on_request();
        add!(copy_thread_runs, 1);
    }
}

/// Starts the copy thread; if that fails, the flip hook copies in the
/// game's thread (as before the thread existed).
pub fn start_thread() {
    // Safe: plain kernel calls, NUL-terminated names.
    unsafe {
        let wakeup = sceKernelCreateSema(b"NativeResCopyWakeup\0".as_ptr(), 0, 0, 1, core::ptr::null_mut());
        if wakeup < 0 {
            set!(copy_thread_error, wakeup as u32);
            return;
        }
        COPY_WAKEUP.store(wakeup, Relaxed);
        let thread = sceKernelCreateThread(
            b"NativeResVramCopy\0".as_ptr(),
            copy_thread,
            COPY_THREAD_PRIORITY,
            COPY_THREAD_STACK_SIZE,
            THREAD_ATTR_VFPU,
            core::ptr::null_mut(),
        );
        let result = if thread < 0 { thread } else { sceKernelStartThread(thread, 0, core::ptr::null_mut()) };
        if result >= 0 {
            const THREADS: &[u8] = b"sceThreadManager\0";
            const LIBRARY: &[u8] = b"ThreadManForKernel\0";
            CHANGE_PRIORITY.store(sctrlHENFindFunction(THREADS.as_ptr(), LIBRARY.as_ptr(), NID_CHANGE_THREAD_PRIORITY) as usize, Relaxed);
            CURRENT_PRIORITY.store(sctrlHENFindFunction(THREADS.as_ptr(), LIBRARY.as_ptr(), NID_GET_THREAD_CURRENT_PRIORITY) as usize, Relaxed);
            COPY_THREAD.store(thread, Relaxed);
        }
        if result < 0 {
            set!(copy_thread_error, result as u32);
            COPY_WAKEUP.store(-1, Relaxed);
            sceKernelDeleteSema(wakeup);
        }
    }
}
