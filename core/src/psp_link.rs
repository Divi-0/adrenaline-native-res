//! What the PSP plugin (renderer/psp, kernel mode on the emulated PSP) and
//! the Vita side share in PSP memory: the event ring ([`crate::event_ring`])
//! and the VRAM copy request table ([`VramRequestTable`]). Both sides use
//! these definitions (until stage 4 they were the C header
//! shared/nativeres_ring.h, which both sides had to match).
//!
//! Both live in the unused tail of Adrenaline's shared area (the
//! SceAdrenaline struct uses its first ~0x600 bytes, DRAW_NATIVE sits at
//! +0xF00): the ring at [`crate::event_ring::RING_ADDRESS`], the table after
//! it in the same 4 KiB page.
//!
//! **VRAM copy requests (Vita -> PSP).** Sony's emulator keeps the real PSP
//! VRAM where the Vita side can't read it; the region where PSP VRAM would
//! sit in RAM (PSP 0x0BE00000, the emulator's SCE_PSPEMU_VRAM) stays empty.
//! The PSP side, however, can read VRAM. So:
//! - the Vita side lists the VRAM ranges it needs (offsets from 0x04000000)
//!   and bumps `generation` (core [`crate::vram_requests`]);
//! - the plugin copies those ranges from VRAM to the same offsets at
//!   [`VRAM_COPY_ADDRESS`] (its copy thread, woken at every frame flip) and
//!   records what it did;
//! - once all ranges of a generation are copied, the plugin sets
//!   `copied_generation`; until then the Vita side doesn't decode new VRAM
//!   textures (it would read stale or empty data);
//! - games load new graphics where old ones were (Final Fantasy: the menu's
//!   crystals where the field's floor tiles go), so whenever the game has
//!   waited for the GE (sceGeDrawSync/ListSync; at the flip for games that
//!   don't) and at every list enqueue the plugin samples each 1 KiB block of
//!   the ranges the latest frames used (`recent_mask`), copies blocks that
//!   changed again and counts them in `changes` ([`crate::psp_copy`]). The
//!   other ranges are checked by the copy thread after the flip (in the
//!   game's idle time), except blocks a recent range also covers.
//!
//! **GE sync (2026-11-08).** When the game waits for the GE it may reuse the
//! memory of the lists it waited for (MTX fills its HUD buffer for the frame
//! after next). The Vita side reads that memory itself, often later than the
//! GE did, so while the Vita side asks for it (`vita_sync_wanted` in the
//! ring header) the plugin also waits until the Vita side has handled every
//! event written so far, at most [`crate::event_ring::SYNC_TIMEOUT_US`] per
//! sync ([`crate::psp_copy::SyncStall`]).

use crate::event_ring::{RawEvent, RingHeader, CAPACITY, RING_ADDRESS};
use crate::vram_requests::{VramRange, MAX_RANGES};

/// The ring and the table share this page (uncached PSP address).
pub const PAGE_SIZE: u32 = 0x1000;
/// The table (uncached kernel address, kseg1), after the ring.
pub const VRAM_REQUESTS_ADDRESS: u32 = 0xABCD_FD00;
/// The plugin's copy of VRAM: uncached PSP address of physical 0x0BE00000.
pub const VRAM_COPY_ADDRESS: u32 = 0xABE0_0000;
/// The same through the cached kernel address (kseg0).
pub const VRAM_COPY_CACHED_ADDRESS: u32 = VRAM_COPY_ADDRESS - 0xA000_0000;
/// The copy's physical PSP address (what `draw_flags::RAW_PSP_RAM` draws
/// hold, `raw_arena::vram_copy_place`).
pub const VRAM_COPY_PHYSICAL: u32 = VRAM_COPY_ADDRESS & 0x1FFF_FFFF;
/// PSP VRAM through its uncached (0x44000000) and cached (0x04000000)
/// addresses.
pub const VRAM_UNCACHED: u32 = 0x4400_0000;
pub const VRAM_CACHED: u32 = 0x0400_0000;

/// How the plugin copies VRAM (`copy_method`, `probe_chosen`; probe times
/// are at `probe_us[method - 1]`).
pub mod copy_method {
    /// Nothing copied yet.
    pub const NONE: u32 = 0;
    /// sceDmacMemcpy with the uncached addresses.
    pub const DMA: u32 = 1;
    /// Word by word, uncached VRAM (0x44000000).
    pub const WORDS: u32 = 2;
    /// Word by word through the cached addresses (cache invalidated before,
    /// written back after).
    pub const CACHED: u32 = 3;
    /// sceDmacMemcpy with the cached addresses.
    pub const DMA_CACHED: u32 = 4;
    /// Cached, 8 words per loop step.
    pub const UNROLLED: u32 = 5;
    /// Cached, VFPU quad loads/stores (threads with the VFPU only).
    pub const VFPU: u32 = 6;
    /// Cached, the kernel's memcpy (SysclibForKernel).
    pub const MEMCPY: u32 = 7;
    /// Methods 1..=METHODS are timed at the copy thread's start.
    pub const METHODS: u32 = 7;
    /// A GE block transfer: on request only (`ge_probe_request`).
    pub const GE: u32 = 8;

    /// The name in the capture log line.
    pub fn name(method: u32) -> &'static str {
        match method {
            DMA => "dma",
            WORDS => "words",
            CACHED => "cached",
            DMA_CACHED => "dmacached",
            UNROLLED => "unrolled",
            VFPU => "vfpu",
            MEMCPY => "memcpy",
            _ => "none",
        }
    }
}

/// The shared VRAM request table (was NativeResVramRequests), at
/// [`VRAM_REQUESTS_ADDRESS`]. "Vita" fields are written by the Vita side,
/// "plugin" fields by the PSP plugin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct VramRequestTable {
    /// Vita: entries in `ranges`.
    pub range_count: u32,
    /// Vita: bumped when the ranges change.
    pub generation: u32,
    /// Plugin: the generation whose ranges are all copied.
    pub copied_generation: u32,
    /// Plugin: wall time the last copy took (the game may run in between).
    pub last_copy_us: u32,
    /// Plugin: [`copy_method`] of the last copy.
    pub copy_method: u32,
    /// Plugin: flips the copy thread has handled.
    pub copy_thread_runs: u32,
    /// Plugin: error code if the copy thread failed (0 = none).
    pub copy_thread_error: u32,
    /// Plugin: VRAM blocks found changed and copied again, so far.
    pub changes: u32,
    /// Plugin: change checks done at a GE sync, so far, and the last one's
    /// time.
    pub sync_checks: u32,
    pub last_sync_check_us: u32,
    /// Vita: bit i = `ranges[i]` was used by the latest frames.
    pub recent_mask: u32,
    /// Vita: the ranges to copy.
    pub ranges: [VramRange; MAX_RANGES],
    /// Plugin, once at the copy thread's start: the copy methods timed on
    /// the same VRAM bytes (`probe_us[method - 1]`), which of them copied
    /// correctly (bit method - 1), the one used from then on, and which DMA
    /// lookup found a function (1.., 0 = none).
    pub probe_bytes: u32,
    pub probe_us: [u32; 8],
    pub probe_ok: u32,
    pub probe_chosen: u32,
    pub probe_dma_lookup: u32,
    /// GE block-transfer probe, on request only:
    /// the Vita side sets `ge_probe_request`, the plugin runs it once and
    /// sets it back to 0, with the result (0 = copied correctly, 1 = copied
    /// wrongly, < 0 = error) and its time in `probe_us[copy_method::GE - 1]`.
    pub ge_probe_request: u32,
    pub ge_probe_result: i32,
    /// What sceGeListEnQueue returned, the last sceGeListSync(qid, 1)
    /// result, how often it was asked.
    pub ge_probe_qid: i32,
    pub ge_probe_state: i32,
    pub ge_probe_polls: u32,
    /// Plugin: change checks done at a list's enqueue, so far, and the last
    /// one's time.
    pub enqueue_checks: u32,
    pub last_enqueue_check_us: u32,
    /// Vita: at a list's enqueue the plugin copies the recent ranges whole
    /// while they fit this many bytes, the rest by the change check
    /// (`psp_copy::WHOLE_AT_ENQUEUE_BYTES`; 0: change check only).
    pub whole_bytes: u32,
    /// Vita, debug `copyverify`: bit 0 = the plugin compares every VRAM copy
    /// with VRAM right after making it, line by line (`psp_copy::
    /// CACHE_LINE_BYTES`, both read uncached), and counts the lines that
    /// differ: `verify_checked`, `verify_bad`, the last bad line's VRAM
    /// offset (`verify_last_bad`, plugin). Slow (reads everything twice).
    /// Bit 1: the cached copies' old cache maintenance (plain invalidate /
    /// write-back of the word-aligned range), for A/Bs. Bit 2: copies in
    /// one interruptible piece, as before `psp_copy::copy_pieces`.
    pub verify_copies: u32,
    pub verify_checked: u32,
    pub verify_bad: u32,
    pub verify_last_bad: u32,
    /// **The copy hold (`raw_arena::VRAM_DIRECT`).** When the GPU draws
    /// vertices straight from the copy, it reads it up to ~70 ms after the
    /// walk did; the plugin must not put changed bytes there before the GPU
    /// is done with the frames that read it. Vita: 1 while VRAM_DIRECT is in
    /// use (0: the plugin never waits).
    pub hold_active: u32,
    /// Vita (capture): the newest published recorded frame
    /// (`Frame::frame_number`) that drew from the copy.
    pub reads_frame: u32,
    /// Vita (display): every recorded frame up to this one is finished on
    /// the GPU and won't be drawn again (`raw_arena::DisplayUse::copy_done`).
    /// Before writing changed bytes the plugin waits until it reaches
    /// `reads_frame` (bounded, `psp_copy::HOLD_TIMEOUT_US`).
    pub done_frame: u32,
    /// Vita (capture): 1 while the frame being walked has drawn from the
    /// copy. The plugin can't wait for that frame (its walk needs the game
    /// to go on): changed bytes written meanwhile are counted in
    /// `walk_writes` (exact at GE syncs, where the walk is caught up).
    pub walk_reads: u32,
    /// Plugin: holds that had to wait, their total wait (us), the waits
    /// that gave up, and writes of changed bytes while `walk_reads` was set.
    pub holds: u32,
    pub hold_us: u32,
    pub hold_timeouts: u32,
    pub walk_writes: u32,
    /// Plugin: rolling-refresh pieces and new-range blocks that differed
    /// from VRAM under the hold (the others are left as they are).
    pub held_diffs: u32,
    /// **Per-block stability** (`psp_copy::STABLE_FLIPS`). Plugin: the PSP
    /// address (uncached) of its `psp_copy::BlockStability::bits`, the
    /// blocks it wrote changed bytes into within the last flips (0: a
    /// plugin without them; the Vita side then takes every block as stable).
    pub unstable_address: u32,
    /// Plugin: unstable blocks after the last flip, and changed-byte writes
    /// that needed no hold (no frame in flight may draw the block from the
    /// copy).
    pub unstable_blocks: u32,
    pub free_writes: u32,
    /// Vita: 1 when it draws only stable blocks from the copy (the plugin
    /// then needn't hold before writing an unstable one; 0: holds before
    /// every placed block).
    pub stable_only: u32,
    /// Vita: bit per `psp_copy::CHECK_BLOCK_BYTES` block of VRAM that frames
    /// in flight may draw from the copy (`psp_copy::PlacedBlocks`).
    pub placed: [u32; crate::psp_copy::STABILITY_WORDS],
    /// Vita (capture): 1 while a walk waits in the middle of a frame for
    /// the copy of a published request, or from its first such wait to the
    /// end of the frame's walk. At the game's flip the plugin then raises
    /// its copy thread above the game's thread once the flip call is done,
    /// and keeps it raised (copying each new request at once) while this
    /// stays set, at most 40 ms: the copies come right after the flip
    /// instead of whenever the game next idles (MHF's quest field: ~23 ms
    /// walk waits).
    pub walk_waits: u32,
    /// Plugin: copy runs so raised, so far.
    pub copy_boosts: u32,
    /// **Exact spans (`vram_requests::SpanRequests`).** Plugin, at its
    /// start: the uncached PSP address of its [`SpanTable`], which the Vita
    /// side fills (0: a plugin without one, e.g. a savestate's; the Vita
    /// side then asks for whole blocks).
    pub span_address: u32,
    /// Plugin: span copies at enqueues that found changed bytes, so far.
    pub span_changes: u32,
    /// Plugin: the last enqueue's span copy (us).
    pub last_span_us: u32,
}

/// The exact spans the plugin copies byte for byte (palettes in VRAM, core
/// `vram_requests::SpanRequests`), in the plugin's memory
/// (`VramRequestTable::span_address`). The Vita side writes it before the
/// table's new `generation`; the plugin takes it with that generation:
/// copies every span in full then, and at every list enqueue after.
///
/// The Vita side writes through its cache, and the lines reach memory in no
/// set order: `sequence` is odd while the list is being written
/// ([`SpanTable::begin_write`], [`SpanTable::end_write`]), and the plugin
/// takes the list only if `sequence` was the same even value before and
/// after it read it ([`SpanTable::stable_sequence`]); otherwise it tries
/// again at its next run and leaves `copied_generation` where it was.
#[repr(C)]
pub struct SpanTable {
    pub sequence: u32,
    pub count: u32,
    pub spans: [VramRange; crate::vram_requests::MAX_SPANS],
}

impl SpanTable {
    pub const fn new() -> Self {
        SpanTable { sequence: 0, count: 0, spans: [VramRange { offset: 0, size: 0 }; crate::vram_requests::MAX_SPANS] }
    }

    /// The sequence while a writer changes the list (odd).
    pub const fn begin_write(sequence: u32) -> u32 {
        sequence.wrapping_add(1) | 1
    }

    /// The sequence once the list is written (even, past `begin_write`'s).
    pub const fn end_write(writing: u32) -> u32 {
        writing.wrapping_add(1)
    }

    /// A reader's check: the sequence `before` and `after` reading the
    /// list; true if no write was going on or came in between.
    pub const fn stable_sequence(before: u32, after: u32) -> bool {
        before == after && before & 1 == 0
    }
}

impl Default for SpanTable {
    fn default() -> Self {
        Self::new()
    }
}

const _: () = assert!(core::mem::size_of::<VramRequestTable>() == 724);
const _: () = assert!(core::mem::size_of::<SpanTable>() == 8 + 8 * crate::vram_requests::MAX_SPANS);
// The ring fits before the table, the table into the page.
const _: () = assert!(
    core::mem::size_of::<RingHeader>() + CAPACITY as usize * core::mem::size_of::<RawEvent>()
        <= (VRAM_REQUESTS_ADDRESS - RING_ADDRESS) as usize
);
const _: () = assert!(
    (VRAM_REQUESTS_ADDRESS - RING_ADDRESS) as usize + core::mem::size_of::<VramRequestTable>() <= PAGE_SIZE as usize
);

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::offset_of;

    /// The offsets the C plugin (psp-plugin/main.c, nativeres_ring.h) used:
    /// a Rust plugin and an old Vita side (or the other way round) must
    /// still understand each other.
    #[test]
    fn the_span_list_is_taken_only_between_writes() {
        let mut sequence = 0;
        assert!(SpanTable::stable_sequence(sequence, sequence), "never written");
        let writing = SpanTable::begin_write(sequence);
        assert_eq!(writing & 1, 1);
        assert!(!SpanTable::stable_sequence(writing, writing), "being written");
        sequence = SpanTable::end_write(writing);
        assert!(!SpanTable::stable_sequence(0, sequence), "written while read");
        assert!(SpanTable::stable_sequence(sequence, sequence));
        // A write the plugin saw begin but never end (the Vita side quit)
        // starts from the odd value: a new odd, then a new even one.
        let again = SpanTable::begin_write(writing);
        assert!(again & 1 == 1 && again != writing);
        assert!(SpanTable::end_write(again) & 1 == 0 && SpanTable::end_write(again) != sequence);
        assert_eq!(SpanTable::begin_write(u32::MAX - 1), u32::MAX, "wraps");
        assert_eq!(SpanTable::end_write(u32::MAX), 0);
        // The new fields after the C ones.
        assert_eq!(offset_of!(VramRequestTable, span_address), 712);
    }

    #[test]
    fn table_layout_is_the_c_one() {
        assert_eq!(offset_of!(VramRequestTable, recent_mask), 40);
        assert_eq!(offset_of!(VramRequestTable, ranges), 44);
        assert_eq!(offset_of!(VramRequestTable, probe_bytes), 44 + 32 * 8);
        assert_eq!(offset_of!(VramRequestTable, probe_us), 304);
        assert_eq!(offset_of!(VramRequestTable, probe_dma_lookup), 344);
        assert_eq!(offset_of!(VramRequestTable, ge_probe_request), 348);
        assert_eq!(offset_of!(VramRequestTable, last_enqueue_check_us), 372);
        // Added after the C plugin, at the end: an older plugin (a
        // savestate's) ignores them.
        assert_eq!(offset_of!(VramRequestTable, hold_active), 396);
        assert_eq!(offset_of!(VramRequestTable, held_diffs), 428);
        assert_eq!(offset_of!(VramRequestTable, unstable_address), 432);
        assert_eq!(offset_of!(VramRequestTable, placed), 448);
        assert_eq!(offset_of!(RingHeader, vita_sync_events), 40);
    }

    #[test]
    fn method_names() {
        assert_eq!(copy_method::name(copy_method::MEMCPY), "memcpy");
        assert_eq!(copy_method::name(copy_method::NONE), "none");
        assert_eq!(copy_method::name(copy_method::GE), "none");
    }
}
