//! Which parts of PSP VRAM the Vita side asks the PSP plugin to copy, and
//! which parts of that copy are already there.
//!
//! Sony's emulator keeps PSP VRAM where the Vita side can't read it, but
//! the PSP plugin can: it copies the ranges listed in a shared table to the
//! same offsets in a copy area the Vita reads instead (protocol in
//! [`crate::psp_link`], "VRAM copy requests"). Two kinds of users:
//!
//! - **Textures** in VRAM, read by the display thread. Their ranges stay
//!   requested until no frame used them for [`KEEP_FRAMES`] frames, so the
//!   table doesn't change whenever a texture is skipped for a frame (every
//!   change makes the plugin copy the new ranges in full). The display
//!   thread waits for `copied_generation` itself before decoding.
//! - **The capture** (display lists, vertices, palettes in VRAM). MTX
//!   Mototrax CALLs a list at 0x04155000: an uncopied area reads as zeros,
//!   i.e. NOP commands, and the walk ran through 684 KiB of them. So every
//!   capture read of a 1 KiB block asks [`VramRequests::block_ready`]
//!   first. Blocks read within [`KEEP_FRAMES`] frames are requested (runs
//!   with small gaps joined); a block counts as ready once the plugin
//!   reported a generation copied that covers it. Reading an unready block
//!   fails (the list walk stops at a bad address), requests the next
//!   [`LOOKAHEAD_BLOCKS`] too (lists are read in order), and the frame
//!   counts as incomplete ([`VramRequests::take_missing`]).
//!
//! Once per frame the capture thread calls [`VramRequests::plan`], writes
//! the returned table if it differs from the shared one (with a new
//! generation) and reports that with [`VramRequests::published`].

/// PSP VRAM, physical addresses.
pub const VRAM_START: u32 = 0x0400_0000;
pub const VRAM_SIZE: u32 = 0x20_0000;
/// Entries in the shared table (NATIVERES_VRAM_MAX_RANGES).
pub const MAX_RANGES: usize = 32;
/// Texture ranges kept (`add_texture_range`); a plan joins them into at
/// most MAX_RANGES - CAPTURE_ROOM ranges (`joined_texture_ranges`).
const MAX_TEXTURE_RANGES: usize = 128;
/// Plan ranges kept for the capture's own blocks (lists, palettes,
/// vertices in VRAM) however many textures there are.
const CAPTURE_ROOM: usize = 8;
pub const BLOCK_SIZE: u32 = 1024;
pub const BLOCKS: usize = (VRAM_SIZE / BLOCK_SIZE) as usize;
/// A range or block unused for longer than this is no longer requested.
pub const KEEP_FRAMES: u32 = 120;
/// Texture ranges used within this many frames are "recent": the plugin
/// checks them for changes in the game's thread at every GE sync, the
/// others only in its copy thread. Checking all of them in the game's
/// thread (up to 600 KiB, ~1.6 ms) made Final Fantasy's battle-start rays
/// miss every third vblank.
pub const RECENT_FRAMES: u32 = 2;
/// Blocks after an unready one that are requested with it. A model's lists
/// and vertices often lie together: Monster Hunter Freedom's dragon reads
/// from 0x0414E000 to past 0x0415E000, and with 64 blocks its vertices
/// beyond them missed after the walk's first wait, so its arrival frame was
/// held back (2026-12-18). The copy of 64 KiB more adds ~0.7 ms to such a
/// wait (MHF's quest, a list block missed every 15-25 s: 2.7-3.0 -> 3.4-3.9
/// ms).
pub const LOOKAHEAD_BLOCKS: usize = 128;
/// A ready block read again after this many frames without reads is
/// distrusted for [`DISTRUST_FRAMES`] frames. The plugin keeps only the
/// recently read ranges current at each enqueue (copied whole, or checked in
/// the game's thread); the others only in its copy thread, some time later.
/// Monster Hunter Freedom (2026-11-18): entering the house, a list CALLed a
/// model's sublist at 0x041B6400, a look-ahead block from the village still
/// holding the village's bytes in our copy. The walk ran them as commands
/// (SCREEN_OFFSET_X became 404, the game never sends it again) and the house
/// stayed black for good, in 3 of 8 loads. A loading screen is far longer
/// than this. Not for a block whose previous block was read this frame or
/// the last one: MHF writes its lists in VRAM as a ring that moves on ~0.35
/// KiB per frame, each new block read again one lap later; distrusting each
/// in turn held the picture for ~4 s at a time (the game froze for a few
/// seconds while talking to a villager). Read on from a block just read,
/// it is what the copy kept current before this rule, and worked.
pub const STALE_FRAMES: u32 = 16;
/// How long at most a block back after a pause is not read: by then it has
/// been recent at two enqueues, so the plugin has copied or checked it.
/// Usually it is trusted much sooner: the distrusted block gets a range of
/// its own in the next plan (also mid-frame, while the walk waits), which
/// the plugin copies in full as a range new to its table, and is trusted
/// once that copy is confirmed. Running through MHF's village, three such
/// blocks in a row (the walk finds one after the other) held 9 frames, the
/// picture frozen ~0.3 s (2026-11-20).
pub const DISTRUST_FRAMES: u32 = 3;
/// The ranges a plan gives the blocks to be copied again (runs joined over
/// growing gaps until they fit).
pub const REFRESH_RUNS: usize = 4;
/// Unused blocks between used ones that are requested too, so the plugin
/// gets few ranges (doubled until the ranges fit into the table).
pub const GAP_BLOCKS: usize = 8;

/// Exact spans in the plugin's span list at most ([`SpanRequests`],
/// `psp_link::SpanTable`).
pub const MAX_SPANS: usize = 128;
/// A read of at most this many bytes, inside one block, may be a span (a
/// 256-colour palette of 32-bit colours is 1 KiB).
pub const MAX_SPAN_BYTES: u32 = 1024;
/// All spans together at most: the plugin copies every one of them at each
/// list enqueue, in the game's thread (~7 us per KiB).
pub const SPAN_LIST_BYTES: u32 = 16 * 1024;

/// A palette pool is listed in spans of this size (what the plugin copies at
/// once with interrupts off, `psp_copy::COPY_PIECE_BYTES`).
const POOL_PIECE_BYTES: u32 = crate::psp_copy::COPY_PIECE_BYTES;

/// Unready spans' blocks remembered per frame (`VramRequests::span_ready`);
/// past that, their reads ask for the blocks.
const SPAN_WAIT_BLOCKS: usize = 16;

/// A game's frame longer than this missed a refresh (PSP time, us).
const LATE_FRAME_US: u32 = 25_000;
/// How long after the game last fell behind its 60 frames a second its
/// thread checks only the textures in use (`VramRequests::narrow`).
const HURRY_FRAMES: u32 = 75;
/// Bytes of a recent range no recent texture uses, from which on it is cut.
const NARROW_FROM: u32 = 128 * 1024;
/// Frames the cut stays where it is, at least: each new one is a new table,
/// whose ranges the plugin copies in full.
const NARROW_KEEP: u32 = 16;

/// A frame's time is noted before its plan is made (debug `narrowsoon`,
/// default on); off: after it, so a cut came one plan later. Final
/// Fantasy's battle start misses every third frame, the rule holds one frame
/// after the second miss, and the table of the plan after that was copied
/// (466 KiB, new ranges in full) into the third frame again, the one without
/// time to spare: missed too, in four starts of four (2026-12-20).
pub static NARROW_SOON: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Cut the recent texture ranges while the game misses refreshes (debug
/// `narrowranges`, default on).
pub static NARROW_RANGES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// One table entry: bytes from the start of VRAM (NativeResVramRange).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct VramRange {
    pub offset: u32,
    pub size: u32,
}

/// The VRAM a texture's `size` bytes at PSP `address` (also in a mirror)
/// are read from: one range, or two where they run past VRAM's end (the
/// rest from VRAM's start, `memory::vram_wrap`); unused ones have size 0,
/// both outside VRAM.
pub fn texture_ranges(address: u32, size: u32) -> [VramRange; 2] {
    let folded = crate::memory::fold_vram_mirror(address & 0x0FFF_FFFF);
    let Some(offset) = folded.checked_sub(VRAM_START).filter(|&offset| offset < VRAM_SIZE) else {
        return [VramRange::default(); 2];
    };
    match crate::memory::vram_wrap(folded, size) {
        Some(inside) => [VramRange { offset, size: inside }, VramRange { offset: 0, size: size - inside }],
        None => [VramRange { offset, size }, VramRange::default()],
    }
}

/// The table the plugin should have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub ranges: [VramRange; MAX_RANGES],
    pub count: usize,
    /// Bit i: `ranges[i]` is recent (see [`RECENT_FRAMES`]).
    pub recent_mask: u32,
    /// The recent ranges checked by samples at the enqueue, not copied whole
    /// (`VramRequests::narrow`: the range they were cut from was too big for
    /// that, and the whole copy costs more than the samples).
    pub samples_only: bool,
}

impl Plan {
    const EMPTY: Plan = Plan { ranges: [VramRange { offset: 0, size: 0 }; MAX_RANGES], count: 0, recent_mask: 0, samples_only: false };

    pub fn ranges(&self) -> &[VramRange] {
        &self.ranges[..self.count]
    }
}

/// **Exact spans**: small reads (palettes) the plugin copies byte for byte
/// instead of in 1 KiB blocks.
///
/// Kenka Bancho keeps ~110 palettes of 16 colours in its framebuffers'
/// padding (x 480-495 of 512-pixel rows). Requested as blocks, each palette
/// brought 224-256 screen pixels with it, and the block runs joined over the
/// gaps covered most of both framebuffers: the plugin's change check found
/// 300-650 blocks changed a frame (the GE redraws the screen) and compared
/// and copied them in the game's thread, 6-10 ms a frame, and every change
/// made the display re-check its VRAM textures. As spans, the plugin copies
/// just the palettes' bytes (~7 KiB) at each enqueue.
///
/// A span is an exact (offset, size) pair, as the read asked for it: ready
/// once a generation that lists it is copied. The plugin copies every span
/// whole at each list enqueue, so a listed span is never stale (no
/// distrust after a pause, unlike blocks). Spans unread for [`KEEP_FRAMES`]
/// frames leave the list. A read that can't be a span (too big, across a
/// block, list full) is not handled here: the caller asks for its blocks.
///
/// Where a game keeps its palettes in one place ([`PalettePool`]), that
/// place is listed as a whole.
pub struct SpanRequests {
    pool: PalettePool,
    entries: [SpanEntry; MAX_SPANS],
    /// Entries in use, sorted by (offset, size).
    count: usize,
    /// Bytes of the spans in use.
    bytes: u32,
    /// The list differs from the one last published.
    changed: bool,
}

/// **A game's palette pool** (`game_quirks::palette_pool`): the part of VRAM
/// it keeps all its palettes in, copied as a whole at each list enqueue once
/// one of them is read, instead of palette by palette.
///
/// Need for Speed Underground Rivals keeps ~160 palettes in the last 46 KiB
/// of VRAM. A palette not on the list yet makes the walk wait until the
/// plugin's copy thread runs, i.e. until the game idles: 12-21 ms with the
/// game waiting for the walk after it, a 37-47 ms game frame each time a
/// texture came into view that no frame of the last [`KEEP_FRAMES`] had
/// drawn (9 in 75 s of driving, 2026-12-15). The whole pool's copy takes
/// 0.2-0.4 ms more than its ~40 listed palettes' did, and the blocks no
/// longer read there (below) save the enqueue's check as much.
///
/// The game fills VRAM with textures from below and with palettes from the
/// end down, and they meet at another place on every stretch of track: the
/// pool starts where the highest texture requested ends (`start`).
///
/// As exact as single spans: the same copy at the same moments. The
/// capture's block reads in it (a palette that changes every frame, read at
/// the walk's start: `early_palettes`) are answered from it too
/// ([`VramRequests::block_ready`]); as blocks they brought
/// [`LOOKAHEAD_BLOCKS`] more. No texture may lie in it: a span's copy is not
/// counted in `psp_link::VramRequestTable::changes`, the plugin's check of a
/// texture in the same bytes would find them copied already, and the display
/// would never hear that the texture changed. (What else goes by the
/// plugin's change stamps is safe: while they are kept, a span's copy stamps
/// what it changes.)
#[derive(Clone, Copy)]
struct PalettePool {
    /// The most it may take (the game's; size 0: none).
    range: VramRange,
    /// Where it starts now: the end of the last texture in `range`.
    start: u32,
    /// `frame + 1` of the frame that last read a palette in it.
    last_used: u32,
    listed: bool,
    /// The plugin's copy holds it from here to its end, and keeps it up to
    /// date; `NOT_COPIED`: none of it.
    ready_from: u32,
    /// As `ready_from` once the published generation is copied.
    pending_from: u32,
}

/// `PalettePool::ready_from`: nothing.
const NOT_COPIED: u32 = u32::MAX;

impl PalettePool {
    const NONE: PalettePool = PalettePool::of(VramRange { offset: 0, size: 0 });

    const fn of(range: VramRange) -> PalettePool {
        PalettePool { range, start: range.offset, last_used: 0, listed: false, ready_from: NOT_COPIED, pending_from: NOT_COPIED }
    }

    fn end(&self) -> u32 {
        self.range.offset + self.range.size
    }

    fn holds(&self, range: VramRange) -> bool {
        range.offset >= self.start && range.offset + range.size <= self.end()
    }

    /// The textures requested end at `textures_end` (of those that reach
    /// into `range`). True if the part to copy changed.
    ///
    /// What is above a later start was copied with the rest; below an
    /// earlier one it has to be copied first (`ready_from`). However little
    /// lower the textures end, it goes down there: the game puts palettes in
    /// that room. (A new table for the plugin each time, but a texture that
    /// comes and goes with the view counts for [`KEEP_FRAMES`] frames more.)
    fn set_start(&mut self, textures_end: u32) -> bool {
        let start = textures_end.next_multiple_of(4).clamp(self.range.offset, self.end());
        if start == self.start {
            return false;
        }
        self.start = start;
        self.ready_from = self.ready_from.max(start);
        self.pending_from = self.pending_from.max(start);
        self.listed
    }

    /// The spans it takes in the plugin's list (one per `POOL_PIECE_BYTES`).
    fn pieces(&self) -> impl Iterator<Item = VramRange> {
        let end = self.end();
        (self.start..end)
            .step_by(POOL_PIECE_BYTES as usize)
            .map(move |offset| VramRange { offset, size: (end - offset).min(POOL_PIECE_BYTES) })
    }

    /// The most `pieces` can be.
    fn most_pieces(&self) -> usize {
        self.range.size.div_ceil(POOL_PIECE_BYTES) as usize
    }

    fn unlist(&mut self) {
        (self.listed, self.ready_from, self.pending_from) = (false, NOT_COPIED, NOT_COPIED);
    }
}

#[derive(Clone, Copy)]
struct SpanEntry {
    range: VramRange,
    /// `frame + 1` of the frame that last read it (as `block_last_used`).
    last_used: u32,
    /// The plugin's copy holds it and keeps it up to date.
    ready: bool,
    /// Published, copy not confirmed yet.
    pending: bool,
}

impl SpanRequests {
    const EMPTY: SpanEntry = SpanEntry { range: VramRange { offset: 0, size: 0 }, last_used: 0, ready: false, pending: false };

    pub const fn new() -> Self {
        SpanRequests { pool: PalettePool::NONE, entries: [Self::EMPTY; MAX_SPANS], count: 0, bytes: 0, changed: false }
    }

    /// Nothing listed; the game's pool stays known.
    fn emptied(&self) -> Self {
        let mut empty = Self::new();
        empty.pool = PalettePool::of(self.pool.range);
        empty
    }

    /// The spans to publish ([`SpanRequests::len`] of them): the single ones
    /// sorted, then the palette pool's.
    pub fn ranges(&self) -> impl Iterator<Item = VramRange> + '_ {
        let single = self.entries[..self.count].iter().map(|entry| entry.range);
        single.chain(self.pool.pieces().filter(|_| self.pool.listed))
    }

    pub fn len(&self) -> usize {
        self.count + if self.pool.listed { self.pool.pieces().count() } else { 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Takes the game's palette pool (size 0: none).
    fn set_pool(&mut self, range: VramRange) {
        if range != self.pool.range {
            self.changed |= self.pool.listed;
            self.pool = PalettePool::of(range);
        }
    }

    /// `read` of `range` in the pool.
    fn read_pool(&mut self, range: VramRange, mark: u32) -> bool {
        self.pool.last_used = mark;
        if !self.pool.listed {
            self.pool.listed = true;
            self.changed = true;
        }
        range.offset >= self.pool.ready_from
    }

    /// The list differs from the one last published.
    pub fn changed(&self) -> bool {
        self.changed
    }

    /// The span `range` read in the frame marked `mark` (`frame + 1`):
    /// Some(true) if the plugin's copy holds it, Some(false) if it is
    /// requested now (or still on its way), None if it can't be a span.
    fn read(&mut self, range: VramRange, mark: u32) -> Option<bool> {
        let in_pool = self.pool.holds(range);
        if in_pool && self.read_pool(range, mark) {
            return Some(true);
        }
        let key = |entry: &SpanEntry| (entry.range.offset, entry.range.size);
        let found = self.entries[..self.count].binary_search_by_key(&(range.offset, range.size), key);
        match found {
            Ok(index) => {
                let entry = &mut self.entries[index];
                entry.last_used = mark;
                Some(entry.ready)
            }
            // With the pool's copy; a span from before it was listed (above)
            // serves until then.
            Err(_) if in_pool => Some(false),
            Err(index) => {
                if self.count == MAX_SPANS - self.pool.most_pieces() || self.bytes + range.size > SPAN_LIST_BYTES {
                    return None;
                }
                self.entries.copy_within(index..self.count, index + 1);
                self.entries[index] = SpanEntry { range, last_used: mark, ready: false, pending: false };
                self.count += 1;
                self.bytes += range.size;
                self.changed = true;
                Some(false)
            }
        }
    }

    /// Drops the spans not read for [`KEEP_FRAMES`] frames before `frame`.
    fn forget_old(&mut self, frame: u32) {
        let mut kept = 0;
        for i in 0..self.count {
            let entry = self.entries[i];
            if frame.wrapping_sub(entry.last_used) < KEEP_FRAMES {
                self.entries[kept] = entry;
                kept += 1;
            } else {
                self.bytes -= entry.range.size;
                self.changed = true;
            }
        }
        self.count = kept;
        if self.pool.listed && frame.wrapping_sub(self.pool.last_used) >= KEEP_FRAMES {
            self.pool.unlist();
            self.changed = true;
        }
    }

    /// The list was published: its unready spans get ready once that
    /// generation is copied. True if any is pending.
    fn published(&mut self) -> bool {
        self.changed = false;
        self.pool.pending_from = if self.pool.listed { self.pool.start } else { NOT_COPIED };
        let mut any = self.pool.pending_from < self.pool.ready_from;
        for entry in &mut self.entries[..self.count] {
            entry.pending = !entry.ready;
            any |= entry.pending;
        }
        any
    }

    /// The published generation was copied.
    fn note_copied(&mut self) {
        self.pool.ready_from = self.pool.ready_from.min(self.pool.pending_from);
        self.pool.pending_from = NOT_COPIED;
        for entry in &mut self.entries[..self.count] {
            entry.ready |= entry.pending;
            entry.pending = false;
        }
    }
}

impl Default for SpanRequests {
    fn default() -> Self {
        Self::new()
    }
}

pub struct VramRequests {
    /// Counts `plan` calls.
    frame: u32,
    /// Exact spans (palettes), if the plugin takes them ([`SpanRequests`]).
    spans: SpanRequests,
    spans_on: bool,
    /// Blocks of spans found unready in this frame (`span_ready`): the
    /// caller then reads the span at once, through its blocks, and that read
    /// must fail without asking for the block (it would stay requested for
    /// KEEP_FRAMES frames, screen pixels and all).
    span_wait_blocks: [u16; SPAN_WAIT_BLOCKS],
    span_wait_count: usize,
    texture_ranges: [VramRange; MAX_TEXTURE_RANGES],
    texture_last_used: [u32; MAX_TEXTURE_RANGES],
    texture_count: usize,
    /// `frame + 1` when the capture last read the block; 0 = never.
    block_last_used: [u32; BLOCKS],
    /// The plugin's copy holds the block (and keeps it up to date).
    ready: [bool; BLOCKS],
    /// Requested, copy not confirmed yet.
    pending: [bool; BLOCKS],
    any_pending: bool,
    pending_generation: u32,
    /// Whole blocks the last plan covers.
    covered: [bool; BLOCKS],
    /// Reads of unready blocks since the last `take_missing`.
    missing: u32,
    /// The first unready address read (0: none), for the log.
    first_missing: u32,
    /// Blocks the last plan requested for the capture (for the log).
    capture_blocks: u32,
    /// `frame` up to which a block back after a pause is not read
    /// ([`STALE_FRAMES`]); 0 = trusted.
    distrusted_until: [u32; BLOCKS],
    /// Distrusted blocks to be copied again in full (ranges of their own in
    /// the plans, see DISTRUST_FRAMES) until a copy is confirmed.
    refresh_wanted: [bool; BLOCKS],
    /// `refresh_wanted` blocks in a range new to the plugin's table of a
    /// published plan, copy not confirmed yet.
    refresh_pending: [bool; BLOCKS],
    /// `frame + 1` when a copy of the block in full was last confirmed (0 =
    /// never): counts as a read for STALE_FRAMES.
    refreshed_at: [u32; BLOCKS],
    /// The last plan built, and the last two published (the plugin's table:
    /// a range in it isn't new to the plugin, so not copied in full again;
    /// the one before, as the plugin may not have taken the last one yet).
    built: Plan,
    table: Plan,
    previous_table: Plan,
    /// Frames without a read after which a kept block is copied again in
    /// full before it turns stale (0 = off), see [`VramRequests::set_pre_refresh`].
    pre_refresh: u32,
    /// Blocks marked for a copy ahead since the last `take_pre_refreshed`.
    pre_refreshed: u32,
    /// The last frames that missed a refresh (bit 0: the latest), see
    /// `note_frame_time`.
    late_frames: u8,
    /// Frames left of `HURRY_FRAMES`.
    hurry: u32,
    /// Where `narrow` cuts (size 0: nowhere), and the `frame` it was set.
    cut: VramRange,
    cut_at: u32,
}

impl Default for VramRequests {
    fn default() -> Self {
        Self::new()
    }
}

impl VramRequests {
    pub const fn new() -> Self {
        VramRequests {
            frame: 0,
            spans: SpanRequests::new(),
            spans_on: false,
            span_wait_blocks: [0; SPAN_WAIT_BLOCKS],
            span_wait_count: 0,
            texture_ranges: [VramRange { offset: 0, size: 0 }; MAX_TEXTURE_RANGES],
            texture_last_used: [0; MAX_TEXTURE_RANGES],
            texture_count: 0,
            block_last_used: [0; BLOCKS],
            ready: [false; BLOCKS],
            pending: [false; BLOCKS],
            any_pending: false,
            pending_generation: 0,
            covered: [false; BLOCKS],
            missing: 0,
            first_missing: 0,
            capture_blocks: 0,
            distrusted_until: [0; BLOCKS],
            refresh_wanted: [false; BLOCKS],
            refresh_pending: [false; BLOCKS],
            refreshed_at: [0; BLOCKS],
            built: Plan::EMPTY,
            table: Plan::EMPTY,
            previous_table: Plan::EMPTY,
            pre_refresh: 0,
            pre_refreshed: 0,
            late_frames: 0,
            hurry: 0,
            cut: VramRange { offset: 0, size: 0 },
            cut_at: 0,
        }
    }

    /// Forgets everything (not recording; the next plan is empty).
    pub fn reset(&mut self) {
        let (frame, pre_refresh, spans_on, spans) = (self.frame, self.pre_refresh, self.spans_on, self.spans.emptied());
        *self = Self::new();
        self.spans = spans;
        self.frame = frame;
        self.pre_refresh = pre_refresh;
        self.spans_on = spans_on;
        // The plugin may still hold spans: the next publish empties them.
        self.spans.changed = true;
    }

    /// Whether the plugin takes exact spans (its span list is there: a
    /// plugin from before them, e.g. a savestate's, has none). Off forgets
    /// them; their reads then ask for blocks again.
    pub fn set_spans_on(&mut self, on: bool) {
        if on != self.spans_on {
            self.spans_on = on;
            self.spans = self.spans.emptied();
            // An empty list differs from the one the plugin may hold.
            self.spans.changed = true;
        }
    }

    /// The part of VRAM the game keeps its palettes in
    /// (`game_quirks::palette_pool`), copied as a whole; `None`: every
    /// palette a span of its own.
    pub fn set_palette_pool(&mut self, pool: Option<VramRange>) {
        self.spans.set_pool(pool.unwrap_or_default());
    }

    /// The palette pool starts behind the kept texture ranges' ends.
    fn place_palette_pool(&mut self) {
        let pool = &mut self.spans.pool;
        let ends = self.texture_ranges[..self.texture_count].iter().map(|range| range.offset + range.size);
        let last = ends.filter(|&end| end > pool.range.offset).max().unwrap_or(0);
        self.spans.changed |= pool.set_start(last);
    }

    pub fn spans_on(&self) -> bool {
        self.spans_on
    }

    /// The exact spans to publish with the plan ([`SpanRequests`]).
    pub fn spans(&self) -> &SpanRequests {
        &self.spans
    }

    /// A small read (a palette) of `bytes` at physical `address` in VRAM, as
    /// an exact span ([`SpanRequests`]): Some(true) if the plugin's copy
    /// holds it, Some(false) if not yet (requested now; counted as missing,
    /// as an unready block), None if it can't be a span (spans off, too big,
    /// across two blocks outside the palette pool, the list full): then ask
    /// for its blocks
    /// ([`VramRequests::block_ready`]).
    pub fn span_ready(&mut self, address: u32, bytes: u32) -> Option<bool> {
        if !self.spans_on || bytes == 0 || bytes > MAX_SPAN_BYTES {
            return None;
        }
        let offset = address.checked_sub(VRAM_START)?;
        let last = offset.checked_add(bytes - 1)?;
        let range = VramRange { offset, size: bytes };
        let one_block = offset / BLOCK_SIZE == last / BLOCK_SIZE;
        if last >= VRAM_SIZE || !(one_block || self.spans.pool.holds(range)) {
            return None;
        }
        let ready = self.spans.read(range, self.frame + 1)?;
        if !ready {
            if self.first_missing == 0 {
                self.first_missing = address;
            }
            self.missing += 1;
            let block = (offset / BLOCK_SIZE) as u16;
            if self.span_wait_count < SPAN_WAIT_BLOCKS && !self.span_wait_blocks[..self.span_wait_count].contains(&block) {
                self.span_wait_blocks[self.span_wait_count] = block;
                self.span_wait_count += 1;
            }
        }
        Some(ready)
    }

    /// Kept blocks the capture hasn't read for `frames` frames are copied
    /// again in full (ranges of their own, as a distrusted block's) before
    /// they turn stale; 0 = off, values from [`STALE_FRAMES`] on do nothing.
    ///
    /// Why: a block back after [`STALE_FRAMES`] frames without a read is
    /// distrusted, and the walk that finds it waits for its copy in full
    /// (`distrusted`). The plugin makes that copy in its copy thread, which
    /// gets the PSP's CPU only when the game idles: in Monster Hunter
    /// Freedom's quest field the walk reads the scene list after the
    /// frame's only GE sync, so the copy came ~23-25 ms later, once every
    /// ~6-12 s (a model back in view), and the game then waited 14-17 ms in
    /// its next sync for our walk (a 46-50 ms game frame). Copied again
    /// while it is still unread, the block is trusted when it comes back.
    ///
    /// Exact by the same rule as today: a block copied in full within
    /// [`STALE_FRAMES`] frames counts as read (`refreshed_at`), whether that
    /// copy came from a distrust or ahead of one.
    pub fn set_pre_refresh(&mut self, frames: u32) {
        self.pre_refresh = frames;
    }

    /// Blocks marked for a copy ahead (`set_pre_refresh`) since the last call.
    pub fn take_pre_refreshed(&mut self) -> u32 {
        core::mem::take(&mut self.pre_refreshed)
    }

    /// The capture is about to read the 1 KiB block at physical `address`
    /// (in VRAM). True if the plugin's copy holds it; otherwise it gets
    /// requested, with the blocks after it.
    pub fn block_ready(&mut self, address: u32) -> bool {
        let Some(block) = address.checked_sub(VRAM_START).map(|offset| (offset / BLOCK_SIZE) as usize) else {
            return false;
        };
        if block >= BLOCKS {
            return false;
        }
        let range = VramRange { offset: block as u32 * BLOCK_SIZE, size: BLOCK_SIZE };
        if self.spans_on && self.spans.pool.holds(range) {
            let ready = self.spans.read_pool(range, self.frame + 1);
            if !ready {
                if self.first_missing == 0 {
                    self.first_missing = address;
                }
                self.missing += 1;
            }
            return ready;
        }
        if !self.ready[block] && self.span_wait_blocks[..self.span_wait_count].contains(&(block as u16)) {
            // The read of a span just requested (counted missing there).
            return false;
        }
        let stale = self.stale(block);
        self.block_last_used[block] = self.frame + 1;
        if !self.ready[block] && self.first_missing == 0 {
            self.first_missing = address;
        }
        if self.ready[block] {
            if stale && !self.previous_block_recent(block) {
                self.distrusted_until[block] = self.frame + DISTRUST_FRAMES;
                // The draws may read more blocks back after the pause
                // (vertices, indices: no wait for those): all stale blocks
                // are copied again with this one.
                for other in 0..BLOCKS {
                    if self.ready[other] && self.stale(other) {
                        self.refresh_wanted[other] = true;
                    }
                }
            }
            if self.distrusted_until[block] != 0 && (self.distrusted_until[block].wrapping_sub(self.frame) as i32) > 0 {
                // Back after a pause: maybe stale (see STALE_FRAMES). Read
                // as missing, so the walk stops here and waits, and copied
                // again in full.
                self.refresh_wanted[block] = true;
                if self.first_missing == 0 {
                    self.first_missing = address;
                }
                self.missing += 1;
                return false;
            }
            self.distrusted_until[block] = 0;
            return true;
        }
        for next in block + 1..(block + LOOKAHEAD_BLOCKS).min(BLOCKS) {
            self.block_last_used[next] = self.frame + 1;
        }
        self.missing += 1;
        false
    }

    /// The block at physical `address` is in the plugin's copy but
    /// distrusted after a pause (`DISTRUST_FRAMES`): `block_ready` said no
    /// only until it is copied again in full, which its own range in the
    /// next plan does quickly (unlike a block never copied, whose copy may
    /// not come within a wait).
    pub fn distrusted(&self, address: u32) -> bool {
        let Some(block) = address.checked_sub(VRAM_START).map(|offset| (offset / BLOCK_SIZE) as usize) else {
            return false;
        };
        block < BLOCKS
            && self.ready[block]
            && self.distrusted_until[block] != 0
            && (self.distrusted_until[block].wrapping_sub(self.frame) as i32) > 0
    }

    /// `block_ready` for a check that reads nothing itself (the walk's kept
    /// blocks, `kept_unchanged`): a no requests the block but is not a
    /// missing read, the read that follows counts its own. Counted twice,
    /// a block that the read then waited for still left the frame incomplete
    /// (Monster Hunter Freedom's quest, a list block back every 8-60 s:
    /// its frame held back although the copy had come).
    pub fn ready_now(&mut self, address: u32) -> bool {
        let (missing, first_missing) = (self.missing, self.first_missing);
        let ready = self.block_ready(address);
        if !ready {
            self.missing = missing;
            self.first_missing = first_missing;
        }
        ready
    }

    /// After `block_ready` said no to a data read (vertices, indices,
    /// palettes) at `address`: waiting for the plugin's copy right there can
    /// make the block ready within the frame. Always so for a block only
    /// distrusted; with `never_copied` also for a block that is not in the
    /// copy yet (its run was requested by the failed read, so the mid-frame
    /// plan carries it). Monster Hunter Freedom entering a quest
    /// (2026-12-18): the new map's lists were waited for, its index and
    /// vertex blocks were not, and the map's first two frames were held back.
    pub fn wait_helps(&self, address: u32, never_copied: bool) -> bool {
        self.distrusted(address) || (never_copied && (VRAM_START..VRAM_START + VRAM_SIZE).contains(&address))
    }

    /// A published plan's copy is still out (`note_copied`).
    pub fn copy_pending(&self) -> bool {
        self.any_pending
    }

    /// Neither read nor copied again in full for STALE_FRAMES frames or
    /// more (but read before).
    fn stale(&self, block: usize) -> bool {
        self.block_last_used[block] != 0 && self.unread_frames(block) >= STALE_FRAMES
    }

    /// The block before `block` was read in this frame or the last one: a
    /// read going on from it (a list growing through VRAM), see
    /// [`STALE_FRAMES`].
    fn previous_block_recent(&self, block: usize) -> bool {
        let Some(previous) = block.checked_sub(1) else {
            return false;
        };
        let last = self.block_last_used[previous];
        last != 0 && (self.frame + 1).wrapping_sub(last) < RECENT_FRAMES
    }

    /// Reads of unready blocks since the last call (0 = the frame read
    /// nothing it lacked).
    pub fn take_missing(&mut self) -> u32 {
        self.first_missing = 0;
        core::mem::take(&mut self.missing)
    }

    /// The first unready address read since `take_missing` (0: none), for
    /// the log.
    pub fn first_missing(&self) -> u32 {
        self.first_missing
    }

    /// Reads of unready blocks so far in this frame.
    pub fn missing(&self) -> u32 {
        self.missing
    }

    /// Sets the count of unready reads: after a walk that stopped at a block
    /// waited for its copy and went on, its failed read no longer leaves the
    /// frame incomplete.
    pub fn set_missing(&mut self, missing: u32) {
        self.missing = missing;
    }

    /// Blocks the last plan requested for the capture.
    pub fn capture_blocks(&self) -> u32 {
        self.capture_blocks
    }

    /// After each frame: `textures` are the VRAM byte ranges (offsets from
    /// the start of VRAM) the frame's textures use, `None` when not
    /// recording (then nothing is requested). `copied_generation` is the
    /// plugin's latest. Returns the table the plugin should have.
    pub fn plan(&mut self, textures: Option<&mut dyn Iterator<Item = VramRange>>, copied_generation: u32) -> Plan {
        self.frame = self.frame.wrapping_add(1);
        let Some(textures) = textures else {
            self.reset();
            return Plan::EMPTY;
        };
        self.mark_pre_refresh();
        self.hurry = self.hurry.saturating_sub(1);
        self.build_plan(textures, copied_generation)
    }

    /// The time between the game's last two flips (PSP time). A game that
    /// makes most refreshes but missed 2 to 4 of the last 8 is close to its
    /// 60 frames a second: `narrow` then spares its thread. (Asked at a frame
    /// on time: a game at 30 has none. One long frame is a load.) Called
    /// before that frame's `plan` (`NARROW_SOON`).
    pub fn note_frame_time(&mut self, us: u32) {
        let late = us > LATE_FRAME_US;
        self.late_frames = self.late_frames << 1 | late as u8;
        if !late && (2..=4).contains(&self.late_frames.count_ones()) {
            self.hurry = HURRY_FRAMES;
        }
    }

    /// The plugin checks the recent ranges in the game's thread, at each
    /// enqueue and GE sync, and a joined range is recent as a whole. Final
    /// Fantasy's battle start draws one 128 KiB texture of a 466 KiB range
    /// (the rest: the field's), while every third frame the game copies the
    /// screen to RAM with barely a millisecond to spare: the checks made it
    /// miss the refresh, 45 frames a second for 59 (2026-12-19).
    ///
    /// So while the game misses refreshes (`note_frame_time`), the biggest
    /// recent range is cut around the textures in use, and only the pieces
    /// with one are recent. The others are checked by the copy thread like
    /// any unused range. Only then: what the game loads into such a piece and
    /// draws in the same frame would be seen a frame late. The cut stays
    /// while other textures come into use (their pieces turn recent, the
    /// table stays). Not where the capture reads blocks of its own (lists,
    /// vertices). Returns the new count of ranges.
    fn narrow(&mut self, plan: &mut Plan, count: usize) -> usize {
        if self.hurry == 0 || !NARROW_RANGES.load(core::sync::atomic::Ordering::Relaxed) {
            self.cut.size = 0;
            return count;
        }
        if count + 2 > MAX_RANGES - CAPTURE_ROOM || (0..BLOCKS).any(|block| self.block_used(block)) {
            return count;
        }
        let end = |range: &VramRange| range.offset + range.size;
        let recent = |i: &usize| plan.recent_mask & (1 << *i) != 0;
        let Some(i) = (0..count).filter(recent).max_by_key(|&i| plan.ranges[i].size) else {
            return count;
        };
        let range = plan.ranges[i];
        let frame = self.frame;
        let (textures, last_used) = (&self.texture_ranges[..self.texture_count], &self.texture_last_used);
        // The recent textures over `piece`: from where to where, whole blocks.
        let used = |piece: &VramRange| {
            let over = textures
                .iter()
                .zip(last_used)
                .filter(|(texture, &last)| frame.wrapping_sub(last) < RECENT_FRAMES && texture.offset < end(piece) && end(texture) > piece.offset);
            over.fold(None, |sum: Option<(u32, u32)>, (texture, _)| {
                let (from, to) = (texture.offset / BLOCK_SIZE * BLOCK_SIZE, end(texture).next_multiple_of(BLOCK_SIZE));
                let (from, to) = (from.max(piece.offset), to.min(end(piece)));
                Some(sum.map_or((from, to), |(first, last)| (first.min(from), last.max(to))))
            })
        };
        let Some((from, to)) = used(&range) else { return count };
        let held = self.cut.size != 0 && self.cut.offset >= range.offset && end(&self.cut) <= end(&range);
        let covers = held && self.cut.offset <= from && end(&self.cut) >= to;
        let wasted = range.size - (to - from);
        if !covers && wasted >= NARROW_FROM && (self.cut.size == 0 || frame.wrapping_sub(self.cut_at) >= NARROW_KEEP) {
            self.cut = VramRange { offset: from, size: to - from };
            self.cut_at = frame;
        } else if !held {
            return count;
        }
        let pieces = [(range.offset, self.cut.offset), (self.cut.offset, end(&self.cut)), (end(&self.cut), end(&range))];
        plan.recent_mask &= !(1 << i);
        plan.samples_only = true;
        let mut next = count;
        let mut place = Some(i);
        for (from, to) in pieces {
            if from == to {
                continue;
            }
            let piece = VramRange { offset: from, size: to - from };
            let at = place.take().unwrap_or_else(|| {
                next += 1;
                next - 1
            });
            plan.ranges[at] = piece;
            plan.recent_mask |= (used(&piece).is_some() as u32) << at;
        }
        next
    }

    /// Frames since the block was last read or copied again in full
    /// (`u32::MAX`: neither), counted as `stale` counts them.
    fn unread_frames(&self, block: usize) -> u32 {
        let since = |mark: u32| if mark == 0 { u32::MAX } else { (self.frame + 1).wrapping_sub(mark) };
        since(self.block_last_used[block]).min(since(self.refreshed_at[block]))
    }

    /// `set_pre_refresh`: once a kept block has gone `pre_refresh` frames
    /// unread, it and every other kept block unread for half as long are
    /// marked for a copy in full, so they come due together again (two plan
    /// changes per batch, the copy's range in and out: a changed plan makes
    /// new VRAM textures wait for its copy, `VramState::copy_pending`). Stale ones are taken along: copied
    /// in full, they are trusted again too. Looked at every `due / 2` frames
    /// only (a pass over every block, ~0.1 ms of the capture thread when run
    /// every frame): a block is then marked after `due` to `due * 3 / 2 - 1`
    /// frames unread, its copy confirmed a frame or two later, still within
    /// STALE_FRAMES for every allowed `due` below 11.
    fn mark_pre_refresh(&mut self) {
        let due = self.pre_refresh;
        if due == 0 || due >= STALE_FRAMES || self.frame % due.div_ceil(2) != 0 {
            return;
        }
        let candidate = |requests: &Self, block: usize| {
            requests.ready[block] && requests.block_used(block) && !requests.refresh_wanted[block] && !requests.block_recent(block)
        };
        if !(0..BLOCKS).any(|block| candidate(self, block) && self.unread_frames(block) >= due) {
            return;
        }
        for block in 0..BLOCKS {
            if candidate(self, block) && self.unread_frames(block) >= due.div_ceil(2) {
                self.refresh_wanted[block] = true;
                self.pre_refreshed += 1;
            }
        }
    }

    /// In the middle of a frame, when the walk stopped at a block never
    /// requested (new VRAM content: MHF CALLs a model's sublist it hadn't
    /// drawn for a while): the table with that block's run added, the
    /// frame's texture ranges as they are. If it differs from the plugin's,
    /// the capture publishes it and waits for the copy (the game waits in its
    /// GE sync meanwhile, where the plugin copies), instead of losing the
    /// rest of the list for this frame and the next.
    pub fn plan_mid_frame(&mut self, copied_generation: u32) -> Plan {
        // Seen from the frame's end, as `plan` will: this frame's reads are
        // marked `frame + 1` (`block_ready`).
        self.frame = self.frame.wrapping_add(1);
        let plan = self.build_plan(&mut core::iter::empty(), copied_generation);
        self.frame = self.frame.wrapping_sub(1);
        plan
    }

    /// Takes the plugin's `copied_generation`: blocks of a published plan
    /// it covers become ready. True if nothing published is still pending.
    pub fn note_copied(&mut self, copied_generation: u32) -> bool {
        if self.any_pending && copied_generation.wrapping_sub(self.pending_generation) as i32 >= 0 {
            self.spans.note_copied();
            for block in 0..BLOCKS {
                self.ready[block] |= self.pending[block];
                self.pending[block] = false;
                if self.refresh_pending[block] {
                    // Copied again in full since it came back: trusted.
                    self.refresh_pending[block] = false;
                    self.refresh_wanted[block] = false;
                    self.distrusted_until[block] = 0;
                    self.refreshed_at[block] = self.frame + 1;
                }
            }
            self.any_pending = false;
        }
        !self.any_pending
    }

    fn build_plan(&mut self, textures: &mut dyn Iterator<Item = VramRange>, copied_generation: u32) -> Plan {
        // A generation the plugin copied makes its blocks ready.
        self.note_copied(copied_generation);

        for range in textures {
            if range.size > 0 && range.offset < VRAM_SIZE && range.size <= VRAM_SIZE - range.offset {
                self.add_texture_range(range);
            }
        }
        self.forget_old_texture_ranges();
        self.place_palette_pool();
        self.spans.forget_old(self.frame);
        self.span_wait_count = 0;

        // Texture ranges first, then the capture's blocks.
        let mut plan = Plan::EMPTY;
        let texture_part = self.joined_texture_ranges(&mut plan);
        let texture_part = self.narrow(&mut plan, texture_part);
        // The capture's blocks: those read in the latest frames in runs of
        // their own, recent (the plugin copies recent ranges whole at the
        // enqueue while they fit `psp_copy::WHOLE_AT_ENQUEUE_BYTES`); the
        // older ones, still kept, after them. One run over both was ~616
        // KiB when MTX's title (attract demo lists) was left for the rider
        // select: too big to copy whole, and its wipe showed stale tiles.
        // Room kept for the distrusted blocks' ranges of their own.
        let refresh_room = self.refresh_runs().min(REFRESH_RUNS);
        let hot = self.add_block_ranges(&mut plan.ranges, texture_part, MAX_RANGES - 1 - refresh_room, |requests, block| {
            requests.block_used(block) && requests.block_recent(block)
        });
        for i in texture_part..hot {
            plan.recent_mask |= 1 << i;
        }
        plan.count = self.add_block_ranges(&mut plan.ranges, hot, MAX_RANGES - refresh_room, |requests, block| {
            requests.block_used(block) && !requests.block_recent(block)
        });
        plan.count = self.add_refresh_ranges(&mut plan, refresh_room);
        self.capture_blocks = (0..BLOCKS).filter(|&block| self.block_used(block)).count() as u32;

        // Only whole blocks a range covers are kept up to date by the plugin
        // (a texture range can start or end inside a block).
        self.covered = [false; BLOCKS];
        for range in plan.ranges() {
            let first = range.offset.div_ceil(BLOCK_SIZE) as usize;
            let end = ((range.offset + range.size) / BLOCK_SIZE) as usize;
            for block in first..end.min(BLOCKS) {
                self.covered[block] = true;
            }
        }
        for block in 0..BLOCKS {
            self.ready[block] &= self.covered[block];
            self.pending[block] &= self.covered[block];
        }
        self.built = plan;
        plan
    }

    /// Runs of neighbouring `refresh_wanted` blocks.
    fn refresh_runs(&self) -> usize {
        (0..BLOCKS).filter(|&block| self.refresh_wanted[block] && (block == 0 || !self.refresh_wanted[block - 1])).count()
    }

    /// Appends up to `room` ranges over the `refresh_wanted` blocks (runs
    /// joined over growing gaps until they fit), each new to the plugin (in
    /// neither its table nor this plan: it copies only new ranges in full),
    /// grown by a block at a time until it is. Returns the new count.
    fn add_refresh_ranges(&self, plan: &mut Plan, room: usize) -> usize {
        let mut runs = [VramRange::default(); MAX_RANGES];
        let found = self.add_block_ranges(&mut runs, 0, room, |requests, block| requests.refresh_wanted[block]);
        let mut count = plan.count;
        for run in &runs[..found] {
            if count >= MAX_RANGES {
                break;
            }
            let (mut first, mut last) = ((run.offset / BLOCK_SIZE) as usize, ((run.offset + run.size) / BLOCK_SIZE) as usize);
            let range_of = |first: usize, last: usize| VramRange { offset: first as u32 * BLOCK_SIZE, size: (last - first) as u32 * BLOCK_SIZE };
            let mut range = range_of(first, last);
            let known = |range: &VramRange| self.table.ranges().contains(range) || self.previous_table.ranges().contains(range);
            while (plan.ranges[..count].contains(&range) || known(&range)) && (first > 0 || last < BLOCKS) {
                if last < BLOCKS {
                    last += 1;
                } else {
                    first -= 1;
                }
                range = range_of(first, last);
            }
            plan.ranges[count] = range;
            count += 1;
        }
        count
    }

    /// The last plan was written to the shared table as `generation`: its
    /// blocks get ready once the plugin has copied that generation.
    pub fn published(&mut self, generation: u32) {
        if self.spans.published() {
            self.any_pending = true;
        }
        for block in 0..BLOCKS {
            if self.covered[block] && !self.ready[block] {
                self.pending[block] = true;
                self.any_pending = true;
            }
        }
        // Distrusted blocks in a range new to the plugin's table: it copies
        // that range in full, so they are trusted once this generation is
        // copied (`note_copied`).
        for range in self.built.ranges() {
            if self.table.ranges().contains(range) || self.previous_table.ranges().contains(range) {
                continue;
            }
            let first = (range.offset / BLOCK_SIZE) as usize;
            let end = ((range.offset + range.size) / BLOCK_SIZE) as usize;
            for block in first..end.min(BLOCKS) {
                if self.refresh_wanted[block] {
                    self.refresh_pending[block] = true;
                    self.any_pending = true;
                }
            }
        }
        self.previous_table = self.table;
        self.table = self.built;
        self.pending_generation = generation;
    }

    fn add_texture_range(&mut self, range: VramRange) {
        for i in 0..self.texture_count {
            if self.texture_ranges[i] == range {
                self.texture_last_used[i] = self.frame;
                return;
            }
        }
        if self.texture_count < MAX_TEXTURE_RANGES {
            self.texture_ranges[self.texture_count] = range;
            self.texture_last_used[self.texture_count] = self.frame;
            self.texture_count += 1;
        }
    }

    /// The texture ranges into the start of `plan`, joined until they fit
    /// MAX_RANGES - CAPTURE_ROOM: sorted, overlapping or touching ones
    /// joined, then, if still too many, aligned chunks over them (the gaps
    /// are copied too). A joined range is recent if one of its textures is.
    /// Returns how many ranges it took.
    fn joined_texture_ranges(&self, plan: &mut Plan) -> usize {
        let mut ranges = [(VramRange::default(), false); MAX_TEXTURE_RANGES];
        let count = self.texture_count;
        for i in 0..count {
            ranges[i] = (self.texture_ranges[i], self.frame.wrapping_sub(self.texture_last_used[i]) < RECENT_FRAMES);
        }
        let ranges = &mut ranges[..count];
        ranges.sort_unstable_by_key(|(range, _)| range.offset);
        let end = |range: &VramRange| range.offset + range.size;
        let join = |ranges: &mut [(VramRange, bool)], count: &mut usize, i: usize| {
            let (next, next_recent) = ranges[i + 1];
            let (range, recent) = &mut ranges[i];
            let joined_end = end(range).max(end(&next));
            range.size = joined_end - range.offset;
            *recent |= next_recent;
            ranges.copy_within(i + 2..*count, i + 1);
            *count -= 1;
        };
        let mut n = count;
        let mut i = 0;
        while i + 1 < n {
            if ranges[i + 1].0.offset <= end(&ranges[i].0) {
                join(ranges, &mut n, i);
            } else {
                i += 1;
            }
        }
        // Too many: aligned chunks over them (64 KiB, else coarser), joined
        // where they meet. Stable while the textures stay in the same
        // chunks: a plan that changes publishes a new table, and the VRAM
        // textures wait for its copy (`VramState::copy_pending`); joining
        // the closest pairs reshaped it nearly every frame.
        let mut chunk = 64 * 1024;
        while n > MAX_RANGES - CAPTURE_ROOM {
            for (range, _) in ranges[..n].iter_mut() {
                let first = range.offset / chunk * chunk;
                let last = end(range).div_ceil(chunk) * chunk;
                *range = VramRange { offset: first, size: last.min(VRAM_SIZE) - first };
            }
            let mut i = 0;
            while i + 1 < n {
                if ranges[i + 1].0.offset <= end(&ranges[i].0) {
                    join(ranges, &mut n, i);
                } else {
                    i += 1;
                }
            }
            chunk *= 2;
        }
        for (i, (range, recent)) in ranges[..n].iter().enumerate() {
            plan.ranges[i] = *range;
            if *recent {
                plan.recent_mask |= 1 << i;
            }
        }
        n
    }

    fn forget_old_texture_ranges(&mut self) {
        let mut kept = 0;
        for i in 0..self.texture_count {
            if self.frame.wrapping_sub(self.texture_last_used[i]) <= KEEP_FRAMES {
                self.texture_ranges[kept] = self.texture_ranges[i];
                self.texture_last_used[kept] = self.texture_last_used[i];
                kept += 1;
            }
        }
        self.texture_count = kept;
    }

    fn block_used(&self, block: usize) -> bool {
        let last = self.block_last_used[block];
        last != 0 && self.frame.wrapping_sub(last) < KEEP_FRAMES
    }

    /// Read within the latest [`RECENT_FRAMES`] frames.
    fn block_recent(&self, block: usize) -> bool {
        let last = self.block_last_used[block];
        last != 0 && self.frame.wrapping_sub(last) < RECENT_FRAMES
    }

    /// Appends the runs of the blocks `wanted` picks to `ranges[count..]`,
    /// using at most `ranges[..limit]`; if they don't fit, larger gaps are
    /// joined. Returns the new count.
    fn add_block_ranges(
        &self,
        ranges: &mut [VramRange; MAX_RANGES],
        count: usize,
        limit: usize,
        wanted: impl Fn(&Self, usize) -> bool,
    ) -> usize {
        let limit = limit.min(MAX_RANGES);
        let mut gap = GAP_BLOCKS;
        loop {
            let mut n = count;
            let mut fits = true;
            let mut block = 0;
            while block < BLOCKS {
                if !wanted(self, block) {
                    block += 1;
                    continue;
                }
                let mut end = block + 1; // one past the run's last wanted block
                let mut next = end;
                while next < BLOCKS && next <= end + gap {
                    if wanted(self, next) {
                        end = next + 1;
                    }
                    next += 1;
                }
                if n >= limit {
                    fits = false;
                    break;
                }
                ranges[n] = VramRange { offset: block as u32 * BLOCK_SIZE, size: (end - block) as u32 * BLOCK_SIZE };
                n += 1;
                block = end;
            }
            if fits || gap >= BLOCKS {
                return n;
            }
            gap *= 2;
        }
    }
}

/// Whether `texture` needs the plugin's VRAM copy, given the framebuffers
/// the display has render targets for (`display_targets`, PSP addresses, 0 =
/// none; nativeres_render.c publishes them) and the frame's shown framebuffer.
///
/// MTX samples framebuffers as textures while driving (2026-11-09): the VRAM
/// requests grew to 2.1-2.3 MB (nearly all of VRAM), and since the GE redraws
/// them every frame the plugin found ~800 changed blocks per frame and copied
/// them in the game's thread. The display doesn't use that copy where it has
/// a target at the texture's address: it samples the target (format < 4, not
/// the framebuffer the frame shows, as in nativeres_render.c). Those textures
/// aren't requested. Others are: a first try that skipped every recently
/// drawn framebuffer lost MTX's HUD (drawn into a third buffer the display
/// keeps no target for).
///
/// The shown framebuffer is drawn from its target too when the frame reads
/// it only in draws into other framebuffers (`screen_from_target`: core
/// `offscreen::screen_read_only_by_other_runs`, as the frame loop decides).
/// Kenka Bancho's 256x256 copy of every 3D frame reads the screen so; with
/// the copy requested, both framebuffers sat in the plugin's change check:
/// ~600 KiB compared and copied in the game's thread a frame (2026-12-06).
pub fn texture_needs_copy(
    texture: &crate::frame::TextureDescriptor,
    display_targets: &[u32],
    shown_framebuffer: u32,
    screen_from_target: bool,
) -> bool {
    let fold = |address: u32| crate::memory::fold_vram_mirror(address & 0x0FFF_FFFF);
    let address = fold(texture.address);
    let from_target = texture.format < 4
        && (address != fold(shown_framebuffer) || screen_from_target)
        && display_targets.iter().any(|&target| target != 0 && fold(target) == address);
    !from_target
}

/// The VRAM blocks of the textures the last plan left out because the display
/// has render targets for them (`texture_cache::is_render_target`): the
/// plugin copies and checks none of them in the game's thread.
///
/// Exact, as the display's texture cache decides by the same function over
/// the same list of targets: what is left out here it doesn't decode, so the
/// copy would not have been read, whatever the game's CPU or the GE wrote
/// there meanwhile. The list can only be older than the frame drawn: a target
/// given up since (no memory, its place taken, a new session). Then the
/// cache does want the bytes, finds their blocks here and in no requested
/// range, and waits as for any new texture (`misses_vram_copy`); the next
/// plan has the new list and asks for them.
///
/// Written by the capture with each plan, read by the display.
pub struct LeftOut {
    blocks: [core::sync::atomic::AtomicU32; BLOCKS / 32],
}

impl Default for LeftOut {
    fn default() -> Self {
        Self::new()
    }
}

impl LeftOut {
    pub const fn new() -> Self {
        LeftOut { blocks: [const { core::sync::atomic::AtomicU32::new(0) }; BLOCKS / 32] }
    }

    fn blocks_of(range: VramRange) -> core::ops::Range<usize> {
        if range.size == 0 || range.offset >= VRAM_SIZE {
            return 0..0;
        }
        let end = range.offset.saturating_add(range.size).min(VRAM_SIZE);
        (range.offset / BLOCK_SIZE) as usize..end.div_ceil(BLOCK_SIZE) as usize
    }

    /// The blocks of `ranges`, instead of the last plan's; returns how many.
    pub fn publish(&self, ranges: impl Iterator<Item = VramRange>) -> u32 {
        let mut bits = [0u32; BLOCKS / 32];
        for block in ranges.flat_map(Self::blocks_of) {
            bits[block / 32] |= 1 << (block % 32);
        }
        for (shared, &bits) in self.blocks.iter().zip(&bits) {
            shared.store(bits, core::sync::atomic::Ordering::Release);
        }
        bits.iter().map(|bits| bits.count_ones()).sum()
    }

    /// Whether some block of `range` was left out.
    pub fn touches(&self, range: VramRange) -> bool {
        Self::blocks_of(range).any(|block| self.blocks[block / 32].load(core::sync::atomic::Ordering::Acquire) >> (block % 32) & 1 != 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_address(block: u32) -> u32 {
        VRAM_START + block * BLOCK_SIZE
    }

    fn no_textures() -> core::iter::Empty<VramRange> {
        core::iter::empty()
    }

    /// One frame: plan (nothing from textures), publish as `generation`.
    fn frame(requests: &mut VramRequests, copied: u32, generation: u32) -> Plan {
        let plan = requests.plan(Some(&mut no_textures()), copied);
        requests.published(generation);
        plan
    }

    /// Kenka Bancho's palette rows: 64 bytes at x 480 of 2 KiB rows.
    fn palette(row: u32) -> u32 {
        VRAM_START + 0x0A_8000 + row * 0x800 + 0x780
    }

    #[test]
    fn a_palette_is_a_span_ready_after_its_generation_was_copied() {
        let mut requests = Box::new(VramRequests::new());
        requests.set_spans_on(true);
        assert_eq!(requests.span_ready(palette(0), 64), Some(false), "requested now");
        assert_eq!(requests.take_missing(), 1, "the frame lacks it, as an unready block");
        let plan = frame(&mut requests, 0, 1);
        assert_eq!(plan.count, 0, "no block for it");
        assert_eq!(requests.spans().ranges().collect::<Vec<_>>(), [VramRange { offset: 0x0A_8780, size: 64 }]);
        assert!(!requests.spans().changed(), "published");
        assert_eq!(requests.span_ready(palette(0), 64), Some(false), "generation 1 not copied yet");
        frame(&mut requests, 1, 2);
        assert_eq!(requests.span_ready(palette(0), 64), Some(true));
        assert_eq!(requests.span_ready(palette(0), 32), Some(false), "another size is another span");
    }

    #[test]
    fn an_unready_span_is_not_read_through_its_block() {
        let mut requests = Box::new(VramRequests::new());
        requests.set_spans_on(true);
        let block = palette(0) & !(BLOCK_SIZE - 1);
        assert_eq!(requests.span_ready(palette(0), 64), Some(false));
        assert!(!requests.block_ready(block), "the caller's read at once fails");
        assert_eq!(requests.take_missing(), 1, "counted once");
        assert_eq!(frame(&mut requests, 0, 1).count, 0, "the block isn't requested");
        assert!(!requests.block_ready(block), "a later frame's read of the block asks for it");
        assert_eq!(frame(&mut requests, 1, 2).count, 1);
    }

    #[test]
    fn spans_keep_their_blocks_out_of_the_plan() {
        let mut requests = Box::new(VramRequests::new());
        requests.set_spans_on(true);
        for row in 0..42 {
            assert_eq!(requests.span_ready(palette(row), 64), Some(false));
        }
        let plan = frame(&mut requests, 0, 1);
        assert_eq!((plan.count, requests.capture_blocks()), (0, 0));
        assert_eq!(requests.spans().len(), 42);
        let ranges: Vec<_> = requests.spans().ranges().collect();
        assert!(ranges.windows(2).all(|pair| pair[0].offset < pair[1].offset), "sorted");
    }

    #[test]
    fn reads_that_cant_be_spans_go_to_blocks() {
        let mut requests = Box::new(VramRequests::new());
        assert_eq!(requests.span_ready(palette(0), 64), None, "spans off (an older plugin)");
        requests.set_spans_on(true);
        assert_eq!(requests.span_ready(palette(0), MAX_SPAN_BYTES + 4), None, "too big");
        assert_eq!(requests.span_ready(block_address(3) + 0x3F0, 32), None, "across a block");
        assert_eq!(requests.span_ready(0x0880_0000, 64), None, "not VRAM");
        assert_eq!(requests.span_ready(block_address(BLOCKS as u32 - 1) + 0x3C0, 64), Some(false), "VRAM's last bytes");
        assert_eq!(requests.span_ready(block_address(BLOCKS as u32 - 1) + 0x3C4, 64), None, "past VRAM");
        let mut full = Box::new(VramRequests::new());
        full.set_spans_on(true);
        for i in 0..MAX_SPANS as u32 {
            assert_eq!(full.span_ready(block_address(i) + 0x100, 64), Some(false));
        }
        assert_eq!(full.span_ready(block_address(MAX_SPANS as u32) + 0x100, 64), None, "list full");
        let mut big = Box::new(VramRequests::new());
        big.set_spans_on(true);
        for i in 0..SPAN_LIST_BYTES / MAX_SPAN_BYTES {
            assert_eq!(big.span_ready(block_address(i), MAX_SPAN_BYTES), Some(false));
        }
        assert_eq!(big.span_ready(block_address(100), 4), None, "byte budget spent");
    }

    #[test]
    fn unread_spans_leave_the_list() {
        let mut requests = Box::new(VramRequests::new());
        requests.set_spans_on(true);
        requests.span_ready(palette(0), 64);
        requests.span_ready(palette(1), 64);
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 2);
        // Plans 3..=KEEP_FRAMES + 1: palette 0 was read in the first frame.
        for generation in 3..=KEEP_FRAMES + 1 {
            assert_eq!(requests.spans().len(), 2, "plan {}", generation - 1);
            assert_eq!(requests.span_ready(palette(1), 64), Some(true));
            frame(&mut requests, generation - 1, generation);
        }
        assert_eq!(requests.spans().len(), 1, "palette 0 unread for KEEP_FRAMES frames");
        assert_eq!(requests.span_ready(palette(1), 64), Some(true), "the other stays ready");
    }

    const POOL: VramRange = VramRange { offset: 0x1F_4800, size: 0xB800 };

    fn pooled() -> Box<VramRequests> {
        let mut requests = Box::new(VramRequests::new());
        requests.set_spans_on(true);
        requests.set_palette_pool(Some(POOL));
        requests
    }

    #[test]
    fn a_palette_never_read_before_is_ready_with_its_pool() {
        let mut requests = pooled();
        assert!(requests.spans().is_empty(), "not asked for before a palette in it is read");
        assert_eq!(requests.span_ready(VRAM_START + 0x1F_5300, 64), Some(false));
        let plan = frame(&mut requests, 0, 1);
        assert_eq!(plan.count, 0, "no block for it");
        let ranges: Vec<_> = requests.spans().ranges().collect();
        assert_eq!(ranges.len(), requests.spans().len());
        assert_eq!((ranges[0].offset, ranges.iter().map(|range| range.size).sum::<u32>()), (POOL.offset, POOL.size));
        assert!(ranges.windows(2).all(|pair| pair[0].offset + pair[0].size == pair[1].offset), "without gaps");
        assert!(ranges.iter().all(|range| range.size <= crate::psp_copy::COPY_PIECE_BYTES));
        assert_eq!(requests.span_ready(VRAM_START + 0x1F_5300, 64), Some(false), "generation 1 not copied yet");
        frame(&mut requests, 1, 2);
        requests.take_missing();
        // NFS, 2026-12-15: each of these had the walk wait 12-21 ms.
        for (offset, bytes) in [(0x1F_5280, 64), (0x1F_6000, 64), (0x1F_C800, 1024), (0x1F_FC00, 1024), (POOL.offset, 64)] {
            assert_eq!(requests.span_ready(VRAM_START + offset, bytes), Some(true), "{offset:x}");
        }
        assert_eq!(requests.take_missing(), 0);
        assert!(!requests.spans().changed(), "and the list stays as it is");
        assert_eq!(requests.span_ready(VRAM_START + POOL.offset - 64, 64), Some(false), "one outside is a span of its own");
        assert_eq!(requests.spans().ranges().next(), Some(VramRange { offset: POOL.offset - 64, size: 64 }));
    }

    #[test]
    fn a_pool_nobody_reads_leaves_the_list() {
        let mut requests = pooled();
        requests.span_ready(VRAM_START + 0x1F_5300, 64);
        for generation in 1..=KEEP_FRAMES - 1 {
            frame(&mut requests, generation - 1, generation);
            assert!(!requests.spans().is_empty(), "plan {generation}");
        }
        frame(&mut requests, KEEP_FRAMES - 1, KEEP_FRAMES);
        frame(&mut requests, KEEP_FRAMES, KEEP_FRAMES + 1);
        assert!(requests.spans().is_empty());
        assert_eq!(requests.span_ready(VRAM_START + 0x1F_5300, 64), Some(false), "its copy is old: asked for again");
    }

    #[test]
    fn a_pool_starts_where_the_textures_end() {
        // A span's copy isn't reported as a change: the display would never
        // hear that a texture in the pool changed.
        let mut requests = pooled();
        let high = VRAM_START + 0x1F_FC00;
        let low = VRAM_START + 0x1F_4C80;
        let starts = |requests: &VramRequests| requests.spans().ranges().next().map(|range| range.offset);
        let with_texture = |requests: &mut VramRequests, end: u32, copied: u32, generation: u32| {
            let texture = VramRange { offset: end - 0x200, size: 0x200 };
            requests.plan(Some(&mut [texture].into_iter()), copied);
            requests.published(generation);
        };
        requests.span_ready(high, 1024);
        with_texture(&mut requests, 0x1F_0000, 0, 1);
        assert_eq!(starts(&requests), Some(POOL.offset), "a texture below it");
        with_texture(&mut requests, 0x1F_5180, 1, 2);
        assert_eq!(starts(&requests), Some(0x1F_5180), "one that reaches into it");
        assert_eq!(requests.span_ready(high, 1024), Some(true), "the rest stays as it was copied");
        assert_eq!(requests.span_ready(low, 64), Some(false), "a palette below is a span of its own");
        assert_eq!(starts(&requests), Some(0x1F_4C80));
        with_texture(&mut requests, 0x1F_5180, 2, 3);
        // That texture is no longer used; the palettes still are.
        let mut generation = 4;
        for _ in 0..=KEEP_FRAMES {
            with_texture(&mut requests, 0x1F_4C00, generation - 1, generation);
            assert_eq!(requests.span_ready(high, 1024), Some(true));
            generation += 1;
        }
        assert_eq!(requests.spans().ranges().last().map(|range| range.offset + range.size), Some(VRAM_SIZE));
        assert_eq!(starts(&requests), Some(0x1F_4C00), "back down to the textures that are left");
    }

    #[test]
    fn the_pool_follows_the_textures_of_the_track() {
        // NFS's Nexus East (2026-12-16): at the start textures end at
        // 0x1F4380; later they end at 0x1F3D00 and the palettes begin at
        // 0x1F3EA0. Each of these had the walk wait 14 to 25 ms.
        let mut requests = Box::new(VramRequests::new());
        requests.set_spans_on(true);
        requests.set_palette_pool(crate::game_quirks::palette_pool(b"ULES00025"));
        let high = VRAM_START + 0x1F_FC00;
        let mut generation = 1;
        let mut frames = |requests: &mut VramRequests, textures_end: u32, count: u32| {
            for _ in 0..count {
                requests.span_ready(high, 1024);
                let texture = VramRange { offset: textures_end - 0x200, size: 0x200 };
                requests.plan(Some(&mut [texture].into_iter()), generation - 1);
                requests.published(generation);
                generation += 1;
            }
        };
        frames(&mut requests, 0x1F_4380, 3);
        assert_eq!(requests.span_ready(high, 1024), Some(true));
        frames(&mut requests, 0x1F_3D00, KEEP_FRAMES + 4);
        for offset in [0x1F_3EA0, 0x1F_3F60, 0x1F_4060, 0x1F_40A0, 0x1F_4160, 0x1F_41E0] {
            assert_eq!(requests.span_ready(VRAM_START + offset, 64), Some(true), "{offset:x}");
        }
    }

    #[test]
    fn a_palette_across_two_blocks_is_answered_from_the_pool() {
        // NFS's Nexus East (2026-12-16): 64 bytes at 0x1F3FE0. Asked for as
        // blocks they were distrusted after a pause: 16-24 ms waits.
        let mut requests = pooled();
        let palette = VRAM_START + 0x1F_7FE0;
        assert_eq!(requests.span_ready(palette, 64), Some(false), "the pool is asked for");
        requests.plan(Some(&mut no_textures()), 0);
        requests.published(1);
        requests.plan(Some(&mut no_textures()), 1);
        assert_eq!(requests.span_ready(palette, 64), Some(true));
        // Outside the pool a span lies in one block.
        assert_eq!(requests.span_ready(VRAM_START + 0x10_03E0, 64), None);
    }

    #[test]
    fn a_pool_grown_downwards_is_ready_there_once_copied() {
        let mut requests = pooled();
        let (high, low, lower) = (VRAM_START + 0x1F_FC00, VRAM_START + 0x1F_6000, VRAM_START + 0x1F_5000);
        let start = |requests: &VramRequests| requests.spans().ranges().find(|range| range.size > 64).map(|range| range.offset);
        requests.span_ready(high, 1024);
        requests.plan(Some(&mut [VramRange { offset: 0x1F_9000, size: 0x200 }].into_iter()), 0);
        requests.published(1);
        // The texture is not drawn again: its range is kept a while.
        let mut generation = 1;
        while start(&requests) != Some(POOL.offset) {
            assert_eq!(requests.span_ready(high, 1024), Some(generation > 1));
            assert_eq!(requests.span_ready(lower, 64), Some(generation > 2));
            requests.plan(Some(&mut no_textures()), generation);
            requests.published(generation + 1);
            generation += 1;
        }
        assert!(generation > KEEP_FRAMES);
        assert_eq!(start(&requests), Some(POOL.offset));
        assert_eq!(requests.span_ready(low, 64), Some(false), "not copied yet");
        assert_eq!(requests.span_ready(lower, 64), Some(true), "its own span serves until then");
        assert_eq!(requests.span_ready(high, 1024), Some(true), "still kept up to date");
        frame(&mut requests, generation, generation + 1);
        assert_eq!(requests.span_ready(low, 64), Some(true));
    }

    #[test]
    fn block_reads_in_the_pool_are_answered_from_it() {
        // NFS's four palettes that change every frame are read at the walk's
        // start, as blocks (`early_palettes`).
        let mut requests = pooled();
        let block = VRAM_START + 0x1F_8000;
        assert!(!requests.block_ready(block));
        assert_eq!(requests.take_missing(), 1);
        assert_eq!(frame(&mut requests, 0, 1).count, 0, "no blocks, none ahead");
        assert!(!requests.block_ready(block), "generation 1 not copied yet");
        frame(&mut requests, 1, 2);
        for _ in 0..STALE_FRAMES + 2 {
            frame(&mut requests, 2, 3);
        }
        assert!(requests.block_ready(block), "never distrusted: copied at every enqueue");
        assert!(!requests.block_ready(VRAM_START + POOL.offset - BLOCK_SIZE), "a block outside is a block");
        assert_eq!(requests.plan(Some(&mut no_textures()), 3).count, 1);
        assert!(requests.block_ready(block));
        assert!(!requests.spans().changed());
    }

    #[test]
    fn single_spans_leave_room_for_the_pool() {
        let mut requests = pooled();
        let mut taken = 0;
        while requests.span_ready(block_address(taken) + 0x100, 64).is_some() {
            taken += 1;
        }
        requests.span_ready(VRAM_START + 0x1F_5300, 64);
        assert_eq!(requests.spans().len(), MAX_SPANS);
        requests.set_palette_pool(None);
        assert_eq!(requests.spans().len(), taken as usize);
        assert!(requests.spans().changed());
    }

    #[test]
    fn a_pool_survives_a_reset_unlisted() {
        let mut requests = pooled();
        requests.span_ready(VRAM_START + 0x1F_5300, 64);
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 2);
        requests.reset();
        assert!(requests.spans().is_empty() && requests.spans().changed());
        assert_eq!(requests.span_ready(VRAM_START + 0x1F_5300, 64), Some(false));
        assert!(requests.spans().len() > 1, "the game's pool is still known");
    }

    #[test]
    fn spans_off_forgets_them() {
        let mut requests = Box::new(VramRequests::new());
        requests.set_spans_on(true);
        requests.span_ready(palette(0), 64);
        frame(&mut requests, 0, 1);
        requests.set_spans_on(false);
        assert!(requests.spans().is_empty());
        requests.set_spans_on(true);
        assert_eq!(requests.span_ready(palette(0), 64), Some(false), "requested again");
        requests.reset();
        assert!(requests.spans_on(), "a reset keeps the plugin's ability");
        assert!(requests.spans().changed(), "and empties the plugin's list at the next publish");
    }

    #[test]
    fn a_block_is_ready_only_after_its_generation_was_copied() {
        let mut requests = Box::new(VramRequests::new());
        let list = block_address(0x155);
        assert!(!requests.block_ready(list), "nothing is copied at first");
        assert_eq!(requests.take_missing(), 1);

        // Requested with the blocks after it.
        let plan = frame(&mut requests, 0, 1);
        assert_eq!(plan.ranges(), &[VramRange { offset: 0x155 * BLOCK_SIZE, size: LOOKAHEAD_BLOCKS as u32 * BLOCK_SIZE }]);
        assert_eq!(plan.recent_mask, 1);
        assert!(!requests.block_ready(list), "generation 1 isn't copied yet");
        requests.take_missing();

        // The plugin copied generation 1: ready from the next plan on.
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(list));
        assert!(requests.block_ready(list + (LOOKAHEAD_BLOCKS as u32 - 1) * BLOCK_SIZE), "the look-ahead blocks too");
        assert!(!requests.block_ready(list + LOOKAHEAD_BLOCKS as u32 * BLOCK_SIZE));
        assert_eq!(requests.take_missing(), 1);
    }

    #[test]
    fn a_block_missed_mid_frame_is_requested_and_ready_once_copied() {
        // MHF's field (2026-11-18): new content CALLs a VRAM sublist never
        // requested; the walk waits while the table goes out mid-frame.
        let mut requests = Box::new(VramRequests::new());
        let known = block_address(0x100);
        assert!(!requests.block_ready(known));
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(known));
        let frame_number = requests.frame;

        // (19 blocks past the known block's look-ahead, as in the field.)
        let sublist = block_address(0x100 + LOOKAHEAD_BLOCKS as u32 + 0x13);
        assert!(!requests.block_ready(sublist));
        let plan = requests.plan_mid_frame(1);
        assert_eq!(requests.frame, frame_number, "the frame doesn't move on");
        assert!(plan.ranges().iter().any(|range| range.offset == sublist - VRAM_START), "{:?}", plan.ranges());
        assert!(plan.ranges().iter().any(|range| range.offset <= 0x100 * BLOCK_SIZE
            && range.offset + range.size > 0x100 * BLOCK_SIZE), "the frame's other blocks stay requested");
        requests.published(2);
        assert!(!requests.note_copied(1), "generation 2 isn't copied yet");
        assert!(!requests.block_ready(sublist));
        assert!(requests.note_copied(2));
        assert!(requests.block_ready(sublist), "ready within the same frame");
        assert!(requests.block_ready(known));
    }

    #[test]
    fn blocks_unused_for_a_while_are_dropped_and_unready_again() {
        let mut requests = Box::new(VramRequests::new());
        requests.block_ready(block_address(10));
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(block_address(10)));
        for _ in 0..KEEP_FRAMES + 1 {
            frame(&mut requests, 1, 1);
        }
        let plan = frame(&mut requests, 1, 1);
        assert_eq!(plan.count, 0);
        assert!(!requests.block_ready(block_address(10)));
    }

    /// MHF's black house (2026-11-18): a ready block read again after a
    /// pause may hold old bytes in our copy (the plugin keeps only recently
    /// read ranges current); it is not read for DISTRUST_FRAMES frames, then
    /// trusted again. A block read every frame is never distrusted.
    #[test]
    fn a_block_back_after_a_pause_is_distrusted_for_a_few_frames() {
        let mut requests = Box::new(VramRequests::new());
        let sublist = block_address(0x6D9); // 0x041B6400
        let every_frame = block_address(0x600);
        requests.block_ready(sublist);
        requests.block_ready(every_frame);
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(sublist));
        requests.take_missing();
        // The village goes on without the block (still kept and ready).
        for _ in 0..STALE_FRAMES {
            assert!(requests.block_ready(every_frame), "read every frame: always trusted");
            frame(&mut requests, 1, 1);
        }
        // The house reads it again: not now, nor for the next frames.
        assert!(!requests.block_ready(sublist), "back after a pause: distrusted");
        assert_eq!(requests.take_missing(), 1);
        assert!(!requests.block_ready(sublist), "the same frame again");
        requests.take_missing();
        // The plugin doesn't confirm a copy (generation 2 never copied):
        // trusted again after DISTRUST_FRAMES all the same.
        for _ in 1..DISTRUST_FRAMES {
            frame(&mut requests, 1, 2);
            assert!(!requests.block_ready(sublist));
            requests.take_missing();
        }
        frame(&mut requests, 1, 2);
        assert!(requests.block_ready(sublist), "recent at the enqueues since: trusted again");
        assert_eq!(requests.take_missing(), 0);
        // Read every frame from now on: stays trusted.
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(sublist));
    }

    /// Running through MHF's village (2026-11-20, it stuttered
    /// while running): blocks back after a pause came in a row (three per spot,
    /// the walk finding one after the other), each distrusted for
    /// DISTRUST_FRAMES frames: 9 frames held, the picture frozen ~0.3 s.
    /// A distrusted block now gets a range of its own in the next plan (also
    /// mid-frame), new to the plugin's table, so the plugin copies it in
    /// full; once that generation is copied the block is trusted, within the
    /// same frame. The next plan drops the range again.
    #[test]
    fn a_block_back_after_a_pause_is_trusted_once_copied_again() {
        let mut requests = Box::new(VramRequests::new());
        let sublist = block_address(0x555); // 0x041556B8, from the log
        let every_frame = block_address(0x400);
        requests.block_ready(sublist);
        requests.block_ready(every_frame);
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(sublist));
        let mut last = frame(&mut requests, 1, 1);
        for _ in 0..STALE_FRAMES {
            assert!(requests.block_ready(every_frame));
            last = frame(&mut requests, 1, 1);
        }
        requests.take_missing();
        assert!(!requests.block_ready(sublist), "back after a pause: distrusted");
        let plan = requests.plan_mid_frame(1);
        let own: Vec<_> = plan.ranges().iter().filter(|range| !last.ranges().contains(range)).collect();
        assert!(
            own.iter().any(|range| range.offset <= 0x555 * BLOCK_SIZE && range.offset + range.size > 0x555 * BLOCK_SIZE),
            "a range new to the plugin's table covers the block: {:?} after {:?}",
            plan.ranges(),
            last.ranges()
        );
        requests.published(2);
        assert!(!requests.note_copied(1), "generation 2 isn't copied yet");
        assert!(!requests.block_ready(sublist), "not copied again yet");
        assert!(requests.note_copied(2));
        assert!(requests.block_ready(sublist), "copied again: trusted within the same frame");
        assert!(requests.block_ready(every_frame));
        // The extra range goes; the block stays trusted.
        let next = frame(&mut requests, 2, 3);
        assert_eq!(requests.refresh_runs(), 0, "nothing left to copy again");
        let ranges = next.ranges();
        assert!(ranges.iter().enumerate().all(|(i, range)| !ranges[..i].contains(range)), "no extra range: {ranges:?}");
        frame(&mut requests, 3, 3);
        assert!(requests.block_ready(sublist));
    }

    /// The plugin as the capture meets it: a plan is published (new
    /// generation) only when it differs from the last one, and the plugin
    /// has copied it by the next frame. Returns how many plans were published.
    struct Plugin {
        generation: u32,
        copied: u32,
        table: Option<Plan>,
        published: u32,
    }

    impl Plugin {
        fn new() -> Self {
            Plugin { generation: 0, copied: 0, table: None, published: 0 }
        }

        /// One frame end: plan, publish if changed, the plugin copies it.
        fn frame(&mut self, requests: &mut VramRequests) {
            let plan = requests.plan(Some(&mut no_textures()), self.copied);
            if self.table != Some(plan) {
                self.generation += 1;
                requests.published(self.generation);
                self.table = Some(plan);
                self.published += 1;
            }
            self.copied = self.generation;
        }
    }

    /// MHF's quest field: a model drawn now and then
    /// (its vertices in a kept VRAM block) came back after more than
    /// STALE_FRAMES frames, the block was distrusted, and the walk waited
    /// ~25 ms for the copy in full. With `set_pre_refresh` the block is
    /// copied again in full while unread, and is trusted when it comes back.
    #[test]
    fn a_kept_block_copied_again_while_unread_is_trusted_when_it_comes_back() {
        for (pre_refresh, trusted) in [(0, false), (8, true), (4, true), (STALE_FRAMES, false)] {
            let mut requests = Box::new(VramRequests::new());
            requests.set_pre_refresh(pre_refresh);
            let mut plugin = Plugin::new();
            let model = block_address(0x17F);
            let every_frame = block_address(0x600);
            requests.block_ready(model);
            requests.block_ready(every_frame);
            plugin.frame(&mut requests);
            plugin.frame(&mut requests);
            assert!(requests.block_ready(model));
            // The model is out of view for 3 x STALE_FRAMES frames (< KEEP_FRAMES).
            for _ in 0..3 * STALE_FRAMES {
                assert!(requests.block_ready(every_frame));
                plugin.frame(&mut requests);
            }
            requests.take_missing();
            assert_eq!(requests.block_ready(model), trusted, "pre_refresh {pre_refresh}");
            assert_eq!(requests.distrusted(model), !trusted, "pre_refresh {pre_refresh}");
        }
    }

    /// The copies ahead come in batches: a plan with the copy's range, then
    /// one without it, about once per `pre_refresh` frames (a changed plan
    /// makes new VRAM textures wait for its copy), however many blocks are
    /// unread, and nothing while every kept block is read. The look-ahead
    /// blocks of the first misses count as kept and unread (a first read of
    /// one after STALE_FRAMES is distrusted too) until KEEP_FRAMES.
    #[test]
    fn copies_ahead_change_the_plan_in_batches() {
        let mut requests = Box::new(VramRequests::new());
        requests.set_pre_refresh(8);
        let mut plugin = Plugin::new();
        let blocks: Vec<u32> = (0..12).map(|i| block_address(0x100 + 0x20 * i)).collect();
        for _ in 0..KEEP_FRAMES + 2 {
            for &block in &blocks {
                requests.block_ready(block);
            }
            plugin.frame(&mut requests);
        }
        assert!(plugin.published > 4, "the look-ahead blocks were copied ahead: {}", plugin.published);
        let start = plugin.published;
        for _ in 0..32 {
            for &block in &blocks {
                assert!(requests.block_ready(block));
            }
            plugin.frame(&mut requests);
        }
        assert_eq!(plugin.published, start, "all read every frame: no copies ahead");
        // Models leave the view one after the other, two frames apart, over
        // 24 frames; then nothing is read but the copies ahead go on, the
        // batches merged into one (a batch takes along every block unread
        // for half the age).
        let start = plugin.published;
        let mut settled = 0;
        for n in 0..96 {
            for &block in &blocks[(n / 2).min(blocks.len())..] {
                assert!(requests.block_ready(block));
            }
            if n == 56 {
                settled = plugin.published;
            }
            plugin.frame(&mut requests);
        }
        let (published, settled) = (plugin.published - start, plugin.published - settled);
        assert!(published < 96 / 2, "{published} plans in 96 frames");
        assert!((4..=2 * 40 / 8).contains(&settled), "{settled} plans in the last 40 frames: one batch (2 plans) per ~8 frames");
        requests.take_missing();
        for &block in &blocks {
            assert!(requests.block_ready(block), "every block trusted when it comes back");
        }
        assert_eq!(requests.take_missing(), 0);
    }

    /// `distrusted` tells a block only distrusted after a pause (in the
    /// copy, copied again in full quickly) from one never copied (its copy
    /// may not come within a wait): the capture's data reads wait for the
    /// first kind only.
    #[test]
    fn distrusted_is_only_a_copied_block_back_after_a_pause() {
        let mut requests = Box::new(VramRequests::new());
        let sublist = block_address(0x555);
        let every_frame = block_address(0x400);
        let never_copied = block_address(0x600);
        requests.block_ready(sublist);
        requests.block_ready(every_frame);
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(sublist));
        assert!(!requests.distrusted(sublist), "read every frame: trusted");
        frame(&mut requests, 1, 1);
        for _ in 0..STALE_FRAMES {
            assert!(requests.block_ready(every_frame));
            frame(&mut requests, 1, 1);
        }
        assert!(!requests.block_ready(sublist), "back after a pause");
        assert!(requests.distrusted(sublist));
        assert!(!requests.block_ready(never_copied));
        assert!(!requests.distrusted(never_copied), "never copied: not merely distrusted");
        assert!(!requests.distrusted(0x0880_0000), "outside VRAM");
        requests.plan_mid_frame(1);
        requests.published(2);
        assert!(requests.note_copied(2));
        assert!(requests.block_ready(sublist));
        assert!(!requests.distrusted(sublist), "copied again in full: trusted");
    }

    /// The walk's check of a kept block asks before the read does: the
    /// block's miss is counted once, by the read, whose wait makes it good.
    #[test]
    fn a_check_of_an_unready_block_is_not_a_missing_read() {
        let mut requests = Box::new(VramRequests::new());
        let list = block_address(0x5fc);
        assert!(!requests.ready_now(list));
        assert_eq!(requests.missing(), 0);
        assert_eq!(requests.first_missing(), 0);
        assert!(!requests.block_ready(list));
        assert_eq!(requests.missing(), 1);
        assert_eq!(requests.first_missing(), list);
        let plan = requests.plan_mid_frame(0);
        assert!(plan.ranges().iter().any(|range| range.offset == list - VRAM_START), "the check requested it: {:?}", plan.ranges());
        requests.published(1);
        assert!(requests.note_copied(1));
        assert!(requests.ready_now(list));
        assert_eq!(requests.missing(), 1, "a yes changes nothing");
    }

    /// Monster Hunter Freedom entering a quest (2026-12-18): the new map's
    /// index and vertex blocks were never copied; a data read that waits for
    /// the mid-frame plan's copy has them within the frame.
    #[test]
    fn a_data_read_of_a_block_never_copied_can_wait_for_it() {
        let mut requests = Box::new(VramRequests::new());
        let vertices = block_address(0x6fc);
        assert!(!requests.block_ready(vertices));
        assert!(!requests.wait_helps(vertices, false), "distrusted blocks only");
        assert!(requests.wait_helps(vertices, true));
        assert!(!requests.wait_helps(0x0880_0000, true), "outside VRAM");
        assert!(!requests.copy_pending());
        let plan = requests.plan_mid_frame(0);
        assert!(plan.ranges().iter().any(|range| range.offset == vertices - VRAM_START), "{:?}", plan.ranges());
        requests.published(1);
        assert!(requests.copy_pending());
        assert!(!requests.block_ready(vertices), "generation 1 isn't copied yet");
        assert!(requests.note_copied(1));
        assert!(!requests.copy_pending());
        assert!(requests.block_ready(vertices), "ready within the same frame");
    }

    /// Monster Hunter Freedom's dragon (2026-12-18): the walk stops at its
    /// first list block (0x0414E000, never copied) and waits for the plan's
    /// copy; the draws it then reads take vertices from 0x0415DC40 into
    /// the block 64 on (0x0415E000, a list there too). With a look-ahead of
    /// 64 blocks those reads missed before the second wait: four draws
    /// without vertices, the frame held back (the arrival frame never shown,
    /// three times a fight).
    #[test]
    fn one_wait_brings_the_dragons_lists_and_vertices() {
        let mut requests = Box::new(VramRequests::new());
        let first = 0x538;
        assert!(!requests.block_ready(block_address(first)), "never copied");
        requests.plan_mid_frame(0);
        requests.published(1);
        assert!(requests.note_copied(1));
        for block in first..=first + 0x40 {
            assert!(requests.block_ready(block_address(block)), "block {block:x} in the first copy");
        }
        assert_eq!(requests.take_missing(), 1, "only the first read missed");
    }

    /// Run 2 in MHF's village (2026-11-20): the walk's waits went on, but
    /// draws then read vertices or indices in other blocks back after the
    /// pause, distrusted too (no wait for those): 1-2 frames still held. The
    /// first refresh takes every stale block along (used, unread for
    /// STALE_FRAMES+ frames), so the later reads find them copied again.
    #[test]
    fn the_first_refresh_takes_every_stale_block_along() {
        let mut requests = Box::new(VramRequests::new());
        let list = block_address(0x555);
        let vertices = block_address(0x6A0);
        let every_frame = block_address(0x400);
        for block in [list, vertices, every_frame] {
            requests.block_ready(block);
        }
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(list) && requests.block_ready(vertices));
        for _ in 0..STALE_FRAMES {
            requests.block_ready(every_frame);
            frame(&mut requests, 1, 1);
        }
        requests.take_missing();
        assert!(!requests.block_ready(list), "back after a pause: distrusted");
        requests.plan_mid_frame(1);
        requests.published(2);
        assert!(requests.note_copied(2));
        assert!(requests.block_ready(list));
        assert!(requests.block_ready(vertices), "copied again along with the list's block");
        assert_eq!(requests.take_missing(), 1, "only the first read missed");
    }

    /// The same when the block's run is exactly a range of the table
    /// already: the extra range must still be new to the plugin (it copies
    /// only new ranges in full).
    #[test]
    fn a_lone_block_back_after_a_pause_still_gets_a_new_range() {
        let mut requests = Box::new(VramRequests::new());
        let lone = block_address(0x700);
        let every_frame = block_address(0x100);
        for block in 0x700..0x700 + LOOKAHEAD_BLOCKS as u32 {
            requests.block_ready(block_address(block));
        }
        requests.block_ready(every_frame);
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(lone));
        let mut last = frame(&mut requests, 1, 1);
        for _ in 0..STALE_FRAMES {
            requests.block_ready(every_frame);
            last = frame(&mut requests, 1, 1);
        }
        requests.take_missing();
        assert!(!requests.block_ready(lone));
        // The rest of its run read on from it (trusted: the block before
        // was just read), so the run as a whole is the same as before.
        let run = *last.ranges().iter().find(|range| range.offset == 0x700 * BLOCK_SIZE).expect("the block's run");
        for block in 0x701..0x700 + run.size / BLOCK_SIZE {
            assert!(requests.block_ready(block_address(block)));
        }
        let plan = requests.plan_mid_frame(1);
        assert!(plan.ranges().contains(&run), "the run as before: {:?}", plan.ranges());
        assert!(
            plan.ranges().iter().any(|range| !last.ranges().contains(range)
                && range.offset <= 0x700 * BLOCK_SIZE
                && range.offset + range.size > 0x700 * BLOCK_SIZE),
            "{:?} after {:?}",
            plan.ranges(),
            last.ranges()
        );
    }

    /// MHF's lists in VRAM move on as a ring (~0.35 KiB per frame); each
    /// block comes back one lap later. Reading on from the block before it
    /// (read this frame or the last) is trusted: distrusting every new block
    /// in turn froze the picture for ~4 s (talking to a villager).
    #[test]
    fn a_list_growing_through_blocks_read_a_lap_ago_is_not_held() {
        let mut requests = Box::new(VramRequests::new());
        let ring: Vec<u32> = (0x500..0x510).map(block_address).collect();
        for &block in &ring {
            requests.block_ready(block);
        }
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 1);
        // One lap: a block per frame.
        for &block in &ring {
            assert!(requests.block_ready(block));
            frame(&mut requests, 1, 1);
        }
        for _ in 0..STALE_FRAMES {
            frame(&mut requests, 1, 1);
        }
        requests.take_missing();
        // The next lap: each block STALE_FRAMES+ frames after its last read,
        // but read on from the block before it.
        assert!(!requests.block_ready(ring[0]), "the lap's start, back after a pause, alone: distrusted");
        requests.take_missing();
        for _ in 0..DISTRUST_FRAMES {
            frame(&mut requests, 1, 1);
        }
        assert!(requests.block_ready(ring[0]));
        for pair in ring.windows(2) {
            frame(&mut requests, 1, 1);
            assert!(requests.block_ready(pair[0]), "the head, read last frame too");
            assert!(requests.block_ready(pair[1]), "read on from the head");
        }
        assert_eq!(requests.take_missing(), 0, "no held frames in the lap");
    }

    #[test]
    fn nearby_runs_are_joined_and_distant_ones_kept_apart() {
        let mut requests = Box::new(VramRequests::new());
        // Each read misses and asks for the look-ahead too (128 blocks).
        for block in [0u32, 134, 400] {
            requests.block_ready(block_address(block));
        }
        let plan = frame(&mut requests, 0, 1);
        // 0..128 and 134..262 are 6 blocks apart: one run; 400.. separate.
        assert_eq!(
            plan.ranges(),
            &[
                VramRange { offset: 0, size: 262 * BLOCK_SIZE },
                VramRange { offset: 400 * BLOCK_SIZE, size: 128 * BLOCK_SIZE },
            ]
        );
    }

    #[test]
    fn too_many_runs_are_joined_until_they_fit() {
        let mut requests = Box::new(VramRequests::new());
        // 29 texture ranges (apart) are joined into MAX_RANGES -
        // CAPTURE_ROOM; the capture's 12 runs are joined into the rest.
        let mut textures = (0..29u32).map(|i| VramRange { offset: i * 0x200, size: 0x100 });
        for run in 0..12u32 {
            requests.block_ready(block_address(100 + run * 150));
        }
        let plan = requests.plan(Some(&mut textures), 0);
        assert!(plan.count <= MAX_RANGES, "got {}", plan.count);
        let covered = |offset: u32, end: u32| plan.ranges().iter().any(|range| offset >= range.offset && end <= range.offset + range.size);
        for i in 0..29u32 {
            assert!(covered(i * 0x200, i * 0x200 + 0x100), "texture {i}");
        }
        for run in 0..12u32 {
            let offset = (100 + run * 150) * BLOCK_SIZE;
            assert!(covered(offset, offset + LOOKAHEAD_BLOCKS as u32 * BLOCK_SIZE), "run {run} requested");
        }
    }

    /// MTX, cold boot -> title -> exhibition -> single race (2026-11-17,
    /// the glitch still came once, after the title menu): the title's attract-demo lists were still kept, and one
    /// run over them and the menu's blocks was 616 KiB, too big for the
    /// whole copy at the enqueue, so the rider select's wipe ran on the
    /// change check's samples (stale tile vertices). The blocks read lately
    /// get runs of their own, the only recent ones.
    #[test]
    fn blocks_read_lately_get_recent_runs_of_their_own() {
        let mut requests = Box::new(VramRequests::new());
        let read = |requests: &mut VramRequests, blocks: core::ops::Range<u32>| {
            for block in blocks {
                requests.block_last_used[block as usize] = requests.frame + 1;
            }
        };
        // The title's lists, then 30 frames of the menu's (8 blocks apart:
        // one run if they were joined).
        read(&mut requests, 0x100..0x300);
        frame(&mut requests, 0, 1);
        for _ in 0..30 {
            read(&mut requests, 0x308..0x380);
            frame(&mut requests, 0, 1);
        }
        read(&mut requests, 0x308..0x380);
        let plan = frame(&mut requests, 0, 1);
        let recent: Vec<VramRange> =
            plan.ranges().iter().enumerate().filter(|(i, _)| plan.recent_mask & (1 << i) != 0).map(|(_, r)| *r).collect();
        assert_eq!(recent, [VramRange { offset: 0x308 * BLOCK_SIZE, size: 0x78 * BLOCK_SIZE }], "only the menu's 120 KiB");
        let whole: u32 = recent.iter().map(|range| range.size).sum();
        assert!(whole <= crate::psp_copy::WHOLE_AT_ENQUEUE_BYTES);
        // The title's blocks are still requested (kept ready), not recent.
        assert!(plan.ranges().iter().any(|r| r.offset <= 0x100 * BLOCK_SIZE && r.offset + r.size >= 0x300 * BLOCK_SIZE));
        assert_eq!(requests.capture_blocks(), 0x200 + 0x78);
    }

    #[test]
    fn texture_ranges_come_first_and_are_recent_while_used() {
        let mut requests = Box::new(VramRequests::new());
        let texture = VramRange { offset: 0x174000, size: 0x40000 };
        let plan = requests.plan(Some(&mut core::iter::once(texture)), 0);
        assert_eq!(plan.ranges(), &[texture]);
        assert_eq!(plan.recent_mask, 1);
        let plan = requests.plan(Some(&mut no_textures()), 0);
        assert_eq!(plan.ranges(), &[texture], "kept while unused for a while");
        let plan = requests.plan(Some(&mut no_textures()), 0);
        assert_eq!(plan.recent_mask, 0, "no longer recent");
        for _ in 0..KEEP_FRAMES {
            requests.plan(Some(&mut no_textures()), 0);
        }
        assert_eq!(requests.plan(Some(&mut no_textures()), 0).count, 0);
    }

    const RAYS: VramRange = VramRange { offset: 0x174000, size: 128 * 1024 };
    /// The field's: one over the rays' texture, one behind it.
    const FIELD: [VramRange; 2] = [VramRange { offset: 0x174000, size: 256 * 1024 }, VramRange { offset: 0x1B4000, size: 210 * 1024 }];

    /// Frames of `textures`, each `times` long; the last plan, and how often
    /// the table changed.
    fn drawn(requests: &mut VramRequests, textures: &[VramRange], times: &[u32]) -> (Plan, u32) {
        let (mut plan, mut changes) = (requests.built, 0);
        for &time in times {
            requests.note_frame_time(time);
            let next = requests.plan(Some(&mut textures.iter().copied()), 0);
            changes += (next.ranges() != plan.ranges()) as u32;
            plan = next;
        }
        (plan, changes)
    }

    fn recent(plan: &Plan) -> Vec<VramRange> {
        plan.ranges().iter().enumerate().filter(|(i, _)| plan.recent_mask & (1 << i) != 0).map(|(_, r)| *r).collect()
    }

    const ON_TIME: u32 = 16_683;
    const LATE: u32 = 33_367;

    /// Final Fantasy's battle start: every third frame misses its refresh.
    #[test]
    fn a_game_missing_refreshes_is_spared_the_checks_of_unused_textures() {
        let whole = VramRange { offset: 0x174000, size: 466 * 1024 };
        let mut requests = Box::new(VramRequests::new());
        let (plan, _) = drawn(&mut requests, &FIELD, &[ON_TIME; 20]);
        assert_eq!((recent(&plan), plan.samples_only), (std::vec![whole], false));
        // The rays, on time: as before.
        let (plan, _) = drawn(&mut requests, &[RAYS], &[ON_TIME; 8]);
        assert_eq!(recent(&plan), [whole]);
        // Two misses: only the rays' texture, cut once.
        let (plan, changes) = drawn(&mut requests, &[RAYS], &[LATE, ON_TIME, ON_TIME, LATE, ON_TIME, ON_TIME, ON_TIME, ON_TIME]);
        assert_eq!((recent(&plan), plan.samples_only, changes), (std::vec![RAYS], true, 1));
        // Everything stays requested.
        assert_eq!(plan.ranges().iter().map(|range| range.size).sum::<u32>(), whole.size);
        let (plan, changes) = drawn(&mut requests, &[RAYS], &[ON_TIME; 40]);
        assert_eq!((recent(&plan), changes), (std::vec![RAYS], 0));
        // Textures behind the cut come into use: recent at once, same table.
        let (plan, changes) = drawn(&mut requests, &[RAYS, FIELD[1]], &[ON_TIME]);
        assert_eq!((recent(&plan).len(), changes), (2, 0));
        // Long enough on time: one range again.
        let (plan, changes) = drawn(&mut requests, &[RAYS], &[ON_TIME; 40]);
        assert_eq!((recent(&plan), plan.samples_only, changes), (std::vec![whole], false, 1));
    }

    /// The same start by its frame times (2026-12-20, three starts of four):
    /// the third frames, without time to spare, miss. After the second miss
    /// the cut has to be in the table of the frame after it: the plugin
    /// copies the new ranges in full then, and the third frame after the
    /// miss finds them known. One plan later (a frame's time noted after its
    /// plan) that copy fell into the third frame, which missed again.
    #[test]
    fn the_cut_comes_before_the_next_frame_without_time_to_spare() {
        let rays = [LATE, ON_TIME, ON_TIME, LATE, ON_TIME, ON_TIME, LATE];
        let cut_after = |soon: bool| {
            let mut requests = Box::new(VramRequests::new());
            drawn(&mut requests, &FIELD, &[ON_TIME; 20]);
            rays.iter().position(|&time| {
                if soon {
                    requests.note_frame_time(time);
                }
                let plan = requests.plan(Some(&mut core::iter::once(RAYS)), 0);
                if !soon {
                    requests.note_frame_time(time);
                }
                plan.samples_only
            })
        };
        assert_eq!(cut_after(true), Some(4), "copied in frame 5, which has the time");
        assert_eq!(cut_after(false), Some(5), "copied in frame 6");
    }

    #[test]
    fn a_game_at_30_or_60_or_with_lists_in_vram_keeps_its_ranges_whole() {
        for times in [[LATE; 12], [ON_TIME; 12]] {
            let mut requests = Box::new(VramRequests::new());
            drawn(&mut requests, &FIELD, &times);
            drawn(&mut requests, &FIELD, &times);
            let (plan, _) = drawn(&mut requests, &[RAYS], &times);
            assert!(!plan.samples_only && recent(&plan)[0].size == 466 * 1024, "{times:?}");
        }
        let mut requests = Box::new(VramRequests::new());
        drawn(&mut requests, &FIELD, &[ON_TIME; 8]);
        requests.block_ready(block_address(0x40));
        let (plan, _) = drawn(&mut requests, &[RAYS], &[LATE, ON_TIME, LATE, ON_TIME, ON_TIME]);
        assert!(!plan.samples_only);
    }

    /// NFS UR's main menu: ~100 textures in VRAM filled all MAX_RANGES
    /// ranges, so the capture's own blocks (its colour tables at
    /// 0x041f86c0..) never got a range, were never copied and every frame
    /// missed them (dropped, 2026-11-22). Texture ranges beyond the room
    /// were left out too. Now the texture ranges are joined (closest
    /// neighbours first) until the capture's blocks have room.
    #[test]
    fn many_texture_ranges_leave_room_for_the_capture() {
        let mut requests = Box::new(VramRequests::new());
        // 100 textures of 2 KiB, 1 KiB apart, from 0x190000.
        let textures: Vec<VramRange> = (0..100u32).map(|i| VramRange { offset: 0x19_0000 + i * 3072, size: 2048 }).collect();
        let palettes = block_address(0x7E2); // 0x041f8800
        assert!(!requests.block_ready(palettes));
        requests.take_missing();
        let plan = requests.plan(Some(&mut textures.iter().copied()), 0);
        requests.published(1);
        // Every texture is in a range of the plan.
        for texture in &textures {
            assert!(
                plan.ranges().iter().any(|range| range.offset <= texture.offset && texture.offset + texture.size <= range.offset + range.size),
                "texture at {:x} left out",
                texture.offset
            );
        }
        assert!(plan.ranges().iter().any(|range| range.offset <= 0x7E2 * BLOCK_SIZE && 0x7E3 * BLOCK_SIZE <= range.offset + range.size), "the palettes' block requested");
        // Copied: ready.
        let again = requests.plan(Some(&mut textures.iter().copied()), 1);
        assert!(requests.block_ready(palettes));
        assert_eq!(requests.take_missing(), 0);
        // Stable: another frame using only some of the textures (the rest
        // still kept) asks for the same ranges (a new table every frame kept
        // the VRAM textures waiting for its copy).
        // (The palettes are read every frame, as in the game.)
        requests.block_ready(palettes);
        let some = requests.plan(Some(&mut textures.iter().step_by(3).copied()), 1);
        let texture_part = |plan: &Plan| plan.ranges().iter().filter(|range| range.offset < 0x1F_0000).copied().collect::<Vec<_>>();
        assert_eq!(texture_part(&some), texture_part(&again));
        assert_eq!(texture_part(&again), texture_part(&plan));
    }

    #[test]
    fn a_texture_range_makes_its_whole_blocks_ready_for_the_capture() {
        let mut requests = Box::new(VramRequests::new());
        // Starts in the middle of block 1, ends at the end of block 3.
        let texture = VramRange { offset: 1536, size: 4096 - 1536 };
        requests.plan(Some(&mut core::iter::once(texture)), 0);
        requests.published(1);
        requests.plan(Some(&mut core::iter::once(texture)), 1);
        assert!(!requests.block_ready(block_address(1)), "partly covered");
        assert!(requests.block_ready(block_address(2)));
        assert!(requests.block_ready(block_address(3)));
    }

    #[test]
    fn not_recording_forgets_everything() {
        let mut requests = Box::new(VramRequests::new());
        requests.block_ready(block_address(5));
        frame(&mut requests, 0, 1);
        frame(&mut requests, 1, 1);
        assert!(requests.block_ready(block_address(5)));
        assert_eq!(requests.plan(None, 1).count, 0);
        assert!(!requests.block_ready(block_address(5)));
    }

    #[test]
    fn addresses_outside_vram_are_never_ready() {
        let mut requests = Box::new(VramRequests::new());
        assert!(!requests.block_ready(0x0880_0000));
        assert!(!requests.block_ready(VRAM_START - BLOCK_SIZE));
        assert_eq!(requests.take_missing(), 0, "not counted: not VRAM");
    }

    /// A framebuffer sampled as a texture is drawn by our display from its
    /// own target: no VRAM copy for it, except the one the frame shows. A
    /// framebuffer the display has no target for (MTX's HUD buffer) needs
    /// the copy, as do other textures.
    #[test]
    fn textures_the_display_draws_from_its_targets_need_no_vram_copy() {
        use crate::frame::TextureDescriptor;
        let targets = [0x0400_0000, 0x0408_8000, 0, 0];
        let picture = |address: u32| TextureDescriptor { address, format: 3, width: 512, height: 512, buffer_width: 512, ..Default::default() };
        assert!(!texture_needs_copy(&picture(0x0408_8000), &targets, 0x0400_0000, false), "the other buffer: our target");
        assert!(!texture_needs_copy(&picture(0x4408_8000), &targets, 0x0400_0000, false), "a VRAM mirror of it too");
        assert!(texture_needs_copy(&picture(0x0400_0000), &targets, 0x0400_0000, false), "the shown one: decoded from the copy");
        assert!(texture_needs_copy(&picture(0x0411_0000), &targets, 0x0400_0000, false), "a buffer without a target");
        let clut8 = TextureDescriptor { format: 5, ..picture(0x0408_8000) };
        assert!(texture_needs_copy(&clut8, &targets, 0x0400_0000, false), "palette formats are never targets");
    }

    /// The left-out blocks are those of the ranges given, byte for byte, and
    /// only the last plan's.
    #[test]
    fn left_out_blocks_are_those_of_the_last_plan() {
        let left_out = LeftOut::new();
        let mut seed = 0x1234_5678u32;
        let mut random = move |below: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % below
        };
        for _ in 0..200 {
            let ranges: Vec<VramRange> = (0..random(5)).map(|_| VramRange { offset: random(VRAM_SIZE + 4096), size: random(200_000) }).collect();
            let mut expected = [false; BLOCKS];
            for range in &ranges {
                for byte in (range.offset..range.offset + range.size).step_by(16).chain((range.offset + range.size).checked_sub(1).filter(|_| range.size > 0)) {
                    if byte < VRAM_SIZE {
                        expected[(byte / BLOCK_SIZE) as usize] = true;
                    }
                }
            }
            let count = left_out.publish(ranges.iter().copied());
            assert_eq!(count as usize, expected.iter().filter(|&&block| block).count());
            for (block, &expected) in expected.iter().enumerate() {
                assert_eq!(left_out.touches(VramRange { offset: block as u32 * BLOCK_SIZE + 5, size: 9 }), expected, "block {block}");
            }
            let (first, blocks) = (random(BLOCKS as u32) as usize, random(20) as usize);
            let span = VramRange { offset: first as u32 * BLOCK_SIZE, size: blocks as u32 * BLOCK_SIZE };
            assert_eq!(left_out.touches(span), expected.iter().skip(first).take(blocks).any(|&block| block));
        }
        assert_eq!(left_out.publish(core::iter::empty()), 0);
        assert!(!left_out.touches(VramRange { offset: 0, size: VRAM_SIZE }), "nothing left out any more");
    }

    /// Kenka Bancho draws a 256x256 copy of every 3D frame (0x04154000)
    /// from the framebuffer the frame shows, read as a 512x512 8888 texture
    /// (1 MiB) in a draw into the other framebuffer. The display samples its
    /// target of the screen for such a frame (`offscreen::screen_read_only_by_other_runs`,
    /// the frame loop's `screen_from_target`), so the copy is not needed;
    /// requested, it put both framebuffers into the plugin's change check,
    /// ~600 changed KiB compared and copied in the game's thread every frame
    /// (plaza: 13-17 ms at the enqueue, 4-5 ms at the GE sync). Still needed
    /// when the display has no target there, or a draw into the screen reads it.
    #[test]
    fn the_shown_framebuffer_read_only_by_other_runs_needs_no_vram_copy() {
        use crate::frame::TextureDescriptor;
        let screen = |address: u32| TextureDescriptor { address, format: 3, width: 512, height: 512, buffer_width: 512, ..Default::default() };
        let targets = [0x0400_0000, 0x0415_4000, 0, 0];
        assert!(!texture_needs_copy(&screen(0x0400_0000), &targets, 0x0400_0000, true), "sampled from our target");
        assert!(!texture_needs_copy(&screen(0x4400_0000), &targets, 0x0400_0000, true), "a VRAM mirror of it too");
        assert!(texture_needs_copy(&screen(0x0400_0000), &targets, 0x0400_0000, false), "a draw into the screen reads it");
        assert!(texture_needs_copy(&screen(0x0408_8000), &[0x0400_0000, 0, 0, 0], 0x0408_8000, true), "no target there (yet)");
        let clut8 = TextureDescriptor { format: 5, ..screen(0x0400_0000) };
        assert!(texture_needs_copy(&clut8, &targets, 0x0400_0000, true), "indices, not the screen's colours");
    }

    /// Phantasy Star Portable's UI sheet (256x256 CLUT8 at 0x041F50C0) runs
    /// past VRAM's end, and the GE reads on from VRAM's start
    /// (`memory::vram_wrap`). Asked for as one range it was dropped (past
    /// the end), and the texture was refused.
    #[test]
    fn a_texture_running_past_vram_end_asks_for_vram_start_too() {
        let ranges = texture_ranges(0x041F_50C0, 0x1_0000);
        assert_eq!(ranges, [VramRange { offset: 0x1F_50C0, size: 0xAF40 }, VramRange { offset: 0, size: 0x50C0 }]);
        assert_eq!(texture_ranges(0x445F_50C0, 0x1_0000), ranges, "uncached, in a mirror");
        assert_eq!(texture_ranges(0x0410_0000, 0x1000), [VramRange { offset: 0x10_0000, size: 0x1000 }, VramRange::default()]);
        assert_eq!(texture_ranges(0x0890_0000, 0x1000), [VramRange::default(); 2]);
        let mut requests = Box::new(VramRequests::new());
        requests.plan(Some(&mut ranges.into_iter()), 0);
        requests.published(1);
        let plan = requests.plan(Some(&mut ranges.into_iter()), 1);
        let asked = &plan.ranges[..plan.count];
        let covers = |offset: u32, size: u32| asked.iter().any(|range| range.offset <= offset && offset + size <= range.offset + range.size);
        assert!(covers(0x1F_50C0, 0xAF40), "{asked:x?}");
        assert!(covers(0, 0x50C0), "{asked:x?}");
    }
}
