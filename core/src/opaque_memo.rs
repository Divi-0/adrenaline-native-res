//! The opaque-source check's memo for raw draws read from the PSP plugin's
//! VRAM copy (`raw_arena::VRAM_DIRECT`).
//!
//! The check (`opaque_source::used_alphas_reach`) reads one alpha byte per
//! used vertex, and on the Vita every such read is an uncached load from PSP
//! memory: Monster Hunter Freedom's quest field checks 95 such draws a frame,
//! ~7.5 ms of its ~16 ms render, for an answer that doesn't change while the
//! models' bytes don't.
//!
//! So the display remembers, per vertex span (where it lies in the copy, its
//! vertex format), the lowest alpha of all the span's vertices, and the
//! plugin's flip clock when it read them (`psp_copy::BlockStability`). The
//! plugin stamps each 1 KiB block of the copy with that clock whenever it
//! writes changed bytes into it (`BlockStability::mark_changed`), so a span
//! whose blocks carry no stamp from the memo's clock up to now holds the same
//! bytes, and the same lowest alpha, as when it was read.
//!
//! Why that is exact:
//! - The plugin marks every write of changed bytes into blocks its old
//!   request ranges held, while the copy hold is active (the Vita side draws
//!   from the copy). It writes unmarked only (a) blocks new to its ranges,
//!   copied whole: the capture stamps every block a publish adds with a clock
//!   of its own ([`AddedBlocks`], [`RangeCoverage`]), checked like the
//!   plugin's stamps; (b) anything while the hold is off (nothing placed):
//!   the capture bumps the epoch (`raw_arena::COPY_EPOCH`) at each such frame
//!   end, and the memo forgets everything on a new epoch.
//! - Limit: the plugin empties its ranges if it reads the table while the
//!   Vita rewrites it (count 0), and then copies everything again unmarked.
//!   The Vita's rewrite becomes visible to it only at one cache write-back
//!   (`capture::publish_vram_plan`), so that takes a dirty-line eviction
//!   within that microsecond window; A4's hold rests on the same.
//! - A write marked at the memo's own clock counts as a change (the window
//!   includes it), and a stamp is never older than the bytes it covers.
//! - The span's lowest alpha bounds every used vertex's alpha, so "the
//!   lowest reaches" answers the check exactly; when it doesn't, the caller
//!   asks the used vertices as before.
//! - A savestate load rewinds the plugin's clock and stamps with its memory:
//!   the caller flushes the memo while one runs and when the clock goes back.

use core::sync::atomic::{
    AtomicU16, AtomicU32,
    Ordering::{Acquire, Relaxed, Release},
};

use crate::psp_copy::{blocks_of, BlockStability, STABILITY_BLOCKS, STABILITY_WORDS};
use crate::vertex::VertexFormat;

/// Flips after which an entry is read again even unchanged: keeps the stamp
/// window far from the u16 clock's wrap (an old stamp then never looks new
/// enough to be missed; at worst it looks new and costs one read).
pub const MAX_AGE_FLIPS: u16 = 16_384;

/// Byte offsets of the plugin's flip clock and stamps from the start of its
/// `BlockStability` (the address it publishes is that of `bits`, the start).
pub const CLOCK_OFFSET: usize = core::mem::offset_of!(BlockStability, clock);
pub const STAMPS_OFFSET: usize = core::mem::offset_of!(BlockStability, stamps);
const _: () = assert!(CLOCK_OFFSET == 4 * STABILITY_WORDS && STAMPS_OFFSET == CLOCK_OFFSET + 2);
/// Bytes of the plugin's record the Vita side reads.
pub const RECORD_BYTES: usize = core::mem::size_of::<BlockStability>();

/// True if no block of `stamps` was written since `memo_clock`: every stamp
/// lies outside the window from `memo_clock` up to `now` (both included, by
/// wrapping u16 arithmetic), and the entry is younger than [`MAX_AGE_FLIPS`].
pub fn unchanged_since(memo_clock: u16, now: u16, stamps: impl IntoIterator<Item = u16>) -> bool {
    let age = now.wrapping_sub(memo_clock);
    age <= MAX_AGE_FLIPS && stamps.into_iter().all(|stamp| stamp.wrapping_sub(memo_clock) > age)
}

/// The blocks (`psp_copy::CHECK_BLOCK_BYTES`) of `bytes` at copy offset
/// `offset`, inside the plugin's record (empty if none).
pub fn span_blocks(offset: u32, bytes: u32) -> core::ops::Range<usize> {
    let blocks = blocks_of(offset, bytes);
    blocks.start.min(STABILITY_BLOCKS)..blocks.end.min(STABILITY_BLOCKS)
}

/// The lowest alpha of all vertices in `vertices` (back to back in `format`,
/// which has a colour), widened to 8 bits as `opaque_source::
/// used_alphas_reach` reads them: one byte per vertex (the one that holds
/// the alpha), 5551 as 0 or 255, 4444 x 17, 565 as 255. None without a
/// colour.
pub fn span_lowest_alpha(format: VertexFormat, vertices: &[u8]) -> Option<u8> {
    let layout = format.layout();
    let at = layout.color_offset? as usize;
    let stride = layout.size as usize;
    let bits = format.color_format_bits();
    if bits == 4 {
        return Some(0xFF);
    }
    if stride == 0 {
        return Some(0);
    }
    let byte = at + if bits == 7 { 3 } else { 1 };
    let mut lowest = 0xFFu32;
    for vertex in vertices.chunks_exact(stride) {
        let Some(&high) = vertex.get(byte) else {
            return Some(0);
        };
        let high = high as u32;
        let alpha = match bits {
            5 => if high & 0x80 != 0 { 0xFF } else { 0 },
            6 => (high >> 4) * 17,
            _ => high,
        };
        lowest = lowest.min(alpha);
        if lowest == 0 {
            break;
        }
    }
    Some(lowest as u8)
}

/// The copy blocks the Vita side's last published request ranges cover
/// (capture thread). Under the hold the plugin compares and stamps every
/// block its old ranges held; only blocks new to the ranges are copied
/// unstamped. A publish that adds none (MHF's quest re-plans nearly every
/// frame for its blocks copied ahead, `prerefresh`) needs no new epoch.
#[derive(Clone, Copy, Debug)]
pub struct RangeCoverage {
    bits: [u32; STABILITY_WORDS],
}

impl Default for RangeCoverage {
    fn default() -> Self {
        Self::new()
    }
}

impl RangeCoverage {
    pub const fn new() -> Self {
        RangeCoverage { bits: [0; STABILITY_WORDS] }
    }

    /// The ranges (VRAM offset, bytes) just published: calls `added` with
    /// each block they cover that the previous ones didn't. Every block that
    /// becomes new to the plugin's ranges (whichever generation it copies
    /// last) is new here at some publish in between, so this is never later
    /// than the plugin's unstamped copy of it.
    pub fn publish(&mut self, ranges: impl IntoIterator<Item = (u32, u32)>, mut added: impl FnMut(usize)) {
        let mut bits = [0u32; STABILITY_WORDS];
        for (offset, size) in ranges {
            for block in span_blocks(offset, size) {
                bits[(block / 32) & (STABILITY_WORDS - 1)] |= 1 << (block % 32);
            }
        }
        for (index, (new, old)) in bits.iter().zip(&self.bits).enumerate() {
            let mut rest = new & !old;
            while rest != 0 {
                added(index * 32 + rest.trailing_zeros() as usize);
                rest &= rest - 1;
            }
        }
        self.bits = bits;
    }
}

/// The capture's stamps of the blocks its publishes added to the request
/// ranges (what the plugin copies unmarked), by a clock of its own: read by
/// the display like the plugin's change stamps. The clock ticks at a publish
/// that adds blocks (their stamp) and once more when the plugin reports that
/// generation copied: a span read after that tick holds the copied bytes, so
/// its blocks' stamps are older than its memo, and stamps equal to a memo's
/// clock count as changed (read before the copy came) without keeping a span
/// stale for good.
pub struct AddedBlocks {
    clock: AtomicU16,
    stamps: [AtomicU16; STABILITY_BLOCKS],
    /// The generation whose copy is awaited, + 1 (0: none).
    pending: AtomicU32,
    /// The blocks the last published ranges cover (a bit each), and per
    /// [`GROUP_BLOCKS`] blocks the generation that last added one of them
    /// (`is_copied`: the display's VRAM textures wait for their own blocks).
    covered: [AtomicU32; STABILITY_WORDS],
    generations: [AtomicU32; STABILITY_BLOCKS / GROUP_BLOCKS],
}

/// Blocks that share a generation in [`AddedBlocks`].
const GROUP_BLOCKS: usize = 4;

impl Default for AddedBlocks {
    fn default() -> Self {
        Self::new()
    }
}

impl AddedBlocks {
    pub const fn new() -> Self {
        AddedBlocks {
            clock: AtomicU16::new(0),
            stamps: [const { AtomicU16::new(0) }; STABILITY_BLOCKS],
            pending: AtomicU32::new(0),
            covered: [const { AtomicU32::new(0) }; STABILITY_WORDS],
            generations: [const { AtomicU32::new(0) }; STABILITY_BLOCKS / GROUP_BLOCKS],
        }
    }

    /// Whether the plugin's copy holds `size` bytes at VRAM `offset`: every
    /// block is in the published ranges and the generation that brought it
    /// is copied (`copied_generation`); the plugin keeps such blocks up to
    /// date while later requests are still on their way. False also for
    /// bytes no range covers (nothing is known about them).
    #[inline(never)]
    pub fn is_copied(&self, offset: u32, size: u32, copied_generation: u32) -> bool {
        let blocks = span_blocks(offset, size);
        !blocks.is_empty()
            && blocks.into_iter().all(|block| {
                let covered = self.covered[(block / 32) & (STABILITY_WORDS - 1)].load(Acquire) >> (block % 32) & 1 != 0;
                let added = self.generations[(block & (STABILITY_BLOCKS - 1)) / GROUP_BLOCKS].load(Relaxed);
                covered && copied_generation.wrapping_sub(added) as i32 >= 0
            })
    }

    /// Capture: publishing `ranges` as `generation`: stamps the blocks they
    /// add (one tick for all of them).
    pub fn note(&self, coverage: &mut RangeCoverage, ranges: impl IntoIterator<Item = (u32, u32)>, generation: u32) {
        let mut ticked = None;
        coverage.publish(ranges, |block| {
            let clock = *ticked.get_or_insert_with(|| self.clock.fetch_add(1, Relaxed).wrapping_add(1));
            self.stamps[block & (STABILITY_BLOCKS - 1)].store(clock, Relaxed);
            self.generations[(block & (STABILITY_BLOCKS - 1)) / GROUP_BLOCKS].store(generation, Relaxed);
        });
        // After the generations: a block seen covered has its own.
        for (shared, &bits) in self.covered.iter().zip(&coverage.bits) {
            shared.store(bits, Release);
        }
        if ticked.is_some() {
            self.pending.store(generation.wrapping_add(1).max(1), Relaxed);
        }
    }

    /// Capture: the plugin's `copied_generation`; ticks once when it reaches
    /// the awaited one.
    pub fn settle(&self, copied: u32) {
        let pending = self.pending.load(Relaxed);
        if pending != 0 && copied.wrapping_sub(pending.wrapping_sub(1)) as i32 >= 0 {
            self.pending.store(0, Relaxed);
            self.clock.fetch_add(1, Relaxed);
        }
    }

    pub fn clock(&self) -> u16 {
        self.clock.load(Relaxed)
    }

    pub fn stamp(&self, block: usize) -> u16 {
        self.stamps[block & (STABILITY_BLOCKS - 1)].load(Relaxed)
    }
}

/// Spans read whole for the memo at most this long: a model buffer most of
/// whose vertices the draw doesn't use is read once per change (MHF's quest:
/// up to ~21 KiB for ~400 indices), but not without bound.
pub const MAX_READ_BYTES: u32 = u16::MAX as u32;

/// The clocks a lookup checks against: the plugin's flip clock (its change
/// stamps) and the capture's [`AddedBlocks`] clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Clocks {
    pub copy: u16,
    pub added: u16,
}

/// One remembered span (16 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Entry {
    /// Copy offset of the span's first byte.
    offset: u32,
    /// The draw's `vertex_format` (the GE's 24 bits) and, in the top byte,
    /// the span's lowest alpha (`span_lowest_alpha`).
    format_lowest: u32,
    /// The span's length (at most [`MAX_READ_BYTES`]); 0 = empty.
    bytes: u16,
    /// The plugin's flip clock when the entry was last found or stored
    /// (which of a key's two slots gives way).
    used: u16,
    /// The clocks before the span was read.
    clocks: Clocks,
}

/// Entries; a power of two. Each span has two slots (two hashes): MHF's
/// quest field looks up ~95 spans a frame, and with one slot each in 128
/// they kept evicting each other (57 whole-span reads a frame).
pub const ENTRIES: usize = 256;

/// What a lookup found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// The span's lowest alpha, still valid.
    Hit(u8),
    /// Remembered, but a block of it was written since (or the entry is too
    /// old): read again.
    Stale,
    /// Not remembered.
    Miss,
}

/// The memo (display thread only).
pub struct SpanMemo {
    entries: [Entry; ENTRIES],
    /// The `raw_arena::COPY_EPOCH` the entries are from.
    epoch: u32,
    /// The newest plugin clock seen (a clock that goes back: a savestate).
    last_clock: u16,
}

impl Default for SpanMemo {
    fn default() -> Self {
        Self::new()
    }
}

impl SpanMemo {
    pub const fn new() -> Self {
        const EMPTY: Entry = Entry { offset: 0, format_lowest: 0, bytes: 0, used: 0, clocks: Clocks { copy: 0, added: 0 } };
        SpanMemo { entries: [EMPTY; ENTRIES], epoch: 0, last_clock: 0 }
    }

    /// Forgets everything.
    pub fn flush(&mut self) {
        for entry in &mut self.entries {
            entry.bytes = 0;
        }
    }

    /// Before lookups: the copy epoch and the plugin's clock now. Flushes on
    /// a new epoch or a clock that went back (a savestate load rewound it).
    /// Returns whether it flushed.
    pub fn begin(&mut self, epoch: u32, now: u16) -> bool {
        let went_back = now.wrapping_sub(self.last_clock) > 0x8000;
        let flush = epoch != self.epoch || went_back;
        if flush {
            self.flush();
            self.epoch = epoch;
        }
        self.last_clock = now;
        flush
    }

    /// The key's two slots.
    fn slots(offset: u32, bytes: u32, format: u32) -> [usize; 2] {
        let key = offset ^ bytes.rotate_left(16) ^ (format & 0xFF_FFFF).rotate_left(7);
        let first = key.wrapping_mul(0x9E37_79B1);
        let second = key.rotate_left(13).wrapping_mul(0x85EB_CA6B);
        [(first >> 24) as usize & (ENTRIES - 1), (second >> 24) as usize & (ENTRIES - 1)]
    }

    fn matches(entry: &Entry, offset: u32, bytes: u32, format: u32) -> bool {
        bytes != 0 && entry.bytes as u32 == bytes && entry.offset == offset && entry.format_lowest & 0xFF_FFFF == format & 0xFF_FFFF
    }

    /// The span of `bytes` at copy offset `offset` in `format` (24 bits):
    /// its lowest alpha if remembered and no block of it was changed or
    /// added since (`stamps(block)`: the plugin's and the capture's stamps
    /// of a block, `now`: their clocks).
    pub fn lookup(&mut self, offset: u32, bytes: u32, format: u32, now: Clocks, stamps: impl Fn(usize) -> Clocks) -> Lookup {
        let Some(slot) = Self::slots(offset, bytes, format).into_iter().find(|&slot| Self::matches(&self.entries[slot], offset, bytes, format)) else {
            return Lookup::Miss;
        };
        let entry = &mut self.entries[slot];
        let blocks = || span_blocks(offset, bytes).map(&stamps);
        if unchanged_since(entry.clocks.copy, now.copy, blocks().map(|stamp| stamp.copy))
            && unchanged_since(entry.clocks.added, now.added, blocks().map(|stamp| stamp.added))
        {
            entry.used = now.copy;
            Lookup::Hit((entry.format_lowest >> 24) as u8)
        } else {
            Lookup::Stale
        }
    }

    /// Remembers a span read after the clocks showed `clocks`: in its slot
    /// if it has one, else the empty or least recently used of its two.
    pub fn store(&mut self, offset: u32, bytes: u32, format: u32, clocks: Clocks, lowest: u8) {
        if bytes == 0 || bytes > MAX_READ_BYTES {
            return;
        }
        let [first, second] = Self::slots(offset, bytes, format);
        let age = |slot: usize| {
            let entry = &self.entries[slot];
            if Self::matches(entry, offset, bytes, format) {
                u32::MAX
            } else if entry.bytes == 0 {
                u32::MAX - 1
            } else {
                clocks.copy.wrapping_sub(entry.used) as u32
            }
        };
        let mut slot = if age(second) > age(first) { second } else { first };
        if age(slot) < u32::MAX - 1 {
            // Both taken by other spans: move one to its own other slot if
            // that is empty, else the least recently used one gives way.
            for candidate in [first, second] {
                let occupant = self.entries[candidate];
                let other = Self::slots(occupant.offset, occupant.bytes as u32, occupant.format_lowest)
                    .into_iter()
                    .find(|&other| other != candidate && self.entries[other].bytes == 0);
                if let Some(other) = other {
                    self.entries[other] = occupant;
                    slot = candidate;
                    break;
                }
            }
        }
        let format_lowest = format & 0xFF_FFFF | (lowest as u32) << 24;
        self.entries[slot] = Entry { offset, format_lowest, bytes: bytes as u16, used: clocks.copy, clocks };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opaque_source::used_alphas_reach;

    #[test]
    fn window_includes_both_ends() {
        // Stamp at the memo's clock: changed (the write may have come after
        // the read in the same flip).
        assert!(!unchanged_since(100, 105, [100]));
        assert!(!unchanged_since(100, 105, [105]));
        assert!(!unchanged_since(100, 105, [103]));
        assert!(unchanged_since(100, 105, [99, 0, 92]));
        // No stamps: unchanged.
        assert!(unchanged_since(100, 100, []));
    }

    #[test]
    fn window_across_the_wrap() {
        assert!(!unchanged_since(65_530, 4, [2]));
        assert!(!unchanged_since(65_530, 4, [65_535]));
        assert!(unchanged_since(65_530, 4, [65_500, 10]));
    }

    #[test]
    fn too_old_reads_again() {
        assert!(unchanged_since(0, MAX_AGE_FLIPS, [60_000]));
        assert!(!unchanged_since(0, MAX_AGE_FLIPS + 1, [60_000]));
        // A clock that went back looks very old: not used.
        assert!(!unchanged_since(500, 400, []));
    }

    #[test]
    fn offsets_match_the_plugin_record() {
        let mut record = BlockStability::new();
        record.clock = 0x1234;
        record.stamps[3] = 0xBEEF;
        let base = &record as *const BlockStability as *const u8;
        // Safe: inside `record`.
        unsafe {
            assert_eq!((base.add(CLOCK_OFFSET) as *const u16).read(), 0x1234);
            assert_eq!((base.add(STAMPS_OFFSET + 2 * 3) as *const u16).read(), 0xBEEF);
        }
    }

    #[test]
    fn span_blocks_cover_partial_blocks() {
        assert_eq!(span_blocks(0, 1), 0..1);
        assert_eq!(span_blocks(1023, 2), 0..2);
        assert_eq!(span_blocks(2048, 1024), 2..3);
        assert_eq!(span_blocks(5, 0), 0..0);
    }

    fn format_with(color: u32) -> VertexFormat {
        // Float position (3 << 7), the colour field (bits 2..4).
        VertexFormat((3 << 7) | (color << 2))
    }

    /// The span's lowest bounds what `used_alphas_reach` reads for any used
    /// subset: when it reaches `least`, the used check says yes too.
    #[test]
    fn span_lowest_agrees_with_used_check() {
        for color in [4u32, 5, 6, 7] {
            let format = format_with(color);
            let layout = format.layout();
            let stride = layout.size as usize;
            let at = layout.color_offset.unwrap() as usize;
            let alphas: [u8; 6] = [0xFF, 0xF0, 0x80, 0x7F, 0x10, 0x00];
            for count in 1..=alphas.len() {
                let mut bytes = vec![0u8; stride * count];
                for (vertex, &alpha) in bytes.chunks_exact_mut(stride).zip(&alphas[..count]) {
                    match color {
                        7 => vertex[at + 3] = alpha,
                        _ => vertex[at + 1] = alpha,
                    }
                }
                let lowest = span_lowest_alpha(format, &bytes).unwrap();
                let all: Vec<u16> = (0..count as u16).collect();
                for least in [1u8, 0x10, 0x11, 0x80, 0xEE, 0xFF] {
                    let mut seen = [0u32; 1];
                    let used = used_alphas_reach(format, &bytes, &all, false, (0, count as u32), least, &mut seen);
                    assert_eq!(lowest >= least, used, "color {color} count {count} least {least:#x} lowest {lowest:#x}");
                }
            }
        }
    }

    fn added_by(coverage: &mut RangeCoverage, ranges: &[(u32, u32)]) -> Vec<usize> {
        let mut blocks = Vec::new();
        coverage.publish(ranges.iter().copied(), |block| blocks.push(block));
        blocks
    }

    #[test]
    fn coverage_reports_only_added_blocks() {
        let mut coverage = RangeCoverage::new();
        assert_eq!(added_by(&mut coverage, &[(0, 4096)]), [0, 1, 2, 3]);
        // The same blocks again, a range inside them, fewer: nothing new.
        assert!(added_by(&mut coverage, &[(0, 4096), (1024, 100)]).is_empty());
        assert!(added_by(&mut coverage, &[(0, 2048)]).is_empty());
        // Blocks 2..3 dropped above: back now, new again.
        assert_eq!(added_by(&mut coverage, &[(0, 4096)]), [2, 3]);
        assert_eq!(added_by(&mut coverage, &[(0, 4096), (8191, 2)]), [7, 8]);
        assert!(added_by(&mut coverage, &[]).is_empty());
        assert_eq!(added_by(&mut coverage, &[(0, 1)]), [0]);
    }

    #[test]
    fn a_span_is_copied_once_the_request_that_brought_it_is() {
        let added = AddedBlocks::new();
        let mut coverage = RangeCoverage::new();
        assert!(!added.is_copied(0, 4096, 9), "never requested");
        added.note(&mut coverage, [(0, 64 * 1024)], 10);
        assert!(!added.is_copied(0, 4096, 9));
        assert!(added.is_copied(0, 4096, 10));
        // Later requests for other memory leave it alone, however many are
        // still on their way (NFS's race: a new one in 4 of 10 frames).
        added.note(&mut coverage, [(0, 64 * 1024), (0x10_0000, 4096)], 11);
        added.note(&mut coverage, [(0, 64 * 1024), (0x10_0000, 4096), (0x18_0000, 4096)], 12);
        assert!(added.is_copied(0x8000, 4096, 10));
        assert!(!added.is_copied(0x10_0000, 4096, 10));
        assert!(added.is_copied(0x10_0000, 4096, 11));
        assert!(!added.is_copied(0x18_0000, 4096, 11));
        assert!(!added.is_copied(0xF000, 8192, 12), "its second half was never requested");
        // Dropped and asked for again: the copy is from before.
        added.note(&mut coverage, [(0x10_0000, 4096)], 13);
        added.note(&mut coverage, [(0, 64 * 1024)], 14);
        assert!(!added.is_copied(0, 4096, 13));
        assert!(added.is_copied(0, 4096, 14));
        // A loaded savestate brings back an older copy and generation: the
        // capture starts with an empty coverage (it starts over).
        coverage = RangeCoverage::new();
        assert!(!added.is_copied(0, 4096, 3));
        added.note(&mut coverage, [(0, 64 * 1024)], 5);
        assert!(!added.is_copied(0, 4096, 4));
        assert!(added.is_copied(0, 4096, 5));
    }

    #[test]
    fn added_blocks_tick_at_publish_and_copy() {
        let added = AddedBlocks::new();
        let mut coverage = RangeCoverage::new();
        added.note(&mut coverage, [(1024, 2048)], 7);
        assert_eq!((added.clock(), added.stamp(1), added.stamp(2), added.stamp(0)), (1, 1, 1, 0));
        added.settle(6);
        assert_eq!(added.clock(), 1, "generation 7 not copied yet");
        added.settle(7);
        assert_eq!(added.clock(), 2, "copied: a tick past the stamps");
        added.settle(8);
        assert_eq!(added.clock(), 2, "once");
        added.note(&mut coverage, [(1024, 2048)], 8);
        assert_eq!(added.clock(), 2, "nothing added: no tick");
        added.note(&mut coverage, [(0, 3072)], 9);
        assert_eq!((added.clock(), added.stamp(0), added.stamp(1)), (3, 3, 1));
        // A memo read before the copy (clock 3) sees block 0 as changed; one
        // read after the copy's tick (4) sees it unchanged.
        added.settle(9);
        assert!(!unchanged_since(3, added.clock(), [added.stamp(0)]));
        assert!(unchanged_since(4, added.clock(), [added.stamp(0)]));
        // Generations wrap.
        added.note(&mut coverage, [(0, 4096)], u32::MAX);
        added.settle(u32::MAX - 1);
        assert_eq!(added.clock(), 5);
        added.settle(0);
        assert_eq!(added.clock(), 6);
    }

    fn clocks(copy: u16, added: u16) -> Clocks {
        Clocks { copy, added }
    }

    #[test]
    fn lookup_hit_stale_miss() {
        let mut memo = SpanMemo::new();
        memo.begin(1, 10);
        let none = [clocks(0, 0); 8];
        let at = |stamps: [Clocks; 8]| move |block: usize| stamps[block];
        assert_eq!(memo.lookup(4096, 3000, 0x522, clocks(10, 3), at(none)), Lookup::Miss);
        memo.store(4096, 3000, 0x522, clocks(10, 3), 0xFF);
        assert_eq!(memo.lookup(4096, 3000, 0x522, clocks(12, 3), at(none)), Lookup::Hit(0xFF));
        // Another format or length: not the same span.
        assert_eq!(memo.lookup(4096, 3000, 0x4522, clocks(12, 3), at(none)), Lookup::Miss);
        assert_eq!(memo.lookup(4096, 2000, 0x522, clocks(12, 3), at(none)), Lookup::Miss);
        // A block of the span (4096..7096: blocks 4..6) written at clock 11.
        let mut written = none;
        written[6].copy = 11;
        assert_eq!(memo.lookup(4096, 3000, 0x522, clocks(12, 3), at(written)), Lookup::Stale);
        // ... or added to the ranges since (added clock 4).
        let mut readded = none;
        readded[4].added = 4;
        assert_eq!(memo.lookup(4096, 3000, 0x522, clocks(12, 4), at(readded)), Lookup::Stale);
        // Blocks outside it: still a hit.
        let mut outside = none;
        outside[7] = clocks(11, 4);
        assert_eq!(memo.lookup(4096, 3000, 0x522, clocks(12, 4), at(outside)), Lookup::Hit(0xFF));
    }

    #[test]
    fn spans_sharing_a_slot_both_stay() {
        let mut memo = SpanMemo::new();
        memo.begin(1, 10);
        // ~100 spans like a quest frame's: each found again after all were stored.
        let keys: Vec<(u32, u32)> = (0..100u32).map(|i| (0x1A_0000 + i * 0x24C, 1000 + i * 52)).collect();
        for &(offset, bytes) in &keys {
            memo.store(offset, bytes, 0x11A, clocks(10, 1), 0xFF);
        }
        let found = keys.iter().filter(|&&(offset, bytes)| memo.lookup(offset, bytes, 0x11A, clocks(11, 1), |_| clocks(0, 0)) == Lookup::Hit(0xFF)).count();
        assert!(found >= 97, "{found} of 100 found");
        // Over a bound: not remembered.
        memo.store(0, MAX_READ_BYTES + 1, 1, clocks(11, 1), 0xFF);
        assert_eq!(memo.lookup(0, MAX_READ_BYTES + 1, 1, clocks(11, 1), |_| clocks(0, 0)), Lookup::Miss);
    }

    #[test]
    fn new_epoch_or_clock_back_flushes() {
        let mut memo = SpanMemo::new();
        memo.begin(1, 10);
        memo.store(0, 64, 1, clocks(10, 1), 0xFF);
        memo.begin(1, 11);
        assert_eq!(memo.lookup(0, 64, 1, clocks(11, 1), |_| clocks(0, 0)), Lookup::Hit(0xFF));
        memo.begin(2, 12);
        assert_eq!(memo.lookup(0, 64, 1, clocks(12, 1), |_| clocks(0, 0)), Lookup::Miss);
        memo.store(0, 64, 1, clocks(12, 1), 0xFF);
        memo.begin(2, 5); // a savestate's older clock
        assert_eq!(memo.lookup(0, 64, 1, clocks(5, 1), |_| clocks(0, 0)), Lookup::Miss);
    }
}
