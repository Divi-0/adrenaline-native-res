//! Converted indices of the capture thread's indexed draws, remembered from
//! frame to frame (`frame_builder`'s `Writer::indexed`).
//!
//! An indexed raw draw reads its indices, finds their bounds and converts
//! them into a triangle list (`recorder::convert_indices_in_bounds`). Monster
//! Hunter Freedom's quest does that for ~650 draws a frame (~83,000 corners
//! from ~37,000 indices), ~2.6 ms of the capture walk,
//! for model index buffers that never change: every frame the same bytes give
//! the same corners.
//!
//! The corners depend on nothing but the index bytes, their format, the
//! PRIMs' types and counts, and `first - lowest` (`convert_indices_in_bounds`:
//! each corner is an index's low 16 bits plus that). So an entry holds the
//! key (where the indices start, how many, their size, every PRIM's type and
//! count) and where the bytes were read from: the slots and fill numbers of
//! the kept blocks (`PspMemory::kept_fill`; a kept block is one the walk keeps
//! from frame to frame while the plugin's stamps show no write, and its
//! number changes whenever its lines are read anew). The caller takes an
//! entry only while `PspMemory::still_kept` says the slots still have those
//! numbers: the same bytes and calls, so the same bounds and corners as
//! converting them again. Only draws whose vertices stay where they are
//! (`first` 0) are remembered or taken.
//!
//! Laid out for a walk that draws the same things in the same order every
//! frame: entries, their PRIMs and their corners are appended in the order
//! they are stored, and the entry after the last one found is tried first,
//! so a frame reads the memo front to back instead of at random (the table
//! by address is the fallback).
//!
//! Taken in place: where the GPU can read the memo (`GPU_READS`), a draw
//! found here draws its corners from the memo itself (`Frame::memo_indices`,
//! `frame::MEMO_INDICES`), so they are neither copied into the frame nor
//! into the index ring. Corners are only ever appended; the one thing that
//! overwrites them, a clear of the full memo, then waits until no frame
//! that read them in place may still be read by the display or the GPU
//! (`frame_done`, the raw arena's `protection`); hits copy their corners
//! meanwhile.
//!
//! Kept as strips: where `frame::LIST_STRIPS` is on, an entry holds its
//! list as one triangle strip if that is shorter (`frame::list_as_strip`,
//! made once when the entry is stored; `Found::strip`), and a draw that
//! reads it in place is drawn as a strip (`frame::MEMO_STRIP`). A strip can
//! only be read in place: a hit that would copy it (a clear waiting, mode 3)
//! converts its indices again instead.
//!
//! Its memory is one block (~340 KiB) the caller gives (on the Vita behind
//! the capture's state in its phycont block, which had the room, and mapped
//! for the GPU).

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::memory::KeptFill;
use crate::raw_arena::Protection;
use crate::recorder::PrimCall;

/// 0: off (every draw converts its indices); 1: on, corners taken in place
/// where the GPU can read them (default); 2: check mode: a draw found here
/// is converted again anyway and the two compared
/// (`DirectStats::memo_differed`); 3: on, corners always copied. Debug
/// `indexmemo`. Stored as the mode with its lowest bit flipped (the default
/// a zero, in .bss).
static MODE: AtomicU32 = AtomicU32::new(0);

/// The mode (`MODE`).
#[inline]
pub fn mode() -> u32 {
    MODE.load(Ordering::Relaxed) ^ 1
}

pub fn set_mode(mode: u32) {
    MODE.store(mode ^ 1, Ordering::Relaxed);
}

/// Whether the GPU may read the memo's memory (set by whoever maps it):
/// only then are corners taken in place.
pub static GPU_READS: AtomicBool = AtomicBool::new(false);

/// A clear asked from outside (`ask_clear`), done at the next frame's
/// start the safe way (it waits for frames that read in place).
static CLEAR_WANTED: AtomicBool = AtomicBool::new(false);

/// Asks for the memo to be cleared (its entries made again: after a change
/// of `frame::LIST_STRIPS`, so they take the new form).
pub fn ask_clear() {
    CLEAR_WANTED.store(true, Ordering::Relaxed);
}

/// Table slots (entry numbers by address): a power of two, open addressing.
const SLOTS: usize = 4096;
/// How far a lookup walks from an entry's home slot.
const PROBES: usize = 16;
/// Entries (MHF's quest: ~650 draws), corners (~83,000 a frame) and PRIMs
/// (~9,800).
const ENTRIES: usize = 2048;
const CORNERS: usize = 96 * 1024;
const CALLS: usize = 12 * 1024;
/// Frames between two clears of a full memo: a scene that needs more than
/// fits keeps what it has instead of starting over every frame.
const CLEAR_FRAMES: u32 = 60;

#[derive(Clone, Copy)]
#[repr(C)]
struct Entry {
    /// Where the indices start (as the PRIM gave it), how many, bytes each.
    index_start: u32,
    count: u32,
    size: u8,
    /// Bits 0-1 (`FORM_STRIP`): 0 the corners are the list; else one
    /// triangle strip (`frame::list_as_strip`): 1 on its own, 2 or 3 with
    /// that many bridge words in front (`bridge_words`). Plus
    /// `FROM_VERTEX_ADDRESS` (`Found::from_vertex_address`).
    form: u8,
    /// The PRIMs (their type and count in `calls`, from `calls_at`).
    call_count: u16,
    calls_at: u32,
    /// The kept blocks the indices were read from (`PspMemory::kept_fill`).
    kept: KeptFill,
    /// Their bounds.
    lowest: u32,
    highest: u32,
    /// The corners for `first` 0, in `corners` from `corners_at`; 0 corners:
    /// replaced by a later entry (matches nothing).
    corners_at: u32,
    corner_count: u32,
}

/// What a draw's indices give, found in the memo: to be taken only while
/// `kept` still holds (`PspMemory::still_kept`).
#[derive(Clone, Copy, Debug)]
pub struct Found {
    pub lowest: u32,
    pub highest: u32,
    pub kept: KeptFill,
    /// Where the triangle list's corners for `first` 0 are (`corners`, in
    /// corners from `corners_ptr`).
    pub corners_at: u32,
    /// How many (the strip's length if `strip`).
    pub corner_count: u32,
    /// Whether they are one triangle strip (`frame::MEMO_STRIP`), drawing
    /// the list's triangles: such an entry is only read in place.
    pub strip: bool,
    /// A strip stored right behind another strip: how many bridge words lie
    /// in front of its corners (from `corners_at - bridge`; 2 or 3, else 0).
    /// They continue the strip before into this one with triangles of no
    /// area, this one's first triangle at an even place (`bridge`), so a
    /// draw of the strip before that counts from the same place can take
    /// this one in (`frame::Geometry::finish_raw_memo_draw`).
    pub bridge: u32,
    /// Whether the corners count from the draw's vertex address
    /// (`raw_arena::VERTEX_BASE`), not from its span's first vertex.
    pub from_vertex_address: bool,
    /// Whether they may be read in place now (no clear waiting); the caller
    /// that does says so (`took_in_place`).
    pub in_place: bool,
}

/// The memo. All zeros is an empty one (made in zeroed memory).
#[repr(C)]
pub struct IndexMemo {
    /// Entry number + 1 by `home` (0: empty).
    table: [u16; SLOTS],
    entries: [Entry; ENTRIES],
    /// Each PRIM as `type << 16 | count` (a PRIM's count is 16 bits).
    calls: [u32; CALLS],
    corners: [u16; CORNERS],
    entry_count: u32,
    calls_used: u32,
    corners_used: u32,
    /// The entry after the last one found or stored: the next draw's guess.
    next: u32,
    /// Frames begun (`begin_frame`) and the one of the last clear.
    frame: u32,
    cleared: u32,
    /// Since the memo was made: entries stored and clears.
    pub stored: u32,
    pub clears: u32,
    /// The newest recorded frame whose draws read corners in place, + 1
    /// (0: none that may still be read), and whether the frame being
    /// recorded does.
    last_in_place: u32,
    in_place_now: bool,
    /// A clear the full memo waits for (`frame_done`).
    clear_asked: bool,
}

/// A PRIM as stored in `calls`.
#[inline(always)]
fn packed(call: &PrimCall) -> u32 {
    call.primitive_type << 16 | call.count
}

/// `Entry::form`'s parts.
const FORM_STRIP: u8 = 3;
const FROM_VERTEX_ADDRESS: u8 = 0x80;

/// How many bridge words go between a strip `length` corners long and the
/// next one (`Found::bridge`): its last corner, then the next strip's first
/// corner once, or twice after an odd length, so that the next strip's
/// first triangle lands on an even place and keeps its winding (as
/// `frame::list_as_strip` joins triangles inside one strip). Every triangle
/// across them has a repeated corner: no area, nothing drawn.
pub fn bridge_words(length: u32) -> u32 {
    if length % 2 == 0 {
        2
    } else {
        3
    }
}

impl IndexMemo {
    /// Makes an empty memo in zeroed memory at `place`.
    ///
    /// # Safety
    /// `place` must point to `size_of::<IndexMemo>()` zeroed, writable,
    /// aligned bytes, used by nobody else.
    pub unsafe fn init_zeroed(_place: *mut IndexMemo) {}

    /// A memo on the heap (tests; the replay makes its own the same way).
    #[cfg(test)]
    pub fn boxed() -> &'static mut IndexMemo {
        let layout = std::alloc::Layout::new::<IndexMemo>();
        // Safe: all-zero bytes are an empty memo (integers only).
        unsafe { &mut *(std::alloc::alloc_zeroed(layout) as *mut IndexMemo) }
    }

    /// A new frame is being recorded: its first draw is tried against the
    /// first entry.
    pub fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        self.next = 0;
        if CLEAR_WANTED.swap(false, Ordering::Relaxed) {
            // Done by `frame_done` once no frame that read in place may
            // still be drawn (at once if none).
            self.clear_asked = true;
        }
    }

    #[inline(always)]
    fn home(index_start: u32, count: u32) -> usize {
        (index_start >> 1 ^ index_start >> 13 ^ count.wrapping_mul(0x9E37)) as usize & (SLOTS - 1)
    }

    /// Whether `entry` is for these indices and PRIMs.
    #[inline(always)]
    fn same(&self, entry: &Entry, index_start: u32, count: u32, size: u32, calls: &[PrimCall]) -> bool {
        if entry.corner_count == 0 || entry.index_start != index_start || entry.count != count || entry.size as u32 != size || entry.call_count as usize != calls.len() {
            return false;
        }
        let at = entry.calls_at as usize;
        self.calls.get(at..at + calls.len()).is_some_and(|stored| stored.iter().zip(calls).all(|(&stored, call)| stored == packed(call)))
    }

    /// The table slot holding this key's entry, or the empty slot it would
    /// take (`None`: neither within `PROBES`).
    #[inline]
    fn slot_of(&self, index_start: u32, count: u32, size: u32, calls: &[PrimCall]) -> Option<usize> {
        let home = Self::home(index_start, count);
        (0..PROBES).map(|probe| (home + probe) & (SLOTS - 1)).find(|&slot| match self.table[slot] {
            0 => true,
            number => self.same(&self.entries[number as usize - 1], index_start, count, size, calls),
        })
    }

    /// The entry for these indices and PRIMs, if remembered (the caller
    /// checks its `kept`). The next lookup tries the entry after it first.
    pub(crate) fn find(&mut self, index_start: u32, count: u32, size: u32, calls: &[PrimCall]) -> Option<Found> {
        let guess = self.next as usize;
        let number = if guess < self.entry_count as usize && self.same(&self.entries[guess], index_start, count, size, calls) {
            guess
        } else {
            match self.table[self.slot_of(index_start, count, size, calls)?] {
                0 => return None,
                number => number as usize - 1,
            }
        };
        self.next = number as u32 + 1;
        let entry = &self.entries[number];
        Some(Found {
            lowest: entry.lowest,
            highest: entry.highest,
            kept: entry.kept,
            corners_at: entry.corners_at,
            corner_count: entry.corner_count,
            strip: entry.form & FORM_STRIP != 0,
            bridge: if entry.form & FORM_STRIP >= 2 { (entry.form & FORM_STRIP) as u32 } else { 0 },
            from_vertex_address: entry.form & FROM_VERTEX_ADDRESS != 0,
            in_place: !self.clear_asked,
        })
    }

    /// The corners all entries' lists lie in and how many (`Found::corners_at`
    /// counts from there).
    pub fn corners_ptr(&self) -> (*const u16, u32) {
        (self.corners.as_ptr(), CORNERS as u32)
    }

    /// A draw of the frame being recorded reads a found entry's corners in
    /// place.
    #[inline]
    pub fn took_in_place(&mut self) {
        self.in_place_now = true;
    }

    /// Recorded frame `finished` is done, `protection` saying which frames
    /// the display or the GPU may still read: a clear asked for goes ahead
    /// once none that read corners in place may be.
    pub fn frame_done(&mut self, finished: u32, protection: Protection) {
        if core::mem::take(&mut self.in_place_now) {
            self.last_in_place = finished.wrapping_add(1);
        }
        if let Some(frame) = self.last_in_place.checked_sub(1) {
            let done = match protection {
                Protection::From { oldest, .. } => (oldest.wrapping_sub(frame) as i32) > 0,
                Protection::Recent { finished } => finished.wrapping_sub(frame) >= crate::raw_arena::PROTECTED_FRAMES as u32,
            };
            if done {
                self.last_in_place = 0;
            }
        }
        if self.clear_asked && self.last_in_place == 0 {
            self.clear();
        }
    }

    /// The corners of a found entry.
    pub fn corners(&self, found: &Found) -> &[u16] {
        &self.corners[found.corners_at as usize..(found.corners_at + found.corner_count) as usize]
    }

    /// Remembers what these indices gave (`corners`, a triangle list, as
    /// the caller counts them: from the span's first vertex, or from the
    /// vertex address, `frame_builder::VERTEX_BASE`), read from `kept`: as
    /// one strip where `strips` and that is shorter (`frame::list_as_strip`),
    /// else the list. A strip stored right behind a strip (the entry stored
    /// last, its corners the last ones) gets the bridge words from it in
    /// front (`Found::bridge`). An entry of the same indices and PRIMs (read
    /// from blocks filled anew since) is replaced; nothing is stored without
    /// room (a full memo is cleared at most every `CLEAR_FRAMES` frames; the
    /// room asked is the list's and a bridge's).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn store(&mut self, index_start: u32, count: u32, size: u32, calls: &[PrimCall], kept: KeptFill, (lowest, highest): (u32, u32), corners: &[u16], strips: bool, from_vertex_address: bool) {
        if corners.is_empty() || size > u8::MAX as u32 || calls.len() > u16::MAX as usize || calls.iter().any(|call| call.count > 0xFFFF) {
            return;
        }
        // (Room for a bridge too: up to 3 words, `bridge`.)
        if self.entry_count as usize >= ENTRIES || self.calls_used as usize + calls.len() > CALLS || self.corners_used as usize + corners.len() + 3 > CORNERS {
            if self.frame.wrapping_sub(self.cleared) < CLEAR_FRAMES && self.clears > 0 {
                return;
            }
            if self.last_in_place != 0 || self.in_place_now {
                // Frames that read corners in place may still be drawn: the
                // clear waits (`frame_done`), hits copy until then.
                self.clear_asked = true;
                return;
            }
            self.clear();
            if calls.len() > CALLS || corners.len() + 3 > CORNERS {
                return;
            }
        }
        let Some(slot) = self.slot_of(index_start, count, size, calls) else {
            return;
        };
        if let Some(old) = (self.table[slot] as usize).checked_sub(1) {
            // Replaced: matches nothing from here on (the guess included).
            self.entries[old].corner_count = 0;
        }
        let calls_at = self.calls_used as usize;
        for (stored, call) in self.calls[calls_at..calls_at + calls.len()].iter_mut().zip(calls) {
            *stored = packed(call);
        }
        let mut corners_at = self.corners_used as usize;
        // A strip right behind a strip gets a bridge from it (`bridge`).
        let bridge = match self.entry_count.checked_sub(1).map(|last| &self.entries[last as usize]) {
            Some(last) if strips && last.form & FORM_STRIP != 0 && last.corner_count != 0 && last.corners_at + last.corner_count == self.corners_used => {
                Some((self.corners[corners_at - 1], bridge_words(last.corner_count)))
            }
            _ => None,
        };
        let skip = bridge.map_or(0, |(_, words)| words as usize);
        let room = &mut self.corners[corners_at + skip..corners_at + skip + corners.len()];
        let strip = if strips { crate::frame::list_as_strip(corners, room) } else { None };
        let (stored, form) = match (strip, bridge) {
            (Some(length), Some((last, words))) => {
                let first = self.corners[corners_at + skip];
                let words = words as usize;
                self.corners[corners_at] = last;
                self.corners[corners_at + 1..corners_at + words].fill(first);
                corners_at += words;
                self.corners_used += words as u32;
                (length, words as u8)
            }
            (Some(length), None) => (length, 1),
            (None, _) => {
                self.corners[corners_at..corners_at + corners.len()].copy_from_slice(corners);
                (corners.len(), 0)
            }
        };
        self.calls_used += calls.len() as u32;
        self.corners_used += stored as u32;
        let number = self.entry_count as usize;
        self.entries[number] = Entry {
            index_start,
            count,
            size: size as u8,
            form: form | if from_vertex_address { FROM_VERTEX_ADDRESS } else { 0 },
            call_count: calls.len() as u16,
            calls_at: calls_at as u32,
            kept,
            lowest,
            highest,
            corners_at: corners_at as u32,
            corner_count: stored as u32,
        };
        self.entry_count += 1;
        self.table[slot] = self.entry_count as u16;
        self.next = self.entry_count;
        self.stored = self.stored.wrapping_add(1);
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        crate::debug_hooks::call(crate::debug_hooks::Point::DrawJoined, u32::MAX, 0);
        self.table = [0; SLOTS];
        self.entry_count = 0;
        self.calls_used = 0;
        self.corners_used = 0;
        self.next = 0;
        self.cleared = self.frame;
        self.clears = self.clears.wrapping_add(1);
        self.clear_asked = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::primitive;

    fn strip(count: u32, index_address: u32) -> PrimCall {
        PrimCall { primitive_type: primitive::TRIANGLE_STRIP, count, vertex_address: 0x0410_0000, index_address }
    }

    fn kept(fill: u32) -> KeptFill {
        KeptFill { fills: [fill, 0], slots: [3, 0] }
    }

    /// A strip stored right behind a strip gets a bridge from it: its last
    /// corner, then the new strip's first once (after an even length) or
    /// twice (after an odd one), in front of the new strip's corners; a list
    /// behind a strip, and a strip behind a list, get none. How the corners
    /// count (`from_vertex_address`) is kept per entry.
    #[test]
    fn a_strip_behind_a_strip_gets_a_bridge() {
        let memo = IndexMemo::boxed();
        let key = |at: u32, count: u32| (0x0414_0000 + at, count, [strip(count, 0x0414_0000 + at)]);
        // As strips: [0 1 2 3] (4 corners), [4 5 6 7 8] (5), [9 10 11 12] (4).
        let lists: [&[u16]; 3] = [&[0, 1, 2, 2, 1, 3], &[4, 5, 6, 6, 5, 7, 6, 7, 8], &[9, 10, 11, 11, 10, 12]];
        for (n, list) in lists.iter().enumerate() {
            let (start, count, calls) = key(0x100 * n as u32, list.len() as u32);
            memo.store(start, count, 2, &calls, kept(1), (0, 12), list, true, n != 1);
        }
        let found: Vec<Found> = (0..3)
            .map(|n| {
                let (start, count, calls) = key(0x100 * n as u32, lists[n].len() as u32);
                memo.find(start, count, 2, &calls).expect("stored")
            })
            .collect();
        assert_eq!(found.iter().map(|found| found.bridge).collect::<Vec<_>>(), [0, 2, 3]);
        assert_eq!(found.iter().map(|found| found.from_vertex_address).collect::<Vec<_>>(), [true, false, true]);
        assert_eq!(memo.corners(&found[0]), &[0, 1, 2, 3]);
        assert_eq!(memo.corners(&found[1]), &[4, 5, 6, 7, 8]);
        assert_eq!(memo.corners(&found[2]), &[9, 10, 11, 12]);
        let words = |found: &Found| &memo.corners[(found.corners_at - found.bridge) as usize..found.corners_at as usize];
        assert_eq!(words(&found[1]), &[3, 4], "after 4 corners: last, first");
        assert_eq!(words(&found[2]), &[8, 9, 9], "after 5 corners: last, first twice");
        for pair in found.windows(2) {
            assert_eq!(pair[0].corners_at + pair[0].corner_count + pair[1].bridge, pair[1].corners_at, "the words follow on");
        }

        // A list (as long as its strip would be: kept a list) behind a
        // strip, a strip behind that list: no bridges.
        let memo = IndexMemo::boxed();
        memo.store(0x0414_0000, 6, 2, &[strip(6, 0x0414_0000)], kept(1), (0, 3), lists[0], true, true);
        memo.store(0x0414_0100, 3, 2, &[strip(3, 0x0414_0100)], kept(1), (0, 2), &[0, 1, 2], true, true);
        memo.store(0x0414_0200, 6, 2, &[strip(6, 0x0414_0200)], kept(1), (9, 12), lists[2], true, true);
        let list = memo.find(0x0414_0100, 3, 2, &[strip(3, 0x0414_0100)]).unwrap();
        let after = memo.find(0x0414_0200, 6, 2, &[strip(6, 0x0414_0200)]).unwrap();
        assert!(!list.strip && list.bridge == 0);
        assert!(after.strip && after.bridge == 0);
    }

    #[test]
    fn finds_only_the_same_indices_and_prims() {
        let memo = IndexMemo::boxed();
        let calls = [strip(4, 0x0414_0000), strip(5, 0x0414_0008)];
        let corners = [0u16, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7, 6, 7, 8];
        memo.store(0x0414_0000, 9, 2, &calls, kept(7), (10, 18), &corners, false, false);
        let found = memo.find(0x0414_0000, 9, 2, &calls).expect("remembered");
        assert_eq!((found.lowest, found.highest, found.kept, memo.corners(&found)), (10, 18, kept(7), &corners[..]));
        assert!(memo.find(0x0414_0000, 9, 1, &calls).is_none(), "another index size");
        assert!(memo.find(0x0414_0002, 9, 2, &calls).is_none(), "elsewhere");
        let other_split = [strip(5, 0x0414_0000), strip(4, 0x0414_000A)];
        assert!(memo.find(0x0414_0000, 9, 2, &other_split).is_none(), "the same total split otherwise");
        let fan = [PrimCall { primitive_type: primitive::TRIANGLE_FAN, ..calls[0] }, calls[1]];
        assert!(memo.find(0x0414_0000, 9, 2, &fan).is_none(), "another type");
        assert!(memo.find(0x0414_0000, 9, 2, &calls[..1]).is_none(), "fewer PRIMs");
    }

    /// With strips on, an entry keeps its list as one strip where shorter
    /// (drawing the list's triangles), the list where not; the next entry's
    /// corners follow the strip, not the list's length.
    #[test]
    fn entries_keep_strips_where_shorter() {
        let memo = IndexMemo::boxed();
        let calls = [strip(4, 0x0414_0000), strip(5, 0x0414_0008)];
        let list = [0u16, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7, 6, 7, 8];
        memo.store(0x0414_0000, 9, 2, &calls, kept(7), (10, 18), &list, true, false);
        let found = memo.find(0x0414_0000, 9, 2, &calls).expect("remembered");
        assert!(found.strip);
        assert_eq!(memo.corners(&found), &[0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8]);
        assert_eq!(found.corner_count, 11);
        assert!(crate::frame::strip_draws_list(memo.corners(&found), &list));
        // One triangle: a strip is no shorter, the list stays.
        let one = [strip(3, 0x0414_0100)];
        memo.store(0x0414_0100, 3, 2, &one, kept(7), (0, 2), &[0, 1, 2], true, false);
        let found = memo.find(0x0414_0100, 3, 2, &one).expect("remembered");
        assert!(!found.strip);
        assert_eq!((found.corners_at, memo.corners(&found)), (11, &[0u16, 1, 2][..]));
        // Strips off: the list.
        let other = [strip(4, 0x0414_0200), strip(5, 0x0414_0208)];
        memo.store(0x0414_0200, 9, 2, &other, kept(7), (10, 18), &list, false, false);
        let found = memo.find(0x0414_0200, 9, 2, &other).expect("remembered");
        assert!(!found.strip);
        assert_eq!(memo.corners(&found), &list);
    }

    /// A clear asked from outside (`ask_clear`, taken at a frame's start:
    /// set here directly, the flag is global) waits like a full memo's, then
    /// clears.
    #[test]
    fn a_clear_asked_from_outside_waits_like_a_full_one() {
        let memo = IndexMemo::boxed();
        let call = [strip(3, 0x0414_0000)];
        memo.begin_frame();
        memo.store(0x0414_0000, 3, 2, &call, kept(1), (0, 2), &[0, 1, 2], true, false);
        memo.took_in_place();
        memo.frame_done(10, Protection::From { finished: 10, oldest: 8 });
        memo.begin_frame();
        memo.clear_asked = true;
        let found = memo.find(0x0414_0000, 3, 2, &call).expect("still there");
        assert!(!found.in_place, "a clear is waiting");
        memo.frame_done(11, Protection::From { finished: 11, oldest: 11 });
        assert_eq!(memo.clears, 1);
        assert!(memo.find(0x0414_0000, 3, 2, &call).is_none());
    }

    #[test]
    fn a_refilled_block_replaces_the_entry() {
        let memo = IndexMemo::boxed();
        let calls = [strip(3, 0x0414_0000)];
        memo.store(0x0414_0000, 3, 2, &calls, kept(1), (0, 2), &[0, 1, 2], false, false);
        memo.store(0x0414_0000, 3, 2, &calls, kept(2), (4, 6), &[0, 2, 1], false, false);
        for frame in 0..2 {
            // The guess (the first entry, at a frame's start) is replaced too.
            memo.begin_frame();
            let found = memo.find(0x0414_0000, 3, 2, &calls).expect("the new one");
            assert_eq!((found.kept, found.lowest, memo.corners(&found)), (kept(2), 4, &[0u16, 2, 1][..]), "frame {frame}");
        }
    }

    #[test]
    fn draws_in_the_same_order_are_found_by_the_guess() {
        let memo = IndexMemo::boxed();
        let draw = |n: u32| (0x0414_0000 + 64 * n, [strip(3, 0x0414_0000 + 64 * n)]);
        for n in 0..4 {
            let (start, calls) = draw(n);
            memo.store(start, 3, 2, &calls, kept(n + 1), (n, n + 2), &[0, 1, n as u16], false, false);
        }
        memo.begin_frame();
        for n in [0, 1, 3, 2, 0] {
            // In order, then out of order (the table finds those).
            let (start, calls) = draw(n);
            let found = memo.find(start, 3, 2, &calls).expect("found");
            assert_eq!((found.lowest, memo.corners(&found)[2], memo.next), (n, n as u16, n + 1));
        }
    }

    #[test]
    fn colliding_entries_all_stay_findable() {
        let memo = IndexMemo::boxed();
        // Many draws of one frame (more than share a home slot by chance).
        for draw in 0..700u32 {
            let start = 0x0414_0000 + 64 * draw;
            memo.store(start, 3, 2, &[strip(3, start)], kept(draw + 1), (draw, draw + 2), &[0, 1, draw as u16], false, false);
        }
        // Backwards: the guess never right.
        for draw in (0..700u32).rev() {
            let start = 0x0414_0000 + 64 * draw;
            memo.next = 0;
            let found = memo.find(start, 3, 2, &[strip(3, start)]).expect("found");
            assert_eq!((found.lowest, found.kept, memo.corners(&found)[2]), (draw, kept(draw + 1), draw as u16));
        }
    }

    #[test]
    fn a_full_memo_is_cleared_at_most_every_clear_frames() {
        let memo = IndexMemo::boxed();
        let big = vec![1u16; CORNERS / 2 + 1];
        let call = |n: u32| [strip(3, 0x0414_0000 + 64 * n)];
        memo.begin_frame();
        memo.store(0x0414_0000, 3, 2, &call(0), kept(1), (0, 2), &big, false, false);
        memo.store(0x0414_0040, 3, 2, &call(1), kept(1), (0, 2), &big, false, false);
        assert_eq!(memo.clears, 1, "the second did not fit: cleared");
        assert!(memo.find(0x0414_0000, 3, 2, &call(0)).is_none(), "cleared");
        assert!(memo.find(0x0414_0040, 3, 2, &call(1)).is_some());
        memo.begin_frame();
        memo.store(0x0414_0080, 3, 2, &call(2), kept(1), (0, 2), &big, false, false);
        assert_eq!(memo.clears, 1, "not again so soon: not stored");
        assert!(memo.find(0x0414_0080, 3, 2, &call(2)).is_none());
        assert!(memo.find(0x0414_0040, 3, 2, &call(1)).is_some(), "kept");
        for _ in 0..CLEAR_FRAMES {
            memo.begin_frame();
        }
        memo.store(0x0414_0080, 3, 2, &call(2), kept(1), (0, 2), &big, false, false);
        assert_eq!(memo.clears, 2);
        assert!(memo.find(0x0414_0080, 3, 2, &call(2)).is_some());
    }

    #[test]
    fn a_clear_waits_for_frames_that_read_in_place() {
        let memo = IndexMemo::boxed();
        let big = vec![1u16; CORNERS / 2 + 1];
        let call = |n: u32| [strip(3, 0x0414_0000 + 64 * n)];
        memo.begin_frame();
        memo.store(0x0414_0000, 3, 2, &call(0), kept(1), (0, 2), &big, false, false);
        let found = memo.find(0x0414_0000, 3, 2, &call(0)).expect("stored");
        assert!(found.in_place);
        memo.took_in_place();
        memo.frame_done(10, Protection::From { finished: 10, oldest: 8 });
        // Full: the clear waits while frame 10 may still be drawn.
        memo.store(0x0414_0040, 3, 2, &call(1), kept(1), (0, 2), &big, false, false);
        assert_eq!(memo.clears, 0, "asked, not done");
        let found = memo.find(0x0414_0000, 3, 2, &call(0)).expect("still there");
        assert!(!found.in_place, "copied until the clear");
        memo.frame_done(11, Protection::From { finished: 11, oldest: 10 });
        assert_eq!(memo.clears, 0, "frame 10 still in use");
        memo.frame_done(12, Protection::From { finished: 12, oldest: 11 });
        assert_eq!(memo.clears, 1, "frame 10 done: cleared");
        assert!(memo.find(0x0414_0000, 3, 2, &call(0)).is_none());
        // Nothing read in place since: the next full memo clears at once.
        for _ in 0..CLEAR_FRAMES {
            memo.begin_frame();
        }
        memo.store(0x0414_0000, 3, 2, &call(0), kept(1), (0, 2), &big, false, false);
        memo.store(0x0414_0040, 3, 2, &call(1), kept(1), (0, 2), &big, false, false);
        assert_eq!(memo.clears, 2);
        // A display that takes no frames: the recent frames' rule.
        memo.took_in_place();
        memo.frame_done(20, Protection::Recent { finished: 20 });
        let done_at = 20 + crate::raw_arena::PROTECTED_FRAMES as u32;
        memo.frame_done(done_at - 1, Protection::Recent { finished: done_at - 1 });
        assert_ne!(memo.last_in_place, 0);
        memo.frame_done(done_at, Protection::Recent { finished: done_at });
        assert_eq!(memo.last_in_place, 0);
    }

    #[test]
    fn entries_run_out_before_the_table() {
        let memo = IndexMemo::boxed();
        for draw in 0..ENTRIES as u32 + 1 {
            let start = 0x0414_0000 + 64 * draw;
            memo.store(start, 3, 2, &[strip(3, start)], kept(1), (0, 2), &[0, 1, 2], false, false);
        }
        assert_eq!((memo.clears, memo.entry_count), (1, 1), "the last one after a clear");
    }
}
