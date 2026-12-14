//! Boxes around a raw draw's vertices, 32 at a time, kept from frame to
//! frame: which of them can lie next to the camera (`near_cut`) is then known
//! without reading the others from PSP RAM, which no cache of the Vita's
//! holds. In the heavy places of a lap Need for Speed's race reads 470 KiB of
//! its track a frame for this, 11 ms, to find 23 of 92 draws with such
//! triangles; the track itself never changes.
//!
//! Nothing tells us of a write to the PSP's main RAM, so a draw's boxes are
//! trusted as the texture cache trusts a texture: two of its positions are
//! looked at every frame, and all are read again every `KEPT_FRAMES` frames
//! or a few more (not every draw's in the same frame).

use core::sync::atomic::AtomicU8;

/// Boxes are kept (debug `nearboxes`, 1: default); 0: every vertex read every
/// frame, as before 2026-12-14; 2: both, and the draws whose marks differ
/// counted (render statistics `near_wrong`).
pub static KEEP_BOXES: AtomicU8 = AtomicU8::new(1);

/// The least and the most x, y, z of 32 vertices' 16-bit positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Box32 {
    pub low: [i16; 3],
    pub high: [i16; 3],
}

impl Box32 {
    pub const UNKNOWN: Box32 = Box32 { low: [i16::MAX; 3], high: [i16::MIN; 3] };

    pub fn is_known(&self) -> bool {
        self.low[0] <= self.high[0]
    }

    /// The box with `position` in it too.
    pub fn with(self, position: [i16; 3]) -> Box32 {
        Box32 {
            low: [0, 1, 2].map(|axis| self.low[axis].min(position[axis])),
            high: [0, 1, 2].map(|axis| self.high[axis].max(position[axis])),
        }
    }
}

/// A draw's boxes for `near_cut::find`: those it finds known it needn't read
/// the vertices of (unless they straddle a plane), the others it fills in.
pub struct Boxes<'a> {
    pub of: &'a mut [Box32],
    /// Any was filled in: to be kept.
    pub filled: bool,
}

/// How long boxes are trusted without reading the vertices again.
const KEPT_FRAMES: u32 = 8;
const SETS: usize = 64;
const WAYS: usize = 4;
/// 24 KiB: 65,536 vertices, twice what a heavy place looks through.
const MOST_BOXES: usize = 2048;

/// A draw's vertices: the address of the first one it uses, and up to which
/// it uses them.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub address: u32,
    pub vertices: u32,
}

#[derive(Clone, Copy)]
struct Entry {
    span: Span,
    /// Its first box, counted through all ever handed out (`KeptBoxes::next`).
    start: u32,
    /// The frame its vertices were last read in.
    read_in: u32,
    samples: [u32; 2],
}

const EMPTY: Entry = Entry { span: Span { address: 0, vertices: 0 }, start: 0, read_in: 0, samples: [0; 2] };

/// What `KeptBoxes::look_up` found, for `keep` after the search.
#[derive(Clone, Copy)]
pub struct Found {
    pub known: bool,
    samples: [u32; 2],
}

pub struct KeptBoxes {
    entries: [[Entry; WAYS]; SETS],
    boxes: [Box32; MOST_BOXES],
    /// The boxes are handed out in a ring: an entry's are its own until
    /// `MOST_BOXES` more have been.
    next: u32,
}

impl Default for KeptBoxes {
    fn default() -> Self {
        Self::new()
    }
}

impl KeptBoxes {
    pub const fn new() -> Self {
        KeptBoxes { entries: [[EMPTY; WAYS]; SETS], boxes: [Box32::UNKNOWN; MOST_BOXES], next: 0 }
    }

    fn set_of(span: Span) -> usize {
        ((span.address >> 2 ^ span.vertices) .wrapping_mul(0x9E37_79B1) >> 26) as usize % SETS
    }

    /// The place of `entry`'s boxes in the ring, if they are still its own.
    fn place(&self, entry: &Entry) -> Option<usize> {
        let intact = entry.span.vertices != 0 && self.next.wrapping_sub(entry.start) <= MOST_BOXES as u32;
        intact.then_some(entry.start as usize % MOST_BOXES)
    }

    /// `span`'s boxes into `out` (one per 32 vertices) for frame `frame`:
    /// those kept, or `UNKNOWN` ones. `samples`: what its vertices hold now in
    /// two places.
    pub fn look_up(&self, span: Span, frame: u32, samples: [u32; 2], out: &mut [Box32]) -> Found {
        let entry = self.entries[Self::set_of(span)].iter().find(|entry| entry.span == span);
        let trusted = |entry: &&Entry| entry.samples == samples && frame.wrapping_sub(entry.read_in) < KEPT_FRAMES + (span.address >> 5) % KEPT_FRAMES;
        let kept = entry.filter(trusted).and_then(|entry| self.boxes.get(self.place(entry)?..)?.get(..out.len()));
        match kept {
            Some(kept) => out.copy_from_slice(kept),
            None => out.fill(Box32::UNKNOWN),
        }
        Found { known: kept.is_some(), samples }
    }

    /// Keeps `boxes` of `span`, looked up in `frame` (`found`) and filled in.
    pub fn keep(&mut self, span: Span, frame: u32, found: Found, boxes: &[Box32]) {
        if boxes.is_empty() || boxes.len() > MOST_BOXES / 4 {
            return;
        }
        let set = Self::set_of(span);
        let known = self.entries[set].iter().position(|entry| entry.span == span);
        // An entry without boxes of its own any more, or the one read longest ago.
        let way = known.unwrap_or_else(|| {
            let age = |entry: &Entry| if self.place(entry).is_none() { u32::MAX } else { frame.wrapping_sub(entry.read_in) };
            (0..WAYS).max_by_key(|&way| age(&self.entries[set][way])).unwrap_or(0)
        });
        let place = match known.and_then(|way| self.place(&self.entries[set][way])) {
            Some(place) => place,
            None => {
                // (A draw's boxes lie side by side: the ring's end skipped.)
                let place = self.next as usize % MOST_BOXES;
                if place + boxes.len() > MOST_BOXES {
                    self.next = self.next.wrapping_add((MOST_BOXES - place) as u32);
                }
                self.entries[set][way].start = self.next;
                self.next = self.next.wrapping_add(boxes.len() as u32);
                self.entries[set][way].start as usize % MOST_BOXES
            }
        };
        self.boxes[place..place + boxes.len()].copy_from_slice(boxes);
        let entry = &mut self.entries[set][way];
        (entry.span, entry.samples) = (span, found.samples);
        if !found.known {
            entry.read_in = frame; // (else more of them, in words not used before)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxes(tag: i16, count: usize) -> Vec<Box32> {
        (0..count as i16).map(|k| Box32::UNKNOWN.with([tag, k, 0]).with([tag + 1, k, 5])).collect()
    }

    fn look(kept: &KeptBoxes, span: Span, frame: u32, samples: [u32; 2]) -> Option<Vec<Box32>> {
        let mut out = vec![Box32::UNKNOWN; span.vertices.div_ceil(32) as usize];
        kept.look_up(span, frame, samples, &mut out).known.then_some(out)
    }

    fn keep(kept: &mut KeptBoxes, span: Span, frame: u32, samples: [u32; 2], boxes: &[Box32]) {
        let found = kept.look_up(span, frame, samples, &mut vec![Box32::UNKNOWN; boxes.len()]);
        kept.keep(span, frame, found, boxes);
    }

    #[test]
    fn boxes_are_trusted_until_a_sample_changes_or_their_time_is_up() {
        let mut kept = KeptBoxes::new();
        let span = Span { address: 0x0950_0000, vertices: 70 };
        assert_eq!(look(&kept, span, 5, [1, 2]), None);
        keep(&mut kept, span, 5, [1, 2], &boxes(3, 3));
        assert_eq!(look(&kept, span, 5, [1, 2]), Some(boxes(3, 3)));
        assert_eq!(look(&kept, span, 12, [1, 2]), Some(boxes(3, 3)));
        assert_eq!(look(&kept, span, 12, [1, 9]), None, "something else lies there");
        assert_eq!(look(&kept, Span { vertices: 71, ..span }, 12, [1, 2]), None, "another draw");
        // Some more of them filled in: not read anew.
        keep(&mut kept, span, 12, [1, 2], &boxes(4, 3));
        assert_eq!(look(&kept, span, 12, [1, 2]), Some(boxes(4, 3)));
        assert_eq!(look(&kept, span, 13, [1, 2]), None, "{KEPT_FRAMES} frames");
        assert_eq!(look(&kept, span, 4, [1, 2]), None, "an earlier frame (a savestate)");
        // Not all at once.
        let later = Span { address: span.address + 3 * 32, vertices: 70 };
        keep(&mut kept, later, 5, [1, 2], &boxes(5, 3));
        assert!(look(&kept, later, 15, [1, 2]).is_some() && look(&kept, later, 16, [1, 2]).is_none());
    }

    #[test]
    fn boxes_handed_to_others_are_not_given_out() {
        let mut kept = KeptBoxes::new();
        let span = |k: u32| Span { address: 0x0900_0000 + 0x1234 * k, vertices: 32 * (1 + k % 90) };
        // Far more than fit, each looked up again as long as it is known:
        // never another's boxes.
        let mut answered = 0;
        for k in 0..2000u32 {
            let count = (1 + k % 90) as usize;
            keep(&mut kept, span(k), 1, [k, 0], &boxes(k as i16, count));
            for earlier in k.saturating_sub(60)..=k {
                if let Some(found) = look(&kept, span(earlier), 1, [earlier, 0]) {
                    assert_eq!(found, boxes(earlier as i16, (1 + earlier % 90) as usize), "{earlier} after {k}");
                    answered += 1;
                }
            }
            assert!(look(&kept, span(k), 1, [k, 0]).is_some());
        }
        assert!(answered > 20_000, "{answered}");
    }

    #[test]
    fn a_heavy_frame_s_draws_are_all_known_in_the_next() {
        let mut kept = KeptBoxes::new();
        let span = |k: u32| Span { address: 0x0950_0000 + 6000 * k, vertices: 420 };
        for k in 0..100 {
            keep(&mut kept, span(k), 1, [k, 0], &boxes(k as i16, 14));
        }
        let known = (0..100).filter(|&k| look(&kept, span(k), 2, [k, 0]).is_some()).count();
        assert!(known >= 95, "{known} of 100");
    }
}
