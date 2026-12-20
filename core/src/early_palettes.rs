//! Palettes the game rewrites every frame, read at the walk's start.
//!
//! A palette's words are read with the first draw that uses it
//! (`recorder::LoadedPalette`): by the copier, when the walk gets to that
//! draw. The GE reads them when it executes the list, right after the game
//! enqueued it. A game that writes the next frame's palette while its list is
//! still being walked gives us the next frame's colours: Kenka Bancho's cloud
//! wipe slides a white alpha ramp one entry a frame, and the game writes the
//! next ramp 2-4.5 ms after enqueueing a list our walk takes ~10 ms over (the
//! mask is its second-to-last draw); every picture of the wipe was one alpha
//! step (16/255) whiter on the ramp than Sony's (2026-11-28).
//!
//! So palettes whose words changed at the same address since the last frame
//! (`note_frame`, at a frame's end) are read again when the next frame's
//! first list is enqueued (`read_now`), before the walk, and a draw that
//! places one of them takes those words (`words`) instead of a later copy.
//! A few at most (`MAX_EARLY`, 1 KiB each): only palettes that change.
//!
//! A palette that never changed can be gone too: when Final Fantasy's menu
//! closes, the game enqueues one last menu frame and loads the field over the
//! freed memory, 5-10 ms before our copy of the crystals' palettes (a frame of
//! coloured dots, 2026-12-20). So in frames with few palettes (`STILL_WORDS`
//! in all, `STILL_PALETTES`) all those of the last frame in main memory are
//! read at the enqueue (`STILL_EARLY`). They hold only for a list that was
//! complete then: what the game writes before a later list or stall update is
//! meant for the commands after it (`forget_still`).

use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::FramePalette;
use crate::memory::PspMemory;

/// Whether changing palettes are read at the walk's start (on by default;
/// off: with their draw's job only, as before 2026-11-28).
pub static EARLY_PALETTES: AtomicBool = AtomicBool::new(true);

/// Whether all palettes of a frame with few are read at the next walk's start
/// (debug `stillpalettes`; with `EARLY_PALETTES` only).
pub static STILL_EARLY: AtomicBool = AtomicBool::new(true);

/// Words of a frame's palettes at most for `STILL_EARLY`, 14 KiB: Final
/// Fantasy's menu has 3424. The 3D races and fights have more (Need for Speed
/// up to 11,176, MTX Mototrax 26,160) and read nothing here.
pub const STILL_WORDS: usize = 3584;
/// Palettes of a frame at most for `STILL_EARLY`.
const STILL_PALETTES: usize = 64;

/// Palettes read at a walk's start at most.
pub const MAX_EARLY: usize = 4;
/// Words of one palette at most (CLUT_LOAD: 64 blocks of 8 words).
const MAX_WORDS: usize = 512;
/// Where the PSP's main memory begins (physical).
const MAIN_MEMORY: u32 = 0x0800_0000;
/// Slots of the table of palettes seen (a power of two).
const SEEN_SLOTS: usize = 512;
/// Slots probed for one palette.
const PROBES: usize = 8;
/// A palette is read early at this many walks after its last change.
const KEEP_FRAMES: u32 = 8;

#[derive(Clone, Copy)]
struct Seen {
    address: u32,
    word_count: u32,
    hash: u32,
    /// The frame it was last seen in (0: empty slot).
    frame: u32,
}

#[derive(Clone, Copy)]
struct Early {
    /// 0: a free entry.
    address: u32,
    word_count: u32,
    /// The frame its words last changed in.
    changed: u32,
    /// `words` were read for the frame being recorded.
    read: bool,
    words: [u32; MAX_WORDS],
}

/// A palette of the last frame, its words at `offset` in `still_words`.
#[derive(Clone, Copy)]
struct Still {
    address: u32,
    word_count: u32,
    offset: u32,
    /// Read for the frame being recorded.
    read: bool,
}

pub struct EarlyPalettes {
    seen: [Seen; SEEN_SLOTS],
    early: [Early; MAX_EARLY],
    /// Frames noted (`note_frame`); 0 before the first.
    frame: u32,
    /// The last frame's palettes in main memory, if few (`STILL_EARLY`).
    still: [Still; STILL_PALETTES],
    still_count: usize,
    /// Their words, `STILL_WORDS`; `None`: no room given (`set_still_room`),
    /// none read.
    still_words: Option<&'static mut [u32; STILL_WORDS]>,
}

impl Default for EarlyPalettes {
    fn default() -> Self {
        EarlyPalettes::new()
    }
}

impl EarlyPalettes {
    pub const fn new() -> EarlyPalettes {
        const NO_SEEN: Seen = Seen { address: 0, word_count: 0, hash: 0, frame: 0 };
        const NO_EARLY: Early = Early { address: 0, word_count: 0, changed: 0, read: false, words: [0; MAX_WORDS] };
        const NO_STILL: Still = Still { address: 0, word_count: 0, offset: 0, read: false };
        EarlyPalettes {
            seen: [NO_SEEN; SEEN_SLOTS],
            early: [NO_EARLY; MAX_EARLY],
            frame: 0,
            still: [NO_STILL; STILL_PALETTES],
            still_count: 0,
            still_words: None,
        }
    }

    /// Room for the words of `STILL_EARLY`'s palettes, kept from then on.
    pub fn set_still_room(&mut self, room: &'static mut [u32; STILL_WORDS]) {
        self.still_words = Some(room);
    }

    /// A frame's end: its palettes (`Frame::palettes`) and their hashes
    /// (`Frame::palette_hashes`, resolved). A palette whose hash differs
    /// from the one it had at the same address in the frame before is read
    /// at the next walks' starts. The words read for this frame are spent.
    pub fn note_frame(&mut self, palettes: &[FramePalette], hashes: &[u32]) {
        self.note_changing(palettes, hashes);
        self.note_still(palettes);
    }

    fn note_changing(&mut self, palettes: &[FramePalette], hashes: &[u32]) {
        self.frame = self.frame.wrapping_add(1).max(1);
        let frame = self.frame;
        for (palette, &hash) in palettes.iter().zip(hashes) {
            if palette.address == 0 {
                continue; // words from an old saved state
            }
            let Some(slot) = self.slot(palette.address, palette.word_count) else {
                continue;
            };
            let seen = &mut self.seen[slot];
            let changed = seen.address == palette.address && seen.frame == frame.wrapping_sub(1) && seen.hash != hash;
            *seen = Seen { address: palette.address, word_count: palette.word_count, hash, frame };
            if changed {
                self.mark(palette.address, palette.word_count);
            }
        }
        for early in self.early.iter_mut() {
            early.read = false;
            if early.address != 0 && frame.wrapping_sub(early.changed) >= KEEP_FRAMES {
                early.address = 0;
            }
        }
    }

    /// The frame's palettes for `STILL_EARLY`, or none if they are too many.
    fn note_still(&mut self, palettes: &[FramePalette]) {
        self.still_count = 0;
        if self.still_words.is_none() || !STILL_EARLY.load(Ordering::Relaxed) || palettes.len() > STILL_PALETTES {
            return;
        }
        let mut offset = 0;
        // (Main memory only: a VRAM palette is answered from VRAM copies.)
        for (count, palette) in palettes.iter().filter(|palette| palette.address >= MAIN_MEMORY).enumerate() {
            let end = offset + palette.word_count as usize;
            if end > STILL_WORDS {
                self.still_count = 0;
                return;
            }
            self.still[count] = Still { address: palette.address, word_count: palette.word_count, offset: offset as u32, read: false };
            self.still_count = count + 1;
            offset = end;
        }
    }

    /// The GE gets more to do than the list the palettes were read for:
    /// what the game wrote until now is meant for it. (The changing ones stay,
    /// as before.)
    pub fn forget_still(&mut self) {
        self.still[..self.still_count].iter_mut().for_each(|still| still.read = false);
    }

    /// The seen-table slot of a palette: its own, else an empty one or one
    /// not seen in the last frame; `None` if the probed slots are all taken.
    fn slot(&self, address: u32, word_count: u32) -> Option<usize> {
        let start = ((address ^ word_count.rotate_left(16)).wrapping_mul(0x9E37_79B1) >> 23) as usize % SEEN_SLOTS;
        let mut free = None;
        for probe in 0..PROBES {
            let slot = (start + probe) % SEEN_SLOTS;
            let seen = &self.seen[slot];
            if seen.address == address && seen.word_count == word_count {
                return Some(slot);
            }
            let stale = seen.frame == 0 || self.frame.wrapping_sub(seen.frame) > 1;
            if free.is_none() && stale {
                free = Some(slot);
            }
        }
        free
    }

    /// Reads `address` at the walk's start from now on (a free entry, or
    /// the one that changed longest ago; all changed lately: not added).
    fn mark(&mut self, address: u32, word_count: u32) {
        let frame = self.frame;
        if let Some(early) = self.early.iter_mut().find(|early| early.address == address && early.word_count == word_count) {
            early.changed = frame;
            return;
        }
        let oldest = (0..MAX_EARLY).min_by_key(|&i| if self.early[i].address == 0 { 0 } else { self.early[i].changed.max(1) }).unwrap_or(0);
        let entry = &mut self.early[oldest];
        if entry.address == 0 || frame.wrapping_sub(entry.changed) >= KEEP_FRAMES {
            *entry = Early { address, word_count, changed: frame, read: false, words: [0; MAX_WORDS] };
        }
    }

    /// The walk's start (the frame's first list enqueued): reads the
    /// changing palettes' words now. Returns how many were read.
    pub fn read_now(&mut self, memory: &mut impl PspMemory) -> u32 {
        if !EARLY_PALETTES.load(Ordering::Relaxed) {
            return 0;
        }
        let mut read = 0;
        for early in self.early.iter_mut().filter(|early| early.address != 0) {
            let count = (early.word_count as usize).min(MAX_WORDS);
            early.read = memory.read_words(early.address, &mut early.words[..count]).is_some();
            read += early.read as u32;
        }
        let Some(still_words) = &mut self.still_words else { return read };
        for still in &mut self.still[..self.still_count] {
            let same = |early: &Early| early.read && early.address == still.address && early.word_count == still.word_count;
            if self.early.iter().any(same) {
                continue; // `words` finds that one first
            }
            let words = &mut still_words[still.offset as usize..][..still.word_count as usize];
            still.read = memory.read_words(still.address, words).is_some();
            read += still.read as u32;
        }
        read
    }

    /// The words of the palette at `address` read at this walk's start, if
    /// it is one of the changing ones.
    pub fn words(&self, address: u32, word_count: u32) -> Option<&[u32]> {
        if let Some(early) = self.early.iter().find(|early| early.read && early.address == address && early.word_count == word_count) {
            return Some(&early.words[..(word_count as usize).min(MAX_WORDS)]);
        }
        let still = self.still[..self.still_count].iter().find(|still| still.read && still.address == address && still.word_count == word_count)?;
        Some(&self.still_words.as_ref()?[still.offset as usize..][..word_count as usize])
    }

    /// Forgets everything (a new game).
    pub fn clear(&mut self) {
        let room = self.still_words.take();
        *self = EarlyPalettes::new();
        self.still_words = room;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::test_memory::TestMemory;

    const ADDRESS: u32 = 0x08E8_7AD0;

    fn palette(address: u32) -> FramePalette {
        FramePalette { address, word_count: 8, offset: 0 }
    }

    #[test]
    fn a_palette_that_changes_at_its_address_is_read_at_the_next_walks_start() {
        let mut early = Box::new(EarlyPalettes::new());
        let mut memory = TestMemory::default();
        early.note_changing(&[palette(ADDRESS)], &[1]);
        memory.write(ADDRESS, &[0x11; 8]);
        assert_eq!(early.read_now(&mut memory), 0, "seen once: nothing to read early");
        early.note_changing(&[palette(ADDRESS)], &[2]);
        memory.write(ADDRESS, &[0x22; 8]);
        assert_eq!(early.read_now(&mut memory), 1);
        memory.write(ADDRESS, &[0x33; 8]); // the game writes the next one during the walk
        assert_eq!(early.words(ADDRESS, 8), Some(&[0x22u32; 8][..]), "the words of the walk's start");
        assert_eq!(early.words(ADDRESS, 16), None, "another length is another palette");
        early.note_changing(&[palette(ADDRESS)], &[3]);
        assert_eq!(early.words(ADDRESS, 8), None, "spent at the frame's end");
    }

    #[test]
    fn a_palette_that_stays_the_same_is_never_read_early() {
        let mut early = Box::new(EarlyPalettes::new());
        let mut memory = TestMemory::default();
        memory.write(ADDRESS, &[0x11; 8]);
        for _ in 0..5 {
            early.note_changing(&[palette(ADDRESS)], &[7]);
            assert_eq!(early.read_now(&mut memory), 0);
        }
    }

    #[test]
    fn a_change_after_a_frame_without_the_palette_does_not_count() {
        let mut early = Box::new(EarlyPalettes::new());
        let mut memory = TestMemory::default();
        memory.write(ADDRESS, &[0x11; 8]);
        early.note_changing(&[palette(ADDRESS)], &[1]);
        early.note_changing(&[], &[]);
        early.note_changing(&[palette(ADDRESS)], &[2]);
        assert_eq!(early.read_now(&mut memory), 0, "the palette was gone a frame: maybe another texture's");
    }

    #[test]
    fn a_palette_that_stopped_changing_is_dropped_after_a_while() {
        let mut early = Box::new(EarlyPalettes::new());
        let mut memory = TestMemory::default();
        memory.write(ADDRESS, &[0x11; 8]);
        early.note_changing(&[palette(ADDRESS)], &[1]);
        early.note_changing(&[palette(ADDRESS)], &[2]);
        for _ in 0..KEEP_FRAMES {
            assert_eq!(early.read_now(&mut memory), 1);
            early.note_changing(&[palette(ADDRESS)], &[2]);
        }
        assert_eq!(early.read_now(&mut memory), 0);
    }

    #[test]
    fn at_most_a_few_are_read_early() {
        let mut early = Box::new(EarlyPalettes::new());
        let mut memory = TestMemory::default();
        let palettes: Vec<FramePalette> = (0..10).map(|i| palette(ADDRESS + 0x400 * i)).collect();
        for i in 0..10 {
            memory.write(ADDRESS + 0x400 * i, &[i; 8]);
        }
        early.note_changing(&palettes, &[1; 10]);
        early.note_changing(&palettes, &[2; 10]);
        assert_eq!(early.read_now(&mut memory), MAX_EARLY as u32);
    }

    #[test]
    fn a_frame_with_few_palettes_has_them_all_read_at_the_next_walks_start() {
        let mut early = Box::new(EarlyPalettes::new());
        early.set_still_room(Box::leak(Box::new([0; STILL_WORDS])));
        let mut memory = TestMemory::default();
        let palettes: Vec<FramePalette> = (0..4).map(|i| FramePalette { word_count: 256, ..palette(ADDRESS + 0x400 * i) }).collect();
        for i in 0..4 {
            memory.write(ADDRESS + 0x400 * i, &[i + 1; 256]);
        }
        early.note_frame(&palettes, &[1, 2, 3, 4]);
        assert_eq!(early.read_now(&mut memory), 4);
        memory.write(ADDRESS + 0x400, &[0xFF; 256]); // freed, the field's now
        assert_eq!(early.words(ADDRESS + 0x400, 256), Some(&[2u32; 256][..]));
        assert_eq!(early.words(ADDRESS + 0x400, 16), None, "another length is another palette");
        early.forget_still();
        assert_eq!(early.words(ADDRESS + 0x400, 256), None);
    }

    #[test]
    fn a_frame_with_many_palettes_or_one_in_vram_reads_none_of_them() {
        let mut early = Box::new(EarlyPalettes::new());
        early.set_still_room(Box::leak(Box::new([0; STILL_WORDS])));
        let mut memory = TestMemory::default();
        let count = STILL_WORDS / 256 + 1;
        let many: Vec<FramePalette> = (0..count as u32).map(|i| FramePalette { word_count: 256, ..palette(ADDRESS + 0x400 * i) }).collect();
        early.note_frame(&many, &vec![1; count]);
        assert_eq!(early.read_now(&mut memory), 0);
        early.note_frame(&[palette(0x0417_4000)], &[1]);
        assert_eq!(early.read_now(&mut memory), 0);
    }
}
