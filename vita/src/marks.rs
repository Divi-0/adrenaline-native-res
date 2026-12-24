//! A pass tested against a stencil mark, drawn only in the tiles that can hold
//! the mark (core `marked_tiles`; display thread only).
//!
//! What the two targets of the screen can hold is followed over the frames
//! (`Tracker`). A mark of an earlier frame counts until the GPU itself found
//! none left: the tiles only old marks can be in are drawn with GXM's
//! visibility test, which counts the fragments that passed, in parts (core
//! `parts`); a part's count of zero, read once the GPU has finished that
//! frame, clears its tiles. (God of War's sky
//! and world paint over the old ones, so the count was zero wherever it was
//! read in its shore fight; that can't be told from their vertices for less
//! than this costs.)

use core::ptr::null_mut;
use core::sync::atomic::{AtomicU32, Ordering};

use nativeres_core::frame::{Draw, Frame};
use nativeres_core::lit_tiles::Tiles;
use nativeres_core::marked_tiles::{asks_for, covered_box, parts, wanted_in, Marks, PARTS};

use crate::render_stats::stats;
use crate::targets::{Target, TARGET_COUNT};
use crate::{draw, frame_pool, gpu_memory, gxm, sys};

/// Debug `marktiles` (1, the default): such a pass in those tiles. 0: whole.
/// 2: in those tiles, and then in all the others under a counter of their own
/// (render_stats `mark_missed`): the picture of 0, and any fragment counted is
/// one that 1 leaves out.
pub static MARK_TILES: AtomicU32 = AtomicU32::new(1);
const CHECKED: u32 = 2;

/// The GPU's counters for each of its four cores: for each target one a part
/// of the old marks' tiles, then one for the check.
const CORES: usize = 4;
const STRIDE: usize = 256;
const COUNTERS: usize = PARTS + 1;
const _: () = assert!(4 * COUNTERS * TARGET_COUNT <= STRIDE);
const BUFFER_BYTES: u32 = sys::pages(CORES * STRIDE);
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_fixed_mark_counts: u32 = BUFFER_BYTES;

/// What one target can hold.
#[derive(Clone, Copy)]
struct Held {
    /// The target was left in the scene of this `Target::generation`.
    generation: u32,
    /// Where marks can be.
    tiles: Tiles,
    /// The count still to be read.
    asked: Option<Asked>,
    /// Where draws can have marked since it was asked for, its frame's too.
    since: Tiles,
    /// The frame whose check (`CHECKED`) is still to be read.
    checked: Option<u32>,
}

/// The old marks' tiles the GPU counts in, by their `parts`.
#[derive(Clone, Copy)]
struct Asked {
    frame: u32,
    tiles: Tiles,
}

impl Held {
    /// Anything can be marked. (A count still to come tells nothing new.)
    fn forget(&mut self) {
        (self.tiles, self.since) = (Tiles::ALL, Tiles::ALL);
    }
}

pub struct Tracker {
    /// The bit followed (`marked_tiles::wanted_bit`); 0: no game's test yet.
    bit: u8,
    /// The frame being drawn is followed, into target `target`.
    active: bool,
    target: usize,
    held: [Held; TARGET_COUNT],
    /// The tiles this frame's draws marked so far.
    fresh: Marks,
    counts: *mut u32,
    tried: bool,
}

/// How a marked pass is drawn: in `fresh` as it is, in `old` counted.
#[derive(Clone, Copy, Default)]
pub struct Pass {
    pub fresh: Tiles,
    pub old: Tiles,
    /// Those of `old` it covers whole: a count of zero clears them.
    pub covered: Tiles,
    /// The first of the target's counters, one a part of `covered`; None: not counted.
    pub counter: Option<u32>,
    /// The check's counter, for the tiles that are neither; None: not drawn there.
    pub check: Option<u32>,
}

impl Tracker {
    pub const NEW: Tracker = Tracker {
        bit: 0,
        active: false,
        target: 0,
        held: [Held { generation: 0, tiles: Tiles::ALL, asked: None, since: Tiles::ALL, checked: None }; TARGET_COUNT],
        fresh: Marks { bit: 0, tiles: Tiles::NONE },
        counts: null_mut(),
        tried: false,
    };

    /// Before `frame`'s first scene: its screen is `target`, number `index`.
    /// `kept`: the alpha is written only where a draw writes the stencil.
    pub fn begin(&mut self, frame: &Frame, target: &Target, index: usize, kept: bool, on: bool) {
        self.active = false;
        if let Some(bit) = wanted_in(frame).filter(|bit| *bit != self.bit) {
            self.bit = bit;
            self.held = Self::NEW.held;
        }
        if self.bit == 0 || !kept || !on || index >= TARGET_COUNT {
            return;
        }
        let held = &mut self.held[index];
        if held.generation != target.generation || target.needs_clear {
            held.forget();
        }
        let finished = |asked: u32| frame_pool::newest_finished_frame().is_some_and(|done| done.wrapping_sub(asked) as i32 >= 0);
        if held.checked.is_some_and(finished) {
            held.checked = None;
            stats().mark_missed += self.count_of(COUNTERS * index + PARTS);
            stats().mark_checks += 1;
        }
        if let Some(asked) = self.held[index].asked.filter(|asked| finished(asked.frame)) {
            let mut clear = Tiles::NONE;
            for (k, part) in parts(&asked.tiles).iter().enumerate() {
                let count = self.count_of(COUNTERS * index + k);
                if count == 0 {
                    clear.add(part);
                }
                stats().mark_left += count;
            }
            let held = &mut self.held[index];
            held.asked = None;
            held.tiles = held.tiles.without(&clear);
            held.tiles.add(&held.since);
            stats().mark_reads += 1;
        }
        self.fresh = Marks { bit: self.bit, tiles: Tiles::NONE };
        self.target = index;
        self.active = true;
    }

    /// The fragments the GPU counted in counter `index`, which is cleared.
    fn count_of(&mut self, index: usize) -> u32 {
        // Safe: inside the counters' block; the GPU is done with them.
        (0..CORES).fold(0u32, |sum, core| unsafe {
            let at = self.counts.add(core * STRIDE / 4 + index);
            let count = at.read_volatile();
            at.write_volatile(0);
            sum.saturating_add(count)
        })
    }

    /// Whether this frame's marks are followed: else `pass` and `note` have
    /// nothing to do.
    #[inline(always)]
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// `draw` was drawn into the screen.
    pub fn note(&mut self, frame: &Frame, draw: &Draw) {
        if self.active {
            self.fresh.note(frame, draw, || draw::in_place(frame, draw));
        }
    }

    /// Whether `draw` is a pass tested against the mark.
    pub fn is_pass(&self, frame: &Frame, draw: &Draw) -> bool {
        self.active && asks_for(frame, draw, self.bit)
    }

    /// The tiles `draw`, about to be drawn into the screen, can show in, if it
    /// is a pass tested against the mark.
    pub fn pass(&mut self, frame: &Frame, draw: &Draw) -> Option<Pass> {
        if !self.is_pass(frame, draw) {
            return None;
        }
        let held = &self.held[self.target];
        let (fresh, old) = (self.fresh.tiles, held.tiles.without(&self.fresh.tiles));
        // The tiles whose every pixel the pass draws.
        let mut covered = Tiles::NONE;
        if let Some(area) = covered_box(frame, draw).filter(|_| old != Tiles::NONE) {
            covered.add_inside(area);
        }
        let covered = old.without(&covered.others());
        let counter = (covered != Tiles::NONE && held.asked.is_none() && !self.counts.is_null()).then_some((COUNTERS * self.target) as u32);
        // Nothing known and nothing to learn (other games' tests of a mark):
        // whole, in one draw.
        let mut either = fresh;
        either.add(&old);
        let checks = MARK_TILES.load(Ordering::Relaxed) == CHECKED && held.checked.is_none() && !self.counts.is_null();
        let check = checks.then_some((COUNTERS * self.target + PARTS) as u32);
        (counter.is_some() || either != Tiles::ALL).then_some(Pass { fresh, old, covered, counter, check })
    }

    /// `pass` was drawn, by tile, in display frame `render_count`.
    pub fn drawn(&mut self, pass: &Pass, render_count: u32) {
        let held = &mut self.held[self.target];
        if pass.counter.is_some() {
            held.asked = Some(Asked { frame: render_count, tiles: pass.covered });
            held.since = Tiles::NONE; // `end` adds this frame's
        }
        if pass.check.is_some() {
            held.checked = Some(render_count);
        }
        stats().mark_passes += 1;
        stats().mark_tiles += pass.fresh.count();
        stats().mark_old_tiles += pass.old.count();
    }

    /// After the frame's last scene into `target`.
    pub fn end(&mut self, target: &Target, drawn: bool) {
        if !core::mem::take(&mut self.active) {
            return;
        }
        let held = &mut self.held[self.target];
        held.tiles.add(&self.fresh.tiles);
        held.since.add(&self.fresh.tiles);
        held.generation = if drawn { target.generation } else { 0 };
    }

    /// Outside any scene, once a game with such a pass runs: the counters.
    pub fn ready(&mut self) {
        if self.tried || self.bit == 0 {
            return;
        }
        self.tried = true;
        let Some(block) = gpu_memory::for_gpu(b"NativeResMarkCounts\0", BUFFER_BYTES) else {
            return;
        };
        let counts = block.base as *mut u32;
        // Safe: a block of ours, mapped for the GPU, for the whole session.
        unsafe {
            (0..CORES * STRIDE / 4).for_each(|word| counts.add(word).write_volatile(0));
            if gxm::sceGxmSetVisibilityBuffer(gxm::context(), counts as *mut _, STRIDE as u32) >= 0 {
                self.counts = counts;
            }
        }
    }
}
