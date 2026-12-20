//! A frame's draws handed to the display while the capture still records it
//! (Stage C of the latency plan): which of them are final, in the frame's
//! final order, and have everything they read in place.
//!
//! A recorded frame's draws come from two writers (`frame_builder`): the
//! capture thread writes the raw draws into lists of its own
//! (`DirectLists`), the recorder thread writes the rest into the frame, and
//! an order list says how the two alternate ("direct draws a..b", "fallback
//! segment s"). Only at the frame's end are they moved into one list. The
//! display could draw most of a frame before that end (MHF's quest: ~3/4 of
//! its draws are made before the previous frame's pass leaves the display
//! thread idle), if it knows which draws it may draw already:
//!
//! - **Final.** A draw of a list is final once a later draw was appended
//!   to that list, or once its stretch of the order is closed: only a list's
//!   newest draw is ever merged into (`frame::mergeable`, the builder's
//!   `join`; checked over two MHF quest dumps: no draw changed after a later
//!   one).
//! - **Its inputs there.** Every copy task (RAM and VRAM: vertices, palette
//!   words, texture samples) and every recorder job queued before it was
//!   final is done. The capture publishes **checkpoints** (what it had
//!   queued, the order list's length and its own draw count) every few
//!   draws; the display takes the newest checkpoint whose counts are done.
//! - **In order.** Every draw before it in the final order is final too: a
//!   fallback segment is complete once the capture moved on to direct draws
//!   after it (`close_segment`, the jobs queued then) and the recorder has
//!   recorded those jobs. Every later job starts a new segment (its start
//!   noted before any of its draws, `DrawStream::segment_begun`) or makes no
//!   draws (curve tiles), so the segment ends where the next one begins, or
//!   at the recorder's draw count while none has.
//!
//! The capture thread writes the board (`EarlyBoard`, producer side); the
//! display thread reads it through an `EarlyCursor`, which hands out runs of
//! ready draws in final order. The board's generation changes when the next
//! frame starts: a cursor of an older frame gets `Poll::Gone`. Nothing here
//! runs unless `ENABLED` (debug `stagec`) was on when the frame started.
//!
//! **A frame the recorder makes alone** (2D games: Final Fantasy) has no
//! direct draw, so no checkpoint and no ready draw before its end. Its
//! textures' descriptors are known all the same as the capture walks it:
//! after such a frame the capture notes how many the next one has so far
//! (`note_textures`), enough to decode new ones ahead (`listed_textures`).

use core::ops::Range;
use core::sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicU32, Ordering};

use crate::draw_stream::{DrawStream, MAX_SEGMENTS};
use crate::frame::{Draw, Frame, FrameVertex};

/// Whether the capture publishes its frames' progress for the display
/// (debug `stagec`; read at each frame's start). On by default: the
/// display draws frames early from it (the Vita's frame_loop/early.rs).
pub static ENABLED: AtomicBool = AtomicBool::new(true);

/// Checkpoints kept; the display looks back at most this far. With
/// `CHECKPOINT_DRAWS` 8: ~1000 draws, a whole MHF quest frame (~670): a
/// cursor that started late (the copier behind) still finds the oldest.
pub const CHECKPOINTS: usize = 128;

/// Order list entries and fallback segments the board follows (the
/// builder's can have more: past these the display waits for the frame's
/// end). Kept small for memory (the board, ~5.5 KiB, lives in the spare
/// end of the direct lists' block on the Vita): God of War's busiest frames
/// have ~60 segments.
pub const MAX_ORDER: usize = 256;
pub const MAX_BOARD_SEGMENTS: usize = 128;
const _: () = assert!(MAX_BOARD_SEGMENTS <= MAX_SEGMENTS);

/// A checkpoint is published after this many new direct draws at the
/// latest (and whenever a direct stretch begins).
pub const CHECKPOINT_DRAWS: u32 = 8;

/// An order entry's first word: a fallback segment's number with this bit
/// (else a direct stretch's first draw).
const FALLBACK: u32 = 1 << 31;

/// What the capture had done when it published a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Counts {
    /// Order list entries.
    pub order_len: u32,
    /// Draws in the capture's own list (`DirectLists`).
    pub direct_draws: u32,
    /// Jobs queued up to the newest palette job (its words are read by
    /// direct draws; jobs that make draws are waited for by the order, see
    /// `close_segment`), RAM and VRAM copy tasks pushed
    /// (`DrawStream::queued_counts`).
    pub jobs: u32,
    pub ram_tasks: u32,
    pub vram_tasks: u32,
}

/// One checkpoint slot: `seq` is the checkpoint's number + 1 while its
/// fields hold it, 0 while they are rewritten.
struct Slot {
    seq: AtomicU32,
    fields: [AtomicU32; 5],
}

impl Slot {
    const EMPTY: Slot = Slot { seq: AtomicU32::new(0), fields: [const { AtomicU32::new(0) }; 5] };
}

/// Where a frame's raw and cached draws read their vertices, and its draws
/// taking the index memo's corners in place their triangle lists: what the
/// frame's end writes into it (`Frame::raw_vertices`, `vertex_cache`,
/// `memo_indices`), known to the capture when the frame starts (the arenas
/// and the memo stay where they are).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameBases {
    pub raw_vertices: *const u8,
    pub raw_vertices_len: u32,
    pub vertex_cache: *const FrameVertex,
    pub vertex_cache_len: u32,
    pub memo_indices: *const u16,
    pub memo_indices_len: u32,
}

impl FrameBases {
    pub const NONE: FrameBases = FrameBases {
        raw_vertices: core::ptr::null(),
        raw_vertices_len: 0,
        vertex_cache: core::ptr::null(),
        vertex_cache_len: 0,
        memo_indices: core::ptr::null(),
        memo_indices_len: 0,
    };

    /// A finished frame's.
    pub fn of(frame: &Frame) -> FrameBases {
        FrameBases {
            raw_vertices: frame.raw_vertices,
            raw_vertices_len: frame.raw_vertices_len,
            vertex_cache: frame.vertex_cache,
            vertex_cache_len: frame.vertex_cache_len,
            memo_indices: frame.memo_indices,
            memo_indices_len: frame.memo_indices_len,
        }
    }
}

/// The frame being recorded, as far as the display may draw it (see the
/// module documentation). One per capture; a static on the Vita.
pub struct EarlyBoard {
    /// Odd while `begin` rewrites the board; counts up by 2 per frame.
    generation: AtomicU32,
    stream: AtomicPtr<DrawStream>,
    /// The capture's draws and indices (`DirectLists`).
    direct_draws: AtomicPtr<Draw>,
    direct_indices: AtomicPtr<u16>,
    /// The copy tasks pushed when the frame started (all done then).
    first_tasks: [AtomicU32; 2],
    /// The order list: a direct stretch's first draw and end (the end only
    /// meaningful once the entry is closed), or `FALLBACK | segment`.
    order_first: [AtomicU32; MAX_ORDER],
    order_end: [AtomicU32; MAX_ORDER],
    /// Per fallback segment: the jobs queued when it was closed.
    close_jobs: [AtomicU32; MAX_BOARD_SEGMENTS],
    slots: [Slot; CHECKPOINTS],
    /// Checkpoints published this frame.
    published: AtomicU32,
    /// The last frame had no checkpoint: this one's textures are noted, and
    /// how many it has so far (`note_textures`).
    lists_textures: AtomicBool,
    textures: AtomicU32,
    /// The frame slot the capture records into (`set_frame`; null: none),
    /// the number the frame will get at its end, and its vertex bases.
    frame: AtomicPtr<Frame>,
    frame_number: AtomicU32,
    raw_vertices: AtomicPtr<u8>,
    raw_vertices_len: AtomicU32,
    vertex_cache: AtomicPtr<FrameVertex>,
    vertex_cache_len: AtomicU32,
    memo_indices: AtomicPtr<u16>,
    memo_indices_len: AtomicU32,
}

// The board's fields are atomics; the pointers are only handed out.
unsafe impl Sync for EarlyBoard {}

impl EarlyBoard {
    pub const fn new() -> EarlyBoard {
        EarlyBoard {
            generation: AtomicU32::new(0),
            stream: AtomicPtr::new(core::ptr::null_mut()),
            direct_draws: AtomicPtr::new(core::ptr::null_mut()),
            direct_indices: AtomicPtr::new(core::ptr::null_mut()),
            first_tasks: [const { AtomicU32::new(0) }; 2],
            order_first: [const { AtomicU32::new(0) }; MAX_ORDER],
            order_end: [const { AtomicU32::new(0) }; MAX_ORDER],
            close_jobs: [const { AtomicU32::new(0) }; MAX_BOARD_SEGMENTS],
            slots: [const { Slot::EMPTY }; CHECKPOINTS],
            published: AtomicU32::new(0),
            lists_textures: AtomicBool::new(false),
            textures: AtomicU32::new(0),
            frame: AtomicPtr::new(core::ptr::null_mut()),
            frame_number: AtomicU32::new(0),
            raw_vertices: AtomicPtr::new(core::ptr::null_mut()),
            raw_vertices_len: AtomicU32::new(0),
            vertex_cache: AtomicPtr::new(core::ptr::null_mut()),
            vertex_cache_len: AtomicU32::new(0),
            memo_indices: AtomicPtr::new(core::ptr::null_mut()),
            memo_indices_len: AtomicU32::new(0),
        }
    }

    // ---- The capture thread's side.

    /// A frame starts (the recorder idle, every copy task done): the board
    /// forgets the last one. `draws` / `indices`: the capture's own lists.
    pub fn begin(&self, stream: &DrawStream, draws: *const Draw, indices: *const u16) {
        let generation = self.generation.load(Ordering::Relaxed);
        // Odd first: a reader in the middle of the old frame sees it change.
        self.generation.store(generation | 1, Ordering::Relaxed);
        fence(Ordering::Release);
        self.lists_textures.store(generation != 0 && self.published.load(Ordering::Relaxed) == 0, Ordering::Relaxed);
        self.textures.store(0, Ordering::Relaxed);
        self.published.store(0, Ordering::Relaxed);
        self.stream.store(stream as *const DrawStream as *mut DrawStream, Ordering::Relaxed);
        self.direct_draws.store(draws as *mut Draw, Ordering::Relaxed);
        self.direct_indices.store(indices as *mut u16, Ordering::Relaxed);
        let (_, _, ram, vram) = stream.queued_counts();
        self.first_tasks[0].store(ram, Ordering::Relaxed);
        self.first_tasks[1].store(vram, Ordering::Relaxed);
        // Named again by `set_frame` (none if the frame isn't recorded).
        self.frame.store(core::ptr::null_mut(), Ordering::Relaxed);
        self.generation.store((generation | 1).wrapping_add(1), Ordering::Release);
    }

    /// The frame's end begins (before `frame_builder::finish_frame` moves the
    /// recorder's draws up for the direct ones and `resolve_palette_hashes`
    /// turns palette indices into hashes, both in place): the board's
    /// generation goes odd until the next `begin`, so cursors of this frame
    /// get `Gone` and a reader validating its copies (`EarlyCursor::still_open`)
    /// drops what it read from then on.
    pub fn close(&self) {
        let generation = self.generation.load(Ordering::Relaxed);
        self.generation.store(generation | 1, Ordering::Relaxed);
        // The frame's data is rewritten only after the odd generation.
        fence(Ordering::Release);
    }

    /// After `begin`, before the frame's first checkpoint (which publishes
    /// it): the frame slot the capture records the frame into (null: it
    /// isn't recorded), the `Frame::frame_number` it will get when finished,
    /// and its vertex bases.
    pub fn set_frame(&self, frame: *mut Frame, frame_number: u32, bases: FrameBases) {
        self.frame.store(frame, Ordering::Relaxed);
        self.frame_number.store(frame_number, Ordering::Relaxed);
        self.raw_vertices.store(bases.raw_vertices as *mut u8, Ordering::Relaxed);
        self.raw_vertices_len.store(bases.raw_vertices_len, Ordering::Relaxed);
        self.vertex_cache.store(bases.vertex_cache as *mut FrameVertex, Ordering::Relaxed);
        self.vertex_cache_len.store(bases.vertex_cache_len, Ordering::Relaxed);
        self.memo_indices.store(bases.memo_indices as *mut u16, Ordering::Relaxed);
        self.memo_indices_len.store(bases.memo_indices_len, Ordering::Relaxed);
        // Seen with the frame's first checkpoint (release there).
    }

    /// Order entry `index` is a direct stretch from draw `first` (its end
    /// noted at `close_direct`).
    pub fn set_direct(&self, index: usize, first: u32) {
        if index < MAX_ORDER {
            self.order_first[index].store(first, Ordering::Relaxed);
            self.order_end[index].store(first, Ordering::Relaxed);
        }
    }

    /// Order entry `index`, a direct stretch, ends at draw `end`.
    pub fn close_direct(&self, index: usize, end: u32) {
        if index < MAX_ORDER {
            self.order_end[index].store(end, Ordering::Relaxed);
        }
    }

    /// Order entry `index` is fallback segment `segment`.
    pub fn set_fallback(&self, index: usize, segment: u32) {
        if index < MAX_ORDER {
            self.order_first[index].store(FALLBACK | segment, Ordering::Relaxed);
        }
    }

    /// Fallback segment `segment` is closed: `jobs` were queued then.
    pub fn close_segment(&self, segment: u32, jobs: u32) {
        if let Some(close) = self.close_jobs.get(segment as usize) {
            close.store(jobs, Ordering::Relaxed);
        }
    }

    /// Publishes a checkpoint (release: everything written to the board and
    /// the lists before it is seen by a reader that sees it).
    pub fn checkpoint(&self, counts: Counts) {
        let number = self.published.load(Ordering::Relaxed);
        let slot = &self.slots[number as usize % CHECKPOINTS];
        slot.seq.store(0, Ordering::Relaxed);
        fence(Ordering::Release);
        let fields = [counts.order_len, counts.direct_draws, counts.jobs, counts.ram_tasks, counts.vram_tasks];
        for (field, value) in slot.fields.iter().zip(fields) {
            field.store(value, Ordering::Relaxed);
        }
        slot.seq.store(number.wrapping_add(1), Ordering::Release);
        self.published.store(number.wrapping_add(1), Ordering::Release);
        crate::debug_hooks::call(crate::debug_hooks::Point::EarlyCheckpoint, self.generation.load(Ordering::Relaxed), number.wrapping_add(1));
    }

    /// The frame has `count` textures so far, their descriptors and mip
    /// levels written (release: seen by a reader that sees the count). Only
    /// after a frame without checkpoints: the others' textures come with
    /// their ready draws, and their palettes.
    pub fn note_textures(&self, count: u32) {
        if self.lists_textures.load(Ordering::Relaxed) && self.textures.load(Ordering::Relaxed) != count {
            self.textures.store(count, Ordering::Release);
        }
    }

    // ---- Readers.

    /// The capture's own draws (`DirectLists`): draw `k` of a run
    /// `EarlyRun::Direct` is at `direct_draws().add(k)`. Null before the
    /// first frame.
    pub fn direct_draws(&self) -> *const Draw {
        self.direct_draws.load(Ordering::Relaxed)
    }

    /// The capture's own indices: a direct draw's `first_index` counts from
    /// here (the frame's end moves them behind the recorder's).
    pub fn direct_indices(&self) -> *const u16 {
        self.direct_indices.load(Ordering::Relaxed)
    }

    /// What `set_frame` noted: the frame slot (null: none), its number to
    /// be, its vertex bases. Valid for a cursor that got a run of this
    /// frame (the checkpoint it read published them) while `current`.
    pub fn frame(&self) -> (*const Frame, u32, FrameBases) {
        (
            self.frame.load(Ordering::Relaxed),
            self.frame_number.load(Ordering::Relaxed),
            FrameBases {
                raw_vertices: self.raw_vertices.load(Ordering::Relaxed),
                raw_vertices_len: self.raw_vertices_len.load(Ordering::Relaxed),
                vertex_cache: self.vertex_cache.load(Ordering::Relaxed),
                vertex_cache_len: self.vertex_cache_len.load(Ordering::Relaxed),
                memo_indices: self.memo_indices.load(Ordering::Relaxed),
                memo_indices_len: self.memo_indices_len.load(Ordering::Relaxed),
            },
        )
    }

    /// The stream the frame is recorded with (null before the first frame).
    pub fn stream(&self) -> *const DrawStream {
        self.stream.load(Ordering::Relaxed)
    }

    /// Checkpoint `number` (0-based), if its slot still holds it.
    fn read_checkpoint(&self, number: u32) -> Option<Counts> {
        let slot = &self.slots[number as usize % CHECKPOINTS];
        let want = number.wrapping_add(1);
        if slot.seq.load(Ordering::Acquire) != want {
            return None;
        }
        let f: [u32; 5] = core::array::from_fn(|k| slot.fields[k].load(Ordering::Relaxed));
        fence(Ordering::Acquire);
        (slot.seq.load(Ordering::Relaxed) == want).then_some(Counts {
            order_len: f[0],
            direct_draws: f[1],
            jobs: f[2],
            ram_tasks: f[3],
            vram_tasks: f[4],
        })
    }
}

impl Default for EarlyBoard {
    fn default() -> Self {
        EarlyBoard::new()
    }
}

/// Draws ready to be drawn, in the frame's final order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum EarlyRun {
    /// Draws of the capture's own list (`EarlyBoard::direct_draws`).
    Direct(Range<u32>),
    /// Draws of the frame being recorded (`Frame::draws`, the recorder's).
    Recorded(Range<u32>),
}

impl EarlyRun {
    pub fn len(&self) -> u32 {
        match self {
            EarlyRun::Direct(range) | EarlyRun::Recorded(range) => range.end - range.start,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// What `EarlyCursor::poll` found.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Poll {
    /// The next draws in final order, ready.
    Run(EarlyRun),
    /// Nothing ready yet, and why.
    Wait(Stall),
    /// The board moved on to another frame (or is being rewritten).
    Gone,
}

/// Why no draw is ready (`Poll::Wait`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stall {
    /// No checkpoint published yet.
    NoCheckpoint,
    /// No checkpoint whose copies and jobs are all done.
    Inputs,
    /// Past the last order entry of the newest ready checkpoint.
    OrderEnd,
    /// The next draw is the newest of an open direct stretch.
    Newest,
    /// The next draws are a fallback segment not closed yet.
    SegmentOpen,
    /// ... closed, but its jobs not all recorded yet.
    SegmentJobs,
    /// ... recorded, but its start not noted.
    SegmentStart,
}

impl Stall {
    pub const COUNT: usize = 7;
}

/// The display's way through one recorded frame (see the module
/// documentation).
#[derive(Clone, Debug)]
pub struct EarlyCursor {
    generation: u32,
    /// The first RAM / VRAM copy task not known to be copied.
    tasks_done: (u32, u32),
    /// The order entry at hand and the next draw in it (`None`: its first).
    entry: u32,
    next: Option<u32>,
    /// Draws handed out so far: the next run starts at this draw of the
    /// final frame.
    pub drawn: u32,
}

/// Wrapping "a is at or past b" for counters that count up for ever.
fn reached(a: u32, b: u32) -> bool {
    a.wrapping_sub(b) as i32 >= 0
}

impl EarlyCursor {
    /// A cursor at the start of the frame the board holds now; `None` while
    /// it is being rewritten or before the first frame.
    pub fn start(board: &EarlyBoard) -> Option<EarlyCursor> {
        let generation = board.generation.load(Ordering::Acquire);
        if generation & 1 != 0 || generation == 0 || board.stream().is_null() {
            return None;
        }
        let tasks_done = (board.first_tasks[0].load(Ordering::Relaxed), board.first_tasks[1].load(Ordering::Relaxed));
        let cursor = EarlyCursor { generation, tasks_done, entry: 0, next: None, drawn: 0 };
        (board.generation.load(Ordering::Acquire) == generation).then_some(cursor)
    }

    /// RAM and VRAM copy tasks of the newest checkpoint not known to be done
    /// (as of the last `poll`).
    pub fn lag(&self, board: &EarlyBoard) -> (u32, u32) {
        let newest = board.published.load(Ordering::Acquire).checked_sub(1).and_then(|last| board.read_checkpoint(last));
        newest.map_or((0, 0), |c| (c.ram_tasks.wrapping_sub(self.tasks_done.0), c.vram_tasks.wrapping_sub(self.tasks_done.1)))
    }

    /// After reading frame data the capture's frame end rewrites in place
    /// (a recorded draw, a texture descriptor's palette hash): true if
    /// those reads came before the end began (`EarlyBoard::close`), so
    /// they hold this frame's final values. False: drop them, the rest of
    /// the frame is drawn at its publish.
    pub fn still_open(&self, board: &EarlyBoard) -> bool {
        // The reads above happen before the generation is read again.
        fence(Ordering::Acquire);
        board.generation.load(Ordering::Relaxed) == self.generation
    }

    /// Whether the board still holds this cursor's frame.
    pub fn current(&self, board: &EarlyBoard) -> bool {
        board.generation.load(Ordering::Acquire) == self.generation
    }

    /// How many textures of the cursor's frame (`EarlyBoard::frame`) may be
    /// read: their descriptors (the palette hash still the palette's index)
    /// and mip levels, not their palettes' words. 0 for a frame that doesn't
    /// list them (`EarlyBoard::note_textures`). What was read is this
    /// frame's only if `still_open` says so afterwards.
    pub fn listed_textures(&self, board: &EarlyBoard) -> u32 {
        let count = board.textures.load(Ordering::Acquire);
        if self.current(board) { count } else { 0 }
    }

    /// The next ready draws in final order (moving on past them), `Wait`
    /// if none are ready yet, `Gone` if the board holds another frame now.
    pub fn poll(&mut self, board: &EarlyBoard) -> Poll {
        if !self.current(board) {
            return Poll::Gone;
        }
        // Safe: set by `begin` to the capture's stream, which lives as long
        // as the capture; checked non-null by `start`.
        let stream = unsafe { &*board.stream() };
        let published = board.published.load(Ordering::Acquire);
        let Some(newest) = published.checked_sub(1).and_then(|last| board.read_checkpoint(last)) else {
            return if self.current(board) { Poll::Wait(Stall::NoCheckpoint) } else { Poll::Gone };
        };
        self.tasks_done = stream.tasks_done_through(self.tasks_done, (newest.ram_tasks, newest.vram_tasks));
        let recorded = stream.recorded_jobs();
        let done = |c: &Counts| {
            reached(self.tasks_done.0, c.ram_tasks) && reached(self.tasks_done.1, c.vram_tasks) && reached(recorded, c.jobs)
        };
        // The newest checkpoint whose queued work is done.
        let oldest = published.saturating_sub(CHECKPOINTS as u32);
        let ready = (oldest..published).rev().filter_map(|number| board.read_checkpoint(number)).find(done);
        let Some(ready) = ready else {
            return if self.current(board) { Poll::Wait(Stall::Inputs) } else { Poll::Gone };
        };
        let run = self.next_run(board, stream, &ready, recorded);
        // The board's entries were read after the generation check above:
        // only trusted if it still holds the same frame.
        if !self.current(board) {
            return Poll::Gone;
        }
        match run {
            Ok(run) => {
                self.drawn += run.len();
                Poll::Run(run)
            }
            Err(stall) => Poll::Wait(stall),
        }
    }

    /// The next ready run under checkpoint `ready`, moving on past it.
    fn next_run(&mut self, board: &EarlyBoard, stream: &DrawStream, ready: &Counts, recorded: u32) -> Result<EarlyRun, Stall> {
        loop {
            let entry = self.entry as usize;
            if self.entry >= ready.order_len || entry >= MAX_ORDER {
                return Err(Stall::OrderEnd);
            }
            let closed = self.entry + 1 < ready.order_len;
            let first = board.order_first[entry].load(Ordering::Relaxed);
            if first & FALLBACK == 0 {
                // A direct stretch: closed, up to its end; open, every draw
                // but the newest (it may still be merged into).
                let end = if closed { board.order_end[entry].load(Ordering::Relaxed) } else { ready.direct_draws.saturating_sub(1).max(first) };
                let start = self.next.unwrap_or(first);
                if start < end {
                    self.next = Some(end);
                    return Ok(EarlyRun::Direct(start..end));
                }
                if !closed {
                    return Err(Stall::Newest);
                }
            } else {
                // A fallback segment: only once closed and its jobs recorded.
                let segment = (first & !FALLBACK) as usize;
                let closes = board.close_jobs.get(segment).map(|close| close.load(Ordering::Relaxed));
                if !closed {
                    return Err(Stall::SegmentOpen);
                }
                if !closes.is_some_and(|close| reached(recorded, close)) {
                    return Err(Stall::SegmentJobs);
                }
                let begin = stream.segment_begun(segment).ok_or(Stall::SegmentStart)?;
                // The recorder's count first, then whether the next segment
                // has begun (if not, no draw of it is in that count).
                let draws = stream.recorder_draws();
                let end = stream.segment_begun(segment + 1).unwrap_or(draws);
                let start = self.next.unwrap_or(begin);
                if start < end {
                    self.next = Some(end);
                    return Ok(EarlyRun::Recorded(start..end));
                }
            }
            self.entry += 1;
            self.next = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A board on the heap (it is ~25 KiB) for a stream whose recorder and
    /// copier are idle (every job recorded, no task pushed).
    fn board_for(stream: &DrawStream) -> Box<EarlyBoard> {
        let board = Box::new(EarlyBoard::new());
        board.begin(stream, core::ptr::null(), core::ptr::null());
        board
    }

    fn counts(order_len: u32, direct_draws: u32) -> Counts {
        Counts { order_len, direct_draws, ..Counts::default() }
    }

    fn runs(cursor: &mut EarlyCursor, board: &EarlyBoard) -> Vec<EarlyRun> {
        let mut out = Vec::new();
        while let Poll::Run(run) = cursor.poll(board) {
            out.push(run);
        }
        out
    }

    #[test]
    fn an_open_stretch_hands_out_every_draw_but_the_newest() {
        let stream = Box::new(DrawStream::new());
        let board = board_for(&stream);
        let mut cursor = EarlyCursor::start(&board).expect("a frame");
        assert_eq!(cursor.poll(&board), Poll::Wait(Stall::NoCheckpoint), "no checkpoint yet");
        board.set_direct(0, 0);
        board.checkpoint(counts(1, 1));
        assert_eq!(cursor.poll(&board), Poll::Wait(Stall::Newest), "the only draw may still be merged into");
        board.checkpoint(counts(1, 5));
        assert_eq!(runs(&mut cursor, &board), vec![EarlyRun::Direct(0..4)]);
        board.checkpoint(counts(1, 9));
        assert_eq!(runs(&mut cursor, &board), vec![EarlyRun::Direct(4..8)]);
        assert_eq!(cursor.drawn, 8);
    }

    #[test]
    fn a_fallback_segment_waits_until_closed_and_its_jobs_are_recorded() {
        let stream = Box::new(DrawStream::new());
        let board = board_for(&stream);
        let mut cursor = EarlyCursor::start(&board).unwrap();
        // Direct 0..3, then segment 0 (open).
        board.set_direct(0, 0);
        board.close_direct(0, 3);
        board.set_fallback(1, 0);
        board.checkpoint(counts(2, 3));
        assert_eq!(runs(&mut cursor, &board), vec![EarlyRun::Direct(0..3)], "a closed stretch to its end");
        // Closed by a new direct stretch, but its segment never began: wait.
        board.close_segment(0, 0);
        board.set_direct(2, 3);
        board.checkpoint(counts(3, 4));
        assert_eq!(cursor.poll(&board), Poll::Wait(Stall::SegmentStart), "segment 0's start not noted yet");
    }

    #[test]
    fn a_checkpoint_whose_copies_are_not_done_is_not_used() {
        let stream = Box::new(DrawStream::new());
        let board = board_for(&stream);
        let mut cursor = EarlyCursor::start(&board).unwrap();
        board.set_direct(0, 0);
        board.checkpoint(counts(1, 3));
        // A RAM task the copier hasn't done (never pushed: never done).
        board.checkpoint(Counts { order_len: 1, direct_draws: 7, ram_tasks: 1, ..Counts::default() });
        assert_eq!(runs(&mut cursor, &board), vec![EarlyRun::Direct(0..2)], "only the older checkpoint's draws");
    }

    #[test]
    fn a_new_frame_makes_the_cursor_gone() {
        let stream = Box::new(DrawStream::new());
        let board = board_for(&stream);
        let mut cursor = EarlyCursor::start(&board).unwrap();
        board.begin(&stream, core::ptr::null(), core::ptr::null());
        assert_eq!(cursor.poll(&board), Poll::Gone);
        assert!(EarlyCursor::start(&board).is_some(), "the new frame can be followed");
    }

    /// Final Fantasy: every draw is the recorder's, so no draw is ready before
    /// the frame's end (`prefetch_decodes` stood at 0 through four battles).
    /// Its textures are listed instead, from the second such frame on.
    #[test]
    fn a_frame_without_checkpoints_lists_its_textures() {
        let stream = Box::new(DrawStream::new());
        let board = board_for(&stream);
        board.note_textures(3);
        let cursor = EarlyCursor::start(&board).unwrap();
        assert_eq!(cursor.listed_textures(&board), 0, "nothing known about the game yet");
        board.begin(&stream, core::ptr::null(), core::ptr::null());
        assert_eq!(cursor.listed_textures(&board), 0, "another frame's");
        let mut cursor = EarlyCursor::start(&board).unwrap();
        assert_eq!(cursor.listed_textures(&board), 0);
        for count in [1, 1, 2, 15] {
            board.note_textures(count);
            assert_eq!(cursor.poll(&board), Poll::Wait(Stall::NoCheckpoint), "no draw is ready");
            assert_eq!(cursor.listed_textures(&board), count);
        }
        assert!(cursor.still_open(&board));
        board.close();
        assert_eq!(cursor.listed_textures(&board), 0, "its end rewrites the descriptors");
        assert!(!cursor.still_open(&board));
        // A frame with checkpoints: the next one's textures come with its draws.
        board.begin(&stream, core::ptr::null(), core::ptr::null());
        board.set_direct(0, 0);
        board.checkpoint(counts(1, 1));
        board.begin(&stream, core::ptr::null(), core::ptr::null());
        board.note_textures(4);
        assert_eq!(EarlyCursor::start(&board).unwrap().listed_textures(&board), 0);
    }

    #[test]
    fn counters_compare_across_the_wrap() {
        assert!(reached(5, 5));
        assert!(reached(2, u32::MAX - 1));
        assert!(!reached(u32::MAX - 1, 2));
    }
}
