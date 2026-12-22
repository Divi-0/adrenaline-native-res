//! The frame pool's bookkeeping: a ring of GPU-readable memory for what a
//! frame's draws build (indices, converted vertices), handed out again only
//! after the GPU has finished with it.
//!
//! Why: these bytes used to come from vita2d's pool, which the display loop
//! resets every pass while the GPU may still be drawing earlier passes'
//! scenes (our scene takes ~30 ms of GPU time against a 16.7 ms loop).
//! Overwritten indices make the GPU read outside mapped memory, which the
//! driver reports as "GPU Driver detects GPU Crash" (the crashes of
//! 2026-11-09/10).
//!
//! How: everything allocated between two scene ends is a *segment*. The
//! scene's end has the GPU write the segment's number into a notification
//! word once its fragments are done; a segment's bytes return to the ring
//! only after that. This file holds the ring arithmetic, with no memory and
//! no GPU of its own, so it is tested on the PC; the Vita side
//! (renderer/vita/src/frame_pool.rs) owns the memory block, reads the
//! notification word and does the waiting.

/// Segments closed but not yet seen finished; the GPU is at most a few
/// scenes behind.
pub const MAX_SEGMENTS: usize = 16;

/// Everything allocated between two scene ends.
#[derive(Clone, Copy)]
struct Segment {
    /// Its number, the value the GPU writes when it has finished with it.
    id: u32,
    /// The ring's head when the segment was closed.
    end: u32,
}

/// What one try to allocate gave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Allocation {
    /// The bytes start at this offset of the ring's memory.
    At(u32),
    /// No room until the GPU has finished this segment: wait for it, then
    /// try again.
    WaitFor(u32),
    /// The open segment alone fills the ring: this frame needs more than the
    /// ring holds.
    TooBig,
}

/// True once the GPU has finished segment `id`, `done` being the newest
/// number it has written. Segment numbers wrap around.
pub fn segment_done(done: u32, id: u32) -> bool {
    done.wrapping_sub(id) as i32 >= 0
}

pub struct FramePool {
    /// The ring's size.
    bytes: u32,
    /// The bytes in use (segments the GPU may still read, and the open one)
    /// run from `tail` to `head` around the ring. One byte always stays free
    /// between head and tail, so head == tail means nothing is in use.
    head: u32,
    tail: u32,
    /// The number of the segment being filled.
    open_id: u32,
    /// Closed segments not yet seen finished, oldest first.
    segments: [Segment; MAX_SEGMENTS],
    segment_count: usize,
}

impl FramePool {
    pub const fn new(bytes: u32) -> Self {
        FramePool { bytes, head: 0, tail: 0, open_id: 1, segments: [Segment { id: 0, end: 0 }; MAX_SEGMENTS], segment_count: 0 }
    }

    /// The number of the segment being filled.
    pub fn open_segment(&self) -> u32 {
        self.open_id
    }

    /// The oldest closed segment the GPU hasn't been seen to finish.
    pub fn oldest_segment(&self) -> Option<u32> {
        (self.segment_count > 0).then(|| self.segments[0].id)
    }

    /// True if no further segment can be closed before one is released.
    pub fn segments_full(&self) -> bool {
        self.segment_count == MAX_SEGMENTS
    }

    /// Gives the segments the GPU has finished (`done`: the newest number it
    /// wrote) back to the ring.
    pub fn release(&mut self, done: u32) {
        let mut released = 0;
        while released < self.segment_count && segment_done(done, self.segments[released].id) {
            self.tail = self.segments[released].end;
            released += 1;
        }
        if released > 0 {
            self.segments.copy_within(released..self.segment_count, 0);
            self.segment_count -= released;
        }
        if self.tail == self.head {
            // Empty: start over, the most room in one piece.
            self.tail = 0;
            self.head = 0;
        }
    }

    /// Where `size` bytes aligned to `align` (a power of two) fit into the
    /// free part of the ring: [head, end) and [0, tail) when head >= tail,
    /// else [head, tail). Not fitting at the end, they go to the start; the
    /// end's rest then waits until the tail has passed it.
    fn fit(&self, size: u32, align: u32) -> Option<u32> {
        let at = (self.head + align - 1) & !(align - 1);
        if self.head >= self.tail {
            // Up to the end, unless that makes head wrap onto a tail at 0.
            if at + size < self.bytes || (at + size == self.bytes && self.tail > 0) {
                return Some(at);
            }
            return (size < self.tail).then_some(0);
        }
        (at + size < self.tail).then_some(at)
    }

    /// One try to take `size` bytes aligned to `align` (a power of two) for
    /// the open segment, after releasing what `done` allows.
    pub fn allocate(&mut self, size: u32, align: u32, done: u32) -> Allocation {
        if size >= self.bytes {
            return Allocation::TooBig;
        }
        let size = size.max(1);
        self.release(done);
        if let Some(at) = self.fit(size, align) {
            self.head = at + size;
            return Allocation::At(at);
        }
        match self.oldest_segment() {
            Some(id) => Allocation::WaitFor(id),
            None => Allocation::TooBig,
        }
    }

    /// At a scene's end: closes the segment of everything allocated since
    /// the last call and returns its number, the value the GPU is to write
    /// when it has finished the scene. Call `release` first while
    /// `segments_full`; if the table is full all the same, the newest closed
    /// segment is kept until this one is done (its bytes are released later
    /// than needed, never earlier).
    pub fn close_segment(&mut self) -> u32 {
        let id = self.open_id;
        let segment = Segment { id, end: self.head };
        if self.segment_count == MAX_SEGMENTS {
            self.segments[MAX_SEGMENTS - 1] = segment;
        } else {
            self.segments[self.segment_count] = segment;
            self.segment_count += 1;
        }
        self.open_id = self.open_id.wrapping_add(1);
        id
    }
}

/// Frames remembered by `FrameFence`: more than `RETIRE_FRAMES` in flight.
const FENCE_FRAMES: usize = 8;

/// Which segment each recent frame closed, so a frame can wait for the GPU
/// to finish the frames whose memory it may reuse.
///
/// Why: the texture cache and the palette tables hand a texture's or
/// table's memory to another one `RETIRE_FRAMES` frames after its last use
/// (`texture_cache::RETIRE_FRAMES`, counted in the display's frames,
/// `render_count`), assuming the GPU is done with those frames by then.
/// Nothing made sure of that: with God of War's exact programs a gameplay
/// frame takes 0.4-1 s of GPU time, the display thread queued frames
/// further ahead, and later frames overwrote textures the GPU was still
/// reading (flat-coloured sails and sky, 2026-11-24). Frame `now` first
/// waits for the newest frame at most `now - RETIRE_FRAMES` (`must_finish`).
/// When the GPU keeps up, that frame is long finished and nothing waits.
pub struct FrameFence {
    /// (frame, segment) of the last frames that closed one, oldest first.
    frames: [(u32, u32); FENCE_FRAMES],
    count: usize,
}

impl FrameFence {
    pub const fn new() -> Self {
        FrameFence { frames: [(0, 0); FENCE_FRAMES], count: 0 }
    }

    /// Frame `frame` closed segment `segment` (its last scene).
    pub fn closed(&mut self, frame: u32, segment: u32) {
        if self.count == FENCE_FRAMES {
            self.frames.copy_within(1.., 0);
            self.count -= 1;
        }
        self.frames[self.count] = (frame, segment);
        self.count += 1;
    }

    /// Whether the GPU has finished every frame that closed a segment (true
    /// before the first), `done` as in `newest_finished`: the GPU has no
    /// frame of ours left to work on.
    pub fn all_finished(&self, done: u32) -> bool {
        self.count == 0 || segment_done(done, self.frames[self.count - 1].1)
    }

    /// The newest remembered frame whose segment the GPU has finished, with
    /// `done` the newest finished segment (GXM finishes them in order, so
    /// every frame before it too: `raw_arena::DisplayUse::gpu_finished`).
    pub fn newest_finished(&self, done: u32) -> Option<u32> {
        self.frames[..self.count].iter().rev().find(|&&(_, segment)| segment_done(done, segment)).map(|&(frame, _)| frame)
    }

    /// The segment the GPU must have finished before frame `now` reuses
    /// memory retired `RETIRE_FRAMES` frames ago, if any frame that old
    /// closed one.
    pub fn must_finish(&self, now: u32) -> Option<u32> {
        self.must_finish_back(now, crate::texture_cache::RETIRE_FRAMES)
    }

    /// The segment of the newest frame at least `back` frames before `now`
    /// (`back` >= 1), if any closed one.
    pub fn must_finish_back(&self, now: u32, back: u32) -> Option<u32> {
        self.frames[..self.count]
            .iter()
            .rev()
            .find(|&&(frame, _)| now.wrapping_sub(frame) as i32 >= back.max(1) as i32)
            .map(|&(_, segment)| segment)
    }
}

impl Default for FrameFence {
    fn default() -> Self {
        Self::new()
    }
}

/// Closed segments (about one per drawn frame) between two tries to make
/// the pool's memory block.
pub const BLOCK_RETRY_SEGMENTS: u32 = 60;

/// Whether the pool's memory block exists, and when to try making it: at the
/// first allocation, then now and then (main memory may be short only for a
/// moment, right after a game's start).
pub struct PoolBlock {
    made: bool,
    /// The open segment at the last try that failed.
    failed_in: Option<u32>,
}

impl PoolBlock {
    pub const fn new() -> Self {
        PoolBlock { made: false, failed_in: None }
    }

    pub fn is_made(&self) -> bool {
        self.made
    }

    /// Whether to try making the block now, `open` being the open segment.
    pub fn should_try(&self, open: u32) -> bool {
        !self.made && self.failed_in.is_none_or(|failed| open.wrapping_sub(failed) >= BLOCK_RETRY_SEGMENTS)
    }

    /// A try ended. Whether that is news to log (the first failure, the block
    /// made).
    pub fn tried(&mut self, open: u32, made: bool) -> bool {
        let news = made || self.failed_in.is_none();
        self.made = made;
        self.failed_in = Some(open);
        news
    }
}

impl Default for PoolBlock {
    fn default() -> Self {
        Self::new()
    }
}

/// The pool and the frames the GPU still works on.
///
/// The fence goes on without the pool's memory: a scene's end carries its
/// segment's number either way. Until 2026-12-22 it was tied to it: with the
/// block missing nothing waited for the GPU, while the texture cache went on
/// reusing and freeing memory `RETIRE_FRAMES` after its last use, read by the
/// GPU or not (the likely cause of a GPU crash in Phantasy Star Portable,
/// with main memory short right after the game's start).
pub struct GpuFrames {
    pub pool: FramePool,
    pub block: PoolBlock,
    fence: FrameFence,
}

impl GpuFrames {
    pub const fn new(bytes: u32) -> Self {
        GpuFrames { pool: FramePool::new(bytes), block: PoolBlock::new(), fence: FrameFence::new() }
    }

    /// Frame `frame`'s last scene ends: closes the open segment, whose number
    /// the GPU is to write when it has finished the scene.
    pub fn close(&mut self, frame: u32) -> u32 {
        let id = self.pool.close_segment();
        self.fence.closed(frame, id);
        id
    }

    /// `FrameFence::must_finish_back`.
    pub fn must_finish_back(&self, now: u32, back: u32) -> Option<u32> {
        self.fence.must_finish_back(now, back)
    }

    /// `FrameFence::newest_finished`.
    pub fn newest_finished(&self, done: u32) -> Option<u32> {
        self.fence.newest_finished(done)
    }

    /// `FrameFence::all_finished`.
    pub fn all_finished(&self, done: u32) -> bool {
        self.fence.all_finished(done)
    }
}

/// GPU objects waiting to be destroyed: `RetiredObjects` holds this many.
pub const RETIRED_OBJECTS: usize = 8;

/// GPU objects (their addresses) the display stopped using, each destroyed
/// once the GPU has finished the display frame it was retired in.
///
/// Why: a render target remade for more scenes per frame (Vita
/// `Target::ensure_scenes`) used to be destroyed right away, after
/// sceGxmFinish drained the GPU, since queued scenes may still draw with it.
/// The drain costs as much GPU time as is queued: Kenka Bancho's train start
/// (the first frame drawn in two scenes) took 53-57 ms of the display thread
/// instead of 27-29, at every start. Retired in frame `frame` (before that
/// frame's scenes use the new one), an object is only read by scenes of
/// frames up to `frame`, so it is free once the GPU has finished `frame`
/// (GXM finishes scenes in order: `FrameFence::newest_finished`).
pub struct RetiredObjects {
    /// (object, frame retired in), oldest first.
    objects: [(usize, u32); RETIRED_OBJECTS],
    count: usize,
}

impl RetiredObjects {
    pub const fn new() -> Self {
        RetiredObjects { objects: [(0, 0); RETIRED_OBJECTS], count: 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Keeps `object`, retired in display frame `frame`. False if the list
    /// is full: the caller drains the GPU and destroys it now.
    pub fn retire(&mut self, object: usize, frame: u32) -> bool {
        if self.count == RETIRED_OBJECTS {
            return false;
        }
        self.objects[self.count] = (object, frame);
        self.count += 1;
        true
    }

    /// Takes out one object the GPU is done with, `finished` being the
    /// newest display frame the GPU has finished (None: none known, nothing
    /// is taken). Frame numbers wrap.
    pub fn take_finished(&mut self, finished: Option<u32>) -> Option<usize> {
        let finished = finished?;
        let at = self.objects[..self.count].iter().position(|&(_, frame)| finished.wrapping_sub(frame) as i32 >= 0)?;
        let object = self.objects[at].0;
        self.objects.copy_within(at + 1..self.count, at);
        self.count -= 1;
        Some(object)
    }
}

impl Default for RetiredObjects {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BYTES: u32 = 1000;

    /// Allocates or panics with what came instead.
    fn take(pool: &mut FramePool, size: u32, align: u32, done: u32) -> u32 {
        match pool.allocate(size, align, done) {
            Allocation::At(at) => at,
            other => panic!("expected room for {size} bytes, got {other:?}"),
        }
    }

    #[test]
    fn allocations_follow_each_other_at_their_alignment() {
        let mut pool = FramePool::new(BYTES);
        assert_eq!(take(&mut pool, 6, 2, 0), 0);
        assert_eq!(take(&mut pool, 32, 16, 0), 16); // 6 rounded up to 16
        assert_eq!(take(&mut pool, 2, 2, 0), 48);
    }

    #[test]
    fn an_empty_request_still_gets_an_address_of_its_own() {
        let mut pool = FramePool::new(BYTES);
        assert_eq!(take(&mut pool, 0, 1, 0), 0);
        assert_eq!(take(&mut pool, 4, 1, 0), 1);
    }

    #[test]
    fn a_closed_segment_is_not_reused_before_the_gpu_finished_it() {
        let mut pool = FramePool::new(BYTES);
        assert_eq!(take(&mut pool, 600, 4, 0), 0);
        let first = pool.close_segment();
        // 600 more don't fit behind it, and the start is still the GPU's.
        assert_eq!(pool.allocate(600, 4, 0), Allocation::WaitFor(first));
        // Still not after an older number.
        assert_eq!(pool.allocate(600, 4, first.wrapping_sub(1)), Allocation::WaitFor(first));
        // Once the GPU wrote the segment's number, the ring is empty again.
        assert_eq!(take(&mut pool, 600, 4, first), 0);
    }

    #[test]
    fn what_does_not_fit_at_the_end_goes_to_the_start_once_that_is_free() {
        let mut pool = FramePool::new(BYTES);
        take(&mut pool, 300, 4, 0);
        let first = pool.close_segment(); // [0, 300)
        take(&mut pool, 500, 4, 0);
        let second = pool.close_segment(); // [300, 800)
        // 250 fit neither in [800, 1000) nor before the first segment.
        assert_eq!(pool.allocate(250, 4, 0), Allocation::WaitFor(first));
        // The first one finished: [0, 300) is free, 250 < 300 fits there.
        assert_eq!(take(&mut pool, 250, 4, first), 0);
        // The rest up to the second segment's start: one byte stays free.
        assert_eq!(pool.allocate(50, 1, first), Allocation::WaitFor(second));
        assert_eq!(take(&mut pool, 49, 1, first), 250);
    }

    #[test]
    fn the_head_never_wraps_onto_a_tail_at_the_start() {
        let mut pool = FramePool::new(BYTES);
        take(&mut pool, 900, 4, 0);
        // Exactly up to the end would make head == tail == 0 ("empty").
        assert_eq!(pool.allocate(100, 4, 0), Allocation::TooBig);
        assert_eq!(take(&mut pool, 99, 1, 0), 900);
    }

    #[test]
    fn up_to_the_end_is_fine_when_the_tail_has_moved_on() {
        let mut pool = FramePool::new(BYTES);
        take(&mut pool, 300, 4, 0);
        let first = pool.close_segment();
        take(&mut pool, 600, 4, 0);
        pool.close_segment();
        // The first segment is done: tail is at 300, so [900, 1000) is whole.
        assert_eq!(take(&mut pool, 100, 4, first), 900);
        // And the next allocation starts over at the front.
        assert_eq!(take(&mut pool, 200, 4, first), 0);
    }

    #[test]
    fn a_frame_bigger_than_the_ring_is_refused_not_waited_for() {
        let mut pool = FramePool::new(BYTES);
        assert_eq!(pool.allocate(BYTES, 1, 0), Allocation::TooBig);
        take(&mut pool, 700, 4, 0);
        // Only the open segment is in the ring: nothing to wait for.
        assert_eq!(pool.allocate(400, 4, 0), Allocation::TooBig);
    }

    #[test]
    fn segments_are_released_oldest_first_and_only_the_finished_ones() {
        let mut pool = FramePool::new(BYTES);
        take(&mut pool, 100, 4, 0);
        let first = pool.close_segment();
        take(&mut pool, 100, 4, 0);
        let second = pool.close_segment();
        take(&mut pool, 100, 4, 0);
        let third = pool.close_segment();
        assert_eq!(pool.oldest_segment(), Some(first));
        pool.release(second);
        assert_eq!(pool.oldest_segment(), Some(third));
        pool.release(third);
        assert_eq!(pool.oldest_segment(), None);
        // Empty again: the next bytes start at the front.
        assert_eq!(take(&mut pool, 10, 1, third), 0);
    }

    #[test]
    fn segment_numbers_compare_across_the_wrap() {
        assert!(segment_done(5, 5));
        assert!(segment_done(6, 5));
        assert!(!segment_done(4, 5));
        assert!(segment_done(2, u32::MAX)); // the counter wrapped
        assert!(!segment_done(u32::MAX, 2));
    }

    #[test]
    fn a_full_segment_table_keeps_bytes_longer_never_shorter() {
        let mut pool = FramePool::new(BYTES);
        let mut last = 0;
        for _ in 0..MAX_SEGMENTS {
            take(&mut pool, 10, 1, 0);
            last = pool.close_segment();
        }
        assert!(pool.segments_full());
        // One more close without a release: it takes the newest entry's place.
        take(&mut pool, 10, 1, 0);
        let extra = pool.close_segment();
        assert!(pool.segments_full());
        // The replaced segment's bytes stay taken until the extra one is done.
        pool.release(last);
        assert_eq!(pool.oldest_segment(), Some(extra));
        pool.release(extra);
        assert_eq!(pool.oldest_segment(), None);
    }
    /// God of War's gameplay with the exact programs takes 0.4-1 s of GPU
    /// time per frame; the display thread queued frames further ahead than
    /// the texture cache's and palette tables' `RETIRE_FRAMES`, so a frame
    /// overwrote textures an earlier frame's scenes were still reading
    /// (big flat-coloured sails and sky on the Vita, 2026-11-24). Frame F
    /// must wait for the newest frame at most F - RETIRE_FRAMES.
    #[test]
    fn a_frame_waits_for_the_one_whose_memory_it_may_reuse() {
        use crate::texture_cache::RETIRE_FRAMES;
        let mut fence = FrameFence::new();
        // Nothing closed yet: nothing to wait for.
        assert_eq!(fence.must_finish(1), None);
        for frame in 1..=2 {
            fence.closed(frame, 100 + frame);
            assert_eq!(fence.must_finish(frame + 1), None, "frame {frame}: none 3 back yet");
        }
        fence.closed(3, 103);
        assert_eq!(RETIRE_FRAMES, 3);
        // Frame 4 may reuse what frame 1 used last.
        assert_eq!(fence.must_finish(4), Some(101));
        fence.closed(4, 104);
        assert_eq!(fence.must_finish(5), Some(102));
        // Frames that closed no segment (drawn nothing) leave the newest
        // older one to wait for.
        assert_eq!(fence.must_finish(9), Some(104));
        // One back: the previous frame.
        assert_eq!(fence.must_finish_back(5, 1), Some(104));
        assert_eq!(fence.must_finish_back(5, 2), Some(103));
        // Counters wrap.
        let mut fence = FrameFence::new();
        fence.closed(u32::MAX - 1, 7);
        fence.closed(u32::MAX, 8);
        fence.closed(0, 9);
        assert_eq!(fence.must_finish(1), Some(7));
        assert_eq!(fence.must_finish(2), Some(8));
        assert_eq!(fence.must_finish(3), Some(9));
    }

    #[test]
    fn all_finished_means_the_newest_closed_segment_is_done() {
        let mut fence = FrameFence::new();
        // Nothing closed yet: nothing to wait for.
        assert!(fence.all_finished(0));
        fence.closed(1, 101);
        fence.closed(2, 102);
        assert!(!fence.all_finished(100));
        assert!(!fence.all_finished(101));
        assert!(fence.all_finished(102));
        assert!(fence.all_finished(103));
        // Segment ids wrap.
        let mut fence = FrameFence::new();
        fence.closed(7, u32::MAX);
        assert!(!fence.all_finished(u32::MAX - 1));
        assert!(fence.all_finished(u32::MAX));
        assert!(fence.all_finished(0));
    }

    /// Phantasy Star Portable, 2026-12-22: the pool's block couldn't be made
    /// (main memory was short), the GPU works on frame 1 for long. A
    /// texture last used in frame N is given to another in frame N + 3: not
    /// before the GPU has finished frame N.
    #[test]
    fn without_the_pools_block_textures_still_wait_for_the_gpu() {
        use crate::texture_cache::RETIRE_FRAMES;
        for made in [false, true] {
            let mut gpu = GpuFrames::new(BYTES);
            assert!(gpu.block.should_try(gpu.pool.open_segment()));
            gpu.block.tried(gpu.pool.open_segment(), made);
            let mut segment_of = [0; 8];
            // The GPU has finished nothing yet.
            let mut done = 0;
            for frame in 1..8u32 {
                if let Some(wait_for) = gpu.must_finish_back(frame, RETIRE_FRAMES) {
                    done = wait_for;
                }
                if frame > RETIRE_FRAMES {
                    // What frame `frame - 3` used last is reused now.
                    let last_use = segment_of[(frame - RETIRE_FRAMES) as usize];
                    assert!(last_use != 0 && segment_done(done, last_use), "block {made}: frame {frame} reuses memory the GPU reads");
                }
                segment_of[frame as usize] = gpu.close(frame);
                assert!(!gpu.all_finished(done), "block {made}: frame {frame} was just queued");
            }
            assert_eq!(gpu.newest_finished(done), Some(7 - RETIRE_FRAMES), "block {made}");
        }
    }

    #[test]
    fn a_missing_block_is_tried_again_now_and_then_and_logged_once() {
        let mut gpu = GpuFrames::new(BYTES);
        let (mut tries, mut logged) = (Vec::new(), Vec::new());
        for frame in 0..200u32 {
            let open = gpu.pool.open_segment();
            if gpu.block.should_try(open) {
                tries.push(frame);
                // There is memory again from frame 100 on.
                if gpu.block.tried(open, frame >= 100) {
                    logged.push(frame);
                }
            }
            // Made: hands out memory at once, whatever was closed before.
            if gpu.block.is_made() {
                assert!(matches!(gpu.pool.allocate(10, 1, open.wrapping_sub(2)), Allocation::At(_)));
            }
            let id = gpu.close(frame);
            gpu.pool.release(id.wrapping_sub(1));
        }
        assert_eq!(tries, [0, 60, 120]);
        assert_eq!(logged, [0, 120]);
    }

    #[test]
    fn retired_objects_leave_once_their_frame_is_finished() {
        let mut retired = RetiredObjects::new();
        assert!(retired.is_empty());
        assert!(retired.retire(0xa000, 10));
        assert!(retired.retire(0xb000, 11));
        // Nothing known finished, or only older frames: both stay.
        assert_eq!(retired.take_finished(None), None);
        assert_eq!(retired.take_finished(Some(9)), None);
        // Frame 10 finished: the first one, then nothing.
        assert_eq!(retired.take_finished(Some(10)), Some(0xa000));
        assert_eq!(retired.take_finished(Some(10)), None);
        // A newer frame finished covers older ones (scenes finish in order).
        assert_eq!(retired.take_finished(Some(30)), Some(0xb000));
        assert!(retired.is_empty());
        assert_eq!(retired.take_finished(Some(30)), None);
    }

    #[test]
    fn retired_objects_wrap_and_fill_up() {
        let mut retired = RetiredObjects::new();
        assert!(retired.retire(1, u32::MAX));
        assert_eq!(retired.take_finished(Some(u32::MAX - 1)), None);
        assert_eq!(retired.take_finished(Some(2)), Some(1));
        for object in 0..RETIRED_OBJECTS {
            assert!(retired.retire(object + 100, 5));
        }
        // Full: the caller destroys it the old way.
        assert!(!retired.retire(999, 5));
        // Taken out in order, the rest kept.
        assert_eq!(retired.take_finished(Some(5)), Some(100));
        assert!(retired.retire(999, 6));
        let mut left = 0;
        while retired.take_finished(Some(6)).is_some() {
            left += 1;
        }
        assert_eq!(left, RETIRED_OBJECTS);
    }
}
