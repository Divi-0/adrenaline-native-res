//! A helper thread that works out, ahead of the display thread, what some
//! draws of the frame being drawn need from the CPU: the GE's pieces of
//! triangles next to the camera (near_pieces.rs) and 2D corners placed on
//! the PSP's pixels (core `texel_grid`). In Need for Speed's race that was a
//! third of the display thread's time.
//!
//! It goes through the frame's last draws first (`TAIL`: the HUD, which the
//! display thread gets to last), then through the others in their order. It
//! begins as soon as the frame before is drawn and this one published (`arm`,
//! core `ahead_job`), at the latest when the display thread takes the frame
//! (`start`), which then looks up textures first and makes the GXM calls draw
//! by draw. What it finds is the same the display thread would work out itself
//! at the draw: both read only the finished frame. The display thread never
//! waits for an answer: a draw not reached yet is worked out there and then,
//! and the helper goes on behind it. When the drawing is over the helper is
//! stopped (`Running`'s drop) before the frame is handed back.

use core::ffi::c_void;
use core::mem::{align_of, size_of};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};

use nativeres_core::ahead_job::{AheadJob, Taken};
use nativeres_core::frame::{draw_flags, Draw, Frame, MAX_DRAWS};
use nativeres_core::texel_grid::{self, GridSampling, KeptCorners};
use nativeres_core::vertex_room::VertexRoom;

use crate::draw::{draw_memo, memos, placed_vertices, raw_window, read_raw, Placed};
use crate::near_pieces::{self, NearPieces, View};
use crate::render_stats::stats;
use crate::{frame_pool, frames, sys, SingleThreaded};

/// 1 = on (default), 0 = everything at the draw. Debug `drawahead`.
pub static DRAW_AHEAD: AtomicU32 = AtomicU32::new(1);

/// How many of the frame's last draws the helper works out first. In order
/// from the front it seldom got to them: both threads start at the same
/// draw, and the one with the lower priority loses. In Need for Speed's race
/// they are the HUD, its text alone 2.8 ms of the display thread's 23 (of
/// draws 450 to 690 the helper had 1 in 10 ready). Debug `aheadtail`.
pub static TAIL: AtomicU32 = AtomicU32::new(24);

/// Below the recorder and the copier (0xA1), so it takes only time they
/// leave: beside them the capture waited 10 ms a frame for the recorder, and
/// the game's frames took 36.9 ms instead of 33.3.
const PRIORITY: i32 = 0xA8;
const STACK_SIZE: u32 = 0x8000;
const CORES: i32 = 0x0001_0000 | 0x0002_0000 | 0x0004_0000;

/// The frame pool block a frame's answers go into: the entries, then their
/// vertices and indices. Full: the rest at the draws.
const BLOCK_BYTES: usize = 192 * 1024;
const MOST_ENTRIES: usize = 192;
/// Of them the last draws' (`TAIL`).
const TAIL_ENTRIES: usize = 64;

/// What the helper found for one draw.
pub struct Entry {
    /// The draw's address in the frame (entries are in rising order).
    draw: usize,
    pub grid: Option<GridSampling>,
    /// `grid` is sampled at the pixel's centre: the corners, if it has them.
    pub placed: Option<Placed>,
    /// Asked for draws off the grid (or at its nearest texel): the answer,
    /// its texture coordinates as they are.
    pub near: Option<(Option<NearPieces>, near_pieces::Counts)>,
}

/// What is known of a draw when the display thread gets to it.
#[derive(Clone, Copy)]
pub enum Ahead {
    Entry(&'static Entry),
    /// Not on the texel grid, no triangles next to the camera.
    Nothing,
    /// Not looked at yet.
    Unknown,
}

impl Ahead {
    pub fn entry(&self) -> Option<&'static Entry> {
        match self {
            Ahead::Entry(entry) => Some(entry),
            _ => None,
        }
    }
}

/// 1 = the helper begins with the next frame as soon as it can (`arm`,
/// default), 0 = when the display thread takes it. Debug `aheadnext`.
pub static NEXT: AtomicU32 = AtomicU32::new(1);

static JOB: AheadJob = AheadJob::new();
/// Frames whose block was full before their last draw (render statistics
/// `ahead_full`, since the start).
pub static FULL: AtomicU32 = AtomicU32::new(0);

/// A stretch of the frame's draws the helper goes through.
struct Stretch {
    /// The draws (by address) from `from` up to `up_to` are worked out; those
    /// with anything to say have one of the `count` entries. `up_to` 0: none.
    /// Read in the order `up_to`, `from`, written the other way round.
    from: AtomicUsize,
    up_to: AtomicUsize,
    count: AtomicUsize,
    /// Its first entry in the block.
    first_entry: usize,
    most_entries: usize,
}

impl Stretch {
    const fn new(first_entry: usize, most_entries: usize) -> Stretch {
        Stretch { from: AtomicUsize::new(0), up_to: AtomicUsize::new(0), count: AtomicUsize::new(0), first_entry, most_entries }
    }

    fn forget(&self) {
        self.count.store(0, Ordering::Relaxed);
        self.from.store(0, Ordering::Relaxed);
        self.up_to.store(0, Ordering::Relaxed);
    }

    fn has(&self, draw: usize) -> bool {
        draw < self.up_to.load(Ordering::Acquire) && draw >= self.from.load(Ordering::Acquire)
    }
}

/// The sweep (`sweep`): the frame's draws from `SWEPT_FROM` up to `SWEPT_TO`
/// (addresses; 0: none) with a bit each in `TO_LOOK_AT`, set if `look_at` may
/// find something. Draws without it need nothing: known long before the
/// helper's slow work gets to them, which is for the few with it.
static SWEPT_FROM: AtomicUsize = AtomicUsize::new(0);
static SWEPT_TO: AtomicUsize = AtomicUsize::new(0);
static TO_LOOK_AT: [AtomicU32; MAX_DRAWS / 32] = [const { AtomicU32::new(0) }; MAX_DRAWS / 32];

fn is_to_look_at(index: usize) -> bool {
    TO_LOOK_AT.get(index / 32).is_none_or(|bits| bits.load(Ordering::Relaxed) >> (index % 32) & 1 != 0)
}

/// Whether the sweep found that the draw at `at` needs nothing.
fn needs_nothing(at: usize) -> bool {
    let to = SWEPT_TO.load(Ordering::Acquire);
    let from = SWEPT_FROM.load(Ordering::Relaxed);
    at < to && at >= from && !is_to_look_at((at - from) / size_of::<Draw>())
}

/// The frame's last draws, gone through first, and those before them.
static LAST: Stretch = Stretch::new(0, TAIL_ENTRIES);
static FRONT: Stretch = Stretch::new(TAIL_ENTRIES, MOST_ENTRIES - TAIL_ENTRIES);
/// The draw the display thread is at.
static DISPLAY_AT: AtomicUsize = AtomicUsize::new(0);

static SEMA: AtomicI32 = AtomicI32::new(-1);
/// The block last allocated and the pool segment it lies in (display
/// thread): a frame tried again before its scene takes no second one.
static HELD: SingleThreaded<(*mut u8, u32)> = SingleThreaded::new((null_mut(), 0));
/// `arm` gave it to a frame not drawn yet (display thread).
static FOR_NEXT: SingleThreaded<bool> = SingleThreaded::new(false);

/// The block in the pool's open segment; null: no room. Display thread only.
fn block() -> *mut u8 {
    // Safe: display thread only.
    let held = unsafe { HELD.get() };
    let segment = frame_pool::open_segment();
    if held.0.is_null() || held.1 != segment {
        *held = (frame_pool::alloc(BLOCK_BYTES as u32, 64) as *mut u8, segment);
    }
    held.0
}

/// The last results' places, before the next ones (or none).
fn forget() {
    LAST.forget();
    FRONT.forget();
    SWEPT_TO.store(0, Ordering::Release);
    DISPLAY_AT.store(0, Ordering::Relaxed);
}

/// Another thread has to get on first: the helper's, mostly, which has the
/// lower priority.
fn wait() {
    // Safe: a plain sleep.
    unsafe { sys::sceKernelDelayThread(50) };
}

fn wake() {
    // Safe: a plain system call.
    unsafe { sys::sceKernelSignalSema(SEMA.load(Ordering::Relaxed), 1) };
}

/// Only in the games whose raw draws need `near_pieces`.
fn wanted() -> bool {
    DRAW_AHEAD.load(Ordering::Relaxed) != 0 && nativeres_core::near_cut::raw_draws_on() && thread_started()
}

/// While it lives the helper may read the frame.
pub struct Running(bool);

/// Sets the helper to work on `frame`, until the result is dropped, unless it
/// is at it already (`arm`).
pub fn start(frame: &Frame) -> Running {
    // Safe: display thread only.
    let for_next = core::mem::replace(unsafe { FOR_NEXT.get() }, false);
    if !wanted() {
        if for_next {
            JOB.finish(&forget, &wait);
        }
        return Running(false);
    }
    let taken = JOB.take(frame as *const Frame as usize, || block() as usize, &forget, &wait);
    match taken {
        Taken::Begun => stats().ahead_begun += 1,
        Taken::Posted => wake(),
        Taken::Nothing => {}
    }
    Running(taken != Taken::Nothing)
}

impl Drop for Running {
    fn drop(&mut self) {
        if self.0 {
            JOB.finish(&forget, &wait);
        }
    }
}

/// Display thread, a frame drawn: the helper begins with the next one, now if
/// it is published, else then (`publish`).
pub fn arm() {
    if NEXT.load(Ordering::Relaxed) == 0 || !wanted() {
        return;
    }
    let block = block();
    if block.is_null() {
        return;
    }
    // Safe: display thread only.
    unsafe { *FOR_NEXT.get() = true };
    if JOB.arm(block as usize, || frames::newest() as usize, &forget, &wait) {
        wake();
    }
}

/// Display thread: the frame pool's segment closes, and with it goes memory
/// `arm` took from it for a frame that still isn't drawn; or the next frame
/// is drawn another way (early.rs).
pub fn let_go() {
    // Safe: display thread only.
    if core::mem::replace(unsafe { FOR_NEXT.get() }, false) {
        JOB.finish(&forget, &wait);
    }
}

/// Capture thread: `published` handed over with `swap`, which gives the frame
/// to fill next. The helper is out of that one.
pub fn publish(published: *mut Frame, swap: impl FnOnce() -> *mut Frame) -> *mut Frame {
    let (to_fill, woken) = JOB.publish(|| (published as usize, swap() as usize), &forget, &wait);
    if woken {
        wake();
    }
    to_fill as *mut Frame
}

/// What the helper knows of `draw`, which the display thread is about to
/// draw (a copy of a draw: nothing). Display thread only.
pub fn of_draw(draw: &Draw) -> Ahead {
    let at = draw as *const Draw as usize;
    DISPLAY_AT.store(at, Ordering::Relaxed);
    if needs_nothing(at) {
        stats().ahead_used += 1;
        return Ahead::Nothing;
    }
    let Some(stretch) = [&LAST, &FRONT].into_iter().find(|stretch| stretch.has(at)) else {
        stats().ahead_late += (LAST.from.load(Ordering::Relaxed) != 0) as u32; // (the helper has begun)
        return Ahead::Unknown;
    };
    stats().ahead_used += 1;
    let count = stretch.count.load(Ordering::Acquire);
    // Safe: the block holds `count` finished entries there, left alone until
    // the frame is drawn.
    let entries = unsafe { core::slice::from_raw_parts((JOB.block() as *const Entry).add(stretch.first_entry), count) };
    match entries.binary_search_by_key(&at, |entry| entry.draw) {
        Ok(k) => Ahead::Entry(&entries[k]),
        Err(_) => Ahead::Nothing,
    }
}

/// Starts the thread (once). False if it couldn't be started.
fn thread_started() -> bool {
    const FAILED: i32 = -2;
    match SEMA.load(Ordering::Relaxed) {
        FAILED => return false,
        -1 => {}
        _ => return true,
    }
    // Safe: plain system calls with valid arguments.
    let sema = unsafe {
        let sema = sys::sceKernelCreateSema(b"NativeResAheadWake\0".as_ptr(), 0, 0, 1, null_mut());
        SEMA.store(sema, Ordering::Relaxed);
        let thread = if sema < 0 { sema } else { sys::sceKernelCreateThread(b"NativeResAhead\0".as_ptr(), helper, PRIORITY, STACK_SIZE, 0, CORES, null_mut()) };
        sys::note_thread(thread);
        if thread < 0 || sys::sceKernelStartThread(thread, 0, null_mut()) < 0 {
            FAILED
        } else {
            sema
        }
    };
    SEMA.store(sema, Ordering::Relaxed);
    sema != FAILED
}

unsafe extern "C" fn helper(_args: u32, _argp: *mut c_void) -> i32 {
    loop {
        sys::sceKernelWaitSema(SEMA.load(Ordering::Relaxed), 1, null_mut());
        // Safe: the job keeps both while it runs.
        JOB.run(|frame, block| work(&*(frame as *const Frame), block as *mut u8));
    }
}

/// What is left of the block behind the entries.
struct Room {
    block: *mut u8,
    used: usize,
    full: bool,
}

impl Room {
    fn take(&mut self, size: u32, align: u32) -> *mut c_void {
        let at = self.used.next_multiple_of(align as usize);
        if at + size as usize > BLOCK_BYTES {
            self.full = true;
            return null_mut();
        }
        self.used = at + size as usize;
        // Safe: inside the block.
        unsafe { self.block.add(at) as *mut c_void }
    }
}

/// Goes through `frame`'s draws that may need something (`sweep`), the last
/// ones first, until all are done, the block's end or the job's.
///
/// # Safety
/// `block` is `BLOCK_BYTES` long, aligned to 64 and nobody else's.
unsafe fn work(frame: &Frame, block: *mut u8) {
    const { assert!(align_of::<Entry>() <= 64 && MOST_ENTRIES * size_of::<Entry>() < BLOCK_BYTES / 2) };
    let mut room = Room { block, used: MOST_ENTRIES * size_of::<Entry>(), full: false };
    let mut view = View::NONE;
    let swept = draw_memo(memos::NEAR) && sweep(frame, &mut view);
    let last = frame.draws().len().saturating_sub(TAIL.load(Ordering::Relaxed) as usize);
    go_through(frame, last..frame.draws().len(), &LAST, &mut room, &mut view, swept);
    go_through(frame, 0..last, &FRONT, &mut room, &mut view, swept);
}

/// Which of `frame`'s draws may need something, from their state, object and
/// format: no vertex is read. False: stopped before the end.
fn sweep(frame: &Frame, view: &mut View) -> bool {
    let draws = frame.draws();
    let base = draws.as_ptr() as usize;
    SWEPT_FROM.store(base, Ordering::Relaxed);
    for (word, part) in draws.chunks(32).enumerate() {
        if JOB.is_stopped() || word >= TO_LOOK_AT.len() {
            return false;
        }
        let bits = part.iter().enumerate().fold(0, |bits, (k, draw)| {
            let wanted = draw.flags & draw_flags::TEXTURED != 0 && (texel_grid::may_be_on_grid(frame, draw) || near_pieces::may_have(frame, draw, view));
            bits | (wanted as u32) << k
        });
        TO_LOOK_AT[word].store(bits, Ordering::Relaxed);
        SWEPT_TO.store(base + (32 * word + part.len()) * size_of::<Draw>(), Ordering::Release);
    }
    true
}

/// `work` for the draws `range`, their answers into `stretch`'s entries.
///
/// # Safety
/// As `work`, `room` its block.
unsafe fn go_through(frame: &Frame, range: core::ops::Range<usize>, stretch: &Stretch, room: &mut Room, view: &mut View, swept: bool) {
    let draws = frame.draws();
    let base = draws.as_ptr() as usize;
    let entries = (room.block as *mut Entry).add(stretch.first_entry);
    let (mut count, mut next) = (0, range.start);
    stretch.from.store(base + next * size_of::<Draw>(), Ordering::Release);
    while !JOB.is_stopped() && !room.full && count < stretch.most_entries {
        // Overtaken: on behind the draw the display thread is at. (It may be
        // at a copy of one, or at an earlier frame's.)
        let display_at = DISPLAY_AT.load(Ordering::Relaxed);
        if draws.as_ptr_range().contains(&(display_at as *const Draw)) {
            let overtaken = (display_at - base) / size_of::<Draw>() + 1;
            if overtaken > next {
                next = overtaken;
                stretch.from.store(base + next * size_of::<Draw>(), Ordering::Release);
            }
        }
        let Some(draw) = draws[..range.end].get(next) else { return };
        let found = if swept && !is_to_look_at(next) { None } else { look_at(frame, draw, view, room) };
        if room.full {
            FULL.fetch_add(1, Ordering::Relaxed);
            return; // what it found is not whole
        }
        if let Some(entry) = found {
            entries.add(count).write(entry);
            count += 1;
            stretch.count.store(count, Ordering::Release);
        }
        next += 1;
        stretch.up_to.store(base + next * size_of::<Draw>(), Ordering::Release);
    }
}

/// `draw` on the texel grid, and its corners if they are placed (sampled at
/// the pixel's centre, or a nearest draw put on the grid): read and
/// transformed once for both.
/// (Not inlined: the corners kept, 12 KiB, and vertices read in place, 2 KiB,
/// are on the stack only here.)
#[inline(never)]
fn on_grid(frame: &Frame, draw: &Draw, alloc: &mut dyn FnMut(u32, u32) -> *mut c_void) -> (Option<GridSampling>, Option<Placed>) {
    let mut kept = KeptCorners::new();
    let mut room = VertexRoom::new();
    texel_grid::copy_in_place(frame, draw, &mut room, &mut |offset, bytes, room| read_raw(raw_window(frame, draw), offset, bytes, room));
    let grid = texel_grid::grid_sampling_keeping(frame, draw, room.copied(), &mut kept);
    let placed = grid.as_ref().filter(|grid| grid.is_placed()).and_then(|grid| placed_vertices(frame, draw, grid, room.copied(), Some(&kept), alloc));
    (grid, placed)
}

/// What `draw` needs from the CPU, as the display thread would work it out
/// (draw.rs `draw_textured`); None for nothing.
fn look_at(frame: &Frame, draw: &Draw, view: &mut View, room: &mut Room) -> Option<Entry> {
    if draw.flags & draw_flags::TEXTURED == 0 {
        return None;
    }
    let mut alloc = |size, align| room.take(size, align);
    let (grid, placed) = on_grid(frame, draw, &mut alloc);
    let near = grid.as_ref().is_none_or(|grid| grid.is_nearest()).then(|| {
        let mut counts = near_pieces::Counts::default();
        let pieces = near_pieces::find(frame, draw, frame.stored_indices(draw), [1.0, 1.0], view, &mut alloc, &mut counts);
        (pieces, counts)
    });
    let nothing = grid.is_none() && near.as_ref().is_some_and(|(pieces, _)| pieces.is_none());
    (!nothing).then_some(Entry { draw: draw as *const Draw as usize, grid, placed, near })
}
