//! A helper thread that works out, ahead of the display thread, what some
//! draws of the frame being drawn need from the CPU: the GE's pieces of
//! triangles next to the camera (near_pieces.rs) and 2D corners placed on
//! the PSP's pixels (core `texel_grid`). In Need for Speed's race that was a
//! third of the display thread's time.
//!
//! It goes through the frame's draws in their order from the moment the
//! display thread takes the frame (`start`), which first looks up textures
//! and then makes the GXM calls draw by draw. What it finds is the same the
//! display thread would work out itself at the draw: both read only the
//! finished frame. The display thread never waits for an answer: a draw not
//! reached yet is worked out there and then, and the helper goes on behind
//! it. When the drawing is over the helper is stopped (`Running`'s drop)
//! before the frame is handed back.

use core::ffi::c_void;
use core::mem::{align_of, size_of};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicUsize, Ordering};

use nativeres_core::frame::{draw_flags, Draw, Frame};
use nativeres_core::texel_grid::{self, GridSampling};

use crate::draw::{placed_vertices, Placed};
use crate::near_pieces::{self, NearPieces};
use crate::render_stats::stats;
use crate::{frame_pool, sys, SingleThreaded};

/// 1 = on (default), 0 = everything at the draw. Debug `drawahead`.
pub static DRAW_AHEAD: AtomicU32 = AtomicU32::new(1);

/// Below the recorder and the copier (0xA1), so it takes only time they
/// leave: beside them the capture waited 10 ms a frame for the recorder, and
/// the game's frames took 36.9 ms instead of 33.3.
const PRIORITY: i32 = 0xA8;
const STACK_SIZE: u32 = 0x8000;
const CORES: i32 = 0x0001_0000 | 0x0002_0000 | 0x0004_0000;

/// The frame pool block a frame's answers go into: the entries, then their
/// vertices and indices. Full: the rest at the draws.
const BLOCK_BYTES: usize = 128 * 1024;
const MOST_ENTRIES: usize = 192;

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

const IDLE: u32 = 0;
const POSTED: u32 = 1;
const WORKING: u32 = 2;
static STATE: AtomicU32 = AtomicU32::new(IDLE);
static STOP: AtomicBool = AtomicBool::new(false);
static FRAME: AtomicPtr<Frame> = AtomicPtr::new(null_mut());
static BLOCK: AtomicPtr<u8> = AtomicPtr::new(null_mut());
/// The draws (by address) from `FROM` up to `UP_TO` are worked out; those
/// with anything to say have one of the `COUNT` entries. `UP_TO` 0: none.
/// Read in the order `UP_TO`, `FROM`, written the other way round.
static FROM: AtomicUsize = AtomicUsize::new(0);
static UP_TO: AtomicUsize = AtomicUsize::new(0);
static COUNT: AtomicUsize = AtomicUsize::new(0);
/// The draw the display thread is at.
static DISPLAY_AT: AtomicUsize = AtomicUsize::new(0);

static SEMA: AtomicI32 = AtomicI32::new(-1);
/// The block last allocated and the pool segment it lies in (display
/// thread): a frame tried again before its scene takes no second one.
static HELD: SingleThreaded<(*mut u8, u32)> = SingleThreaded::new((null_mut(), 0));

/// While it lives the helper may read the frame.
pub struct Running(bool);

/// Sets the helper to work on `frame`, until the result is dropped. Only in
/// the games whose raw draws need `near_pieces`.
pub fn start(frame: &Frame) -> Running {
    if DRAW_AHEAD.load(Ordering::Relaxed) == 0 || !nativeres_core::near_cut::raw_draws_on() || !thread_started() {
        return Running(false);
    }
    // Safe: display thread only.
    let held = unsafe { HELD.get() };
    let segment = frame_pool::open_segment();
    if held.0.is_null() || held.1 != segment {
        *held = (frame_pool::alloc(BLOCK_BYTES as u32, 64) as *mut u8, segment);
    }
    if held.0.is_null() {
        return Running(false);
    }
    FRAME.store(frame as *const Frame as *mut Frame, Ordering::Relaxed);
    BLOCK.store(held.0, Ordering::Relaxed);
    COUNT.store(0, Ordering::Relaxed);
    FROM.store(0, Ordering::Relaxed);
    UP_TO.store(0, Ordering::Relaxed);
    DISPLAY_AT.store(0, Ordering::Relaxed);
    STOP.store(false, Ordering::Relaxed);
    STATE.store(POSTED, Ordering::Release);
    // Safe: a plain system call.
    unsafe { sys::sceKernelSignalSema(SEMA.load(Ordering::Relaxed), 1) };
    Running(true)
}

impl Drop for Running {
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        STOP.store(true, Ordering::Relaxed);
        // Not begun: it won't. Else it ends after the draw it is at.
        if STATE.compare_exchange(POSTED, IDLE, Ordering::AcqRel, Ordering::Acquire).is_err() {
            while STATE.load(Ordering::Acquire) != IDLE {
                // Safe: a plain sleep.
                unsafe { sys::sceKernelDelayThread(50) };
            }
        }
        UP_TO.store(0, Ordering::Relaxed);
    }
}

/// What the helper knows of `draw`, which the display thread is about to
/// draw (a copy of a draw: nothing). Display thread only.
pub fn of_draw(draw: &Draw) -> Ahead {
    let at = draw as *const Draw as usize;
    DISPLAY_AT.store(at, Ordering::Relaxed);
    let up_to = UP_TO.load(Ordering::Acquire);
    if at >= up_to || at < FROM.load(Ordering::Acquire) {
        stats().ahead_late += (up_to != 0) as u32;
        return Ahead::Unknown;
    }
    stats().ahead_used += 1;
    let count = COUNT.load(Ordering::Acquire);
    // Safe: the block holds `count` finished entries, left alone until the
    // frame is drawn.
    let entries = unsafe { core::slice::from_raw_parts(BLOCK.load(Ordering::Relaxed) as *const Entry, count) };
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
        if STATE.compare_exchange(POSTED, WORKING, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            // Safe: the display thread keeps both until `STATE` is IDLE.
            work(&*FRAME.load(Ordering::Relaxed), BLOCK.load(Ordering::Relaxed));
            STATE.store(IDLE, Ordering::Release);
        }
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

/// Goes through `frame`'s draws until the last, the block's end or `STOP`.
///
/// # Safety
/// `block` is `BLOCK_BYTES` long, aligned to 64 and nobody else's.
unsafe fn work(frame: &Frame, block: *mut u8) {
    const { assert!(align_of::<Entry>() <= 64 && MOST_ENTRIES * size_of::<Entry>() < BLOCK_BYTES / 2) };
    let draws = frame.draws();
    let base = draws.as_ptr() as usize;
    let entries = block as *mut Entry;
    let mut room = Room { block, used: MOST_ENTRIES * size_of::<Entry>(), full: false };
    let (mut count, mut next) = (0, 0);
    while !STOP.load(Ordering::Relaxed) && count < MOST_ENTRIES {
        // Overtaken: on behind the draw the display thread is at. (It may be
        // at a copy of one, or at an earlier frame's.)
        let display_at = DISPLAY_AT.load(Ordering::Relaxed);
        if draws.as_ptr_range().contains(&(display_at as *const Draw)) {
            let overtaken = (display_at - base) / size_of::<Draw>() + 1;
            if overtaken > next {
                next = overtaken;
                FROM.store(base + next * size_of::<Draw>(), Ordering::Release);
            }
        }
        let Some(draw) = draws.get(next) else { return };
        let found = look_at(frame, draw, &mut room);
        if room.full {
            return; // what it found is not whole
        }
        if let Some(entry) = found {
            entries.add(count).write(entry);
            count += 1;
            COUNT.store(count, Ordering::Release);
        }
        next += 1;
        UP_TO.store(base + next * size_of::<Draw>(), Ordering::Release);
    }
}

/// What `draw` needs from the CPU, as the display thread would work it out
/// (draw.rs `draw_textured`); None for nothing.
fn look_at(frame: &Frame, draw: &Draw, room: &mut Room) -> Option<Entry> {
    if draw.flags & draw_flags::TEXTURED == 0 {
        return None;
    }
    let grid = texel_grid::grid_sampling(frame, draw);
    let mut alloc = |size, align| room.take(size, align);
    let placed = grid.as_ref().filter(|grid| grid.is_centre()).and_then(|grid| placed_vertices(frame, draw, grid, &mut alloc));
    let near = grid.as_ref().is_none_or(|grid| grid.is_nearest()).then(|| {
        let mut counts = near_pieces::Counts::default();
        let pieces = near_pieces::find(frame, draw, frame.stored_indices(draw), [1.0, 1.0], &mut alloc, &mut counts);
        (pieces, counts)
    });
    let nothing = grid.is_none() && near.as_ref().is_some_and(|(pieces, _)| pieces.is_none());
    (!nothing).then_some(Entry { draw: draw as *const Draw as usize, grid, placed, near })
}
