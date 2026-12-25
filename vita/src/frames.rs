//! The three recorded frames shared by the capture thread (fills them) and
//! the display thread (frame_loop.rs draws them), handed over with
//! `nativeres_core::triple_buffer`: no locks, the newest frame wins.

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, Ordering};

use nativeres_core::display_loop::{average_period, fresher_within, loop_time, wait_for_fresher, GPU_PACE_OVER_PERCENT};
use nativeres_core::frame::Frame;
use nativeres_core::triple_buffer::{Consumer, Producer, TripleBuffer, SLOTS};

use crate::sys;
use crate::SingleThreaded;

static BUFFER: TripleBuffer = TripleBuffer::new();
/// The frames (one memory block); null until allocated.
static FRAMES: AtomicPtr<Frame> = AtomicPtr::new(core::ptr::null_mut());

/// The frames' memory (`allocate`), for the memory plan.
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_fixed_frames: u32 = sys::pages(core::mem::size_of::<Frame>() * SLOTS);
/// Semaphore (max 1), signalled for every published frame.
static PUBLISHED: AtomicI32 = AtomicI32::new(-1);
static ALLOCATED: AtomicBool = AtomicBool::new(false);

static PRODUCER: SingleThreaded<Producer> = SingleThreaded::new(TripleBuffer::sides().0);
static CONSUMER: SingleThreaded<Consumer> = SingleThreaded::new(TripleBuffer::sides().1);

/// When the shown frame / the newest frame was published (process time, low 32 bits).
pub static SHOWN_PUBLISHED_US: AtomicU32 = AtomicU32::new(0);
pub static LAST_PUBLISHED_US: AtomicU32 = AtomicU32::new(0);
/// The time between the last two publishes (us; the game's frame period
/// while it runs steadily).
pub static PUBLISH_PERIOD_US: AtomicU32 = AtomicU32::new(0);
/// Its running average (`display_loop::average_period`).
static AVERAGE_PERIOD_US: AtomicU32 = AtomicU32::new(0);
/// Frames published so far, counted once the display thread can take them.
static PUBLISHES: AtomicU32 = AtomicU32::new(0);
/// A published frame isn't drawn when the next is due within this many us
/// (`display_loop::wait_for_fresher`); 0: always drawn at once. Debug
/// `fresherwait <us>`.
///
/// God of War's fight, publish to screen (mean) and ms a new frame, 2 boots
/// (2026-12-25), renders of 43 ms: 0 105.7 / 43.7, 8 ms 98.5 / 43.6, 12 ms
/// 97.0 / 44.4, 16 ms 95.3 / 44.9. 8 ms were taken then; with renders of 40
/// ms (core `join_strips`) 12, see below.
pub static FRESHER_WITHIN_US: AtomicU32 = AtomicU32::new(12_000);
/// The same while the GPU is a whole frame behind (`fresher_within`): a wait
/// costs nothing there, the GPU still has the last frame to draw. Debug
/// `fresherbehind <us>`; 0: as usual.
///
/// The shorter the renders, the more often the GPU is what holds the loop.
/// The same fight, 2 boots, 3 windows each in both, publish to screen / ms a
/// new frame: renders of 43 ms with 8 and 20 ms 97.9 / 44.2; renders of 40 ms
/// with 8 and 20 ms 100.8 / 43.2, with 12 and 24 ms 94.1 / 42.1, with 8 and
/// 28 ms 94.4 / 44.1.
pub static FRESHER_BEHIND_US: AtomicU32 = AtomicU32::new(24_000);
/// How much longer than the game's period the loop has to take a frame at the
/// GPU's pace for that (core `loop_time`). Debug `fresherover <percent>`.
pub static FRESHER_OVER_PERCENT: AtomicU32 = AtomicU32::new(GPU_PACE_OVER_PERCENT);

fn frame(slot: usize) -> *mut Frame {
    // Safe: only called once FRAMES points to SLOTS frames.
    unsafe { FRAMES.load(Ordering::Acquire).add(slot) }
}

/// Capture thread, once: allocates the frames (~6.6 MiB). False if memory
/// is short; the capture then runs without recording.
pub fn allocate() -> bool {
    let size = (core::mem::size_of::<Frame>() * SLOTS + 0xFFF) & !0xFFF;
    // Safe: plain system calls; the block is ours alone until FRAMES is set.
    unsafe {
        let block = sys::alloc_block(
            b"NativeResFrames\0".as_ptr(),
            sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW,
            size as u32,
            core::ptr::null_mut(),
        );
        if block < 0 {
            return false;
        }
        let mut base: *mut c_void = core::ptr::null_mut();
        sys::sceKernelGetMemBlockBase(block, &mut base);
        let frames = base as *mut Frame;
        for slot in 0..SLOTS {
            (*frames.add(slot)).clear();
        }
        PUBLISHED.store(
            sys::sceKernelCreateSema(b"NativeResFramePublished\0".as_ptr(), 0, 0, 1, core::ptr::null_mut()),
            Ordering::Release,
        );
        FRAMES.store(frames, Ordering::Release);
    }
    ALLOCATED.store(true, Ordering::Release);
    true
}

/// Capture thread: the frame being filled.
///
/// # Safety
/// Capture thread only, after `allocate` succeeded; the reference must not
/// outlive the next `publish`.
pub unsafe fn building() -> &'static mut Frame {
    &mut *frame(PRODUCER.get().building())
}

/// Capture thread: the building frame is complete.
pub fn publish() {
    let now = sys::now_us() as u32;
    let period = now.wrapping_sub(LAST_PUBLISHED_US.load(Ordering::Relaxed));
    PUBLISH_PERIOD_US.store(period, Ordering::Relaxed);
    AVERAGE_PERIOD_US.store(average_period(AVERAGE_PERIOD_US.load(Ordering::Relaxed), period), Ordering::Relaxed);
    LAST_PUBLISHED_US.store(now, Ordering::Relaxed);
    // Safe: capture thread only.
    let producer = unsafe { PRODUCER.get() };
    let published = frame(producer.building());
    // (The helper may be at the frame we get back: out of it first.)
    let next = crate::draw_ahead::publish(published, || frame(BUFFER.publish(producer, now)));
    PUBLISHES.fetch_add(1, Ordering::Release);
    // Fails harmlessly if already signalled.
    unsafe {
        sys::sceKernelSignalSema(PUBLISHED.load(Ordering::Acquire), 1);
        (*next).clear();
    }
}

/// The published frame the display thread hasn't taken yet, or null. For
/// `draw_ahead::arm`, which keeps the next publish off meanwhile.
pub fn newest() -> *const Frame {
    if !ALLOCATED.load(Ordering::Acquire) {
        return core::ptr::null();
    }
    BUFFER.newest().map_or(core::ptr::null(), |slot| frame(slot))
}

/// Display thread: a frame it hasn't taken yet is there.
pub fn has_new_frame() -> bool {
    ALLOCATED.load(Ordering::Acquire) && BUFFER.has_new()
}

/// Display thread: waits until a frame it hasn't taken yet is there, at
/// most `timeout_us`. Returns 1 if there is one.
pub fn wait_for_frame(timeout_us: u32) -> i32 {
    if !ALLOCATED.load(Ordering::Acquire) {
        return 0;
    }
    let deadline = sys::now_us() + timeout_us as u64;
    while !BUFFER.has_new() {
        let now = sys::now_us();
        if now >= deadline {
            return 0;
        }
        let mut left = (deadline - now) as u32;
        // A stale signal just loops once more.
        unsafe { sys::sceKernelWaitSema(PUBLISHED.load(Ordering::Acquire), 1, &mut left) };
    }
    1
}

/// Display thread, before it draws: with a frame waiting that the next one
/// is about to replace, waits for that one (`wait_for_fresher`).
/// `render_us`, `drawn_every_us`: how long a render takes, and the time from
/// one to the next, on average. `catch_up`: waits until the GPU is ready for
/// the next frame, as the render would first thing; true if it was a frame
/// behind.
pub fn let_go_for_fresher(render_us: u32, drawn_every_us: u32, catch_up: impl FnOnce() -> bool) {
    let usual = FRESHER_WITHIN_US.load(Ordering::Relaxed);
    if usual == 0 || !has_new_frame() {
        return;
    }
    let gpu_behind = catch_up();
    let within = fresher_within(usual, FRESHER_BEHIND_US.load(Ordering::Relaxed), gpu_behind);
    let count = PUBLISHES.load(Ordering::Acquire);
    let start = sys::now_us();
    let age = (start as u32).wrapping_sub(LAST_PUBLISHED_US.load(Ordering::Relaxed));
    let period = AVERAGE_PERIOD_US.load(Ordering::Relaxed);
    let Some(wait) = wait_for_fresher(age, period, loop_time(render_us, drawn_every_us, period, gpu_behind, FRESHER_OVER_PERCENT.load(Ordering::Relaxed)), within) else {
        return;
    };
    let deadline = start + wait as u64;
    let stats = crate::render_stats::stats();
    stats.fresher_waits += 1;
    stats.fresher_behind += gpu_behind as u32;
    while PUBLISHES.load(Ordering::Acquire) == count {
        let now = sys::now_us();
        if now >= deadline {
            stats.fresher_missed += 1;
            break;
        }
        let mut left = (deadline - now) as u32;
        // (Signalled already for the frame that waits: loops once more.)
        unsafe { sys::sceKernelWaitSema(PUBLISHED.load(Ordering::Acquire), 1, &mut left) };
    }
    stats.fresher_us += sys::now_us() - start;
}

/// Display thread: the newest complete frame, or null if there is none
/// yet. Stays valid until the next call. `*is_new`: 1 if it wasn't
/// returned before.
///
/// # Safety
/// Display thread only; `is_new` must be writable.
pub unsafe fn acquire_frame(is_new: *mut i32) -> *const Frame {
    *is_new = 0;
    if !ALLOCATED.load(Ordering::Acquire) {
        return core::ptr::null();
    }
    match BUFFER.take(CONSUMER.get()) {
        Some((slot, new)) => {
            if new {
                *is_new = 1;
                SHOWN_PUBLISHED_US.store(BUFFER.published_us(slot), Ordering::Relaxed);
            }
            frame(slot)
        }
        None => core::ptr::null(),
    }
}
