//! The frame pool: GPU-readable memory for what a frame's draws build
//! (indices, converted vertices). The ring's bookkeeping and the reason for
//! it are in `nativeres_core::frame_pool`; this side owns the memory block,
//! reads the GPU's notification word and waits when the ring is full.
//!
//! Display thread only.

use core::ffi::c_void;
use core::fmt;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicU32, Ordering};

use nativeres_core::debug_hooks::{self, drain, Point};
use nativeres_core::frame::{MAX_INDICES, MAX_VERTICES};
use nativeres_core::frame_pool::{segment_done, Allocation, GpuFrames};

use crate::{gxm, render_log, sys, SingleThreaded};

/// A frame's vertices as our programs read them (32 bytes each), its
/// indices, and room for what else a pass builds.
const FRAME_POOL_BYTES: usize = MAX_VERTICES * 32 + MAX_INDICES * 2 + 128 * 1024;
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_fixed_frame_pool: u32 = sys::pages(FRAME_POOL_BYTES);

/// GXM's notification region has 512 words for the whole process. vita2d
/// uses none; the PSP emulator's code shares the process, so a high slot,
/// away from the first ones.
const NOTIFICATION_SLOT: usize = 496;
/// Waiting longer for the GPU than this: give up on the allocation.
const WAIT_US: u64 = 200_000;
/// Waiting longer than this for an old frame (`fence_frame`): the GPU is
/// stuck, drain it. God of War's gameplay frames take up to ~1 s of GPU.
const FENCE_WAIT_US: u64 = 3_000_000;
/// How often each kind of trouble is logged (they would repeat every frame).
const MAX_LOGGED: u32 = 5;

struct State {
    /// The ring's memory, mapped for the GPU; null until `ready` made it.
    memory: *mut u8,
    /// The notification word: the newest segment the GPU has finished. Not
    /// the ring's: the GPU is fenced with it when the ring's memory couldn't
    /// be made, too.
    done: *mut u32,
    gpu: GpuFrames,
    /// What `close_segment` hands to sceGxmEndScene.
    notification: gxm::Notification,
    logged_slow_gpu: u32,
    logged_too_big: u32,
    logged_fence: u32,
}

/// Times the display thread had to wait for the GPU (render statistics
/// pool_waits; read and cleared by `take_waits`).
static WAITS: AtomicU32 = AtomicU32::new(0);

static STATE: SingleThreaded<State> = SingleThreaded::new(State {
    memory: core::ptr::null_mut(),
    done: core::ptr::null_mut(),
    gpu: GpuFrames::new(FRAME_POOL_BYTES as u32),
    notification: gxm::Notification { address: core::ptr::null_mut(), value: 0 },
    logged_slow_gpu: 0,
    logged_too_big: 0,
    logged_fence: 0,
});

/// The state, its notification word set up at the first call.
fn state() -> &'static mut State {
    // Safe: display thread only (see the module's head).
    let state = unsafe { STATE.get() };
    if state.done.is_null() {
        // Safe: GXM's own memory for the whole run (the display thread draws
        // with GXM, so it is initialized), our slot inside its 512 words.
        state.done = unsafe { gxm::sceGxmGetNotificationRegion().add(NOTIFICATION_SLOT) };
        state.set_done(0);
    }
    state
}

fn log(text: fmt::Arguments) {
    render_log::line(text);
}

impl State {
    /// The newest segment number the GPU has written.
    fn done(&self) -> u32 {
        // Safe: `done` points into GXM's notification region (`state` sets
        // it first); the GPU writes it, so the read is volatile.
        unsafe { read_volatile(self.done) }
    }

    fn set_done(&mut self, value: u32) {
        // Safe: as `done`.
        unsafe { write_volatile(self.done, value) }
    }

    /// Makes the memory block on first use, or later if there was no memory
    /// (`PoolBlock`). False if there is none.
    fn ready(&mut self) -> bool {
        if !self.memory.is_null() {
            return true;
        }
        let open = self.gpu.pool.open_segment();
        if !self.gpu.block.should_try(open) {
            return false;
        }
        let result = self.make_block();
        if self.gpu.block.tried(open, result >= 0) {
            match result {
                0.. => log(format_args!("frame pool ready: {} KiB\n", FRAME_POOL_BYTES / 1024)),
                _ => log(format_args!("frame pool: no memory ({:08x}), tried again later\n", result)),
            }
        }
        result >= 0
    }

    /// Makes the memory block. Negative: the error.
    fn make_block(&mut self) -> i32 {
        if debug_hooks::call(Point::PoolBlock, FRAME_POOL_BYTES as u32, 0) != 0 {
            return -1;
        }
        // Safe: plain system calls; the block is ours alone.
        unsafe {
            let block = sys::alloc_block(
                b"NativeResFramePool\0".as_ptr(),
                sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW,
                FRAME_POOL_BYTES as u32,
                core::ptr::null_mut(),
            );
            if block < 0 {
                return block;
            }
            let mut base: *mut c_void = core::ptr::null_mut();
            sys::sceKernelGetMemBlockBase(block, &mut base);
            let mapped = gxm::sceGxmMapMemory(base, FRAME_POOL_BYTES as u32, gxm::MEMORY_ATTRIB_READ);
            if mapped < 0 {
                sys::free_block(block);
                return mapped;
            }
            self.memory = base as *mut u8;
        }
        0
    }

    /// Waits until the GPU has finished segment `id`. False if it didn't
    /// within `WAIT_US`.
    fn wait_for(&mut self, id: u32) -> bool {
        let _hook = nativeres_core::debug_hooks::span(nativeres_core::debug_hooks::Point::PoolWait);
        let start = sys::now_us();
        WAITS.fetch_add(1, Ordering::Relaxed);
        while !segment_done(self.done(), id) {
            if sys::now_us() - start > WAIT_US {
                if self.logged_slow_gpu < MAX_LOGGED {
                    self.logged_slow_gpu += 1;
                    log(format_args!("frame pool: the GPU didn't finish segment {} (done {})\n", id, self.done()));
                }
                return false;
            }
            // Safe: a plain sleep.
            unsafe { sys::sceKernelDelayThread(200) };
        }
        true
    }

    /// The GPU stopped telling us (or a scene failed and never will): wait
    /// until it has finished everything, then count all closed segments as
    /// done.
    fn finish_everything(&mut self) {
        // Safe: display thread, the context is vita2d's.
        unsafe { gxm::finish(drain::FRAME_POOL) };
        let all_closed = self.gpu.pool.open_segment().wrapping_sub(1);
        self.set_done(all_closed);
    }
}

/// `size` bytes of GPU-readable memory aligned to `align` (a power of two)
/// for the current frame, or null (no pool, the frame needs more than the
/// ring holds, or the GPU didn't finish in time).
pub fn alloc(size: u32, align: u32) -> *mut c_void {
    let state = state();
    if !state.ready() {
        return core::ptr::null_mut();
    }
    loop {
        match state.gpu.pool.allocate(size, align, state.done()) {
            // Safe: the pool only hands out offsets inside the block.
            Allocation::At(offset) => return unsafe { state.memory.add(offset as usize) } as *mut c_void,
            Allocation::WaitFor(segment) => {
                if !state.wait_for(segment) {
                    return core::ptr::null_mut();
                }
            }
            Allocation::TooBig => {
                if state.logged_too_big < MAX_LOGGED {
                    state.logged_too_big += 1;
                    log(format_args!("frame pool: {} bytes don't fit\n", size));
                }
                return core::ptr::null_mut();
            }
        }
    }
}

/// How many frames back `fence_frame` waits for (debug `fenceframes`;
/// at most `RETIRE_FRAMES`, for textures and palette tables): 2, so at most
/// the previous frame is still on the GPU when the next is taken. Its
/// vertex work then starts right after we submit it (the GPU's vertex
/// phase overlaps the previous scene's fragments). God of War's gameplay
/// (2026-11-24): 1 and 2 both clean, 2 ~345 ms per frame vs ~390 ms
/// (overlap kept). Waiting the same way after taking the frame showed
/// stale-vertex triangles at any depth.
pub static FENCE_FRAMES: AtomicU32 = AtomicU32::new(2);

/// Before display frame `now` (`render_count`) takes the newest recorded
/// frame: waits until the GPU has finished frame `now - FENCE_FRAMES`
/// (`FrameFence`). So the frame's zero-copy vertices are read soon after
/// it was recorded, and memory the texture cache and palette tables retired
/// `RETIRE_FRAMES` frames ago is no longer read. Nothing to wait for while
/// the GPU keeps up. True if it had to wait: the GPU is a whole frame behind.
pub fn fence_frame(now: u32) -> bool {
    let state = state();
    let back = FENCE_FRAMES.load(Ordering::Relaxed).min(nativeres_core::texture_cache::RETIRE_FRAMES);
    let Some(segment) = state.gpu.must_finish_back(now, back) else { return false };
    if segment_done(state.done(), segment) {
        return false;
    }
    let _hook = nativeres_core::debug_hooks::span(nativeres_core::debug_hooks::Point::PoolWait);
    let start = sys::now_us();
    while !segment_done(state.done(), segment) {
        if sys::now_us() - start > FENCE_WAIT_US {
            state.finish_everything();
            break;
        }
        // Safe: a plain sleep.
        unsafe { sys::sceKernelDelayThread(200) };
    }
    if state.logged_fence < MAX_LOGGED {
        state.logged_fence += 1;
        log(format_args!("frame {}: waited {} us for the GPU to finish frame segment {}
", now, sys::now_us() - start, segment));
    }
    true
}

/// The newest display frame (`render_count`) the GPU has finished, if it
/// has finished any of the last few (`FrameFence::newest_finished`).
pub fn newest_finished_frame() -> Option<u32> {
    let state = state();
    state.gpu.newest_finished(state.done())
}

/// Whether the GPU has finished every frame of ours sent to it so far
/// (`FrameFence::all_finished`). One uncached read of the notification word.
pub fn gpu_idle() -> bool {
    let state = state();
    state.gpu.all_finished(state.done())
}

/// The number of the segment `alloc` takes from now (a block stays until the
/// GPU has finished the scene that closes it).
pub fn open_segment() -> u32 {
    state().gpu.pool.open_segment()
}

/// At the end of display frame `frame`'s last scene: closes the segment of
/// everything allocated since the last call and returns the notification
/// for sceGxmEndScene's fragment notification.
pub fn close_segment(frame: u32) -> *const gxm::Notification {
    let state = state();
    // (Memory for a frame that wasn't drawn then.)
    crate::draw_ahead::let_go();
    if state.gpu.pool.segments_full() {
        let oldest = state.gpu.pool.oldest_segment().unwrap_or(0);
        if !state.wait_for(oldest) {
            state.finish_everything();
        }
        state.gpu.pool.release(state.done());
    }
    let id = state.gpu.close(frame);
    state.notification = gxm::Notification { address: state.done, value: id };
    &state.notification
}

/// sceGxmEndScene failed: its notification will never come.
pub fn scene_failed() {
    state().finish_everything();
}

/// Times the display thread waited for the GPU since the last call
/// (render statistics pool_waits).
pub fn take_waits() -> u32 {
    WAITS.swap(0, Ordering::Relaxed)
}
