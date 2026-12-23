//! The display thread's texture cache (`nativeres_core::texture_cache`) on
//! the Vita: its host (GPU textures from gpu_textures.rs,
//! PSP memory, the clock, the render log), the staging buffer, and the
//! worker thread that re-checks big textures.
//!
//! The frame loop (frame_loop.rs) calls, per frame it draws:
//! - `ready` (once there is a frame to draw),
//! - `for_frame` for all of the frame's textures,
//! - `frame_done` once it knows whether the frame waits.
//!
//! Threads: the cache belongs to the display thread. The worker only sees
//! the job it is handed (`WORKER`), and other threads only the counters
//! (`STATS`).

use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::fmt;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, Ordering};

use nativeres_core::debug_hooks::drain;
use nativeres_core::frame::{Frame, TextureDescriptor, TextureLevels, MAX_TEXTURES};
use nativeres_core::texture::{self, DecodeError};
use nativeres_core::texture_copies::TextureCopy;
use nativeres_core::texture_cache::gpu::{GpuFormat, GpuTexture, TextureShape};
use nativeres_core::texture_cache::refresh::{run_refresh, RefreshJob, RefreshResult};
use nativeres_core::texture_cache::staging::{self, StagedLayout, STAGING_SIZE};
use nativeres_core::texture_cache::{is_in_vram, misses_vram_copy, FrameStart, FrameTimes, Host, Lookup, Prefetched, TextureCache, TextureStats, VramState, MAX_RENDER_TARGETS};

use crate::capture::{self, CAPTURED_FRAME_NUMBER};
use crate::platform::{psp_copy, psp_memory};
use crate::{gpu_textures, gxm, sys};
use crate::SingleThreaded;

/// The worker runs a little below the display thread (0xA0).
const WORKER_PRIORITY: i32 = 0xA8;
/// The C worker had 16 KiB; decoding needs little stack, this leaves room.
const WORKER_STACK_SIZE: u32 = 0x8000;

/// The display thread's part.
pub struct DisplayState {
    pub cache: TextureCache,
    /// The staging buffer (`STAGING_SIZE` bytes), null until allocated.
    pub staging: *mut u8,
    worker_tried: bool,
    pub lookups: [Lookup; MAX_TEXTURES],
    /// The last frame's start (for another lookup pass over that frame).
    pub last_start: Option<FrameStart>,
}

/// The display thread's texture cache and staging buffer.
///
/// # Safety
/// Display thread only, no other reference to it alive.
pub unsafe fn display_state() -> &'static mut DisplayState {
    DISPLAY.get()
}

static DISPLAY: SingleThreaded<DisplayState> = SingleThreaded::new(DisplayState {
    cache: TextureCache::new(),
    staging: null_mut(),
    worker_tried: false,
    lookups: [Lookup::Unavailable; MAX_TEXTURES],
    last_start: None,
});

/// Two staging buffers (the display thread's and the refresh worker's),
/// for the memory plan.
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_fixed_staging: u32 = 2 * sys::pages(STAGING_SIZE);

/// Allocates `STAGING_SIZE` bytes of cached main memory, or null.
fn allocate_staging(name: &[u8]) -> *mut u8 {
    // Safe: plain system calls; the block is ours alone.
    unsafe {
        let block = sys::alloc_block(
            name.as_ptr(),
            sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW,
            STAGING_SIZE as u32,
            null_mut(),
        );
        if block < 0 {
            return null_mut();
        }
        let mut base: *mut c_void = null_mut();
        sys::sceKernelGetMemBlockBase(block, &mut base);
        base as *mut u8
    }
}

/// Display thread, before drawing a frame: makes the staging buffer and,
/// once, starts the worker (without one, big textures are re-checked on the
/// display thread). False if there is no memory for the staging buffer.
pub fn ready() -> bool {
    // Safe: only the display thread calls this.
    let display = unsafe { DISPLAY.get() };
    if display.staging.is_null() {
        display.staging = allocate_staging(b"NativeResStaging\0");
        if display.staging.is_null() {
            return false;
        }
    }
    if !display.worker_tried {
        display.worker_tried = true;
        start_worker();
    }
    true
}

/// What the frame loop tells the cache about the frame it draws.
pub struct FrameInfo {
    /// The frame loop's frame count (the cache counts ages in it).
    pub render_count: u32,
    /// Menu "NativeRes Texture Filter": always bilinear.
    pub smooth: bool,
    /// Palette and 8888 textures as U16x4 for the GE_WIDE programs (core
    /// `FrameStart::wide`).
    pub wide: bool,
    /// The texture address whose lookups are logged (0: none).
    pub trace_address: u32,
    /// When the display loop began (the texture work deadline counts from it).
    pub loop_start_us: u32,
    /// Framebuffers the frame loop has render targets for (0: none): textures
    /// there come back null, the frame loop uses its targets.
    pub render_targets: [u32; MAX_RENDER_TARGETS],
}

/// Display thread, once `ready` said true: looks up (decoding where needed)
/// every texture of `frame`. Writes the GPU texture for each to `textures`,
/// or null; `waiting` is 1 where it is null only for now (the texture's VRAM
/// copy hasn't arrived, or the texture work deadline passed). `continued`:
/// the frame's lookups began early (`begin_early`, `info` was given there):
/// only the textures `texture_early` didn't look up are looked up now.
pub fn for_frame(
    frame: &Frame,
    info: &FrameInfo,
    textures: &mut [*const gpu_textures::TextureObject; MAX_TEXTURES],
    waiting: &mut [u8; MAX_TEXTURES],
    continued: bool,
) {
    // Safe: only the display thread calls this; the reference ends here.
    let display = unsafe { DISPLAY.get() };
    if display.staging.is_null() {
        return;
    }
    // Safe: the staging buffer holds STAGING_SIZE bytes, used only here.
    let staging = unsafe { core::slice::from_raw_parts_mut(display.staging, STAGING_SIZE) };
    match display.last_start.filter(|start| continued && start.frame_number == frame.frame_number) {
        Some(start) => {
            // The texture work deadline from the publish (`info`), not from
            // the early scene's start.
            display.cache.resume_lookups(&VitaHost::new(), info.loop_start_us);
            display.cache.look_up_rest(&mut VitaHost::new(), staging, frame, &start, &mut display.lookups)
        }
        None => {
            let start = frame_start(frame.frame_number, info);
            display.cache.textures_for_frame(&mut VitaHost::new(), staging, frame, start, &mut display.lookups);
            display.last_start = Some(start);
        }
    }
    for (index, lookup) in display.lookups.iter().enumerate().take(frame.textures().len()) {
        textures[index] = object_of(lookup);
        waiting[index] = (*lookup == Lookup::Waiting) as u8;
    }
    STATS.add(&display.cache.take_stats());
}

/// How long after the display loop's start a frame waits for the plugin's
/// copy of VRAM textures new to it (`wait_for_copies`, debug `copywait`; 0:
/// not at all, as before 2026-12-20). The plugin copies them when the game
/// next idles: in Final Fantasy's battles ~4 ms after the flip that ended
/// the frame, i.e. after the loop's start. With ~8 ms to draw the frame, 7 ms
/// still make the refresh; a copy that comes later holds the frame as ever.
pub static COPY_WAIT_US: AtomicU32 = AtomicU32::new(7_000);

/// Display thread, right after `for_frame` with the same arguments: where
/// VRAM textures wait for their copy alone, sleeps until it is there (at most
/// until `COPY_WAIT_US`) and looks them up then. Without it the frame was
/// held, and as the game's next frame was there at the next refresh, it was
/// never shown: every new picture in VRAM of Final Fantasy's battles (message
/// windows, effects) cost a frame. The same copy as the next frame would
/// have read, taken after the frame's flip.
pub fn wait_for_copies(
    frame: &Frame,
    info: &FrameInfo,
    textures: &mut [*const gpu_textures::TextureObject; MAX_TEXTURES],
    waiting: &mut [u8; MAX_TEXTURES],
) {
    let limit = COPY_WAIT_US.load(Ordering::Relaxed);
    let waits = |texture: usize| waiting[texture] != 0 && is_in_vram(&frame.textures()[texture]);
    let count = frame.textures().len();
    if limit == 0 || !(0..count).any(waits) {
        return;
    }
    let host = VitaHost::new();
    let start = sys::now_us();
    let stats = crate::render_stats::stats();
    stats.copy_waits += 1;
    while (0..count).any(|texture| waits(texture) && misses_vram_copy(&host, &frame.textures()[texture])) {
        if (sys::now_us() as u32).wrapping_sub(info.loop_start_us) >= limit {
            stats.copy_waits_failed += 1;
            stats.copy_wait_us += sys::now_us() - start;
            return;
        }
        // Safe: a plain kernel call.
        unsafe { sys::sceKernelDelayThread(100) };
    }
    stats.copy_wait_us += sys::now_us() - start;
    for_frame(frame, info, textures, waiting, true);
}

/// The cache's `FrameStart` for frame `frame_number`.
fn frame_start(frame_number: u32, info: &FrameInfo) -> FrameStart {
    FrameStart {
        frame_number,
        render_count: info.render_count,
        smooth: info.smooth,
        wide: info.wide,
        trace_address: info.trace_address,
        loop_start_us: info.loop_start_us,
        render_targets: info.render_targets,
    }
}

/// The GPU texture a lookup gave, null if none.
pub fn object_of(lookup: &Lookup) -> *const gpu_textures::TextureObject {
    match lookup {
        Lookup::Ready(texture) => texture.handle as *const gpu_textures::TextureObject,
        _ => core::ptr::null(),
    }
}

/// Display thread, once `ready` said true (Stage C): frame `frame_number`'s
/// textures will be looked up while the capture still records it, starting
/// now (`texture_early` per texture, `for_frame` with `continued` for the
/// rest). False without a staging buffer.
pub fn begin_early(frame_number: u32, info: &FrameInfo) -> bool {
    // Safe: only the display thread calls this; the reference ends here.
    let display = unsafe { DISPLAY.get() };
    if display.staging.is_null() {
        return false;
    }
    let start = frame_start(frame_number, info);
    display.cache.begin_lookups(&mut VitaHost::new(), start);
    display.last_start = Some(start);
    true
}

/// Display thread, after `begin_early`: looks up texture `index` of that
/// frame, `texture` (its palette hash resolved), with its mip levels and
/// capture-time samples (`samples`: `Frame::texture_sample` and
/// `texture_top_sample`) and the frame's copy of its data
/// (`Frame::texture_copy`); `palette_words` and `textures` as far as the frame
/// has them (with everything `texture` uses). `Lookup::Unavailable` if no
/// frame began early.
#[allow(clippy::too_many_arguments)]
pub fn texture_early(
    palette_words: &[u32],
    textures: &[TextureDescriptor],
    texture: &TextureDescriptor,
    levels: &TextureLevels,
    samples: (u32, u32),
    copy: TextureCopy,
    index: usize,
) -> Lookup {
    // Safe: only the display thread calls this; the reference ends here.
    let display = unsafe { DISPLAY.get() };
    let Some(start) = display.last_start.filter(|_| !display.staging.is_null() && index < MAX_TEXTURES) else {
        return Lookup::Unavailable;
    };
    // Safe: the staging buffer holds STAGING_SIZE bytes, used only here.
    let staging = unsafe { core::slice::from_raw_parts_mut(display.staging, STAGING_SIZE) };
    // (The capture still records the frame: its draws aren't all known.)
    let lookup = display.cache.look_up_one(&mut VitaHost::new(), staging, palette_words, textures, texture, levels, samples, copy, index, &start, None);
    display.lookups[index] = lookup;
    lookup
}

/// Display thread, while it waits for the frame the capture records
/// (frame_loop/early.rs `prefetch_step`): decodes its texture `index`'s
/// `texture` (palette hash resolved) now if the cache doesn't hold it (core
/// `TextureCache::prefetch`); arguments as `texture_early`, `info` the
/// coming frame's. `Prefetched::Skipped` before `ready`.
pub fn prefetch(
    palette_words: &[u32],
    textures: &[TextureDescriptor],
    texture: &TextureDescriptor,
    levels: &TextureLevels,
    sample: u32,
    info: &FrameInfo,
) -> Prefetched {
    // Safe: only the display thread calls this; the reference ends here.
    let display = unsafe { DISPLAY.get() };
    if display.staging.is_null() {
        return Prefetched::Skipped;
    }
    // Safe: the staging buffer holds STAGING_SIZE bytes, used only here.
    let staging = unsafe { core::slice::from_raw_parts_mut(display.staging, STAGING_SIZE) };
    // (The frame number is the cache's business only at its lookups.)
    let start = frame_start(0, info);
    // (Its counters stay in the cache until the frame's `for_frame`.)
    display.cache.prefetch(&mut VitaHost::new(), staging, palette_words, textures, texture, levels, sample, &start)
}

/// `prefetch` for a texture from the recorded frame's list alone (core
/// `TextureCache::prefetch_listed`): `texture` as the capture wrote it,
/// `words` where the frame's palette words go.
pub fn prefetch_listed(words: &[u32], textures: &[TextureDescriptor], texture: &TextureDescriptor, levels: &TextureLevels, info: &FrameInfo) -> Prefetched {
    // Safe: only the display thread calls this; the reference ends here.
    let display = unsafe { DISPLAY.get() };
    if display.staging.is_null() {
        return Prefetched::Skipped;
    }
    // Safe: the staging buffer holds STAGING_SIZE bytes, used only here.
    let staging = unsafe { core::slice::from_raw_parts_mut(display.staging, STAGING_SIZE) };
    let start = frame_start(0, info);
    display.cache.prefetch_listed(&mut VitaHost::new(), staging, words, textures, texture, levels, &start)
}

/// Display thread, while it waits for a frame: re-checks one of the textures
/// that frame's lookups would re-check (`TextureCache::check_ahead`). False:
/// none left.
pub fn check_ahead() -> bool {
    // Safe: only the display thread calls this; the reference ends here.
    let display = unsafe { DISPLAY.get() };
    if display.staging.is_null() {
        return false;
    }
    // Safe: the staging buffer holds STAGING_SIZE bytes, used only here.
    let staging = unsafe { core::slice::from_raw_parts_mut(display.staging, STAGING_SIZE) };
    display.cache.check_ahead(&mut VitaHost::new(), staging).is_some()
}

/// Display thread, after `for_frame`: how many rows from the top of the
/// frame's texture `index` (from the cache) have only texels of alpha 255
/// (`TextureCache::opaque_rows`; `texture::ALL_ROWS_OPAQUE`: all).
pub fn opaque_rows(index: usize) -> u16 {
    // Safe: only the display thread calls this.
    unsafe { DISPLAY.get() }.cache.opaque_rows(index)
}

/// Where not all are: the box from its top left that has
/// (`TextureCache::opaque_box`).
pub fn opaque_box(index: usize) -> nativeres_core::texture::OpaqueBox {
    // Safe: only the display thread calls this.
    unsafe { DISPLAY.get() }.cache.opaque_box(index)
}

/// Display thread, after `for_frame`: where the frame's texture `index`
/// (from the cache) has texels that show (`TextureCache::texel_mask`), for
/// the zero-alpha cull. None if it has no mask. Valid until the next
/// `for_frame`.
pub fn texel_mask(index: usize) -> Option<&'static nativeres_core::texture::TexelMask> {
    // Safe: only the display thread calls this, and only it changes the cache.
    unsafe { DISPLAY.get() }.cache.texel_mask(index)
}

/// Display thread, after `for_frame`: where the picture of shown texels of
/// the frame's texture `index` starts, in bytes from its first texel
/// (`TextureCache::shown_texels`). None if it has none.
pub fn shown_texels(index: usize) -> Option<usize> {
    // Safe: only the display thread calls this.
    unsafe { DISPLAY.get() }.cache.shown_texels(index)
}

/// Display thread, after `for_frame`: whether the frame waits for textures
/// (isn't drawn).
pub fn frame_done(waited: bool) {
    // Safe: only the display thread calls this.
    unsafe { DISPLAY.get() }.cache.end_frame(waited);
}

/// Display thread, after `for_frame` of `frame`: how many of its textures
/// the game rewrote before we read them (`TextureCache::moved_on`; the
/// frame isn't shown then).
pub fn moved_on(frame: &Frame) -> u32 {
    // Safe: only the display thread calls this.
    unsafe { DISPLAY.get() }.cache.moved_on(frame)
}

/// Display thread: `bytes` of the texture arena for good
/// (`TextureCache::reserve_arena`), GPU-readable and writable; None if the
/// arena has no free run that long now, or none at all.
pub fn reserve_arena(bytes: u32) -> Option<*mut u8> {
    let base = crate::gpu_textures::arena_base();
    if base.is_null() {
        return None;
    }
    // Safe: only the display thread calls this.
    let offset = unsafe { DISPLAY.get() }.cache.reserve_arena(bytes)?;
    // Safe: inside the arena (the cache hands out its pages only).
    Some(unsafe { base.add(offset as usize) })
}

/// Display thread: where the last frame's texture time went.
pub fn frame_times() -> FrameTimes {
    // Safe: only the display thread calls this.
    unsafe { DISPLAY.get() }.cache.frame_times()
}

/// The texture counters for the render statistics, shared with the thread
/// that reads them (`take_counters`).
pub struct SharedTextureStats {
    decode_us: AtomicU32,
    refresh_us: AtomicU32,
    hashed_bytes: AtomicU32,
    decodes: AtomicU32,
    refreshes: AtomicU32,
    create_failures: AtomicU32,
    texture_bytes: AtomicU32,
    evictions: AtomicU32,
    arena_bytes: AtomicU32,
    finds: AtomicU32,
    scans: AtomicU32,
    kept_drawn: AtomicU32,
    returned_checks: AtomicU32,
    top_rows_kept: AtomicU32,
    top_row_decodes: AtomicU32,
    staged_into_textures: AtomicU32,
    checked_ahead: AtomicU32,
}

pub static STATS: SharedTextureStats = SharedTextureStats {
    decode_us: AtomicU32::new(0),
    refresh_us: AtomicU32::new(0),
    hashed_bytes: AtomicU32::new(0),
    decodes: AtomicU32::new(0),
    refreshes: AtomicU32::new(0),
    create_failures: AtomicU32::new(0),
    texture_bytes: AtomicU32::new(0),
    evictions: AtomicU32::new(0),
    arena_bytes: AtomicU32::new(0),
    finds: AtomicU32::new(0),
    scans: AtomicU32::new(0),
    kept_drawn: AtomicU32::new(0),
    returned_checks: AtomicU32::new(0),
    top_rows_kept: AtomicU32::new(0),
    top_row_decodes: AtomicU32::new(0),
    staged_into_textures: AtomicU32::new(0),
    checked_ahead: AtomicU32::new(0),
};

impl SharedTextureStats {
    pub fn add(&self, stats: &TextureStats) {
        let add = |counter: &AtomicU32, value: u64| counter.fetch_add(value as u32, Ordering::Relaxed);
        add(&self.decode_us, stats.decode_us);
        add(&self.refresh_us, stats.refresh_us);
        add(&self.hashed_bytes, stats.hashed_bytes);
        add(&self.decodes, stats.decodes as u64);
        add(&self.refreshes, stats.refreshes as u64);
        add(&self.create_failures, stats.create_failures as u64);
        add(&self.evictions, stats.evictions as u64);
        add(&self.finds, stats.finds as u64);
        add(&self.scans, stats.scans as u64);
        add(&self.kept_drawn, stats.kept_drawn as u64);
        add(&self.returned_checks, stats.returned_checks as u64);
        add(&self.top_rows_kept, stats.top_rows_kept as u64);
        add(&self.top_row_decodes, stats.top_row_decodes as u64);
        add(&self.staged_into_textures, stats.staged_into_textures as u64);
        add(&self.checked_ahead, stats.checked_ahead as u64);
        self.texture_bytes.store(stats.texture_bytes, Ordering::Relaxed);
        self.arena_bytes.store(stats.arena_bytes, Ordering::Relaxed);
    }
}

/// The texture cache's counters for the render statistics.
pub struct Counters {
    pub decode_us: u32,
    pub refresh_us: u32,
    pub hashed_bytes: u32,
    pub decodes: u32,
    pub refreshes: u32,
    pub create_failures: u32,
    /// Now, not since the last call.
    pub texture_bytes: u32,
    pub evictions: u32,
    /// Now, not since the last call.
    pub arena_bytes: u32,
    /// `find()` calls, and of them hint misses (scans of all entries).
    pub finds: u32,
    pub scans: u32,
    /// Big VRAM textures kept as the frame drew them, rewritten since
    /// (core `TextureStats::kept_drawn`).
    pub kept_drawn: u32,
    pub returned_checks: u32,
    /// Textures shown although their whole sample changed: the frame reads
    /// only their top rows, which hadn't (`TextureCache::moved_on`).
    pub top_rows_kept: u32,
    /// Decodes of a tall texture's top rows only (core `TOP_ROW_DECODES`).
    pub top_row_decodes: u32,
    /// Decodes staged straight into the texture (core `STAGE_INTO_TEXTURES`).
    pub staged_into_textures: u32,
    /// Re-checks done between frames (`check_ahead`).
    pub checked_ahead: u32,
}

/// The counters since the last call (any thread).
pub fn take_counters() -> Counters {
    let take = |counter: &AtomicU32| counter.swap(0, Ordering::Relaxed);
    Counters {
        decode_us: take(&STATS.decode_us),
        refresh_us: take(&STATS.refresh_us),
        hashed_bytes: take(&STATS.hashed_bytes),
        decodes: take(&STATS.decodes),
        refreshes: take(&STATS.refreshes),
        create_failures: take(&STATS.create_failures),
        texture_bytes: STATS.texture_bytes.load(Ordering::Relaxed),
        evictions: take(&STATS.evictions),
        arena_bytes: STATS.arena_bytes.load(Ordering::Relaxed),
        finds: take(&STATS.finds),
        scans: take(&STATS.scans),
        kept_drawn: take(&STATS.kept_drawn),
        returned_checks: take(&STATS.returned_checks),
        top_rows_kept: take(&STATS.top_rows_kept),
        top_row_decodes: take(&STATS.top_row_decodes),
        staged_into_textures: take(&STATS.staged_into_textures),
        checked_ahead: take(&STATS.checked_ahead),
    }
}

// ------------------------------------------------------------------------
// The worker thread (see `nativeres_core::texture_cache::refresh`)
// ------------------------------------------------------------------------

const IDLE: u32 = 0;
const RUNNING: u32 = 1;
const DONE: u32 = 2;

/// The job handed between the display thread and the worker. `state` says
/// who owns `job` and `result`: the display thread while IDLE or DONE, the
/// worker while RUNNING. Whoever hands them over stores `state` last
/// (Release), the other side loads it first (Acquire).
struct Worker {
    state: AtomicU32,
    /// Semaphore the worker waits on; < 0: no worker.
    wakeup: AtomicI32,
    staging: AtomicPtr<u8>,
    job: UnsafeCell<Option<RefreshJob>>,
    result: UnsafeCell<Option<RefreshResult>>,
}

// Safe: `job` and `result` are only used by the side `state` names.
unsafe impl Sync for Worker {}

static WORKER: Worker = Worker {
    state: AtomicU32::new(IDLE),
    wakeup: AtomicI32::new(-1),
    staging: AtomicPtr::new(null_mut()),
    job: UnsafeCell::new(None),
    result: UnsafeCell::new(None),
};

static WORKER_RUNNING: AtomicBool = AtomicBool::new(false);

/// Starts the worker and its own staging buffer. On failure big textures
/// are re-checked on the display thread.
fn start_worker() {
    let staging = allocate_staging(b"NativeResRefreshStaging\0");
    if staging.is_null() {
        return;
    }
    WORKER.staging.store(staging, Ordering::Release);
    // Safe: plain system calls.
    unsafe {
        let wakeup = sys::sceKernelCreateSema(b"NativeResRefreshWakeup\0".as_ptr(), 0, 0, 1, null_mut());
        if wakeup < 0 {
            log_line(format_args!("background refresh unavailable: sema {:08x}\n", wakeup));
            return;
        }
        WORKER.wakeup.store(wakeup, Ordering::Release);
        let thread = sys::sceKernelCreateThread(
            b"NativeResRefresh\0".as_ptr(),
            worker_thread,
            WORKER_PRIORITY,
            WORKER_STACK_SIZE,
            0,
            0,
            null_mut(),
        );
        sys::note_thread(thread);
        if thread < 0 || sys::sceKernelStartThread(thread, 0, null_mut()) < 0 {
            log_line(format_args!("background refresh unavailable: thread {:08x}\n", thread));
            return;
        }
    }
    WORKER_RUNNING.store(true, Ordering::Release);
}

unsafe extern "C" fn worker_thread(_args: u32, _argp: *mut c_void) -> i32 {
    let wakeup = WORKER.wakeup.load(Ordering::Acquire);
    let staging = core::slice::from_raw_parts_mut(WORKER.staging.load(Ordering::Acquire), STAGING_SIZE);
    while sys::sceKernelWaitSema(wakeup, 1, null_mut()) >= 0 {
        if WORKER.state.load(Ordering::Acquire) != RUNNING {
            continue;
        }
        // Safe: RUNNING, so the job is ours.
        let Some(job) = *WORKER.job.get() else { continue };
        let hook = nativeres_core::debug_hooks::span(nativeres_core::debug_hooks::Point::Texture);
        *WORKER.result.get() = Some(run_refresh(&mut VitaHost::new(), &job, staging));
        drop(hook);
        WORKER.state.store(DONE, Ordering::Release); // the texels and result before the state
    }
    sys::sceKernelExitDeleteThread(0)
}

// ------------------------------------------------------------------------
// The host
// ------------------------------------------------------------------------

/// Appends a line to the render log.
fn log_line(text: fmt::Arguments) {
    crate::render_log::line(text);
}

/// What it reaches is the Vita's, or `WORKER`'s; its only state is the copy
/// the texture being looked up is read from.
pub struct VitaHost {
    /// Read instead of the PSP memory it holds (`Host::use_copy`).
    copy: TextureCopy,
}

impl VitaHost {
    /// One that reads PSP memory.
    pub const fn new() -> VitaHost {
        VitaHost { copy: TextureCopy::NONE }
    }

    /// `size` bytes of PSP memory at `address`, or where the copy in use
    /// holds them; null if not mapped.
    fn memory(&self, address: u32, size: u32) -> *const u8 {
        self.copy.place(address, size).unwrap_or_else(|| psp_memory(address, size))
    }
}


fn as_object(texture: GpuTexture) -> *mut gpu_textures::TextureObject {
    texture.handle as *mut gpu_textures::TextureObject
}

impl Host for VitaHost {
    fn texture_arena_bytes(&mut self) -> u32 {
        gpu_textures::texture_arena_bytes()
    }

    fn create_texture(&mut self, shape: &TextureShape, arena_offset: Option<u32>) -> Option<GpuTexture> {
        // An arena offset comes from the cache's page allocator, so the
        // pages are this texture's alone.
        let texture = gpu_textures::create(shape, arena_offset);
        (!texture.is_null()).then_some(GpuTexture { handle: texture as usize, arena_offset })
    }

    fn free_texture(&mut self, texture: GpuTexture) {
        // Safe: the cache frees each texture it made once.
        unsafe { gpu_textures::free_texture(as_object(texture)) };
    }

    fn decode(
        &mut self,
        texture: GpuTexture,
        format: GpuFormat,
        as_texture: &TextureDescriptor,
        data: &[u8],
        palette: &[u32],
        smooth: bool,
        level: u8,
    ) -> Result<(), DecodeError> {
        // Safe: a texture made for `as_texture`'s size (level 0's size, or
        // this level of a texture with levels), which nobody else writes now
        // (fresh or retired long enough).
        let base = unsafe { gpu_textures::data(as_object(texture)) };
        // Every level's rows: its own width rounded up to 8 texels (GXM's
        // layout); a mip level at its place (texture::mip_level_offset).
        let texel_bytes = gpu_textures::texel_bytes(format);
        let stride = (as_texture.width as usize).div_ceil(8) * 8 * texel_bytes;
        let texels = if level == 0 {
            base
        } else {
            let (width, height) = ((as_texture.width as u32) << level, (as_texture.height as u32) << level);
            let offset = texture::mip_level_offset(width, height, texel_bytes as u32, level as u32) as usize;
            // Safe: the texture was made with all its levels (TextureShape::bytes).
            unsafe { base.add(offset) }
        };
        let height = as_texture.height as usize;
        let bytes = unsafe { core::slice::from_raw_parts_mut(texels, stride * height) };
        match format {
            GpuFormat::Palette8 => texture::decode_palette_indices(data, as_texture, bytes, stride),
            format if format.is_16_bit() => texture::decode_16_bit(data, as_texture, bytes, stride / 2),
            GpuFormat::Wide16 => {
                // RGBA into the second half (rows of stride / 8 texels), then
                // widened in place from the front: texel i's 8 bytes end at
                // 8 i + 8 <= 4 n + 4 i + 4 (n texels), never past a texel not
                // yet read. Safe: word-aligned (page-aligned memory).
                let texel_count = stride / 8 * height;
                let pixels = unsafe { core::slice::from_raw_parts_mut(texels.add(texel_count * 4) as *mut u32, texel_count) };
                texture::decode_texture(data, as_texture, palette, pixels, stride / 8)?;
                // Safe: the whole level, 8 bytes a texel, u16-aligned.
                let wide = unsafe { core::slice::from_raw_parts_mut(texels as *mut u16, texel_count * 4) };
                texture::widen_rgba(wide, texel_count);
                Ok(())
            }
            _ => {
                // Safe: GPU texture memory is page-aligned, so word-aligned.
                let pixels = unsafe { core::slice::from_raw_parts_mut(texels as *mut u32, stride / 4 * height) };
                texture::decode_texture(data, as_texture, palette, pixels, stride / 4)?;
                if smooth {
                    texture::bleed_transparent_texels(pixels, as_texture.width as usize, height, stride / 4);
                }
                Ok(())
            }
        }
    }

    fn stage_into_texture(&mut self, texture: GpuTexture, wanted: &TextureDescriptor, layout: &StagedLayout) -> u32 {
        // Safe: a texture made for `wanted` (level 0: its width, rounded up
        // to 8 texels, = the staged rows' width (`gpu::stages_as_texels`),
        // x its height >= the rows staged), which nobody else writes now
        // (fresh or retired long enough). Cached memory like the staging
        // buffer: `sceDmacMemcpy` cleans and invalidates the target's cache
        // lines, so neither dirty lines written back later nor stale ones
        // read after it (texels painted through the cache right before the
        // DMA: none seen by the CPU or on screen, Kenka Bancho's movie).
        let texels = unsafe { core::slice::from_raw_parts_mut(gpu_textures::data(as_object(texture)), layout.size as usize) };
        staging::stage(self, wanted, layout, texels)
    }

    fn texture_bytes(&self, texture: GpuTexture, size: u32) -> &[u8] {
        // Safe: `size` bytes staged into the texture just now
        // (`stage_into_texture`); nobody writes them while we read.
        unsafe { core::slice::from_raw_parts(gpu_textures::data(as_object(texture)), size as usize) }
    }

    fn write_shown_texels(&mut self, texture: GpuTexture, shape: &TextureShape, picture: &[u8]) {
        let (offset, room) = (shape.shown_offset() as usize, shape.bytes() as usize);
        if offset + picture.len() > room {
            return; // can't happen: a picture is as big as its texture
        }
        // Safe: a texture made with that room at the end (`TextureShape::bytes`),
        // which nobody else reads or writes now (fresh or retired long enough).
        unsafe { core::slice::from_raw_parts_mut(gpu_textures::data(as_object(texture)).add(offset), picture.len()) }.copy_from_slice(picture);
    }

    fn gpu_unswizzle_ready(&mut self, width: u16, height: u16) -> bool {
        crate::unswizzle::ready(width as u32, height as u32)
    }

    fn unswizzle_on_gpu(&mut self, wanted: &TextureDescriptor, target: GpuTexture, raw: GpuTexture) -> bool {
        // Safe: render-target textures of the right shape, made by us and
        // not freed.
        unsafe { crate::unswizzle::unswizzle_on_gpu(wanted, &*as_object(target), &*as_object(raw)) }
    }

    fn wait_for_gpu(&mut self) {
        // Safe: plain call on the display thread.
        unsafe { gxm::finish(drain::TEXTURE_RETIRED) };
    }

    fn free_memory(&self) -> u32 {
        let mut info = sys::SceKernelFreeMemorySizeInfo {
            size: core::mem::size_of::<sys::SceKernelFreeMemorySizeInfo>() as i32,
            size_user: 0,
            size_cdram: 0,
            size_phycont: 0,
        };
        // Safe: a valid, sized struct.
        unsafe { sys::sceKernelGetFreeMemorySize(&mut info) };
        info.size_user.max(0) as u32
    }

    fn psp_memory(&self, address: u32, size: u32) -> Option<&[u8]> {
        let data = self.memory(address, size);
        // Safe: mapped PSP memory (the game may write it meanwhile) or the
        // frame's copy of it; we only copy and hash it.
        (!data.is_null()).then(|| unsafe { core::slice::from_raw_parts(data, size as usize) })
    }

    fn psp_words(&self, address: u32, size: u32) -> Option<&[u32]> {
        let data = self.memory(address, size);
        // Safe: as `psp_memory`; texture addresses are 16-byte aligned.
        (!data.is_null() && data as usize % 4 == 0)
            .then(|| unsafe { core::slice::from_raw_parts(data as *const u32, size as usize / 4) })
    }

    fn use_copy(&mut self, copy: TextureCopy) {
        self.copy = copy;
    }

    fn copy(&self, target: &mut [u8], source: &[u8]) {
        let size = target.len().min(source.len()) as u32;
        // Safe: both hold `size` bytes and don't overlap (staging vs. PSP memory).
        unsafe { psp_copy(target.as_mut_ptr(), source.as_ptr(), size) };
    }

    fn vram(&self) -> VramState {
        capture::vram_state()
    }

    #[inline(never)]
    fn vram_texture_copied(&self, texture: &TextureDescriptor) -> bool {
        use nativeres_core::vram_requests::{VRAM_SIZE, VRAM_START};
        // As the capture asks for it (`CaptureState::request_vram`): data
        // past VRAM's end from its start (`memory::vram_wrap`).
        let address = nativeres_core::memory::fold_vram_mirror(texture.address & 0x0FFF_FFFF);
        let offset = address.wrapping_sub(VRAM_START);
        let size = nativeres_core::texture::data_size(texture).unwrap_or(0);
        let copied = capture::vram_state().copied_generation;
        let is_copied = |offset: u32, size: u32| nativeres_core::raw_arena::ADDED_BLOCKS.is_copied(offset, size, copied);
        match nativeres_core::memory::vram_wrap(address, size) {
            Some(inside) => is_copied(offset, inside) && is_copied(0, size - inside),
            None => offset < VRAM_SIZE && size <= VRAM_SIZE - offset && is_copied(offset, size),
        }
    }

    fn captured_frame_number(&self) -> u32 {
        CAPTURED_FRAME_NUMBER.load(Ordering::Acquire)
    }

    fn has_refresh_worker(&self) -> bool {
        WORKER_RUNNING.load(Ordering::Acquire)
    }

    fn start_refresh(&mut self, job: &RefreshJob) {
        // Safe: the cache only starts a job while the worker is IDLE, so
        // the job is ours.
        unsafe {
            *WORKER.job.get() = Some(*job);
            *WORKER.result.get() = None;
        }
        WORKER.state.store(RUNNING, Ordering::Release);
        // Safe: plain call.
        unsafe { sys::sceKernelSignalSema(WORKER.wakeup.load(Ordering::Acquire), 1) };
    }

    fn finished_refresh(&self) -> Option<RefreshResult> {
        if WORKER.state.load(Ordering::Acquire) != DONE {
            return None;
        }
        // Safe: DONE, so the result is ours.
        unsafe { *WORKER.result.get() }
    }

    fn end_refresh(&mut self) {
        WORKER.state.store(IDLE, Ordering::Release);
    }

    fn now_us(&self) -> u64 {
        sys::now_us()
    }

    fn log(&mut self, text: fmt::Arguments) {
        log_line(text);
    }
}

/// Display loop (menu.c): 1 if Sony's picture is to be copied right after
/// the LCD sync (`nativeres_core::display_loop::sony_copy_point`), 0 if only
/// once `NativeResRenderFrame` falls back to it.
pub fn copy_sony_picture_early(showed_sony_picture_last: bool, held_for_textures_last: bool) -> bool {
    use nativeres_core::display_loop::{sony_copy_point, CopyPoint};
    sony_copy_point(showed_sony_picture_last, held_for_textures_last) == CopyPoint::AfterSync
}
