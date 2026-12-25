//! Adrenaline's display loop (Adrenaline/user/menu.c `AdrenalineDraw`, stock)
//! as the plugin sees it: hooks on AdrenalineUser's imports, which the loop
//! calls through vita2d (statically linked into AdrenalineUser, so its GXM
//! calls are AdrenalineUser's). Our own module's GXM calls are not hooked.
//!
//! One pass of the stock loop, with Graphics Filtering other than Original
//! (menu.rs keeps it so while the renderer is on), and what we do there:
//!
//! - `sceGxmBeginScene` (vita2d_start_drawing, the display's scene): note
//!   the GXM context and the display thread, draw the game's new frame into
//!   its render target in a scene of our own (`frame_loop::render_frame`),
//!   then let the display's scene begin;
//! - `sceDmacMemcpy(psp_data, 0x74000000, ...)`: the copy of Sony's picture
//!   into the texture the loop draws (`psp_data`, learnt here): skipped while
//!   our picture is shown, or when it was copied right after the LCD sync;
//! - `sceGxmSetFragmentTexture` with that texture, then `sceGxmDraw`: the
//!   quad of Sony's picture; while ours is shown, we draw our target and the
//!   GAME fps label instead (`targets::present_frame`);
//! - `sceGxmEndScene`, `sceGxmDisplayQueueAddEntry` (vita2d_swap_buffers):
//!   the buffer queued (its callback data's first word), then an
//!   extension's after-swap work (`ext::after_swap`);
//! - `sceCompatLCDCSync`: sleep until shortly before the PSP's next LCD
//!   refresh instead of spinning, then the early copy of Sony's picture.
//!
//! The draw profile (`timings`) is taken at these points. Calls from
//! other threads (states.c's LCD sync for a savestate picture) pass through.
//!
//! On ScePspemu: `sceCompatWriteSharedCtrl` (the PSP's buttons: an
//! extension's injected ones are added; none while our options menu is
//! open) and `sceKernelCreateThread` (threads noted, `ext::note_thread`).
//! On AdrenalineUser: `sceKernelCreateThread`, which tells when Adrenaline
//! starts its threads (InitAdrenaline: the PSP side boots), our moment to
//! start (plugin.rs), and `sceCompatInterrupt`, which sends Adrenaline's
//! requests to the PSP side: a pause or resume changing hands between
//! Adrenaline's menu and ours is taken back there (options_screen.rs).
//!
//! Our options menu (options_screen.rs) is drawn at the end of the
//! display's scene (`sceGxmEndScene`), over everything the loop drew; its
//! first-start chooser opens after our first frame of a game.

use core::ffi::c_void;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};

use nativeres_core::display_loop::{self, AfterSync};
use nativeres_core::game_fps::{self, DrawStats, STATS_HEIGHT, STATS_WIDTH};

use crate::basic_programs::TextureVertex;
use crate::capture::{COMPLETED_FRAME_COUNT, REPEATED_FLIPS};
use crate::gxm::{self, Context};
use crate::sys::{self, SceUID};
use crate::taihen::Hook;
use crate::{adrenaline, ext, frame_loop, gpu_memory, render_log, targets, SingleThreaded};

// Library and function NIDs: vitasdk's db/360.
const SCE_GXM_NID: u32 = 0xF76B_66BD;
const BEGIN_SCENE_NID: u32 = 0x8734_FF4E;
const END_SCENE_NID: u32 = 0xFE30_0E2F;
const DRAW_NID: u32 = 0xBC05_9AFC;
const SET_FRAGMENT_TEXTURE_NID: u32 = 0x29C3_4DF5;
const DISPLAY_QUEUE_ADD_ENTRY_NID: u32 = 0xEC5C_26B5;
const SCE_DMACMGR_NID: u32 = 0xA9E5_B2F0;
const DMAC_MEMCPY_NID: u32 = 0x9B2F_F739;
const SCE_COMPAT_NID: u32 = 0x0F35_909D;
const LCDC_SYNC_NID: u32 = 0xBD17_7787;
const COMPAT_INTERRUPT_NID: u32 = 0xD6AA_36DD;
const WRITE_SHARED_CTRL_NID: u32 = 0x2306_FFED;
const SCE_LIBKERNEL_NID: u32 = 0xCAE9_ACE6;
const CREATE_THREAD_NID: u32 = 0xC5C1_1EE7;
const SCE_DISPLAY_NID: u32 = 0x4FAA_CD11;
const SET_FRAME_BUF_NID: u32 = 0x7A41_0B64;

const ADRENALINE_USER: &[u8] = b"AdrenalineUser\0";
const PSPEMU: &[u8] = b"ScePspemu\0";

static BEGIN_SCENE: Hook = Hook::new();
static END_SCENE: Hook = Hook::new();
static DRAW: Hook = Hook::new();
static SET_FRAGMENT_TEXTURE: Hook = Hook::new();
static DISPLAY_QUEUE_ADD_ENTRY: Hook = Hook::new();
static DMAC_MEMCPY: Hook = Hook::new();
static LCDC_SYNC: Hook = Hook::new();
static WRITE_SHARED_CTRL: Hook = Hook::new();
static EMULATOR_CREATE_THREAD: Hook = Hook::new();
static USER_CREATE_THREAD: Hook = Hook::new();
static COMPAT_INTERRUPT: Hook = Hook::new();
/// The sceCompatInterrupt hook is set (options_screen.rs needs it).
static COMPAT_HOOKED: AtomicBool = AtomicBool::new(false);

/// True if a pause can change hands between Adrenaline's menu and ours
/// (the sceCompatInterrupt hook is set).
pub fn pause_hand_over() -> bool {
    COMPAT_HOOKED.load(Relaxed)
}

/// Sony's picture of the PSP screen (SCE_PSPEMU_FRAMEBUFFER) and the size
/// the loop copies (SCE_PSPEMU_FRAMEBUFFER_SIZE: 512 x 272 RGBA).
const SONY_PICTURE: usize = 0x7400_0000;
const SONY_PICTURE_BYTES: u32 = 512 * 272 * 4;

/// Stock vita2d's pool for per-frame GPU data (vita2d_init: 1 MiB), made
/// by Adrenaline's display thread. Not ours, but the memory budget was
/// measured with the fork, where it was ours (0.5 MiB): the memory plan
/// counts it so the budget stays comparable.
#[no_mangle]
#[used]
pub static nativeres_plan_library_vita2d_pool: u32 = 1024 * 1024;

/// The display thread's GXM context (vita2d's), from its first
/// sceGxmBeginScene; null before.
static CONTEXT: AtomicPtr<Context> = AtomicPtr::new(null_mut());
/// The display thread (AdrenalineDraw), from the same call; 0 before.
static DISPLAY_THREAD: AtomicI32 = AtomicI32::new(0);
/// The texture data Sony's picture is copied into (menu.c `psp_data`),
/// from the loop's first copy; 0 before.
static PSP_DATA: AtomicUsize = AtomicUsize::new(0);
/// This pass shows our picture (`render_frame` said so at BeginScene).
static SHOWING_OURS: AtomicBool = AtomicBool::new(false);
/// The last pass showed Sony's picture (decides the early copy).
static SHOWED_SONY: AtomicBool = AtomicBool::new(true);
/// Sony's picture was copied right after the last LCD sync.
static COPIED_EARLY: AtomicBool = AtomicBool::new(false);
/// The texture set last on unit 0 is Sony's picture (`psp_data`).
static SONY_TEXTURE_SET: AtomicBool = AtomicBool::new(false);
/// The display buffer queued last, and the queued count.
static QUEUED_BUFFER: AtomicU32 = AtomicU32::new(0);
static SWAP_COUNT: AtomicU32 = AtomicU32::new(0);
/// AdrenalineUser created its display thread (InitAdrenaline ran).
static ADRENALINE_STARTED: AtomicBool = AtomicBool::new(false);

/// The display thread's GXM context (null before the loop's first scene).
pub fn context() -> *mut Context {
    CONTEXT.load(Relaxed)
}

/// The display buffer queued last (1024 pixels per row, ABGR; 0 before).
pub fn queued_buffer() -> *const u32 {
    QUEUED_BUFFER.load(Relaxed) as *const u32
}

/// Display buffers queued so far.
pub fn swap_count() -> u32 {
    SWAP_COUNT.load(Relaxed)
}

/// True once Adrenaline has created its display thread.
pub fn adrenaline_started() -> bool {
    ADRENALINE_STARTED.load(Relaxed)
}

fn now() -> u64 {
    sys::now_us()
}

fn on_display_thread() -> bool {
    // Safe: a plain system call.
    let thread = unsafe { sys::sceKernelGetThreadId() };
    thread == DISPLAY_THREAD.load(Relaxed)
}

/// What Adrenaline's shared words say about the PSP screen this pass.
fn adrenaline_screen() -> display_loop::AdrenalineScreen {
    display_loop::AdrenalineScreen {
        pops_mode: adrenaline::pops_mode(),
        draw_native: adrenaline::draw_native(),
        savestate_screen: adrenaline::savestate_screen(),
        home_menu: adrenaline::home_menu(),
        xmb: adrenaline::xmb(),
    }
}

/// A PS1 game, homebrew drawing at the Vita's resolution, a savestate
/// being taken or loaded (the loop draws "Please wait..." then), the
/// PSP's HOME menu (drawn by the PSP's kernel, not in the lists we
/// capture) or the XMB: none of it is ours to draw.
fn not_ours_to_draw() -> bool {
    !display_loop::ours_to_draw(adrenaline_screen())
}

// ------------------------------------------------------------ the loop's timings

/// The loop's switches and timings (were menu.c's): the GAME fps label, the
/// early copy of Sony's picture, when Sony's picture is copied, the draw
/// profile.
pub mod timings {
    use super::*;

    /// Buckets of 1 ms after the LCD sync.
    pub const SONY_TIMING_BUCKETS: usize = 20;
    /// Parts of the loop the draw profile times: our frame, the rest of the
    /// drawing, end scene + swap, the LCD sync.
    pub const DRAW_PROFILE_PARTS: usize = 4;

    /// 0 off (default), 1 the diagnostics (game_fps::DrawStats).
    pub(super) static GAME_FPS_LABEL: AtomicU8 = AtomicU8::new(0);
    pub(super) static SONY_COPY_EARLY: AtomicBool = AtomicBool::new(true);
    pub(super) static LAST_LCD_SYNC_US: AtomicU64 = AtomicU64::new(0);
    pub(super) static SONY_COPY_AFTER_SYNC: [AtomicU32; SONY_TIMING_BUCKETS] = [const { AtomicU32::new(0) }; SONY_TIMING_BUCKETS];
    pub(super) static RENDER_END_AFTER_SYNC: [AtomicU32; SONY_TIMING_BUCKETS] = [const { AtomicU32::new(0) }; SONY_TIMING_BUCKETS];
    pub(super) static DRAW_PROFILE_US: [AtomicU64; DRAW_PROFILE_PARTS] = [const { AtomicU64::new(0) }; DRAW_PROFILE_PARTS];
    pub(super) static DRAW_PROFILE_LOOPS: AtomicU32 = AtomicU32::new(0);

    /// 0 off, 1 the diagnostics (top right).
    pub fn set_game_fps_label(mode: u8) {
        GAME_FPS_LABEL.store(mode.min(1), Relaxed);
    }

    pub fn set_sony_copy_early(on: bool) {
        SONY_COPY_EARLY.store(on, Relaxed);
    }

    /// This pass copied Sony's picture right after its LCD sync (read by
    /// `NativeResRenderFrame`, which comes after the sync).
    pub fn copied_sony_early() -> bool {
        COPIED_EARLY.load(Relaxed)
    }

    /// Process time of the loop's last LCD sync.
    pub fn last_lcd_sync_us() -> u64 {
        LAST_LCD_SYNC_US.load(Relaxed)
    }

    /// Clears the Sony-picture copy and render-end counts.
    pub fn clear_sony_timings() {
        for bucket in 0..SONY_TIMING_BUCKETS {
            SONY_COPY_AFTER_SYNC[bucket].store(0, Relaxed);
            RENDER_END_AFTER_SYNC[bucket].store(0, Relaxed);
        }
    }

    /// (copies, render ends) counted in `bucket` since `clear_sony_timings`.
    pub fn sony_timing(bucket: usize) -> (u32, u32) {
        (SONY_COPY_AFTER_SYNC[bucket].load(Relaxed), RENDER_END_AFTER_SYNC[bucket].load(Relaxed))
    }

    /// Clears the part times.
    pub fn clear_draw_profile() {
        for part in &DRAW_PROFILE_US {
            part.store(0, Relaxed);
        }
        DRAW_PROFILE_LOOPS.store(0, Relaxed);
    }

    /// Loops since `clear_draw_profile`, and the parts' summed times (us).
    pub fn draw_profile() -> (u32, [u64; DRAW_PROFILE_PARTS]) {
        (DRAW_PROFILE_LOOPS.load(Relaxed), core::array::from_fn(|part| DRAW_PROFILE_US[part].load(Relaxed)))
    }

    /// Counts "now" into the 1 ms bucket after the last LCD sync.
    pub(super) fn note_after_sync(histogram: &[AtomicU32; SONY_TIMING_BUCKETS]) {
        let after = now().wrapping_sub(LAST_LCD_SYNC_US.load(Relaxed));
        let bucket = ((after / 1000) as usize).min(SONY_TIMING_BUCKETS - 1);
        histogram[bucket].fetch_add(1, Relaxed);
    }
}

use timings::*;

/// Process times of this pass's points (display thread only): BeginScene
/// entered, our frame drawn, the display's scene ended, the swap queued.
struct Profile {
    start: u64,
    rendered: u64,
    drawn: u64,
    swapped: u64,
}

static PROFILE: SingleThreaded<Profile> = SingleThreaded::new(Profile { start: 0, rendered: 0, drawn: 0, swapped: 0 });

fn profile() -> &'static mut Profile {
    // Safe: only the display thread's hooks use it (each checks the thread
    // or is called by the loop only).
    unsafe { PROFILE.get() }
}

// ----------------------------------------------------------------- the hooks

type BeginScene = unsafe extern "C" fn(
    *mut Context,
    u32,
    *const gxm::RenderTarget,
    *const gxm::ValidRegion,
    *mut gxm::SyncObject,
    *mut gxm::SyncObject,
    *const gxm::ColorSurface,
    *const gxm::DepthStencilSurface,
) -> i32;

/// The display's scene begins: our frame first (in a scene of its own).
#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn begin_scene_hooked(
    context: *mut Context,
    flags: u32,
    target: *const gxm::RenderTarget,
    valid_region: *const gxm::ValidRegion,
    vertex_sync: *mut gxm::SyncObject,
    fragment_sync: *mut gxm::SyncObject,
    color_surface: *const gxm::ColorSurface,
    depth_stencil: *const gxm::DepthStencilSurface,
) -> i32 {
    let start = now();
    CONTEXT.store(context, Relaxed);
    let thread = sys::sceKernelGetThreadId();
    if DISPLAY_THREAD.swap(thread, Relaxed) != thread {
        ext::note_thread(thread);
    }
    let screen = adrenaline_screen();
    if screen.xmb {
        // The game was quit: its last frame is never shown again.
        frame_loop::leave_game();
        crate::options_screen::left_game();
    }
    let drawn_early = DRAWN_EARLY.swap(false, Relaxed);
    frame_loop::return_movie_memory();
    let ours = if !display_loop::ours_to_draw(screen) {
        frame_loop::clear_held_for_textures();
        false
    } else if drawn_early && RENDER_AT_PUBLISH.load(Relaxed) {
        // Drawn during the LCD-sync wait: shown now as it is.
        true
    } else {
        let ours = frame_loop::render_frame();
        if !ours {
            note_after_sync(&RENDER_END_AFTER_SYNC);
        }
        ours
    };
    SHOWING_OURS.store(ours, Relaxed);
    SHOWED_SONY.store(!ours, Relaxed);
    if ours {
        crate::options_screen::first_start(screen.savestate_screen);
    }
    SONY_TEXTURE_SET.store(false, Relaxed);
    let profile = profile();
    profile.start = start;
    profile.rendered = now();
    let next: BeginScene = core::mem::transmute(BEGIN_SCENE.next());
    next(context, flags, target, valid_region, vertex_sync, fragment_sync, color_surface, depth_stencil)
}

type DmacMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, u32) -> i32;

/// The loop's copy of Sony's picture.
unsafe extern "C" fn dmac_memcpy_hooked(target: *mut c_void, source: *const c_void, size: u32) -> i32 {
    if source as usize == SONY_PICTURE && size == SONY_PICTURE_BYTES && on_display_thread() {
        PSP_DATA.store(target as usize, Relaxed);
        if SHOWING_OURS.load(Relaxed) || COPIED_EARLY.swap(false, Relaxed) {
            return 0;
        }
        note_after_sync(&SONY_COPY_AFTER_SYNC);
    }
    let next: DmacMemcpy = core::mem::transmute(DMAC_MEMCPY.next());
    next(target, source, size)
}

type SetFragmentTexture = unsafe extern "C" fn(*mut Context, u32, *const gxm::Texture) -> i32;

unsafe extern "C" fn set_fragment_texture_hooked(context: *mut Context, unit: u32, texture: *const gxm::Texture) -> i32 {
    let next: SetFragmentTexture = core::mem::transmute(SET_FRAGMENT_TEXTURE.next());
    if unit == 0 {
        let data = PSP_DATA.load(Relaxed);
        let sony = data != 0 && !texture.is_null() && gxm::sceGxmTextureGetData(texture) as usize == data;
        SONY_TEXTURE_SET.store(sony, Relaxed);
        // Graphics Filtering "Original" draws nothing Adrenaline's loop could
        // draw into, so menu.rs makes it Bilinear in memory while the
        // renderer is on. Sony's picture, when shown then (no picture of ours
        // yet, HOME popup, movies), must look as with Original
        // (2026-11-23): sampled point-filtered, exactly 2x, every PSP pixel a
        // sharp 2x2 block, not smoothed.
        if sony && crate::menu::installed() && crate::menu::user_filter() == 0 {
            let mut sharp = *texture;
            gxm::sceGxmTextureSetMinFilter(&mut sharp, gxm::TEXTURE_FILTER_POINT);
            gxm::sceGxmTextureSetMagFilter(&mut sharp, gxm::TEXTURE_FILTER_POINT);
            // GXM copies the texture state: a copy on the stack will do.
            return next(context, unit, &sharp);
        }
    }
    next(context, unit, texture)
}

type Draw = unsafe extern "C" fn(*mut Context, u32, u32, *const c_void, u32) -> i32;

/// The quad of Sony's picture becomes ours while ours is shown.
unsafe extern "C" fn draw_hooked(context: *mut Context, primitive: u32, index_format: u32, indices: *const c_void, count: u32) -> i32 {
    if SONY_TEXTURE_SET.swap(false, Relaxed) && SHOWING_OURS.load(Relaxed) {
        targets::present_frame();
        match GAME_FPS_LABEL.load(Relaxed) {
            1 => draw_stats(),
            _ => {}
        }
        return 0;
    }
    let next: Draw = core::mem::transmute(DRAW.next());
    next(context, primitive, index_format, indices, count)
}

type EndScene = unsafe extern "C" fn(*mut Context, *const gxm::Notification, *const gxm::Notification) -> i32;

unsafe extern "C" fn end_scene_hooked(context: *mut Context, vertex: *const gxm::Notification, fragment: *const gxm::Notification) -> i32 {
    let (mut vertex, mut fragment) = (vertex, fragment);
    if context == CONTEXT.load(Relaxed) && on_display_thread() {
        // Our options menu over everything the loop drew.
        crate::options_screen::display_pass();
        profile().drawn = now();
        // Debug hook `SceneKick` 3: notifications of a measuring tool where
        // vita2d passes none.
        let kick = nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::SceneKick, 3, 0) as usize as *const gxm::Notification;
        if !kick.is_null() && vertex.is_null() && fragment.is_null() {
            (vertex, fragment) = (kick, kick.wrapping_add(1));
        }
    }
    let next: EndScene = core::mem::transmute(END_SCENE.next());
    next(context, vertex, fragment)
}

type DisplayQueueAddEntry = unsafe extern "C" fn(*mut gxm::SyncObject, *mut gxm::SyncObject, *const c_void) -> i32;

/// vita2d queues the display buffer just drawn (its callback data's first
/// word is the buffer). GXM belongs to ScePspemu, so the entry goes to
/// Sony's display callback (ScePspemu 0x810734EC, 2026-11-14): it reads only
/// that first word (sceDisplaySetFrameBuf with it, pitch 1024, 960x544,
/// sync 1), so the stack bytes after vita2d's 4-byte data are harmless.
unsafe extern "C" fn display_queue_add_entry_hooked(old: *mut gxm::SyncObject, new: *mut gxm::SyncObject, data: *const c_void) -> i32 {
    let display = on_display_thread();
    if display && !data.is_null() {
        QUEUED_BUFFER.store(*(data as *const u32), Relaxed);
        SWAP_COUNT.fetch_add(1, Relaxed);
    }
    let next: DisplayQueueAddEntry = core::mem::transmute(DISPLAY_QUEUE_ADD_ENTRY.next());
    let result = next(old, new, data);
    if display {
        ext::after_swap();
        profile().swapped = now();
    }
    result
}

/// A frame the capture publishes while the loop sleeps toward the next LCD
/// sync is drawn at once (true, default; debug `renderatpublish 0|1`), not
/// at the next pass's sceGxmBeginScene. A pass that draws a new frame takes
/// longer than one PSP refresh when the CPU render is long (MHF's quest:
/// ~15.6 ms), so its LCD sync waits for the refresh after next and the
/// passes run on every other refresh: a frame published just after one
/// began waited ~20 ms. Such a late pass now sleeps toward the next refresh
/// still ahead (the stock sync polled for it on the CPU) and draws a
/// published frame meanwhile; the next pass shows it. MHF quest, 3 + 3 live
/// runs (2026-11-30): 5.47 -> 4.32 refreshes behind Sony's picture (91 ->
/// 72 ms), fewer 1/3-refresh wobbles, no frame skipped; FF1's field, God
/// of War's gameplay and MTX's title unchanged.
pub static RENDER_AT_PUBLISH: AtomicBool = AtomicBool::new(true);
/// A frame was drawn during the LCD-sync wait and not shown yet.
static DRAWN_EARLY: AtomicBool = AtomicBool::new(false);

/// The PSP's LCD refreshes at 59.94 Hz; sleep until `LCD_SYNC_MARGIN_US`
/// before the next one is due, then let sceCompatLCDCSync wait the rest.
const PSP_LCD_PERIOD_US: u64 = 16_683;
/// The rest left to the stock sync, which polls (debug `lcdmargin <us>`).
/// It has to cover the sleep's wake-up lateness and the refresh estimate's
/// error: a sync called past the refresh polls for the next one, a whole
/// refresh late (a frame held one refresh longer). Measured 2026-12-01
/// (MHF quest, MTX race, FF1 title; ~3,000 sleeps): lateness median
/// 250 us, worst 863 us; refresh estimate within +-262 us. 2500 before:
/// the polling took 6.7-13.2 % of a core, 3.6-7.2 % at 1500; 500 missed
/// refreshes.
pub static LCD_SYNC_MARGIN_US: AtomicU32 = AtomicU32::new(1_500);
/// How many refreshes after the last sync a late pass still draws a
/// published frame at once (`display_loop::after_sync`; debug `latesteps
/// 1-60`).
///
/// With 4 (until 2026-12-25) every second render of ~43 ms (God of War's
/// fight) ended past them, and that pass slept up to a whole refresh with
/// the next frame published: 47.6 ms a new frame. Without the bound 43.7,
/// but the GPU, about as busy, no longer caught up in those sleeps: frames
/// were shown up to 10 ms older. `frames::FRESHER_WITHIN_US` takes that back.
pub static LATE_PASS_STEPS: AtomicU32 = AtomicU32::new(LONG_PASS_STEPS as u32);
/// A pass past `LATE_PASS_STEPS` (if set lower) but within this many
/// refreshes of the last sync sleeps toward the next refresh too, without
/// drawing early; later (a pause) the stock sync waits.
const LONG_PASS_STEPS: u64 = display_loop::LONG_PASS_STEPS;

/// `display_loop::after_sync` with the bound set now.
fn after_sync(since_sync_us: u64) -> AfterSync {
    display_loop::after_sync(since_sync_us, LATE_PASS_STEPS.load(Relaxed))
}
/// Sleep before the stock sync after a long pass (default) instead of
/// letting it poll (false, before 2026-12-01; debug `longsleep 0|1`).
pub static SLEEP_AFTER_LONG_PASS: AtomicBool = AtomicBool::new(true);
/// A frame drawn during the LCD-sync sleep that ends this long past the
/// refresh it slept toward: sleep toward the next refresh instead of the
/// stock sync polling for it (`SLEEP_AFTER_LATE_RENDER`). Within it the
/// refresh may not have come yet (the period's estimate, within +-262 us),
/// so the stock sync waits as before (the most, see `FIT_REFRESH`; debug
/// `lcdguard <us>`; 1000 before
/// 2026-12-01: MHF's quest polled a whole refresh after 4-11 % of its
/// passes).
pub static LATE_RENDER_GUARD_US: AtomicU32 = AtomicU32::new(500);
/// Sleep toward the next refresh after an early render that ran late
/// (default) instead of letting the stock sync poll for it (false, before
/// 2026-12-01).
pub static SLEEP_AFTER_LATE_RENDER: AtomicBool = AtomicBool::new(true);
/// An early render that ran past the refresh it slept toward goes to its
/// pass at once when a newer frame is already published, or comes while
/// it would sleep toward the next refresh (true; debug `newerpass 0|1`),
/// instead of waiting for that refresh (false, before 2026-12-01).
///
/// Why: the next frame can only be drawn after the pass that shows the
/// early-drawn one (drawn before it, its scene would come before that
/// pass's on the GPU). With a render longer than a refresh (MHF's quest,
/// ~18 ms) every frame then waited for the previous one's refresh-aligned
/// pass, and the display stayed in whatever phase it fell into: its frames
/// were drawn 0, ~9 or ~25 ms after their publish, the same in every frame
/// of a run (4.0, 4.75, 5.2-6.0 refreshes behind Sony's picture; nothing
/// brings it back once a slow render pushed it out). The pass needs no
/// refresh: the frame's flip waits for the GPU and the display queue's
/// vblank anyway. And it adds no pass: the refresh this render crossed had
/// none.
pub static PASS_FOR_NEWER_FRAME: AtomicBool = AtomicBool::new(true);
/// How often `PASS_FOR_NEWER_FRAME` went to the pass early (debug `newerpass`).
pub static NEWER_FRAME_PASSES: AtomicU32 = AtomicU32::new(0);
/// The refresh placed by the earliest sync returns (true, default; debug
/// `refreshfit 0|1`) instead of by the last return: a return comes 0-47 us
/// after the refresh in MHF and MTX but up to 235 us in FF1's 60 fps movie
/// (never more than ~15 us before it; measured 2026-12-01). The late-render
/// guard then follows how late the recent returns came (+ `GUARD_PAD_US`,
/// at most `LATE_RENDER_GUARD_US`): ~100 us in MHF's quest, where an early
/// render ending 100-500 us past the refresh let the stock sync poll a
/// whole refresh in up to 40 of 240 passes.
pub static FIT_REFRESH: AtomicBool = AtomicBool::new(true);
/// A PSP refresh in thirds of a us: 16683.333 us (59.94 Hz, measured).
const PSP_LCD_PERIOD_THIRDS: u64 = 50_050;
/// The latest refresh as the earliest returns place it, thirds of a us
/// (0: none yet).
static REFRESH_THIRDS: AtomicU64 = AtomicU64::new(0);
/// How late the recent returns came after it (us), a maximum that decays
/// by 1/256 + 1 us a return (from 500 to ~100 in ~5 s at 60 returns/s).
pub static RETURN_LATE_US: AtomicU32 = AtomicU32::new(0);
const GUARD_PAD_US: u64 = 60;

/// A sync return at `synced` (us): the refresh estimate moves down to it
/// at once if it came earlier than expected, else up by 1/16 of its
/// lateness; the lateness feeds `RETURN_LATE_US`.
fn track_refresh(synced: u64) {
    let now = synced * 3;
    let refresh = REFRESH_THIRDS.load(Relaxed);
    if refresh == 0 || now < refresh || now - refresh > LONG_PASS_STEPS * PSP_LCD_PERIOD_THIRDS {
        REFRESH_THIRDS.store(now, Relaxed);
        RETURN_LATE_US.store(LATE_RENDER_GUARD_US.load(Relaxed), Relaxed);
        return;
    }
    let steps = (now - refresh + PSP_LCD_PERIOD_THIRDS / 2) / PSP_LCD_PERIOD_THIRDS;
    let predicted = refresh + steps * PSP_LCD_PERIOD_THIRDS;
    let late = now as i64 - predicted as i64;
    REFRESH_THIRDS.store(if late < 0 { now } else { predicted + late as u64 / 16 }, Relaxed);
    let late_us = (late.max(0) / 3) as u32;
    let old = RETURN_LATE_US.load(Relaxed);
    RETURN_LATE_US.store(late_us.max(old.saturating_sub(old / 256 + 1)), Relaxed);
}

type LcdcSync = unsafe extern "C" fn() -> i32;

/// sceCompatLCDCSync waits for the PSP side's LCD refresh by polling, so
/// the display thread was busy for the whole wait: ~15 ms of every 16.7 ms
/// with Sony's picture, ~10 ms with ours (2026-11-04). Sleeping until
/// shortly before the refresh is due returns at the same moment with the
/// CPU time free for other threads. A late pass (refresh already due)
/// doesn't sleep. Then, while Sony's picture is shown (movies, loading
/// screens), it is copied right away, as the stock loop's copy right after
/// the sync (a copy after our frame caught the game writing the next movie
/// frame: MTX's intro split across the top).
unsafe extern "C" fn lcdc_sync_hooked() -> i32 {
    let next: LcdcSync = core::mem::transmute(LCDC_SYNC.next());
    if !on_display_thread() {
        return next();
    }
    crate::texture_leftovers::display_pass();
    COPIED_EARLY.store(false, Relaxed);
    let last = LAST_LCD_SYNC_US.load(Relaxed);
    let before = now();
    let fit = FIT_REFRESH.load(Relaxed);
    let refresh = REFRESH_THIRDS.load(Relaxed);
    let mut due = if fit && refresh != 0 { (refresh + PSP_LCD_PERIOD_THIRDS) / 3 } else { last + PSP_LCD_PERIOD_US };
    let at_publish = RENDER_AT_PUBLISH.load(Relaxed);
    let margin = LCD_SYNC_MARGIN_US.load(Relaxed) as u64;
    let past = if last != 0 && due <= before { after_sync(before - last) } else { AfterSync::Paused };
    let late_pass = at_publish && past == AfterSync::Late;
    if late_pass && before - last >= 4 * PSP_LCD_PERIOD_US {
        crate::render_stats::stats().late_step_passes += 1;
    }
    let long_pass = !late_pass && past != AfterSync::Paused && SLEEP_AFTER_LONG_PASS.load(Relaxed);
    if late_pass || long_pass {
        // A late pass (a new frame's takes longer than one refresh): the
        // sync returns at the next refresh still ahead, which the stock
        // sync polls for; sleep (and, a few refreshes on, draw a published
        // frame) until then. The period's estimate stays within the margin
        // over `LONG_PASS_STEPS` (measured 2026-12-01: debug `lcdsync`).
        due += (before - due) / PSP_LCD_PERIOD_US * PSP_LCD_PERIOD_US + PSP_LCD_PERIOD_US;
    }
    if last != 0 && due > before + margin {
        let wake = due - margin;
        let mut drawn_now = false;
        if at_publish && !long_pass && !not_ours_to_draw() {
            frame_loop::let_go_for_fresher();
        }
        // Our frame drawn as soon as it is published (`RENDER_AT_PUBLISH`):
        // in a scene of its own, before the display's, as at BeginScene.
        if at_publish
            && !long_pass
            && !CONTEXT.load(Relaxed).is_null()
            && !not_ours_to_draw()
            && frame_loop::wait_drawing_early((wake - before) as u32) == 1
        {
            let drawn_before = frame_loop::RENDER_END_US.load(Relaxed);
            let ours = frame_loop::render_frame();
            // Drawn: the next pass shows it, never a newer one in its place
            // (a frame drawn just past a refresh waited for the next, and the
            // pass then drew the frame published meanwhile over it).
            if ours && frame_loop::RENDER_END_US.load(Relaxed) != drawn_before {
                DRAWN_EARLY.store(true, Relaxed);
                drawn_now = true;
            }
        }
        let now = now();
        let mut wake = wake;
        // The early render ran past the refresh it slept toward: the stock
        // sync would poll for the next one, a whole refresh of busy CPU
        // (MHF quest: 13.5 ms of every game frame, 40 % of a core). Sleep
        // toward that refresh too; the sync returns at the same moment.
        // Only once the refresh is surely past (`LATE_RENDER_GUARD_US`):
        // closer to it the stock sync may still return at it.
        let mut guard = LATE_RENDER_GUARD_US.load(Relaxed) as u64;
        if fit {
            guard = guard.min(RETURN_LATE_US.load(Relaxed) as u64 + GUARD_PAD_US);
        }
        let late = at_publish && now > due + guard && after_sync(now - last) == AfterSync::Late;
        if late && SLEEP_AFTER_LATE_RENDER.load(Relaxed) {
            let next_due = due + ((now - due) / PSP_LCD_PERIOD_US + 1) * PSP_LCD_PERIOD_US;
            wake = next_due - margin;
        }
        if drawn_now && late && PASS_FOR_NEWER_FRAME.load(Relaxed) {
            // Waits like the sleep below, but a newer frame (already there
            // or published meanwhile) ends it: the pass shows the frame just
            // drawn now, without the sync, and the next hook draws the newer
            // one at once (`PASS_FOR_NEWER_FRAME`).
            // (Adrenaline's loop ignores the sync's result.)
            if crate::frames::wait_for_frame(wake.saturating_sub(now) as u32) == 1 {
                NEWER_FRAME_PASSES.fetch_add(1, Relaxed);
                return 0;
            }
            if wake > now {
                nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::LcdSleep, wake as u32, now as u32);
            }
        } else if wake > now {
            sys::sceKernelDelayThread((wake - now) as u32);
            nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::LcdSleep, wake as u32, now as u32);
        }
    }
    let result = {
        let _hook = nativeres_core::debug_hooks::span(nativeres_core::debug_hooks::Point::LcdSync);
        next()
    };
    let synced = now();
    LAST_LCD_SYNC_US.store(synced, Relaxed);
    track_refresh(synced);

    let profile = profile();
    if profile.start != 0 && profile.swapped >= profile.drawn && profile.drawn >= profile.rendered {
        DRAW_PROFILE_US[0].fetch_add(profile.rendered - profile.start, Relaxed);
        DRAW_PROFILE_US[1].fetch_add(profile.drawn - profile.rendered, Relaxed);
        DRAW_PROFILE_US[2].fetch_add(profile.swapped - profile.drawn, Relaxed);
        DRAW_PROFILE_US[3].fetch_add(synced.saturating_sub(profile.swapped), Relaxed);
        DRAW_PROFILE_LOOPS.fetch_add(1, Relaxed);
    }
    profile.start = 0;

    let data = PSP_DATA.load(Relaxed);
    if data != 0
        && SONY_COPY_EARLY.load(Relaxed)
        && crate::textures::copy_sony_picture_early(SHOWED_SONY.load(Relaxed), frame_loop::held_for_textures())
        && !not_ours_to_draw()
    {
        note_after_sync(&SONY_COPY_AFTER_SYNC);
        sys::sceDmacMemcpy(data as *mut c_void, SONY_PICTURE as *const c_void, SONY_PICTURE_BYTES);
        COPIED_EARLY.store(true, Relaxed);
    }
    result
}

/// SceCtrlDataPsp (16 bytes): only the buttons are touched.
#[repr(C)]
struct CtrlDataPsp {
    time_stamp: u32,
    buttons: u32,
    rest: [u8; 8],
}

type WriteSharedCtrl = unsafe extern "C" fn(*mut CtrlDataPsp) -> i32;

/// The PSP's buttons on their way to the game: the ones pressed from the PC
/// are added. Adrenaline's own hook (main.c) runs after ours: it keeps them,
/// except while its menu is open (then the game sees only PS).
unsafe extern "C" fn write_shared_ctrl_hooked(pad: *mut CtrlDataPsp) -> i32 {
    if !pad.is_null() {
        (*pad).buttons |= ext::injected_buttons();
        // Our options menu takes the buttons (the XMB or a PS1 game, which
        // run on behind it).
        if crate::options_screen::is_open() {
            (*pad).buttons = 0;
        }
    }
    let next: WriteSharedCtrl = core::mem::transmute(WRITE_SHARED_CTRL.next());
    next(pad)
}

type CompatInterrupt = unsafe extern "C" fn(i32) -> i32;

/// KERMIT_VIRTUAL_INTR_IMPOSE_CH1: Adrenaline's request to the PSP side
/// (SendAdrenalineRequest wrote it into psp_cmd just before).
const KERMIT_REQUEST_INTERRUPT: i32 = 9;

/// Adrenaline sends a request: a pause or resume changing hands with our
/// options menu is taken back instead (options_screen.rs, the pause
/// doesn't nest).
unsafe extern "C" fn compat_interrupt_hooked(interrupt: i32) -> i32 {
    let next: CompatInterrupt = core::mem::transmute(COMPAT_INTERRUPT.next());
    if interrupt == KERMIT_REQUEST_INTERRUPT && !crate::options_screen::adrenaline_request(adrenaline::pending_request()) {
        adrenaline::cancel_request();
        return 0;
    }
    next(interrupt)
}

type CreateThread = unsafe extern "C" fn(*const u8, sys::ThreadEntry, i32, u32, u32, i32, *mut c_void) -> SceUID;

unsafe extern "C" fn emulator_create_thread_hooked(
    name: *const u8,
    entry: sys::ThreadEntry,
    priority: i32,
    stack: u32,
    attributes: u32,
    cores: i32,
    options: *mut c_void,
) -> SceUID {
    let next: CreateThread = core::mem::transmute(EMULATOR_CREATE_THREAD.next());
    let thread = next(name, entry, priority, stack, attributes, cores, options);
    ext::note_thread(thread);
    thread
}

/// The name of AdrenalineUser's display thread (InitAdrenaline creates it
/// last, after AdrenalinePowerTick and AdrenalineCompat).
const DISPLAY_THREAD_NAME: &[u8] = b"AdrenalineDraw";

unsafe extern "C" fn user_create_thread_hooked(
    name: *const u8,
    entry: sys::ThreadEntry,
    priority: i32,
    stack: u32,
    attributes: u32,
    cores: i32,
    options: *mut c_void,
) -> SceUID {
    let next: CreateThread = core::mem::transmute(USER_CREATE_THREAD.next());
    let thread = next(name, entry, priority, stack, attributes, cores, options);
    ext::note_thread(thread);
    if !name.is_null() && core::ffi::CStr::from_ptr(name as *const core::ffi::c_char).to_bytes() == DISPLAY_THREAD_NAME {
        ADRENALINE_STARTED.store(true, Relaxed);
    }
    thread
}

// ------------------------------------------------------------ Sony's picture back on the display

/// ScePspemu's sceDisplaySetFrameBuf: called from the GXM display queue's
/// callback for every vita2d buffer of Adrenaline's loop (ours included)
/// when the GPU is done with it, which trails the loop's
/// sceGxmDisplayQueueAddEntry by up to ~110 ms (2026-11-23: two flips came
/// after the loop had stopped). Counted for menu.rs' hand-back.
static SET_FRAME_BUF: Hook = Hook::new();
static LOOP_FLIPS: AtomicU32 = AtomicU32::new(0);

/// The PSP screen's width: ScePspemu's own picture, not vita2d's 960.
const PSP_WIDTH: u32 = 480;

type SetFrameBuf = unsafe extern "C" fn(*const sys::SceDisplayFrameBuf, i32) -> i32;

unsafe extern "C" fn set_frame_buf_hooked(frame: *const sys::SceDisplayFrameBuf, sync: i32) -> i32 {
    let next: SetFrameBuf = core::mem::transmute(SET_FRAME_BUF.next());
    let result = next(frame, sync);
    if result >= 0 && !frame.is_null() && (*frame).width != PSP_WIDTH {
        LOOP_FLIPS.fetch_add(1, Relaxed);
    }
    result
}

/// vita2d's buffers put on the display so far.
pub fn loop_flips() -> u32 {
    LOOP_FLIPS.load(Relaxed)
}

/// Sony's picture (SCE_PSPEMU_FRAMEBUFFER) on the display, as Adrenaline's
/// menu exit puts it there (utils.c `SetPspemuFrameBuffer`): with Original
/// the screen shows it from then on. Only after vita2d's last flip, or that
/// flip covers it again. Returns sceDisplaySetFrameBuf's result.
pub fn show_sony_picture() -> i32 {
    let frame = sys::SceDisplayFrameBuf {
        size: core::mem::size_of::<sys::SceDisplayFrameBuf>() as u32,
        base: SONY_PICTURE as *mut c_void,
        pitch: SONY_PICTURE_PITCH,
        pixel_format: sys::SCE_DISPLAY_PIXELFORMAT_A8B8G8R8,
        width: PSP_WIDTH,
        height: PSP_HEIGHT,
    };
    // Safe: Sony's picture, mapped in this process for the whole session.
    unsafe { sys::sceDisplaySetFrameBuf(&frame, sys::SCE_DISPLAY_SETBUF_NEXTFRAME) }
}

const SONY_PICTURE_PITCH: u32 = 512;
const PSP_HEIGHT: u32 = 272;

/// Sets all hooks (once; AdrenalineUser must be loaded) and logs their ids.
/// Returns (hooks set, hooks tried); each failed one goes to the user log.
pub fn install() -> (usize, usize) {
    // Safe: each hook function has the hooked function's signature and
    // passes the call on through its Hook.
    let ids = unsafe {
        [
            ("sceGxmBeginScene", BEGIN_SCENE.hook_import(ADRENALINE_USER, SCE_GXM_NID, BEGIN_SCENE_NID, begin_scene_hooked as *const c_void)),
            ("sceGxmEndScene", END_SCENE.hook_import(ADRENALINE_USER, SCE_GXM_NID, END_SCENE_NID, end_scene_hooked as *const c_void)),
            (
                "sceGxmSetFragmentTexture",
                SET_FRAGMENT_TEXTURE.hook_import(ADRENALINE_USER, SCE_GXM_NID, SET_FRAGMENT_TEXTURE_NID, set_fragment_texture_hooked as *const c_void),
            ),
            ("sceGxmDraw", DRAW.hook_import(ADRENALINE_USER, SCE_GXM_NID, DRAW_NID, draw_hooked as *const c_void)),
            (
                "sceGxmDisplayQueueAddEntry",
                DISPLAY_QUEUE_ADD_ENTRY.hook_import(
                    ADRENALINE_USER,
                    SCE_GXM_NID,
                    DISPLAY_QUEUE_ADD_ENTRY_NID,
                    display_queue_add_entry_hooked as *const c_void,
                ),
            ),
            ("sceDmacMemcpy", DMAC_MEMCPY.hook_import(ADRENALINE_USER, SCE_DMACMGR_NID, DMAC_MEMCPY_NID, dmac_memcpy_hooked as *const c_void)),
            ("sceCompatLCDCSync", LCDC_SYNC.hook_import(ADRENALINE_USER, SCE_COMPAT_NID, LCDC_SYNC_NID, lcdc_sync_hooked as *const c_void)),
            (
                "sceCompatInterrupt",
                COMPAT_INTERRUPT.hook_import(ADRENALINE_USER, SCE_COMPAT_NID, COMPAT_INTERRUPT_NID, compat_interrupt_hooked as *const c_void),
            ),
            (
                "sceKernelCreateThread",
                USER_CREATE_THREAD.hook_import(ADRENALINE_USER, SCE_LIBKERNEL_NID, CREATE_THREAD_NID, user_create_thread_hooked as *const c_void),
            ),
            (
                "ScePspemu sceCompatWriteSharedCtrl",
                WRITE_SHARED_CTRL.hook_import(PSPEMU, SCE_COMPAT_NID, WRITE_SHARED_CTRL_NID, write_shared_ctrl_hooked as *const c_void),
            ),
            (
                "ScePspemu sceKernelCreateThread",
                EMULATOR_CREATE_THREAD.hook_import(PSPEMU, SCE_LIBKERNEL_NID, CREATE_THREAD_NID, emulator_create_thread_hooked as *const c_void),
            ),
            (
                "ScePspemu sceDisplaySetFrameBuf",
                SET_FRAME_BUF.hook_import(PSPEMU, SCE_DISPLAY_NID, SET_FRAME_BUF_NID, set_frame_buf_hooked as *const c_void),
            ),
        ]
    };
    let mut set = 0;
    for (name, id) in ids {
        render_log::line(format_args!("hook {}: {:08x}\n", name, id));
        if id >= 0 {
            if name == "sceCompatInterrupt" {
                COMPAT_HOOKED.store(true, Relaxed);
            }
            set += 1;
        } else {
            crate::user_log::line(format_args!("ERROR: hook on {} failed ({:08x})", name, id as u32));
        }
    }
    (set, ids.len())
}

// ------------------------------------------------------------ the GAME fps label

/// Two label pictures and their quads, used in turn: the one written is
/// never the one the GPU may still read from the last pass.
/// Room for the diagnostics (STATS_WIDTH x STATS_HEIGHT).
const LABEL_TEXTURE_BYTES: usize = STATS_WIDTH * STATS_HEIGHT * 4;
const LABEL_QUAD_BYTES: usize = 4 * core::mem::size_of::<TextureVertex>();
const LABEL_BLOCK_BYTES: usize = 2 * (LABEL_TEXTURE_BYTES + LABEL_QUAD_BYTES);
#[no_mangle]
#[used]
pub static nativeres_plan_fixed_game_fps_label: u32 = sys::pages(LABEL_BLOCK_BYTES);

/// The label: 2x, white on black, 4 pixels from the top.
const LABEL_Y: f32 = 4.0;
const LABEL_SCALE: f32 = 2.0;
/// The diagnostics: top right, 4 pixels in.
const STATS_RIGHT: f32 = 956.0;

struct Label {
    tried: bool,
    base: *mut u8,
    textures: [gxm::Texture; 2],
    /// The picture/quad in use (0 or 1), None before the first value.
    current: Option<usize>,
    stats: DrawStats,
}

static LABEL: SingleThreaded<Label> = SingleThreaded::new(Label {
    tried: false,
    base: null_mut(),
    textures: [gxm::Texture { control_words: [0; 4] }; 2],
    current: None,
    stats: DrawStats::new(),
});

impl Label {
    fn texture_pixels(&self, index: usize) -> *mut u32 {
        // Safe: inside the block (see LABEL_BLOCK_BYTES).
        unsafe { self.base.add(index * LABEL_TEXTURE_BYTES) as *mut u32 }
    }

    fn quad(&self, index: usize) -> *mut TextureVertex {
        // Safe: as above, after both pictures.
        unsafe { self.base.add(2 * LABEL_TEXTURE_BYTES + index * LABEL_QUAD_BYTES) as *mut TextureVertex }
    }

    fn make(&mut self) -> bool {
        if !self.tried {
            self.tried = true;
            if let Some(block) = gpu_memory::for_gpu(b"NativeResGameFps\0", sys::pages(LABEL_BLOCK_BYTES)) {
                self.base = block.base;
                for index in 0..2 {
                    // Safe: a linear RGBA texture over our block's picture.
                    unsafe {
                        gxm::sceGxmTextureInitLinear(
                            &mut self.textures[index],
                            self.texture_pixels(index) as *const c_void,
                            gxm::TEXTURE_FORMAT_U8U8U8U8_ABGR,
                            STATS_WIDTH as u32,
                            STATS_HEIGHT as u32,
                            0,
                        )
                    };
                }
            }
        }
        !self.base.is_null()
    }

    /// Draws the diagnostics into the other picture and quad, then uses those.
    fn write_stats(&mut self, values: &game_fps::DrawStatsValues) {
        let mut pixels = [0u32; STATS_WIDTH * STATS_HEIGHT];
        let used = game_fps::draw_stats_label(values, &mut pixels);
        let left = STATS_RIGHT - used as f32 * LABEL_SCALE;
        self.show(&pixels, STATS_WIDTH, STATS_HEIGHT, used, left);
    }

    /// `pixels` (`width` x `height`, `used` texels wide) into the other
    /// picture, its quad at (`left`, LABEL_Y), then uses those.
    fn show(&mut self, pixels: &[u32], width: usize, height: usize, used: usize, left: f32) {
        let index = self.current.map_or(0, |current| current ^ 1);
        // Safe: our picture and quad, which the GPU doesn't read now (the
        // other pair is the one in use); rows inside the picture.
        unsafe {
            let texture = self.texture_pixels(index);
            for row in 0..height {
                core::ptr::copy_nonoverlapping(pixels.as_ptr().add(row * width), texture.add(row * STATS_WIDTH), width);
            }
            let right = used as f32 / STATS_WIDTH as f32;
            let bottom = height as f32 / STATS_HEIGHT as f32;
            let quad_width = used as f32 * LABEL_SCALE;
            let quad_height = height as f32 * LABEL_SCALE;
            let corners = [
                (0.0, 0.0, 0.0, 0.0),
                (quad_width, 0.0, right, 0.0),
                (0.0, quad_height, 0.0, bottom),
                (quad_width, quad_height, right, bottom),
            ];
            let quad = self.quad(index);
            for (i, (x, y, u, v)) in corners.into_iter().enumerate() {
                quad.add(i).write(TextureVertex { x: left + x, y: LABEL_Y + y, z: 0.5, w: 1.0, u, v });
            }
        }
        self.current = Some(index);
    }
}

/// Display thread, inside the display's scene, right after our picture:
/// the diagnostics (game_fps::DrawStats), redrawn once a second.
fn draw_stats() {
    // Safe: display thread only.
    let label = unsafe { LABEL.get() };
    if !label.make() {
        return;
    }
    let profile = profile();
    let cpu_us = profile.rendered.saturating_sub(profile.start);
    // The last finished pass's wait in sceGxmDisplayQueueAddEntry.
    let swap_us = if profile.swapped >= profile.drawn { profile.swapped - profile.drawn } else { 0 };
    let shown = targets::SHOWN_FRAME_NUMBER.load(Relaxed);
    if label.stats.pass(now(), shown, cpu_us, swap_us, COMPLETED_FRAME_COUNT.load(Relaxed), REPEATED_FLIPS.load(Relaxed)) {
        if let Some(values) = label.stats.values() {
            label.write_stats(&values);
        }
    }
    let Some(current) = label.current else {
        return;
    };
    // Safe: inside the display's scene; our texture and quad.
    unsafe { targets::draw_quad(&label.textures[current], label.quad(current)) };
}
