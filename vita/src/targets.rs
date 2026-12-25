//! Render targets: one per PSP framebuffer (display thread only).
//!
//! A PSP framebuffer keeps its contents from one frame to the next, and
//! games rely on it: closing Final Fantasy's menu, the game draws only 29 of
//! the menu's ~800 draws per frame on top of what is already there. Drawn
//! straight onto the (cleared) Vita screen, the rest of the menu was missing
//! (black portraits, broken text).
//!
//! So each PSP framebuffer address gets a 960x544 render target that keeps
//! its contents too. A frame is drawn into the target of the framebuffer it
//! shows, in a GXM scene of its own (frame_loop.rs), and the display's scene
//! then copies that target to the screen (`NativeResPresentFrame`). A frame
//! is drawn into its target only once: drawing it again would apply
//! additive draws twice.
//!
//! A scene without a depth/stencil surface drew nothing at all (the target
//! stayed untouched, no error). All targets share one: games clear the depth
//! buffer before 3D drawing, and a frame is drawn in one scene, so only its
//! contents during that scene matter (GXM doesn't keep them).
//!
//! Off-screen framebuffers (core offscreen.rs: drawn into and sampled as a
//! texture by the same frame, NFS UR's trail buffer) get targets of their
//! own (`Targets::offscreen`): PSP pixels at 1:1, as many as the frame
//! samples (core `offscreen::sampled_size`, at most 480x272), in CDRAM, made
//! on first use and made again bigger when a frame samples more. Main memory
//! has no room for more 960x544 targets (2 MiB each; memcheck), and such
//! buffers are blurred glows and trails. CDRAM keeps a reserve for Sony's
//! emulator (`gpu_memory::CDRAM_RESERVE`): without it a game's movie hangs.
//! A frame using one is drawn in several scenes, one per run of draws into
//! the same framebuffer (frame_loop.rs).

use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};

use crate::gpu_memory::{self, GpuBlock};
use crate::gpu_textures::TextureObject;
use crate::render_stats::stats;
use crate::basic_programs::{self, TextureVertex};
use crate::{draw, frame_pool, gxm, movie_memory, render_log, sys, SingleThreaded};
use nativeres_core::debug_hooks::drain;
use nativeres_core::frame_pool::RetiredObjects;
use nativeres_core::lit_tiles::Tiles;

/// Our screen-sized targets hold 16 bits a pixel (565) while the game draws
/// into framebuffers of that format: the programs' results are cut to it
/// anyway (the same pixels), and the GPU's tiles move half the bytes (Need
/// for Speed's race, three scenes of the screen a frame: 28.3 -> 27.0 ms of
/// GPU in the last one, 25.2 -> 26.7 fps). Only in the games listed
/// (`game_quirks::narrow_targets`). Debug `target565`.
pub static NARROW_TARGETS: AtomicBool = AtomicBool::new(false);

/// One of the two screen targets lies in the CDRAM kept for movies
/// (movie_memory.rs) while no movie starts: scenes that load and store the
/// screen and draws that read it then leave main memory alone. The bloom,
/// the presenting pass and the screen's scenes of a paused God of War frame:
/// 146.3 -> 141.4 ms of GPU, every other frame live. Only in the games
/// listed (`game_quirks::screen_in_cdram`). Debug `screencdram`.
pub static SCREEN_CDRAM: AtomicBool = AtomicBool::new(false);

/// Double buffering. Was 3 ("plus one for games that use more"); 2 since
/// 2026-11-05 to save 2 MiB of main memory. A game that draws into more
/// framebuffers makes us reuse a target it used just before: counted in
/// the render statistics (target_evictions) and logged.
pub const TARGET_COUNT: usize = 2;
/// The most scenes per frame a target's render target is made for
/// (`Target::ensure_scenes`); more scenes than that wait for the GPU.
const MAX_SCENES_PER_FRAME: u16 = 4;

/// Makes a GXM render target of `width` x `height` for `scenes` scenes per
/// frame (GXM allocates its driver memory) into `out`; returns
/// sceGxmCreateRenderTarget's result.
pub(crate) fn make_render_target(width: u32, height: u32, scenes: u16, out: &mut *mut gxm::RenderTarget) -> i32 {
    let params = gxm::RenderTargetParams {
        flags: 0,
        width: width as u16,
        height: height as u16,
        scenes_per_frame: scenes,
        multisample_mode: gxm::MULTISAMPLE_NONE,
        multisample_locations: 0,
        driver_mem_block: -1,
    };
    // Safe: valid parameters and out pointer.
    unsafe { gxm::sceGxmCreateRenderTarget(&params, out) }
}
pub const TARGET_WIDTH: u32 = 960;
pub const TARGET_HEIGHT: u32 = 544;
const TARGET_BYTES: u32 = sys::pages((TARGET_WIDTH * TARGET_HEIGHT * 4) as usize);

/// The targets and their shared depth buffer.
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_fixed_render_targets: u32 = (TARGET_COUNT as u32 + 1) * TARGET_BYTES;

/// Off-screen targets: PSP pixels 1:1, at most the PSP's 480x272
/// (`Targets::offscreen_for`). Their draws are mapped onto 480x272 as ever
/// (`draw::set_target_size`); a smaller target holds its top left part.
pub const OFFSCREEN_WIDTH: u32 = 480;
pub const OFFSCREEN_HEIGHT: u32 = 272;
pub const OFFSCREEN_COUNT: usize = nativeres_core::offscreen::MAX_OFFSCREEN;
const OFFSCREEN_BYTES: u32 = (OFFSCREEN_WIDTH * OFFSCREEN_HEIGHT * 4).next_multiple_of(gpu_memory::CDRAM_UNIT);

/// An off-screen target's size for `sampled` (width, height) PSP pixels:
/// whole 32-pixel steps, at least 32, at most 480x272.
fn offscreen_size(sampled: (u32, u32)) -> (u32, u32) {
    let step = |pixels: u32, most: u32| pixels.max(1).next_multiple_of(32).min(most);
    (step(sampled.0, OFFSCREEN_WIDTH), step(sampled.1, OFFSCREEN_HEIGHT))
}

/// The off-screen targets, made only for games that use them, in CDRAM (a
/// pool of its own: memcheck's `cdram` kind).
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_cdram_offscreen_targets: u32 = OFFSCREEN_COUNT as u32 * OFFSCREEN_BYTES;

/// The depth of frames split into two scenes (`SplitDepth`), in CDRAM when
/// it fits beside `CDRAM_RESERVE` (else the shared depth's main memory);
/// given back to off-screen targets that need it.
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_cdram_split_depth: u32 = TARGET_BYTES.next_multiple_of(gpu_memory::CDRAM_UNIT);

/// Indices 0, 1, 2, ... for sceGxmDraw, which always wants an index buffer.
const LINEAR_INDICES: usize = nativeres_core::frame::MAX_VERTICES;
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_fixed_linear_indices: u32 = sys::pages(LINEAR_INDICES * 2);

/// Set to 1 by `NativeResPresentFrame`; whoever watches the shown frames
/// reads and clears it after each swap.
pub static FRAME_DRAWN: AtomicI32 = AtomicI32::new(0);
/// The PSP frame number (`Frame::frame_number`) `NativeResPresentFrame`
/// showed last.
pub static SHOWN_FRAME_NUMBER: AtomicU32 = AtomicU32::new(0);

/// The framebuffers we have targets for, for the capture (capture.rs
/// `display_targets`): textures drawn from a target need no VRAM copy from
/// the PSP plugin. Updated every drawn frame. Room for every target: one left
/// out is asked for as a texture, and as the GE draws it anew every frame, the
/// plugin copies it in the game's thread each time.
pub static DISPLAY_TARGETS: [AtomicU32; ALL_TARGETS] = [const { AtomicU32::new(0) }; ALL_TARGETS];
/// The screen's targets and the off-screen ones.
pub const ALL_TARGETS: usize = TARGET_COUNT + OFFSCREEN_COUNT;

/// Sony's picture of the PSP screen (SCE_PSPEMU_FRAMEBUFFER, as dump_file.rs
/// ORIGINAL_PICTURE): 512 pixels per row, 272 rows, RGBA.
pub const SONY_PICTURE: *const u32 = 0x7400_0000 as *const u32;
pub const SONY_PICTURE_STRIDE: usize = 512;

/// The last `Target::generation` given out.
static GENERATION: AtomicU32 = AtomicU32::new(1);

/// A new `Target::generation`: never 0, nor one given out before.
fn next_generation() -> u32 {
    GENERATION.fetch_add(1, Ordering::Relaxed).wrapping_add(1).max(2)
}

/// The four corners of a quad as a triangle strip.
const STRIP_CORNERS: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
/// The full-screen strip's size.
const VERTEX_BYTES: u32 = core::mem::size_of::<TextureVertex>() as u32;
const QUAD_BYTES: u32 = 4 * VERTEX_BYTES;

pub struct Target {
    /// The PSP framebuffer; 0 = not in use.
    pub psp_address: u32,
    /// `render_count` (frame_loop.rs) when last drawn into or sampled.
    pub last_used: u32,
    /// Of the last frame drawn into it.
    pub frame_number: u32,
    /// Changes whenever its picture may have (a scene drawing into it, made
    /// or cleared). Never 0, unique across targets (`next_generation`).
    pub generation: u32,
    /// New: cleared before the first frame.
    pub needs_clear: bool,
    /// Its size in Vita pixels: 960x544, or up to 480x272 off-screen; 0
    /// until made.
    pub width: u32,
    pub height: u32,
    /// Vita pixels per PSP pixel: 2 on our 960x544 targets, 1 off-screen.
    pixel_scale: u32,
    /// Its memory block (-1 until made).
    block: sys::SceUID,
    /// Its pixels (uncached), RGBA or 565 (`narrow`); null until made.
    pixels: *mut u32,
    /// 16 bits a pixel (565) in the first half of its memory, else 32.
    narrow: bool,
    surface: gxm::ColorSurface,
    render_target: *mut gxm::RenderTarget,
    /// Scenes per frame its render target was made for (`ensure_scenes`).
    scenes: u16,
    /// Only `gxm` is used: for drawing with it.
    pub texture: TextureObject,
    /// The same picture sampled with alpha 1 (format X8U8U8U8_1BGR), for
    /// draws that ignore the texture's alpha (`texture_flags::IGNORE_ALPHA`,
    /// texture function "RGB"): our alpha holds the PSP's stencil values,
    /// which such a draw doesn't see.
    pub opaque_view: TextureObject,
}

const NO_TEXTURE: gxm::Texture = gxm::Texture { control_words: [0; 4] };

const UNUSED_TARGET: Target = Target {
    psp_address: 0,
    last_used: 0,
    frame_number: 0,
    generation: 1,
    needs_clear: false,
    width: 0,
    height: 0,
    pixel_scale: 1,
    block: -1,
    pixels: null_mut(),
    narrow: false,
    surface: gxm::ColorSurface { words: [0; 12] },
    render_target: null_mut(),
    scenes: 0,
    texture: TextureObject::view(NO_TEXTURE),
    opaque_view: TextureObject::view(NO_TEXTURE),
};

impl Target {
    /// Its GPU memory and render target exist.
    pub fn exists(&self) -> bool {
        !self.render_target.is_null()
    }

    /// Makes its memory, colour surface and render target, `width` x
    /// `height`: `offscreen` 1:1 in CDRAM, else one of our 960x544 targets
    /// in main memory; false if it can't be made.
    fn create(&mut self, width: u32, height: u32, offscreen: bool) -> bool {
        if shared_depth().is_null() {
            return false;
        }
        let block = if offscreen {
            gpu_memory::for_gpu_cdram(b"NativeResOffscreenTarget\0", width * height * 4)
        } else {
            gpu_memory::for_gpu(b"NativeResTarget\0", TARGET_BYTES)
        };
        let Some(GpuBlock { uid, base }) = block else {
            return false;
        };
        (self.pixels, self.width, self.height, self.narrow) = (base as *mut u32, width, height, false);
        let mut result = 0;
        let made = self.describe() && {
            result = make_render_target(width, height, 1, &mut self.render_target);
            result >= 0
        };
        if !made {
            render_log::line(format_args!("render target: creation failed: {:08x}\n", result));
            self.render_target = null_mut();
            (self.pixels, self.width, self.height) = (null_mut(), 0, 0);
            // Safe: our block, mapped by for_gpu, used by nothing.
            unsafe {
                gxm::sceGxmUnmapMemory(base as *mut _);
                sys::free_block(uid);
            }
            return false;
        }
        self.block = uid;
        self.pixel_scale = if offscreen { 1 } else { 2 };
        self.scenes = 1;
        self.generation = next_generation();
        true
    }

    /// Its colour surface and texture over its memory, in its format.
    fn describe(&mut self) -> bool {
        self.texture = TextureObject::view(NO_TEXTURE);
        let (color, texture) = if self.narrow {
            (gxm::COLOR_FORMAT_U5U6U5_BGR, gxm::TEXTURE_FORMAT_U5U6U5_BGR)
        } else {
            (gxm::COLOR_FORMAT_A8B8G8R8, gxm::TEXTURE_FORMAT_U8U8U8U8_ABGR)
        };
        // Safe: our block of width x height pixels of 32 bits, valid out pointers.
        unsafe {
            gxm::sceGxmTextureInitLinear(&mut self.texture.gxm, self.pixels as *const _, texture, self.width, self.height, 0);
            gxm::sceGxmColorSurfaceInit(
                &mut self.surface,
                color,
                gxm::COLOR_SURFACE_LINEAR,
                gxm::COLOR_SURFACE_SCALE_NONE,
                gxm::OUTPUT_REGISTER_SIZE_32BIT,
                self.width,
                self.height,
                self.width,
                self.pixels as *mut _,
            ) >= 0
        }
    }

    /// 565 pixels (`narrow`) or RGBA ones from the next scene on; a change
    /// empties it (the PSP's own framebuffer would show its bytes in the
    /// other format). Scenes and draws before keep the description they were
    /// given.
    pub fn set_narrow(&mut self, narrow: bool) {
        if !self.exists() || self.narrow == narrow {
            return;
        }
        self.narrow = narrow;
        self.describe();
        render_log::line(format_args!("target {:08x}: {} bits a pixel\n", self.psp_address, if narrow { 16 } else { 32 }));
        self.needs_clear = true;
        self.generation = next_generation();
    }

    /// The texture format to sample it with, its alpha read as 1 (`opaque`) or not.
    pub fn texture_format(&self, opaque: bool) -> u32 {
        match (self.narrow, opaque) {
            (true, _) => gxm::TEXTURE_FORMAT_U5U6U5_BGR,
            (false, true) => gxm::TEXTURE_FORMAT_X8U8U8U8_1BGR,
            (false, false) => gxm::TEXTURE_FORMAT_U8U8U8U8_ABGR,
        }
    }

    /// A `width` x `height` texture of its part from pixel (x, 0) on.
    fn view(&self, x: u32, width: u32, height: u32, opaque: bool) -> Option<gxm::Texture> {
        let bytes = if self.narrow { 2 } else { 4 };
        let mut texture = NO_TEXTURE;
        // Safe: inside its memory (the callers check the part against its size).
        let made = unsafe {
            let data = (self.pixels as *const u8).add((x * bytes) as usize);
            gxm::sceGxmTextureInitLinearStrided(&mut texture, data as *const _, self.texture_format(opaque), width, height, self.width * bytes)
        };
        (made >= 0).then_some(texture)
    }

    /// One of the off-screen targets (PSP pixels 1:1).
    pub fn is_offscreen(&self) -> bool {
        self.pixel_scale == 1
    }

    /// The PSP pixels it holds (width, height).
    pub fn psp_size(&self) -> (u32, u32) {
        (self.width / self.pixel_scale, self.height / self.pixel_scale)
    }

    /// A texture of its part from PSP x `x` on (a tile of an off-screen
    /// target, core `offscreen::placement`), alpha read or 1 (`opaque`);
    /// None if it isn't made or `x` lies outside.
    pub fn tile_view(&self, x: u32, opaque: bool) -> Option<gxm::Texture> {
        let x = x * self.pixel_scale;
        if self.pixels.is_null() || x >= self.width {
            return None;
        }
        self.view(x, self.width - x, self.height, opaque)
    }

    /// A `width` x `height` texture of its part from PSP x `x` on: a PSP
    /// texture read with its own edges (frame_loop.rs `screen_view`); None
    /// if it isn't made or the part lies outside.
    pub fn cut_view(&self, x: u32, width: u32, height: u32, opaque: bool) -> Option<gxm::Texture> {
        if self.pixels.is_null() || self.pixel_scale != 1 || x + width > self.width || height > self.height {
            return None;
        }
        self.view(x, width, height, opaque)
    }

    /// Frees its render target and memory, to be made again at another size
    /// (the GPU is drained first: earlier scenes may still use them).
    fn destroy(&mut self) {
        if !self.exists() {
            return;
        }
        // Safe: the display thread's context; nothing uses the render target
        // or the memory once the GPU is done, and this target forgets them.
        unsafe {
            gxm::finish(drain::TARGET_DESTROY);
            gxm::sceGxmDestroyRenderTarget(self.render_target);
            gxm::sceGxmUnmapMemory(self.pixels as *mut _);
            sys::free_block(self.block);
        }
        self.render_target = null_mut();
        self.pixels = null_mut();
        self.block = -1;
        self.width = 0;
        self.height = 0;
        self.scenes = 0;
        self.texture = TextureObject::view(NO_TEXTURE);
        self.opaque_view = TextureObject::view(NO_TEXTURE);
    }

    /// Makes its render target take `scenes` scenes per frame (at most
    /// `MAX_SCENES_PER_FRAME`) if it was made for fewer. A render target
    /// drawn in more scenes per frame than it was made for makes each scene
    /// past those wait in sceGxmEndScene until the GPU has finished the
    /// earlier one: God of War's bloom chain draws four targets in two
    /// scenes each, and the display thread waited ~26 ms per frame for the
    /// GPU (2026-11-22). Made for one scene first, because each one more
    /// costs GXM's driver memory (main memory: 480x272 84 -> 124 -> 216 KiB
    /// for 1/2/4 scenes, 960x544 180 -> 284 -> 504 KiB), and most games
    /// draw each target once. The old render target may still be in use by
    /// queued scenes: it is destroyed once the GPU has finished display
    /// frame `render_count` (the current one; `retire_render_target`). The
    /// colour memory stays.
    pub fn ensure_scenes(&mut self, scenes: u32, render_count: u32) {
        let wanted = scenes.min(MAX_SCENES_PER_FRAME as u32) as u16;
        if !self.exists() || wanted <= self.scenes {
            return;
        }
        let mut bigger = null_mut();
        let result = make_render_target(self.width, self.height, wanted, &mut bigger);
        if result < 0 {
            render_log::line(format_args!(
                "render target {:08x}: {} scenes per frame can't be made: {:08x}
",
                self.psp_address, wanted, result
            ));
            self.scenes = MAX_SCENES_PER_FRAME; // not tried again
            return;
        }
        retire_render_target(self.render_target, render_count);
        self.render_target = bigger;
        render_log::line(format_args!(
            "render target {:08x} ({}x{}): {} scenes per frame (was {})
",
            self.psp_address, self.width, self.height, wanted, self.scenes
        ));
        self.scenes = wanted;
    }

    /// Its pixel at Vita screen position (x, y); 0 if it has no memory.
    pub fn pixel(&self, x: usize, y: usize) -> u32 {
        if self.pixels.is_null() || x >= self.width as usize || y >= self.height as usize {
            return 0;
        }
        let at = y * self.width as usize + x;
        // Safe: inside the target's memory (uncached, GPU-written: read as is).
        unsafe {
            if self.narrow {
                nativeres_core::color::rgba_from_5650(core::ptr::read_volatile((self.pixels as *const u16).add(at)))
            } else {
                core::ptr::read_volatile(self.pixels.add(at))
            }
        }
    }
}

/// The screen target `Targets::place_screen` moved.
struct ScreenCdram {
    /// Which of `Targets::targets`.
    index: usize,
    /// The movies' CDRAM it lies in.
    block: GpuBlock,
    /// Its own main memory, kept for the way back.
    main: *mut u32,
}

pub struct Targets {
    pub targets: [Target; TARGET_COUNT],
    /// Off-screen framebuffers' targets (see the module's head).
    pub offscreen: [Target; OFFSCREEN_COUNT],
    /// What `NativeResPresentFrame` shows.
    pub shown: Option<usize>,
    /// The one in the movies' CDRAM (`SCREEN_CDRAM`).
    screen_cdram: Option<ScreenCdram>,
    /// Frames until it is tried again.
    screen_cdram_wait: u32,
    /// Log lines left: targets reused too early, failed scenes.
    eviction_logs: u32,
    begin_logs: u32,
}

/// Debug `rtretire`: 1 (default) = a render target replaced by
/// `Target::ensure_scenes` is destroyed once the GPU has finished the
/// frames that used it; 0 = the GPU is drained at once and it is destroyed
/// then (the old way: Kenka Bancho's train start, the first frame drawn in
/// two scenes, took the display thread 53-57 ms instead of 27-29).
pub static RETIRE_RENDER_TARGETS: AtomicU32 = AtomicU32::new(1);

/// Render targets waiting for the GPU to finish with them.
static RETIRED_RENDER_TARGETS: SingleThreaded<RetiredObjects> = SingleThreaded::new(RetiredObjects::new());

/// Destroys `render_target`, which display frame `render_count` (the
/// current one) no longer draws with, once the GPU has finished that frame
/// (`destroy_finished_render_targets`). At once, after draining the GPU,
/// with the list full or `RETIRE_RENDER_TARGETS` 0.
fn retire_render_target(render_target: *mut gxm::RenderTarget, render_count: u32) {
    // Safe: display thread only.
    let retired = unsafe { RETIRED_RENDER_TARGETS.get() };
    let later = RETIRE_RENDER_TARGETS.load(Ordering::Relaxed) != 0;
    if later && retired.retire(render_target as usize, render_count) {
        return;
    }
    // Safe: the display thread's context; nothing uses the render target
    // once the GPU is done.
    unsafe {
        gxm::finish(drain::TARGET_RETIRE);
        gxm::sceGxmDestroyRenderTarget(render_target);
    }
}

/// Once per display pass: destroys the retired render targets the GPU has
/// finished with (`retire_render_target`).
pub fn destroy_finished_render_targets() {
    // Safe: display thread only.
    let retired = unsafe { RETIRED_RENDER_TARGETS.get() };
    if retired.is_empty() {
        return;
    }
    let finished = frame_pool::newest_finished_frame();
    while let Some(render_target) = retired.take_finished(finished) {
        // Safe: the display thread's context; the GPU has finished every
        // scene that drew with it.
        unsafe { gxm::sceGxmDestroyRenderTarget(render_target as *mut gxm::RenderTarget) };
    }
}

static TARGETS: SingleThreaded<Targets> =
    SingleThreaded::new(Targets {
        targets: [UNUSED_TARGET; TARGET_COUNT],
        offscreen: [UNUSED_TARGET; OFFSCREEN_COUNT],
        shown: None,
        screen_cdram: None,
        screen_cdram_wait: 0,
        eviction_logs: 10,
        begin_logs: 5,
    });

/// The display thread's targets.
///
/// # Safety
/// Display thread only, and only one reference at a time (each entry point
/// takes it once and passes it on).
pub unsafe fn targets() -> &'static mut Targets {
    TARGETS.get()
}

/// `offscreen_depth`'s surfaces, made at first use.
static OFFSCREEN_DEPTH: SingleThreaded<Option<[gxm::DepthStencilSurface; 3]>> = SingleThreaded::new(None);
/// The depth/stencil surface all targets (and the GPU unswizzle) share,
/// made on first use; null if it can't be.
static SHARED_DEPTH: SingleThreaded<Option<gxm::DepthStencilSurface>> = SingleThreaded::new(None);

/// A depth surface with the background depth of a scene that starts from a
/// known depth (`with_background`).
static BACKGROUND_DEPTH: SingleThreaded<gxm::DepthStencilSurface> = SingleThreaded::new(gxm::DepthStencilSurface { words: [0; 5] });

/// Clears a new target's colour in the scene just begun; with a known
/// `start_depth` (`with_background`) without writing depth, which the
/// clear's triangle (at depth 1, GXM's default state) would overwrite.
fn clear_new_target(start_depth: Option<f32>) {
    // Safe: the display thread's context, inside the scene; the caller
    // forgets the GXM state after.
    unsafe {
        if start_depth.is_some() {
            gxm::sceGxmSetFrontDepthWriteEnable(gxm::context(), gxm::DEPTH_WRITE_DISABLED);
        }
        basic_programs::clear_screen();
        if start_depth.is_some() {
            gxm::sceGxmSetFrontDepthWriteEnable(gxm::context(), gxm::DEPTH_WRITE_ENABLED);
        }
    }
}

/// `depth` (null: none), or for a scene starting at depth `start` (core
/// copy_back / depth_carry: what the PSP's depth buffer holds there) a copy
/// of it, the same memory, with that background depth. GXM copies the
/// surface at sceGxmBeginScene, so one copy serves every scene in turn.
fn with_background(depth: *const gxm::DepthStencilSurface, start: Option<f32>) -> *const gxm::DepthStencilSurface {
    match start {
        Some(value) if !depth.is_null() => {
            // Safe: display thread only; `depth` points at a live surface.
            unsafe {
                let surface = BACKGROUND_DEPTH.get();
                *surface = *depth;
                gxm::sceGxmDepthStencilSurfaceSetBackgroundDepth(surface, value);
                surface as *const gxm::DepthStencilSurface
            }
        }
        _ => depth,
    }
}

/// The depth of a frame split into two scenes (`Targets::begin_split_scene`):
/// 32-bit float depth without stencil, stored at the first scene's end
/// (`surfaces[0]`) and loaded at the second's start (`surfaces[1]`);
/// `surfaces[2]` loads and stores (a frame's middle scene of the screen,
/// `Targets::begin_carried_scene`).
///
/// Exact: the GPU tests depth as f32 inside a scene whatever the surface's
/// format, and an f32 store and load gives every value back (an S8D24 store
/// keeps 24 bits: exact only for depths from 0.5 up, as ours are except
/// raw draws past the near plane; a lab on the Vita:
/// one quad drawn twice with depth test EQUAL across the
/// split). No stencil: only the late sky tests GXM's (core `late_sky`; the
/// PSP's stencil is the target's alpha, `draw::stencil_way`), which a frame
/// in several scenes of the screen that share the depth doesn't use.
///
/// In CDRAM when it can have a block of its own there (made on the first
/// split, `CDRAM_RESERVE` kept free): the store and load then cost the GPU
/// ~0.2 ms against ~3 ms in main memory (960x544, MHF running). Otherwise
/// over the shared depth's main memory (nothing is drawn with it between the
/// two scenes), and CDRAM is tried again every `SPLIT_CDRAM_RETRY` frames.
/// Off-screen targets come first: one that can't get CDRAM takes the block
/// back (`release_split_depth`). A frame that carries its depth through
/// several scenes (`Targets::can_carry`) may also borrow the movies' reserve
/// for it (movie_memory.rs): Need for Speed's race, 38.1 -> 36.7 ms of GPU
/// live, 26.1 -> 27.3 fps.
struct SplitDepth {
    surfaces: Option<[gxm::DepthStencilSurface; 3]>,
    cdram: Option<GpuBlock>,
    /// `cdram` is borrowed from the movies' reserve.
    borrowed: bool,
    /// Frames (`can_split` calls) until CDRAM is tried again (0: at the next).
    cdram_wait: u32,
    /// The same for borrowing (`Targets::can_carry` calls).
    borrow_wait: u32,
}

static SPLIT_DEPTH: SingleThreaded<SplitDepth> = SingleThreaded::new(SplitDepth { surfaces: None, cdram: None, borrowed: false, cdram_wait: 0, borrow_wait: 0 });
/// The shared depth's memory (null before `shared_depth` made it).
static SHARED_DEPTH_BASE: SingleThreaded<*mut u8> = SingleThreaded::new(null_mut());
/// Frames (`can_split` calls) between tries for the CDRAM block.
const SPLIT_CDRAM_RETRY: u32 = 300;
/// Frames between tries to borrow it (a try without room is one system call).
const BORROW_RETRY: u32 = 30;

/// Float surfaces with force store / load over `base` (960x544 tiles).
fn split_surfaces(base: *mut u8) -> Option<[gxm::DepthStencilSurface; 3]> {
    let mut float = gxm::DepthStencilSurface { words: [0; 5] };
    // Safe: `base` is a GPU-mapped block of TARGET_BYTES or more (4 bytes per texel).
    let made = unsafe { gxm::sceGxmDepthStencilSurfaceInit(&mut float, gxm::DEPTH_STENCIL_FORMAT_DF32, gxm::DEPTH_STENCIL_SURFACE_TILED, TARGET_WIDTH, base as *mut _, null_mut()) >= 0 };
    if !made {
        return None;
    }
    let (mut store, mut load, mut both) = (float, float, float);
    // Safe: our copies.
    unsafe {
        gxm::sceGxmDepthStencilSurfaceSetForceStoreMode(&mut store, gxm::DEPTH_STENCIL_FORCE_STORE_ENABLED);
        gxm::sceGxmDepthStencilSurfaceSetForceLoadMode(&mut load, gxm::DEPTH_STENCIL_FORCE_LOAD_ENABLED);
        gxm::sceGxmDepthStencilSurfaceSetForceStoreMode(&mut both, gxm::DEPTH_STENCIL_FORCE_STORE_ENABLED);
        gxm::sceGxmDepthStencilSurfaceSetForceLoadMode(&mut both, gxm::DEPTH_STENCIL_FORCE_LOAD_ENABLED);
    }
    Some([store, load, both])
}

/// The split depth's surfaces for the next split frame, CDRAM first (see
/// `SplitDepth`; CDRAM tried again every `SPLIT_CDRAM_RETRY` calls); None
/// without any depth memory. Called once per frame before its scenes
/// (`Targets::can_split`): both scenes then take `current_split_depth`.
/// `borrow`: from the movies' reserve where nothing else is free.
fn split_depth(borrow: bool) -> Option<&'static [gxm::DepthStencilSurface; 3]> {
    shared_depth();
    // Safe: display thread only; the statics never move.
    let (split, shared) = unsafe { (SPLIT_DEPTH.get(), *SHARED_DEPTH_BASE.get()) };
    if split.cdram.is_none() {
        const NAME: &[u8] = b"NativeResSplitDepth\0";
        let mut borrowed = false;
        let mut block = None;
        if split.cdram_wait == 0 {
            split.cdram_wait = SPLIT_CDRAM_RETRY;
            block = gpu_memory::for_gpu_cdram(NAME, TARGET_BYTES);
        } else {
            split.cdram_wait -= 1;
        }
        if borrow && block.is_none() {
            if split.borrow_wait == 0 {
                split.borrow_wait = BORROW_RETRY;
                block = movie_memory::borrow_cdram(NAME, TARGET_BYTES, movie_memory::ALWAYS_FREE);
                borrowed = block.is_some();
            } else {
                split.borrow_wait -= 1;
            }
        }
        if let Some(block) = block {
            match split_surfaces(block.base as *mut u8) {
                Some(surfaces) => {
                    render_log::line(format_args!("split depth: CDRAM ({} KiB CDRAM free now{})\n", crate::blocks::free_cdram() / 1024, if borrowed { ", borrowed" } else { "" }));
                    split.surfaces = Some(surfaces);
                    split.cdram = Some(block);
                    split.borrowed = borrowed;
                }
                // Safe: our block, used by nothing.
                None => unsafe {
                    gxm::sceGxmUnmapMemory(block.base as *mut _);
                    sys::free_block(block.uid);
                    if borrowed {
                        movie_memory::give_back();
                    }
                },
            }
        }
        if split.cdram.is_none() && split.surfaces.is_none() && !shared.is_null() {
            split.surfaces = split_surfaces(shared);
        }
    }
    split.surfaces.as_ref()
}

/// The surfaces `split_depth` last chose.
fn current_split_depth() -> Option<&'static [gxm::DepthStencilSurface; 3]> {
    // Safe: display thread only; the static never moves.
    unsafe { SPLIT_DEPTH.get().surfaces.as_ref() }
}

/// The memory `current_split_depth`'s surfaces store to and load from
/// (960x544 32-bit floats, tiled), or null.
fn current_split_depth_base() -> *const u8 {
    // Safe: display thread only; the statics never move.
    let (split, shared) = unsafe { (SPLIT_DEPTH.get(), *SHARED_DEPTH_BASE.get()) };
    match (&split.surfaces, &split.cdram) {
        (None, _) => null(),
        (Some(_), Some(block)) => block.base as *const u8,
        (Some(_), None) => shared,
    }
}

/// nativeres_depthfill_f with the basic texture vertex program, colour
/// masked off (`Targets::fill_screen_depth`): (tried, program).
static DEPTH_FILL: SingleThreaded<(bool, *mut gxm::FragmentProgram)> = SingleThreaded::new((false, null_mut()));

/// No colour written: the depth fill's blend info.
const NO_COLOUR: gxm::BlendInfo = gxm::BlendInfo::new(0, gxm::BLEND_FUNC_ADD, gxm::BLEND_FACTOR_ONE, gxm::BLEND_FACTOR_ZERO);

/// Gives the split depth's CDRAM block back (an off-screen target or a movie
/// needs the CDRAM); splits use the shared depth's main memory until the next
/// try. No scene of ours is open.
/// The GPU is drained first (a split frame may still read it).
pub fn release_split_depth() -> bool {
    // Safe: display thread only.
    let (split, shared) = unsafe { (SPLIT_DEPTH.get(), *SHARED_DEPTH_BASE.get()) };
    let Some(block) = split.cdram.take() else {
        return false;
    };
    // Safe: the display thread's context; nothing uses the block once the GPU is done.
    unsafe {
        gxm::finish(drain::SPLIT_DEPTH);
        gxm::sceGxmUnmapMemory(block.base as *mut _);
        sys::free_block(block.uid);
    }
    split.surfaces = if shared.is_null() { None } else { split_surfaces(shared) };
    let borrowed = core::mem::take(&mut split.borrowed);
    split.cdram_wait = SPLIT_CDRAM_RETRY * 6;
    split.borrow_wait = BORROW_RETRY;
    if borrowed {
        movie_memory::give_back();
    }
    render_log::line(format_args!("split depth: CDRAM given back{}\n", if borrowed { " to the movies' reserve" } else { " for an off-screen target" }));
    true
}

/// Surfaces to keep an off-screen run's depth in for the next one (store,
/// load, both: `split_surfaces`), in the shared depth's memory: GXM leaves
/// that alone in scenes that don't force a store. None while the split depth
/// itself lies there (no CDRAM for it): the screen's depth is in it.
fn offscreen_depth() -> Option<&'static [gxm::DepthStencilSurface; 3]> {
    // Safe: display thread only; the statics never move, the memory is never freed.
    let (split, shared, own) = unsafe { (SPLIT_DEPTH.get(), *SHARED_DEPTH_BASE.get(), OFFSCREEN_DEPTH.get()) };
    if split.cdram.is_none() || shared.is_null() {
        return None;
    }
    if own.is_none() {
        *own = split_surfaces(shared);
    }
    own.as_ref()
}

pub fn shared_depth() -> *const gxm::DepthStencilSurface {
    // Safe: display thread only; the reference ends in this function.
    let depth = unsafe { SHARED_DEPTH.get() };
    if depth.is_none() {
        // 4 bytes per texel too.
        let Some(GpuBlock { uid, base }) = gpu_memory::for_gpu(b"NativeResTargetDepth\0", TARGET_BYTES) else {
            return null();
        };
        let mut surface = gxm::DepthStencilSurface { words: [0; 5] };
        // Safe: our fresh block; 960x544 are whole tiles, so the stride is
        // the width.
        let made = unsafe {
            gxm::sceGxmDepthStencilSurfaceInit(
                &mut surface,
                gxm::DEPTH_STENCIL_FORMAT_S8D24,
                gxm::DEPTH_STENCIL_SURFACE_TILED,
                TARGET_WIDTH,
                base as *mut _,
                null_mut(),
            ) >= 0
        };
        if !made {
            // Safe: our block, used by nothing.
            unsafe {
                gxm::sceGxmUnmapMemory(base as *mut _);
                sys::free_block(uid);
            }
            return null();
        }
        *depth = Some(surface);
        // Safe: display thread only.
        unsafe { *SHARED_DEPTH_BASE.get() = base as *mut u8 };
    }
    // The static never moves; the surface is never replaced.
    depth.as_ref().map_or(null(), |surface| surface as *const _)
}

/// Indices 0, 1, 2, ... (`LINEAR_INDICES` of them), made on first use; null
/// if there is no memory.
static LINEAR: SingleThreaded<*mut u16> = SingleThreaded::new(null_mut());

pub fn linear_indices() -> *const u16 {
    // Safe: display thread only.
    let indices = unsafe { LINEAR.get() };
    if indices.is_null() {
        let Some(block) = gpu_memory::gpu_input(b"NativeResIndices\0", sys::pages(LINEAR_INDICES * 2)) else {
            return null();
        };
        let words = block.base as *mut u16;
        for i in 0..LINEAR_INDICES {
            // Safe: inside the block.
            unsafe { words.add(i).write(i as u16) };
        }
        *indices = words;
    }
    *indices
}

/// The full-screen strip (4 vertices, texture coordinates 0..1): always
/// the same, so made once in GPU memory; null if there is no memory.
static FULL_QUAD: SingleThreaded<*mut TextureVertex> = SingleThreaded::new(null_mut());

fn full_quad() -> *const TextureVertex {
    // Safe: display thread only.
    let quad = unsafe { FULL_QUAD.get() };
    if quad.is_null() {
        let Some(block) = gpu_memory::gpu_input(b"NativeResFullQuad\0", sys::pages(QUAD_BYTES as usize)) else {
            return null();
        };
        let vertices = block.base as *mut TextureVertex;
        for (i, corner) in STRIP_CORNERS.iter().enumerate() {
            // Safe: inside the block.
            unsafe {
                vertices.add(i).write(TextureVertex {
                    x: corner[0] * TARGET_WIDTH as f32,
                    y: corner[1] * TARGET_HEIGHT as f32,
                    z: 0.5,
                    w: 1.0,
                    u: corner[0],
                    v: corner[1],
                })
            };
        }
        *quad = vertices;
    }
    *quad
}

/// Draws `texture` over the whole scene, 1:1 with point filtering, with
/// the basic texture programs and `fragment` (our copy program writes all
/// four channels as they are). False if nothing could be drawn.
///
/// # Safety
/// Display thread, inside a scene.
unsafe fn draw_full_quad(texture: &gxm::Texture, fragment: *const gxm::FragmentProgram) -> bool {
    let (quad, indices) = (full_quad(), linear_indices());
    if quad.is_null() || indices.is_null() || fragment.is_null() || !basic_programs::use_texture_programs(fragment) {
        return false;
    }
    let context = gxm::context();
    gxm::sceGxmSetFragmentTexture(context, 0, texture);
    gxm::sceGxmSetVertexStream(context, 0, quad as *const _);
    gxm::sceGxmDraw(context, gxm::PRIMITIVE_TRIANGLE_STRIP, gxm::INDEX_FORMAT_U16, indices as *const _, 4);
    true
}

/// Draws `texture` on the 4-vertex strip `quad` (GPU memory, in screen
/// pixels) with the basic texture programs (alpha blending): the GAME fps
/// label.
///
/// # Safety
/// Display thread, inside the display's scene; `quad` mapped for the GPU
/// and not written while the GPU may read it.
pub unsafe fn draw_quad(texture: &gxm::Texture, quad: *const TextureVertex) {
    let indices = linear_indices();
    let Some(basic) = basic_programs::get() else {
        return;
    };
    if indices.is_null() || !basic_programs::use_texture_programs(basic.texture_tint_fragment) {
        return;
    }
    let context = gxm::context();
    gxm::sceGxmSetFragmentTexture(context, 0, texture);
    gxm::sceGxmSetVertexStream(context, 0, quad as *const _);
    gxm::sceGxmDraw(context, gxm::PRIMITIVE_TRIANGLE_STRIP, gxm::INDEX_FORMAT_U16, indices as *const _, 4);
}

impl Targets {
    /// The target that holds PSP framebuffer `psp_address`, if any.
    pub fn find(&self, psp_address: u32) -> Option<usize> {
        self.targets.iter().position(|target| target.exists() && target.psp_address == psp_address)
    }

    /// The target for a PSP framebuffer: its own, or the least recently used
    /// one (cleared first; a target not made yet before any other). None if
    /// none can be made. `render_count`: the frame being drawn.
    pub fn target_for(&mut self, psp_address: u32, render_count: u32) -> Option<usize> {
        if let Some(index) = self.find(psp_address) {
            return Some(index);
        }
        let mut oldest = 0;
        for (index, target) in self.targets.iter().enumerate().skip(1) {
            let current = &self.targets[oldest];
            if !target.exists() || (current.exists() && target.last_used < current.last_used) {
                oldest = index;
            }
        }
        let target = &mut self.targets[oldest];
        if !target.exists() && !target.create(TARGET_WIDTH, TARGET_HEIGHT, false) {
            return None;
        }
        if target.psp_address != 0 && target.last_used.wrapping_add(2) >= render_count {
            stats().target_evictions += 1;
            if self.eviction_logs > 0 {
                self.eviction_logs -= 1;
                render_log::line(format_args!(
                    "render target for {:08x} reused for {:08x}: the game uses more than {} framebuffers\n",
                    target.psp_address, psp_address, TARGET_COUNT
                ));
            }
        }
        target.psp_address = psp_address;
        target.needs_clear = true;
        Some(oldest)
    }

    /// The renderer was off: what the targets hold is out of date.
    pub fn forget(&mut self) {
        for target in self.targets.iter_mut().chain(self.offscreen.iter_mut()) {
            target.psp_address = 0;
        }
        self.shown = None;
    }

    /// The off-screen target of PSP framebuffer `psp_address`, if any.
    pub fn find_offscreen(&self, psp_address: u32) -> Option<usize> {
        self.offscreen.iter().position(|target| target.exists() && target.psp_address == psp_address)
    }

    /// The off-screen target for `psp_address`, holding at least `sampled`
    /// (width, height) PSP pixels (core `offscreen::sampled_size`): its own,
    /// else a free or the least recently used one (cleared first), made in
    /// CDRAM when first needed and made again when too small. None if none
    /// can be made.
    pub fn offscreen_for(&mut self, psp_address: u32, render_count: u32, sampled: (u32, u32)) -> Option<usize> {
        let (width, height) = offscreen_size(sampled);
        let own = self.find_offscreen(psp_address);
        let index = own.unwrap_or_else(|| {
            (0..OFFSCREEN_COUNT)
                .find(|&k| self.offscreen[k].psp_address == 0)
                .unwrap_or_else(|| (0..OFFSCREEN_COUNT).min_by_key(|&k| self.offscreen[k].last_used).unwrap_or(0))
        });
        let target = &mut self.offscreen[index];
        target.last_used = render_count;
        let fits = target.exists() && target.width >= width && target.height >= height;
        if own.is_some() && fits {
            return Some(index);
        }
        if !fits {
            // Made again at the larger of both sizes (its picture is lost).
            let (width, height) = (width.max(target.width), height.max(target.height));
            target.destroy();
            let mut made = target.create(width, height, true);
            if !made && (release_split_depth() || self.release_screen_cdram()) {
                made = self.offscreen[index].create(width, height, true);
            }
            let target = &mut self.offscreen[index];
            if !made {
                target.psp_address = 0;
                if self.begin_logs > 0 {
                    self.begin_logs -= 1;
                    render_log::line(format_args!(
                        "off-screen target for {:08x} ({}x{}): can't be made (CDRAM: {} KiB free)\n",
                        psp_address,
                        width,
                        height,
                        crate::blocks::free_cdram() / 1024
                    ));
                }
                return None;
            }
        }
        let target = &mut self.offscreen[index];
        target.psp_address = psp_address;
        target.needs_clear = true;
        Some(index)
    }

    /// Before a frame shown from `framebuffer` is drawn, no scene open and no
    /// view of a target made yet: its target moves to the movies' CDRAM if
    /// that is free and the game wants it (`SCREEN_CDRAM`).
    pub fn place_screen(&mut self, framebuffer: u32) {
        let wanted = SCREEN_CDRAM.load(Ordering::Relaxed);
        if let Some(lent) = &self.screen_cdram {
            if !wanted {
                self.release_screen_cdram();
            } else {
                stats().screen_cdram_frames += (self.targets[lent.index].psp_address == framebuffer) as u32;
            }
            return;
        }
        if !wanted {
            self.screen_cdram_wait = 0;
            return;
        }
        if self.screen_cdram_wait > 0 {
            self.screen_cdram_wait -= 1;
            return;
        }
        let Some(index) = self.find(framebuffer).filter(|&index| !self.targets[index].narrow) else {
            return;
        };
        self.screen_cdram_wait = BORROW_RETRY;
        // Nothing stays free: God of War's off-screen targets leave exactly
        // the reserve.
        let Some(block) = movie_memory::borrow_cdram(b"NativeResScreenCdram\0", TARGET_BYTES, 0) else {
            return;
        };
        let main = self.targets[index].pixels;
        let moved = self.move_pixels(index, block.base as *mut u32);
        self.screen_cdram = Some(ScreenCdram { index, block, main });
        if moved {
            render_log::line(format_args!("target {:08x}: in the movies' CDRAM\n", framebuffer));
        } else {
            self.release_screen_cdram();
        }
    }

    /// The screen target in the movies' CDRAM goes back to its main memory,
    /// its picture too, and the CDRAM to the reserve. False if none was
    /// there. No scene of ours open; the GPU is drained.
    pub fn release_screen_cdram(&mut self) -> bool {
        let Some(ScreenCdram { index, block, main }) = self.screen_cdram.take() else {
            return false;
        };
        if self.targets[index].pixels != main && !self.move_pixels(index, main) {
            // Its picture is lost: drawn anew.
            let target = &mut self.targets[index];
            target.pixels = main;
            target.describe();
            target.needs_clear = true;
        }
        // Safe: the display thread's context; nothing uses the block once the
        // GPU has made the copy above.
        unsafe {
            gxm::finish(drain::TARGET_DESTROY);
            gxm::sceGxmUnmapMemory(block.base as *mut _);
            sys::free_block(block.uid);
        }
        movie_memory::give_back();
        self.screen_cdram_wait = BORROW_RETRY;
        render_log::line(format_args!("target {:08x}: back in main memory\n", self.targets[index].psp_address));
        true
    }

    /// Target `index` lies at `pixels` (960x544 of 32 bits, mapped) from now
    /// on, what it holds copied there by the GPU, alpha included, after all
    /// scenes submitted so far. False, and nothing changed, if it can't be.
    fn move_pixels(&mut self, index: usize, pixels: *mut u32) -> bool {
        let (copy_program, depth) = (draw::copy_program(), shared_depth());
        let target = &mut self.targets[index];
        let (source, old) = (target.texture.gxm, target.pixels);
        target.pixels = pixels;
        let mut moved = target.describe();
        // (One in no use holds nothing.)
        if moved && target.psp_address != 0 && !target.needs_clear {
            // Safe: the display thread's context, no scene open; the target exists.
            moved = !copy_program.is_null()
                && !depth.is_null()
                && unsafe {
                    let context = gxm::context();
                    gxm::sceGxmBeginScene(context, 0, target.render_target, null(), null_mut(), null_mut(), &target.surface, depth) >= 0 && {
                        let drawn = draw_full_quad(&source, copy_program);
                        gxm::sceGxmEndScene(context, null(), null());
                        drawn
                    }
                };
            draw::forget_gxm_state();
        }
        if !moved {
            target.pixels = old;
            target.describe();
        }
        target.generation = next_generation();
        moved
    }

    /// The off-screen targets of `a` and `b` (either may have none) trade
    /// places: what was `a`'s picture is `b`'s now and the other way round.
    /// A copy the game makes of a framebuffer each frame (core copy_back):
    /// the target drawn last frame keeps that picture as the previous one.
    pub fn swap_offscreen(&mut self, a: u32, b: u32) {
        let (index_a, index_b) = (self.find_offscreen(a), self.find_offscreen(b));
        if let Some(index) = index_a {
            self.offscreen[index].psp_address = b;
        }
        if let Some(index) = index_b {
            self.offscreen[index].psp_address = a;
        }
    }

    /// The target holding PSP framebuffer `psp_address` (ours or an
    /// off-screen one), for drawing with it as a texture.
    pub fn sampled(&mut self, psp_address: u32) -> Option<&mut Target> {
        let display = self.find(psp_address);
        match display {
            Some(index) => Some(&mut self.targets[index]),
            None => self.find_offscreen(psp_address).map(|index| &mut self.offscreen[index]),
        }
    }

    /// Starts a scene drawing into off-screen target `index` (cleared
    /// first if new), with the draws set up for its size and their x 0 at
    /// `origin_x` (a tile, core `offscreen::placement`; else 0)
    /// (`draw::set_target_size`). Before its end the caller sets the size
    /// back to 960x544. `start_depth`: the depth the scene starts with
    /// (core `copy_back::start_depth`); None: GXM's default, 1.
    /// `own`: the depth the last off-screen run left loaded, and this one's
    /// stored for the next (`offscreen_depth`; core `written_depth_links`).
    pub fn begin_offscreen_scene(&mut self, index: usize, render_count: u32, origin_x: u32, start_depth: Option<f32>, own: (bool, bool)) {
        let target = &mut self.offscreen[index];
        target.last_used = render_count;
        target.generation = next_generation();
        let depth = match (offscreen_depth(), own) {
            (Some(surfaces), (true, true)) => &surfaces[2] as *const gxm::DepthStencilSurface,
            (Some(surfaces), (true, false)) => &surfaces[1] as *const gxm::DepthStencilSurface,
            (Some(surfaces), (false, true)) => with_background(&surfaces[0], start_depth),
            _ => with_background(shared_depth(), start_depth),
        };
        // Safe: the display thread's context; a target that exists has the
        // shared depth surface (960 wide, so it covers 480x272).
        let result = unsafe {
            gxm::sceGxmBeginScene(gxm::context(), 0, target.render_target, null(), null_mut(), null_mut(), &target.surface, depth)
        };
        if result < 0 && self.begin_logs > 0 {
            self.begin_logs -= 1;
            render_log::line(format_args!("sceGxmBeginScene (off-screen {:08x}) failed: {:08x}\n", target.psp_address, result));
        }
        draw::forget_gxm_state();
        draw::set_target_size(OFFSCREEN_WIDTH, OFFSCREEN_HEIGHT, target.width, target.height, origin_x);
        if target.needs_clear {
            clear_new_target(start_depth);
            target.needs_clear = false;
            draw::forget_gxm_state();
        }
    }

    /// In an off-screen scene just begun (`begin_offscreen_scene`): its
    /// depth set to the screen's, as the screen's scene before stored it
    /// (`begin_carried_scene` with `store`; the split depth's float
    /// surfaces), one PSP pixel per 2x2 of the screen's (its top left), so
    /// the scene's draws test the depths the screen's draws left, as the
    /// GE's one depth buffer (core `offscreen::shares_screen_depth`; NFS
    /// UR's glow buffer). A full-target quad with nativeres_depthfill_f:
    /// depth replaced, test ALWAYS, colour masked off; only in `tiles` (16x16
    /// PSP pixels, by GXM's region clip: core `lit_tiles`) unless all: the
    /// scene's draws test depth nowhere else (core `Feedback::depth_tiles`).
    /// False if it couldn't be drawn (no split depth, no program): the scene
    /// keeps its own depth.
    pub fn fill_screen_depth(&mut self, tiles: &Tiles) -> bool {
        let base = current_split_depth_base();
        let (quad, indices) = (full_quad(), linear_indices());
        // Safe: display thread only.
        let fill = unsafe { DEPTH_FILL.get() };
        if !fill.0 {
            fill.0 = true;
            let program = basic_programs::gxp(&crate::shaders::nativeres_depthfill_f);
            fill.1 = match basic_programs::register(program) {
                Some(id) => basic_programs::fragment_program(id, &NO_COLOUR, basic_programs::gxp(&crate::shaders::nativeres_texture_v)),
                None => null_mut(),
            };
            if fill.1.is_null() {
                render_log::line(format_args!("depth fill: program not made\n"));
            }
        }
        let Some(basic) = basic_programs::get() else {
            return false;
        };
        if base.is_null() || fill.1.is_null() || quad.is_null() || indices.is_null() {
            return false;
        }
        let mut texture = gxm::Texture { control_words: [0; 4] };
        // Safe: the split depth's memory, mapped for the GPU, 960x544 x 4
        // bytes; a scene is open (the caller's); GXM copies the texture.
        unsafe {
            if gxm::sceGxmTextureInitTiled(&mut texture, base as *const _, gxm::TEXTURE_FORMAT_F32_R, TARGET_WIDTH, TARGET_HEIGHT, 0) < 0 {
                return false;
            }
            gxm::sceGxmTextureSetMinFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
            gxm::sceGxmTextureSetMagFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
            let context = gxm::context();
            gxm::sceGxmSetRegionClip(context, gxm::REGION_CLIP_NONE, 0, 0, 0, 0);
            gxm::sceGxmSetCullMode(context, gxm::CULL_NONE);
            gxm::sceGxmSetFrontDepthBias(context, 0, 0);
            gxm::sceGxmSetFrontDepthFunc(context, gxm::DEPTH_FUNC_ALWAYS);
            gxm::sceGxmSetFrontDepthWriteEnable(context, gxm::DEPTH_WRITE_ENABLED);
            gxm::sceGxmSetVertexProgram(context, basic.texture_vertex);
            gxm::sceGxmSetFragmentProgram(context, fill.1);
            let mut vertex_uniforms = null_mut();
            gxm::sceGxmReserveVertexDefaultUniformBuffer(context, &mut vertex_uniforms);
            gxm::sceGxmSetUniformDataF(vertex_uniforms, basic.texture_wvp, 0, 16, basic_programs::ORTHO.as_ptr());
            gxm::sceGxmSetFragmentTexture(context, 0, &texture);
            gxm::sceGxmSetVertexStream(context, 0, quad as *const _);
            if *tiles == Tiles::ALL {
                gxm::sceGxmDraw(context, gxm::PRIMITIVE_TRIANGLE_STRIP, gxm::INDEX_FORMAT_U16, indices as *const _, 4);
            } else {
                // The target is PSP pixels 1:1: a region-clip tile is a block
                // of 2x2 of ours (`Tiles::blocks`).
                const TILE: u32 = nativeres_core::lit_tiles::TILE as u32;
                for rect in tiles.blocks().rects() {
                    let (left, top) = (rect.x as u32 * TILE, rect.y as u32 * TILE);
                    let (right, bottom) = (left + rect.width as u32 * TILE - 1, top + rect.height as u32 * TILE - 1);
                    gxm::sceGxmSetRegionClip(context, gxm::REGION_CLIP_OUTSIDE, left, top, right, bottom);
                    gxm::sceGxmDraw(context, gxm::PRIMITIVE_TRIANGLE_STRIP, gxm::INDEX_FORMAT_U16, indices as *const _, 4);
                }
                stats().depth_fill_tiles += tiles.blocks().count();
            }
        }
        draw::forget_gxm_state();
        stats().depth_fills += 1;
        true
    }

    /// Starts a scene drawing into target `index` (cleared first if new).
    /// `start_depth`: the depth the scene starts with (core depth_carry);
    /// None: GXM's default, 1.
    pub fn begin_scene(&mut self, index: usize, start_depth: Option<f32>) {
        let target = &mut self.targets[index];
        target.generation = next_generation();
        let depth = with_background(shared_depth(), start_depth);
        // Safe: the display thread's context; a target that exists has the
        // shared depth surface.
        let result = unsafe {
            gxm::sceGxmBeginScene(gxm::context(), 0, target.render_target, null(), null_mut(), null_mut(), &target.surface, depth)
        };
        if result < 0 && self.begin_logs > 0 {
            self.begin_logs -= 1;
            render_log::line(format_args!("sceGxmBeginScene (target {:08x}) failed: {:08x}\n", target.psp_address, result));
        }
        if target.needs_clear {
            clear_new_target(start_depth);
            target.needs_clear = false;
        }
        draw::forget_gxm_state();
    }

    /// Whether a frame can be drawn in two scenes (`begin_split_scene`):
    /// the split depth's surfaces exist (made on the first call, CDRAM
    /// first: `SplitDepth`). Once per frame, before its scenes.
    pub fn can_split() -> bool {
        split_depth(false).is_some()
    }

    /// Whether an off-screen run's depth can be kept for the next one
    /// (`offscreen_depth`).
    pub fn can_keep_offscreen_depth() -> bool {
        offscreen_depth().is_some()
    }

    /// `can_split` for a frame whose scenes of the screen carry the depth
    /// (`begin_carried_scene`): its CDRAM also out of the movies' reserve.
    pub fn can_carry() -> bool {
        split_depth(true).is_some()
    }

    /// Whether the split depth lies in CDRAM now (statistics).
    pub fn split_depth_in_cdram() -> bool {
        // Safe: display thread only; a plain read.
        unsafe { SPLIT_DEPTH.get().cdram.is_some() }
    }

    /// One of the two scenes of a split frame on target `index`
    /// (`frame_loop`, `SCENE_SPLIT`): the first (`second` false: as
    /// `begin_scene`, its depth stored at its end) or the second (`second`
    /// true: the depth loaded, the colour as the first left it, no clear).
    /// Both take the float surfaces (`SplitDepth`; `can_split` first). The
    /// target must take two scenes per frame (`Target::ensure_scenes`).
    pub fn begin_split_scene(&mut self, index: usize, second: bool, start_depth: Option<f32>) {
        // Both scenes take the surfaces `can_split` chose before them.
        let depth = match current_split_depth() {
            Some(surfaces) => &surfaces[second as usize] as *const gxm::DepthStencilSurface,
            None => shared_depth(),
        };
        // The second loads the first's depth.
        let depth = if second { depth } else { with_background(depth, start_depth) };
        let target = &mut self.targets[index];
        target.generation = next_generation();
        // Safe: the display thread's context; GXM copies what it needs.
        let result = unsafe { gxm::sceGxmBeginScene(gxm::context(), 0, target.render_target, null(), null_mut(), null_mut(), &target.surface, depth) };
        if result < 0 && self.begin_logs > 0 {
            self.begin_logs -= 1;
            render_log::line(format_args!("sceGxmBeginScene (split {} {:08x}) failed: {:08x}\n", second as u32, target.psp_address, result));
        }
        if !second && target.needs_clear {
            clear_new_target(start_depth);
            target.needs_clear = false;
        }
        draw::forget_gxm_state();
    }

    /// A scene of the shown framebuffer in a frame drawn in several scenes
    /// (GE order: core `offscreen::depth_carries`) on target `index`: as
    /// `begin_scene`, its depth loaded from the scene of the screen before
    /// (`load`) and stored at its end for a later one (`store`), through the
    /// split depth's float surfaces (`SplitDepth`; `can_split` first, once
    /// for the frame). The PSP's depth buffer lasts the whole frame; GXM's
    /// lasts one scene.
    pub fn begin_carried_scene(&mut self, index: usize, start_depth: Option<f32>, load: bool, store: bool) {
        let depth = match (current_split_depth(), load, store) {
            (Some(surfaces), true, true) => &surfaces[2] as *const gxm::DepthStencilSurface,
            (Some(surfaces), true, false) => &surfaces[1] as *const gxm::DepthStencilSurface,
            (Some(surfaces), false, true) => with_background(&surfaces[0], start_depth),
            _ => with_background(shared_depth(), start_depth),
        };
        let target = &mut self.targets[index];
        target.generation = next_generation();
        // Safe: the display thread's context; GXM copies what it needs.
        let result = unsafe { gxm::sceGxmBeginScene(gxm::context(), 0, target.render_target, null(), null_mut(), null_mut(), &target.surface, depth) };
        if result < 0 && self.begin_logs > 0 {
            self.begin_logs -= 1;
            render_log::line(format_args!("sceGxmBeginScene (carried {}{} {:08x}) failed: {:08x}\n", load as u32, store as u32, target.psp_address, result));
        }
        if !load && target.needs_clear {
            clear_new_target(start_depth);
            target.needs_clear = false;
        }
        draw::forget_gxm_state();
    }

    /// Copies what target `from` holds into target `to` (same size and
    /// format, alpha included: the game's alpha is part of the picture it
    /// samples), in a scene of its own before the frame's. True if submitted.
    pub fn copy(&mut self, from: usize, to: usize) -> bool {
        let copy_program = draw::copy_program();
        // (Display targets only: both 960x544.)
        let depth = shared_depth();
        if copy_program.is_null() || !self.targets[from].exists() || !self.targets[to].exists() || depth.is_null() {
            return false;
        }
        let (source, target) = (&self.targets[from], &self.targets[to]);
        // Safe: both targets exist.
        unsafe {
            let context = gxm::context();
            if gxm::sceGxmBeginScene(context, 0, target.render_target, null(), null_mut(), null_mut(), &target.surface, depth) < 0 {
                return false;
            }
            draw_full_quad(&source.texture.gxm, copy_program);
            gxm::sceGxmEndScene(context, null(), null());
        }
        draw::forget_gxm_state();
        let frame_number = self.targets[from].frame_number;
        let target = &mut self.targets[to];
        target.generation = next_generation();
        target.frame_number = frame_number;
        target.needs_clear = false;
        true
    }

    /// Fills target `index` with Sony's picture of the PSP screen, 2x,
    /// instead of black. For a target a frame samples (MTX's motion blur
    /// keeps up to 95 % of the other framebuffer every frame) that holds
    /// nothing of the game's now: new (renderer just switched on: our
    /// blurred frames faded in from black over seconds) or from before a
    /// savestate load (the old place's picture showed through as a ghost for
    /// seconds). Sony's picture is the frame the PSP shows, the one before
    /// the frame being drawn. CPU writes (once per such event, ~2 MiB
    /// uncached), the GPU drained first.
    pub fn seed_from_sony(&mut self, index: usize, frame_number: u32) {
        let target = &mut self.targets[index];
        if target.pixels.is_null() {
            return;
        }
        // Safe: the display thread's context.
        unsafe { gxm::finish(drain::SEED_FROM_SONY) };
        // Safe: display thread only.
        let row = unsafe { SEED_ROW.get() };
        let width = TARGET_WIDTH as usize;
        for y in 0..TARGET_HEIGHT as usize / 2 {
            for x in 0..width / 2 {
                // Safe: inside Sony's picture (512 x 272 words, mapped).
                let pixel = unsafe { core::ptr::read_volatile(SONY_PICTURE.add(y * SONY_PICTURE_STRIDE + x)) };
                row[2 * x] = pixel;
                row[2 * x + 1] = pixel;
            }
            let mut words = width;
            if target.narrow {
                words = width / 2;
                for x in 0..words {
                    // (Doubled: the same pixel twice.)
                    row[x] = nativeres_core::color::rgba_to_5650(row[2 * x]) as u32 * 0x1_0001;
                }
            }
            // Safe: two rows inside the target's memory.
            unsafe {
                core::ptr::copy_nonoverlapping(row.as_ptr(), target.pixels.add(2 * y * words), words);
                core::ptr::copy_nonoverlapping(row.as_ptr(), target.pixels.add((2 * y + 1) * words), words);
            }
        }
        target.generation = next_generation();
        target.needs_clear = false;
        target.frame_number = frame_number;
        stats().seeded_targets += 1;
    }

    /// Tells the capture which PSP framebuffers have targets
    /// (`DISPLAY_TARGETS`).
    pub fn publish_addresses(&self) {
        let all = self.targets.iter().chain(self.offscreen.iter());
        for (published, target) in DISPLAY_TARGETS.iter().zip(all) {
            let address = if target.exists() { target.psp_address } else { 0 };
            published.store(address, Ordering::Relaxed);
        }
    }
}

/// One doubled row of Sony's picture (`seed_from_sony`).
static SEED_ROW: SingleThreaded<[u32; TARGET_WIDTH as usize]> = SingleThreaded::new([0; TARGET_WIDTH as usize]);

/// Display thread, inside the display's scene: shows the target of the last
/// frame drawn full-screen. Opaque: the target's alpha is the game's, not
/// meant for the screen.
pub fn present_frame() {
    // Safe: the display thread's entry point.
    let targets = unsafe { targets() };
    let Some(shown) = targets.shown else {
        return;
    };
    let target = &targets.targets[shown];
    let copy_program = draw::copy_program();
    let fragment = if copy_program.is_null() { basic_programs::get().map_or(null_mut(), |basic| basic.texture_tint_fragment) } else { copy_program };
    let mut view = target.texture.gxm;
    crate::ext::present_view(targets, &mut view);
    // Safe: inside the display's scene.
    if !unsafe { draw_full_quad(&view, fragment) } {
        return;
    }
    FRAME_DRAWN.store(1, Ordering::Relaxed);
    SHOWN_FRAME_NUMBER.store(target.frame_number, Ordering::Relaxed);
}
