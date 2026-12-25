//! The display thread's part of the renderer: draws a recorded PSP frame at
//! 960x544.
//!
//! Adrenaline's display loop (menu.c) calls `NativeResRenderFrame` once per
//! loop, before its own scene. It takes the newest recorded frame
//! (frames.rs), looks up the frame's textures (textures.rs: decoded into a
//! cache, keyed by description and a hash of the pixel data, so a texture is
//! only decoded again when the game changes it) and draws the frame into the
//! render target of its PSP framebuffer (targets.rs), in a GXM scene of its
//! own: every draw of the frame becomes one sceGxmDraw (draw.rs). The
//! display's scene then shows that target (`NativeResPresentFrame`). PSP
//! coordinates are simply doubled: the PSP screen is 480x272.

use core::ffi::c_void;
use core::ops::Range;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU8, Ordering};

use nativeres_core::black_texels::{self, BlackOutside, TargetContents};
use nativeres_core::debug_hooks::{drain, step, steps};
use nativeres_core::blend::{self, BLEND_ENABLED};
use nativeres_core::display_loop::{self, AfterQuit};
use nativeres_core::copy_back;
use nativeres_core::feedback::Plan;
use nativeres_core::lit_tiles::{Lit, Tiles, LIT_TILES};
use nativeres_core::frame::{draw_flags, test_flags, texture_flags, Draw, Frame, TextureDescriptor, MAX_TEXTURES};
use nativeres_core::covered_tiles::{self, Cover, COVERED_TILES};
use nativeres_core::hidden_draws::{self, HiddenDraws};
use nativeres_core::late_sky::{self, LateSky, Pass};
use nativeres_core::offscreen::{self, DepthFrom, DepthLink};
use nativeres_core::stencil_tiles::{self, STENCIL_TILES};
use nativeres_core::opaque_source::{palette_texture_cutout, palette_texture_lowest_alpha, palette_texture_opaque};
use nativeres_core::texture::ALL_ROWS_OPAQUE;
use nativeres_core::texture::format as texture_format;
use nativeres_core::texture_cache::MAX_RENDER_TARGETS;

use crate::capture::{GPU_TRANSFORM_READY, PICTURE_FRAME_COUNT, set_mip_mode};
use crate::draw::{self, REDRAW_SKIP};
use crate::frames::{acquire_frame, wait_for_frame};

mod early;
pub use early::{wait_drawing_early, CHECK_AHEAD, EARLY_DRAW, EARLY_RECHECK, LIST_PREFETCH, TEXTURE_PREFETCH};
use crate::gpu_textures::TextureObject;
use crate::render_stats::stats;
use crate::targets::{self, Targets, SONY_PICTURE, SONY_PICTURE_STRIDE, TARGET_COUNT, TARGET_HEIGHT, TARGET_WIDTH};
use crate::textures::{self, FrameInfo};
use crate::{ext, frame_pool, gxm, movie_memory, options, palettes, render_log, sys, SingleThreaded};

/// Menu option "NativeRes Texture Filter" (menu.c points at this byte): 0 =
/// as the game asks (mostly nearest, so every texel becomes a hard 2x2 block
/// at 960x544), 1 = always bilinear (softer text and sprites, closer to the
/// upscaled original).
pub static SMOOTH_TEXTURES: AtomicU8 = AtomicU8::new(0);

/// Debug "blacktexels 0|1": draws onto the screen that read only black
/// texels of an off-screen target's part with a blend that then keeps the
/// target (God of War's shadow tiles laid over the ground) leave those
/// triangles out (1, the default; core black_texels),
/// or draw them all (0). The same picture either way.
pub static BLACK_TEXELS: AtomicU8 = AtomicU8::new(1);

/// Debug "blacksources 0|1": a draw into an off-screen target that reads
/// another one counts as painting only where that one's non-black texels
/// land (1, the default; core `black_texels::Source`: God of War's shadow
/// tiles stay known black around their blobs through the game's blur, so
/// `BLACK_TEXELS` leaves more out), or all of its box (0).
/// The same picture either way.
pub static BLACK_SOURCES: AtomicU8 = AtomicU8::new(1);

/// Only these draws of a frame are drawn (count 0 = off), to find which draw makes a part of the picture (pause
/// the game: the frame is redrawn).
pub static DRAW_ONLY_FIRST: AtomicU32 = AtomicU32::new(0);
pub static DRAW_ONLY_COUNT: AtomicU32 = AtomicU32::new(0);

/// A scene's draws are handed to the GPU in this many parts (0 or 1: all
/// at sceGxmEndScene): sceGxmMidSceneFlush after each part but the last, so
/// the GPU's vertex phase works on the draws so far while the display
/// thread still records the rest; only the last part's vertex work and the
/// fragment phase (which needs the whole scene) are left after EndScene.
/// The same draws in the same order: the same picture.
///
/// MHF's quest (frozen frame, ~640 draws): render start ->
/// GPU done 40.1 ms with none, 37.1 / 36.7 / 36.6 / 36.7 with 1 / 2 / 4 / 9
/// flushes. Each flush costs the display thread ~130-160 us and live 19
/// flushes made the GPU ~9 ms slower, hence a few parts per scene (at least
/// `MID_FLUSH_MIN_DRAWS` draws each) rather than a draw interval. Debug
/// `midflush <parts>`, stats `mid_flushes`.
pub static MID_FLUSH_PARTS: AtomicU32 = AtomicU32::new(4);
/// A frame drawn in one scene goes to the GPU as two scenes (`SplitWindow`):
/// SGX shades a scene's tiles only after its sceGxmEndScene, so with one
/// scene the GPU's fragment phase waits for the whole render (MHF quest:
/// ~11 ms of CPU, then ~27 ms of fragments). Ending a first scene early lets
/// its fragments run while the rest is drawn: MHF quest publish -> GPU done
/// 38.2 -> 33.3 ms, MTX race 36.3 -> 32.8 ms. The second
/// scene loads the colour and the depth the first stored: ~0.7 ms more GPU
/// work with the depth in CDRAM (`targets::SplitDepth`; ~3.6 ms in main
/// memory), so it pays only while the GPU would otherwise idle during the
/// render. Same pixels (float depth stored and loaded exactly). 0 = never,
/// 1 = automatic (`split_window`), n >= 2 = at draw n in every such frame (a
/// lab sweep). Debug `splitscene`, stats `split_scenes` / `split_missed`.
pub static SCENE_SPLIT: AtomicU32 = AtomicU32::new(1);
/// A frame whose shown framebuffer is drawn in several scenes (GE order,
/// `draw_runs`) carries its depth from one scene of the screen to the next
/// (core `offscreen::depth_carries`, `Targets::begin_carried_scene`) as the
/// PSP's one depth buffer does (1, default since 2026-12-10: NFS UR's race,
/// the sky dome drawn over the road); 0: each scene starts at its
/// background depth, as before. Debug `scenedepth`; acts at draw time.
pub static SCENE_DEPTH: AtomicU32 = AtomicU32::new(1);
/// A first scene's draws handed to the GPU in parts of this many draws
/// (sceGxmMidSceneFlush) until the split, so its vertex phase runs while
/// the GPU waits for the split (MHF quest: the frame before done ~1.5 ms
/// before the publish, the split ~3.4 ms after it); 0: none (the whole
/// first scene at its EndScene), and only while the GPU has nothing older
/// left (`frame_pool::gpu_idle`). MHF quest: the first
/// scene's vertex phase done 1.6 -> 1.1 ms after the split, the frame on
/// screen (display callback) ~0.4 ms earlier (8 live windows of each), frozen
/// GPU 20.1 -> 19.6 ms for +0.4 ms of display CPU; 128 gained less, 40
/// nothing. Same pixels. Debug `splitflush`.
pub static SPLIT_FIRST_FLUSH: AtomicU32 = AtomicU32::new(64);
/// Automatic split: frames of at least this many draws ...
const SPLIT_MIN_DRAWS: usize = 256;
/// ... split only while the render still to come (estimated from the last
/// frame's loop, pro rata by draws) takes at least this long: the overlap
/// must outweigh what a late split costs (MHF quest: +0.5 ms at 450 of 667
/// draws, +3.7 ms at 600).
const SPLIT_MIN_REST_US: u64 = 5_000;
/// After a frame whose split never came (the GPU still busy with the frame
/// before at the window's end): frames not prepared for one (scene 1 stores
/// its depth for nothing when the split doesn't come).
const SPLIT_BACKOFF_FRAMES: u32 = 8;
/// Debug hook `SceneKick` (core debug_hooks.rs): what is handed to the GPU,
/// and the notifications a measuring tool wants for it (null: none; always
/// null without the hooks).
const KICK_FIRST: u32 = 0;
const KICK_FLUSH: u32 = 1;
const KICK_LAST: u32 = 2;
pub(crate) const KICK_SCENE: u32 = 4;
#[inline(always)]
pub(crate) fn scene_kick(kind: u32, b: u32) -> *const gxm::Notification {
    nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::SceneKick, kind, b) as usize as *const gxm::Notification
}
/// The fragment notification of a `scene_kick` pair (null without one).
#[inline(always)]
pub(crate) fn kick_fragment(kick: *const gxm::Notification) -> *const gxm::Notification {
    if kick.is_null() { null() } else { kick.wrapping_add(1) }
}
/// The fewest draws a part handed over by `MID_FLUSH_PARTS` has.
const MID_FLUSH_MIN_DRAWS: u32 = 64;

/// Draws into the shown framebuffer that a later draw paints over
/// completely (core `hidden_draws`: colour, alpha and the depths that
/// matter) are left out: the same picture, less GPU work (NFS UR's title:
/// its trail composites under an opaque full-screen layer). Only while the
/// shown framebuffer is drawn in one scene (depth doesn't last from one
/// scene to the next) and no `DRAW_ONLY_COUNT` prefix is set. Draws kept
/// only for their depths are drawn depth-only (`draw::draw_depth_only`),
/// and so are those that change no colour (core
/// `hidden_draws::colourless_depth_only`, in any frame).
/// 1 = on (default), 2 = depth-only draws drawn in full, 0 = every draw
/// drawn.
pub static HIDE_DRAWS: AtomicI32 = AtomicI32::new(1);
/// What a frame draws before it clears the depth (God of War's sky) goes in
/// behind the opaque world, only on the pixels that left alone (core
/// `late_sky`): the same picture. 1 = on (default), 0 = at its own place.
/// Debug `latesky`.
pub static LATE_SKY: AtomicBool = AtomicBool::new(true);
/// Our targets' alpha holds the PSP's stencil values only while draws keep
/// it (colour mask RGB, `blend::BLEND_WRITES_ALPHA`), which costs the GPU
/// (MTX race frame 12.3 -> 14.6 ms): so only while the game reads it
/// (`blend::keep_target_alpha`: a target sampled with its alpha, or a
/// destination-alpha blend, within the last 120 frames); otherwise every
/// draw writes alpha as before. 0 never kept, 1 (default) while read, 2
/// always.
pub static ALPHA_MASK: AtomicI32 = AtomicI32::new(1);

/// 1: wait for the GPU after each target scene and count the time in the
/// render statistics' gpu=. Slows rendering down; for measuring only.
/// 2: the GPU drained before the scene too.
pub static MEASURE_GPU: AtomicI32 = AtomicI32::new(0);
/// Debug `scenefinish 1`: wait for the GPU after every scene of our frames,
/// so no two of them are on the GPU at once (slow; for finding glitches).
pub static SCENE_FINISH: AtomicI32 = AtomicI32::new(0);

/// After one of our scenes ended (`SCENE_FINISH`).
pub(crate) fn finish_scene_if_wanted() {
    if SCENE_FINISH.load(Ordering::Relaxed) != 0 {
        // Safe: the display thread's context.
        unsafe { gxm::finish(drain::SCENE_FINISH) };
    }
}
/// Process time (low 32 bits) when the last drawn frame's rendering
/// started / ended, and when `NativeResRenderFrame` was entered.
pub static RENDER_START_US: AtomicU32 = AtomicU32::new(0);
pub static RENDER_END_US: AtomicU32 = AtomicU32::new(0);
/// The running averages of a render's length and of the time from one
/// render's start to the next's (`frames::let_go_for_fresher`).
pub static RENDER_AVERAGE_US: AtomicU32 = AtomicU32::new(0);
pub static DRAWN_EVERY_US: AtomicU32 = AtomicU32::new(0);
pub static LOOP_START_US: AtomicU32 = AtomicU32::new(0);
/// Draws of the last frame drawn.
pub static DRAWN_DRAW_COUNT: AtomicU32 = AtomicU32::new(0);

/// A PSP texture address (0 = off): the texture
/// cache logs every lookup of the textures at that address: cached or not,
/// decoded, waiting, the data hash and the VRAM copy state.
pub static TRACE_TEXTURE: AtomicU32 = AtomicU32::new(0);

/// Make the arenas (once, at the first drawn
/// frame that wants them; never freed, frames may point into them): 1 = 1
/// MiB of main memory, 2 = phycont memory with the raw arena. 2 by default
/// since 2026-11-06.
pub static VERTEX_CACHE_WANTED: AtomicI32 = AtomicI32::new(2);

/// The frames are captured, recorded and taken as
/// always, but not drawn (the game's own picture is shown): tells what our
/// GPU drawing costs the game (2026-11-09: MTX runs ~27 fps while driving
/// with the renderer on, 30 with it off, its own time between GE sync and
/// flip is what grows).
pub static GPU_DRAW: AtomicI32 = AtomicI32::new(1);

/// 1 (default) or 0. MTX Mototrax blends the previous
/// frame's picture over each new one (motion blur, strong in water: 70 %).
/// That framebuffer's target holds the last frame WE drew into it; when the
/// capture skipped the frame before (it records the newest when behind), it
/// is 2+ frames older than the game's and its old picture showed through
/// (ghost hills and sky over the water, slot 8). Then the target the frame
/// draws into, if it holds a newer frame (normally the one 2 back), is
/// copied into the sampled one first: one frame older than the game's
/// instead of 3, 5, ...
pub static STALE_COPY: AtomicI32 = AtomicI32::new(1);

/// `shows_cpu_written_picture` on (1, default) or off.
pub static CPU_PICTURE_CHECK: AtomicU8 = AtomicU8::new(1);

/// 1 (default) or 0. A frame waiting for textures whose held picture is
/// too old (`MAX_HELD_FRAMES`) falls back to Sony's picture only in a pass
/// that copied it right after the sync, else ours is held once more
/// (`display_loop::holds_last_picture`; Kenka Bancho's train start tore).
/// 0: at once, whenever it is copied.
pub static HOLD_FOR_EARLY_COPY: AtomicBool = AtomicBool::new(true);

/// Draw the frame we have once more (paused game, a switch changed what
/// is drawn).
static FORCE_REDRAW: AtomicI32 = AtomicI32::new(0);
/// The last `render_frame` waited for the frame's textures (`Outcome::NotYet`):
/// our last picture was held, and the next pass may fall back to Sony's
/// (`display_loop::sony_copy_point` copies it early then).
static HELD_FOR_TEXTURES: AtomicBool = AtomicBool::new(false);

/// See `HELD_FOR_TEXTURES`.
pub fn held_for_textures() -> bool {
    HELD_FOR_TEXTURES.load(Ordering::Relaxed)
}

/// A pass that doesn't ask `render_frame` (not ours to draw) held nothing.
pub fn clear_held_for_textures() {
    HELD_FOR_TEXTURES.store(false, Ordering::Relaxed);
}

pub fn redraw_paused() {
    FORCE_REDRAW.store(1, Ordering::Relaxed);
}

/// See `NativeResRenderFrame`: a PSP frame comes every 16.7 ms.
const FRAME_DUE_US: u64 = 12_000;
const FRAME_WAIT_US: u32 = 5_000;
/// See `NativeResRenderFrame`: how many PSP frames old our last picture may
/// be to be shown again while a frame waits for textures.
const MAX_HELD_FRAMES: u32 = 2;
/// Frames in a row left out because their textures were rewritten.
const MAX_MOVED_ON_HELD: u32 = 2;
/// Frames taking longer than this are logged (a frame lasts 16.7 ms).
const SLOW_FRAME_US: u64 = 20_000;

/// PSP screen pixels to Vita screen pixels.
const SCALE: f32 = 2.0;

/// What `draw_frame` did.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Drawn,
    /// Not yet: textures missing (try again), or no render target.
    NotYet,
    /// Not to be shown (see `MAX_MOVED_ON_HELD`).
    LeftOut,
}

/// Tiles of off-screen targets read as textures in one frame, at most
/// (God of War in the game: 7).
const TILE_VIEWS: usize = 16;
/// Views of off-screen target textures cut to their own size, a frame
/// (`FrameLoop::screen_view`).
const CUT_VIEWS: usize = 32;

/// Where a frame drawn in one scene may be split into two (`SCENE_SPLIT`,
/// `FrameLoop::split_window`): at the first of draws `first..=last` from
/// which the GPU has finished every earlier frame (`wait_for_gpu`; else at
/// `first`), drawing into target `target`.
#[derive(Clone, Copy)]
struct SplitWindow {
    first: usize,
    last: usize,
    wait_for_gpu: bool,
    target: usize,
}

/// The frame loop's state (display thread only).
pub struct FrameLoop {
    /// Frames drawn (`draw_frame`); the texture cache, palette tables and
    /// render targets count ages in these.
    pub render_count: u32,
    /// A new frame not drawn yet: it waited for textures, or was just
    /// acquired.
    frame_pending: bool,
    arena_tried: bool,
    /// Which recorded frames this thread and the GPU may still read, for the
    /// capture's raw arena and index ring (`raw_arena::report_display_use`).
    display_use: nativeres_core::raw_arena::DisplayUse,
    last_new_frame_us: u64,
    /// The frame shown from Sony's picture (`shows_cpu_written_picture`),
    /// remembered while it stays the newest (paused) so it doesn't flip back.
    cpu_picture_frame: u32,
    last_drawn_frame: u32,
    /// The glow buffer (core feedback) the last frame drawn had, and that
    /// frame's number; the passes the frame drawn now makes up for.
    feedback_frame: (u32, u32),
    feedback_plan: Plan,
    /// Where the glow buffer may hold light (core `lit_tiles`), as its
    /// target was left in the scene of this `Target::generation`.
    lit: Lit,
    lit_generation: u32,
    /// The draw of the scene that adds it onto the screen, if `lit` holds for it.
    glow_onto: Option<usize>,
    last_drawn_us: u64,
    /// The last frame's draw loop, drawn in one target (`SCENE_SPLIT`'s
    /// automatic rule).
    last_loop_us: u64,
    /// Frames left before a split is prepared again (`SPLIT_BACKOFF_FRAMES`).
    split_backoff: u32,
    /// The last two framebuffers frames showed, newest first.
    shown_history: [u32; 2],
    /// The frame whose copy run (core copy_back) is drawn into the copy's
    /// target; a new frame makes that picture the previous one first.
    copy_back_frame: u32,
    /// `draw_runs`: the shown framebuffer's first scene of the frame has begun.
    shown_scene_begun: bool,
    moved_on_held: u32,
    /// `render_count` when the game last read our targets' alpha; 0: never.
    target_alpha_read: u32,
    /// The frame's target alpha, if it is one constant (core target_alpha).
    constant_alpha: Option<u8>,
    /// Log lines left for failed scene ends.
    end_logs: u32,
    /// This frame's textures (ours or a target's; null: none), index
    /// textures' colour tables, waiting flags, texture coordinate scales.
    textures: [*const TextureObject; MAX_TEXTURES],
    palettes: [*const c_void; MAX_TEXTURES],
    waiting: [u8; MAX_TEXTURES],
    uv_scales: [[f32; 2]; MAX_TEXTURES],
    /// The frame's textures that are one of our targets (a picture drawn
    /// this frame: draw.rs `GE_FILTER`).
    from_targets: [bool; MAX_TEXTURES],
    /// Textures of tiles of off-screen targets this frame
    /// (`use_targets_as_textures`).
    tile_views: [TextureObject; TILE_VIEWS],
    /// How many rows from the top of each texture have only opaque texels
    /// (`texture::ALL_ROWS_OPAQUE`: every texel the GPU can sample): index
    /// textures by their colour table's entries (core `opaque_source`),
    /// direct colour ones from the cache (`texture::opaque_rows`); 0 for the
    /// others.
    opaque_rows: [u16; MAX_TEXTURES],
    /// Per texture of the frame: the lowest alpha of any texel the GPU can
    /// sample (index textures: their table, `table_lowest_alphas`; others
    /// 255 when `opaque_rows` is all of them, else 0). For alpha tests that
    /// pass every alpha a draw can have (draw.rs `LOWEST_UNTESTED`).
    lowest_alpha: [u8; MAX_TEXTURES],
    /// Per texture of the frame: an index texture whose colour table has no
    /// alpha but 0 and 255 (core `palette_texture_cutout`).
    cutout: [bool; MAX_TEXTURES],
    /// This frame's draws a later one paints over (`HIDE_DRAWS`), and
    /// whether they are left out (`hiding`: in a frame drawn in runs, within a run)
    /// and depth-only ones drawn so (`depth_only`).
    hidden: HiddenDraws,
    hiding: bool,
    depth_only: bool,
    /// The draw that covers part of the screen: those before it are kept out
    /// (core `covered_tiles`; in any frame).
    cover: Option<Cover>,
    /// What this frame draws before its depth clear, for behind the opaque
    /// world (`LATE_SKY`).
    late_sky: LateSky,
    /// Every coat of a stretch so far came from its world draw's vertex
    /// program (core `late_sky`).
    coats_fit: bool,
    /// The tiles whose stencil a test of this frame reads, where its windows
    /// are drawn by tile (core `stencil_tiles`).
    stencil_tiles: Option<Tiles>,
    /// Where the screen can hold stencil marks (marks.rs).
    marks: crate::marks::Tracker,
    /// The game was quit: its frames still in the handover are never shown.
    after_quit: AfterQuit,
    /// This frame reads the shown framebuffer only from runs into other
    /// framebuffers (core `offscreen::screen_read_only_by_other_runs`):
    /// those draws sample our target of the screen.
    screen_from_target: bool,
    /// What draws into the shown framebuffer read for the frame's textures
    /// from off-screen targets (null: as the other draws, `textures`): the
    /// texture's own part of the target (`cut_views`). Their texture
    /// coordinates run over it 1:1.
    screen_views: [*const TextureObject; MAX_TEXTURES],
    cut_views: [TextureObject; CUT_VIEWS],
    /// What each off-screen target holds, as far as this frame's draws
    /// drawn so far tell (core black_texels): forgotten at every frame's
    /// start and whenever a target is cleared; told of every draw into it.
    contents: [TargetContents; targets::OFFSCREEN_COUNT],
    /// The off-screen target the current scene draws into and its x
    /// origin (a tile), if any.
    scene_offscreen: Option<(usize, i32)>,
    /// For textures with a `screen_views` part: its texels that may not be
    /// black, as the target held it when this scene of the shown
    /// framebuffer began (None: not known; `TargetContents::lit_box`).
    screen_lit: [Option<black_texels::Rect>; MAX_TEXTURES],
    /// The off-screen target each texture reads, if it reads one
    /// (`use_targets_as_textures`): for `contents`, which follow black
    /// texels through draws from one off-screen target into another.
    read_parts: [ReadPart; MAX_TEXTURES],
    /// The last frame drawn was drawn into the shown framebuffer's target
    /// alone (no off-screen runs or target textures): the next
    /// may begin early.
    last_simple: bool,
    /// The scene of a frame the capture still records (early.rs), open.
    early: Option<early::EarlyScene>,
    /// The textures of the frame the capture records, looked up ahead
    /// while no early scene is open (early.rs `prefetch_step`).
    prefetch: Option<early::Prefetch>,
}

/// The part of an off-screen target a texture reads: the target's index
/// (`NONE`: not an off-screen target), the x of the texture's first texel
/// in it and its size, all in PSP pixels (core `black_texels::Source`).
#[derive(Clone, Copy)]
struct ReadPart {
    target: u8,
    x: u16,
    width: u16,
    height: u16,
}

impl ReadPart {
    const NONE: ReadPart = ReadPart { target: u8::MAX, x: 0, width: 0, height: 0 };

    fn of(index: usize, x: u32, target: &targets::Target) -> ReadPart {
        let (width, height) = target.psp_size();
        ReadPart { target: index as u8, x: x as u16, width: width as u16, height: height as u16 }
    }
}

static FRAME_LOOP: SingleThreaded<FrameLoop> = SingleThreaded::new(FrameLoop {
    render_count: 0,
    frame_pending: false,
    arena_tried: false,
    display_use: nativeres_core::raw_arena::DisplayUse::new(),
    last_new_frame_us: 0,
    cpu_picture_frame: u32::MAX,
    last_drawn_frame: 0,
    feedback_frame: (0, 0),
    feedback_plan: Plan::Draw { missed: 0 },
    lit: Lit::UNKNOWN,
    lit_generation: 0,
    glow_onto: None,
    last_drawn_us: 0,
    last_loop_us: 0,
    split_backoff: 0,
    shown_history: [0; 2],
    copy_back_frame: u32::MAX,
    shown_scene_begun: false,
    moved_on_held: 0,
    target_alpha_read: 0,
    constant_alpha: None,
    end_logs: 5,
    textures: [null(); MAX_TEXTURES],
    palettes: [null(); MAX_TEXTURES],
    waiting: [0; MAX_TEXTURES],
    uv_scales: [[1.0; 2]; MAX_TEXTURES],
    from_targets: [false; MAX_TEXTURES],
    tile_views: [const { TextureObject::view(gxm::Texture { control_words: [0; 4] }) }; TILE_VIEWS],
    opaque_rows: [0; MAX_TEXTURES],
    lowest_alpha: [0; MAX_TEXTURES],
    cutout: [false; MAX_TEXTURES],
    hidden: HiddenDraws::new(),
    hiding: false,
    depth_only: false,
    cover: None,
    late_sky: LateSky::NONE,
    coats_fit: true,
    stencil_tiles: None,
    marks: crate::marks::Tracker::NEW,
    after_quit: AfterQuit::new(),
    screen_from_target: false,
    screen_views: [null(); MAX_TEXTURES],
    cut_views: [const { TextureObject::view(gxm::Texture { control_words: [0; 4] }) }; CUT_VIEWS],
    contents: [TargetContents::UNKNOWN; targets::OFFSCREEN_COUNT],
    scene_offscreen: None,
    screen_lit: [None; MAX_TEXTURES],
    read_parts: [ReadPart::NONE; MAX_TEXTURES],
    last_simple: false,
    early: None,
    prefetch: None,
});

/// True if the GE can have drawn framebuffer `psp_address` (physical, see
/// capture.rs). The GE only renders into VRAM (0x04000000, 2 MiB, plus its
/// mirrors up to 0x04800000): a framebuffer in main RAM was written by the
/// CPU, e.g. MTX Mototrax's logo movies. We have nothing drawn for it.
fn is_ge_framebuffer(psp_address: u32) -> bool {
    (0x0400_0000..0x0480_0000).contains(&psp_address)
}

fn now() -> u64 {
    sys::now_us()
}

/// Before a frame is drawn early: `frames::let_go_for_fresher`. (Not with a
/// frame begun while it was recorded: that one is as new as can be.)
pub fn let_go_for_fresher() {
    // Safe: display thread; the reference ends with this call.
    let state = unsafe { FRAME_LOOP.get() };
    if state.early.is_none() {
        let next = state.render_count.wrapping_add(1);
        let (render, drawn_every) = (RENDER_AVERAGE_US.load(Ordering::Relaxed), DRAWN_EVERY_US.load(Ordering::Relaxed));
        crate::frames::let_go_for_fresher(render, drawn_every, || frame_pool::fence_frame(next));
    }
}

/// Display thread, after vita2d_pool_reset and before the display's scene
/// (vita2d_start_drawing): draws a new frame into the render target of its
/// PSP framebuffer, in a GXM scene of its own. Returns 1 if
/// `NativeResPresentFrame` should be used this time, 0 (renderer off, no
/// frame yet, or this frame falls back to the game's own picture) if not.
pub fn render_frame() -> bool {
    // Safe: the display thread's entry point; both references are passed
    // down, never taken again below.
    let (state, targets) = unsafe { (FRAME_LOOP.get(), targets::targets()) };
    step(steps::WAIT, 0);
    let shown = state.render_frame(targets);
    // A frame begun early that this pass didn't finish (not drawn after
    // all): its scene ends before the display's own.
    state.abandon_early(targets, early::Abandon::NotDrawn);
    step(steps::OUTSIDE, 0);
    shown
}

/// Display thread, at the start of each display pass, whatever it shows: CDRAM
/// a starting movie waits for is given back (movie_memory.rs). Not while a
/// frame begun early has its scene open: the next pass, then.
pub fn return_movie_memory() {
    // Safe: the display thread, as `render_frame`.
    let (state, targets) = unsafe { (FRAME_LOOP.get(), targets::targets()) };
    if state.early.is_none() {
        movie_memory::display_pass(targets);
    }
}

/// Display thread, while the PSP runs its XMB (the game was quit): what
/// the targets hold is the quit game's, never to be shown again (the next
/// game's start showed it until its first frame of ours).
pub fn leave_game() {
    // Safe: the display thread, as `render_frame`.
    let (state, targets) = unsafe { (FRAME_LOOP.get(), targets::targets()) };
    targets.forget();
    movie_memory::leave_game(targets);
    state.frame_pending = false;
    // The frame waiting in the handover is the quit game's too (published
    // while the HOME menu was open): taken now, so only the next game's
    // frames are new (display_loop::AfterQuit).
    let mut is_new = 0;
    // Safe: display thread; a valid out pointer. The frame isn't used.
    let _ = unsafe { acquire_frame(&mut is_new) };
    state.after_quit.quit();
}

impl FrameLoop {
    fn render_frame(&mut self, targets: &mut Targets) -> bool {
        HELD_FOR_TEXTURES.store(false, Ordering::Relaxed);
        if ext::before_render(self, targets) {
            return false;
        }

        LOOP_START_US.store(now() as u32, Ordering::Relaxed);
        targets::destroy_finished_render_targets();
        // Distant textures (options.rs) to the capture (texture::MIP_MODE).
        set_mip_mode(options::mip_mode() as u32);
        if options::renderer_enabled() == 0 {
            targets.forget();
            self.frame_pending = false;
            // The frame recorded while the renderer was switched off (its
            // last one, published after the switch) is taken now: else the
            // first acquire after switching on hands it out as new, and with
            // the game paused under Adrenaline's menu that old picture stayed
            // until the menu closed (issue #1 follow-up, 2026-11-22). A game
            // paused all along still gets its frame back (`newest` below).
            let mut is_new = 0;
            // Safe: display thread; a valid out pointer. The frame isn't used.
            let _ = unsafe { acquire_frame(&mut is_new) };
            return false;
        }
        // Our programs before the first frame (see draw::make_programs),
        // then the vertex cache's arena, once asked for.
        draw::make_programs();
        let arenas_wanted = VERTEX_CACHE_WANTED.load(Ordering::Relaxed);
        if arenas_wanted != 0 && !self.arena_tried && GPU_TRANSFORM_READY.load(Ordering::Acquire) != 0 {
            self.arena_tried = true;
            draw::make_arenas(arenas_wanted == 2);
        }
        // The display loop runs at the Vita's refresh, and a PSP frame
        // finishes capturing at varying times within it. Finishing just after
        // the loop looked meant showing the last picture again and then
        // skipping that frame (judder at a steady 60 fps). So when a frame is
        // due but not there yet, wait a little for it: it is shown as soon as
        // it exists, never later. Not waiting longer leaves time to draw it
        // before the refresh.
        if now().wrapping_sub(self.last_new_frame_us) > FRAME_DUE_US {
            wait_for_frame(FRAME_WAIT_US);
        }
        // The GPU first catches up (frame_pool.rs `fence_frame`), and only
        // then the newest recorded frame is taken: its vertices in PSP RAM
        // (zero copy) are read by the GPU right after we submit it, before
        // the game rewrites them. Waiting after taking it (God of War's
        // gameplay: 0.4-1 s of GPU per frame) let the GPU read them hundreds
        // of ms late: giant flat-coloured triangles (2026-11-24).
        // (A frame begun early was fenced when it began: the next render
        // count is past it.)
        if self.early.is_none() {
            frame_pool::fence_frame(self.render_count.wrapping_add(1));
        }
        let mut is_new = 0;
        // Safe: display thread; a valid out pointer.
        let frame = unsafe { acquire_frame(&mut is_new) };
        let is_new = is_new != 0;
        if is_new {
            self.last_new_frame_us = now();
        }
        // Safe: the frame handover keeps the frame until the next acquire.
        let Some(frame) = (unsafe { frame.as_ref() }) else {
            return false;
        };
        self.report_display_use(frame, is_new);
        if !self.after_quit.may_show(is_new) {
            // The quit game's last frame: the next game's start shows its
            // own picture until its first frame of ours.
            self.frame_pending = false;
            return false;
        }
        if GPU_DRAW.load(Ordering::Relaxed) == 0 {
            self.frame_pending = false;
            return false;
        }
        if !is_ge_framebuffer(frame.shown_framebuffer) {
            // CPU-drawn picture (movie): the game's own, upscaled. Our
            // targets stay as they are for when the game draws with the GE
            // again.
            if is_new {
                stats().cpu_frames += 1;
            }
            self.frame_pending = false;
            return false;
        }
        if targets::linear_indices().is_null() || !textures::ready() {
            return false; // no memory for the indices or the staging buffer
        }
        if ext::before_draw(self, targets, frame) {
            return targets.shown.is_some();
        }

        // Nothing of ours shown yet (renderer just switched on): draw the
        // frame we have even if it isn't new, if the game hasn't shown
        // another since (it is paused: we would otherwise only ever show
        // the game's own picture).
        let newest = frame.frame_number.wrapping_add(1) == PICTURE_FRAME_COUNT.load(Ordering::Acquire);
        self.frame_pending |= is_new || (targets.shown.is_none() && newest);
        if FORCE_REDRAW.swap(0, Ordering::Relaxed) != 0 {
            self.frame_pending = true;
        }
        // A picture the CPU wrote under few draws (MTX's loading screens):
        // Sony's picture for this frame, as for movies. Remembered while
        // the frame stays the newest (paused), so it doesn't flip back.
        if self.frame_pending && shows_cpu_written_picture(frame, targets) {
            self.cpu_picture_frame = frame.frame_number;
            stats().cpu_frames += 1;
            self.frame_pending = false;
            return false;
        }
        if !self.frame_pending && frame.frame_number == self.cpu_picture_frame {
            return false;
        }
        if self.frame_pending {
            match self.draw_frame(targets, frame) {
                Outcome::LeftOut => {
                    // Can't be drawn as the GE drew it (textures rewritten
                    // since): not shown; our last picture stays until the
                    // next frame.
                    self.frame_pending = false;
                    return targets.shown.is_some();
                }
                Outcome::NotYet => {
                    // Textures not there in time (new ones past the work
                    // deadline, a VRAM copy one flip away): keep showing our
                    // last picture, as for a late frame. Showing the game's
                    // own picture instead switched to the upscaled original
                    // for a frame, a visible glitch when Final Fantasy's
                    // battles appear. If our last picture is old (renderer
                    // just switched on, savestate loaded), the game's, once
                    // this pass copied it right after the sync (a copy
                    // after this step can tear).
                    HELD_FOR_TEXTURES.store(true, Ordering::Relaxed);
                    let copied_early = !HOLD_FOR_EARLY_COPY.load(Ordering::Relaxed) || crate::display_hooks::timings::copied_sony_early();
                    return targets.shown.is_some_and(|shown| {
                        let age = frame.frame_number.wrapping_sub(targets.targets[shown].frame_number);
                        nativeres_core::display_loop::holds_last_picture(age, MAX_HELD_FRAMES, copied_early)
                    });
                }
                Outcome::Drawn => {
                    self.frame_pending = false;
                }
            }
        }
        targets.shown.is_some()
    }

    /// Tells the capture which recorded frames are still read here or on
    /// the GPU: `frame` (just taken, drawn or shown again) and those of the
    /// drawings the GPU hasn't finished. Their raw runs and index runs stay
    /// put; the older ones' room is free again (`raw_arena::protection`).
    ///
    /// Also tells the PSP plugin's copy hold up to which frame the GPU is
    /// done (`raw_arena::DisplayUse::copy_done`): the frame taken counts as
    /// still to be drawn when it is new or waits for textures.
    fn report_display_use(&mut self, frame: &Frame, is_new: bool) {
        if let Some(finished) = frame_pool::newest_finished_frame() {
            self.display_use.gpu_finished(finished);
        }
        if let Some(oldest) = self.display_use.oldest_in_use(frame.frame_number) {
            nativeres_core::raw_arena::report_display_use(frame.frame_number, oldest);
        }
        if nativeres_core::raw_arena::vram_direct_active() {
            if let Some(done) = self.display_use.copy_done(frame.frame_number, is_new || self.frame_pending) {
                crate::capture::note_copy_done(done);
            }
        }
    }

    /// Draws `frame` into the target of its framebuffer.
    pub fn draw_frame(&mut self, targets: &mut Targets, frame: &Frame) -> Outcome {
        // Begun early (early.rs), while the capture still recorded it.
        if let Some(outcome) = self.finish_early(targets, frame) {
            return outcome;
        }
        let outcome = self.draw_frame_full(targets, frame);
        if outcome == Outcome::Drawn {
            crate::draw_ahead::arm();
        }
        outcome
    }

    /// `draw_frame` from its start.
    fn draw_frame_full(&mut self, targets: &mut Targets, frame: &Frame) -> Outcome {
        step(steps::FRAME, 0);
        self.render_count = self.render_count.wrapping_add(1);
        let render_count = self.render_count;
        // Until the GPU has finished this display frame, the recorded
        // frame's runs are read (`report_display_use`).
        self.display_use.drawing(render_count, frame.frame_number);
        crate::draw::opaque_memo_render_started();
        let start = now();
        // (Stopped when this returns, before the frame is handed back.)
        let _ahead = crate::draw_ahead::start(frame);
        DRAWN_DRAW_COUNT.store(frame.draw_count, Ordering::Relaxed);
        draw::begin_frame_ties();

        ext::frame_draw_started(frame);
        crate::capture::note_drawn_hash(frame);
        crate::capture::note_parts_before_draw(frame);

        // Before any view of the targets is made.
        if self.early.is_none() {
            targets.place_screen(frame.shown_framebuffer);
        }
        self.prepare_sampled_targets(targets, frame);
        // A framebuffer the game copies to RAM (core copy_back): a new
        // frame's copy run goes into the copy's target, last frame's picture
        // stays as the previous one (the frame redrawn draws the same).
        let copy = frame.copy_back.address;
        if copy != 0 && frame.frame_number != self.copy_back_frame {
            targets.swap_offscreen(copy, copy_back::previous_key(copy));
            self.copy_back_frame = frame.frame_number;
        }
        // Off-screen framebuffers this frame samples (core offscreen.rs):
        // targets of their own, so their textures come from there.
        for &framebuffer in offscreen::sampled(frame.draws(), frame.textures(), frame.shown_framebuffer).iter() {
            if framebuffer != 0 && targets.find(framebuffer).is_none() {
                targets.offscreen_for(framebuffer, render_count, offscreen::sampled_size(frame.textures(), framebuffer));
            }
        }
        self.choose_format(targets, frame);
        self.plan_feedback(targets, frame);
        targets.publish_addresses();
        // God of War's bloom chain samples the screen mid-frame, in scenes
        // of its own: from our target of it, not decoded from VRAM (~9 ms).
        // The screen's target is made first if it isn't there yet (renderer
        // just switched on, the paused redraw of `vita.py compare`): else
        // this frame's bloom read Sony's finished, already bloomed picture
        // from VRAM, glow on glow (2026-11-22).
        let screen_read = offscreen::screen_read_only_by_other_runs(frame.draws(), frame.textures(), frame.shown_framebuffer);
        if screen_read && targets.find(frame.shown_framebuffer).is_none() {
            targets.target_for(frame.shown_framebuffer, render_count);
        }
        self.screen_from_target = screen_read && targets.find(frame.shown_framebuffer).is_some();

        // Decode (or find in the cache) every texture of the frame once.
        let lookup_start = now();
        let mut info = FrameInfo {
            render_count,
            smooth: SMOOTH_TEXTURES.load(Ordering::Relaxed) != 0,
            trace_address: TRACE_TEXTURE.load(Ordering::Relaxed),
            loop_start_us: LOOP_START_US.load(Ordering::Relaxed),
            render_targets: [0; MAX_RENDER_TARGETS],
        };
        let sampled_targets = targets
            .targets
            .iter()
            .chain(targets.offscreen.iter())
            .filter(|t| t.exists() && t.psp_address != 0 && (t.psp_address != frame.shown_framebuffer || self.screen_from_target));
        for (slot, target) in info.render_targets.iter_mut().zip(sampled_targets) {
            *slot = target.psp_address;
        }
        textures::for_frame(frame, &info, &mut self.textures, &mut self.waiting, false);
        textures::wait_for_copies(frame, &info, &mut self.textures, &mut self.waiting);
        let palette_start = now();
        let parts = textures::frame_times();
        {
            let stats = stats();
            stats.lookup_us += palette_start - lookup_start;
            stats.begin_tex_us += parts.trim_us;
            stats.hash_tex_us += parts.hash_us;
        }
        self.use_targets_as_textures(targets, frame, render_count);
        self.constant_alpha = nativeres_core::target_alpha::constant(frame);
        let alpha_mask = ALPHA_MASK.load(Ordering::Relaxed);
        // A stencil test in this frame reads it too: kept from the frame's
        // start (a menu's first frame had its windows untested).
        let read = alpha_mask == 2 || (alpha_mask == 1 && blend::keep_target_alpha(self.target_alpha_read, render_count));
        let tested = alpha_mask == 1 && frame.tests_stencil();
        draw::set_keep_target_alpha(read || tested, read);
        // The alpha read by this frame's tests alone: by tile.
        let by_tile = tested && !read && STENCIL_TILES.load(Ordering::Relaxed) && draw::can_draw_part();
        self.stencil_tiles = if by_tile { stencil_tiles::needed(frame) } else { None };
        self.find_palettes(frame, render_count);
        crate::capture::note_inputs_before_draw(frame.frame_number, self.input_hash(frame));
        let textures_us = now() - start;
        {
            let stats = stats();
            stats.palette_us += now() - palette_start;
            stats.textures_us += textures_us;
        }

        if self.waits_for_textures(frame, render_count, textures_us) {
            stats().fallback_frames += 1;
            return Outcome::NotYet;
        }
        // Right after `waits_for_textures`, which brought the draws into the
        // cache (read cold, they cost MHF's intro ~0.25 ms here).
        self.find_hidden(frame);
        self.find_late_sky(frame);
        // Textures the game rewrote after the GE drew this frame (MTX's
        // menus load the next screen's pictures while the old screen's last
        // frame is on its way; decoded now they showed as noise or wrong
        // tiles): the frame is left out, at most MAX_MOVED_ON_HELD in a row
        // (texture_cache moved_on; `QUICK_CHECKS` off switches the checks
        // off).
        let moved_on = textures::moved_on(frame);
        if moved_on != 0 && self.moved_on_held < MAX_MOVED_ON_HELD {
            self.moved_on_held += 1;
            stats().moved_on_frames += 1;
            render_log::line(format_args!("frame {}: {} textures rewritten since the GE drew it: not shown\n", render_count, moved_on));
            return Outcome::LeftOut;
        }
        self.moved_on_held = 0;

        let Some(target) = targets.target_for(frame.shown_framebuffer, render_count) else {
            render_log::line(format_args!("frame {}: no render target (out of memory)\n", render_count));
            return Outcome::NotYet;
        };
        targets.targets[target].last_used = render_count;
        ext::frame_drawn(frame);
        if MEASURE_GPU.load(Ordering::Relaxed) == 2 {
            // "gputime 2": the GPU drained first (not counted), so gpu_us is
            // this scene's own GPU time after its submission (mostly the
            // fragment phase: SGX shades tiles after sceGxmEndScene), not
            // time the GPU spent on or waiting for earlier scenes. Costs the
            // overlap.
            // Safe: the display thread's context.
            unsafe { gxm::finish(drain::MEASURE_BEFORE) };
        }
        self.refresh_stale_targets(targets, frame, target);
        // (Not a frame that leaves draws out to measure: its count of a pass not
        // drawn would be zero, and the old marks still there.)
        let whole = REDRAW_SKIP.load(Ordering::Relaxed) == 0 && DRAW_ONLY_COUNT.load(Ordering::Relaxed) == 0;
        self.marks.begin(frame, &targets.targets[target], target, read || tested, whole && crate::marks::MARK_TILES.load(Ordering::Relaxed) != 0);
        self.marks.ready();

        // What the off-screen targets hold is learnt anew from this frame's draws.
        self.contents.iter_mut().for_each(TargetContents::forget);
        self.scene_offscreen = None;
        let uses_offscreen = offscreen::runs(frame.draws()).any(|(framebuffer, _)| {
            framebuffer != frame.shown_framebuffer && targets.find_offscreen(offscreen::placement(frame.textures(), framebuffer).0).is_some()
        });
        let end_result = if uses_offscreen {
            self.draw_runs(targets, frame, target)
        } else {
            let begin_start = now();
            self.find_screen_lit(frame);
            let split = self.split_window(frame, target);
            if split.is_some() {
                targets.targets[target].ensure_scenes(2, render_count);
                targets.begin_split_scene(target, false, start_depth(frame));
            } else {
                targets.begin_scene(target, start_depth(frame));
            }
            let loop_start = now();
            stats().begin_us += loop_start - begin_start;
            let was_split = self.draw_draws(frame, 0..frame.draws().len(), frame.shown_framebuffer, Some(targets), split);
            if split.is_some() && !was_split {
                stats().split_missed += 1;
                self.split_backoff = SPLIT_BACKOFF_FRAMES;
            }
            self.end_frame_scene(loop_start)
        };
        // Drawn into the shown framebuffer's target alone, which later
        // frames may draw early (early.rs).
        self.marks.end(&targets.targets[target], end_result >= 0);
        self.last_simple = !uses_offscreen && !self.screen_from_target && !self.from_targets[..frame.textures().len()].contains(&true);
        self.frame_drawn(targets, frame, target, end_result, start, textures_us)
    }

    /// The end of the shown framebuffer's scene, after its draws (begun at
    /// `loop_start`): the GPU tests, sceGxmEndScene. Its result.
    fn end_frame_scene(&mut self, loop_start: u64) -> i32 {
        draw::draw_tests(); // GPU tests, alpha log
        let end_start = now();
        stats().loop_us += end_start - loop_start;
        self.last_loop_us = end_start - loop_start;
        // vita2d draws with GXM's defaults (all at z 0.5, no depth test, no culling).
        draw::end_draws();
        // Safe: the display thread's context, inside the target scene.
        let pool_notification = frame_pool::close_segment(self.render_count);
        // Safe: null or the frame pool's notification.
        let kick = scene_kick(KICK_LAST, unsafe { pool_notification.as_ref() }.map_or(0, |notification| notification.value));
        let end_result = unsafe { gxm::sceGxmEndScene(gxm::context(), kick, pool_notification) };
        finish_scene_if_wanted();
        if end_result < 0 {
            frame_pool::scene_failed();
        }
        stats().end_us += now() - end_start;
        end_result
    }

    /// After `frame` was drawn into `target` (`end_result`: the scene end's),
    /// begun at `start`: it is the shown target now; statistics.
    fn frame_drawn(&mut self, targets: &mut Targets, frame: &Frame, target: usize, end_result: i32, start: u64, textures_us: u64) -> Outcome {
        let render_count = self.render_count;
        stats().gxm_draws += frame.draw_count;
        if end_result < 0 && self.end_logs > 0 {
            self.end_logs -= 1;
            render_log::line(format_args!("sceGxmEndScene (target) failed: {:08x}\n", end_result));
        }
        targets.shown = Some(target);
        targets.targets[target].frame_number = frame.frame_number;
        self.last_drawn_frame = frame.frame_number;
        self.feedback_frame = (frame.feedback.framebuffer, frame.frame_number);
        self.last_drawn_us = now();
        if MEASURE_GPU.load(Ordering::Relaxed) != 0 {
            let gpu_start = now();
            // Safe: the display thread's context.
            unsafe { gxm::finish(drain::MEASURE_AFTER) };
            stats().gpu_us += now() - gpu_start;
            crate::capture::check_drawn_hash(frame);
            crate::capture::check_inputs_after_draw(self.input_hash(frame).0);
        }

        let end = now();
        // (A pause counts as one long frame, not as an unknown pace: a frame
        // every 100 ms and more is where the average is wanted most.)
        let since_last = (start as u32).wrapping_sub(RENDER_START_US.load(Ordering::Relaxed)).min(display_loop::LONGEST_PERIOD_US - 1);
        RENDER_START_US.store(start as u32, Ordering::Relaxed);
        RENDER_END_US.store(end as u32, Ordering::Relaxed);
        for (average, sample) in [(&RENDER_AVERAGE_US, (end - start) as u32), (&DRAWN_EVERY_US, since_last)] {
            average.store(display_loop::average_period(average.load(Ordering::Relaxed), sample), Ordering::Relaxed);
        }
        nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::Render, start as u32, end as u32);
        let total_us = end - start;
        {
            let stats = stats();
            stats.frames += 1;
            stats.draws += frame.draw_count;
            stats.total_us += total_us;
        }
        if total_us > SLOW_FRAME_US {
            let times = textures::frame_times();
            render_log::line(format_args!(
                "frame {}: slow, {} us (textures {} us: trim {}, hash {}, allocate {}, decode {})\n",
                render_count, total_us, textures_us, times.trim_us, times.hash_us, times.allocate_us, times.decode_us
            ));
        }
        Outcome::Drawn
    }

    /// Render to texture: a game may draw with a framebuffer as texture (MTX
    /// Mototrax samples the previous frame's picture every frame). Targets a
    /// frame samples must hold the game's picture (`seed_from_sony`): after
    /// a savestate load, all of ours hold pictures of before; the other
    /// framebuffer (the last one shown before this frame's) may have no
    /// target yet (renderer just switched on).
    fn prepare_sampled_targets(&mut self, targets: &mut Targets, frame: &Frame) {
        let idle_us = now().wrapping_sub(self.last_drawn_us);
        if nativeres_core::frame::targets_outdated(self.last_drawn_frame, frame.frame_number, idle_us) {
            // Not the glow buffer this very frame was drawn into (paused).
            let kept = if self.feedback_frame == (frame.feedback.framebuffer, frame.frame_number) { frame.feedback.framebuffer } else { 0 };
            for target in targets.targets.iter_mut().chain(targets.offscreen.iter_mut()).filter(|t| t.psp_address != 0 && t.psp_address != kept) {
                target.needs_clear = true;
            }
        }
        if frame.shown_framebuffer != self.shown_history[0] {
            self.shown_history = [frame.shown_framebuffer, self.shown_history[0]];
        }
        let other = self.shown_history[1];
        if other == 0 || other == frame.shown_framebuffer || !is_ge_framebuffer(other) || !frame.samples_framebuffer(other) {
            return;
        }
        let sampled = targets.find(other).or_else(|| targets.target_for(other, self.render_count));
        if let Some(sampled) = sampled {
            let target = &mut targets.targets[sampled];
            target.last_used = self.render_count; // not the one target_for gives this frame
            if target.needs_clear {
                targets.seed_from_sony(sampled, frame.frame_number.wrapping_sub(1));
            }
        }
    }

    /// The colour format of the shown framebuffer's target: 16 bits a pixel
    /// where all of `frame`'s draws there are cut to 565 and none reads its
    /// alpha (`targets::NARROW_TARGETS`). As it was for a frame without any: a
    /// change empties the target.
    fn choose_format(&mut self, targets: &mut Targets, frame: &Frame) {
        let shown = frame.shown_framebuffer;
        let fits = |draw: &Draw| {
            draw.flags & draw_flags::TARGET_FORMAT_MASK == draw_flags::TARGET_565 << draw_flags::TARGET_FORMAT_SHIFT
                && !blend::reads_destination_alpha(draw.blend)
                && frame.stencil_state_of(draw).is_none_or(|state| state.test().is_none())
        };
        let mut draws = frame.draws().iter().filter(|draw| draw.framebuffer == shown).peekable();
        if draws.peek().is_none() {
            return;
        }
        let narrow = targets::NARROW_TARGETS.load(Ordering::Relaxed) && draws.all(fits);
        if narrow && targets.find(shown).is_none() {
            targets.target_for(shown, self.render_count);
        }
        if let Some(target) = targets.targets.iter_mut().find(|target| target.psp_address == shown) {
            target.set_narrow(narrow);
        }
    }

    /// What to do with `frame`'s glow buffer (core feedback): the frames
    /// before it that its target still lacks.
    fn plan_feedback(&mut self, targets: &mut Targets, frame: &Frame) {
        let feedback = &frame.feedback;
        self.feedback_plan = Plan::Draw { missed: 0 };
        let Some(k) = targets.find_offscreen(feedback.framebuffer).filter(|_| feedback.framebuffer != 0) else {
            return;
        };
        let (framebuffer, number) = self.feedback_frame;
        let held = (framebuffer == feedback.framebuffer && !targets.offscreen[k].needs_clear).then_some(number);
        self.feedback_plan = feedback.plan(held, frame.frame_number);
        targets.offscreen[k].needs_clear |= self.feedback_plan == Plan::Anew;
    }

    /// Textures at a framebuffer we draw into a target of our own come from
    /// that target: our resolution, and no decoding of 1 MiB from VRAM (~20
    /// ms). Not the framebuffer this frame draws into (a target can't be read
    /// while drawn), unless only other runs read it (`screen_from_target`).
    fn use_targets_as_textures(&mut self, targets: &mut Targets, frame: &Frame, render_count: u32) {
        let mut tile_views = 0;
        let mut cuts = 0;
        for (i, wanted) in frame.textures().iter().enumerate() {
            self.uv_scales[i] = [1.0, 1.0];
            self.from_targets[i] = false;
            self.screen_views[i] = null();
            self.read_parts[i] = ReadPart::NONE;
            let drawn_into = wanted.address == frame.shown_framebuffer && !self.screen_from_target;
            if !self.textures[i].is_null() || wanted.format >= 4 || drawn_into {
                continue;
            }
            // The copy as the frame before drew it (core copy_back): that
            // picture's target; none yet: the draws reading it are left out
            // (a new target is black: the same for the trail's additive
            // reads).
            if wanted.flags & texture_flags::PREVIOUS != 0 {
                let key = copy_back::previous_key(wanted.address);
                let Some(index) = targets.find_offscreen(key) else { continue };
                let target = &mut targets.offscreen[index];
                target.last_used = render_count;
                target.opaque_view.gxm = target.texture.gxm;
                // Safe: a texture description of ours.
                unsafe { gxm::sceGxmTextureSetFormat(&mut target.opaque_view.gxm, target.texture_format(true)) };
                self.textures[i] = if wanted.format == texture_format::BGR5650 { &target.opaque_view } else { &target.texture };
                let (psp_width, psp_height) = target.psp_size();
                self.uv_scales[i] = [wanted.width as f32 / psp_width as f32, wanted.height as f32 / psp_height as f32];
                self.from_targets[i] = true;
                stats().target_textures += 1;
                continue;
            }
            let whole_offscreen = targets.find_offscreen(wanted.address);
            let Some(target) = targets.sampled(wanted.address) else {
                // A tile of a wider off-screen framebuffer (core
                // `offscreen::placement`): its part of that one's target.
                let (base, x) = offscreen::placement(frame.textures(), wanted.address);
                let Some(index) = targets.find_offscreen(base).filter(|_| x > 0 && tile_views < TILE_VIEWS) else {
                    continue;
                };
                let target = &targets.offscreen[index];
                let opaque = !blend::samples_target_alpha(wanted.flags) || wanted.format == texture_format::BGR5650;
                let Some(view) = target.tile_view(x, opaque) else {
                    continue;
                };
                self.read_parts[i] = ReadPart::of(index, x, target);
                self.screen_view(wanted, i, target, x, opaque, &mut cuts);
                self.tile_views[tile_views] = TextureObject::view(view);
                self.textures[i] = &self.tile_views[tile_views];
                tile_views += 1;
                let (psp_width, psp_height) = target.psp_size();
                self.uv_scales[i] = [wanted.width as f32 / (psp_width - x) as f32, wanted.height as f32 / psp_height as f32];
                self.from_targets[i] = true;
                stats().target_textures += 1;
                continue;
            };
            if let Some(index) = whole_offscreen.filter(|_| target.is_offscreen()) {
                let opaque = !blend::samples_target_alpha(wanted.flags) || wanted.format == texture_format::BGR5650;
                self.screen_view(wanted, i, target, 0, opaque, &mut cuts);
                self.read_parts[i] = ReadPart::of(index, 0, target);
            }
            // A 16-bit 565 framebuffer has no alpha: read opaque.
            if blend::samples_target_alpha(wanted.flags) && wanted.format != texture_format::BGR5650 {
                self.target_alpha_read = render_count;
                self.textures[i] = &target.texture;
            } else {
                target.opaque_view.gxm = target.texture.gxm;
                // Safe: a texture description of ours.
                unsafe { gxm::sceGxmTextureSetFormat(&mut target.opaque_view.gxm, target.texture_format(true)) };
                self.textures[i] = &target.opaque_view;
            }
            // Our target holds the PSP's 480x272 screen (an off-screen one
            // its top left part); the PSP texture coordinates run across
            // width x height PSP pixels.
            let (psp_width, psp_height) = target.psp_size();
            self.uv_scales[i] = [wanted.width as f32 / psp_width as f32, wanted.height as f32 / psp_height as f32];
            self.from_targets[i] = true;
            stats().target_textures += 1;
        }
    }

    /// What draws into the shown framebuffer read for frame texture `i`
    /// (`wanted`), the part of off-screen `target` from PSP x `x` on
    /// (`screen_views`): a view of exactly the texture's part, so the GE's
    /// clamp and wrap happen at its own edges (God of War's shadow tiles: a
    /// view running on to the end of the strip blurred the next tile in at
    /// the edges, dark streaks Sony doesn't have). None for sizes that are
    /// no powers of two (the PSP's always are) or a part that lies outside.
    fn screen_view(&mut self, wanted: &TextureDescriptor, i: usize, target: &targets::Target, x: u32, opaque: bool, cuts: &mut usize) {
        let (width, height) = (wanted.width as u32, wanted.height as u32);
        if *cuts >= CUT_VIEWS || !width.is_power_of_two() || !height.is_power_of_two() {
            return;
        }
        if let Some(view) = target.cut_view(x, width, height, opaque) {
            self.cut_views[*cuts] = TextureObject::view(view);
            self.screen_views[i] = &self.cut_views[*cuts];
            *cuts += 1;
        }
    }

    /// Tells the scene's off-screen target's `TargetContents` about `draw`,
    /// right after the draw loop drew it: its vertices were just read, so
    /// its box reads them from the cache (before the draw, the boxes cost
    /// God of War's display thread ~1.6 ms a frame, after it ~0.35). A
    /// depth-only draw changes no colour but counts as painting, which is
    /// never wrong.
    fn note_contents(&mut self, frame: &Frame, draw: &nativeres_core::frame::Draw, depth_only: bool) {
        let Some((k, origin_x)) = self.scene_offscreen else {
            return;
        };
        let in_place = draw::in_place(frame, draw);
        if depth_only {
            self.contents[k].note_paint(black_texels::paint_area(frame, draw, in_place).offset(origin_x, 0));
            return;
        }
        // Its texture, if that reads another off-screen target: what that
        // one holds now (a copy: `contents[k]` is changed).
        let read = if draw.flags & draw_flags::TEXTURED != 0 { self.read_parts.get(draw.texture as usize).copied() } else { None };
        let read = read.filter(|part| (part.target as usize) < self.contents.len() && part.target as usize != k);
        let read = read.filter(|_| BLACK_SOURCES.load(Ordering::Relaxed) != 0);
        let held = read.map(|part| self.contents[part.target as usize]);
        let source = read.zip(held.as_ref()).map(|(part, contents)| black_texels::Source {
            contents,
            x: part.x as i32,
            width: part.width as i32,
            height: part.height as i32,
        });
        self.contents[k].note_draw(frame, draw, origin_x, source, in_place);
    }

    /// For a scene of the shown framebuffer about to begin: the texels of
    /// each texture's `screen_views` part that may not be black
    /// (`screen_lit`), from what its target holds now. Off-screen draws
    /// come in scenes of their own, so this holds for the whole scene.
    fn find_screen_lit(&mut self, frame: &Frame) {
        let on = BLACK_TEXELS.load(Ordering::Relaxed) != 0;
        for (i, wanted) in frame.textures().iter().enumerate() {
            self.screen_lit[i] = None;
            let read = self.read_parts[i];
            let Some(contents) = self.contents.get(read.target as usize).filter(|_| on && !self.screen_views[i].is_null()) else {
                continue;
            };
            let part = black_texels::Rect::new(read.x as i32, 0, read.x as i32 + wanted.width as i32, wanted.height as i32);
            self.screen_lit[i] = contents.lit_box(part);
        }
    }

    /// For textured `draw` onto the shown framebuffer reading texture `t`'s
    /// part of an off-screen target: where its texels are known black, if
    /// the draw keeps the target wherever it samples only those
    /// (`black_texels::zero_source_keeps_target`).
    fn black_outside(&self, frame: &Frame, draw: &nativeres_core::frame::Draw, t: usize) -> Option<BlackOutside> {
        let lit = self.screen_lit[t]?;
        if !black_texels::zero_source_keeps_target(frame, draw) {
            return None;
        }
        let texture = frame.textures().get(t)?;
        let black = BlackOutside {
            lit,
            width: texture.width as u32,
            height: texture.height as u32,
            clamp_u: draw.flags & draw_flags::CLAMP_U != 0,
            clamp_v: draw.flags & draw_flags::CLAMP_V != 0,
        };
        // (Not where no triangle could go: God of War's bloom added onto the screen.)
        black.culls_anything().then_some(black)
    }

    /// The frame's draws a later draw paints over completely (core
    /// `hidden_draws`, `HIDE_DRAWS`), from the textures' opaque rows.
    fn find_hidden(&mut self, frame: &Frame) {
        self.find_hidden_in(frame, false);
        self.late_sky.place = 0;
    }

    /// `LATE_SKY`, after `find_hidden`. (Not for a frame begun early: its
    /// scene may have no stencil. Not with draws left out for a measurement,
    /// nor below a cover: its hole is filled with other depths.)
    fn find_late_sky(&mut self, frame: &Frame) {
        if !LATE_SKY.load(Ordering::Relaxed) || DRAW_ONLY_COUNT.load(Ordering::Relaxed) != 0 || self.cover.is_some() {
            return;
        }
        let begun = draw::draw_clock();
        let hidden = |index: usize| self.hiding && self.hidden.is_hidden(index);
        self.late_sky.find(frame, start_depth(frame).unwrap_or(1.0), &hidden, self.coats_fit);
        stats().late_sky_us += draw::draw_clock().wrapping_sub(begun);
    }

    /// `find_hidden`; `in_runs`: within the runs of the shown framebuffer.
    fn find_hidden_in(&mut self, frame: &Frame, in_runs: bool) {
        let hide = HIDE_DRAWS.load(Ordering::Relaxed);
        self.hiding = hide != 0 && DRAW_ONLY_COUNT.load(Ordering::Relaxed) == 0;
        self.depth_only = hide == 1;
        self.cover = None;
        if !self.hiding {
            return;
        }
        // Timed only with per-draw timing on (two clock reads cost ~10 us).
        let start = draw::draw_clock();
        let rows = &self.opaque_rows;
        let texture_rows = |texture: usize| rows.get(texture).copied().unwrap_or(0);
        hidden_draws::find_with_backdrops(frame, &texture_rows, &draw::psp_ram_for_gpu, in_runs, &mut self.hidden);
        if in_runs {
            stats().hidden_us += draw::draw_clock().wrapping_sub(start);
            return;
        }
        if COVERED_TILES.load(Ordering::Relaxed) {
            self.cover = covered_tiles::find(frame, &texture_rows, &textures::opaque_box);
            if let Some(cover) = &self.cover {
                stats().covered_tiles += (cover.hole.width * cover.hole.height) as u32;
            }
        }
        stats().hidden_us += draw::draw_clock().wrapping_sub(start);
    }

    /// Debug `rawhash`: a hash of the index textures the frame's draws get
    /// as the GPU reads them: control words, texels (sampled) and the 256 colours of the
    /// table each is given (a palette table or its own); and how many use
    /// their own table.
    pub fn input_hash(&self, frame: &Frame) -> (u64, u32) {
        if !crate::capture::RAW_HASH.load(Ordering::Relaxed) {
            return (0, 0);
        }
        let mut hash = 0xCBF2_9CE4_8422_2325u64;
        let mut own = 0;
        let mut add = |word: u32| hash = (hash ^ word as u64).wrapping_mul(0x0100_0000_01B3);
        for i in 0..frame.textures().len() {
            // Safe: textures from the cache or targets, alive this frame.
            let Some(texture) = (unsafe { self.textures[i].as_ref() }) else {
                add(0xDEAD_0002);
                continue;
            };
            // Safe: a texture description of ours.
            if unsafe { gxm::sceGxmTextureGetFormat(&texture.gxm) } != gxm::TEXTURE_FORMAT_P8_ABGR {
                continue; // direct colour: VRAM ones are decoded anew every frame
            }
            texture.gxm.control_words.iter().for_each(|&word| add(word));
            // Its texels (one byte each), every 16th word.
            // Safe: a texture description of ours; its data holds width x
            // height bytes at least.
            unsafe {
                let data = gxm::sceGxmTextureGetData(&texture.gxm) as *const u32;
                let words = (gxm::sceGxmTextureGetWidth(&texture.gxm) * gxm::sceGxmTextureGetHeight(&texture.gxm) / 4) as usize;
                if !data.is_null() {
                    core::slice::from_raw_parts(data, words).iter().step_by(16).for_each(|&word| add(word));
                }
            }
            let table = if self.palettes[i].is_null() {
                own += 1;
                // Safe: a palette texture of ours has its 256-word table.
                unsafe { gxm::sceGxmTextureGetPalette(&texture.gxm) }
            } else {
                self.palettes[i]
            } as *const u32;
            // Safe: a 256-colour table (palette tables or the texture's own).
            unsafe { core::slice::from_raw_parts(table, 256) }.iter().for_each(|&word| add(word));
        }
        (hash, own)
    }

    /// The colour tables of the frame's index textures: a palette table
    /// (palettes.rs) or, without a free one, the texture's own table (as
    /// before: if the palette changes, a frame still on the GPU may see the
    /// new one).
    fn find_palettes(&mut self, frame: &Frame, render_count: u32) {
        let words = palettes::frame_palette_words(frame);
        for (i, descriptor) in frame.textures().iter().enumerate() {
            self.find_palette(words, descriptor, i, render_count);
        }
    }

    /// `find_palettes` for the frame's texture `i`, `descriptor` (its
    /// palette hash resolved), whose palette is in `words` (the frame's
    /// palette words so far): after its lookup (`textures`).
    fn find_palette(&mut self, words: &[u32], descriptor: &TextureDescriptor, i: usize, render_count: u32) {
        self.palettes[i] = null();
        self.opaque_rows[i] = 0;
        self.lowest_alpha[i] = 0;
        self.cutout[i] = false;
        // Safe: textures from the cache or targets, alive this frame.
        let Some(texture) = (unsafe { self.textures[i].as_ref() }) else {
            return;
        };
        // Safe: a texture description of ours.
        if unsafe { gxm::sceGxmTextureGetFormat(&texture.gxm) } != gxm::TEXTURE_FORMAT_P8_ABGR {
            // Direct colour (and DXT): the cache knows from the source
            // (core texture::opaque_rows: 5650, ignored alpha, DXT1/5
            // rows without transparent texels).
            self.opaque_rows[i] = textures::opaque_rows(i);
            self.lowest_alpha[i] = if self.opaque_rows[i] == ALL_ROWS_OPAQUE { 0xFF } else { 0 };
            return;
        }
        let (table, mut opaque_entries, mut lowest) = palettes::palette_for(words, descriptor, render_count);
        self.palettes[i] = table;
        if table.is_null() {
            // Safe: a palette texture of ours has its 256-word table.
            let own = unsafe { &mut *(gxm::sceGxmTextureGetPalette(&texture.gxm) as *mut [u32; 256]) };
            (opaque_entries, lowest) = palettes::fill_table(words, descriptor, own);
        }
        // (Or only entries no texel uses are transparent: the cache knows.)
        let opaque = palette_texture_opaque(descriptor.format, opaque_entries) || textures::opaque_rows(i) == ALL_ROWS_OPAQUE;
        self.opaque_rows[i] = if opaque { ALL_ROWS_OPAQUE } else { 0 };
        self.cutout[i] = palette_texture_cutout(descriptor.format, opaque_entries);
        self.lowest_alpha[i] = if opaque { 0xFF } else { palette_texture_lowest_alpha(descriptor.format, lowest) };
    }

    /// Draws whose texture we don't have. A new VRAM texture arrives one
    /// frame late (see VramState::copy_pending in texture_cache), and new
    /// textures over the work budget wait a frame; drawing without them
    /// leaves holes, which flickered at Final Fantasy's battle start. Such
    /// frames aren't drawn; `NativeResRenderFrame` shows our last picture
    /// again meanwhile. True if the frame waits.
    fn waits_for_textures(&self, frame: &Frame, render_count: u32, textures_us: u64) -> bool {
        let (mut missing, mut waiting_draws) = (0u32, 0u32);
        let mut first_missing = None;
        for draw in frame.draws() {
            if draw.framebuffer != frame.shown_framebuffer || draw.flags & draw_flags::TEXTURED == 0 {
                continue;
            }
            let texture = draw.texture as usize;
            let known = texture < frame.textures().len();
            if known && !self.textures[texture].is_null() {
                continue;
            }
            if first_missing.is_none() && known {
                first_missing = Some(&frame.textures()[texture]);
            }
            missing += 1;
            if known && self.waiting[texture] != 0 {
                waiting_draws += 1;
            }
        }
        if missing != 0 {
            let times = textures::frame_times();
            render_log::line(format_args!(
                "frame {}: {} draws without texture, {} waiting (textures {} us: trim {}, hash {}, allocate {}, decode {}; {} us after loop start)\n",
                render_count,
                missing,
                waiting_draws,
                textures_us,
                times.trim_us,
                times.hash_us,
                times.allocate_us,
                times.decode_us,
                (now() as u32).wrapping_sub(LOOP_START_US.load(Ordering::Relaxed))
            ));
            if let Some(t) = first_missing {
                render_log::line(format_args!(
                    "  first: addr={:08x} fmt={} {}x{} bufw={} swz={} clut={:06x}\n",
                    t.address, t.format, t.width, t.height, t.buffer_width, t.swizzled, t.clut_format
                ));
            }
        }
        textures::frame_done(waiting_draws != 0);
        waiting_draws != 0
    }

    /// Sampled targets not holding the frame just before this one (see
    /// `STALE_COPY`). A redraw of the same frame (paused, held)
    /// leaves them alone: the one it draws into holds this frame already.
    fn refresh_stale_targets(&self, targets: &mut Targets, frame: &Frame, target: usize) {
        let stale_copy = STALE_COPY.load(Ordering::Relaxed) != 0;
        for texture in self.textures[..frame.textures().len()].iter() {
            for k in 0..TARGET_COUNT {
                let sampled = &targets.targets[k];
                let is_sampled = core::ptr::eq(*texture, &sampled.texture) || core::ptr::eq(*texture, &sampled.opaque_view);
                if k == target || !is_sampled || sampled.frame_number.wrapping_add(1) == frame.frame_number {
                    continue;
                }
                stats().stale_targets += 1;
                let (sampled_frame, drawn) = (sampled.frame_number, &targets.targets[target]);
                let newer = drawn.frame_number.wrapping_sub(sampled_frame) as i32 > 0;
                if stale_copy
                    && drawn.psp_address == frame.shown_framebuffer
                    && !drawn.needs_clear
                    && drawn.frame_number != frame.frame_number
                    && newer
                    && targets.copy(target, k)
                {
                    stats().stale_copies += 1;
                }
            }
        }
    }

    /// Draw `i` of `frame`, asked everything that can make it one drawn in its
    /// own way. False: there is nothing left to do for it (drawn for its
    /// depth alone, what it paints noted; or nothing drawn).
    /// (What a raw draw is asked here, `draw_straight` has to ask too, or know
    /// from its kind: draw.rs `goes_straight`.)
    #[inline(never)]
    fn draw_asked(&mut self, frame: &Frame, draw: &nativeres_core::frame::Draw, i: usize, framebuffer: u32) -> bool {
        step(steps::STATE, 0);
        let indices = draw::DrawIndices::of_frame(frame, draw, i);
        draw::draw_state(frame.vertices(), draw, indices); // scissor, depth, cull
        step(steps::PLANE, 0);
        draw::draw_plane(frame, draw, indices);
        if REDRAW_SKIP.load(Ordering::Relaxed) & 16 != 0 {
            return false;
        }
        let depth_only = self.depth_only && ((self.hiding && self.hidden.is_depth_only(i)) || hidden_draws::colourless_depth_only(draw));
        if depth_only {
            stats().depth_only_draws += 1;
            draw::draw_depth_only(frame, draw, draw::DrawIndices::of_frame(frame, draw, i));
            self.note_contents(frame, draw, true);
            return false;
        }
        if draw.flags & draw_flags::TEXTURED != 0 {
            let t = draw.texture as usize;
            if t < frame.textures().len() {
                // Off-screen target textures read into the shown
                // framebuffer: their own part (`screen_view`), whose
                // texture coordinates run 1:1.
                let screen = if framebuffer == frame.shown_framebuffer { self.screen_views[t] } else { null() };
                let (texture, uv_scale) = if screen.is_null() { (self.textures[t], self.uv_scales[t]) } else { (screen, [1.0, 1.0]) };
                // Triangles reading only black texels of that part
                // that keep the target there: left out (core black_texels).
                step(steps::BLACK, 0);
                let black = if screen.is_null() { None } else { self.black_outside(frame, draw, t) };
                // Safe: textures from the cache or targets, alive this frame.
                if let Some(texture) = unsafe { texture.as_ref() } {
                    if self.glow_onto == Some(i) && self.from_targets[t] {
                        draw::glow_tiles(self.lit.tiles());
                    }
                    // A pass over what a stencil mark covers: in the tiles
                    // that can hold one.
                    let marked = if framebuffer == frame.shown_framebuffer && self.marks.is_active() { self.marks.pass(frame, draw) } else { None };
                    if let Some(pass) = marked {
                        draw::draw_marked(pass);
                    }
                    draw::draw_textured(frame, draw, draw::DrawIndices::of_frame(frame, draw, i), texture, self.palettes[t], uv_scale, self.opaque_rows[t], self.lowest_alpha[t], self.cutout[t], self.from_targets[t], black);
                    if let Some(pass) = marked.filter(|_| draw::drawn_marked()) {
                        self.marks.drawn(&pass, self.render_count);
                    }
                }
            }
        } else if draw.flags & draw_flags::RAW_VERTICES != 0 {
            // Raw untextured: as textured raw draws, of a white texture.
            step(steps::COLORED, 0);
            draw::draw_raw_colored(frame, draw, draw::DrawIndices::of_frame(frame, draw, i));
        } else {
            step(steps::COLORED, 0);
            // The glow buffer's fade, by its light (as of before it).
            if i == frame.feedback.fade as usize && framebuffer == frame.feedback.framebuffer && LIT_TILES.load(Ordering::Relaxed) {
                draw::glow_tiles(self.lit.tiles());
            }
            let needed = self.stencil_tiles.as_ref().filter(|_| framebuffer == frame.shown_framebuffer);
            let part = needed.and_then(|needed| stencil_tiles::part(frame, i, needed));
            draw::draw_colored(frame, draw, draw::DrawIndices::of_frame(frame, draw, i), part);
        }
        true
    }

    /// Draw `i` of `frame`, a raw one, if its state was asked before
    /// (`draw::draw_straight`) and nothing here is special about it: not a target's
    /// texture (its size, its black texels, the glow), not drawn for its depth
    /// alone. False: not drawn.
    #[inline]
    fn draw_straight(&self, frame: &Frame, draw: &nativeres_core::frame::Draw, i: usize, framebuffer: u32) -> bool {
        if self.depth_only && self.hiding && self.hidden.is_depth_only(i) {
            return false;
        }
        let indices = draw::DrawIndices::of_frame(frame, draw, i);
        if draw.flags & draw_flags::TEXTURED == 0 {
            return draw::draw_straight(frame, draw, indices, None);
        }
        let t = draw.texture as usize;
        if t >= frame.textures().len() || self.from_targets[t] || self.uv_scales[t] != [1.0, 1.0] || framebuffer == frame.shown_framebuffer && !self.screen_views[t].is_null() {
            return false;
        }
        // Safe: textures from the cache, alive this frame.
        let Some(texture) = (unsafe { self.textures[t].as_ref() }) else { return false };
        draw::draw_straight(frame, draw, indices, Some((texture, self.palettes[t], self.opaque_rows[t], self.lowest_alpha[t])))
    }

    /// The draw loop. Consecutive PSP draws that differ only in their
    /// vertices are already one draw here (the core merges them,
    /// Frame::finish_draw; Final Fantasy's menu: ~1200 glyph draws per
    /// frame), so each becomes one sceGxmDraw.
    /// With `split` (and `targets`, the frame's target `split.target`):
    /// the scene is ended and the second one begun at the window's first
    /// draw from which the GPU has finished every earlier frame
    /// (`frame_pool::gpu_idle`; a lab window splits at its first draw
    /// regardless); true if it was.
    fn draw_draws(&mut self, frame: &Frame, range: Range<usize>, framebuffer: u32, mut targets: Option<&mut Targets>, split: Option<SplitWindow>) -> bool {
        let skip = REDRAW_SKIP.load(Ordering::Relaxed);
        let only_first = DRAW_ONLY_FIRST.load(Ordering::Relaxed);
        let only_count = DRAW_ONLY_COUNT.load(Ordering::Relaxed);
        let by_kind = skip == 0 && draw::any_goes_straight();
        let mut alpha_read = false;
        // `MID_FLUSH_PARTS`: the part's size from the range (draws of other
        // framebuffers in it make the parts a little shorter); u32::MAX: none.
        let parts = MID_FLUSH_PARTS.load(Ordering::Relaxed);
        let part_size = |draws: usize| if parts > 1 { (draws as u32).div_ceil(parts).max(MID_FLUSH_MIN_DRAWS) } else { u32::MAX };
        let mut part_draws = part_size(range.len());
        // A first scene: flushed in parts of `SPLIT_FIRST_FLUSH` draws (0:
        // none, its EndScene hands its draws over); the second is flushed in
        // parts of its own.
        if split.is_some() {
            let first = SPLIT_FIRST_FLUSH.load(Ordering::Relaxed);
            part_draws = if first > 0 { first } else { u32::MAX };
        }
        let mut part_left = part_draws;
        let mut split = split;
        let mut was_split = false;
        // The draw that covers part of the screen, and whether its barrier
        // stands in this scene's depth (core `covered_tiles`).
        let cover = self.cover.filter(|_| framebuffer == frame.shown_framebuffer);
        let mut barrier = false;
        // What the frame draws before its depth clear goes in behind the
        // opaque world (core `late_sky`).
        let late_sky = if framebuffer == frame.shown_framebuffer && split.is_none() { self.late_sky } else { LateSky::NONE };
        let late = late_sky.within(&range);
        let mut marks = Pass::Plain;
        let draws = frame.with_missed_draws();
        for (i, pass) in late_sky::steps(range.start..range.end.min(draws.len()), late) {
            step(steps::DRAW, i as u32);
            let draw = &draws[i];
            if pass != marks {
                marks = pass;
                draw::set_marks(pass);
            }
            if draw.framebuffer == framebuffer {
                if let Some(window) = split.filter(|window| i >= window.first) {
                    let ready = !window.wait_for_gpu || frame_pool::gpu_idle();
                    if ready || i >= window.last {
                        split = None;
                        if ready {
                            if let Some(targets) = targets.as_deref_mut() {
                                draw::end_draws();
                                // Safe: the display thread's context, inside
                                // the target's first scene; the frame pool's
                                // segment closes with the second.
                                let kick = scene_kick(KICK_FIRST, 0);
                                let result = unsafe { gxm::sceGxmEndScene(gxm::context(), kick, kick_fragment(kick)) };
                                if result < 0 && self.end_logs > 0 {
                                    self.end_logs -= 1;
                                    render_log::line(format_args!("sceGxmEndScene (first of a split) failed: {:08x}\n", result));
                                }
                                targets.begin_split_scene(window.target, true, None);
                                barrier = false;
                                stats().split_scenes += 1;
                                was_split = true;
                            }
                        }
                        part_draws = part_size(range.end - i);
                        part_left = part_draws;
                    }
                }
                // In a first scene only while the GPU has nothing older left:
                // with an earlier frame's fragments still running, the
                // vertex phase barely runs beside them (GPU fragment
                // work goes first) and the flush only costs display time
                // (MTX race: +0.3..+1.7 ms to GPU done).
                if part_left == 0 && (split.is_none() || frame_pool::gpu_idle()) {
                    part_left = part_draws;
                    // Safe: the display thread's context, inside the scene;
                    // the default uniform buffers reserved so far stay valid
                    // (`uniformreuse` keeps one across draws).
                    let result = unsafe { gxm::sceGxmMidSceneFlush(gxm::context(), gxm::MIDSCENE_PRESERVE_DEFAULT_UNIFORM_BUFFERS, null_mut(), scene_kick(KICK_FLUSH, 0)) };
                    if result >= 0 {
                        stats().mid_flushes += 1;
                    }
                }
                part_left = part_left.saturating_sub(1);
            }
            // A destination alpha that is one constant (core target_alpha).
            let constant_alpha = nativeres_core::target_alpha::resolved(draw, self.constant_alpha);
            let draw = constant_alpha.as_ref().unwrap_or(draw);
            // The target's alpha read: by the blend, or by a stencil test
            // (core `blend::stencil`; God of War's depth-of-field blur).
            if (draw.blend & BLEND_ENABLED != 0 && blend::reads_destination_alpha(draw.blend))
                || frame.stencil_state_of(draw).is_some_and(|state| state.asks_for_exact_blends())
            {
                alpha_read = true;
            }
            // (The rest of a frame begun early, whose start didn't know it.)
            if frame.tests_stencil_in(draw) && ALPHA_MASK.load(Ordering::Relaxed) != 0 {
                draw::keep_target_alpha_from_here();
            }
            // Only the scene's framebuffer (other off-screen ones: without a
            // target, skipped).
            if draw.framebuffer != framebuffer || skip & 32 != 0 {
                continue;
            }
            // The cover is tested against the reset's depth, not the barrier.
            // (Without room for it, against whichever is there.)
            if let Some(cover) = cover.filter(|cover| cover.draw == i) {
                draw::fill_depth(&cover.hole, cover.reset_depth);
            }
            if self.hiding && self.hidden.is_hidden(i) {
                stats().hidden_draws += 1;
                continue;
            }
            if only_count != 0 && (i < only_first as usize || i - only_first as usize >= only_count as usize) {
                continue;
            }
            if let Some(cover) = cover.filter(|cover| cover.covers(i)) {
                barrier = barrier || draw::fill_depth(&cover.hole, cover.barrier);
                stats().covered_draws += barrier as u32;
            }
            // An "always" depth write goes over the barrier: anew for the next.
            let always = test_flags::DEPTH_TEST | 1 << test_flags::DEPTH_FUNCTION_SHIFT;
            if draw.tests & (always | 7 << test_flags::DEPTH_FUNCTION_SHIFT | test_flags::DEPTH_WRITE_DISABLED) == always {
                barrier = false;
            }
            // (Counted from the clear on: before the sky, `late` is `Plain` too.)
            let coat = late.is_some_and(|late| pass == Pass::Plain && (late.clear as usize..late.place as usize).contains(&i));
            let program_before = if coat { draw::vertex_program() } else { null() };
            if pass == Pass::Behind {
                stats().late_sky_draws += (i < late_sky.clear as usize) as u32;
                stats().late_sky_again += (i > late_sky.clear as usize) as u32;
            }
            // Raw draws in a state seen before: past all that is asked below.
            let straight = by_kind && draw.flags & draw_flags::RAW_VERTICES != 0 && self.draw_straight(frame, draw, i, framebuffer);
            if !straight && !self.draw_asked(frame, draw, i, framebuffer) {
                continue;
            }
            if coat && draw::vertex_program() != program_before {
                self.coats_fit = false; // its corners may lie elsewhere
                stats().late_sky_misfits += 1;
            }
            step(steps::CONTENTS, 0);
            // (Asked here: the calls save every register to find nothing to do.)
            if self.scene_offscreen.is_some() {
                self.note_contents(frame, draw, false);
            }
            if framebuffer == frame.shown_framebuffer && self.marks.is_active() {
                self.marks.note(frame, draw);
            }
        }
        step(steps::SCENE, 0);
        if marks != Pass::Plain {
            draw::set_marks(Pass::Plain);
        }
        if alpha_read {
            self.target_alpha_read = self.render_count;
        }
        was_split
    }

    /// Where `frame` (drawn in one scene into `target`) may be split
    /// (`SCENE_SPLIT`). Automatic: frames of `SPLIT_MIN_DRAWS` draws or more,
    /// between a quarter and half of the draws while `SPLIT_MIN_REST_US` of
    /// render are still to come, at the first draw from which the GPU has
    /// nothing older left. Measured, MHF quest, publish -> GPU done (38.2 ms
    /// in one scene), split at a fixed draw of ~667: 100 35.1, 150 33.5,
    /// 167 (a quarter) 33.3, 300 35.2, 450 38.7, 600 41.9 ms: too early and
    /// the first scene's fragments run dry before the render ends, too late
    /// and too little render is left to overlap. Not while backing off
    /// (`SPLIT_BACKOFF_FRAMES`), without split depth surfaces, or with a draw
    /// range left out for debugging.
    fn split_window(&mut self, frame: &Frame, target: usize) -> Option<SplitWindow> {
        let draws = frame.draws().len();
        let mode = SCENE_SPLIT.load(Ordering::Relaxed) as usize;
        if mode == 0 || DRAW_ONLY_COUNT.load(Ordering::Relaxed) != 0 {
            return None;
        }
        if mode >= 2 {
            return (mode < draws && Targets::can_split()).then_some(SplitWindow { first: mode, last: mode, wait_for_gpu: false, target });
        }
        if self.split_backoff > 0 {
            self.split_backoff -= 1;
            return None;
        }
        if draws < SPLIT_MIN_DRAWS || self.last_loop_us < SPLIT_MIN_REST_US {
            return None;
        }
        // The last draw with SPLIT_MIN_REST_US of the loop after it.
        let rest_from = draws - (draws as u64 * SPLIT_MIN_REST_US / self.last_loop_us) as usize;
        let (first, last) = (draws / 4, rest_from.min(draws / 2));
        // Last: the first call makes the split depth (CDRAM if it can).
        (first <= last && Targets::can_split()).then_some(SplitWindow { first, last, wait_for_gpu: true, target })
    }

    /// A frame drawing into off-screen targets. Where the order allows it
    /// (core `offscreen::offscreen_first`): each off-screen framebuffer's
    /// draws in a scene of its own first, then all of the shown
    /// framebuffer's in one scene (each target drawn once per frame: a second
    /// scene on the same render target waited ~50 ms for the GPU). Else one
    /// scene per run of draws into the same framebuffer, in the frame's
    /// order. Draws into framebuffers without a target are skipped as before.
    /// Only the last scene closes the frame pool's segment (scenes finish in
    /// order). Returns the last failed sceGxmEndScene's result, or 0.
    fn draw_runs(&mut self, targets: &mut Targets, frame: &Frame, target: usize) -> i32 {
        let shown = frame.shown_framebuffer;
        self.shown_scene_begun = false;
        // The framebuffers with off-screen targets now (copied: the scenes
        // below change the targets' ages).
        let mut with_target = [0u32; targets::OFFSCREEN_COUNT];
        for (address, target) in with_target.iter_mut().zip(targets.offscreen.iter()) {
            *address = if target.exists() { target.psp_address } else { 0 };
        }
        // Tiles of a wider off-screen framebuffer go into its target.
        let textures = frame.textures();
        let base = |framebuffer: u32| offscreen::placement(textures, framebuffer).0;
        let has_target = move |framebuffer: u32| framebuffer != 0 && framebuffer != shown && with_target.contains(&base(framebuffer));
        let draws = frame.draws();
        let mut end_result = 0;
        if !offscreen::draws_tiles(draws, textures)
            && offscreen::offscreen_first(draws, textures, shown, has_target)
            && !offscreen::shared_depth_read_late(frame, has_target)
        {
            let offscreen_runs = || offscreen::runs(draws).filter(|(framebuffer, _)| has_target(*framebuffer));
            for (framebuffer, range) in offscreen_runs() {
                end_result = self.draw_scene(targets, frame, target, framebuffer, 0..0, range, 0, false, DepthLink::default()).min(end_result);
            }
            end_result = self.draw_scene(targets, frame, target, shown, 0..0, 0..draws.len(), 0, true, DepthLink::default()).min(end_result);
        } else {
            // The shown framebuffer in several scenes: draws are hidden only
            // within a run (below), and until then not at all.
            let hides = core::mem::replace(&mut self.hiding, false);
            // Targets drawn in several scenes: made for that many, else each
            // scene past the first waits for the GPU (Target::ensure_scenes).
            let mut framebuffers = [0u32; targets::OFFSCREEN_COUNT + 1];
            framebuffers[0] = shown;
            framebuffers[1..].copy_from_slice(&with_target);
            let mut scenes = [0u32; targets::OFFSCREEN_COUNT + 1];
            offscreen::runs_into(draws, &framebuffers, &mut scenes, base);
            targets.targets[target].ensure_scenes(scenes[0], self.render_count);
            for ((offscreen_target, &address), &count) in targets.offscreen.iter_mut().zip(&with_target).zip(&scenes[1..]) {
                if address != 0 {
                    offscreen_target.ensure_scenes(count, self.render_count);
                }
            }
            // The run the game copies to RAM (core copy_back) first, in a
            // scene of its own: nothing before it reads what it draws (those
            // reads take the copy of the frame before), and the runs around
            // it join (the screen's clear and the scene after the trail stay
            // in one scene, with their depths).
            let copy = &frame.copy_back;
            // Without one: a run that needs nothing before it (core
            // `offscreen::run_ahead`), for the same reason.
            let (apart, joined) = if copy.address != 0 && has_target(copy.address) {
                (copy.run_start as usize..copy.run_end as usize, None)
            } else {
                let ahead = offscreen::run_ahead(draws, textures, shown, has_target);
                stats().runs_ahead += !ahead.is_empty() as u32;
                // Better still: at the start of its framebuffer's next
                // scene (one scene fewer: NFS's glow fade).
                // (Not a glow buffer run that holds its sprites' place: the
                // passes of frames not drawn go there, core feedback.)
                let joined = offscreen::join_later(draws, textures, ahead.clone()).filter(|_| frame.feedback.place_in(&ahead).is_none());
                stats().runs_joined += joined.is_some() as u32;
                (ahead, joined)
            };
            if let Some(first) = draws.get(apart.start).filter(|_| !apart.is_empty() && joined.is_none()) {
                end_result = self.draw_scene(targets, frame, target, first.framebuffer, 0..0, apart.clone(), 0, false, DepthLink::default()).min(end_result);
            }
            let drawn = |framebuffer: u32| framebuffer == shown || has_target(framebuffer);
            let last = offscreen::runs_without(draws, apart.clone()).filter(|(framebuffer, _)| drawn(*framebuffer)).last().map_or(0, |(_, range)| range.start);
            // The screen's depth from each of its scenes to the next (the
            // PSP keeps one depth buffer for the frame; GXM one per scene),
            // and into the off-screen runs that test it (the same depth
            // buffer: core `offscreen::shares_screen_depth`).
            let mut sharing = [0u32; targets::OFFSCREEN_COUNT];
            for (slot, &address) in sharing.iter_mut().zip(&with_target) {
                if address != 0 && offscreen::shares_screen_depth(frame, address) {
                    *slot = address;
                }
            }
            let in_chain = |framebuffer: u32, range: &Range<usize>| {
                let run = &draws[range.clone()];
                framebuffer == shown || (framebuffer != 0 && sharing.contains(&framebuffer) && (offscreen::reads_depth(run) || offscreen::writes_depth(run)))
            };
            let mut chain: [(Range<usize>, bool); offscreen::MAX_DEPTH_RUNS] = Default::default();
            let mut chain_count = 0;
            for (framebuffer, range) in offscreen::runs_without(draws, apart.clone()).filter(|(framebuffer, _)| drawn(*framebuffer)) {
                if in_chain(framebuffer, &range) {
                    if chain_count < chain.len() {
                        chain[chain_count] = (range, framebuffer == shown);
                    }
                    chain_count += 1;
                }
            }
            let planned = &chain[..chain_count.min(chain.len())];
            let mut carries = [DepthLink::default(); offscreen::MAX_DEPTH_RUNS];
            let most = if planned.iter().any(|(range, screen)| !*screen && offscreen::writes_depth(&draws[range.clone()])) {
                // Off-screen runs that write it: the next ones take it from them.
                carries = offscreen::written_depth_links(frame, planned).unwrap_or(carries);
                chain.len()
            } else {
                let plain = offscreen::depth_chain_carries(draws, planned);
                for (link, (load, store)) in carries.iter_mut().zip(plain) {
                    *link = DepthLink { load: if load { DepthFrom::Screen } else { DepthFrom::Nothing }, store };
                }
                plain.len()
            };
            let carried = |carries: &[DepthLink]| carries.iter().any(|link| *link != DepthLink::default());
            let carrying = carried(&carries);
            if !carrying || SCENE_DEPTH.load(Ordering::Relaxed) == 0 || chain_count > most || !Targets::can_carry() {
                carries = [DepthLink::default(); offscreen::MAX_DEPTH_RUNS];
            } else {
                stats().depth_carry_frames += 1;
                stats().depth_carry_cdram += Targets::split_depth_in_cdram() as u32;
            }
            // An occluder's depth test counts on the depths earlier scenes
            // left: only where they are carried. (Looked for again only if
            // the whole frame as one had any.)
            let depth_kept = !carrying || carried(&carries);
            if hides && depth_kept && hidden_draws::RUN_HIDING.load(Ordering::Relaxed) && self.hidden.count() + self.hidden.depth_only_count() != 0 {
                let cover = self.cover.take();
                self.find_hidden_in(frame, true);
                self.cover = cover;
            }
            let mut link_number = 0;
            let mut joined_to = 0;
            for (framebuffer, range) in offscreen::runs_without(draws, apart.clone()).filter(|(framebuffer, _)| drawn(*framebuffer)) {
                // A tile drawn in the scene before (core `offscreen::tile_runs_end`).
                if range.start < joined_to {
                    continue;
                }
                // (Not in a frame with a glow buffer: the passes of frames not
                // drawn go between its draws, core feedback.)
                let joins = framebuffer != shown && apart.is_empty() && frame.feedback.framebuffer == 0;
                let tiles_end = if joins { offscreen::tile_runs_end(draws, textures, &range, drawn) } else { range.end };
                joined_to = tiles_end;
                let carry = if in_chain(framebuffer, &range) {
                    link_number += 1;
                    carries.get(link_number - 1).copied().unwrap_or_default()
                } else {
                    DepthLink::default()
                };
                let prefix = if joined == Some(range.start) { apart.clone() } else { 0..0 };
                end_result = self.draw_scene(targets, frame, target, framebuffer, prefix, range.clone(), tiles_end, (range.start..tiles_end).contains(&last), carry).min(end_result);
            }
        }
        stats().offscreen_frames += 1;
        end_result
    }

    /// One scene of `draw_runs`: the draws in `range` into `framebuffer`
    /// (the shown one: `target`; else its off-screen target). Returns
    /// sceGxmEndScene's result. `carry`: the shown framebuffer's depth
    /// from and for its other scenes (`SCENE_DEPTH`); for an off-screen run
    /// that shares it: the screen's filled in (`Targets::fill_screen_depth`),
    /// or what the off-screen run before left (core `written_depth_links`). `prefix`: a run of the same
    /// framebuffer from earlier in the frame drawn first (core
    /// `offscreen::join_later`; else empty).
    #[allow(clippy::too_many_arguments)]
    fn draw_scene(&mut self, targets: &mut Targets, frame: &Frame, target: usize, framebuffer: u32, prefix: Range<usize>, range: Range<usize>, tiles_end: usize, is_last: bool, carry: DepthLink) -> i32 {
        let begin_start = now();
        let (base, origin_x) = offscreen::placement(frame.textures(), framebuffer);
        let offscreen_target = targets.find_offscreen(base).filter(|_| framebuffer != frame.shown_framebuffer);
        if framebuffer == frame.shown_framebuffer {
            self.find_screen_lit(frame);
        }
        match offscreen_target {
            Some(k) => {
                if targets.offscreen[k].needs_clear {
                    self.contents[k].forget(); // cleared as the scene begins
                }
                // The copy run (core copy_back) tests depths from the clear
                // before it, as on the PSP.
                let copy = &frame.copy_back;
                let start_depth = (copy.address != 0 && copy.address == base && !copy.start_depth.is_nan()).then_some(copy.start_depth);
                let target = &targets.offscreen[k];
                let (cleared, known) = (target.needs_clear, target.generation == self.lit_generation);
                // Without memory for an off-screen run's depth the next one
                // starts with the screen's.
                let kept = Targets::can_keep_offscreen_depth();
                let own = (kept && carry.load == DepthFrom::Offscreen, kept && carry.store);
                targets.begin_offscreen_scene(k, self.render_count, origin_x, start_depth, own);
                if framebuffer == frame.feedback.framebuffer {
                    if cleared {
                        self.lit.clear();
                    } else if !known {
                        self.lit = Lit::UNKNOWN; // drawn into since
                    }
                    self.lit_generation = targets.offscreen[k].generation;
                }
                if carry.load != DepthFrom::Nothing && !own.0 {
                    // Where this scene's draws test it (the glow buffer's
                    // sprites: their tiles).
                    let tiles = if framebuffer == frame.feedback.framebuffer {
                        frame.feedback.depth_tiles(frame.draws(), range.clone(), self.feedback_plan.missed())
                    } else {
                        Tiles::ALL
                    };
                    targets.fill_screen_depth(&tiles);
                }
            }
            // The shown framebuffer's first scene starts with the depth
            // the frame before left (core depth_carry); later ones at 1.
            None => {
                let first = !self.shown_scene_begun;
                self.shown_scene_begun = true;
                let start = if first { start_depth(frame) } else { None };
                // (Those depth surfaces have no stencil; and `find` took the
                // first scene's depth.)
                if carry != DepthLink::default() || (!first && start_depth(frame).is_some()) {
                    self.late_sky.place = 0;
                }
                match (carry.load == DepthFrom::Screen, carry.store) {
                    (false, false) => targets.begin_scene(target, start),
                    (load, store) => targets.begin_carried_scene(target, start, load, store),
                }
            }
        }
        self.scene_offscreen = offscreen_target.map(|k| (k, origin_x as i32));
        let loop_start = now();
        stats().begin_us += loop_start - begin_start;
        let feedback = &frame.feedback;
        let is_feedback = framebuffer == feedback.framebuffer;
        // The joined run, as its own scene drew it (`None` below): it reads
        // and writes no depth, so the depth filled in above is no matter.
        if !prefix.is_empty() && !(is_feedback && self.feedback_plan == Plan::Keep) {
            let fades = is_feedback && prefix.contains(&(feedback.fade as usize));
            self.draw_draws(frame, prefix, framebuffer, None, None);
            if fades {
                self.lit.fade(feedback.fade_color);
            }
        }
        let more = range.end..tiles_end;
        match feedback.place_in(&range).filter(|_| is_feedback) {
            _ if is_feedback && self.feedback_plan == Plan::Keep => {}
            Some(at) => {
                // The passes of the frames not drawn, before this one's
                // sprites (core feedback).
                let (fade, missed) = (feedback.fade as usize, self.feedback_plan.missed());
                self.draw_draws(frame, range.start..at, framebuffer, None, None);
                if (range.start..at).contains(&fade) {
                    self.lit.fade(feedback.fade_color);
                }
                for (pass, tiles) in feedback.passes(missed) {
                    self.draw_draws(frame, pass, framebuffer, None, None);
                    self.lit.add(tiles);
                    self.draw_draws(frame, fade..fade + 1, framebuffer, None, None);
                    self.lit.fade(feedback.fade_color);
                }
                self.draw_draws(frame, at..range.end, framebuffer, None, None);
                self.lit.add(feedback.own_lit());
                stats().missed_passes += missed as u32;
            }
            None => {
                let fades = is_feedback && range.contains(&(feedback.fade as usize));
                // The glow buffer's add onto the screen by its light.
                self.glow_onto = match offscreen_target {
                    None if feedback.onto != 0 && LIT_TILES.load(Ordering::Relaxed) => {
                        let held = targets.find_offscreen(feedback.framebuffer).map(|k| &targets.offscreen[k]);
                        held.filter(|target| target.generation == self.lit_generation && !target.needs_clear).map(|_| feedback.onto as usize)
                    }
                    _ => None,
                };
                self.draw_draws(frame, range, framebuffer, None, None);
                self.glow_onto = None;
                if fades {
                    self.lit.fade(feedback.fade_color);
                }
            }
        }
        // The runs into other tiles of the same target (core
        // `offscreen::tile_runs_end`): each from its own x.
        if let Some(k) = offscreen_target.filter(|_| !more.is_empty()) {
            for (framebuffer, run) in offscreen::runs(&frame.draws()[more.clone()]) {
                let (tile_base, x) = offscreen::placement(frame.textures(), framebuffer);
                if tile_base != base {
                    continue; // without a target: left out
                }
                let size = (targets.offscreen[k].width, targets.offscreen[k].height);
                draw::set_target_size(targets::OFFSCREEN_WIDTH, targets::OFFSCREEN_HEIGHT, size.0, size.1, x);
                self.scene_offscreen = Some((k, x as i32));
                self.draw_draws(frame, more.start + run.start..more.start + run.end, framebuffer, None, None);
                stats().tile_runs_joined += 1;
            }
        }
        self.scene_offscreen = None;
        if is_last {
            draw::draw_tests(); // GPU tests, alpha log
        }
        if offscreen_target.is_some() {
            // Back to our targets' size for whatever draws next.
            draw::set_target_size(TARGET_WIDTH, TARGET_HEIGHT, TARGET_WIDTH, TARGET_HEIGHT, 0);
        }
        let end_start = now();
        stats().loop_us += end_start - loop_start;
        draw::end_draws();
        let notification = if is_last { frame_pool::close_segment(self.render_count) } else { null() };
        // Safe: null or the frame pool's notification.
        let segment = unsafe { notification.as_ref() }.map_or(0, |notification| notification.value);
        let kick = scene_kick(if is_last { KICK_LAST } else { KICK_SCENE }, segment);
        let fragment = if is_last { notification } else { kick_fragment(kick) };
        // Safe: the display thread's context, inside the scene.
        let result = unsafe { gxm::sceGxmEndScene(gxm::context(), kick, fragment) };
        finish_scene_if_wanted();
        if result < 0 && is_last {
            frame_pool::scene_failed();
        }
        stats().end_us += now() - end_start;
        result
    }
}

/// The depth `frame` starts with where the frame before left one (core
/// depth_carry), for its shown framebuffer's first scene. The switch
/// (`depthcarry`) also at drawing, so a paused frame redraws both ways.
fn start_depth(frame: &Frame) -> Option<f32> {
    (!frame.start_depth.is_nan() && nativeres_core::depth_carry::enabled()).then_some(frame.start_depth)
}

/// Pictures the CPU wrote into a GE framebuffer.
///
/// MTX Mototrax's loading screens: the game writes a picture into both
/// framebuffers with the CPU and then only draws a progress bar with the GE
/// each frame. We never see the picture (no GE draws, no transfers), so our
/// target kept the last race frame under the bar. PPSSPP learns of such
/// writes from its HLE hooks (memcpy, DMA, video: FramebufferManagerCommon::
/// UpdateFromMemory, NotifyFramebufferCopy); we can't hook the game's own
/// code, but we have Sony's finished picture: for a frame whose draws leave
/// parts of the screen untouched, those parts must look the same in our
/// target and in Sony's picture. If most of them don't, something other
/// than the GE changed them, and the frame is shown from Sony's picture
/// (like CPU-drawn movies) until a frame covers the screen again.
///
/// True if the frame's untouched parts show a picture the CPU wrote.
fn shows_cpu_written_picture(frame: &Frame, targets: &Targets) -> bool {
    /// The screen in cells; a cell any draw's box touches counts as covered.
    const COLUMNS: usize = 16;
    const ROWS: usize = 8;
    /// Only frames with at most this many draws are checked (a loading
    /// screen, a menu over a still background); busier ones cover the screen.
    const MAX_DRAWS: u32 = 64;
    if CPU_PICTURE_CHECK.load(Ordering::Relaxed) == 0 || frame.draw_count > MAX_DRAWS {
        return false;
    }
    let target = targets.find(frame.shown_framebuffer).map(|k| &targets.targets[k]);
    // A target that holds nothing of ours yet is black where we draw
    // nothing: compared as black (display_loop.rs shows_cpu_written_picture;
    // MTX's loading screen flickered when one of its two framebuffers had no
    // picture of ours yet).
    let ours = target.filter(|target| !target.needs_clear);
    let mut covered = [[false; COLUMNS]; ROWS];
    let (cell_width, cell_height) = (480.0 / COLUMNS as f32, 272.0 / ROWS as f32);
    for draw in frame.draws() {
        if draw.framebuffer != frame.shown_framebuffer {
            continue;
        }
        if draw.transform != 0 || draw.flags & draw_flags::CACHED_VERTICES != 0 {
            return false; // 3D: may cover anything; such frames redraw the scene
        }
        let first = draw.first_vertex as usize;
        let vertices = frame.vertices.get(first..first + draw.vertex_count as usize).unwrap_or(&[]);
        let (mut left, mut top, mut right, mut bottom) = (1e9f32, 1e9f32, -1e9f32, -1e9f32);
        for vertex in vertices {
            left = left.min(vertex.x);
            right = right.max(vertex.x);
            top = top.min(vertex.y);
            bottom = bottom.max(vertex.y);
        }
        for (row, cells) in covered.iter_mut().enumerate() {
            for (column, cell) in cells.iter_mut().enumerate() {
                let (x0, y0) = (column as f32 * cell_width, row as f32 * cell_height);
                if right >= x0 && left <= x0 + cell_width && bottom >= y0 && top <= y0 + cell_height {
                    *cell = true;
                }
            }
        }
    }
    let mut sony = [0u32; ROWS * COLUMNS];
    let mut ours_samples = [0u32; ROWS * COLUMNS];
    let mut samples = 0;
    for (row, cells) in covered.iter().enumerate() {
        for (column, _) in cells.iter().enumerate().filter(|(_, covered)| !**covered) {
            let x = ((column as f32 + 0.5) * cell_width) as usize;
            let y = ((row as f32 + 0.5) * cell_height) as usize;
            // Safe: inside Sony's picture (512 x 272 words, mapped).
            sony[samples] = unsafe { core::ptr::read_volatile(SONY_PICTURE.add(y * SONY_PICTURE_STRIDE + x)) };
            ours_samples[samples] = ours.map_or(0, |target| target.pixel((x as f32 * SCALE) as usize, (y as f32 * SCALE) as usize));
            samples += 1;
        }
    }
    let ours_samples = ours.is_some().then_some(&ours_samples[..samples]);
    nativeres_core::display_loop::shows_cpu_written_picture(&sony[..samples], ours_samples)
}

/// Every target can be a texture's (`FrameInfo::render_targets`).
const _: () = assert!(TARGET_COUNT + targets::OFFSCREEN_COUNT <= MAX_RENDER_TARGETS);
