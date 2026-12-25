//! Drawing a recorded frame's draws with GXM, on the display thread: each
//! PSP draw becomes one sceGxmDraw of plain triangles into the current
//! target scene (the scene and the targets: frame_loop.rs and targets.rs,
//! which call `draw_state` and `draw_textured` / `draw_colored` per draw).
//!
//! - textured draws: our programs (programs.rs), from the frame's vertices
//!   (copied into the frame pool), the vertex cache, the raw arena or PSP
//!   RAM itself (zero copy);
//! - untextured draws: the basic colour program, per-vertex colour.
//!
//! PSP coordinates are simply doubled: the PSP screen is 480x272.
//!
//! GXM state is cached (`GxmState`): setting programs, matrix, texture and
//! scissor again for every draw was most of the cost of Final Fantasy's
//! menu (~830 draws, mostly glyphs that differ only in their tint). GXM
//! keeps programs and textures set, and a reserved default uniform buffer
//! is used by all following draws until the next reservation. Forgotten
//! (`forget_gxm_state`) when a scene begins, since other code draws
//! in between.

use core::ffi::c_void;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU8, Ordering};

use nativeres_core::black_texels::BlackOutside;
use nativeres_core::corner_run::{self, Placing};
use nativeres_core::debug_hooks::{step, steps};
use nativeres_core::blend::{self, StencilState, StencilWay, BLEND_ALPHA_ONLY, BLEND_ENABLED, BLEND_FIX_B_ALPHA, BLEND_WRITES_ALPHA};
use nativeres_core::lit_tiles::{TileRect, Tiles, COLUMNS, ROWS};
use nativeres_core::stencil_tiles::{self, Part};
use crate::marks::Pass as MarkPass;
use nativeres_core::texel_grid::{GridSampling, KeptCorners};
use nativeres_core::flat_color;
use nativeres_core::frame::{
    draw_flags, read_variant, test_flags, Draw, Frame, DIRECTIONAL_LIGHT_FLOATS, FrameVertex, GpuLights, GpuTransform, RawCamera, RawColors, RawTransform, ReadVariant,
    ReadWay, NO_RING_INDICES, RING_MEMO, RING_STRIP, STRIP_RUNS, stitched_strip, stitched_strip_counts, LIST_STRIPS, strip_list_triangles,
    write_strip_list,
};
use nativeres_core::texture;
use nativeres_core::light_kind::{self, LightKinds};
use nativeres_core::opaque_source::{
    alpha_test_is_one_sided, alpha_test_lets_255_pass, for_opaque_source, lowest_vertex_alpha, raw_vertex_span, samples_only_rows, used_alphas_reach, used_alphas_reach_batched,

    alpha_test_passes_from, vertex_alpha_needed,
};
use nativeres_core::texture::ALL_ROWS_OPAQUE;
use nativeres_core::vertex::VertexFormat;
use nativeres_core::side_codes;
use nativeres_core::alpha_codes::{self, AlphaCodes, Code, Gone};
use nativeres_core::zero_alpha;

use crate::arenas;
use crate::capture::{RAW_ARENA, RAW_ARENA_BYTES, VERTEX_ARENA, VERTEX_ARENA_VERTICES};
use crate::frame_pool::alloc as frame_pool_alloc;
use crate::gpu_textures::TextureObject;
use crate::gxm::{self, ProgramParameter};
use crate::programs::{AlphaOut, Kind, Programs, RawColor, RawUniforms, RawVariant, SPRITE_CORNERS};
use crate::render_stats::stats;
use crate::draw_ahead::{self, Ahead};
use nativeres_core::kept::Kept;
use nativeres_core::late_sky::{Pass, MOST_APART};
use crate::raw_uniforms::{self, RawValues};
use crate::near_pieces::{self, NearPieces};
use crate::{basic_programs, render_log, sys, SingleThreaded};

/// PSP screen pixels to Vita screen pixels.
const SCALE: f32 = 2.0;
/// Our own passes (unswizzle, target copies, presenting): no blending, all
/// four channels written as they are.
const COPY_BLEND: u32 = BLEND_WRITES_ALPHA;
/// The PSP's primitive types in index runs (frame.rs run_indices).
const PRIM_TRIANGLES: u16 = 3;
const PRIM_TRIANGLE_STRIP: u16 = 4;
const PRIM_SPRITES: u16 = 6;

/// Parts of the per-draw work left out, to measure
/// each one's CPU cost. 0 = draw normally. Bits: 1 no vertex stream /
/// sceGxmDraw, 2 no programs / uniforms, 4 no texture state, 8 stop right
/// after the indices, 16 no draw function (scissor/depth/cull only), 32
/// nothing per draw (the last two in frame_loop.rs). Only set while the
/// bench runs (pictures are wrong then).
pub static REDRAW_SKIP: AtomicU32 = AtomicU32::new(0);

/// Raw draws' clip coordinates x and y divided by this power of two, their
/// viewport's x and y scale multiplied by it (`use_raw_viewport`,
/// `raw_matrix`): the same pixels, but the GPU's clip band reaches this
/// many times farther across the screen. 1: the GPU's own band. Debug
/// `clipspread`.
///
/// 1 since 2026-12-24 (4 for three days): with 4 the GPU rasterizes ground
/// triangles in perspective whose corners lie far outside the screen, and
/// loses them in tile-shaped pieces. In Mototrax's races the flat ground
/// colour under the dirt showed there, in jagged patches (5,905 and 6,915
/// pixels of two frozen frames; 1 and 2: none). The layers that needed a
/// wider band, below, face the screen and have `FACING_CLIP_SPREAD`.
///
/// The GPU clips a triangle that reaches past a band around the screen
/// (measured: the band is in clip space, a smaller viewport left it where
/// it was), and the clipped triangle's depth can come out one float step
/// off, though all its corners have the same z and w: Phantasy Star
/// Portable draws its title's layers all at one depth with ">=" and depth
/// writes, and where the blue ring's quads (up to -286..819 x -374..655
/// PSP pixels) were clipped, the stored depth was 0.7897014 instead of
/// 0.78970134, so every later layer failed there: tile-shaped holes in the
/// logo and the menu (the PSP compares 16-bit depth, where the two tie;
/// nor does the GE clip at such a band). Spread 4 and 2: no holed ring
/// frame in 11-second films (1: 28-31); a frozen ring frame's error
/// against Sony's picture where it changed 26.8 -> 8.4; GPU time the same
/// (30.5 ms frozen). Elsewhere only triangles the GPU clipped are rounded
/// anew, a level up or down (MHF's fly-over, the God of War and MTX
/// titles: ~400-1,200 PSP pixels, as many closer to Sony's as farther).
///
/// Bit for bit before the clip: x / w times the scale, both changed by a
/// power of two. Kept within `MAX_VIEWPORT_HALF` (`raw_clip_spread`).
/// Draws that face the screen take `FACING_CLIP_SPREAD` instead.
pub static RAW_CLIP_SPREAD: AtomicU32 = AtomicU32::new(1);

/// The clip spread of unskinned raw draws whose layers face the screen
/// (core `facing::faces_screen`: one depth and one w per model plane), in
/// place of `RAW_CLIP_SPREAD`. Debug `facingspread`.
///
/// The band sits ~1.2-1.3 clip units out (the ring above: clean at x 1.2
/// with spread 2). A wider band is no gain past a point: the GPU then
/// rasterizes what it no longer clips, and corners some ~2,000 Vita pixels
/// or more from the screen's centre come out wrong. Phantasy Star
/// Portable's first title after a boot has a beam sweep over its layers
/// after the logo's flash, an additive quad of up to -1024..1490 x
/// -871..1103 PSP pixels (~2,500 Vita pixels left and right of the centre)
/// at the layers' depth. Clipped at the band of spread 1 or 2 it is drawn
/// as Sony draws it (a frozen sweep frame 2.2-2.3 levels from Sony's
/// picture); with 4 (band ~2,400 pixels out) it showed a hard band with
/// tile-shaped edges in the lower right; with 8 and 16 (not clipped at all)
/// it was not drawn: 11.8-16.7 levels from Sony, the whole diagonal glow
/// missing. The ring needs 2 (1: holed frames). Perspective draws keep
/// `RAW_CLIP_SPREAD` (core `facing` says why).
pub static FACING_CLIP_SPREAD: AtomicU32 = AtomicU32::new(2);

/// The largest viewport half-size a clip spread may make (a spread of 16
/// for our 960x544 targets, half 7680, as `facingspread 16` can still ask).
const MAX_VIEWPORT_HALF: f32 = 8192.0;

/// The clip spread `wanted` for a target of `half_width` x `half_height`
/// (pixels): taken down to a power of two, then halved until the viewport
/// fits `MAX_VIEWPORT_HALF`; at least 1.
fn raw_clip_spread(wanted: u32, half_width: f32, half_height: f32) -> f32 {
    let wanted = wanted.max(1);
    let mut spread = 1u32 << (31 - wanted.leading_zeros());
    while spread > 1 && half_width.max(half_height) * spread as f32 > MAX_VIEWPORT_HALF {
        spread /= 2;
    }
    spread as f32
}

/// What a draw's preparation takes over from the draws before it instead of
/// working it out again (`memos`, a bit each): a race frame of Need for Speed
/// has ~800 draws of 23 kinds of state, ~250 objects and ~160 textures.
/// Everything remembered is a function of what it is remembered by: the same
/// picture. All on by default; debug `drawmemo <bits>`, 0 = as before.
pub static DRAW_MEMO: AtomicU32 = AtomicU32::new(u32::MAX);

/// The bits of `DRAW_MEMO`.
pub mod memos {
    /// The opaque check asks no vertices of a format without alpha.
    pub const NO_ALPHA: u32 = 1;
    /// Objects far from the camera (near_pieces.rs), and the helper's sweep
    /// for the draws that need it (draw_ahead.rs).
    pub const NEAR: u32 = 2;
    /// A texture's words with the draw's filter, wrap mode and palette.
    pub const TEXTURE: u32 = 4;
    /// The raw program for a format, its colour rules and light set.
    pub const PROGRAM: u32 = 8;
    /// A raw draw's programs and fragment uniforms: those of an earlier draw
    /// of the scene in the same state (`KINDS`).
    pub const KINDS: u32 = 16;
    /// The triangles next to the camera of an earlier draw of the scene with
    /// the same triangles and object (`NEAR_FOUND`).
    pub const NEAR_AGAIN: u32 = 32;
    /// `KINDS` too for draws whose fog is asked and for draws under a scissor with clip distances.
    pub const MORE_KINDS: u32 = 64;
    /// The places of the raw programs' uniforms (raw_uniforms.rs).
    pub const UNIFORMS: u32 = 128;
    /// The raw program of an earlier draw of the scene (`RAW_CHOICES`).
    pub const PROGRAMS: u32 = 256;
    /// How an object lies on the screen (core `facing::Look`), for all its
    /// draws, asked before a draw's vertices are looked up.
    pub const LOOK: u32 = 512;
    /// No texture asked for its size where no setting needs it (core
    /// `ge_grid::asks_textures`).
    pub const NO_FILTER: u32 = 1024;
    /// A draw's kind by what is asked of its light set and texture (core
    /// `light_kind`), not by which they are.
    pub const FEWER_KINDS: u32 = 2048;
    /// A raw draw in the state of an earlier one goes straight to its
    /// programs (`Draws::draw_straight`).
    pub const STRAIGHT: u32 = 4096;
    /// The length of a strip in the index ring from the frame (core
    /// `Frame::draw_ring_count`), not counted from the draw's index runs.
    pub const RING_COUNT: u32 = 8192;
}

pub(crate) fn draw_memo(bit: u32) -> bool {
    DRAW_MEMO.load(Ordering::Relaxed) & bit != 0
}

/// Debug `uniformreuse 0|1` (1, default): a frame-read draw keeps the
/// fragment uniform buffer of the read draw before it when its program and
/// every value it would write are the same (`ReadUniforms`), and a vertex
/// program switch reserves no buffer of its own when its caller reserves
/// and fills one right after (`use_transform`, `use_raw_transform`). The
/// GPU reads the same values either way. 0: a fresh buffer every time, as
/// before.
pub static UNIFORM_REUSE: AtomicU8 = AtomicU8::new(1);

/// Debug `cornerruns 0-3` (3, default): how draws' own corners go into
/// the frame pool (core `corner_run`, the same bits). Bit 0: placed two
/// at a time in NEON; bit 1: only those of the triangles the black-texel cull
/// left. 0: one after another on the VFP, all of them, as before.
/// (renderstats `corners_placed`, `corners_left`.)
pub static CORNER_RUNS: AtomicU8 = AtomicU8::new(3);

/// Fragment default uniform buffers reserved so far (display thread;
/// wraps): a read draw's kept buffer must still be the one in use.
static FRAGMENT_RESERVES: AtomicU32 = AtomicU32::new(0);
/// The one in use: the last, or the one of a kind of draws (`KINDS`).
static FRAGMENT_IN_USE: AtomicU32 = AtomicU32::new(0);

/// Display thread: a fragment uniform buffer of its own is in use from now on.
fn new_fragment_buffer() {
    stats().fragment_reserves += 1;
    let number = FRAGMENT_RESERVES.load(Ordering::Relaxed).wrapping_add(1);
    FRAGMENT_RESERVES.store(number, Ordering::Relaxed);
    FRAGMENT_IN_USE.store(number, Ordering::Relaxed);
}

/// The most uniforms a frame-read program gets (`read_fragment_uniforms`:
/// stencil test 1, cut 9, dither 4, stencil 2, fog, alpha test, slope,
/// blend fix, texture size 1 each = 21).
const READ_UNIFORMS_MOST: usize = 24;
const _: () = assert!(1 + 9 + 4 + 2 + 5 <= READ_UNIFORMS_MOST);

/// What `read_fragment_uniforms` writes into a fragment uniform buffer:
/// each parameter with its four floats (as bits, in the order written).
#[derive(Clone, Copy)]
struct ReadUniforms {
    count: usize,
    values: [(*const ProgramParameter, [u32; 4]); READ_UNIFORMS_MOST],
}

impl ReadUniforms {
    const EMPTY: Self = Self { count: 0, values: [(null(), [0; 4]); READ_UNIFORMS_MOST] };

    /// One uniform of four floats; none for a parameter the program lacks
    /// (as `set_uniform`). The list never fills up (the assertion on
    /// `READ_UNIFORMS_MOST`).
    fn push(&mut self, parameter: *const ProgramParameter, values: &[f32; 4]) {
        if parameter.is_null() {
            return;
        }
        if let Some(slot) = self.values.get_mut(self.count) {
            *slot = (parameter, bits(values));
            self.count += 1;
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.count == other.count
            && self.values[..self.count].iter().zip(&other.values[..other.count]).all(|(a, b)| a.0 == b.0 && same_words(&a.1, &b.1))
    }

    fn write(&self, buffer: *mut c_void) {
        for (parameter, values) in &self.values[..self.count] {
            // Floats as bits: the same four words.
            set_uniform(buffer, *parameter, 4, values.as_ptr() as *const f32);
        }
    }
}

/// The read uniforms as last written: for which fragment program, into the
/// buffer of which reserve (`FRAGMENT_RESERVES` after it), and where that is
/// if it can be set again (null: GXM's ring has it).
#[derive(Clone, Copy)]
struct KeptReadUniforms {
    program: *const gxm::FragmentProgram,
    reserve: u32,
    buffer: *const c_void,
    uniforms: ReadUniforms,
}

/// Measuring only (0 = off): each textured draw is issued this many times
/// more (pictures are wrong then), to see what the GPU's geometry work
/// costs (with `GPU_CLIP_ROWS` 1: hardly any pixels).
pub static DRAW_REPEAT: AtomicI32 = AtomicI32::new(0);
/// Frame draws GXM refused (sceGxmDraw < 0) and the last refusal's code
/// (debug "drawerrors"; the first few are also logged).
pub static DRAW_ERRORS: AtomicU32 = AtomicU32::new(0);
pub static LAST_DRAW_ERROR: AtomicU32 = AtomicU32::new(0);
/// Debug "nodepth 1": every draw without the depth test (diagnosis).
pub static NO_DEPTH: AtomicI32 = AtomicI32::new(0);

/// A textured frame draw's `sceGxmDraw` (the programs, state and streams
/// set), unless a debug tool issues it itself (`debug_hooks::Point::DrawIssue`,
/// e.g. a joined draw drawn as its parts; nothing of it in the release build).
///
/// # Safety
/// As `sceGxmDraw`: `indices` holds `count` indices the GPU may read.
#[inline(always)]
unsafe fn issue_draw(primitive: u32, indices: *const u16, count: u32, draw: &Draw, stream: *const c_void) {
    if nativeres_core::debug_hooks::ENABLED {
        let words = [indices as u32, count, primitive, draw.first_index, stream as u32, draw.vertex_format];
        if nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::DrawIssue, words.as_ptr() as u32, 0) != 0 {
            return;
        }
    }
    note_draw_result(gxm::sceGxmDraw(context(), primitive, gxm::INDEX_FORMAT_U16, indices as *const c_void, count));
}

/// Counts and logs a refused frame draw.
fn note_draw_result(result: i32) {
    if result >= 0 {
        return;
    }
    let count = DRAW_ERRORS.fetch_add(1, Ordering::Relaxed);
    LAST_DRAW_ERROR.store(result as u32, Ordering::Relaxed);
    if count < 8 {
        render_log::line(format_args!("sceGxmDraw refused a draw: {:08x}
", result));
    }
}

/// Draw checks (off by default since 2026-11-10, after the frame pool
/// ended the GPU crashes: ~0.6-0.8 ms of display CPU per frame). Before each textured draw goes to the GPU, the bytes its
/// vertex streams would be read from (first vertex + highest index x
/// stride, plus one vertex) must lie in the memory mapped for that kind of
/// draw: PSP RAM (zero copy), the raw arena, the vertex cache arena, or the
/// vertices just copied into the frame pool; the sprite corner table too. A
/// draw outside is skipped and logged (render log "drawcheck: ..."). Made
/// after a GPU crash (2026-11-09): a GPU reading out of bounds was one
/// suspect.
pub static DRAW_CHECKS: AtomicI32 = AtomicI32::new(0);
pub static DRAW_CHECK_FAILURES: AtomicU32 = AtomicU32::new(0);

/// 1 (default); 0, for measuring only, draws
/// alpha-tested draws with the plain textured program (no discard; wrong
/// picture), to see what the discard costs the GPU.
pub static ALPHA_SHADER: AtomicI32 = AtomicI32::new(1);

/// Per-draw timing (render statistics convert_us / indices_us), off by
/// default: one sceKernelGetProcessTimeWide costs ~2.4 us on
/// the Vita, and the draw loop took four per textured draw (~5 ms per MTX
/// race frame went to measuring). Off, those two figures stay 0.
pub static DRAW_TIMING: AtomicI32 = AtomicI32::new(0);

/// Back-face culling off, on (default), or with the
/// windings swapped (to check which GXM winding is which).
pub static CULL_MODE: AtomicU8 = AtomicU8::new(1);

/// For the next drawn frame, the draws that still get the
/// discard program, counted by their tests and blend words (render log).
pub static ALPHA_LOG: AtomicI32 = AtomicI32::new(0);

/// Raw draws neither skinned nor lit with lights get the plain raw program:
/// the full program costs every vertex its skinning and lighting code,
/// switched off by uniforms or not (GPU time). 1 = on (default).
pub static RAW_PLAIN: AtomicI32 = AtomicI32::new(1);

/// Raw draws lit with lights or skinned get the smallest program that takes
/// them: one bone with lights, up to four bones with lights, else the full
/// program (nativeres_raw_v.cg's variants; 2026-11-17, MTX's race start with
/// ~290 small rider draws: GPU 24.8 -> 22.6 ms, picture identical). 0 = only
/// the plain and the full program, as before. 1 = on (default).
pub static RAW_VARIANTS: AtomicI32 = AtomicI32::new(1);

/// Lit one- and four-bone draws whose light set is flat (core `light_kind::is_flat`) get
/// the flat programs (`RawVariant::Lit1Flat` / `Lit4Flat`: no pow, three
/// lights; the same picture). 1 = on (default), 0 = the general ones.
pub static RAW_FLAT_LIGHTS: AtomicI32 = AtomicI32::new(1);

/// Raw draws but the full program's get the program for their vertex colour
/// format (programs.rs `RawColor`: one decode, 50-70 fewer instructions per
/// vertex; the same picture). 1 = on (default), 0 = the generic ones.
pub static RAW_FIXED_COLOR: AtomicI32 = AtomicI32::new(1);

/// Draws into the PSP's 16-bit framebuffers (`draw_flags::
/// TARGET_FORMAT_SHIFT`, Monster Hunter Freedom) get the frame-read
/// programs, which blend themselves and cut the colour to the target's bits
/// as the GE does (2026-11-17: MHF's guild hall was ~7 levels brighter and
/// greyer than Sony's: faint additive glow passes the PSP's 5 bits drop).
/// 1 = on (default: the fast programs where they fit, core frame.rs
/// `read_variant`), 0 = blended in 8 bits as before; 2 = measuring only:
/// the generic frame-read program writes the colour unblended and uncut;
/// 3 = the generic program for every such draw (to compare pictures);
/// 4 = normal alpha blends without the frame read (`ReadWay::Precut`);
/// measuring: 5 = only unblended draws cut, 6 = only blended ones.
pub static TARGET_CUT: AtomicI32 = AtomicI32::new(1);

/// Normal and additive blends into 8-bit targets read the frame and blend
/// as the GE does (core frame.rs `wide_variant`): 1 = while the game reads
/// its targets' alpha (`keep_target_alpha`: God of War's stencil, every
/// frame; default), 2 = in every frame (the games of core
/// `game_quirks::exact_blends`), 0 = never (GXM's blending, rounded
/// once: every normal blend ~0.5 levels brighter than the GE's truncated
/// terms, piling up under overdraw). GoW's picture vs Sony: title 7.42 ->
/// 5.88, gameplay 5.90 -> 5.49 at +19.5 / +7.0 ms GPU per frame; MTX's
/// paused race +4.1 ms (30.15 -> 34.21, past its 30 fps budget) for a
/// small gain: hence not everywhere (2026-11-23).
pub static BLEND_8888: AtomicI32 = AtomicI32::new(1);

/// Unblended textured draws that write one stencil value (God of War's whole
/// world: 0) by a program that writes it as the alpha itself, without GXM
/// blending (1, `Kind::TexturedStencil`): opaque to the GPU, which then shades
/// only what stays visible. Or as before (0): the value 0 by GXM's alpha
/// factors ZERO, ZERO, others by the BLEND_FIX program; 2: every value by that
/// one (measuring). The same pixels. renderstats `stencil_own_draws`.
/// Debug `opaquestencil`.
pub static OPAQUE_STENCIL: AtomicU32 = AtomicU32::new(1);

/// FIX B onto 8-bit targets (core `ReadWay::FixB`) by its own program (1,
/// default) or, as before, the generic one (0; for A/Bs: the same pixels).
pub static FIX_B_PROGRAM: AtomicI32 = AtomicI32::new(1);

/// Blends with the GE's source factor 2 x source alpha beside the plain
/// alpha (core `blend::doubles_source_alpha`: Persona 2's world) by the flat
/// program's sibling that multiplies the colour itself, GXM adding the
/// target's part (1, default), or all by the generic frame-read program (0:
/// the target's part cut as the GE cuts it, at 2.5 times the cost). Debug
/// `doubleprogram`.
pub static DOUBLE_PROGRAM: AtomicI32 = AtomicI32::new(1);

/// Normal blends into 8-bit targets that write a stencil value without a
/// test (core `wide_stencil_write`: Kenka Bancho's world) by the fast
/// program that writes the value (1, default; core `wide_stencil_variant`)
/// or, as before, the generic one (0; for A/Bs: the same pixels). Debug
/// `widestencil 2|1`.
pub static WIDE_STENCIL_FAST: AtomicI32 = AtomicI32::new(1);

/// Normal blends into 8-bit targets whose stencil state tests the target's
/// alpha and writes nothing (Kenka Bancho's HUD flames over a fight) by the
/// fast program's twin that does the test (1, default; core
/// `wide_stencil_test_variant`: 39 instructions per pixel) or, as before,
/// the generic one (0; 180: the same pixels). So are normal and additive ones
/// that also write a value where the test passes (core
/// `wide_stencil_mark_variant`: God of War's blood and glow sprites). Debug
/// `widestest`.
pub static WIDE_STENCIL_TEST: AtomicI32 = AtomicI32::new(1);

/// Textured normal alpha blends into 5551 whose every fragment is opaque
/// (an opaque texture, vertex alphas 255: core `opaque_source`) are drawn
/// with the unblended frame-read program (no frame read; the same
/// picture). 1 = on (default), 0 = the normal one.
pub static OPAQUE_SOURCES: AtomicI32 = AtomicI32::new(1);

/// With `OPAQUE_SOURCES`, additive blends (source alpha, one) into 8-bit
/// targets whose every fragment is opaque go to GXM's blending, as the
/// normal ones there: the GE's source term t(c, 255) = ((2c + 1) 511) >> 10
/// is c for every c in 0..255 (1022c + 511 lies between 1024c and
/// 1024c + 1023), so the GE adds c + d saturated; GXM's factor is 1.0 and
/// its add of two bytes, saturated, is exact. The program without a frame
/// read (one vertex colour: nativeres_textured_const_f.cg, 9 instructions)
/// instead of the 8-bit add one (22): Kenka Bancho's afterimage trail laid
/// over the whole screen. 1 = on, 0 = the frame-read program (debug
/// `opaqueadd`).
pub static OPAQUE_ADD: AtomicI32 = AtomicI32::new(1);

/// Alpha-tested textured draws whose every fragment is opaque (as for
/// `OPAQUE_SOURCES`, any target) drop a test that lets alpha 255 pass:
/// the program without `discard`, the same picture (core
/// `alpha_test_lets_255_pass`; MHF's ground, alpha test >= 128).
/// 1 = on (default), 0 = the tested program.
pub static OPAQUE_UNTESTED: AtomicI32 = AtomicI32::new(1);

/// Textured draws without fog and without a separate specular colour (most
/// 2D: Final Fantasy's tile maps and clouds) go through the flat program
/// (nativeres_textured_flat_f.cg: 14 instructions per pixel instead of 31,
/// the same pixels). 1 = on (default), 0 = the full program.
pub static FLAT_SHADING: AtomicI32 = AtomicI32::new(1);

/// Draws into off-screen targets reading one of our targets with the linear
/// filter (core `ge_filter_read`) filter as the GE does, through the
/// GE_FILTER programs (four point samples, 1/16 fractions, truncated lerps):
/// 1 = on (default), 0 = the GPU's filter, which rounds (God of War's bloom
/// ~1.6 levels brighter than the PSP's),
/// 2 = measuring: also the draws onto the screen (GoW +18..71 ms GPU).
pub static GE_FILTER: AtomicI32 = AtomicI32::new(1);

/// Such a draw takes the four texels of a target that is sampled whole from one
/// gather (the GE_SHORT twin of the program it has without the filter) instead
/// of four reads: core `gather_target`. The same pixels, 24-45 instructions a
/// fragment in place of 67-80. 0 = the GE_FILTER programs, 1 = for off-screen
/// targets, 2 = for the 960x544 ones too (the default). Debug `targetgather`.
pub static TARGET_GATHER: AtomicU32 = AtomicU32::new(2);

/// A masked alpha test (`masked_alpha_test_uniform`) of a draw that GXM blends
/// (no frame-read program chosen, no FIX B, no stencil state) takes the
/// alpha-test program with the mask (`Kind::TexturedTestMask`) instead of the
/// generic frame-read one: the same test and shading, and GXM's blend where
/// the generic program would blend in floats as GXM does for such a draw
/// anyway (God of War's bright pass: ONE, ONE into an 8-bit target, exact in
/// both). 180 -> 43 instructions a fragment. 1 = on (default), 0 = the generic
/// program. Debug `maskedtest`.
pub static MASKED_TEST: AtomicI32 = AtomicI32::new(1);

/// Draws on the texel grid whose triangles the GE samples off the texel's
/// centre take the TEXEL_SNAP programs (core texel_grid.rs `GridSampling`):
/// 1 = on (default), 0 = the nearest texel in every triangle, as before
/// (the programs alone; core `TEXEL_SNAP`, debug `texelsnap`, turns the
/// offsets off).
pub static SNAP_PROGRAMS: AtomicI32 = AtomicI32::new(1);

/// How draws sampled at the PSP pixel's centre (core texel_grid.rs
/// `GridSampling::is_centre`) find their program, added up; debug
/// `centreprograms`, the same pixels whatever it is:
/// 1 = one whose texture no TEXEL_SNAP program can read (a view of one of
/// our targets: Need for Speed Underground Rivals adds its glow buffer over
/// the whole screen) keeps its fast program instead of paying for the
/// generic one, which then samples it just the same;
/// 2 = the 565 ways' own twins (programs.rs `read_centre_gxp`: 49-74
/// instructions a pixel, the generic one's 218).
pub static CENTRE_PROGRAMS: AtomicU32 = AtomicU32::new(3);

/// Layers on the texel grid into 5551 targets without fog take the short
/// twins of their programs where there are any (programs.rs
/// `short_snap_program`): the additive way has no other twin (the generic
/// program's 218 instructions a pixel), the normal and opaque ones a longer
/// one. The same pixels. 1 = on (default), 0 = as before 2026-12-22. Debug
/// `shortsnap`.
pub static SHORT_SNAPS: AtomicU32 = AtomicU32::new(1);

/// Draws into 16-bit targets with a separate specular colour (LIGHTMODE 1)
/// by the fast program that adds it (core `ReadVariant::with_specular`), or
/// by the plain fast ones where no light gives a specular part
/// (`specular_part`) (1, default), or all by the generic one (0); the same
/// pixels. Debug `specprogram`.
pub static SPECULAR_PROGRAM: AtomicU32 = AtomicU32::new(1);

/// Textured draws added one to one onto a 565 target (core `ReadWay::One`)
/// by their own program (1, default) or the generic one (0); the same
/// pixels. Debug `oneprogram`.
pub static ONE_PROGRAM: AtomicU32 = AtomicU32::new(1);

/// Textured draws into a 565 target that keep the larger of colour and
/// target (core `ReadWay::Max`) by their own program (1, default) or the
/// generic one (0); the same pixels. Debug `maxprogram`.
pub static MAX_PROGRAM: AtomicU32 = AtomicU32::new(1);

/// Raw 3D sprites added onto a 565 target by their own program (1, default;
/// core `ReadWay::SpriteAdd`) or the one every draw takes (0: the sprites'
/// alpha without core `SPRITE_FILTER_LOSS`, a hair too bright). Debug
/// `spriteprogram`.
pub static SPRITE_PROGRAM: AtomicU32 = AtomicU32::new(1);

/// Whether textured `draw` may take the flat program: no fog, no specular
/// part (the two parts it leaves out).
fn flat_shading(frame: &Frame, draw: &Draw) -> bool {
    draw.flags & draw_flags::FOG == 0 && FLAT_SHADING.load(Ordering::Relaxed) != 0 && !specular_part(frame, draw)
}

/// Debug "zeroalpha 0|1|2": blended draws leave out the triangles whose
/// three corners have alpha 0, where such a fragment keeps the target (1,
/// the default; core zero_alpha: God of War's cloud layer, most of which
/// is faded out), or draw them all (0). The same picture either way. 2: as
/// 1 with every zero-copy draw read every frame (no `zero_alpha::Memo`),
/// to measure what the memo saves. 3: as 1 with the reading as it was
/// before (the memo asked after the draw's texel test, colour rules and
/// window are made; every copy out of PSP RAM a whole window), to measure
/// what asking first and `VertexWindow::wanted` save. 4: as 1, each
/// triangle's corners read and compared as they come (as before 2026-12-25)
/// instead of coded ahead (core `alpha_codes`; renderstats `alpha0_coded`).
pub static ZERO_ALPHA: AtomicI32 = AtomicI32::new(1);

/// Debug "blackcodes 0|1": `cull_black_triangles` asks each vertex once on
/// which sides of the lit texels it is, ahead (1, the default; core
/// `side_codes`), or the corners of each triangle (0). The same triangles
/// either way.
pub static BLACK_CODES: AtomicBool = AtomicBool::new(true);

/// Debug "blacktiles 0|1": where the triangles `cull_black_triangles` keeps
/// are large, they are drawn only in the tiles of GXM's region clip in which they
/// can sample non-black texels (1, the default; core
/// `BlackOutside::lit_tiles`), or everywhere (0). The same picture either way.
pub static BLACK_TILES: AtomicBool = AtomicBool::new(true);

/// The longest index list `cull_zero_alpha` looks at (its room; God of
/// War's cloud layer is one strip of ~1,800 indices). Longer draws are
/// drawn whole.
const ZERO_ALPHA_MOST_INDICES: usize = 4096;

/// Raw vertices in PSP RAM (zero copy), read through a window of them
/// copied in bursts. PSP RAM is not cached: a single load costs ~0.8 us
/// under load, a burst of 128 bytes about the same and 256 bytes ~1.75 us
/// (docs/vita-performance.md "PSP RAM seen from the Vita"), so whole
/// vertices 256 bytes at a time are several times cheaper than one alpha
/// byte each (God of War's cloud layer, ~1,800 vertices of 24 bytes: 1.5 ms
/// a frame byte by byte). Not more at a time, and no more than the cull
/// will ask for next (`wanted`): most of its strips are ~6 vertices, and
/// the bytes behind one cost the same whether or not the next strip is
/// there. (Alphas and texture coordinates come from the same copy.)
pub(crate) struct VertexWindow<'a> {
    /// The vertices in PSP RAM, vertex 0 at the start.
    source: &'a [u8],
    stride: usize,
    /// The whole vertices the room holds: from a word's start, and behind
    /// the 1 to 3 bytes before a vertex that starts inside a word. Worked
    /// out once a draw: the Cortex-A9 has no divide instruction, and the
    /// two divisions of every copy were calls into the runtime.
    fit: [u32; 2],
    /// The draw's index runs (`[type, count, first vertex]` each; empty for
    /// a draw with an index list), and the run the last copy began in.
    runs: &'a [u16],
    run: usize,
    /// The copy (words, so that the burst copy finds it aligned): `skip`
    /// bytes before vertex `first`, then `count` whole vertices. Not set to
    /// 0 for each draw: only what `fill` wrote is handed out.
    room: core::mem::MaybeUninit<[u32; VERTEX_WINDOW_BYTES / 4]>,
    skip: usize,
    first: u32,
    count: u32,
    /// Copies made so far, and their bytes.
    fills: u32,
    fill_bytes: u32,
}

const VERTEX_WINDOW_BYTES: usize = 256;

impl<'a> VertexWindow<'a> {
    pub(crate) fn new(stride: usize, source: &'a [u8], runs: &'a [u16]) -> Self {
        let fit = if stride == 0 { [0, 0] } else { [(VERTEX_WINDOW_BYTES / stride) as u32, ((VERTEX_WINDOW_BYTES - 3) / stride) as u32] };
        Self { source, stride, fit, runs, run: 0, room: core::mem::MaybeUninit::uninit(), skip: 0, first: 0, count: 0, fills: 0, fill_bytes: 0 }
    }

    /// The copied bytes from vertex number `vertex` on (as vertex 0); None
    /// for a vertex outside the block. Vertices asked for in rising order
    /// (a strip's) are copied once.
    pub(crate) fn at(&mut self, vertex: u16) -> Option<&[u8]> {
        let vertex = vertex as u32;
        if vertex.wrapping_sub(self.first) >= self.count && !self.fill(vertex) {
            return None;
        }
        let from = self.skip + (vertex - self.first) as usize * self.stride;
        let to = self.skip + self.count as usize * self.stride;
        // Safe: `fill` wrote the room's first `to` bytes (`skip` and `count` vertices,
        // inside the room), and `vertex` is one of them: from < to.
        Some(unsafe { core::slice::from_raw_parts((self.room.as_ptr() as *const u8).add(from), to - from) })
    }

    /// How many vertices from `vertex` on the cull asks for next: the rest
    /// of the index run `vertex` lies in, and the runs after it for as long
    /// as each begins where the one before ended (back to back in PSP RAM:
    /// one copy for them). Everything (`u32::MAX`) for a draw without runs
    /// or a vertex in none of the next few runs. Only a hint that bounds
    /// what `fill` copies: a vertex outside a copy is copied when asked for.
    fn wanted(&mut self, vertex: u32) -> u32 {
        let runs = self.runs;
        let total = runs.len() / 3;
        // The run holding `vertex`: the last one found or one of the next
        // three (the cull goes through the runs in their order; after the
        // last comes the first, for a second pass).
        let mut k = self.run;
        let mut found = None;
        for _ in 0..total.min(4) {
            let (count, base) = (runs[3 * k + 1] as u32, runs[3 * k + 2] as u32);
            if vertex.wrapping_sub(base) < count {
                found = Some(base + count);
                break;
            }
            k = if k + 1 < total { k + 1 } else { 0 };
        }
        let Some(mut end) = found else { return u32::MAX };
        self.run = k;
        let most = vertex + self.fit[0];
        let mut next = k + 1;
        while end < most && next < total && runs[3 * next + 2] as u32 == end {
            end += runs[3 * next + 1] as u32;
            next += 1;
        }
        end - vertex
    }

    /// Copies the vertices from `vertex` on, as many as fit and are asked
    /// for next (`wanted`); false if there is none.
    fn fill(&mut self, vertex: u32) -> bool {
        let stride = self.stride;
        let start = vertex as usize * stride;
        if stride == 0 || start >= self.source.len() {
            return false;
        }
        // From the word the vertex starts in (the burst copy wants both ends aligned).
        let skip = (self.source.as_ptr() as usize + start) & 3;
        // (Debug "zeroalpha 3": a whole window every time, as before.)
        let wanted = if ZERO_ALPHA.load(Ordering::Relaxed) == 3 { u32::MAX } else { self.wanted(vertex) };
        let mut count = self.fit[(skip != 0) as usize].min(wanted) as usize;
        if start + count * stride > self.source.len() {
            count = (self.source.len() - start) / stride; // the block's end: the one division left
        }
        if count == 0 {
            return false;
        }
        let bytes = skip + count * stride;
        // Safe: `count` whole vertices from `start` lie in `source`; the up to 3 bytes
        // before them are still PSP RAM (its mapping starts at a page); the room holds
        // them (`fit`: `count` vertices behind `skip` bytes are at most its size).
        unsafe {
            crate::platform::psp_copy(self.room.as_mut_ptr() as *mut u8, self.source.as_ptr().add(start).sub(skip), bytes as u32);
        }
        self.fills += 1;
        self.fill_bytes += bytes as u32;
        (self.skip, self.first, self.count) = (skip, vertex, count as u32);
        true
    }
}

/// A draw's corners placed on the PSP's pixels (`placed_vertices`): the
/// corners, a list counting them, how many.
pub(crate) type Placed = (*const FrameVertex, *const u16, u32);

/// `Draws::placed_vertices`, in memory from `alloc` (size, alignment).
/// `kept`: the draw's corners, if its grid test kept them; `copied`: the
/// vertices of a raw one read in place (core `texel_grid::copy_in_place`).
#[inline(never)]
pub(crate) fn placed_vertices(
    frame: &Frame,
    draw: &Draw,
    grid: &GridSampling,
    copied: Option<nativeres_core::vertex_room::Copied>,
    kept: Option<&KeptCorners>,
    alloc: &mut dyn FnMut(u32, u32) -> *mut c_void,
) -> Option<Placed> {
    if !grid.upright || frame.separate_specular(draw) {
        return None;
    }
    let count = 3 * grid.triangles;
    let vertices = alloc((count * core::mem::size_of::<FrameVertex>()) as u32, 16) as *mut FrameVertex;
    let list = alloc(2 * count as u32, 2) as *mut u16;
    if vertices.is_null() || list.is_null() {
        return None;
    }
    // Safe: room for `count` of each.
    let (corners, numbers) = unsafe { (core::slice::from_raw_parts_mut(vertices, count), core::slice::from_raw_parts_mut(list, count)) };
    if !nativeres_core::texel_grid::placed_corners(frame, draw, grid, copied, kept, corners) {
        return None;
    }
    numbers.iter_mut().enumerate().for_each(|(i, number)| *number = i as u16);
    Some((vertices as *const FrameVertex, list as *const u16, count as u32))
}

/// A window frame in two draws (`Draws::line_tiles`), in the frame pool.
struct LineTiles {
    /// What is left at the PSP pixel's centre.
    centre: Placed,
    /// The lines: corners, a list of them, how many it has.
    lines: (*const basic_programs::ColorVertex, *const u16, u32),
}

/// Triangles that sample only texels of alpha 0 join the zero-alpha cull
/// (core `zero_alpha::TexelTest`, the textures' `texture::TexelMask`s): God
/// of War's light streaks. 1 = on (default), 0 = only the vertices' alphas.
/// Debug `zerotexels`.
pub static ZERO_TEXELS: AtomicI32 = AtomicI32::new(1);

/// Alpha-tested draws whose test fails alpha 0 (core `zero_alpha::rejects_zero`)
/// join that cull by their texels whatever they write: the GE writes no
/// color, depth or stencil for a fragment that fails. God of War's shore
/// layers of blend 0x0C0 ("alpha > 0x80", depth and stencil written) sample
/// a 256x32 texture that is transparent but for a few spots: ~99 % of their
/// fragments fail the test after the GE's filter, and 9 in 10 lie in
/// triangles without a visible texel. Only draws whose texture has a mask
/// (`TexelMask`) read their vertices for it. 1 = on, 0 = drawn, the
/// test killing every fragment (the default: no GPU time saved in a queued shore
/// frame, and Mototrax's race pays 1.2 ms of display thread for 0.2 ms of GPU).
/// Debug `testedtexels`.
pub static TESTED_TEXELS: AtomicI32 = AtomicI32::new(0);

/// What `Draws::zero_alpha_list` takes for a triangle without a visible fragment.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TexelCull {
    /// Three corners of alpha 0.
    Off,
    /// Those, and triangles that sample only transparent texels.
    Too,
    /// The same, but the draw is only worth reading if its texture has a mask:
    /// an alpha-tested mesh, whose corners seldom fade out (`TESTED_TEXELS`).
    Only,
}

/// The texel test for textured `draw` (no mip levels, its texture from the
/// cache with a `TexelMask`): the raw values that are transparent (4-bit
/// indices: those whose entry in the frame's palette has alpha 0). None if
/// no cell of the mask can go.
fn texel_test(frame: &Frame, draw: &Draw) -> Option<zero_alpha::TexelTest<'static>> {
    if ZERO_TEXELS.load(Ordering::Relaxed) == 0 || draw.flags & draw_flags::TEXTURED == 0 || draw.flags & draw_flags::MIPS != 0 {
        return None;
    }
    let mask = crate::textures::texel_mask(draw.texture as usize)?;
    let texture = frame.textures().get(draw.texture as usize)?;
    let transparent = if texture.format == nativeres_core::texture::format::CLUT4 {
        let words = &frame.palette_words[..(frame.palette_word_count as usize).min(frame.palette_words.len())];
        let mut table = [0u32; 256];
        crate::texture_palette(texture, words, &mut table);
        (0..16).filter(|&k| table[k] >> 24 == 0).fold(0u16, |bits, k| bits | 1 << k)
    } else {
        nativeres_core::texture::TexelMask::DIRECT_TRANSPARENT
    };
    let test = zero_alpha::TexelTest::new(
        mask,
        transparent,
        [texture.width.trailing_zeros() as u8, texture.height.trailing_zeros() as u8],
        draw.flags & draw_flags::LINEAR_FILTER != 0,
        [draw.flags & draw_flags::CLAMP_U != 0, draw.flags & draw_flags::CLAMP_V != 0],
    );
    test.any_transparent().then_some(test)
}

/// How a draw's triangles are stored, for `Draws::cull_shape`.
#[derive(Clone, Copy)]
struct CullShape<'a> {
    stored: &'a [u16],
    /// Index runs, drawn as one strip or (not `strip`) written out.
    runs: bool,
    strip: bool,
    /// The index memo's strip (`MEMO_STRIP`).
    memo_strip: bool,
    index_count: u32,
}

/// What `Draws::cull_shape` came across: triangles gone by their texels, and
/// whether any went.
#[derive(Default)]
struct Found {
    texels: core::cell::Cell<u32>,
    any: core::cell::Cell<bool>,
}

/// The cull of index runs `runs` written out as a triangle list of
/// `length` indices into `room` (as `draw_indices` does without strips),
/// into `out`; None where the list doesn't fit the room.
fn runs_as_list<C>(
    runs: &[u16],
    room: &mut core::mem::MaybeUninit<[u16; ZERO_ALPHA_MOST_INDICES]>,
    length: usize,
    corner: impl FnMut(u16) -> C,
    gone: impl FnMut(&C, &C, &C) -> bool,
    out: &mut [u16],
) -> Option<zero_alpha::Culled> {
    if length > ZERO_ALPHA_MOST_INDICES {
        return None;
    }
    let list = index_room(room, length);
    write_runs(runs, list);
    zero_alpha::cull_list_by(list, corner, gone, out)
}

/// The first `count` indices of `room` (at most its length), set to 0 and
/// handed out as a slice: a list on the stack initialised only as far as
/// the draw needs it (`zero_alpha_list`), not all 8 KiB on every call.
fn index_room(room: &mut core::mem::MaybeUninit<[u16; ZERO_ALPHA_MOST_INDICES]>, count: usize) -> &mut [u16] {
    let count = count.min(ZERO_ALPHA_MOST_INDICES);
    let first = room.as_mut_ptr() as *mut u16;
    // Safe: `count` u16s inside `room`, written before they are looked at.
    unsafe {
        core::ptr::write_bytes(first, 0, count);
        core::slice::from_raw_parts_mut(first, count)
    }
}

/// Flat draws whose vertices all have one colour and that need no PSP depth
/// go through the constant-colour program (nativeres_textured_const_f.cg:
/// the colour as a uniform; God of War's bloom add over the whole screen 54
/// -> 29 instructions per pixel, the same pixels). 1 = on (default), 0 = the
/// flat program. Debug `constcolor`.
pub static CONST_COLOR: AtomicI32 = AtomicI32::new(1);

/// The constant-colour program, nativeres_textured_const_f.cg:
/// 9 instructions per pixel instead of the plain flat program's 15, the same
/// texel rounding and the same product (its comment). 1 = on, 0 = the flat
/// program there, as before (debug `constplain`).
pub static CONST_PLAIN: AtomicI32 = AtomicI32::new(1);

/// Debug `slopeprograms`: slope-mode draws (setting `slopemip`) through
/// their SLOPE_LOD siblings (1, default) or at level 0 (0: the picture
/// without the setting), switchable on a paused frame for A/Bs.
pub static SLOPE_PROGRAMS: AtomicI32 = AtomicI32::new(1);

/// The one vertex colour of textured `draw` if it may take the
/// constant-colour program in place of the flat one (`flat_shading` holds):
/// vertices of ours (not raw or cached ones, whose colours the vertex
/// program works out) that all share a colour (core `constant_color`), and
/// no depth test, so the PSP depth the flat program writes is not used (the
/// PSP writes depth only with the test on; `use_depth` sets ALWAYS
/// without writes then).
fn const_color(frame: &Frame, draw: &Draw) -> Option<u32> {
    nativeres_core::opaque_source::constant_color(const_color_vertices(frame, draw)?)
}

/// `draw`'s vertices if their colors may go to the constant-color program
/// (`const_color`).
fn const_color_vertices<'a>(frame: &'a Frame, draw: &Draw) -> Option<&'a [FrameVertex]> {
    if CONST_COLOR.load(Ordering::Relaxed) == 0
        || draw.tests & test_flags::DEPTH_TEST != 0
        || draw.transform != 0
        || draw.flags & (draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES) != 0
    {
        return None;
    }
    let first = draw.first_vertex as usize;
    first.checked_add(draw.vertex_count as usize).and_then(|end| frame.vertices.get(first..end))
}

/// The alpha of raw `draw`'s vertices if they are all white with that one
/// alpha, without fog and colour doubling: vertices without a colour of their
/// own, coloured by the draw's rules (`RawColors::color`), not lit by the
/// GPU's lights. For `ReadWay::AddWhite` (debug `short5551`).
fn white_of_one_alpha(frame: &Frame, draw: &Draw) -> Option<u32> {
    if !nativeres_core::frame::SHORT_5551.load(Ordering::Relaxed)
        || draw.flags & (draw_flags::RAW_VERTICES | draw_flags::FOG | draw_flags::DOUBLE_COLOR) != draw_flags::RAW_VERTICES
        || VertexFormat(draw.vertex_format).color_format_bits() != 0
    {
        return None;
    }
    let colors = frame.raw_colors_of(draw)?;
    if colors.rules[0] == nativeres_core::raw_vertex::lighting::LIGHTS {
        return None;
    }
    let color = colors.color(None);
    (color & 0x00FF_FFFF == 0x00FF_FFFF).then_some(color >> 24)
}

/// True if textured `draw` samples only the first `rows` rows of its
/// texture (the opaque ones, `texture::opaque_rows`): any draw when all
/// are; else screen-space vertices with V clamped, by their largest v (core
/// `samples_only_rows`; NFS UR's title background). Counted in
/// `opaque_rows_draws`.
fn samples_opaque_rows(frame: &Frame, draw: &Draw, rows: u16) -> bool {
    if rows == ALL_ROWS_OPAQUE {
        return true;
    }
    if draw.flags & (draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES) != 0 || draw.transform != 0 {
        return false;
    }
    let Some(texture) = frame.textures().get(draw.texture as usize) else {
        return false;
    };
    let first = draw.first_vertex as usize;
    let only = first
        .checked_add(draw.vertex_count as usize)
        .and_then(|end| frame.vertices.get(first..end))
        .is_some_and(|vertices| samples_only_rows(vertices, draw.flags, texture.height, rows));
    if only {
        stats().opaque_rows_draws += 1;
    }
    only
}

/// Where raw `draw` (`draw_flags::RAW_VERTICES`) reads its vertices from:
/// the address of its window's vertex 0 and the end of the block the GPU
/// reads it from (PSP RAM as mapped for the GPU, or the raw arena). None
/// if that isn't there.
pub(crate) fn raw_window(frame: &Frame, draw: &Draw) -> Option<(usize, usize)> {
    if draw.flags & draw_flags::RAW_PSP_RAM != 0 {
        // Main RAM, or the plugin's VRAM copy (`raw_arena::VRAM_DIRECT`).
        let (place, region, region_bytes) = arenas::psp_ram_for_gpu(draw.first_vertex)?;
        Some((place, region + region_bytes as usize))
    } else {
        let arena = RAW_ARENA.load(Ordering::Relaxed) as usize;
        let arena_bytes = RAW_ARENA_BYTES.load(Ordering::Relaxed) as usize;
        let (raw_vertices, raw_vertices_len) = raw_vertices_of(frame);
        if raw_vertices.is_null() || draw.first_vertex >= raw_vertices_len {
            return None;
        }
        Some((raw_vertices as usize + draw.first_vertex as usize, arena + arena_bytes))
    }
}

/// Copies `bytes` bytes from `offset` after vertex 0 of `window`
/// (`raw_window`) into `room`; core `ge_grid::ReadVertices`.
pub(crate) fn read_raw(window: Option<(usize, usize)>, offset: usize, bytes: usize, room: &mut [u32; nativeres_core::ge_grid::READ_WORDS]) -> Option<usize> {
    let (place, end) = window?;
    let from = place + offset;
    let skip = from & 3;
    if from + bytes > end || skip + bytes > core::mem::size_of_val(room) {
        return None;
    }
    // Safe: inside the block the GPU reads the draw's vertices from,
    // mapped and only read (the up to 3 bytes before them too: its
    // mapping starts at a page), and inside the room.
    unsafe { crate::platform::psp_copy(room.as_mut_ptr() as *mut u8, (from - skip) as *const u8, (skip + bytes) as u32) };
    Some(skip)
}

/// The vertices raw `draw` reads in place from PSP RAM, if it does.
pub(crate) fn in_place<'a>(frame: &'a Frame, draw: &Draw) -> Option<nativeres_core::black_texels::InPlace<'a>> {
    if draw.flags & draw_flags::RAW_PSP_RAM == 0 {
        return None;
    }
    let (base, end) = raw_window(frame, draw)?;
    // Safe: from the draw's first vertex to the end of the block the GPU
    // reads it from, which stays mapped.
    let bytes = unsafe { core::slice::from_raw_parts(base as *const u8, end.checked_sub(base)?) };
    Some(nativeres_core::black_texels::InPlace { bytes, burst: crate::platform::psp_copy })
}

/// Stage C (frame_loop.rs early scene): what the frame's end writes into
/// the frame, for draws drawn while the capture still records it: where its
/// raw and cached draws read their vertices (`Frame::raw_vertices`,
/// `vertex_cache`) and the framebuffer it will show (`shown_framebuffer`).
#[derive(Clone, Copy)]
pub struct EarlyFrameEnd {
    pub bases: nativeres_core::early_frame::FrameBases,
    pub shown_framebuffer: u32,
}

/// Display thread only: set while early draws are drawn (`set_early_frame_end`).
static EARLY_FRAME_END: SingleThreaded<Option<EarlyFrameEnd>> = SingleThreaded::new(None);

/// Draws from now on are of a frame still being recorded (`Some`), or of
/// finished frames (`None`). Display thread only.
pub fn set_early_frame_end(end: Option<EarlyFrameEnd>) {
    // Safe: display thread only; the reference ends here.
    unsafe { *EARLY_FRAME_END.get() = end };
}

/// The frame's raw arena (base, length): the frame's own, or the early
/// frame's (`EARLY_FRAME_END`).
#[inline]
fn raw_vertices_of(frame: &Frame) -> (*const u8, u32) {
    // Safe: display thread only; a copy is taken.
    match unsafe { *EARLY_FRAME_END.get() } {
        Some(end) => (end.bases.raw_vertices, end.bases.raw_vertices_len),
        None => (frame.raw_vertices, frame.raw_vertices_len),
    }
}

/// The frame's vertex cache arena (base, length; as `raw_vertices_of`).
#[inline]
fn vertex_cache_of(frame: &Frame) -> (*const FrameVertex, u32) {
    // Safe: as above.
    match unsafe { *EARLY_FRAME_END.get() } {
        Some(end) => (end.bases.vertex_cache, end.bases.vertex_cache_len),
        None => (frame.vertex_cache, frame.vertex_cache_len),
    }
}

/// The index memo's corners the frame's draws with `MEMO_INDICES` read
/// (base, length; as `raw_vertices_of`).
#[inline]
fn memo_indices_of(frame: &Frame) -> (*const u16, u32) {
    // Safe: as above.
    match unsafe { *EARLY_FRAME_END.get() } {
        Some(end) => (end.bases.memo_indices, end.bases.memo_indices_len),
        None => (frame.memo_indices, frame.memo_indices_len),
    }
}

/// The framebuffer the frame shows (as `raw_vertices_of`).
#[inline]
fn shown_framebuffer_of(frame: &Frame) -> u32 {
    // Safe: as above.
    match unsafe { *EARLY_FRAME_END.get() } {
        Some(end) => end.shown_framebuffer,
        None => frame.shown_framebuffer,
    }
}

/// Where a draw's indices are, handed to the draw functions with the draw:
/// its stored indices (`index_count` of them; index runs if the draw has
/// `INDEX_RUNS`) and its entry in the index ring. A draw of a finished
/// frame takes both from the frame (`of_frame`). A draw drawn while its
/// frame is still being recorded (Stage C) has its indices in the capture's
/// lists and no ring entry yet (`NO_RING_INDICES`: its list is built in the
/// frame pool).
#[derive(Clone, Copy)]
pub struct DrawIndices<'a> {
    /// None if the draw's indices lie outside the list (the draw is not drawn).
    stored: Option<&'a [u16]>,
    /// `Frame::draw_ring_index` of the draw, `NO_RING_INDICES` if none.
    ring_entry: u32,
    /// `Frame::draw_ring_count` of the draw, if `ring_entry` is such a strip;
    /// else 0.
    ring_count: u16,
}

impl<'a> DrawIndices<'a> {
    /// Draw `draw_index` of the finished `frame`.
    #[inline]
    pub fn of_frame(frame: &'a Frame, draw: &Draw, draw_index: usize) -> Self {
        let stored = frame.stored_indices(draw);
        // (The table has an entry for each of the `MAX_DRAWS` draws.)
        let ring_entry = if frame.ring_indices.is_null() { NO_RING_INDICES } else { frame.draw_ring_index.get(draw_index).copied().unwrap_or(NO_RING_INDICES) };
        let ring_count = if ring_entry & (RING_STRIP | RING_MEMO) == RING_STRIP { frame.draw_ring_count[draw_index] } else { 0 };
        Self { stored, ring_entry, ring_count }
    }

    /// A draw whose `index_count` stored indices are `stored`, without a
    /// ring entry.
    #[inline]
    pub fn new(stored: &'a [u16]) -> Self {
        Self { stored: Some(stored), ring_entry: NO_RING_INDICES, ring_count: 0 }
    }

    /// A draw whose `index_count` stored indices are `stored`, with the
    /// `Frame::draw_ring_index` entry the frame's end gives it.
    #[inline]
    pub fn with_ring_entry(stored: &'a [u16], ring_entry: u32) -> Self {
        Self { stored: Some(stored), ring_entry, ring_count: 0 }
    }
}

/// True if every vertex of textured `draw` ends up with alpha 255
/// (`vertices_reach` 255).
fn vertices_opaque(frame: &Frame, draw: &Draw, indices: DrawIndices) -> bool {
    vertices_reach(frame, draw, indices, 0xFF)
}

/// True if every vertex of textured `draw` ends up with an alpha of at
/// least `target`: raw vertices by their lowest alpha and colour rules,
/// screen-space ones as they are. False where that isn't known cheaply
/// (vertices in model space or in the vertex cache, which the GPU may
/// light).
fn vertices_reach(frame: &Frame, draw: &Draw, indices: DrawIndices, target: u8) -> bool {
    if draw.flags & draw_flags::RAW_VERTICES == 0 {
        if draw.transform != 0 || draw.flags & draw_flags::CACHED_VERTICES != 0 {
            return false;
        }
        let first = draw.first_vertex as usize;
        return first
            .checked_add(draw.vertex_count as usize)
            .and_then(|end| frame.vertices.get(first..end))
            .is_some_and(|vertices| vertices.iter().all(|vertex| vertex.color >> 24 >= target as u32));
    }
    let Some(colors) = (match draw.raw_colors {
        0 => None,
        n if n <= frame.raw_colors_count => frame.raw_colors.get(n as usize - 1),
        _ => None,
    }) else {
        return false;
    };
    // Lit by the GPU: its light set decides the alpha (core
    // `lit_alpha_reaches`).
    let lights = frame.raw_light_set_of(draw);
    let format = VertexFormat(draw.vertex_format);
    // A format without vertex alpha (no colour, or 565: 255) asks no vertex:
    // the rules decide, as they would after the span, the window and the
    // marks were worked out (Need for Speed: 9 of 10 draws).
    if draw_memo(memos::NO_ALPHA) && matches!(format.color_format_bits(), 0..=4) {
        let alpha = (format.color_format_bits() == 4).then_some(0xFF);
        return colors.alpha_reaches_lit(lights, alpha, target);
    }
    let Some((base, region_end)) = raw_window(frame, draw) else {
        return false;
    };
    let layout = format.layout();
    let stride = layout.size as usize;
    // A span in the plugin's VRAM copy whose bytes are unchanged since it
    // was read: its remembered lowest alpha answers (core `opaque_memo`).
    // Check mode (2): the used vertices answer, and a memo that said yes
    // where they say no is counted (`opaque_memo_mismatches`).
    let memo_mode = OPAQUE_MEMO.load(Ordering::Relaxed);
    let memo_on = draw.flags & draw_flags::RAW_PSP_RAM != 0 && layout.color_offset.is_some() && memo_mode != 0 && stride != 0;
    let mut memo_said_yes = false;
    let mut memo_asked = false;
    // A listed draw carries its span from the capture (`Draw::listed_span`):
    // vertices first..end hold every vertex it uses, so their lowest alpha
    // bounds the used ones as the scanned span's does, without reading the
    // draw's indices (MHF's quest: ~0.5 ms a frame for ~95 draws). Where it
    // doesn't answer yes, the scanned span and the used vertices answer as
    // before.
    if memo_on && MEMO_CAPTURE_SPAN.load(Ordering::Relaxed) != 0 {
        if let Some((first, end)) = draw.listed_span() {
            let (start, stop) = (base + first as usize * stride, base + end as usize * stride);
            if stop <= region_end {
                memo_asked = true;
                stats().opaque_memo_capture_spans += 1;
                if let Some(lowest) = copy_span_lowest(draw, start, stop, format) {
                    if colors.alpha_reaches_lit(lights, Some(lowest), target) {
                        if memo_mode != 2 {
                            return true;
                        }
                        memo_said_yes = true;
                    } else {
                        stats().opaque_memo_low += 1;
                    }
                }
            }
        }
    }
    let Some((first, end)) = raw_vertex_span(frame, draw) else {
        return false;
    };
    let start = base + first as usize * stride;
    let stop = base + end as usize * stride;
    if stride == 0 || stop > region_end || start > stop {
        return false;
    }
    if memo_on && !memo_asked {
        if let Some(lowest) = copy_span_lowest(draw, start, stop, format) {
            if colors.alpha_reaches_lit(lights, Some(lowest), target) {
                if memo_mode != 2 {
                    return true;
                }
                memo_said_yes = true;
            } else {
                stats().opaque_memo_low += 1;
            }
        }
    }
    if OPAQUE_USED_ONLY.load(Ordering::Relaxed) == 0 {
        // Safe: inside the block the GPU reads the draw from (checked above).
        let bytes = unsafe { core::slice::from_raw_parts(start as *const u8, stop - start) };
        return colors.alpha_reaches_lit(lights, lowest_vertex_alpha(format, bytes), target);
    }
    // Only the vertices the draw uses, each read once, and only as far as
    // the first one whose alpha the rules don't take to `target` (core
    // `used_alphas_reach`): the same answer for what the draw draws.
    if layout.color_offset.is_none() {
        return colors.alpha_reaches_lit(lights, None, target);
    }
    let Some(least) = colors.least_alpha_reaching_lit(lights, target) else {
        return false;
    };
    let Some(stored) = indices.stored else {
        return false;
    };
    // One bit per vertex of the span, on the stack: indices are 16 bits, so
    // at most 65,536 vertices (8 KiB); only the span's words are zeroed.
    let mut seen = [core::mem::MaybeUninit::<u32>::uninit(); 2048];
    let words = ((end - first) as usize).div_ceil(32).min(seen.len());
    for word in &mut seen[..words] {
        word.write(0);
    }
    // Safe: the first `words` words were just written.
    let seen = unsafe { core::slice::from_raw_parts_mut(seen.as_mut_ptr() as *mut u32, words) };
    // Safe: vertex 0 of the window up to the span's end, inside the block
    // the GPU reads the draw from (checked above).
    let window = unsafe { core::slice::from_raw_parts(base as *const u8, stop - base) };
    stats().opaque_checked_draws += 1;
    let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
    let reaches = match OPAQUE_BATCH.load(Ordering::Relaxed) {
        4 => used_alphas_reach_batched::<4>(format, window, stored, runs, (first, end), least, seen),
        8 => used_alphas_reach_batched::<8>(format, window, stored, runs, (first, end), least, seen),
        _ => used_alphas_reach(format, window, stored, runs, (first, end), least, seen),
    };
    if memo_said_yes && !reaches {
        stats().opaque_memo_mismatches += 1;
    }
    reaches
}


/// The opaque-source check's loads of used vertices' alphas from PSP RAM:
/// 8 (default) or 4 = that many issued back to back before any is compared
/// (core `used_alphas_reach_batched`), so that uncached loads overlap; 0 =
/// one at a time, each compared before the next (as before). The same
/// answers. Kenka Bancho's train: the check 15.4 -> 9.45 ms a frame,
/// display thread 27.1 -> 20.1 ms. Debug `opaquebatch`.
pub static OPAQUE_BATCH: AtomicI32 = AtomicI32::new(8);

/// The opaque-source check's memo (core `opaque_memo::SpanMemo`): raw
/// draws from the plugin's VRAM copy take their span's remembered lowest
/// alpha while the plugin's change stamps show no write into it, instead of
/// reading every used vertex's alpha from uncached PSP memory again (Monster
/// Hunter Freedom's quest field: ~7.5 ms of the render). 1 = on (default),
/// 0 = the check reads every frame, as before (A/B), 2 = check mode: the
/// check reads as with 0 and counts where the memo would have answered
/// otherwise (`opaque_memo_mismatches`). Debug `opaquememo`.
pub static OPAQUE_MEMO: AtomicI32 = AtomicI32::new(1);

/// Display thread only (`vertices_reach`).
static SPAN_MEMO: SingleThreaded<nativeres_core::opaque_memo::SpanMemo> =
    SingleThreaded::new(nativeres_core::opaque_memo::SpanMemo::new());
/// Listed raw draws in PSP RAM ask the memo with the span the capture
/// bounded (`Draw::listed_span`) before any index is read; 1 = on
/// (default), 0 = the span from the indices (`raw_vertex_span`), as before
/// (A/B). Debug `memospan`.
pub static MEMO_CAPTURE_SPAN: AtomicI32 = AtomicI32::new(1);

/// Set at each render's start (`opaque_memo_render_started`): its first
/// memo lookup checks for a savestate operation and takes the stamps.
static SPAN_MEMO_NEW_RENDER: AtomicBool = AtomicBool::new(true);

/// The memo's lookups read the plugin's flip clock and change stamps from a
/// copy taken at the render's first lookup (one 4 KiB burst copy, ~30 us)
/// instead of one uncached load each (the clock, and two per 1 KiB block of
/// every span: ~1,000-1,500 loads a frame in Monster Hunter Freedom's quest,
/// 0.6-1 us each while the game runs). The same answers: every span a frame
/// looks up is drawn from the copy, so the capture placed its blocks before
/// the publish (`psp_link::VramRequestTable::placed`), and the plugin holds
/// any write of changed bytes into a placed block until the frames that drew
/// from it are done (`psp_copy::hold_needed`): from the copy to the render's
/// last lookup no stamp of such a block changes. The clock may tick in
/// between, but a newer clock only widens the window by flips without
/// writes to these blocks. (The hold's timeout, `HOLD_TIMEOUT_US`, is the
/// same limit as for the bytes the GPU reads.) 1 = on (default), 0 = a
/// load per stamp, as before (A/B). Debug `memosnap`.
pub static MEMO_SNAPSHOT: AtomicI32 = AtomicI32::new(1);

/// The plugin's `BlockStability::clock` and `stamps`, back to back as in its
/// record, copied for one render (`MEMO_SNAPSHOT`); `taken` false: no copy
/// for this render, the lookups load each stamp.
#[repr(C, align(16))]
struct StampSnapshot {
    clock: u16,
    stamps: [u16; nativeres_core::psp_copy::STABILITY_BLOCKS],
    taken: bool,
}

/// Display thread only (`copy_span_lowest`).
static STAMP_SNAPSHOT: SingleThreaded<StampSnapshot> =
    SingleThreaded::new(StampSnapshot { clock: 0, stamps: [0; nativeres_core::psp_copy::STABILITY_BLOCKS], taken: false });

/// Display thread, at the start of every render (`FrameLoop::draw_frame`):
/// the memo's next lookup is this render's first.
pub fn opaque_memo_render_started() {
    SPAN_MEMO_NEW_RENDER.store(true, Ordering::Relaxed);
    FOG_PROOF_RENDERS.fetch_add(1, Ordering::Relaxed);
    // Reads that prove nothing for a while (a game whose fog is real: God
    // of War, ~12,000 draws a frame, kept the whole budget busy every
    // render): only a probe's worth until a read proves something again.
    let idle = FOG_PROOF_IDLE.fetch_add(1, Ordering::Relaxed);
    let budget = FOG_PROOF_BUDGET.load(Ordering::Relaxed);
    FOG_PROOF_LEFT.store(if idle > FOG_PROOF_IDLE_RENDERS { budget.min(FOG_PROOF_PROBE) } else { budget }, Ordering::Relaxed);
}

/// Renders since a read last proved a draw's fog unchanged (`fog_proven`);
/// past `FOG_PROOF_IDLE_RENDERS` a render reads at most `FOG_PROOF_PROBE`
/// positions of draws the memo doesn't know.
static FOG_PROOF_IDLE: AtomicU32 = AtomicU32::new(0);
const FOG_PROOF_IDLE_RENDERS: u32 = 32;
const FOG_PROOF_PROBE: u32 = 128;

/// Draws whose fog changes nothing take their program's twin without the
/// fog step (core `fog_proof`, `ReadVariant::fogless_twin`): the same
/// pixels, ~11 instructions less a fragment. Kenka Bancho fogs every 3D
/// draw, but only its sky has a vertex below factor 1: the train close-up's
/// full-screen layers paid ~5.5 ms of GPU a frame for the fog step.
/// 1 = on (default): proven from the format's range, else by reading the
/// used vertices' positions of draws worth it (`fog_proof::ReadMemo`); 2 =
/// every float-position draw read (measuring the reads); 0 = off, as before.
/// Debug `fogproof`.
pub static FOG_PROOF: AtomicI32 = AtomicI32::new(1);

/// Positions a render may read for draws the memo doesn't know yet (or
/// not any more); the draws it knows as worth reading are always read.
/// Debug `fogbudget`.
pub static FOG_PROOF_BUDGET: AtomicU32 = AtomicU32::new(2048);

/// Box pixels per position read that make a draw worth reading again
/// (core `fog_proof::worth_reading`). Debug `fogratio`.
pub static FOG_PROOF_RATIO: AtomicU32 = AtomicU32::new(nativeres_core::fog_proof::DEFAULT_RATIO);

/// Left of `FOG_PROOF_BUDGET` in this render; renders so far (the memo's clock).
static FOG_PROOF_LEFT: AtomicU32 = AtomicU32::new(0);
static FOG_PROOF_RENDERS: AtomicU32 = AtomicU32::new(0);

/// Display thread only (`fog_proven`).
static FOG_PROOF_MEMO: SingleThreaded<nativeres_core::fog_proof::ReadMemo> =
    SingleThreaded::new(nativeres_core::fog_proof::ReadMemo::new());

/// The pixels of our screen target (960 x 544), for `worth_reading`.
const SCREEN_PIXELS: u32 = 960 * 544;

/// `fog_proven`'s copy of the vertices' memory: `len` bytes from Vita
/// address `start` (0: none yet).
#[repr(C, align(8))]
struct Window {
    words: [u32; WINDOW_WORDS],
    start: usize,
    len: usize,
}

/// One VLDM burst (`platform::psp_copy`'s bulk step).
const WINDOW_BYTES: usize = 128;
const WINDOW_WORDS: usize = WINDOW_BYTES / 4;

/// True if raw `draw` (with fog) has every used vertex at a fog factor that
/// cuts to 255, so that its fog step changes nothing (core `fog_proof`):
/// from its position format's range and matrices alone where that answers
/// (8- and 16-bit positions, skinned or not), else, for float positions,
/// from its used vertices' positions read from where the GPU reads them
/// (PSP RAM or the raw arena), each once, for draws worth it.
fn fog_proven(frame: &Frame, draw: &Draw, indices: DrawIndices) -> bool {
    use nativeres_core::fog_proof::{clip_rows, draw_key, fog_is_identity, format_view_z, used_view_z, view_z_row, worth_reading, Advice};
    let mode = FOG_PROOF.load(Ordering::Relaxed);
    if mode == 0 || draw.flags & draw_flags::RAW_VERTICES == 0 || draw.flags & draw_flags::RAW_SPRITES != 0 {
        return false;
    }
    let Some((transform, camera)) = frame.raw_transform_of(draw) else {
        return false;
    };
    let format = VertexFormat(draw.vertex_format);
    let row = view_z_row(transform, camera);
    let bones = frame.bones_of(draw);
    if format_view_z(format, &row, bones).is_some_and(|range| fog_is_identity(camera, range)) {
        stats().fog_proof_format += 1;
        return true;
    }
    // Float positions, unskinned: read.
    if (format.0 >> 7) & 3 != 3 || !bones.is_empty() || format.is_through() || format.morph_count() != 1 {
        return false;
    }
    let (Some(stored), Some((base, region_end)), Some((first, end))) = (indices.stored, raw_window(frame, draw), raw_vertex_span(frame, draw)) else {
        return false;
    };
    let layout = format.layout();
    let stride = layout.size as usize;
    let at = layout.position_offset as usize;
    // Every used vertex's position lies inside the window up to the span's end.
    let stop = base + end as usize * stride;
    if stride == 0 || at + 12 > stride || stop > region_end {
        return false;
    }
    let key = draw_key(base, draw.vertex_format, stored);
    // Safe: display thread only.
    let memo = unsafe { FOG_PROOF_MEMO.get() };
    let now = FOG_PROOF_RENDERS.load(Ordering::Relaxed);
    let advice = if mode == 2 { Advice::Read } else { memo.ask(key, now) };
    match advice {
        Advice::Read => {}
        Advice::Skip => {
            stats().fog_proof_skipped += 1;
            return false;
        }
        Advice::Unknown => {
            let left = FOG_PROOF_LEFT.load(Ordering::Relaxed);
            let asked = stored.len() as u32;
            if asked > left {
                stats().fog_proof_skipped += 1;
                return false;
            }
            FOG_PROOF_LEFT.store(left - asked, Ordering::Relaxed);
        }
    }
    let start = draw_clock();
    // One bit per vertex of the span, on the stack (16-bit indices: at most
    // 8 KiB); only the span's words are zeroed.
    let mut seen = [core::mem::MaybeUninit::<u32>::uninit(); 2048];
    let words = ((end - first) as usize).div_ceil(32).min(seen.len());
    for word in &mut seen[..words] {
        word.write(0);
    }
    // Safe: the first `words` words were just written.
    let seen = unsafe { core::slice::from_raw_parts_mut(seen.as_mut_ptr() as *mut u32, words) };
    // The positions from 128-byte windows of the vertices' memory, each
    // copied with one VLDM burst (uncached PSP RAM: ~1 us a transaction, a
    // lone position as long as a window; the used vertices lie ~4 to a
    // window in Kenka Bancho's train). `used_view_z` asks in rising order.
    let mut window = Window { words: [0; WINDOW_WORDS], start: 0, len: 0 };
    let position = |vertex: u32| -> Option<[u32; 3]> {
        let place = base + vertex as usize * stride + at;
        if place + 12 > stop {
            return None;
        }
        if place < window.start || place + 12 > window.start + window.len {
            let start = place & !3;
            if start + WINDOW_BYTES <= region_end {
                // Safe: inside the block the GPU reads the draw from
                // (`raw_window`), word-aligned, into our aligned words.
                unsafe { crate::platform::psp_copy(window.words.as_mut_ptr() as *mut u8, start as *const u8, WINDOW_BYTES as u32) };
                window.start = start;
                window.len = WINDOW_BYTES;
            } else {
                // The block's last bytes: this position alone.
                // Safe: inside the block (checked above).
                return Some(unsafe {
                    let bytes = core::ptr::read_volatile(place as *const [u8; 12]);
                    [0, 4, 8].map(|k| u32::from_le_bytes([bytes[k], bytes[k + 1], bytes[k + 2], bytes[k + 3]]))
                });
            }
        }
        let offset = place - window.start;
        // Safe: `offset + 12 <= len <= WINDOW_BYTES` (checked above).
        let bytes = unsafe { (window.words.as_ptr() as *const u8).add(offset) };
        Some([0, 4, 8].map(|k| unsafe { (bytes.add(k) as *const u32).read_unaligned() }))
    };
    let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
    let extent = used_view_z(stored, runs, (first, end), seen, (&row, &clip_rows(transform, camera)), position);
    let proven = extent.is_some_and(|extent| fog_is_identity(camera, (extent.low, extent.high)));
    let worth = proven && extent.is_some_and(|extent| worth_reading(extent.area, SCREEN_PIXELS, extent.read, FOG_PROOF_RATIO.load(Ordering::Relaxed)));
    memo.tell(key, now, worth);
    let stats = stats();
    stats.fog_proof_reads += extent.map_or(0, |extent| extent.read);
    if proven {
        FOG_PROOF_IDLE.store(0, Ordering::Relaxed);
        stats.fog_proof_read += 1;
    } else {
        stats.fog_proof_failed += 1;
    }
    stats.fog_proof_us += draw_clock().wrapping_sub(start);
    proven
}

/// The lowest alpha of all vertices of raw `draw`'s span `start..stop`
/// (Vita addresses, `format`) if it lies in the plugin's VRAM copy and the
/// plugin publishes its change stamps: remembered while no block of it was
/// written or added to the request ranges since, else read whole (up to
/// `opaque_memo::MAX_READ_BYTES`) and remembered. None: the caller checks
/// the used vertices.
fn copy_span_lowest(draw: &Draw, start: usize, stop: usize, format: VertexFormat) -> Option<u8> {
    use nativeres_core::opaque_memo::{span_lowest_alpha, Clocks, Lookup, CLOCK_OFFSET, MAX_READ_BYTES, STAMPS_OFFSET};
    use nativeres_core::raw_arena::ADDED_BLOCKS;
    let bytes = stop - start;
    let Some(offset) = arenas::vram_copy_offset(start, bytes) else {
        stats().opaque_memo_outside += 1;
        return None;
    };
    let record = nativeres_core::raw_arena::STABILITY_RECORD.load(Ordering::Relaxed);
    if record == 0 || bytes == 0 {
        stats().opaque_memo_outside += 1;
        return None;
    }
    // Safe: display thread only.
    let memo = unsafe { SPAN_MEMO.get() };
    // Safe: display thread only.
    let snapshot = unsafe { STAMP_SNAPSHOT.get() };
    if SPAN_MEMO_NEW_RENDER.swap(false, Ordering::Relaxed) {
        // A savestate taken or loaded rewrites the copy and the plugin's
        // record with the PSP's memory: nothing remembered survives it.
        if crate::adrenaline::savestate_screen() {
            memo.flush();
            stats().opaque_memo_flushes += 1;
        }
        snapshot.taken = MEMO_SNAPSHOT.load(Ordering::Relaxed) != 0;
        if snapshot.taken {
            // Safe: the record's clock and stamps (the capture checked that
            // all of it lies in PSP RAM) into ours, as many bytes.
            unsafe {
                crate::platform::psp_copy(
                    snapshot as *mut StampSnapshot as *mut u8,
                    (record + CLOCK_OFFSET) as *const u8,
                    (2 + 2 * nativeres_core::psp_copy::STABILITY_BLOCKS) as u32,
                );
            }
            stats().opaque_memo_snapshots += 1;
        }
    }
    let taken = snapshot.taken;
    // Safe: the plugin's `BlockStability` in PSP RAM (the capture checked
    // that all of it lies there), read uncached as the plugin writes it.
    let now = Clocks {
        copy: if taken { snapshot.clock } else { unsafe { core::ptr::read_volatile((record + CLOCK_OFFSET) as *const u16) } },
        added: ADDED_BLOCKS.clock(),
    };
    if memo.begin(nativeres_core::raw_arena::COPY_EPOCH.load(Ordering::Relaxed), now.copy) {
        stats().opaque_memo_flushes += 1;
    }
    // Safe: as above; `span_blocks` stays inside the record's stamps.
    let stamps = |block: usize| Clocks {
        copy: if taken {
            snapshot.stamps[block & (nativeres_core::psp_copy::STABILITY_BLOCKS - 1)]
        } else {
            unsafe { core::ptr::read_volatile((record + STAMPS_OFFSET + 2 * block) as *const u16) }
        },
        added: ADDED_BLOCKS.stamp(block),
    };
    match memo.lookup(offset, bytes as u32, draw.vertex_format, now, stamps) {
        Lookup::Hit(lowest) => {
            stats().opaque_memo_hits += 1;
            return Some(lowest);
        }
        Lookup::Stale => stats().opaque_memo_stale += 1,
        Lookup::Miss => {}
    }
    // The whole span is read (once per change), also where the draw uses
    // only some of its vertices, up to a bound.
    if bytes as u32 > MAX_READ_BYTES {
        stats().opaque_memo_wide += 1;
        return None;
    }
    // Safe: inside the copy (`vram_copy_offset`), the block the GPU reads
    // the draw from.
    let span = unsafe { core::slice::from_raw_parts(start as *const u8, bytes) };
    let lowest = span_lowest_alpha(format, span)?;
    memo.store(offset, bytes as u32, draw.vertex_format, now, lowest);
    stats().opaque_memo_reads += 1;
    Some(lowest)
}

/// The opaque-source check of a raw draw reads only the vertices it uses
/// (core `used_alphas_reach`), not its whole span: Kenka Bancho's train
/// draws ~100 vertices of a ~1,800-vertex model buffer per draw, and the
/// span of every draw read from uncached PSP RAM cost the display thread
/// 88 ms a frame. 1 = on (default); 0 = the whole span, as before (A/B).
pub static OPAQUE_USED_ONLY: AtomicI32 = AtomicI32::new(1);

/// An alpha test that every alpha a draw's fragments can have passes
/// (core `alpha_test_passes_from`) is dropped: no discard, the same picture
/// and depth. The fragments' lowest alpha is bounded by the texture's lowest
/// texel alpha (index textures: their table's entries) and the vertices'
/// lowest final alpha (`fragment_alpha_floor`, two levels of slack for the
/// GPU's filtering and rounding). Beyond `OPAQUE_UNTESTED` (alpha 255
/// only): Kenka Bancho's palettes are alpha 254 and its walls test
/// "greater than 1": its train paid ~7 ms of GPU for discards that drop
/// nothing. 1 = on (default); 0 = only the alpha-255 case, as before.
pub static LOWEST_UNTESTED: AtomicI32 = AtomicI32::new(1);

/// Untextured normal alpha blends into 5551 whose vertex alphas are all 0
/// get the "invisible" frame-read program (core frame.rs
/// `ReadWay::Invisible`: the target dithered and cut again, no colour
/// maths; the same picture). 1 = on (default), 0 = the normal one.
pub static INVISIBLE_SOURCES: AtomicI32 = AtomicI32::new(1);

/// Untextured draws whose alpha test fails every alpha their vertices span
/// are left out (core `zero_alpha::alpha_test_rejects_all`: the GE writes
/// none of their fragments). 1 = on (default); 0 = drawn as before
/// 2026-12-21, the test left to the blend (a dithered one moved the pixels).
pub static REJECTED_COLORS: AtomicI32 = AtomicI32::new(1);

/// Raw layers facing the screen at one depth (core `plane_depth`) whose alpha
/// test fails alpha 0 join the zero-alpha cull whatever they write (core
/// `zero_alpha::rejects_zero`): the GE writes nothing there. 1 = on
/// (default), 0 = drawn, the test killing every fragment. Debug `fadedlayers`.
pub static FADED_LAYERS: AtomicI32 = AtomicI32::new(1);

/// Untextured dithered normal alpha blends into 5551 whose vertices are all
/// white with alphas of at most 15 get the white-source frame-read program
/// (core frame.rs `ReadWay::NormalWhite`: the same picture without the
/// source's floors; Monster Hunter Freedom's full-screen haze in its quest
/// fields, 33 -> 26 instructions a pixel). 1 = on (default), 0 = the
/// normal one. Debug `whitesource`.
pub static WHITE_SOURCES: AtomicI32 = AtomicI32::new(1);

/// A GXM blend factor (core blend.rs `Factor` numbers) as the frame-read
/// program's coefficients: k0 + k1 s + k2 s.a + k3 d + k4 d.a, returned as
/// (k0, [k1, k2, k3, k4]).
fn factor_coefficients(factor: u32) -> (f32, [f32; 4]) {
    match factor {
        1 => (1.0, [0.0, 0.0, 0.0, 0.0]),
        2 => (0.0, [1.0, 0.0, 0.0, 0.0]),
        3 => (1.0, [-1.0, 0.0, 0.0, 0.0]),
        4 => (0.0, [0.0, 1.0, 0.0, 0.0]),
        5 => (1.0, [0.0, -1.0, 0.0, 0.0]),
        6 => (0.0, [0.0, 0.0, 1.0, 0.0]),
        7 => (1.0, [0.0, 0.0, -1.0, 0.0]),
        8 => (0.0, [0.0, 0.0, 0.0, 1.0]),
        9 => (1.0, [0.0, 0.0, 0.0, -1.0]),
        _ => (0.0, [0.0; 4]),
    }
}

/// The frame-read program's blend and cut uniforms (uSource, uDestination,
/// uBlend, uMinMax, uStep, uWiden, uWidenLow, uWrite, uPath; see
/// nativeres_textured_read_f.cg) for packed `blend` (`blending`: on, not
/// alpha only), the target's channel `bits`, which channels it writes and
/// whether it is dithered.
fn cut_uniforms(blend: u32, blending: bool, bits: [u32; 4], writes_color: bool, writes_alpha: bool, dithered: bool) -> [[f32; 4]; 9] {
    let (source, destination, equation) = if blending { (blend & 0xF, (blend >> 4) & 0xF, (blend >> 8) & 7) } else { (1, 0, 0) };
    let (source_constant, source_terms) = factor_coefficients(source);
    let (destination_constant, destination_terms) = factor_coefficients(destination);
    let (source_sign, destination_sign) = match equation {
        1 => (1.0, -1.0),
        2 => (-1.0, 1.0),
        _ => (1.0, 1.0),
    };
    let min_max = match equation {
        3 => [1.0, 0.0, 0.0, 0.0],
        4 => [1.0, 1.0, 0.0, 0.0],
        _ => [0.0; 4],
    };
    // Per channel: 1 / step, the step, the repeated top bits' factor.
    let step = bits.map(|bits| if bits == 0 { 1.0 } else { (1u32 << bits) as f32 / 256.0 });
    let widen = bits.map(|bits| match bits {
        0 => 1.0,
        1 => 255.0,
        _ => (256 >> bits) as f32,
    });
    let widen_low = bits.map(|bits| if bits <= 1 { 0.0 } else { (256 >> bits) as f32 / (1u32 << bits) as f32 });
    let color = if writes_color { 1.0 } else { 0.0 };
    let write = [color, color, color, if writes_alpha { 1.0 } else { 0.0 }];
    // The shader's short ways: normal alpha blending, additive, none.
    let way = match (blending, source, destination, equation) {
        (false, ..) => 2.0,
        (true, 4, 5, 0) => 0.0,
        (true, 4, 1, 0) => 1.0,
        _ => 3.0,
    };
    let measuring = if TARGET_CUT.load(Ordering::Relaxed) == 2 { 1.0 } else { 0.0 };
    let path = [way, if dithered { 1.0 } else { 0.0 }, measuring, 0.0];
    [
        source_terms,
        destination_terms,
        [source_constant, destination_constant, source_sign, destination_sign],
        min_max,
        step,
        widen,
        widen_low,
        write,
        path,
    ]
}

/// The alpha-test uniform that lets every fragment pass (the frame-read
/// program always runs its alpha test): 0..255 pass.
const ALPHA_ALL_PASS: [f32; 4] = alpha_test_uniform(0.0, 255.0, false);

/// The fragment programs' alpha-test uniform (uAlphaTest,
/// nativeres_textured_test_f.cg) for alpha values `lo..=hi` passing, or with
/// `outside` the ones outside: the bounds half a step out, z the sign that
/// makes a passing alpha's (alpha - x)(y - alpha) z positive; w the GE's
/// alpha-test mask, 255 (only two programs apply it,
/// `masked_alpha_test_uniform`).
const fn alpha_test_uniform(lo: f32, hi: f32, outside: bool) -> [f32; 4] {
    [lo - 0.5, hi + 0.5, if outside { -1.0 } else { 1.0 }, 255.0]
}

/// Whether alpha-test uniform `uniform` masks the alpha (w below 255).
fn is_masked(uniform: [f32; 4]) -> bool {
    uniform[3] < 255.0
}

/// `alpha_test_uniform` for a test with mask `mask` (not 0xFF): the bounds
/// are for the masked alpha against the masked reference, as the GE (and
/// PPSSPP's fragment shader) compares `(alpha & mask) <op> (ref & mask)`;
/// only the generic frame-read program and nativeres_textured_testmask_f.cg
/// (`MASKED_TEST`) apply the mask (God of War's bright pass: alpha == 0x20 under mask 0x20, the PSP's stencil mark sampled).
fn masked_alpha_test_uniform(function: u32, reference: u32, mask: u32) -> [f32; 4] {
    match alpha_test_bounds(function, reference & mask) {
        Some((lo, hi, outside)) => {
            let [x, y, z, _] = alpha_test_uniform(lo, hi, outside);
            [x, y, z, mask as f32]
        }
        None => ALPHA_ALL_PASS, // always
    }
}

/// The frame-read program for `draw` if it goes to a 16-bit PSP target
/// whose colour is cut as the GE does (`TARGET_CUT`), else None (the 8-bit
/// way); `keep_target_alpha` as `Draws::keep_target_alpha`.
fn read_choice(frame: &Frame, draw: &Draw, keep_target_alpha: bool) -> Option<ReadVariant> {
    let mode = TARGET_CUT.load(Ordering::Relaxed);
    if draw.flags & draw_flags::TARGET_FORMAT_MASK == 0 || mode == 0 {
        return None;
    }
    if mode == 2 || mode == 3 {
        return Some(ReadVariant::Generic);
    }
    let mut variant = read_variant(draw.flags, draw.blend, keep_target_alpha, mode != 4);
    // The other fast programs leave the separate specular colour out.
    if separate_specular(frame, draw) {
        if SPECULAR_PROGRAM.load(Ordering::Relaxed) == 0 {
            return Some(ReadVariant::Generic);
        }
        if specular_part(frame, draw) {
            variant = variant.with_specular();
        }
    }
    let off = matches!(variant, ReadVariant::Fast { way: ReadWay::Off, .. });
    match mode {
        5 if !off => None,
        6 if off => None,
        _ => Some(variant),
    }
}

/// The program for `draw` into an 8-bit target that blends as the GE does
/// (`BLEND_8888`, core `wide_variant`), or None (GXM's blending). Not for
/// draws with a separate specular colour (the fast programs leave it out)
/// or a stencil state (done exactly by the generic program or GXM's alpha
/// factors, `stencil_way`).
///
/// `exact_blends`: `Draws::exact_blends`.
fn wide_choice(frame: &Frame, draw: &Draw, keep_target_alpha: bool, exact_blends: bool) -> Option<ReadVariant> {
    // Whatever the game reads: GXM can't blend these at all.
    if blend::doubles_source_alpha(draw.blend) {
        return nativeres_core::frame::wide_variant(draw.flags, draw.blend, keep_target_alpha);
    }
    match BLEND_8888.load(Ordering::Relaxed) {
        0 => return None,
        1 if !exact_blends => return None,
        _ => {}
    }
    // A stencil value written without a test (Kenka Bancho's world): a
    // frame-read program blends as the GE and writes the value, the fast
    // one for the blend (`WIDE_STENCIL_FAST`) or the generic one
    // (`stencil_way` checks that the fast one exists for the draw and
    // makes either the draw's FrameRead way).
    if keep_target_alpha
        && !separate_specular(frame, draw)
        && nativeres_core::frame::wide_stencil_write(draw.flags, draw.blend, frame.stencil_state_of(draw))
    {
        let fast = if WIDE_STENCIL_FAST.load(Ordering::Relaxed) != 0 {
            nativeres_core::frame::wide_stencil_variant(draw.flags, draw.blend)
        } else {
            None
        };
        return Some(fast.unwrap_or(ReadVariant::Generic));
    }
    // A stencil value written where the test passes (God of War's sprites).
    if keep_target_alpha && WIDE_STENCIL_TEST.load(Ordering::Relaxed) != 0 && !separate_specular(frame, draw) {
        if let Some(variant) = nativeres_core::frame::wide_stencil_mark_variant(draw.flags, draw.blend, frame.stencil_state_of(draw)) {
            return Some(variant);
        }
    }
    let mut variant = nativeres_core::frame::wide_variant(draw.flags, draw.blend, keep_target_alpha)?;
    let fix_b = matches!(variant, ReadVariant::Fast { way: ReadWay::FixB, .. });
    if fix_b && FIX_B_PROGRAM.load(Ordering::Relaxed) == 0 {
        variant = ReadVariant::Generic;
    }
    if separate_specular(frame, draw) {
        return None;
    }
    // A stencil state: done by the generic program or GXM's alpha factors
    // (`stencil_way`); the FIX B program tests the stencil itself (a value
    // written: the generic one), so does the normal blend's tested twin
    // (`WIDE_STENCIL_TEST`).
    if keep_target_alpha {
        if let Some(state) = frame.stencil_state_of(draw) {
            let fix_b = matches!(variant, ReadVariant::Fast { way: ReadWay::FixB, .. });
            if fix_b {
                return state.write().is_none().then_some(variant);
            }
            if WIDE_STENCIL_TEST.load(Ordering::Relaxed) != 0 {
                return nativeres_core::frame::wide_stencil_test_variant(draw.flags, draw.blend, Some(state));
            }
            return None;
        }
    }
    Some(variant)
}

/// Whether `variant` is one of the 8-bit target programs (`wide_choice`).
fn is_wide(variant: ReadVariant) -> bool {
    matches!(variant, ReadVariant::Fast { wide: true, .. })
}

/// The alpha values the PSP's alpha test `function` (its 3 bits) with
/// `reference` (0..255) lets pass: `lo..=hi`, or with `outside` the ones
/// outside that range; None for "always". "Not equal" 0 and 255 as the
/// range they leave (1..255, 0..254): the first is one-sided (core
/// `alpha_test_is_one_sided`: the fast frame-read programs' test).
fn alpha_test_bounds(function: u32, reference: u32) -> Option<(f32, f32, bool)> {
    let reference_number = reference;
    let reference = reference as f32;
    Some(match function & 7 {
        0 => (1.0, 0.0, false),               // never
        1 => return None,                     // always
        2 => (reference, reference, false),   // equal
        3 if reference_number == 0 => (1.0, 255.0, false), // not equal 0
        3 if reference_number == 255 => (0.0, 254.0, false), // not equal 255
        3 => (reference, reference, true),    // not equal
        4 => (0.0, reference - 1.0, false),   // less
        5 => (0.0, reference, false),         // less or equal
        6 => (reference + 1.0, 255.0, false), // greater
        _ => (reference, 255.0, false),       // greater or equal
    })
}

/// Whether `draw` is lit with a separate specular colour (LIGHTMODE 1):
/// its vertex program then hands the fragment program a specular part
/// (vSpecular), which the fast frame-read programs leave out (NO_SPECULAR,
/// nativeres_textured_read_f.cg). Draws the GPU doesn't light have none.
fn separate_specular(frame: &Frame, draw: &Draw) -> bool {
    let lights = if draw.flags & draw_flags::RAW_VERTICES != 0 {
        frame.raw_transform_of(draw).and_then(|(transform, _)| raw_light_set(frame, transform))
    } else if draw.transform != 0 && draw.transform <= frame.transform_count {
        frame.transforms.get(draw.transform as usize - 1).and_then(|transform| light_set(frame, transform))
    } else {
        None
    };
    lights.is_some_and(light_kind::separates_specular)
}

/// Whether `draw`'s fragments can get a specular part (vSpecular other than
/// 0): `separate_specular`, and a light that computes specular
/// (`GpuLights::specular` w, DIFFUSE_AND_SPECULAR). Every lit vertex program
/// adds a light's specular only under that flag (nativeres_raw_v.cg,
/// nativeres_3d_v.cg), starting from 0, so without one the part is exactly
/// 0 and the GE's term floor(0 x 255 + 0.5) = 0 adds nothing. Unfogged draws
/// without it take the flat program (God of War: every lit draw has LIGHTMODE
/// 1 but no light with specular).
fn specular_part(frame: &Frame, draw: &Draw) -> bool {
    let lights = if draw.flags & draw_flags::RAW_VERTICES != 0 {
        frame.raw_transform_of(draw).and_then(|(transform, _)| raw_light_set(frame, transform))
    } else if draw.transform != 0 && draw.transform <= frame.transform_count {
        frame.transforms.get(draw.transform as usize - 1).and_then(|transform| light_set(frame, transform))
    } else {
        None
    };
    lights.is_some_and(light_kind::has_specular_part)
}

/// Measuring only (0 = off): our scene draws only
/// its top <rows> pixel rows, to see how the GPU time scales with the area
/// drawn.
pub static GPU_CLIP_ROWS: AtomicI32 = AtomicI32::new(0);

/// The GPU tests over the next frames: see `draw_index_test` and
/// `draw_mip_test`.
pub static INDEX_TEST_FRAMES: AtomicI32 = AtomicI32::new(0);
pub static MIP_TEST_FRAMES: AtomicI32 = AtomicI32::new(0);
/// "shadetest <frames>": `draw_shade_test` after each of the next frames.
pub static SHADE_TEST_FRAMES: AtomicI32 = AtomicI32::new(0);
/// "depthtest <frames>": `draw_depth_only_test` after each of the next frames.
pub static DEPTH_ONLY_TEST_FRAMES: AtomicI32 = AtomicI32::new(0);

/// Which of our programs a shade-test quad goes through.
#[derive(Clone, Copy)]
enum ShadeProgram {
    /// The 8-bit ones (nativeres_textured_f.cg, with the test _test_f).
    EightBit,
    /// The fast 5551 "off" ones (nativeres_textured_read_off_f.cg, with the
    /// test _offtest_f): the colour cut to 5 bits per channel, widened.
    Cut5551,
    /// The flat one (nativeres_textured_flat_f.cg), for the cases without
    /// fog and alpha test: the same pixels as `EightBit`.
    Flat,
    /// The 8-bit targets' normal-blend frame-read program
    /// (nativeres_textured_read_normalwidekeep_f.cg), for the opaque cases
    /// without alpha test: the GE's normal blend of alpha 255 is the
    /// source, so the same pixels as `EightBit`.
    Wide,
}

/// The shade test's alpha-test cases: PSP compare function and reference,
/// over a quad of alpha 200 (`SHADE_ALPHA_CASE`). tools/shadetest.py knows
/// which pass: greater or equal 200 yes, greater 200 no, not equal 200
/// no, not equal 100 yes, equal 200 yes, less 200 no.
const SHADE_ALPHA_TESTS: [(u32, u32); 6] = [(7, 200), (6, 200), (3, 200), (3, 100), (2, 200), (4, 200)];
/// White at alpha 200: the texel's colour where it passes.
const SHADE_ALPHA_CASE: ShadeCase =
    ShadeCase { w: [1.0, 1.0], color: [0xC8FF_FFFF; 2], fog: 1.0, fog_and_scale: [0.0, 0.0, 0.0, 1.0], tested: true };

/// One quad of the shade test: its left and right corners' w and colour
/// (0xAABBGGRR), the fog factor at every corner, the fragment program's
/// fog colour and colour scale, and whether it goes through the alpha-test
/// program. tools/shadetest.py has the same table and the expected pixels.
struct ShadeCase {
    w: [f32; 2],
    color: [u32; 2],
    fog: f32,
    fog_and_scale: [f32; 4],
    tested: bool,
}

/// The shade test's texel: one colour over the whole texture, so filtering
/// can't change it (default r 200, g 120, b 60, a 255; debug "shadetexel
/// <0xAABBGGRR>", tools/shadetest.py --texel).
pub static SHADE_TEST_TEXEL: AtomicU32 = AtomicU32::new(0xFF3C_78C8);
const SHADE_FOG: [f32; 4] = [127.0, 96.0, 79.0, 1.0];
const SHADE_TESTS: [ShadeCase; 9] = [
    // 2D (w 1), no fog.
    ShadeCase { w: [1.0, 1.0], color: [0xFF32_6496; 2], fog: 1.0, fog_and_scale: [0.0, 0.0, 0.0, 1.0], tested: false },
    // 3D, the same w at every corner.
    ShadeCase { w: [4.0, 4.0], color: [0xFF32_6496; 2], fog: 1.0, fog_and_scale: [0.0, 0.0, 0.0, 1.0], tested: false },
    // 3D, w 1 .. 8 across, half fog.
    ShadeCase { w: [1.0, 8.0], color: [0xFF32_6496; 2], fog: 0.5, fog_and_scale: SHADE_FOG, tested: false },
    // ... with colour doubling.
    ShadeCase { w: [1.0, 8.0], color: [0xFF32_6496; 2], fog: 0.25, fog_and_scale: [SHADE_FOG[0], SHADE_FOG[1], SHADE_FOG[2], 2.0], tested: false },
    // ... through the alpha-test program (alpha 200, all pass).
    ShadeCase { w: [1.0, 8.0], color: [0xC832_6496; 2], fog: 0.75, fog_and_scale: SHADE_FOG, tested: true },
    // Black to white across, w 1 .. 8: screen-linear, the middle is grey
    // (with perspective it would be near black).
    ShadeCase { w: [1.0, 8.0], color: [0xFF00_0000, 0xFFFF_FFFF], fog: 1.0, fog_and_scale: [0.0, 0.0, 0.0, 1.0], tested: false },
    // MHF's ground: fogged, w 2 .. 6, through the alpha-test program.
    ShadeCase { w: [2.0, 6.0], color: [0xFFAA_BBCC; 2], fog: 0.4, fog_and_scale: SHADE_FOG, tested: true },
    // 2D, no fog, colour doubling (clamped), half alpha.
    ShadeCase { w: [1.0, 1.0], color: [0x80A0_C8F0; 2], fog: 1.0, fog_and_scale: [0.0, 0.0, 0.0, 2.0], tested: false },
    // 2D, no fog, white: a known one-level miss (tools/shadetest.py
    // KNOWN_MISSES): 1 / w on the GPU is not exact, p1 = floor(255 x 0.9999x
    // + 1.01) = 255, not 256.
    ShadeCase { w: [1.0, 1.0], color: [0xFFFF_FFFF; 2], fog: 1.0, fog_and_scale: [0.0, 0.0, 0.0, 1.0], tested: false },
];
/// The raw lod_bias field for the mip test (-1: as sceGxmTextureInitLinear
/// leaves it), to learn its scale.
pub static MIP_TEST_BIAS: AtomicI32 = AtomicI32::new(-1);
static MIP_TEST_DEFAULT_BIAS: AtomicU32 = AtomicU32::new(0);

/// Debug "snapgather 0|1": the TEXEL_SNAP twins read their
/// four texels with one gather (SnapTexel, nativeres_textured_test_f.cg),
/// so their texture is LINEAR-filtered (1, the default). 0: the texture
/// point-filtered, as the programs before the gather needed (only for
/// comparing them with their committed binaries, debug `refprograms`: the
/// gather twins then read only one texel).
pub static SNAP_GATHER: AtomicU32 = AtomicU32::new(1);

fn smooth_textures() -> bool {
    crate::frame_loop::SMOOTH_TEXTURES.load(Ordering::Relaxed) != 0
}

/// uTexSize of a program that filters as the GE (`GeTexel`,
/// nativeres_textured_f.cg) for `texture`: its size in texels, then 8, 1 for
/// the GE's bilinear filter (`linear`), 0, 0 for its nearest texel.
fn ge_texel_size(texture: &gxm::Texture, linear: bool) -> [f32; 4] {
    // Safe: a texture description of ours.
    let (width, height) = unsafe { (gxm::sceGxmTextureGetWidth(texture), gxm::sceGxmTextureGetHeight(texture)) };
    let (width, height) = (width.max(1) as f32, height.max(1) as f32);
    if linear {
        [width, height, 8.0, 1.0]
    } else {
        [width, height, 0.0, 0.0]
    }
}

/// The TEXEL_SNAP programs' uTexSize: the texture's size, the triangle's
/// offset in 1/16 texels per axis (core texel_grid.rs `GridSampling`).
fn snap_size(size: [f32; 2], offset: [i8; 2]) -> [f32; 4] {
    [size[0], size[1], offset[0] as f32, offset[1] as f32]
}

fn skip(bit: u32) -> bool {
    REDRAW_SKIP.load(Ordering::Relaxed) & bit != 0
}

/// The clock for per-draw timing, or 0 when it is off.
pub(crate) fn draw_clock() -> u64 {
    if DRAW_TIMING.load(Ordering::Relaxed) != 0 {
        sys::now_us()
    } else {
        0
    }
}

/// GXM state as last set in the current scene.
struct GxmState {
    vertex_program: *const gxm::VertexProgram,
    fragment_program: *const gxm::FragmentProgram,
    /// The fragment colour uniform (`use_fragment_color`, as bits), for the
    /// parameter it was set for.
    tint: Option<(*const ProgramParameter, [u32; 4])>,
    texture: Option<gxm::Texture>,
    scissor: Option<[u32; 4]>,
    depth: Option<(u32, u32)>,
    /// The depth bias as set: factor, units (`CPU_DEPTH_SLOPE`, `CPU_DEPTH_BIAS`).
    depth_bias: Option<[i32; 2]>,
    cull: Option<u32>,
    /// The transform and texture coordinate scale the 3D / raw programs'
    /// uniforms were set for.
    transform: *const GpuTransform,
    uv_scale: [f32; 2],
    /// The object (with its camera) the raw programs' uniforms were set for.
    raw_transform: *const RawTransform,
    /// The object last asked how it lies on the screen, and the answer
    /// (`Draws::look`).
    look: (*const RawTransform, nativeres_core::facing::Look),
    /// The colour rules the raw programs' uniforms were set for.
    raw_colors: *const RawColors,
    /// The bones the raw program's uniforms were set for (`Draw::bones`; 0:
    /// none, u32::MAX: unknown).
    bones: u32,
    /// The viewport's z offset and scale and the clip spread
    /// (`raw_clip_spread`) while raw draws set it; None: GXM's default.
    raw_viewport: Option<[f32; 3]>,
    /// The clip spread of the matrix in the raw programs' uniforms
    /// (`raw_matrix`; 0: not set yet).
    raw_spread: f32,
    /// The corner positions (`Draws::positions`) the raw or 3D program's
    /// uniforms were set for.
    positions: (bool, bool),
    /// The texture coordinate offset (`Draws::uv_shift`) in the raw program's.
    uv_shift: [f32; 2],
    /// The dither matrix whose texture is on texture unit 1
    /// (`use_dither_texture`).
    dither_matrix: Option<u64>,
    /// The frame-read uniforms in the fragment buffer in use, if a read
    /// draw reserved it (`UNIFORM_REUSE`).
    read_uniforms: Option<KeptReadUniforms>,
    /// The scissor clip slot bound as the vertex programs' uniform buffer 1
    /// (`bind_clip_slot`; None: not known).
    clip_slot: Option<usize>,
    /// The last raw draw's program (`memos::PROGRAM`; the others of the
    /// scene: `RAW_CHOICES`).
    raw_choice: Option<RawChoice>,
    /// The textured programs' `uGeGrid` as bound (`bind_ge_grid`, as bits;
    /// None: not known).
    ge_grid: Option<[u32; 4]>,
}

/// A raw draw's program with all it was chosen by (the numbers: entries of
/// the frame's tables, which stay as they are while the scene is drawn).
#[derive(Clone, Copy)]
struct RawChoice {
    format: u32,
    raw_colors: u32,
    light_set: u16,
    clips: bool,
    variant: RawVariant,
    color: RawColor,
    program: *mut c_void,
}

/// Texture words kept (`memos::TEXTURE`), by the texture's number in the frame.
const TEXTURE_WORDS: usize = 128;

/// The words of a texture as a draw set them, and what they were made from.
#[derive(Clone, Copy)]
struct TextureKey {
    words: [u32; 4],
    palette: usize,
    /// The draw's flags that go into the words.
    flags: u32,
    /// Bit 0: filtered linearly, bit 1: the program names the level.
    sampling: u32,
}

impl TextureKey {
    fn same(&self, other: &Self) -> bool {
        self.palette == other.palette && self.flags == other.flags && self.sampling == other.sampling && same_words(&self.words, &other.words)
    }
}

struct KeptTexture {
    key: TextureKey,
    texture: gxm::Texture,
}

const NO_TEXTURE: KeptTexture = KeptTexture {
    key: TextureKey { words: [0; 4], palette: 0, flags: u32::MAX, sampling: 0 },
    texture: gxm::Texture { control_words: [0; 4] },
};

/// Display thread only (`draw_textured`).
static KEPT_TEXTURES: SingleThreaded<[KeptTexture; TEXTURE_WORDS]> = SingleThreaded::new([NO_TEXTURE; TEXTURE_WORDS]);

const FORGOTTEN: GxmState = GxmState {
    vertex_program: null(),
    fragment_program: null(),
    tint: None,
    texture: None,
    scissor: None,
    depth: None,
    depth_bias: None,
    cull: None,
    transform: null(),
    uv_scale: [0.0; 2],
    raw_transform: null(),
    look: (null(), nativeres_core::facing::Look { faces: false, constant_w: false }),
    raw_colors: null(),
    bones: 0,
    raw_viewport: None,
    raw_spread: 0.0,
    positions: (false, false),
    uv_shift: [0.0; 2],
    dither_matrix: None,
    read_uniforms: None,
    clip_slot: None,
    raw_choice: None,
    ge_grid: None,
};

/// What a shade's first time (core `late_sky`) made of its vertices and
/// indices, in the frame pool, for its second time in the same scene.
#[derive(Clone, Copy)]
struct MadeShade {
    vertices: *mut FrameVertex,
    indices: *const u16,
    index_count: u32,
    primitive: u32,
    /// The only tiles it changes, if known.
    tiles: Option<Tiles>,
    /// Nothing to see of it.
    nothing: bool,
    uv_scale: [f32; 2],
    uv_shift: [f32; 2],
    positions: (bool, bool),
}

/// The scene's shades so far.
struct MadeShades {
    /// Which draw: its first vertex and index, how many of each.
    draws: [[u32; 4]; MOST_APART],
    made: [core::mem::MaybeUninit<MadeShade>; MOST_APART],
    count: usize,
    pass: Pass,
}

impl MadeShades {
    const NONE: MadeShades = MadeShades { draws: [[0; 4]; MOST_APART], made: [const { core::mem::MaybeUninit::uninit() }; MOST_APART], count: 0, pass: Pass::Plain };

    fn words(draw: &Draw) -> [u32; 4] {
        [draw.first_vertex, draw.first_index, draw.vertex_count, draw.index_count]
    }

    /// (By reference: nearly every draw asks, for nothing. What `keep` wrote
    /// it leaves alone until the next frame's `Pass::Shade`, so `find`'s
    /// answer, which only `Pass::Behind` gets, may outlive the borrow.)
    fn find(&self, draw: &Draw) -> Option<&'static MadeShade> {
        if self.pass != Pass::Behind || draw.flags & draw_flags::RAW_VERTICES != 0 {
            return None;
        }
        let words = Self::words(draw);
        let index = self.draws[..self.count].iter().position(|kept| *kept == words)?;
        // Safe: written by `keep`, which counted it; in the static `Draws`,
        // not written while the draw it is found for is drawn.
        Some(unsafe { &*self.made[index].as_ptr() })
    }

    fn keep(&mut self, draw: &Draw, made: MadeShade) {
        if self.pass == Pass::Shade && self.count < MOST_APART {
            self.draws[self.count] = Self::words(draw);
            self.made[self.count] = core::mem::MaybeUninit::new(made);
            self.count += 1;
        }
    }
}

/// The scissor clip slots' use (`clip_slot_for`): the scene each was last
/// bound in, and the scenes ended so far (`end_draws`). Display thread only.
struct ClipRing {
    used: [u32; CLIP_SLOTS],
    scene: u32,
}

/// The clip slots in use (of `basic_programs::SCISSOR_SLOTS`): at most
/// `CLIP_SLOT_SCENES` scenes' new rectangles stay untouched, few a scene.
const CLIP_SLOTS: usize = 32;
const _: () = assert!(CLIP_SLOTS <= basic_programs::SCISSOR_SLOTS);

// Every slot starts as unused for long (`scene` - `used` large).
static CLIP_RING: SingleThreaded<ClipRing> = SingleThreaded::new(ClipRing { used: [0; CLIP_SLOTS], scene: CLIP_SLOT_SCENES });

/// Scenes a clip slot stays untouched after its last use: the GPU reads
/// uniform buffers when it processes the draws, a few scenes after they
/// were made.
const CLIP_SLOT_SCENES: u32 = 8;

const ALPHA_LOG_KINDS: usize = 32;

/// The display thread's drawing state: our programs and the GXM state as
/// last set.
pub struct Draws {
    pub programs: Programs,
    state: GxmState,
    /// This frame's decision: draws keep the target's alpha (the PSP's
    /// stencil) unless they write it.
    pub keep_target_alpha: bool,
    /// The game reads that alpha so that `BLEND_8888` 1 blends as the GE
    /// does (core `StencilState::asks_for_exact_blends`).
    exact_blends: bool,
    /// The depth bias levels of the frame's flat draws so far (core
    /// `tie_levels`; `begin_frame_ties` starts them anew).
    ties: nativeres_core::tie_levels::TieLevels,
    /// The one floored PSP depth of the draw being drawn's corners, if it
    /// has one (core `plane_depth::depths`; `draw_plane`): its depth comes
    /// from the viewport then (`use_draw_viewport`, `use_raw_viewport`).
    plane: Option<u16>,
    /// The draw being drawn is raw, tests depth and faces the screen, not at
    /// one depth (core `plane_depth::Depths::Facing`; `draw_plane`): looked
    /// through for layers.
    layered: bool,
    /// Where the draw being drawn puts its corners (core ge_math
    /// `draw_positions`: on the GE's 1/16 grid, off the sample lines), set
    /// as it begins (`draw_textured`, `draw_colored`, `draw_depth_only`).
    positions: (bool, bool),
    /// The offset of the draw's texture coordinates (core ge_grid `shift`).
    uv_shift: [f32; 2],
    /// The alpha-test program's range uniform as last set (bits).
    alpha_test_cache: [u32; 4],
    /// The draw's SLOPE_LOD sibling (setting `slopemip`): its uTexSize and
    /// the level constants, set for every textured draw where its program
    /// is chosen, taken by `textured_fragment_uniforms`.
    slope_uniform: Option<(*const ProgramParameter, [f32; 4])>,
    /// The alpha log (`ALPHA_LOG`): (tests, blend, count).
    alpha_log: [(u32, u32, u32); ALPHA_LOG_KINDS],
    alpha_log_kinds: usize,
    /// The 960x544 projection with the doubling and the depth folded in
    /// (`native_matrix`); None until made.
    native_matrix: Option<[f32; 16]>,
    /// `native_matrix` with x and y divided by a clip spread
    /// (`raw_matrix`): the spread and the matrix.
    raw_matrix: (f32, [f32; 16]),
    /// The bones of the raw program's uniform (24 rows of 4).
    bones: [f32; 24 * 4],
    /// The white texture of untextured raw draws in this scene
    /// (`draw_raw_colored`).
    white: Option<gxm::Texture>,
    /// The mip/index test block (`test_block`); null until made.
    test_block: *mut u8,
    test_block_tried: bool,
    /// The PSP screen's size in the scene's target in Vita pixels
    /// (`set_target_size`): 960x544 on our targets, 480x272 off-screen
    /// (targets.rs).
    target_size: (u32, u32),
    /// The target's own size (an off-screen one may be smaller): the
    /// scissor stays inside it.
    surface_size: (u32, u32),
    /// Where the PSP framebuffer's x 0 lies in the target, in its pixels: a
    /// tile drawn into a wider off-screen framebuffer (core
    /// `offscreen::placement`).
    origin_x: u32,
    /// The primitive of the indices `draw_indices` gave last: triangles,
    /// or a triangle strip (core `stitched_strip`).
    index_primitive: u32,
    /// Which zero-copy draws `cull_zero_alpha` reads (core `zero_alpha::Memo`).
    zero_alpha_memo: zero_alpha::Memo,
    /// Whether the draw filters its texture as the GE (core ge_grid `filters`; `use_ge_grid`).
    ge_filtered: bool,
    /// Draws taken for magnified without a look (`use_ge_grid`).
    magnified_memo: nativeres_core::ge_grid::MagnifiedMemo,
    /// The texel grid results of small draws (HUD quads), by their corners
    /// (core `texel_grid::GridMemo`, debug `gridmemo`).
    grid_memo: nativeres_core::texel_grid::GridMemo,
    made_shades: MadeShades,
    /// The vertices of the draw being drawn, if the GPU reads them in place
    /// and it may be on the texel grid (core `texel_grid::copy_in_place`).
    vertex_room: nativeres_core::vertex_room::VertexRoom,
    /// The last camera's planes (near_pieces.rs).
    near_view: near_pieces::View,
    /// The tiles where the next textured draw, the add of a glow buffer, may
    /// find light (`glow_tiles`, taken by it).
    lit_tiles: Option<Tiles>,
    /// The only tiles the next textured draw can show in (`draw_marked`).
    marked: Option<MarkPass>,
}

static DRAWS: SingleThreaded<Draws> = SingleThreaded::new(Draws {
    programs: Programs::new(),
    state: FORGOTTEN,
    keep_target_alpha: false,
    exact_blends: false,
    ties: nativeres_core::tie_levels::TieLevels::new(),
    plane: None,
    layered: false,
    positions: (false, false),
    uv_shift: [0.0; 2],
    alpha_test_cache: [0; 4],
    slope_uniform: None,
    alpha_log: [(0, 0, 0); ALPHA_LOG_KINDS],
    alpha_log_kinds: 0,
    native_matrix: None,
    raw_matrix: (0.0, [0.0; 16]),
    bones: [0.0; 24 * 4],
    white: None,
    test_block: null_mut(),
    test_block_tried: false,
    target_size: (TARGET_WIDTH, TARGET_HEIGHT),
    surface_size: (TARGET_WIDTH, TARGET_HEIGHT),
    origin_x: 0,
    index_primitive: gxm::PRIMITIVE_TRIANGLES,
    zero_alpha_memo: zero_alpha::Memo::new(),
    ge_filtered: false,
    magnified_memo: nativeres_core::ge_grid::MagnifiedMemo::new(),
    grid_memo: nativeres_core::texel_grid::GridMemo::new(),
    made_shades: MadeShades::NONE,
    vertex_room: nativeres_core::vertex_room::VertexRoom::new(),
    near_view: near_pieces::View::NONE,
    lit_tiles: None,
    marked: None,
});

/// The 960x544 targets' size (targets.rs `TARGET_WIDTH` / `TARGET_HEIGHT`).
const TARGET_WIDTH: u32 = 960;
const TARGET_HEIGHT: u32 = 544;

/// The scene draws into a target showing the PSP's 480x272 as `width` x
/// `height` Vita pixels (960x544: doubled; 480x272: the off-screen targets,
/// PSP pixels 1:1), of which the target itself has `surface_width` x
/// `surface_height` (an off-screen target only the top left part the game
/// samples), its x 0 at `origin_x` of the target's pixels (a tile of a
/// wider framebuffer, else 0). Sets the viewport for it (GXM's default for
/// a target of `width` x `height`: x width / 2, y -height / 2, z 0.5,
/// moved right by `origin_x`) and the scissor's scale and bounds.
/// Only off-screen scenes call it, at their start and (back to 960x544,
/// for whatever draws next: our display scenes, vita2d) before their end;
/// the display targets' scenes keep GXM's default as before.
pub fn set_target_size(width: u32, height: u32, surface_width: u32, surface_height: u32, origin_x: u32) {
    let draws = draws();
    draws.target_size = (width, height);
    draws.surface_size = (surface_width.min(width), surface_height.min(height));
    draws.origin_x = origin_x;
    let (half_width, half_height) = (width as f32 / 2.0, height as f32 / 2.0);
    // Safe: the display thread's context.
    unsafe { gxm::sceGxmSetViewport(context(), half_width + origin_x as f32, half_width, half_height, -half_height, 0.5, 0.5) };
    draws.state.raw_viewport = None;
    draws.state.scissor = None;
}

/// `sceGxmSetViewport`, its values first shown to the debug hook `Viewport`.
///
/// # Safety
/// Display thread, its context.
#[inline(always)]
unsafe fn set_viewport(context: *mut gxm::Context, x_offset: f32, x_scale: f32, y_offset: f32, y_scale: f32, z_offset: f32, z_scale: f32) {
    use nativeres_core::debug_hooks;
    if debug_hooks::ENABLED {
        let mut values = [x_offset, x_scale, y_offset, y_scale, z_offset, z_scale];
        debug_hooks::call(debug_hooks::Point::Viewport, values.as_mut_ptr() as u32, 0);
        let [x_offset, x_scale, y_offset, y_scale, z_offset, z_scale] = values;
        gxm::sceGxmSetViewport(context, x_offset, x_scale, y_offset, y_scale, z_offset, z_scale);
    } else {
        gxm::sceGxmSetViewport(context, x_offset, x_scale, y_offset, y_scale, z_offset, z_scale);
    }
}

/// The drawing state. Display thread only (every entry point below, and
/// whatever an extension draws on that thread); no reference kept across
/// calls into this module.
pub fn draws() -> &'static mut Draws {
    // Safe: display thread only, see above.
    unsafe { DRAWS.get() }
}

fn context() -> *mut gxm::Context {
    // Safe: the display thread.
    unsafe { gxm::context() }
}

/// Four words equal, compared one by one like C's memcmp. A plain `==` on
/// 16 bytes became a NEON compare whose result went back to ARM registers
/// lane by lane, which is slow on the Cortex-A9 (and floats compared as
/// floats need a VFP flag transfer each); this is per draw. Even written as
/// four compares LLVM merged them into NEON again: the cached side is read
/// with volatile reads, which it can't merge.
#[inline]
fn same_words(cached: &[u32; 4], b: &[u32; 4]) -> bool {
    // Safe: plain reads of a valid array.
    let word = |index: usize| unsafe { core::ptr::read_volatile(&cached[index]) };
    word(0) == b[0] && word(1) == b[1] && word(2) == b[2] && word(3) == b[3]
}

/// `values` as their bit patterns, for `same_words`.
#[inline]
fn bits(values: &[f32; 4]) -> [u32; 4] {
    [values[0].to_bits(), values[1].to_bits(), values[2].to_bits(), values[3].to_bits()]
}

/// The float components of `value` (a struct of f32s or arrays of them).
fn floats<T>(value: &T) -> *const f32 {
    value as *const T as *const f32
}

/// Sets `count` floats from `data` into uniform buffer `buffer`.
pub fn set_uniform(buffer: *mut c_void, parameter: *const ProgramParameter, count: u32, data: *const f32) {
    if parameter.is_null() {
        return; // a uniform this program doesn't have (the compiler dropped it)
    }
    crate::uniforms::set(buffer, parameter, count, data);
}

/// A fresh default vertex uniform buffer for the next draw.
pub fn reserve_vertex_uniforms() -> *mut c_void {
    let mut buffer = null_mut();
    stats().vertex_reserves += 1;
    // Safe: the display thread's context.
    if unsafe { gxm::sceGxmReserveVertexDefaultUniformBuffer(context(), &mut buffer) } < 0 {
        // (GXM's ring full: no buffer; `set_uniform` then writes nothing.)
        stats().reserve_failures += 1;
        buffer = null_mut();
    }
    nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::VertexUniforms, buffer as u32, 0);
    buffer
}

fn reserve_fragment_uniforms() -> *mut c_void {
    let mut buffer = null_mut();
    new_fragment_buffer();
    // Safe: the display thread's context.
    if unsafe { gxm::sceGxmReserveFragmentDefaultUniformBuffer(context(), &mut buffer) } < 0 {
        stats().reserve_failures += 1;
        buffer = null_mut();
    }
    buffer
}

/// A fragment default uniform buffer for `program` in the frame pool, in use
/// from now on: a later draw of the frame can set it again
/// (`Draws::draw_known_kind`), which a buffer in GXM's ring is not made for.
/// Null: no room, or no program set (`REDRAW_SKIP` 2 leaves them out, but a
/// draw in parts still asks for its later parts' uniforms).
fn pooled_fragment_uniforms(program: *const gxm::FragmentProgram) -> *mut c_void {
    if program.is_null() {
        return null_mut();
    }
    // Safe: a program made by the patcher; the display thread's context, the
    // pool's memory as long as the GPU reads this frame's draws.
    unsafe {
        let buffer = frame_pool_alloc(gxm::sceGxmProgramGetDefaultUniformBufferSize(gxm::sceGxmFragmentProgramGetProgram(program)), UNIFORM_ALIGN);
        if buffer.is_null() || gxm::sceGxmSetFragmentDefaultUniformBuffer(context(), buffer) < 0 {
            return null_mut();
        }
        new_fragment_buffer();
        buffer
    }
}

/// A cache line: what one draw's uniforms share with no other's.
const UNIFORM_ALIGN: u32 = 32;

/// What `near_pieces` answered for a draw of these index words.
#[derive(Clone, Copy)]
struct NearFound {
    stored: *const [u16],
    pieces: Option<NearPieces>,
}

/// The scene's answers of `near_pieces`, by all they depend on: the object
/// (`RawTransform::same_object`), where the vertices lie, their format, the colour rules,
/// how the index words are meant, and those. Half the draws of a race frame
/// of Need for Speed repeat an earlier one's triangles with another texture.
/// Display thread only.
static NEAR_FOUND: SingleThreaded<Kept<5, 64, NearFound>> = SingleThreaded::new(Kept::new(NearFound { stored: &[], pieces: None }));

/// The scene's raw programs (`Draws::raw_program`), by the vertex format, the
/// colour rules, the light set and whether the draw is clipped to a scissor.
/// Display thread only.
static RAW_CHOICES: SingleThreaded<Kept<3, 64, RawChoice>> = SingleThreaded::new(Kept::new(RawChoice {
    format: 0,
    raw_colors: 0,
    light_set: 0,
    clips: false,
    variant: RawVariant::Full,
    color: RawColor::Any,
    program: null_mut(),
}));

/// How draws of one kind are drawn (`Draws::kind_of`).
#[derive(Clone, Copy)]
struct DrawKind {
    set: RawSetChoice,
    program: *mut c_void,
    fragment: *const c_void,
    /// The texture is filtered by the texture unit.
    linear: bool,
    /// The program reads the draw's dither matrix (texture unit 1).
    dither: bool,
    /// The program is the generic frame-read one (renderstats `generic_draws`).
    generic: bool,
    /// `Draws::goes_straight`.
    straight: bool,
    uniforms: KindUniforms,
}

/// The words a kind is known by (`Draws::kind_of`).
type KindWords = [u32; 8];

/// The bits of `KindWords` 7 that say what `fog_proven` answered, once that
/// is known to matter (`KindUniforms::AsksFog`).
fn fog_answer_bits(proven: bool) -> u32 {
    1 << 9 | (proven as u32) << 10
}

/// The stencil value a textured fragment program writes as the alpha: the
/// BLEND_FIX one, or the one of its own (`Kind::TexturedStencil`).
#[derive(Clone, Copy)]
struct StencilValue {
    value: u8,
    own_program: bool,
}

/// The fragment uniforms of a `DrawKind`.
#[derive(Clone, Copy)]
enum KindUniforms {
    /// In buffer `reserve` of the frame pool: a frame-read program's
    /// (`KeptReadUniforms`).
    Kept { reserve: u32, buffer: *const c_void },
    /// None yet: the draw's fog decides (`fog_proven`), and the kind has two
    /// entries, one per answer (`fog_answer_bits`).
    AsksFog,
    /// What `textured_fragment_uniforms` is asked with.
    Textured { tested: bool, flat: bool, alpha_range: [f32; 4], stencil_value: Option<StencilValue> },
}

const NO_KIND: DrawKind = DrawKind {
    set: RawSetChoice::Sprites,
    program: null_mut(),
    fragment: null(),
    linear: false,
    dither: false,
    generic: false,
    straight: false,
    uniforms: KindUniforms::AsksFog,
};

/// The scene's kinds of raw draws (`Draws::kind_of`; a race frame of Need for
/// Speed has 26). Display thread only.
static KINDS: SingleThreaded<Kept<8, 128, DrawKind>> = SingleThreaded::new(Kept::new(NO_KIND));

/// The kinds of the scene's light sets, for `KINDS`. Display thread only.
static LIGHT_KINDS: SingleThreaded<LightKinds> = SingleThreaded::new(LightKinds::new());

/// The program's colour scale and fog colour: rgb the fog colour as the
/// GE's 8-bit values (0..255, as `GeShade` computes with them), a colour
/// scale 2 with colour doubling (the shader clamps the result, like the PSP).
fn fog_and_scale(draw: &Draw) -> [f32; 4] {
    let mut values = [0.0, 0.0, 0.0, if draw.flags & draw_flags::DOUBLE_COLOR != 0 { 2.0 } else { 1.0 }];
    if draw.flags & draw_flags::FOG != 0 {
        for (channel, value) in values.iter_mut().take(3).enumerate() {
            *value = ((draw.fog_color >> (8 * channel)) & 0xFF) as f32;
        }
    }
    values
}

/// Whole triangles of an index run of `count` vertices (frame.rs run_triangles).
pub(crate) fn run_triangles(primitive: u16, count: u16) -> u32 {
    match primitive {
        PRIM_TRIANGLES => count as u32 / 3,
        PRIM_SPRITES => 2 * count as u32,
        _ => (count as u32).saturating_sub(2),
    }
}

/// The PSP's depth compare functions (ZTEST register) in its order: never,
/// always, equal, not equal, less, less or equal, greater, greater or equal.
/// GXM depth bias units for CPU-made corners drawn with an "or equal"
/// depth test (core `frame::cpu_corner_depth_bias`; debug `cpudepthbias`,
/// 0 = none). Kenka Bancho's car reflections: 4 to 15 all pass where the GE
/// passes, none draws through what is in front (2026-11-29); GXM's field
/// wraps at 16.
pub static CPU_DEPTH_BIAS: AtomicI32 = AtomicI32::new(8);
/// Draws whose bias is a level's are counted (renderstats `tie_draws=`; the
/// plain rule worked out a second time for it). Debug `tiestats`.
pub static TIE_STATS: AtomicBool = AtomicBool::new(false);
/// The slope factor that goes with those units (core
/// `frame::cpu_corner_bias`; debug `cpudepthslope`, 0: none, before
/// 2026-12-17).
pub static CPU_DEPTH_SLOPE: AtomicI32 = AtomicI32::new(1);

const DEPTH_FUNCTIONS: [u32; 8] = [
    gxm::DEPTH_FUNC_NEVER,
    gxm::DEPTH_FUNC_ALWAYS,
    gxm::DEPTH_FUNC_EQUAL,
    gxm::DEPTH_FUNC_NOT_EQUAL,
    gxm::DEPTH_FUNC_LESS,
    gxm::DEPTH_FUNC_LESS_EQUAL,
    gxm::DEPTH_FUNC_GREATER,
    gxm::DEPTH_FUNC_GREATER_EQUAL,
];

impl Draws {
    fn forget_state(&mut self) {
        self.state = FORGOTTEN;
        self.near_view.forget();
        self.white = None;
        // Safe: display thread only.
        unsafe {
            KINDS.get().forget();
            NEAR_FOUND.get().forget();
            RAW_CHOICES.get().forget();
            LIGHT_KINDS.get().forget();
        }
    }

    /// The matrix of our textured program: the projection (ORTHO) with what
    /// the CPU used to do per vertex folded in, so a frame's vertices reach
    /// the GPU as they are: x, y in PSP pixels (times SCALE) and z = PSP
    /// depth d, turned into (1 - d) / 2. The matrix is row-major and
    /// applied as position x matrix (translation in the last row), so the
    /// scaling multiplies rows 0-2 and the depth's offset adds half of row 2
    /// to row 3.
    pub fn native_matrix(&mut self) -> *const f32 {
        let matrix = self.native_matrix.get_or_insert_with(|| {
            let ortho = &basic_programs::ORTHO;
            let mut matrix = [0.0f32; 16];
            for column in 0..4 {
                matrix[column] = SCALE * ortho[column];
                matrix[4 + column] = SCALE * ortho[4 + column];
                matrix[8 + column] = -0.5 * ortho[8 + column];
                matrix[12 + column] = 0.5 * ortho[8 + column] + ortho[12 + column];
            }
            matrix
        });
        matrix.as_ptr()
    }

    /// `native_matrix` with its x and y columns divided by `spread` (a power
    /// of two, `raw_clip_spread`): the raw programs' matrix, made again only
    /// when the spread changes.
    fn raw_matrix(&mut self, spread: f32) -> *const f32 {
        if self.raw_matrix.0 != spread {
            let native = self.native_matrix();
            // Safe: `native_matrix` points at its 16 floats.
            let native = unsafe { core::slice::from_raw_parts(native, 16) };
            let mut matrix = [0.0f32; 16];
            for (index, (out, value)) in matrix.iter_mut().zip(native).enumerate() {
                *out = if index % 4 < 2 { value / spread } else { *value };
            }
            self.raw_matrix = (spread, matrix);
        }
        self.raw_matrix.1.as_ptr()
    }

    pub fn use_programs(&mut self, vertex: *const c_void, wvp: *const ProgramParameter, matrix: *const f32, fragment: *const c_void) {
        self.set_programs(vertex, wvp, matrix, fragment, true);
    }

    /// `use_programs`; `reserve` false: a vertex program switch leaves the
    /// uniform buffer to the caller, which reserves and fills its own right
    /// after (with `UNIFORM_REUSE`; the buffer reserved here would never be
    /// drawn with).
    fn set_programs(&mut self, vertex: *const c_void, wvp: *const ProgramParameter, matrix: *const f32, fragment: *const c_void, reserve: bool) {
        if vertex != self.state.vertex_program {
            // A debugging tool may draw with another program in its place.
            let set = match nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::VertexSet, vertex as u32, 0) {
                0 => vertex,
                other => other as _,
            };
            // Safe: programs made by the patcher, the display's context.
            unsafe { gxm::sceGxmSetVertexProgram(context(), set) };
            if reserve || UNIFORM_REUSE.load(Ordering::Relaxed) == 0 {
                let buffer = reserve_vertex_uniforms();
                set_uniform(buffer, wvp, 16, matrix);
            } else {
                stats().vertex_reserves_saved += 1;
            }
            self.state.vertex_program = vertex;
        }
        if fragment != self.state.fragment_program {
            // A debugging tool may draw with another program in its place.
            let set = match nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::FragmentSet, fragment as u32, 0) {
                0 => fragment,
                other => other as _,
            };
            // Safe: as above.
            unsafe { gxm::sceGxmSetFragmentProgram(context(), set) };
            self.state.fragment_program = fragment;
            self.state.tint = None; // its uniforms are set anew for the new program
            self.state.read_uniforms = None;
        }
    }

    pub fn set_depth(&mut self, function: u32, write: u32) {
        if self.state.depth == Some((function, write)) {
            return;
        }
        // Safe: the display's context.
        unsafe {
            gxm::sceGxmSetFrontDepthFunc(context(), function);
            gxm::sceGxmSetFrontDepthWriteEnable(context(), write);
        }
        self.state.depth = Some((function, write));
    }

    fn set_cull(&mut self, cull: u32) {
        if self.state.cull == Some(cull) {
            return;
        }
        // Safe: the display's context.
        unsafe { gxm::sceGxmSetCullMode(context(), cull) };
        self.state.cull = Some(cull);
    }

    /// A draw's back-face culling (`draw_flags::CULL`). CULL_CCW keeps the
    /// triangles turning clockwise on the screen (y down), so GXM culls the
    /// counter-clockwise ones then.
    fn use_cull(&mut self, draw: &Draw) {
        let mode = CULL_MODE.load(Ordering::Relaxed);
        if draw.flags & draw_flags::CULL == 0 || mode == 0 {
            self.set_cull(gxm::CULL_NONE);
            return;
        }
        let mut keeps_clockwise = draw.flags & draw_flags::CULL_CCW != 0;
        if mode == 2 {
            keeps_clockwise = !keeps_clockwise;
        }
        self.set_cull(if keeps_clockwise { gxm::CULL_CCW } else { gxm::CULL_CW });
    }

    /// A draw's depth test and depth writes. Like on the PSP, depth is
    /// written only by draws with the depth test on (clears: "always").
    fn use_depth(&mut self, vertices: &[FrameVertex], draw: &Draw, stored: Option<&[u16]>) {
        if draw.tests & test_flags::DEPTH_TEST == 0 || NO_DEPTH.load(Ordering::Relaxed) != 0 {
            self.set_depth(gxm::DEPTH_FUNC_ALWAYS, gxm::DEPTH_WRITE_DISABLED);
            self.set_depth_bias([0, 0]);
            return;
        }
        let write = draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0;
        self.set_depth(
            DEPTH_FUNCTIONS[((draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 7) as usize],
            if write { gxm::DEPTH_WRITE_ENABLED } else { gxm::DEPTH_WRITE_DISABLED },
        );
        // CPU-made corners drawn "or equal" over the GPU's: a few units and
        // the slope toward passing (core `cpu_corner_bias`); flat ones over
        // a turned flat one, and that one, by levels (core `tie_levels`).
        let (units, slope) = (CPU_DEPTH_BIAS.load(Ordering::Relaxed), CPU_DEPTH_SLOPE.load(Ordering::Relaxed));
        let bias = self.ties.bias(draw, vertices, stored, units, slope);
        if TIE_STATS.load(Ordering::Relaxed) && bias != nativeres_core::frame::cpu_corner_bias(draw, vertices, units, slope) {
            stats().tie_draws += 1;
        }
        self.set_depth_bias(bias);
    }

    fn set_depth_bias(&mut self, bias: [i32; 2]) {
        if self.state.depth_bias == Some(bias) {
            return;
        }
        // Safe: the display's context.
        unsafe { gxm::sceGxmSetFrontDepthBias(context(), bias[0], bias[1]) };
        self.state.depth_bias = Some(bias);
    }

    /// Limits drawing to the PSP scissor rectangle (inclusive PSP pixels).
    fn set_scissor(&mut self, draw: &Draw) {
        // Vita pixels per PSP pixel: 2 on our targets, 1 off-screen.
        let scale = self.target_size.0 / 480;
        let (width, height) = self.surface_size;
        let x = self.origin_x;
        let mut top = (draw.scissor_top as u32 * scale).min(height - 1);
        let left = (x + draw.scissor_left as u32 * scale).min(width - 1);
        let right = (x + draw.scissor_right as u32 * scale + scale - 1).min(width - 1);
        let mut bottom = (draw.scissor_bottom as u32 * scale + scale - 1).min(height - 1);
        let clip = GPU_CLIP_ROWS.load(Ordering::Relaxed);
        if clip > 0 && clip <= 544 && bottom > clip as u32 - 1 {
            bottom = clip as u32 - 1;
            top = top.min(bottom);
        }
        let psp = [draw.scissor_left as u32, draw.scissor_top as u32, draw.scissor_right as u32, draw.scissor_bottom as u32];
        let scissor = [left, top, right, bottom];
        if self.state.scissor == Some(scissor) && self.state.clip_slot.is_some() {
            return;
        }
        if self.state.scissor != Some(scissor) {
            // Safe: the display thread's context.
            unsafe { gxm::sceGxmSetRegionClip(context(), gxm::REGION_CLIP_OUTSIDE, left, top, right, bottom) };
            self.state.scissor = Some(scissor);
        }
        // The region clip works per 32-pixel tile: an edge inside a tile
        // gets exact clip distances in the vertex programs (core scissor.rs).
        let slot = match nativeres_core::scissor::clip_planes(psp, scissor, width, height) {
            None => 0,
            Some(planes) => match clip_slot_for(&planes) {
                Some(slot) => {
                    stats().scissor_clips += 1;
                    slot
                }
                None => {
                    stats().scissor_clip_missed += 1;
                    0
                }
            },
        };
        self.bind_clip_slot(slot);
    }

    /// Binds scissor clip slot `slot` as the vertex programs' uniform buffer 1
    /// (0: nothing clipped).
    fn bind_clip_slot(&mut self, slot: usize) {
        if self.state.clip_slot == Some(slot) {
            return;
        }
        let slots = basic_programs::scissor_slots();
        if !slots.is_null() {
            // Safe: a slot inside the clear triangle's page, which lives as
            // long as the programs; the display's context.
            unsafe { gxm::sceGxmSetVertexUniformBuffer(context(), 1, slots.wrapping_add(slot) as *const c_void) };
            // Safe: display thread only.
            let ring = unsafe { CLIP_RING.get() };
            ring.used[slot] = ring.scene;
        }
        self.state.clip_slot = Some(slot);
    }

    /// The centre texels (core ge_grid) for textured draw `draw` with
    /// `texture`: `uGeGrid` for the programs that have them, if the rule
    /// applies (`ge_grid::applies`; `on_grid`: on the texel grid), and
    /// whether the draw needs such a program: true if a pixel of it may be
    /// magnified that far (`ge_grid::magnified`). Also the draw's
    /// `uv_shift`, for a program filtering by the texture unit (it is in the
    /// vertices' uniforms: the same for both programs), and whether the draw
    /// takes the GE's own filter (`ge_filtered`: `uGeGrid` holds the texture's
    /// size for it, magnified or not).
    fn use_ge_grid(&mut self, frame: &Frame, draw: &Draw, texture: &TextureObject, on_grid: bool, from_target: bool) -> bool {
        use nativeres_core::ge_grid;
        if !ge_grid::asks_textures() && draw_memo(memos::NO_FILTER) {
            (self.ge_filtered, self.uv_shift) = (false, [0.0; 2]);
            return false;
        }
        // Safe: a texture description of ours.
        let (width, height, levels) =
            unsafe { (gxm::sceGxmTextureGetWidth(&texture.gxm), gxm::sceGxmTextureGetHeight(&texture.gxm), gxm::sceGxmTextureGetMipmapCount(&texture.gxm)) };
        let linear = draw.flags & draw_flags::LINEAR_FILTER != 0 || smooth_textures();
        let applies = ge_grid::applies(on_grid, from_target, levels);
        // Safe: a texture description of ours.
        let strided = || unsafe { gxm::sceGxmTextureGetType(&texture.gxm) } == gxm::TEXTURE_TYPE_LINEAR_STRIDED;
        self.ge_filtered = ge_grid::filters(linear, on_grid, true)
            && nativeres_core::texture_cache::gpu::gather_texture(width, height, levels, strided(), from_target)
            && self.bind_ge_grid(&ge_grid::uniform(width, height, linear));
        self.uv_shift = if applies && ge_grid::TEXEL_SHIFT.load(Ordering::Relaxed) {
            ge_grid::shift(width, height, linear, self.ge_filtered, ge_grid::transformed(frame, draw))
        } else {
            [0.0; 2]
        };
        if !ge_grid::centre_for(linear) || !applies {
            return false;
        }
        if ge_grid::PLAIN_PROGRAMS.load(Ordering::Relaxed) {
            let start = draw_clock();
            let raw = draw.flags & draw_flags::RAW_VERTICES != 0;
            // (In the arena a draw's place is another every frame: its texture's.)
            let place = if draw.flags & draw_flags::RAW_PSP_RAM != 0 {
                draw.first_vertex
            } else {
                !frame.textures().get(draw.texture as usize).map_or(0, |texture| texture.address)
            };
            let key = place ^ draw.index_count << 20;
            let magnified = raw && self.magnified_memo.known(key, frame.frame_number) || {
                let window = if raw { raw_window(frame, draw) } else { None };
                // (Copied already for the grid test: once is enough.)
                let copied = &self.vertex_room;
                let mut read = |offset: usize, bytes: usize, room: &mut [u32; ge_grid::READ_WORDS]| {
                    if copied.read(offset, bytes, room) { Some(0) } else { read_raw(window, offset, bytes, room) }
                };
                let magnified = ge_grid::magnified(frame, draw, (width, height), linear, &mut read);
                if raw {
                    self.magnified_memo.note(key, frame.frame_number, magnified);
                }
                magnified
            };
            stats().magnified_us += draw_clock().wrapping_sub(start);
            if !magnified {
                stats().plain_program_draws += 1;
                return false;
            }
        }
        self.bind_ge_grid(&ge_grid::uniform(width, height, linear));
        true
    }

    /// Fragment program `program` for a draw that may be magnified
    /// (`use_ge_grid`): its twin with the centre texels; `program` itself
    /// where it has none (counted: `magnified_missed`).
    fn magnified_fragment(&mut self, program: *mut gxm::FragmentProgram) -> *mut gxm::FragmentProgram {
        match self.programs.magnified_program(program) {
            Some(twin) => {
                stats().magnified_draws += 1;
                twin
            }
            None => {
                stats().magnified_missed += 1;
                program
            }
        }
    }

    /// The program `program`'s twin for the draw as `use_ge_grid` found it:
    /// with the GE's filter (`ge_filtered`), with the centre texels
    /// (`magnified`), or `program` itself.
    fn sampled_fragment(&mut self, program: *mut gxm::FragmentProgram, magnified: bool) -> *mut gxm::FragmentProgram {
        if self.ge_filtered {
            if let Some(twin) = self.programs.getexel_program(program, magnified) {
                stats().ge_gather_draws += 1;
                stats().magnified_draws += magnified as u32;
                return twin;
            }
            stats().ge_gather_missed += 1;
        }
        if magnified { self.magnified_fragment(program) } else { program }
    }

    /// The twin of `program` that filters `texture`, one of our targets, as the
    /// GE from one gather, its uniforms bound; None: not such a texture
    /// (`TARGET_GATHER`), or no twin.
    fn target_gather(&mut self, program: *mut gxm::FragmentProgram, texture: &TextureObject) -> Option<*mut gxm::FragmentProgram> {
        // Safe: a texture description of ours.
        let (width, height, levels, strided) = unsafe {
            (
                gxm::sceGxmTextureGetWidth(&texture.gxm),
                gxm::sceGxmTextureGetHeight(&texture.gxm),
                gxm::sceGxmTextureGetMipmapCount(&texture.gxm),
                gxm::sceGxmTextureGetType(&texture.gxm) == gxm::TEXTURE_TYPE_LINEAR_STRIDED,
            )
        };
        if !nativeres_core::texture_cache::gpu::gather_target(width, height, levels, strided, TARGET_GATHER.load(Ordering::Relaxed)) {
            return None;
        }
        let twin = self.programs.getexel_program(program, false)?;
        self.bind_ge_grid(&nativeres_core::ge_grid::uniform(width, height, true)).then_some(twin)
    }

    /// Binds `values` (core ge_grid `uniform`) as the textured fragment
    /// programs' uniform buffer `ge_grid::BUFFER` (`uGeGrid`, MagnifiedUv in
    /// nativeres_textured_f.cg) unless bound already: the rules off from the
    /// clear triangle's page, other values in the frame pool (the GPU reads
    /// them while it draws the frame; the state is forgotten when a scene
    /// begins, so a later frame binds its own). Without room in the pool: off,
    /// and false.
    fn bind_ge_grid(&mut self, values: &[f32; 8]) -> bool {
        let bits = [0, 1, 2, 3].map(|i: usize| values[i].to_bits()); // (the rest follows from them)
        if self.state.ge_grid == Some(bits) {
            return true;
        }
        let pooled = frame_pool_alloc(32, UNIFORM_ALIGN) as *mut [f32; 8];
        if pooled.is_null() {
            self.bind_ge_grid_off();
            return false;
        }
        // Safe: 32 bytes of the frame pool, ours this frame, GPU-readable.
        unsafe { pooled.write(*values) };
        self.bind_ge_grid_buffer(pooled as *const c_void, bits);
        true
    }

    /// The rules off (`bind_ge_grid`).
    fn bind_ge_grid_off(&mut self) {
        let off = nativeres_core::ge_grid::OFF.map(f32::to_bits);
        if self.state.ge_grid != Some(off) {
            self.bind_ge_grid_buffer(basic_programs::ge_grid_off(), off);
        }
    }

    fn bind_ge_grid_buffer(&mut self, buffer: *const c_void, bound: [u32; 4]) {
        if buffer.is_null() {
            return; // no clear triangle's page: nothing to bind
        }
        // Safe: GPU-readable memory that lives as long as the GPU reads it; the display's context.
        unsafe { gxm::sceGxmSetFragmentUniformBuffer(context(), nativeres_core::ge_grid::BUFFER, buffer) };
        self.state.ge_grid = Some(bound);
    }

    /// No scissor (GXM's region clip off) and no clip distances, for our own
    /// passes.
    fn clip_none(&mut self) {
        // Safe: the display thread's context.
        unsafe { gxm::sceGxmSetRegionClip(context(), gxm::REGION_CLIP_NONE, 0, 0, 0, 0) };
        self.state.scissor = None;
        self.bind_clip_slot(0);
    }

    /// Sets the fragment program's one colour uniform: the tint of the basic
    /// texture-tint program, or our program's fog colour and colour scale.
    pub fn use_fragment_color(&mut self, parameter: *const ProgramParameter, color: [f32; 4]) {
        let color_bits = bits(&color);
        if self.tint_is(parameter, &color_bits) {
            return;
        }
        set_uniform(reserve_fragment_uniforms(), parameter, 4, color.as_ptr());
        self.state.tint = Some((parameter, color_bits));
    }

    /// True if the fragment colour uniform holds `color_bits` for `parameter`.
    fn tint_is(&self, parameter: *const ProgramParameter, color_bits: &[u32; 4]) -> bool {
        matches!(&self.state.tint, Some((known, known_bits)) if *known == parameter && same_words(known_bits, color_bits))
    }

    fn use_texture(&mut self, texture: &gxm::Texture) {
        if self.state.texture.as_ref().is_some_and(|known| same_words(&known.control_words, &texture.control_words)) {
            return;
        }
        // A debugging tool may draw with another texture in its place.
        let set = match nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::TextureSet, texture as *const gxm::Texture as u32, 0) {
            0 => texture as *const gxm::Texture,
            other => other as _,
        };
        // Safe: GXM copies the texture state.
        unsafe { gxm::sceGxmSetFragmentTexture(context(), 0, set) };
        self.state.texture = Some(*texture);
    }

    /// Puts the GE's dither matrix `matrix` (`Frame::dither_matrix_of`) on
    /// texture unit 1 for the fast dithered frame-read programs
    /// (READ_DITHER, uDitherTexture): an 8x8 texture, texel (x, y) = the
    /// matrix entry (x % 4, y % 4) + 8 in red, which they sample at WPOS / 16
    /// (two of ours per PSP pixel), repeated, unfiltered. 8x8 rather than
    /// 4x4: linear texture rows are at least 8 texels. From the frame pool,
    /// once per scene and matrix; if the pool is full the draw reads what
    /// the unit holds (the frame is late anyway).
    fn use_dither_texture(&mut self, matrix: u64) {
        if self.state.dither_matrix == Some(matrix) {
            return;
        }
        let texels = frame_pool_alloc(64 * 4, 64) as *mut u32;
        if texels.is_null() {
            return;
        }
        for y in 0..8 {
            for x in 0..8 {
                let value = (nativeres_core::frame::dither_value(matrix, x % 4, y % 4) + 8) as u32;
                // Safe: the pool gave room for 64 texels.
                unsafe { texels.add(y * 8 + x).write(0xFF00_0000 | value) };
            }
        }
        let mut texture = gxm::Texture { control_words: [0; 4] };
        // Safe: our texture struct over the pool's block; GXM copies the
        // texture state.
        unsafe {
            gxm::sceGxmTextureInitLinear(&mut texture, texels as *const c_void, gxm::TEXTURE_FORMAT_U8U8U8U8_ABGR, 8, 8, 0);
            gxm::sceGxmTextureSetMinFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
            gxm::sceGxmTextureSetMagFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
            gxm::sceGxmTextureSetUAddrMode(&mut texture, gxm::TEXTURE_ADDR_REPEAT);
            gxm::sceGxmTextureSetVAddrMode(&mut texture, gxm::TEXTURE_ADDR_REPEAT);
            gxm::sceGxmSetFragmentTexture(context(), 1, &texture);
        }
        self.state.dither_matrix = Some(matrix);
    }

    fn note_discard_draw(&mut self, draw: &Draw) {
        if let Some(kind) = self.alpha_log[..self.alpha_log_kinds].iter_mut().find(|kind| kind.0 == draw.tests && kind.1 == draw.blend) {
            kind.2 += 1;
        } else if self.alpha_log_kinds < ALPHA_LOG_KINDS {
            self.alpha_log[self.alpha_log_kinds] = (draw.tests, draw.blend, 1);
            self.alpha_log_kinds += 1;
        }
    }

    fn write_alpha_log(&mut self) {
        render_log::line(format_args!("alphalog: {} kinds of draws with the discard program\n", self.alpha_log_kinds));
        for &(tests, blend, count) in &self.alpha_log[..self.alpha_log_kinds] {
            render_log::line(format_args!("alphalog: {} draws tests={:08x} blend={:08x}\n", count, tests, blend));
        }
        self.alpha_log_kinds = 0;
    }

    /// The draw's exact stencil state and how it is done (core
    /// `blend::stencil_way`; `StencilWay::None` while nobody reads the
    /// target's alpha, `keep_target_alpha`). Into a 16-bit target (`choice`
    /// a frame-read program) any state takes the generic one, which writes
    /// the alpha itself; `FrameRead` sets `choice` to it, also for 8-bit
    /// targets. Without a generic program that has the stencil uniforms the
    /// draw goes as before (fragment alpha, no test). A `choice` that writes
    /// the value itself (programs.rs `writes_stencil`) stays if its program
    /// (with the alpha test: `tested`) can be made, else the generic one.
    fn stencil_way(
        &mut self,
        frame: &Frame,
        draw: &Draw,
        textured: bool,
        tested: bool,
        choice: &mut Option<ReadVariant>,
        programs_ready: bool,
    ) -> (Option<StencilState>, StencilWay) {
        let state = if self.keep_target_alpha { frame.stencil_state_of(draw) } else { None };
        let Some(known) = state else {
            return (None, StencilWay::None);
        };
        let mut way = blend::stencil_way(state, draw.blend, textured);
        if choice.is_some() {
            way = StencilWay::FrameRead(known);
        }
        // FIX B onto an 8-bit target (`ReadWay::FixB`): its own program
        // tests the stencil; it writes no stencil value (the alpha stays).
        let fix_b = matches!(*choice, Some(ReadVariant::Fast { way: ReadWay::FixB, .. }));
        if fix_b && known.write().is_none() && programs_ready && self.programs.read_program(textured, false, choice.unwrap()).is_some() {
            stats().stencil_read_draws += 1;
            return (state, way);
        }
        // The normal blend's twin with the stencil test (uStencilTest).
        if let Some(variant) = choice.filter(|variant| matches!(variant, ReadVariant::Fast { stencil_test: true, .. })) {
            if known.write().is_none() && programs_ready && self.programs.read_program(textured, tested, variant).is_some() {
                stats().stencil_read_draws += 1;
                stats().stencil_fast_draws += 1;
                return (state, way);
            }
        }
        // An 8-bit target's fast program that writes the value (uStencilWrite).
        if let Some(variant) = choice.filter(|variant| crate::programs::writes_stencil(*variant)) {
            if programs_ready && self.programs.read_program(textured, tested, variant).is_some() {
                stats().stencil_read_draws += 1;
                stats().stencil_fast_draws += 1;
                return (state, way);
            }
        }
        if let StencilWay::FrameRead(_) = way {
            let ready = programs_ready
                && self
                    .programs
                    .read_program(textured, false, ReadVariant::Generic)
                    .is_some()
                && {
                    let generic = self.programs.generic_uniforms(textured);
                    !generic.stencil[0].is_null() && !generic.stencil[1].is_null()
                };
            if !ready {
                stats().stencil_missing_draws += 1;
                return (None, StencilWay::None);
            }
            *choice = Some(ReadVariant::Generic);
            stats().stencil_read_draws += 1;
        } else if way == StencilWay::Zero && textured && draw.blend & BLEND_ENABLED == 0 && OPAQUE_STENCIL.load(Ordering::Relaxed) == 2 {
            way = StencilWay::FixProgram(0);
        } else if way == StencilWay::Zero {
            stats().stencil_zero_draws += 1;
        }
        (state, way)
    }

    /// Whether an unblended, untested draw that writes one stencil value takes
    /// the program that writes it (`Kind::TexturedStencil`): no separate
    /// specular colour, and no texture read that needs a twin of the program
    /// (slope levels, the GE's filter, the centre texels).
    fn takes_stencil_program(&self, frame: &Frame, draw: &Draw) -> bool {
        OPAQUE_STENCIL.load(Ordering::Relaxed) == 1
            && self.programs.textured.have_stencil
            && draw.blend & (BLEND_ENABLED | BLEND_ALPHA_ONLY) == 0
            && draw.flags & draw_flags::MIP_SLOPE == 0
            && !nativeres_core::ge_grid::takes_twins()
            && !specular_part(frame, draw)
    }

    /// The PSP's alpha test of a textured draw as the fragment programs'
    /// uniform (`alpha_test_uniform`: the alpha values that pass, 0..255). None if the draw needs no test
    /// program: no test, "always", a mask other than 0xFF (blending stands in
    /// for those, blend.rs), no test program, a test every alpha passes, or
    /// one that only rejects alpha 0 where that changes nothing.
    fn alpha_test_range(&mut self, draw: &Draw) -> Option<[f32; 4]> {
        if draw.tests & test_flags::ALPHA_TEST == 0 || !self.programs.textured.have_test {
            return None;
        }
        let reference = (draw.tests >> test_flags::ALPHA_REFERENCE_SHIFT) & 0xFF;
        let mask = (draw.tests >> test_flags::ALPHA_MASK_SHIFT) & 0xFF;
        if mask != 0xFF {
            // Only two programs mask (the caller sends the draw to one,
            // `is_masked`).
            stats().alpha_tested += 1;
            stats().masked_alpha_tests += 1;
            return Some(masked_alpha_test_uniform(draw.tests >> test_flags::ALPHA_FUNCTION_SHIFT, reference, mask));
        }
        let (lo, hi, outside) = alpha_test_bounds(draw.tests >> test_flags::ALPHA_FUNCTION_SHIFT, reference)?;
        let stats = stats();
        stats.alpha_tested += 1;
        let passes_all = !outside && lo <= 0.0 && hi >= 255.0;
        let rejects_only_zero = !outside && lo == 1.0 && hi >= 255.0; // greater 0, not equal 0
        if passes_all || (rejects_only_zero && zero_alpha::rejecting_zero_changes_nothing(draw)) {
            stats.alpha_test_skipped += 1;
            return None;
        }
        if ALPHA_LOG.load(Ordering::Relaxed) != 0 {
            self.note_discard_draw(draw);
        }
        Some(alpha_test_uniform(lo, hi, outside))
    }

    /// Our textured fragment program's uniforms: fog colour and colour
    /// scale, for the alpha-test program its range, for the BLEND_FIX ones
    /// FIX B. Set into a fresh default uniform buffer only when something
    /// changed. `flat`: the draw took the flat program (`Kind::TexturedFlat`).
    /// `const_tint`: it took the constant-colour one (`Kind::TexturedConst`):
    /// its uTint, in place of fog and colour scale.
    ///
    /// `stencil_value`: the draw took a BLEND_FIX program or the one of its own
    /// for its stencil value (`StencilWay::FixProgram`): written as its alpha,
    /// the colour as it is.
    ///
    /// `ge_size`: the draw took the target-read GE_FILTER program (never
    /// tested): the texture's size (`ge_texel_size`).
    #[allow(clippy::too_many_arguments)]
    fn textured_fragment_uniforms(
        &mut self,
        tested: bool,
        flat: bool,
        const_tint: Option<[f32; 4]>,
        fog_and_scale: [f32; 4],
        alpha_range: [f32; 4],
        blend: u32,
        stencil_value: Option<StencilValue>,
        ge_size: Option<[f32; 4]>,
    ) {
        let textured = &self.programs.textured;
        let fix_b = blend & BLEND_ENABLED != 0 && blend & BLEND_FIX_B_ALPHA != 0 && !blend::doubles_source_alpha(blend);
        let fix = match stencil_value {
            Some(StencilValue { value, .. }) => [value as f32 / 255.0, 0.0, 0.0, 0.0],
            None => [((blend >> 12) & 0xFF) as f32 / 255.0, ((blend >> 20) & 3) as f32, 0.0, 0.0],
        };
        if let Some((slope_parameter, slope)) = self.slope_uniform.take() {
            // A SLOPE_LOD sibling (`Programs::slope_program`): the program's
            // own uniforms through its parameters (the sibling has them in
            // the same places), the level constants last; per draw, no caching.
            let fixed = (fix_b || stencil_value.is_some()) && textured.have_fix;
            let (fog, alpha_test, blend_fix) = if fixed && tested {
                (textured.fog_and_scale_test_fix, textured.alpha_test_fix, textured.blend_fix_test)
            } else if fixed {
                (textured.fog_and_scale_fix, null(), textured.blend_fix)
            } else if tested {
                (textured.fog_and_scale_test, textured.alpha_test, null())
            } else if flat {
                (textured.fog_and_scale_flat, null(), null())
            } else {
                (textured.fog_and_scale, null(), null())
            };
            let buffer = reserve_fragment_uniforms();
            set_uniform(buffer, fog, 4, fog_and_scale.as_ptr());
            set_uniform(buffer, alpha_test, 4, alpha_range.as_ptr());
            set_uniform(buffer, blend_fix, 4, fix.as_ptr());
            set_uniform(buffer, slope_parameter, 4, slope.as_ptr());
            self.state.tint = None; // the cached default buffer is no longer the one in use
            return;
        }
        if let Some(tint) = const_tint {
            // The constant-colour program: its tint.
            let buffer = reserve_fragment_uniforms();
            set_uniform(buffer, textured.tint_const, 4, tint.as_ptr());
            self.state.tint = None; // the cached default buffer is no longer the one in use
            stats().const_draws += 1;
            return;
        }
        if let Some(size) = ge_size {
            // The texture's size too, per draw: no caching.
            let fixed = fix_b || stencil_value.is_some();
            // (uFogAndScale, uBlendFix, uTexSize) of the program in use.
            let parameters = if fixed {
                (textured.fog_and_scale_fix_ge, textured.blend_fix_ge, textured.tex_size_fix_ge)
            } else {
                (textured.fog_and_scale_ge, null(), textured.tex_size_ge)
            };
            let kinds = memos::KINDS | memos::MORE_KINDS;
            let pooled = if DRAW_MEMO.load(Ordering::Relaxed) & kinds == kinds { pooled_fragment_uniforms(self.state.fragment_program) } else { null_mut() };
            let buffer = if pooled.is_null() { reserve_fragment_uniforms() } else { pooled };
            set_uniform(buffer, parameters.0, 4, fog_and_scale.as_ptr());
            set_uniform(buffer, parameters.1, 4, fix.as_ptr());
            set_uniform(buffer, parameters.2, 4, size.as_ptr());
            self.state.tint = None; // the cached default buffer is no longer the one in use
            return;
        }
        if let Some(StencilValue { value, own_program: true }) = stencil_value {
            stats().stencil_own_draws += 1;
            let (parameter, stencil_out) = (textured.fog_and_scale_stencil, textured.stencil_out);
            let (fog_bits, value) = (bits(&fog_and_scale), [value as f32, 0.0, 0.0, 0.0]);
            let value_bits = bits(&value);
            if self.tint_is(parameter, &fog_bits) && same_words(&self.alpha_test_cache, &value_bits) {
                return;
            }
            let buffer = reserve_fragment_uniforms();
            set_uniform(buffer, parameter, 4, fog_and_scale.as_ptr());
            set_uniform(buffer, stencil_out, 1, value.as_ptr());
            self.state.tint = Some((parameter, fog_bits));
            self.alpha_test_cache = value_bits;
            return;
        }
        if (fix_b || stencil_value.is_some()) && textured.have_fix {
            // The BLEND_FIX variants (blend_program picked them): FIX B and
            // the source factor, or the stencil value and none; rare, so no
            // caching.
            let buffer = reserve_fragment_uniforms();
            if tested {
                set_uniform(buffer, textured.fog_and_scale_test_fix, 4, fog_and_scale.as_ptr());
                set_uniform(buffer, textured.alpha_test_fix, 4, alpha_range.as_ptr());
                set_uniform(buffer, textured.blend_fix_test, 4, fix.as_ptr());
            } else {
                set_uniform(buffer, textured.fog_and_scale_fix, 4, fog_and_scale.as_ptr());
                set_uniform(buffer, textured.blend_fix, 4, fix.as_ptr());
            }
            self.state.tint = None; // the cached default buffer is no longer the one in use
            if stencil_value.is_some() {
                stats().stencil_fix_draws += 1;
            } else {
                stats().fix_b_draws += 1;
            }
            return;
        }
        if !tested {
            let parameter = if flat { textured.fog_and_scale_flat } else { textured.fog_and_scale };
            if flat {
                stats().flat_draws += 1;
            }
            self.use_fragment_color(parameter, fog_and_scale);
            return;
        }
        // (Without a frame read a masked test has the program with the mask.)
        let (parameter, alpha_test) = if textured.have_test_mask && is_masked(alpha_range) {
            (textured.fog_and_scale_test_mask, textured.alpha_test_mask)
        } else {
            (textured.fog_and_scale_test, textured.alpha_test)
        };
        let (fog_bits, range_bits) = (bits(&fog_and_scale), bits(&alpha_range));
        if self.tint_is(parameter, &fog_bits) && same_words(&self.alpha_test_cache, &range_bits) {
            return;
        }
        let buffer = reserve_fragment_uniforms();
        set_uniform(buffer, parameter, 4, fog_and_scale.as_ptr());
        set_uniform(buffer, alpha_test, 4, alpha_range.as_ptr());
        self.state.tint = Some((parameter, fog_bits));
        self.alpha_test_cache = range_bits;
    }

    /// The uniforms of frame-read program `variant` (`Programs::
    /// read_program`) for `draw`: for the generic one the blend GXM would do
    /// (`Programs::blend_program`), the target's channel bits and the GE's
    /// dither matrix; for the textured ones also fog, colour scale, alpha
    /// test (`ALPHA_ALL_PASS` without) and BLEND_FIX. The fast untextured
    /// ones have none.
    ///
    /// `stencil`: the draw's stencil state done by the generic program
    /// (`StencilWay::FrameRead`, which also takes 8-bit targets: no cut).
    #[allow(clippy::too_many_arguments)]
    fn read_fragment_uniforms(
        &mut self,
        frame: &Frame,
        draw: &Draw,
        variant: ReadVariant,
        tested: bool,
        textured: Option<([f32; 4], [f32; 4])>,
        stencil: Option<StencilState>,
    ) {
        let generic = variant == ReadVariant::Generic;
        stats().generic_draws += generic as u32;
        let wide = is_wide(variant);
        let bits = match nativeres_core::frame::target_channel_bits(draw.flags) {
            Some(bits) => {
                stats().cut_draws += 1;
                bits
            }
            None if generic || wide => [8; 4],
            None => return,
        };
        if wide {
            stats().wide_draws += 1;
            if textured.is_none() {
                return; // the untextured fast ones have no uniforms
            }
        } else if let ReadVariant::Fast { way, dither, .. } = variant {
            stats().cut_fast_draws += 1;
            if matches!(way, ReadWay::Off | ReadWay::OffSpecular | ReadWay::Precut) {
                stats().cut_off_draws += 1;
            }
            if dither {
                self.use_dither_texture(frame.dither_matrix_of(draw));
            }
            if textured.is_none() {
                return;
            }
        }
        let program = self.programs.made_read_program(textured.is_some(), tested, variant);
        let mut blend = draw.blend;
        if !self.keep_target_alpha && blend & BLEND_ALPHA_ONLY == 0 {
            blend |= BLEND_WRITES_ALPHA; // as blend_program: nobody reads it
        }
        let enabled = blend & BLEND_ENABLED != 0;
        let writes_alpha = blend & BLEND_WRITES_ALPHA != 0;
        let alpha_only = writes_alpha && blend & BLEND_ALPHA_ONLY != 0;
        let dither_flag = draw.flags & draw_flags::DITHER != 0;
        // What goes into the buffer, gathered first: the buffer in use may
        // hold it already (`UNIFORM_REUSE`).
        let mut list = ReadUniforms::EMPTY;
        if !program.stencil_test.is_null() {
            // The FIX B program's stencil test (all pass without a state),
            // or the value of a program that writes it (uStencilWrite).
            // Or both in one.
            let uniform = if crate::programs::tests_and_writes_stencil(variant) {
                blend::stencil_mark_uniform(stencil)
            } else {
                blend::stencil_uniforms(stencil)[crate::programs::writes_stencil(variant) as usize]
            };
            list.push(program.stencil_test, &uniform);
        }
        if generic {
            let cut = cut_uniforms(blend, enabled && !alpha_only, bits, !alpha_only, writes_alpha, dither_flag);
            let generic_uniforms = self.programs.generic_uniforms(textured.is_some());
            for (parameter, values) in generic_uniforms.cut.iter().zip(&cut) {
                list.push(*parameter, values);
            }
            // The GE's matrix (zeros for an undithered draw).
            let rows: [[f32; 4]; 4] = core::array::from_fn(|y| {
                core::array::from_fn(|x| if dither_flag { nativeres_core::frame::dither_value(frame.dither_matrix_of(draw), x, y) as f32 } else { 0.0 })
            });
            for (parameter, row) in generic_uniforms.dither.iter().zip(&rows) {
                list.push(*parameter, row);
            }
            // The stencil test and value (all pass, alpha as blended
            // without); the value stored as the target's bits keep it.
            if !generic_uniforms.stencil[0].is_null() && !generic_uniforms.stencil[1].is_null() {
                let mut uniforms = blend::stencil_uniforms(stencil);
                if uniforms[1][1] > 0.5 && bits[3] < 8 {
                    uniforms[1][0] = nativeres_core::frame::quantize_like_the_ge(uniforms[1][0] as i32, 0, bits[3]) as f32;
                }
                for (parameter, values) in generic_uniforms.stencil.iter().zip(&uniforms) {
                    list.push(*parameter, values);
                }
            }
        }
        if let Some((fog_and_scale, alpha_range)) = textured {
            // BLEND_FIX: rgb x (x + y * source alpha), alpha -> FIX B
            // (2 x source alpha: the alpha kept).
            let fix = if enabled && blend & BLEND_FIX_B_ALPHA != 0 {
                let fix_b = ((blend >> 12) & 0xFF) as f32 / 255.0;
                match (blend >> 20) & 3 {
                    1 => [0.0, 1.0, 1.0, fix_b],
                    2 => [1.0, -1.0, 1.0, fix_b],
                    3 => [0.0, 2.0, 0.0, 0.0],
                    _ => [1.0, 0.0, 1.0, fix_b],
                }
            } else {
                [1.0, 0.0, 0.0, 0.0]
            };
            list.push(program.fog_and_scale, &fog_and_scale);
            list.push(program.alpha_test, &alpha_range);
            // A TEXEL_SNAP twin's uTexSize (`Programs::read_snap_program`), last.
            if let Some((parameter, values)) = self.slope_uniform.take() {
                list.push(parameter, &values);
            }
            list.push(program.blend_fix, &fix);
        }
        self.state.tint = None; // the cached default buffer is no longer the one in use
        let reuse = UNIFORM_REUSE.load(Ordering::Relaxed) != 0;
        let program_set = self.state.fragment_program;
        if reuse
            && self.state.read_uniforms.as_ref().is_some_and(|kept| {
                kept.program == program_set && kept.reserve == FRAGMENT_IN_USE.load(Ordering::Relaxed) && kept.uniforms.same(&list)
            })
        {
            // The buffer in use holds these values for this program.
            stats().fragment_kept += 1;
            return;
        }
        let pooled = if draw_memo(memos::KINDS) { pooled_fragment_uniforms(program_set) } else { null_mut() };
        let buffer = if pooled.is_null() { reserve_fragment_uniforms() } else { pooled };
        list.write(buffer);
        // (No buffer: nothing in use holds these values.)
        self.state.read_uniforms =
            (reuse && !buffer.is_null()).then(|| KeptReadUniforms { program: program_set, reserve: FRAGMENT_IN_USE.load(Ordering::Relaxed), buffer: pooled, uniforms: list });
    }

    /// The 3D program with `transform` (a draw in model space) and
    /// `fragment`. Its uniforms go into a fresh default uniform buffer only
    /// when the transform changes or the program was just switched to:
    /// consecutive draws mostly share their transform (MTX's race start:
    /// 464 draws, 42 transforms).
    fn use_transform(&mut self, frame: &Frame, transform: &GpuTransform, uv_scale: [f32; 2], fragment: *const c_void) {
        let textured_vertex_3d = self.programs.textured.vertex_3d;
        let switched = textured_vertex_3d as *const c_void != self.state.vertex_program;
        let wvp_3d = self.programs.textured.wvp_3d;
        let matrix = self.native_matrix();
        // A switch reserves below (`switched`).
        self.set_programs(textured_vertex_3d, wvp_3d, matrix, fragment, false);
        if switched || !core::ptr::eq(transform, self.state.transform) || uv_scale != self.state.uv_scale || self.positions != self.state.positions {
            let textured = &self.programs.textured;
            let buffer = reserve_vertex_uniforms();
            set_uniform(buffer, textured.wvp_3d, 16, matrix);
            set_uniform(buffer, textured.rows_3d, 16, floats(&transform.rows));
            set_uniform(buffer, textured.fog_row_3d, 4, floats(&transform.fog_row));
            set_uniform(buffer, textured.viewport_3d, 4, floats(&transform.viewport));
            // z, w: the corners' positions (nativeres_3d_v.cg GePosition).
            let depth = [transform.depth[0], transform.depth[1], self.positions.0 as u32 as f32, self.positions.1 as u32 as f32];
            set_uniform(buffer, textured.depth_3d, 4, depth.as_ptr());
            set_uniform(buffer, textured.uv_scale_3d, 2, uv_scale.as_ptr());
            // GPU lighting: the normal rows and the light set number always
            // (0 = the vertex colour as it is; 16 floats: the three rows and
            // `light_set`, which follows them), the lights only for lit draws.
            set_uniform(buffer, textured.normal_rows_3d, 16, floats(&transform.normal_rows));
            if let Some(lights) = light_set(frame, transform) {
                set_uniform(buffer, textured.lights_3d, DIRECTIONAL_LIGHT_FLOATS, floats(lights));
            }
            self.state.transform = transform;
            self.state.uv_scale = uv_scale;
            self.state.positions = self.positions;
        }
    }

    /// The viewport for raw draws seen by `camera` (nativeres_raw_v.cg sends
    /// z / w out as (z / w - 1) / 2, so the GPU clips at the PSP's near
    /// plane): depth = offset + scale * that = 0.5 + 0.5 * the PSP depth,
    /// what every other draw writes (measured on the Vita,
    /// 2026-11-08). x and y as GXM's default for our 960x544 targets.
    /// x and y scales times the clip spread (`RAW_CLIP_SPREAD`; the raw
    /// matrix divides by it).
    ///
    /// A draw at one floored depth (`plane`) takes that depth from the
    /// offset alone, scale 0 (core `plane_depth`).
    fn use_raw_viewport(&mut self, camera: &RawCamera, spread: f32) {
        let (center, scale) = (camera.depth[0], camera.depth[1]);
        let (offset, scale) = match self.plane {
            Some(depth) => (nativeres_core::plane_depth::window(depth), 0.0),
            None => (0.5 + 0.5 * (center + scale), scale),
        };
        if self.state.raw_viewport == Some([offset, scale, spread]) {
            return;
        }
        let (half_width, half_height) = (self.target_size.0 as f32 / 2.0, self.target_size.1 as f32 / 2.0);
        // Safe: the display's context.
        unsafe { set_viewport(context(), half_width + self.origin_x as f32, half_width * spread, half_height, -half_height * spread, offset, scale) };
        self.state.raw_viewport = Some([offset, scale, spread]);
    }

    /// The viewport for a draw of the game's corners on our targets: GXM's
    /// default (`use_default_viewport`), or for a draw at one floored depth
    /// (`plane`) its depth as the z offset, z scale 0 (core `plane_depth`):
    /// every pixel at that float, whatever the corners' clip z and w.
    fn use_draw_viewport(&mut self) {
        let Some(depth) = self.plane else {
            self.use_default_viewport();
            return;
        };
        let wanted = [nativeres_core::plane_depth::window(depth), 0.0, 1.0];
        if self.state.raw_viewport == Some(wanted) {
            return;
        }
        let (half_width, half_height) = (self.target_size.0 as f32 / 2.0, self.target_size.1 as f32 / 2.0);
        // Safe: the display's context.
        unsafe { set_viewport(context(), half_width + self.origin_x as f32, half_width, half_height, -half_height, wanted[0], 0.0) };
        self.state.raw_viewport = Some(wanted);
    }

    /// GXM's default viewport again after raw draws (measured: x 480, 480,
    /// y 272, -272, z 0.5, 0.5).
    fn use_default_viewport(&mut self) {
        if self.state.raw_viewport.is_none() {
            return;
        }
        let (half_width, half_height) = (self.target_size.0 as f32 / 2.0, self.target_size.1 as f32 / 2.0);
        // Safe: the display's context.
        unsafe { set_viewport(context(), half_width + self.origin_x as f32, half_width, half_height, -half_height, 0.5, 0.5) };
        self.state.raw_viewport = None;
    }

    /// How raw `draw` lies on the screen; None: not a raw one, or
    /// `memos::LOOK` off. Kept for the object it belongs to, whose matrices
    /// stay as they are while the scene is drawn (as for
    /// `GxmState::raw_transform`; forgotten with it).
    #[inline]
    fn look(&mut self, frame: &Frame, draw: &Draw) -> Option<nativeres_core::facing::Look> {
        if draw.flags & draw_flags::RAW_VERTICES == 0 || !draw_memo(memos::LOOK) {
            return None;
        }
        let transform: *const RawTransform = frame.raw_transform(draw.transform)?;
        if transform != self.state.look.0 {
            let (transform, camera) = frame.raw_transform_of(draw)?;
            self.state.look = (transform, nativeres_core::facing::Look::of(transform, camera));
            stats().looks += 1;
        }
        Some(self.state.look.1)
    }

    /// The raw (or sprite) program for `draw` with its object and camera
    /// (`RawTransform`, `RawCamera`), colour rules and `fragment`. Uniforms
    /// only when one of them, the program (the format), the bones or the
    /// texture coordinate scale changed; the lights only for draws lit by the
    /// GPU, bones only for the raw programs (the plain one has one at most).
    #[allow(clippy::too_many_arguments)]
    fn use_raw_transform(
        &mut self,
        frame: &Frame,
        draw: &Draw,
        set: RawSetChoice,
        program: *mut c_void,
        (transform, camera): (&RawTransform, &RawCamera),
        colors: &RawColors,
        uv_scale: [f32; 2],
        fragment: *const c_void,
    ) {
        step(steps::PROGRAMS, 0);
        // (The other uniforms' places only where they are written, below.)
        let wvp = match set {
            RawSetChoice::Raw(variant, color) => self.programs.raw_set(variant, color).uniforms.wvp,
            RawSetChoice::Sprites => self.programs.sprites.uniforms.wvp,
            RawSetChoice::FactorSprites => self.programs.factor_sprites.uniforms.wvp,
        };
        let switched = program as *const c_void != self.state.vertex_program;
        let facing = draw.bones == 0 && self.look(frame, draw).map_or_else(|| nativeres_core::facing::faces_screen(transform, camera), |look| look.faces);
        let wanted = if facing { &FACING_CLIP_SPREAD } else { &RAW_CLIP_SPREAD };
        let spread = raw_clip_spread(wanted.load(Ordering::Relaxed), self.target_size.0 as f32 / 2.0, self.target_size.1 as f32 / 2.0);
        let matrix = self.raw_matrix(spread);
        // A switch reserves below (`switched`).
        self.set_programs(program, wvp, matrix, fragment, false);
        let bones_changed = !set.is_sprites() && draw.bones != self.state.bones;
        if switched
            || spread != self.state.raw_spread
            || !core::ptr::eq(transform, self.state.raw_transform)
            || !core::ptr::eq(colors, self.state.raw_colors)
            || bones_changed
            || uv_scale != self.state.uv_scale
            || self.positions != self.state.positions
            || self.uv_shift != self.state.uv_shift
        {
            step(steps::RESERVE, 0);
            let buffer = reserve_vertex_uniforms();
            step(steps::VERTEX_UNIFORMS, 0);
            let format = VertexFormat(draw.vertex_format);
            // z, w: the corners' positions (nativeres_raw_v.cg GePosition).
            let format_uniform = [format.position_scale(), ((draw.vertex_format >> 2) & 7) as f32, self.positions.0 as u32 as f32, self.positions.1 as u32 as f32];
            // Texgen draws gone raw: their own (`RawColors::texgen`).
            let raw_uv = nativeres_core::raw_blocks::raw_uv_of(camera, format, colors);
            let (raw_uv, texgen_v) = nativeres_core::ge_grid::shifted_raw_uv(raw_uv, colors.texgen_v, colors.texgen_from_normal(), self.uv_shift);
            let (slots, lights) = match set {
                RawSetChoice::Raw(variant, color) if draw_memo(memos::UNIFORMS) => {
                    let raw = self.programs.raw_set(variant, color);
                    (raw.slots, raw.variant.lights())
                }
                _ => (None, false),
            };
            if let Some((slots, to)) = slots.zip(crate::uniforms::direct(buffer)) {
                let bones = if (draw.vertex_format >> 9) & 3 != 0 { frame.bones_of(draw) } else { &[] };
                let values = RawValues {
                    // Safe: `raw_matrix` points at its 16 floats, untouched since.
                    matrix: unsafe { &*(matrix as *const [f32; 16]) },
                    transform,
                    camera,
                    colors,
                    uv_scale,
                    format: format_uniform,
                    raw_uv,
                    texgen_v,
                    lights: if lights { raw_light_set(frame, transform) } else { None },
                    bones: &bones[..bones.len().min(slots.bone_floats())],
                    weight_scale: WEIGHT_SCALES[((draw.vertex_format >> 9) & 3) as usize],
                };
                raw_uniforms::write(to, &slots, &values);
            } else {
                let (uniforms, skinning) = match set {
                    RawSetChoice::Raw(variant, color) => {
                        let raw = self.programs.raw_set(variant, color);
                        (raw.uniforms, Some(raw_skinning(raw)))
                    }
                    RawSetChoice::Sprites => (self.programs.sprites.uniforms, None),
                    RawSetChoice::FactorSprites => (self.programs.factor_sprites.uniforms, None),
                };
                self.set_raw_uniforms_one_by_one(buffer, frame, draw, (&uniforms, skinning), matrix, (transform, camera), colors, uv_scale, &format_uniform, &raw_uv, &texgen_v);
            }
            self.state.raw_transform = transform;
            self.state.raw_colors = colors;
            // Sprites have no bones: the raw programs set theirs again.
            self.state.bones = if set.is_sprites() { u32::MAX } else { draw.bones };
            self.state.uv_scale = uv_scale;
            self.state.raw_spread = spread;
            self.state.positions = self.positions;
            self.state.uv_shift = self.uv_shift;
        }
        step(steps::FRAGMENT_UNIFORMS, 0);
        self.use_raw_viewport(camera, spread);
    }

    /// `use_raw_transform`'s uniforms through their parameters: the sprite
    /// programs', and every raw program's without `memos::UNIFORMS`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn set_raw_uniforms_one_by_one(
        &mut self,
        buffer: *mut c_void,
        frame: &Frame,
        draw: &Draw,
        (uniforms, skinning): (&RawUniforms, Option<RawSkinning>),
        matrix: *const f32,
        (transform, camera): (&RawTransform, &RawCamera),
        colors: &RawColors,
        uv_scale: [f32; 2],
        format: &[f32; 4],
        raw_uv: &[f32; 4],
        texgen_v: &[f32; 4],
    ) {
        set_raw_uniforms(buffer, uniforms, matrix, (transform, camera), uv_scale, format, raw_uv, colors);
        let Some(skinning) = skinning else { return };
        set_uniform(buffer, skinning.scale, 4, floats(&colors.scale));
        set_uniform(buffer, skinning.texgen_v, 4, texgen_v.as_ptr());
        if skinning.variant.lights() {
            if let Some(lights) = raw_light_set(frame, transform) {
                // The point-light programs read the whole set, the others
                // their uLights[22].
                let count = if skinning.variant.point_lights() { LIGHT_FLOATS } else { DIRECTIONAL_LIGHT_FLOATS };
                set_uniform(buffer, skinning.lights, count, floats(lights));
            }
        }
        self.set_raw_bones(frame, draw, buffer, &skinning);
    }

    /// The smallest raw program that takes `draw`'s weights and lights, and its
    /// program for the draw's format (null: no place for it). Remembered from
    /// the draw before (`memos::PROGRAM`).
    fn raw_program(&mut self, frame: &Frame, draw: &Draw, colors: Option<&RawColors>) -> (RawVariant, RawColor, *mut c_void) {
        let transform = frame.raw_transform_of(draw).map(|(transform, _)| transform);
        let light_set = transform.map_or(0, |transform| transform.light_set);
        let clips = self.state.clip_slot.is_some_and(|slot| slot != 0);
        let known = self.state.raw_choice.filter(|known| {
            known.format == draw.vertex_format && known.raw_colors == draw.raw_colors && known.light_set == light_set && known.clips == clips && !clips
        });
        if let Some(known) = known.filter(|_| draw_memo(memos::PROGRAM)) {
            stats().fixed_color_draws += (known.color != RawColor::Any) as u32;
            return (known.variant, known.color, known.program);
        }
        let words = [draw.vertex_format, draw.raw_colors, light_set as u32 | (clips as u32) << 16];
        let hash = nativeres_core::kept::hash(words);
        if draw_memo(memos::PROGRAMS) {
            // Safe: display thread only.
            if let Some(known) = unsafe { RAW_CHOICES.get() }.find(hash, &words).copied() {
                stats().fixed_color_draws += (known.color != RawColor::Any) as u32;
                self.state.raw_choice = Some(known);
                return (known.variant, known.color, known.program);
            }
        }
        let weights = if (draw.vertex_format >> 9) & 3 != 0 { ((draw.vertex_format >> 14) & 7) + 1 } else { 0 };
        let lit_with_lights = !colors.is_some_and(|colors| colors.rules[0] < 2.5);
        let plain = RAW_PLAIN.load(Ordering::Relaxed) != 0;
        let variants = RAW_VARIANTS.load(Ordering::Relaxed) != 0;
        // Texture coordinates from the normal: only its own program has
        // them (recorded raw only while that exists, `make_arenas`).
        let normal_texgen = colors.is_some_and(RawColors::texgen_from_normal);
        let mut variant = if normal_texgen { RawVariant::NormalTexgen } else { raw_variant(weights, lit_with_lights, plain, variants) };
        // Point lights: only the point-light programs take them (core
        // `LightingRegisters::raw_ready`: at most four bones; recorded
        // so only while they exist, `make_arenas`).
        let point = lit_with_lights
            && frame.raw_transform_of(draw).and_then(|(transform, _)| raw_light_set(frame, transform)).is_some_and(light_kind::has_point_lights);
        if point {
            variant = variant.point();
        } else if variant != variant.flat() && RAW_FLAT_LIGHTS.load(Ordering::Relaxed) != 0 {
            let flat = frame.raw_transform_of(draw).and_then(|(transform, _)| raw_light_set(frame, transform)).is_some_and(light_kind::is_flat);
            if flat && self.programs.raw_set(variant.flat(), RawColor::Any).ready() {
                variant = variant.flat();
            }
        }
        if !self.programs.raw_set(variant, RawColor::Any).ready() {
            variant = RawVariant::Full;
        }
        // Under a scissor the region clip can't give exactly, the
        // program with clip distances: the generic one
        // (nativeres_raw_v.cg SCISSOR_CLIP; `draw_state` bound the
        // draw's clip slot already). Point lights and texgen from the normal
        // only their own programs take, which have none: counted.
        let clips = self.state.clip_slot.is_some_and(|slot| slot != 0);
        if clips && !variant.point_lights() && !normal_texgen {
            variant = RawVariant::Full;
        } else if clips {
            stats().scissor_clip_missed += 1;
        }
        // The program for the draw's colour format, if there is one.
        let mut color = RawColor::Any;
        if !clips && variant.fixed_index().is_some() && RAW_FIXED_COLOR.load(Ordering::Relaxed) != 0 {
            let fixed = RawColor::of_format(draw.vertex_format);
            if self.programs.raw_set(variant, fixed).ready() {
                color = fixed;
            }
        }
        stats().fixed_color_draws += (color != RawColor::Any) as u32;
        let program = self.programs.raw_set(variant, color).program_for(draw.vertex_format) as *mut c_void;
        // (Not a missing one: the next draw asks again.)
        self.state.raw_choice = (!program.is_null()).then_some(RawChoice { format: draw.vertex_format, raw_colors: draw.raw_colors, light_set, clips, variant, color, program });
        if let Some(choice) = self.state.raw_choice {
            // Safe: display thread only.
            unsafe { RAW_CHOICES.get() }.keep(hash, words, choice);
        }
        (variant, color, program)
    }

    /// The raw programs' bones and uSkin (nativeres_raw_v.cg): the programs
    /// with four or eight bones get as many (the format's, zeros for the
    /// rest) and skin where uSkin.x is 1; the one-bone programs get bone 0
    /// and add uSkin.z to the weight, so formats without weights get weight 1
    /// and the identity.
    fn set_raw_bones(&mut self, frame: &Frame, draw: &Draw, buffer: *mut c_void, skinning: &RawSkinning) {
        const IDENTITY_ROWS: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let weight_type = (draw.vertex_format >> 9) & 3;
        let program_bones = skinning.variant.bones();
        let several = program_bones > 1;
        let bone_count = (((draw.vertex_format >> 14) & 7) + 1).min(program_bones);
        let first = draw.bones as usize;
        let wanted = 12 * bone_count as usize;
        let mut skin = [0.0f32; 4];
        let floats_used = 12 * program_bones as usize;
        if draw.bones != 0 && weight_type != 0 && first - 1 + wanted <= (frame.bone_float_count as usize).min(frame.bone_floats.len()) {
            self.bones[..floats_used].fill(0.0);
            self.bones[..wanted].copy_from_slice(&frame.bone_floats[first - 1..first - 1 + wanted]);
            skin[0] = 1.0;
            skin[1] = WEIGHT_SCALES[weight_type as usize];
        } else if several {
            self.bones[..floats_used].fill(0.0); // not skinned: uSkin.x 0
        } else {
            self.bones[..12].copy_from_slice(&IDENTITY_ROWS);
            skin[2] = 1.0;
        }
        set_uniform(buffer, skinning.bones, floats_used as u32, self.bones.as_ptr());
        set_uniform(buffer, skinning.skin, 4, skin.as_ptr());
    }

    /// Textured `draw`'s index buffer (`indices`, `index_count` from
    /// `draw_indices`, drawn as `self.index_primitive`) without the
    /// triangles whose three corners end up with alpha 0, built in the frame
    /// pool, where a fragment of alpha 0 leaves the target as it is (core
    /// `zero_alpha::keeps_target`; or fails the alpha test, `FADED_LAYERS`,
    /// `TESTED_TEXELS`):
    /// the same picture. Raw vertices by their
    /// own alpha bytes, where the colour rules keep 0 at 0 (God of War's
    /// cloud layer, ~40 short strips), the frame's screen-space vertices as
    /// they are. Raw vertices left in PSP RAM (zero copy) are in memory that
    /// is not cached: reading one alpha byte each of God of War's ~45 such
    /// draws cost the display thread 3.1 ms a frame for no triangle worth
    /// leaving out (2026-11-26, a frozen gameplay frame: 32.2 -> 35.3 ms),
    /// so those are read only while it pays (`zero_alpha::Memo`).
    /// None if the draw is not such a one (or has more than
    /// `ZERO_ALPHA_MOST_INDICES` indices), no triangle goes, or the strip
    /// without them would be longer than it was
    /// (`zero_alpha::cull_strip_runs`); a count of 0 if they all go.
    fn cull_zero_alpha(&mut self, frame: &Frame, draw: &Draw, source: DrawIndices, indices: *const u16, index_count: u32) -> Option<(*const u16, u32)> {
        if ZERO_ALPHA.load(Ordering::Relaxed) == 0
            || index_count == 0
            || index_count as usize > ZERO_ALPHA_MOST_INDICES
        {
            return None;
        }
        let keeps_target = zero_alpha::keeps_target(frame, draw);
        // (Only layers the CPU looked at for their depth already: 3D games
        // draw hundreds of alpha-tested meshes that never fade out.)
        let faded = || FADED_LAYERS.load(Ordering::Relaxed) != 0 && self.plane.is_some() && draw.flags & draw_flags::RAW_VERTICES != 0 && zero_alpha::rejects_zero(draw);
        let tested = !keeps_target && draw.flags & draw_flags::TEXTURED != 0 && TESTED_TEXELS.load(Ordering::Relaxed) != 0 && zero_alpha::rejects_zero(draw);
        let faded = !keeps_target && faded();
        if !keeps_target && !tested && !faded {
            return None;
        }
        let start = draw_clock();
        let texels = match (keeps_target, tested, faded) {
            (false, false, _) => TexelCull::Off,
            (false, true, false) => TexelCull::Only,
            _ => TexelCull::Too,
        };
        let list = self.zero_alpha_list(frame, draw, source, indices, index_count, texels);
        if tested && list.is_some() {
            stats().tested0_draws += 1;
        }
        stats().alpha0_us += draw_clock().wrapping_sub(start);
        list
    }

    /// The triangles of `shape` without those that are `gone` (counted in
    /// `found`), put into `room`; how they are drawn is `index_primitive`.
    #[inline(always)]
    fn cull_shape<'r, C: Copy>(
        &mut self,
        shape: CullShape,
        mut corner: impl FnMut(u16) -> C,
        mut gone: impl FnMut(&C, &C, &C) -> bool,
        found: &Found,
        room: &'r mut core::mem::MaybeUninit<[u16; ZERO_ALPHA_MOST_INDICES]>,
    ) -> (Option<zero_alpha::Culled>, &'r [u16]) {
        let CullShape { stored, runs, strip, memo_strip, index_count } = shape;
        // Strips written out as a list take 3 indices a triangle (the room for both).
        let list_length = if runs {
            run_corners(stored) as usize
        } else if memo_strip {
            3 * stored.len().saturating_sub(2)
        } else {
            index_count as usize
        };
        let local = index_room(room, (index_count as usize).max(list_length));
        let mut written_out = core::mem::MaybeUninit::uninit();
        let culled = if memo_strip {
            let culled = zero_alpha::cull_strip_list_by(stored, corner, gone, local);
            if culled.is_some() {
                self.index_primitive = gxm::PRIMITIVE_TRIANGLES;
                stats().alpha0_as_list += 1;
            }
            culled
        } else if strip {
            // One strip of the draw's runs (`draw_indices`): made again from
            // them. Where the kept triangles lie scattered (God of War's light
            // streaks), the joins make that longer than the strip was, or
            // than a list of the kept ones: then that list, drawn as a list.
            let strip_room = &mut local[..index_count as usize];
            match zero_alpha::cull_strip_runs_by(stored, &mut corner, &mut gone, strip_room) {
                Some(culled) if culled.indices <= 3 * culled.kept as usize => Some(culled),
                // (None also where nothing went: then no list either.)
                _ if found.any.get() && list_length <= ZERO_ALPHA_MOST_INDICES => {
                    found.texels.set(0); // counted again
                    let culled = runs_as_list(stored, &mut written_out, list_length, &mut corner, &mut gone, local);
                    if culled.is_some() {
                        self.index_primitive = gxm::PRIMITIVE_TRIANGLES;
                        stats().alpha0_as_list += 1;
                    }
                    culled
                }
                _ => None,
            }
        } else if runs {
            runs_as_list(stored, &mut written_out, list_length, &mut corner, &mut gone, local)
        } else {
            // The frame's own triangle list.
            zero_alpha::cull_list_by(stored, &mut corner, &mut gone, local)
        };
        (culled, local)
    }

    /// `cull_zero_alpha` for a draw that writes nothing where its alpha is 0
    /// (`texel_cull`: whether that of its texels counts).
    /// Not inlined: its two index lists (16 KiB of stack) exist only while it runs.
    #[inline(never)]
    fn zero_alpha_list(&mut self, frame: &Frame, draw: &Draw, source: DrawIndices, indices: *const u16, index_count: u32, texel_cull: TexelCull) -> Option<(*const u16, u32)> {
        let stored = source.stored?;
        let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
        let strip = self.index_primitive == gxm::PRIMITIVE_TRIANGLE_STRIP;
        // The index memo's strip (`MEMO_STRIP`), drawn as a strip or as its
        // triangles written out: either way culled as that list.
        let memo_strip = Frame::stored_strip(draw);
        // A raw draw that had too little to leave out waits some frames
        // (`zero_alpha::Memo`): known by its vertices' PSP address, or in the
        // arena (another place every frame) by its texture's. Asked before
        // anything is made for the draw: a waiting one (half of God of
        // War's) then costs a look into the memo, not the texel test's
        // palette and rows, the colour rules, the vertex layouts and the
        // window's place. (The answer needs none of them; a draw that is
        // none for the cull never got an entry, so it is due and leaves
        // below as before.)
        let mode = ZERO_ALPHA.load(Ordering::Relaxed);
        let remembered = draw.flags & draw_flags::RAW_VERTICES != 0 && mode != 2;
        let key = if draw.flags & draw_flags::RAW_PSP_RAM != 0 {
            draw.first_vertex
        } else {
            !frame.textures().get(draw.texture as usize).map_or(0, |texture| texture.address)
        };
        // (Debug "zeroalpha 3": asked after all that, as before.)
        if mode != 3 && remembered && !self.zero_alpha_memo.due(key, draw.index_count) {
            return None;
        }
        let texels = if texel_cull != TexelCull::Off { texel_test(frame, draw) } else { None };
        if texels.is_none() && texel_cull == TexelCull::Only {
            return None;
        }
        // What is known of the corners: raw vertices' alpha bytes (where
        // the colour rules keep 0 at 0) and texture coordinates (where the
        // texel test applies), or the frame's vertices as they are.
        let raw = if draw.flags & draw_flags::RAW_VERTICES != 0 {
            if draw.flags & draw_flags::RAW_SPRITES != 0 {
                return None;
            }
            let colors = frame.raw_colors_of(draw)?;
            let format = VertexFormat(draw.vertex_format);
            let (base, region_end) = raw_window(frame, draw)?;
            // Safe: the block the GPU reads the draw's vertices from, from its vertex 0 on.
            let bytes = unsafe { core::slice::from_raw_parts(base as *const u8, region_end - base) };
            let alphas = if zero_alpha::raw_zero_stays_zero(colors) { zero_alpha::RawAlphas::new(format, bytes) } else { None };
            let uvs = if texels.is_some() { frame.raw_transform_of(draw).and_then(|(_, camera)| zero_alpha::RawUv::new(format, camera, colors)) } else { None };
            if alphas.is_none() && uvs.is_none() {
                return None;
            }
            Some((alphas, uvs, bytes, format.layout().size as usize))
        } else if draw.transform != 0 || draw.flags & draw_flags::CACHED_VERTICES != 0 {
            return None; // model space: the GPU may light them
        } else {
            None
        };
        let texels = texels.filter(|_| raw.is_none_or(|(_, uvs, _, _)| uvs.is_some()));
        let first_vertex = draw.first_vertex as usize;
        let own = if raw.is_none() { frame.vertices.get(first_vertex..first_vertex.checked_add(draw.vertex_count as usize)?)? } else { &[] };
        if mode == 3 && remembered && !self.zero_alpha_memo.due(key, draw.index_count) {
            return None;
        }
        // The new list is put together on the stack and copied into the
        // frame pool in one go: the pool (and the index ring) is slow to
        // write and read index by index (as `cull_black_triangles` found).
        // Two lists and the codes, 8 KiB each: the display thread (64 KiB) used
        // at most 18.3 KiB of its stack in God of War's gameplay with the lists
        // (debug "stackfree paint", 2026-11-26); this function is not inlined into
        // the draw path, so they are there only while it runs.
        stats().alpha0_read += 1;
        // Three corners of alpha 0, or only transparent texels between them.
        let found = Found::default();
        let mut new_list = core::mem::MaybeUninit::uninit();
        let mut code_room = [const { core::mem::MaybeUninit::uninit() }; alpha_codes::MOST_VERTICES];
        let coded = if mode == 4 {
            None
        } else if let Some((alphas, uvs, bytes, _)) = &raw {
            let burst = (draw.flags & draw_flags::RAW_PSP_RAM != 0).then_some(crate::platform::psp_copy as nativeres_core::plane_depth::Burst);
            // (Not where the draw takes a few vertices here and there.)
            let span = raw_vertex_span(frame, draw).filter(|(first, end)| end - first <= 2 * index_count);
            let codes = AlphaCodes::new(alphas.as_ref(), uvs.zip(texels.as_ref()));
            codes.zip(span).and_then(|(codes, span)| Some((codes.of_vertices(bytes, burst, span, &mut code_room)?, codes, span.0)))
        } else {
            let codes = AlphaCodes::of_corners(texels.as_ref());
            codes.of_vertices(alpha_codes::corner_bytes(own), None, (0, own.len() as u32), &mut code_room).map(|made| (made, codes, 0))
        };
        let shape = CullShape { stored, runs, strip, memo_strip, index_count };
        let (culled, local) = if let Some((made, codes, first)) = coded {
            stats().alpha0_coded += 1;
            let corner = |vertex: u16| made.get((vertex as usize).wrapping_sub(first as usize)).copied().unwrap_or(Code::NOTHING);
            let gone = |a: &Code, b: &Code, c: &Code| {
                let gone = codes.gone(*a, *b, *c);
                found.texels.set(found.texels.get() + (gone == Gone::Texels) as u32);
                found.any.set(found.any.get() | (gone != Gone::No));
                gone != Gone::No
            };
            self.cull_shape(shape, corner, gone, &found, &mut new_list)
        } else {
            // (In PSP RAM: through a window copied in bursts.)
            let mut window = raw.filter(|_| draw.flags & draw_flags::RAW_PSP_RAM != 0).map(|(_, _, bytes, stride)| VertexWindow::new(stride, bytes, if runs { stored } else { &[] }));
            // A corner as the texel test reads it (coordinates in 1/16 texels);
            // one without coordinates keeps its triangle.
            let make = |zero: bool, uv: Option<[f32; 2]>| match &texels {
                Some(texels) => texels.corner(zero, uv),
                None => zero_alpha::Corner::alpha_only(zero),
            };
            let corner = |vertex: u16| match (&mut window, &raw) {
                (Some(window), Some((alphas, uvs, _, _))) => match window.at(vertex) {
                    Some(bytes) => make(alphas.is_some_and(|alphas| alphas.over(bytes).is_zero(0)), uvs.and_then(|uvs| uvs.uv(bytes, 0))),
                    None => zero_alpha::Corner::alpha_only(false),
                },
                (_, Some((alphas, uvs, bytes, _))) => make(alphas.is_some_and(|alphas| alphas.is_zero(vertex)), uvs.and_then(|uvs| uvs.uv(bytes, vertex))),
                (_, None) => match own.get(vertex as usize) {
                    Some(vertex) => make(vertex.color >> 24 == 0, Some([vertex.u, vertex.v])),
                    None => zero_alpha::Corner::alpha_only(false),
                },
            };
            let gone = |a: &zero_alpha::Corner, b: &zero_alpha::Corner, c: &zero_alpha::Corner| {
                if a.zero && b.zero && c.zero {
                    found.any.set(true);
                    return true;
                }
                let goes = texels.as_ref().is_some_and(|texels| texels.gone(a, b, c));
                found.texels.set(found.texels.get() + goes as u32);
                found.any.set(found.any.get() | goes);
                goes
            };
            let result = self.cull_shape(shape, corner, gone, &found, &mut new_list);
            if let Some(window) = &window {
                stats().alpha0_fills += window.fills;
                stats().alpha0_fill_bytes += window.fill_bytes;
            }
            result
        };
        if texels.is_some() {
            stats().texel0_draws += 1;
            stats().texel0_culled += found.texels.get();
        }
        if remembered {
            // (No cull made: as if none of its triangles went.)
            let (gone, kept) = culled.map_or((0, 1), |culled| (culled.culled, culled.kept));
            self.zero_alpha_memo.note(key, draw.index_count, gone, kept);
        }
        let culled = culled?;
        let stats = stats();
        stats.alpha0_draws += 1;
        stats.alpha0_culled += culled.culled;
        stats.alpha0_kept += culled.kept;
        if culled.kept == 0 {
            stats.alpha0_skipped += 1;
            return Some((indices, 0));
        }
        let out = frame_pool_alloc(culled.indices as u32 * 2, 2) as *mut u16;
        if out.is_null() {
            return None;
        }
        // Safe: the pool gave `culled.indices` u16s.
        unsafe { core::ptr::copy_nonoverlapping(local.as_ptr(), out, culled.indices) };
        Some((out as *const u16, culled.indices as u32))
    }

    /// The draw's triangle corners as an index buffer the GPU can read and
    /// their count: the index ring's list (written by the capture), or
    /// built in the frame pool (index runs written out in the order frame.rs
    /// run_indices gives; plain indices copied). None if the pool is full or
    /// the draw's indices lie outside the frame.
    fn draw_indices(&mut self, frame: &Frame, draw: &Draw, source: DrawIndices, strips: bool) -> Option<(*const u16, u32)> {
        let start = draw_clock();
        let stored = source.stored?;
        if Frame::stored_strip(draw) {
            return self.memo_strip_indices(frame, stored, source.ring_entry, strips, start);
        }
        let stats = stats();
        // The ring's strip, its length known.
        if source.ring_count != 0 && strips && draw_memo(memos::RING_COUNT) && STRIP_RUNS.load(Ordering::Relaxed) {
            let (at, count) = (source.ring_entry & !RING_STRIP, source.ring_count as u32);
            if at as u64 + count as u64 <= frame.ring_indices_len as u64 {
                self.index_primitive = gxm::PRIMITIVE_TRIANGLE_STRIP;
                stats.strip_draws += 1;
                stats.strip_indices += count;
                stats.ring_draws += 1;
                stats.ring_counted += 1;
                stats.indices_us += draw_clock().wrapping_sub(start);
                // Safe: inside the ring (its entry says there is one).
                return Some((unsafe { frame.ring_indices.add(at as usize) }, count));
            }
        }
        let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
        // Raw draws of strips only: one GPU triangle strip (core
        // `stitched_strip`, `STRIP_RUNS`), only where the caller draws with
        // `index_primitive`.
        let strip = if strips && runs && draw.flags & draw_flags::RAW_VERTICES != 0 && STRIP_RUNS.load(Ordering::Relaxed) {
            stitched_strip_counts(stored)
        } else {
            None
        };
        let corners = match strip {
            Some((_, corners)) => corners,
            None if runs => run_corners(stored),
            None => draw.index_count,
        };
        let strip = strip.map(|(count, _)| count);
        self.index_primitive = if strip.is_some() { gxm::PRIMITIVE_TRIANGLE_STRIP } else { gxm::PRIMITIVE_TRIANGLES };
        let count = strip.unwrap_or(corners);
        if strip.is_some() {
            stats.strip_draws += 1;
            stats.strip_indices += count;
            stats.strip_corners += corners;
        }
        // Written out by the capture already (the index ring), if in the
        // form wanted (a frozen frame redrawn with the other `stripdraws`).
        // Or the index memo's list (`RING_MEMO`), read where it lies.
        let marked = source.ring_entry;
        let memo = marked != NO_RING_INDICES && marked & RING_MEMO != 0;
        let (at, ring_strip) = (marked & !(RING_STRIP | RING_MEMO), marked & RING_STRIP != 0);
        let (base, len) = if memo { memo_indices_of(frame) } else { (frame.ring_indices, frame.ring_indices_len) };
        if marked != NO_RING_INDICES && ring_strip == strip.is_some() && !base.is_null() && at as u64 + count as u64 <= len as u64 {
            stats.ring_draws += 1;
            stats.indices_us += draw_clock().wrapping_sub(start);
            // Safe: inside the ring or the memo (checked above).
            return Some((unsafe { base.add(at as usize) }, count));
        }
        let out = frame_pool_alloc(count * 2, 2) as *mut u16;
        if !out.is_null() {
            // Safe: the pool gave `count` u16s.
            let out = unsafe { core::slice::from_raw_parts_mut(out, count as usize) };
            if strip.is_some() {
                out.iter_mut().zip(stitched_strip(stored)).for_each(|(slot, index)| *slot = index);
            } else if runs {
                write_runs(stored, out);
            } else {
                out.copy_from_slice(stored);
            }
        }
        stats.indices_us += draw_clock().wrapping_sub(start);
        // (Raw draws' `vertex_count` is no count of vertices of ours.)
        let own_vertices = if draw.flags & draw_flags::RAW_VERTICES != 0 { 0 } else { draw.vertex_count };
        stats.pool_kb += (count * 2 + own_vertices * core::mem::size_of::<FrameVertex>() as u32) / 1024;
        (!out.is_null()).then_some((out as *const u16, count))
    }

    /// `draw_indices` for a draw whose words in the index memo are one
    /// triangle strip (core `MEMO_STRIP`, `list_as_strip`): drawn as that
    /// strip, read where it lies (its `RING_MEMO | RING_STRIP` entry), where
    /// the caller draws with `index_primitive` (`strips`); else (and with
    /// debug `liststrips 2`) its triangles written out as a list in the
    /// frame pool (core `strip_list`: the list it was made from, without
    /// degenerate triangles, which draw nothing).
    #[inline(never)]
    fn memo_strip_indices(&mut self, frame: &Frame, stored: &[u16], marked: u32, strips: bool, start: u64) -> Option<(*const u16, u32)> {
        let stats = stats();
        if strips && LIST_STRIPS.load(Ordering::Relaxed) != 2 {
            self.index_primitive = gxm::PRIMITIVE_TRIANGLE_STRIP;
            let count = stored.len() as u32;
            stats.list_strip_draws += 1;
            stats.list_strip_indices += count;
            let (base, len) = memo_indices_of(frame);
            let at = marked & !(RING_STRIP | RING_MEMO);
            stats.indices_us += draw_clock().wrapping_sub(start);
            if marked != NO_RING_INDICES && marked & (RING_MEMO | RING_STRIP) == RING_MEMO | RING_STRIP && !base.is_null() && at as u64 + count as u64 <= len as u64 {
                stats.ring_draws += 1;
                // Safe: inside the memo (checked above).
                return Some((unsafe { base.add(at as usize) }, count));
            }
            let out = frame_pool_alloc(count * 2, 2) as *mut u16;
            if out.is_null() {
                return None;
            }
            // Safe: the pool gave `count` u16s.
            unsafe { core::ptr::copy_nonoverlapping(stored.as_ptr(), out, stored.len()) };
            return Some((out as *const u16, count));
        }
        self.index_primitive = gxm::PRIMITIVE_TRIANGLES;
        let count = 3 * strip_list_triangles(stored);
        stats.list_strip_lists += 1;
        let out = frame_pool_alloc(count.max(3) * 2, 2) as *mut u16;
        if !out.is_null() {
            // Safe: the pool gave `count` u16s.
            let out = unsafe { core::slice::from_raw_parts_mut(out, count as usize) };
            if out.len() <= ZERO_ALPHA_MOST_INDICES {
                // Written on the stack, copied into the pool in one go (the
                // pool is slow to write index by index: `zero_alpha_list`).
                let mut room = core::mem::MaybeUninit::uninit();
                let list = index_room(&mut room, out.len());
                write_strip_list(stored, list);
                out.copy_from_slice(list);
            } else {
                write_strip_list(stored, out);
            }
        }
        stats.indices_us += draw_clock().wrapping_sub(start);
        stats.pool_kb += count * 2 / 1024;
        (!out.is_null()).then_some((out as *const u16, count))
    }

    /// The frame's vertices of `draw`, copied into the frame pool so the GPU
    /// can read them (our programs' matrix does the scaling and the depth);
    /// only textures from our render targets need their texture coordinates
    /// scaled. Draws without fog have fog 1 in every vertex (the core makes
    /// sure). The texture coordinates moved by `uv_shift` (core ge_grid
    /// `shift`). Screen-space corners where the GE puts them with `positions`
    /// (the viewport centre and `Draws::positions`, core ge_math
    /// `corner_position`). `used`: the only indices drawn, if not all; the
    /// other corners' places may stay unwritten. None if the pool is full.
    fn textured_vertices(
        frame: &Frame,
        draw: &Draw,
        uv_scale: [f32; 2],
        uv_shift: [f32; 2],
        positions: Option<(Option<(f32, f32)>, (bool, bool))>,
        used: Option<&[u16]>,
    ) -> Option<&'static mut [FrameVertex]> {
        let first = draw.first_vertex as usize;
        let vertices = frame.vertices.get(first..first.checked_add(draw.vertex_count as usize)?)?;
        let out = frame_pool_alloc(draw.vertex_count * core::mem::size_of::<FrameVertex>() as u32, 16) as *mut FrameVertex;
        if out.is_null() {
            return None;
        }
        // Safe: the pool gave room for `vertex_count` vertices.
        let out = unsafe { core::slice::from_raw_parts_mut(out, vertices.len()) };
        if CORNER_RUNS.load(Ordering::Relaxed) != 0 {
            let (centre, ways) = positions.unwrap_or((None, (false, false)));
            let placing = Placing { centre, ways, uv_scale, uv_shift };
            match used {
                Some(used) if used.len() < vertices.len() => {
                    corner_run::place_used(vertices, used, out, &placing);
                    stats().corners_left += (vertices.len() - used.len()) as u32;
                }
                _ => corner_run::place_all(vertices, out, &placing),
            }
            stats().corners_placed += vertices.len() as u32;
            return Some(out);
        }
        out.copy_from_slice(vertices);
        if uv_scale != [1.0, 1.0] {
            for vertex in out.iter_mut() {
                vertex.u *= uv_scale[0];
                vertex.v *= uv_scale[1];
            }
        }
        shift_texcoords(out, uv_shift);
        if let Some((centre, ways)) = positions.filter(|(_, (grid, lines))| *grid || *lines) {
            for vertex in out.iter_mut() {
                (vertex.x, vertex.y) = nativeres_core::ge_math::corner_position(vertex.x, vertex.y, centre, ways);
            }
        }
        Some(out)
    }

    /// A raw draw's triangles next to the camera as the GE draws them (core
    /// `near_cut`): those with a corner off its screen range left out, those
    /// the near plane cuts taken out of the draw's index list and their pieces
    /// made here. Only in games whose picture needs it (`game_quirks::near_cut`),
    /// and small float draws facing the screen in all (`near_cut::asks_facing`).
    /// None where the draw has no such triangle (known from its
    /// position format for nearly all: no vertex is read), or it is left to
    /// the GPU as before: positions whose format doesn't say (float, skinned),
    /// a separate specular colour or clip distances (the raw programs' only),
    /// a span or stride too large, or the frame pool is full.
    /// Not inlined: its marks (6 KiB) and vertex copies are on the stack only
    /// while it runs.
    #[inline(never)]
    fn near_pieces(&mut self, frame: &Frame, draw: &Draw, source: DrawIndices, uv_scale: [f32; 2], ahead: Option<&draw_ahead::Entry>) -> Option<NearPieces> {
        // (The textured vertex program draws the pieces, without clip distances.)
        if self.state.clip_slot.is_some_and(|slot| slot != 0) || self.programs.textured.vertex.is_null() {
            return None;
        }
        // What an earlier draw of the scene got, its answer kept for the later ones.
        let again = match (source.stored, frame.raw_transform(draw.transform)) {
            (Some(stored), Some(object)) if draw_memo(memos::NEAR_AGAIN) && uv_scale == [1.0, 1.0] && draw.flags & draw_flags::RAW_VERTICES != 0 => {
                let meant = draw.flags & (draw_flags::INDEX_RUNS | draw_flags::RAW_PSP_RAM | draw_flags::RAW_SPRITES) | Frame::stored_strip(draw) as u32;
                let words = [draw.transform, draw.first_vertex, draw.vertex_format, draw.raw_colors, meant];
                Some((object.object_hash() ^ nativeres_core::kept::hash([draw.first_vertex, stored.len() as u32]), words, stored, object))
            }
            _ => None,
        };
        // Safe: display thread only.
        let found = unsafe { NEAR_FOUND.get() };
        // Worked out ahead (its corners' coordinates times 1).
        if let Some((pieces, counts)) = ahead.and_then(|entry| entry.near.as_ref()).filter(|_| uv_scale == [1.0, 1.0]) {
            stats().near.add(counts);
            if let Some((hash, words, stored, _)) = again {
                found.keep(hash, words, NearFound { stored, pieces: *pieces });
            }
            return *pieces;
        }
        if let Some((hash, words, stored, object)) = &again {
            let same = |kept: &[u32; 5]| {
                kept[1..] == words[1..] && (kept[0] == words[0] || frame.raw_transform(kept[0]).is_some_and(|kept| kept.same_object(object)))
            };
            // Safe: index words of the frame being drawn, or of the memo they
            // were taken from, as long as this scene.
            if let Some(known) = found.find_by(*hash, same).filter(|known| core::ptr::eq(known.stored, *stored) || unsafe { &*known.stored } == *stored) {
                stats().near_again += 1;
                return known.pieces;
            }
        }
        let mut counts = near_pieces::Counts::default();
        let start = draw_clock();
        let pieces = near_pieces::find(frame, draw, source.stored, uv_scale, &mut self.near_view, &mut frame_pool_alloc, &mut counts);
        stats().near.add(&counts);
        stats().near_us += draw_clock().wrapping_sub(start);
        // (Not what had no room: the next one may have.)
        if let Some((hash, words, stored, _)) = again.filter(|_| counts.missed == 0) {
            found.keep(hash, words, NearFound { stored, pieces });
        }
        pieces
    }

    /// The corners of a draw sampled at the PSP pixel's centre, or of a nearest one
    /// put on the texel grid, where the GE draws them (core
    /// `texel_grid::placed_corners`), in the frame pool with a list counting them. None (the draw's own vertices): not such a draw,
    /// a separate specular colour or clip distances (the raw programs' only),
    /// or the pool is full.
    #[inline(never)]
    fn placed_vertices(&self, frame: &Frame, draw: &Draw, grid: &GridSampling, ahead: Option<&draw_ahead::Entry>) -> Option<Placed> {
        if self.state.clip_slot.is_some_and(|slot| slot != 0) {
            return None;
        }
        match ahead {
            Some(entry) => entry.placed,
            None => placed_vertices(frame, draw, grid, self.vertex_room.copied(), None, &mut frame_pool_alloc),
        }
    }

    /// `draw`'s window frame in two parts (core `line_tiles::split_tiles`).
    /// None: drawn whole, as it isn't one or the pool is full.
    #[inline(never)]
    fn line_tiles(&self, frame: &Frame, draw: &Draw, grid: &GridSampling) -> Option<LineTiles> {
        let mask = crate::textures::texel_mask(draw.texture as usize)?;
        // (The color program has no clip distances.)
        if self.state.clip_slot.is_some_and(|slot| slot != 0) {
            return None;
        }
        let split = nativeres_core::texel_grid::line_tiles::split_tiles(frame, draw, grid, mask)?;
        let (corners, lines) = (split.centre(), split.lines());
        // (The centre's corners, then four a line; six indices each.)
        let centre = frame_pool_alloc(core::mem::size_of_val(corners) as u32, 16) as *mut FrameVertex;
        let colors = frame_pool_alloc((4 * lines.len() * core::mem::size_of::<basic_programs::ColorVertex>()) as u32, 16) as *mut [basic_programs::ColorVertex; 4];
        let list = frame_pool_alloc(2 * (corners.len() + 6 * lines.len()) as u32, 2) as *mut u16;
        if centre.is_null() || colors.is_null() || list.is_null() {
            return None;
        }
        let z = gpu_depth(split.z);
        // Safe: room for as many of each, just given.
        unsafe {
            core::ptr::copy_nonoverlapping(corners.as_ptr(), centre, corners.len());
            for i in 0..corners.len() {
                list.add(i).write(i as u16);
            }
            let line_list = list.add(corners.len());
            for (i, line) in lines.iter().enumerate() {
                let [left, top, right, bottom] = line.area.map(|at| at as f32 * SCALE);
                let corner = |x: f32, y: f32| basic_programs::ColorVertex { x, y, z, color: line.color };
                colors.add(i).write([corner(left, top), corner(right, top), corner(left, bottom), corner(right, bottom)]);
                let first = 4 * i as u16;
                (line_list.add(6 * i) as *mut [u16; 6]).write([first, first + 1, first + 2, first + 1, first + 3, first + 2]);
            }
            Some(LineTiles {
                centre: (centre as *const FrameVertex, list as *const u16, corners.len() as u32),
                lines: (colors as *const basic_programs::ColorVertex, line_list as *const u16, 6 * lines.len() as u32),
            })
        }
    }

    /// Fallback without our programs: the basic texture-tint program, with
    /// the first vertex's colour for the whole draw. Sets the programs and
    /// returns the vertices, or null if the frame pool is full.
    fn use_basic_texture_tint(&mut self, frame: &Frame, draw: &Draw, uv_scale: [f32; 2]) -> *const c_void {
        let first = draw.first_vertex as usize;
        let Some(vertices) = first.checked_add(draw.vertex_count as usize).and_then(|end| frame.vertices.get(first..end)) else {
            return null();
        };
        let out = frame_pool_alloc(draw.vertex_count * core::mem::size_of::<basic_programs::TextureVertex>() as u32, 8)
            as *mut basic_programs::TextureVertex;
        if out.is_null() || vertices.is_empty() {
            return null();
        }
        // Safe: the pool gave room for them.
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out, vertices.len()) };
        let centre = nativeres_core::texel_grid::viewport_centre(frame, draw);
        for (out, vertex) in out_slice.iter_mut().zip(vertices) {
            let (x, y) = nativeres_core::ge_math::corner_position(vertex.x, vertex.y, centre, self.positions);
            *out = basic_programs::TextureVertex {
                x: x * SCALE,
                y: y * SCALE,
                z: gpu_depth(vertex.z),
                w: 1.0,
                u: vertex.u * uv_scale[0],
                v: vertex.v * uv_scale[1],
            };
        }
        let mut tint = [0.0f32; 4];
        for (channel, value) in tint.iter_mut().enumerate() {
            *value = ((vertices[0].color >> (8 * channel)) & 0xFF) as f32 / 255.0;
        }
        if draw.flags & draw_flags::DOUBLE_COLOR != 0 {
            // The shader's output is clamped: values above 1 saturate, like on the PSP.
            for value in tint.iter_mut().take(3) {
                *value *= 2.0;
            }
        }
        let Some(basic) = basic_programs::get() else {
            return null();
        };
        let fragment = self.programs.blend_program(Kind::TextureTint, draw.blend, self.keep_target_alpha);
        let fragment = if fragment.is_null() { basic.texture_tint_fragment } else { fragment };
        self.use_programs(basic.texture_vertex, basic.texture_wvp, basic_programs::ORTHO.as_ptr(), fragment);
        self.use_fragment_color(basic.tint_color, tint);
        out as *const c_void
    }

    /// A textured draw. `palette`: the colour table of an index texture,
    /// else null. `uv_scale`: multiplies the texture coordinates (1, 1
    /// except for render targets used as textures). `opaque_rows`: rows from
    /// the top of the texture with only opaque texels (frame_loop.rs
    /// `opaque_rows`; `ALL_ROWS_OPAQUE`: every texel the GPU can sample).
    /// `cutout`: it has only texels of alpha 0 and 255 (core
    /// `palette_texture_cutout`).
    fn draw_textured(
        &mut self,
        frame: &Frame,
        draw: &Draw,
        source: DrawIndices,
        texture: &TextureObject,
        palette: *const c_void,
        uv_scale: [f32; 2],
        opaque_rows: u16,
        lowest_alpha: u8,
        cutout: bool,
        from_target: bool,
        black: Option<BlackOutside>,
    ) {
        step(steps::GRID, 0);
        let convert_start = draw_clock();
        // (Not `take` at once: nearly always none, and that moves the room of
        // the tiles twice.)
        let lit_tiles = if self.lit_tiles.is_some() { self.lit_tiles.take() } else { None };
        // One texel per PSP pixel at the texel centres: the nearest texel,
        // the PSP's own picture at 2x (core texel_grid).
        let on_grid;
        // (Small draws answered from the memo when their corners repeat:
        // the same result, the GE's plane maths not done again.)
        let (memo_hits, turned_down) = (self.grid_memo.hits, self.grid_memo.turned_down);
        let ahead = draw_ahead::of_draw(draw);
        self.vertex_room.clear();
        // A shade again behind the late sky: with what its first time made.
        let made = self.made_shades.find(draw);
        if made.is_some_and(|made| made.nothing) {
            return;
        }
        let off_grid = |draws: &mut Self| draws.look(frame, draw).is_some_and(|look| nativeres_core::texel_grid::is_off_grid(draw, look));
        let grid = match ahead {
            _ if made.is_some() => None,
            Ahead::Entry(entry) => entry.grid,
            Ahead::Nothing => None,
            // (Asked once for the draws that can't be on it, most of a 3D
            // scene: both calls below ask again.)
            Ahead::Unknown if off_grid(self) || !nativeres_core::texel_grid::may_be_on_grid(frame, draw) => None,
            Ahead::Unknown => {
                use nativeres_core::texel_grid::{copy_in_place, grid_sampling_memo};
                copy_in_place(frame, draw, &mut self.vertex_room, &mut |offset, bytes, room| read_raw(raw_window(frame, draw), offset, bytes, room));
                grid_sampling_memo(frame, draw, self.vertex_room.copied(), &mut self.grid_memo)
            }
        };
        if self.grid_memo.hits != memo_hits {
            stats().texel_grid_memo_hits += 1;
        }
        stats().texel_grid_turned_down += self.grid_memo.turned_down.wrapping_sub(turned_down);
        // Where its corners go (core ge_math `draw_positions`; not on the
        // GE's grid for a draw on the texel grid, which places its pixels).
        let ge_centre = nativeres_core::texel_grid::viewport_centre(frame, draw);
        self.positions = nativeres_core::ge_math::draw_positions(ge_centre.is_some(), grid.is_some());
        // A window frame's lines as plain colors (core `line_tiles`), drawn
        // after what is left of it, if that takes its program at the centre.
        let tiles = match grid.filter(|grid| grid.is_centre() && matches!(ahead, Ahead::Unknown)) {
            Some(grid) if uv_scale == [1.0, 1.0] && !from_target && black.is_none() => self.line_tiles(frame, draw, &grid),
            _ => None,
        };
        // A draw a hair off one texel per pixel (`GridSampling::is_centre`)
        // keeps its filter: the TEXEL_SNAP twin samples it at the PSP
        // pixel's centre (below); without a twin it draws as before.
        let draw = if grid.is_some_and(|grid| !grid.is_centre()) {
            stats().texel_grid_draws += 1;
            on_grid = Draw { flags: draw.flags & !draw_flags::LINEAR_FILTER, ..*draw };
            &on_grid
        } else {
            if grid.is_some() {
                stats().uv_centre_draws += 1;
            }
            draw
        };
        step(steps::FILTER, 0);
        let magnified = self.use_ge_grid(frame, draw, texture, grid.is_some(), from_target);
        step(steps::INDICES, 0);
        // Triangles the GE samples off the texel's centre (core
        // `GridSampling`): the TEXEL_SNAP program, drawn per run of triangles
        // with the same offset (below), from a triangle list in the core's
        // order (no strip; no culls, which would drop triangles from it).
        let snap = grid.filter(|grid| !grid.is_nearest());
        // A nearest draw's quads on whole pixels and texels (core
        // `GridSampling::turns`): its own program, our corners. (Not over a
        // target texture's scale, nor where nearest draws are filtered.)
        let turns = grid.filter(|grid| grid.turns && uv_scale == [1.0, 1.0] && !smooth_textures());
        let black = black.filter(|_| snap.is_none() && turns.is_none() && made.is_none());
        let made_indices = made.map(|made| {
            self.index_primitive = made.primitive;
            (made.indices, made.index_count)
        });
        let Some((indices, index_count)) = made_indices.or_else(|| self.draw_indices(frame, draw, source, snap.is_none() && turns.is_none())) else {
            return; // the frame pool is full
        };
        let snap = snap.filter(|grid| index_count == 3 * grid.triangles as u32 && self.index_primitive == gxm::PRIMITIVE_TRIANGLES);
        let (mut indices, mut index_count) = (indices, index_count);
        // The only tiles it changes, if found (`BLACK_TILES`).
        let mut black_tiles = None;
        if let Some(made) = made {
            black_tiles = made.tiles;
        }
        if skip(8) {
            return;
        }
        // Triangles next to the camera, as the GE cuts them or throws them
        // away (core near_cut): the draw without them, then their pieces.
        step(steps::NEAR, 0);
        let near = if snap.is_none() && made.is_none() && !matches!(ahead, Ahead::Nothing) { self.near_pieces(frame, draw, source, uv_scale, ahead.entry()) } else { None };
        if let Some(near) = &near {
            if near.count == 0 && near.corner_count == 0 {
                return; // nothing of the draw is left
            }
            (indices, index_count) = (near.list, near.count);
            self.index_primitive = if near.strip { gxm::PRIMITIVE_TRIANGLE_STRIP } else { gxm::PRIMITIVE_TRIANGLES };
        }
        // Triangles whose corners all have alpha 0 in a blend that then
        // keeps the target: left out (core zero_alpha). (Not next to the
        // black-texel cull below, which reads the draw's own index list.)
        step(steps::ZERO_ALPHA, 0);
        if made.is_none() && black.is_none() && snap.is_none() && turns.is_none() && near.is_none() {
            if let Some((list, count)) = self.cull_zero_alpha(frame, draw, source, indices, index_count) {
                if count == 0 {
                    return; // nothing of the draw is left
                }
                (indices, index_count) = (list, count);
            }
        }
        // A raw layer on the texel grid keeps every triangle (they are
        // counted) or goes as a whole, faded out: the title of Phantasy Star
        // Portable has such a one. (Its texels are looked at as for the
        // bilinear filter: the TEXEL_SNAP program mixes neighbours in.)
        if (snap.is_some() || turns.is_some()) && near.is_none() && draw.flags & draw_flags::RAW_VERTICES != 0 {
            let filtered = Draw { flags: draw.flags | draw_flags::LINEAR_FILTER, ..*draw };
            if self.cull_zero_alpha(frame, &filtered, source, indices, index_count).is_some_and(|(_, count)| count == 0) {
                return;
            }
        }
        // A draw in the state of an earlier one: drawn as that was.
        step(steps::KIND, 0);
        let plain = near.is_none() && grid.is_none() && black.is_none() && lit_tiles.is_none() && !from_target && uv_scale == [1.0, 1.0];
        let mut kind = if plain { self.kind_of(frame, draw, opaque_rows, lowest_alpha) } else { None };
        // What `fog_proven` says of the draw, once it was asked.
        let mut fog_answer = None;
        if let Some((hash, words)) = &mut kind {
            // Safe: display thread only.
            let kinds = unsafe { KINDS.get() };
            let mut known = kinds.find(*hash, words).copied();
            if known.is_some_and(|known| matches!(known.uniforms, KindUniforms::AsksFog)) {
                step(steps::FOG, 0);
                let proven = fog_proven(frame, draw, source);
                fog_answer = Some(proven);
                words[7] |= fog_answer_bits(proven);
                *hash = nativeres_core::kept::hash(*words);
                known = kinds.find(*hash, words).copied();
            }
            step(steps::KIND, 0);
            if let Some(known) = known {
                self.draw_known_kind(frame, draw, &known, texture, palette, indices, index_count, magnified);
                return;
            }
        }
        step(steps::DECIDE, 0);
        // What follows asked the draw's own vertices or object: the answer is
        // no other draw's.
        let mut by_vertices = false;
        // `fog_answer` was found on the way here: the kind gets both entries.
        let mut fog_asked_first = false;
        let alpha_in_vertices = !matches!(VertexFormat(draw.vertex_format).color_format_bits(), 0..=4);
        // The alpha test in the fragment program where the draw has one.
        let programs_ready = self.programs.textured_ready();
        let mut alpha_range = [0.0f32; 4];
        let mut tested = false;
        if programs_ready {
            if let Some(range) = self.alpha_test_range(draw) {
                alpha_range = range;
                tested = ALPHA_SHADER.load(Ordering::Relaxed) != 0;
            }
        }
        let keep = self.keep_target_alpha;
        // A 16-bit PSP target: the frame-read program (alpha test included).
        let mut choice = read_choice(frame, draw, keep);
        // An 8-bit one: blended as the GE does (`BLEND_8888`).
        if choice.is_none() && programs_ready {
            choice = wide_choice(frame, draw, keep, self.exact_blends);
        }
        // 2 x source alpha: the flat program's sibling where the draw needs
        // no more than the flat one and the game reads no target alpha (then
        // every blend is the GE's to the last level, `wide_choice`).
        let double = choice == Some(ReadVariant::Generic)
            && blend::doubles_source_alpha(draw.blend)
            && self.programs.textured.have_double
            && !keep
            && !tested
            && !from_target
            && snap.is_none()
            && draw.flags & draw_flags::MIPS == 0
            && flat_shading(frame, draw)
            && DOUBLE_PROGRAM.load(Ordering::Relaxed) != 0;
        if double {
            choice = None;
        }
        // The FIX B program has no alpha test: the generic one then.
        if tested && matches!(choice, Some(ReadVariant::Fast { way: ReadWay::FixB, .. })) {
            choice = Some(ReadVariant::Generic);
        }
        // Nor have the one, one, add and the MAX program.
        let single = match choice {
            Some(ReadVariant::Fast { way: ReadWay::One, .. }) => Some(&ONE_PROGRAM),
            Some(ReadVariant::Fast { way: ReadWay::Max, .. }) => {
                stats().max_draws += 1;
                Some(&MAX_PROGRAM)
            }
            _ => None,
        };
        if single.is_some_and(|program| tested || program.load(Ordering::Relaxed) == 0) {
            choice = Some(ReadVariant::Generic);
        }
        // An opaque texture and vertices of alpha 255: every fragment has
        // alpha 255 (core `opaque_source`; MHF's ground). A normal blend of
        // it is the source itself: drawn unblended, no frame read. An alpha
        // test that lets 255 pass passes everywhere: dropped (no discard).
        // A masked alpha test (`masked_alpha_test_uniform`): the test program
        // with the mask (`MASKED_TEST`; it has no twins that sample another
        // way), or the generic frame-read one, also into 8-bit targets.
        let masked = tested && is_masked(alpha_range);
        let fix_b_blend = draw.blend & BLEND_ENABLED != 0 && draw.blend & BLEND_FIX_B_ALPHA != 0;
        let mask_program = masked
            && choice.is_none()
            && !fix_b_blend
            && (!keep || frame.stencil_state_of(draw).is_none())
            && snap.is_none()
            && !magnified
            && !self.ge_filtered
            && self.programs.textured.have_test_mask
            && MASKED_TEST.load(Ordering::Relaxed) != 0;
        if masked && !mask_program {
            choice = Some(ReadVariant::Generic);
        }
        // (An 8-bit target's normal blend of an opaque source: GXM's normal
        // blend is exact then, s x 1 + d x 0; no program needed.)
        let wide_normal = |variant: ReadVariant| {
            matches!(variant, ReadVariant::Fast { wide: true, way: ReadWay::Normal, stencil_test: false, .. })
                || (matches!(variant, ReadVariant::Fast { wide: true, keep_alpha: true, way: ReadWay::Add, .. })
                    && OPAQUE_ADD.load(Ordering::Relaxed) != 0)
        };
        // (A program that writes a stencil value, `writes_stencil`: only
        // the value 0 goes back to GXM, by its alpha factors,
        // `StencilWay::Zero`; another value needs the program.)
        let stencil_program = choice.is_some_and(crate::programs::writes_stencil);
        let stencil_zero = !stencil_program || frame.stencil_state_of(draw).and_then(|state| state.write()) == Some(0);
        let unblend = !masked
            && stencil_zero
            && choice.is_some_and(|variant| for_opaque_source(variant) != variant || wide_normal(variant))
            && OPAQUE_SOURCES.load(Ordering::Relaxed) != 0;
        let untest = tested && !masked && alpha_test_lets_255_pass(alpha_range) && OPAQUE_UNTESTED.load(Ordering::Relaxed) != 0;
        step(steps::OPAQUE, 0);
        if opaque_rows != 0 && (unblend || untest) {
            by_vertices |= alpha_in_vertices;
            let start = draw_clock();
            // Raw draws: the texture first (a flag for them) so that a draw
            // whose texture isn't opaque reads no vertices from PSP RAM;
            // the others as before (their vertices are ours, in cached
            // memory, and the rows test counts what it finds).
            let opaque = if draw.flags & draw_flags::RAW_VERTICES != 0 && OPAQUE_USED_ONLY.load(Ordering::Relaxed) != 0 {
                samples_opaque_rows(frame, draw, opaque_rows) && vertices_opaque(frame, draw, source)
            } else {
                vertices_opaque(frame, draw, source) && samples_opaque_rows(frame, draw, opaque_rows)
            };
            if opaque {
                if unblend {
                    choice = choice.and_then(|variant| if is_wide(variant) { None } else { Some(for_opaque_source(variant)) });
                    stats().opaque_draws += 1;
                }
                if untest {
                    tested = false;
                    stats().opaque_untested_draws += 1;
                }
            }
            stats().opaque_us += draw_clock().wrapping_sub(start);
        }
        // Sprites cut out by their palette: every fragment is the source or
        // the target, which GXM's blend gives as well (core `cutout_draw`).
        if cutout
            && unblend
            && !tested
            && snap.is_none()
            && !from_target
            && !palette.is_null()
            && choice.is_some_and(wide_normal)
            && !smooth_textures()
            && nativeres_core::opaque_source::cutout_draw(draw)
            && flat_shading(frame, draw)
            && vertices_opaque(frame, draw, source)
        {
            choice = None;
            stats().cutout_draws += 1;
        }
        // An alpha test that passes every alpha the fragments can have:
        // dropped (`LOWEST_UNTESTED`; the texture's lowest texel alpha and
        // the vertices' lowest final alpha bound them).
        if tested && !masked && OPAQUE_UNTESTED.load(Ordering::Relaxed) != 0 && LOWEST_UNTESTED.load(Ordering::Relaxed) != 0 {
            let start = draw_clock();
            if let Some(vertex_needed) = alpha_test_passes_from(alpha_range).and_then(|needed| vertex_alpha_needed(lowest_alpha, needed)) {
                by_vertices |= alpha_in_vertices;
                if vertices_reach(frame, draw, source, vertex_needed) {
                    tested = false;
                    stats().lowest_untested_draws += 1;
                }
            }
            stats().opaque_us += draw_clock().wrapping_sub(start);
        }
        step(steps::CHOOSE, 0);
        // The fast frame-read programs test one side only (alpha from lo
        // up); other tests (less, equal, not equal) take the generic one.
        // (8-bit targets: GXM's blending then, as before; a stencil value
        // written by the program: the generic one.)
        if tested && !alpha_test_is_one_sided(alpha_range) {
            choice = choice.and_then(|variant| {
                if is_wide(variant) && !crate::programs::writes_stencil(variant) {
                    None
                } else {
                    Some(ReadVariant::Generic)
                }
            });
        }
        // The stencil-writing and stencil-tested fast programs have no
        // TEXEL_SNAP twins: a draw on the texel grid takes the generic one,
        // which has.
        // (Nor has the one with the separate specular colour.)
        let stencil_tested = |variant: ReadVariant| {
            matches!(variant, ReadVariant::Fast { stencil_test: true, .. } | ReadVariant::Fast { way: ReadWay::NormalSpecular | ReadWay::OffSpecular, .. })
        };
        if snap.is_some() && choice.is_some_and(|variant| crate::programs::writes_stencil(variant) || stencil_tested(variant)) {
            choice = Some(ReadVariant::Generic);
        }
        // A draw sampled at the PSP pixel's centre whose fast program has no
        // twin takes the generic one, which has: the PSP's sample at its cost
        // (renderstats `uv_centre_generic`). Not where no twin can read the
        // texture (`CENTRE_PROGRAMS`): it draws as before then, and the
        // generic program would only cost more.
        let centre = snap.is_some_and(|grid| grid.is_centre());
        let centre_programs = CENTRE_PROGRAMS.load(Ordering::Relaxed);
        let centre_twins = centre && centre_programs & 2 != 0;
        let snaps = centre_programs & 1 == 0 || (!from_target && uv_scale == [1.0, 1.0]);
        // (The short twins: without fog.)
        let short_snaps = SHORT_SNAPS.load(Ordering::Relaxed) != 0 && draw.flags & draw_flags::FOG == 0 && snap.is_some_and(|grid| grid.upright || !centre);
        if centre
            && snaps
            && !(short_snaps && choice.is_some_and(|variant| crate::programs::has_short_snap(tested, variant, true)))
            && SNAP_PROGRAMS.load(Ordering::Relaxed) != 0
            && choice.is_some_and(|variant| variant != ReadVariant::Generic && !crate::programs::has_read_snap(tested, variant, centre_twins))
        {
            stats().uv_centre_generic += 1;
            choice = Some(ReadVariant::Generic);
        }
        // The draw's stencil test and value, exactly (core
        // `blend::stencil_way`), while the game reads the target's alpha.
        let (stencil_state, mut stencil_way) = self.stencil_way(frame, draw, true, tested, &mut choice, programs_ready);
        // One value for all of an unblended draw's fragments: the program that
        // writes it (`OPAQUE_STENCIL`).
        let own_stencil = matches!(stencil_way, StencilWay::Zero | StencilWay::FixProgram(_))
            && choice.is_none()
            && !tested
            && snap.is_none()
            && !from_target
            && self.takes_stencil_program(frame, draw);
        if own_stencil && stencil_way == StencilWay::Zero {
            stencil_way = StencilWay::FixProgram(0);
        }
        // Fog that changes nothing (every used vertex's factor cut to 255,
        // `fog_proven`): the program's twin without the fog step, the same
        // pixels.
        if let Some(twin) = choice.and_then(ReadVariant::fogless_twin) {
            if draw.flags & (draw_flags::FOG | draw_flags::TEXTURED) == draw_flags::FOG | draw_flags::TEXTURED {
                step(steps::FOG, 0);
                let proven = fog_answer.unwrap_or_else(|| fog_proven(frame, draw, source));
                step(steps::CHOOSE, 0);
                if proven {
                    choice = Some(twin);
                }
                if !draw_memo(memos::MORE_KINDS) {
                    by_vertices = true;
                } else if fog_answer.is_none() {
                    fog_answer = Some(proven);
                    fog_asked_first = true;
                }
            }
        }
        // Alpha-tested raw sprites added onto a 565 target: flat, so the program that
        // takes their factors from the vertices (Need for Speed's smoke).
        // (Not where the draw takes the GE's filter: no such twin.)
        if tested
            && snap.is_none()
            && !self.ge_filtered
            && programs_ready
            && SPRITE_PROGRAM.load(Ordering::Relaxed) != 0
        {
            if let Some(sprites) = choice.and_then(|variant| nativeres_core::frame::sprite_program(draw.flags, variant)) {
                if self.programs.factor_sprites.ready() && self.programs.read_program(true, tested, sprites).is_some() {
                    choice = Some(sprites);
                    stats().sprite_add_draws += 1;
                }
            }
        }
        // A light laid over the picture: white of one alpha times an opaque
        // texture, added with dither (`ReadWay::AddWhite`).
        let mut read_fog = fog_and_scale(draw);
        if !tested && snap.is_none() && !self.ge_filtered && programs_ready && opaque_rows == ALL_ROWS_OPAQUE {
            if let Some((white, alpha)) = choice.and_then(ReadVariant::for_white_add).zip(white_of_one_alpha(frame, draw)) {
                if self.programs.read_program(true, false, white).is_some() {
                    choice = Some(white);
                    let [factor, offset] = nativeres_core::frame::add_white_uniform(alpha);
                    read_fog = [factor, offset, 0.0, 0.0];
                    stats().add_white_draws += 1;
                }
            }
        }
        let read_variant = choice.unwrap_or(ReadVariant::Generic);
        let read_program = match choice {
            Some(variant) if programs_ready => self.programs.read_program(true, tested, variant).map(|program| program.program),
            _ => None,
        };
        let read = read_program.is_some();
        let read_alpha_range = if tested { alpha_range } else { ALPHA_ALL_PASS };
        // TEXEL_SNAP twins exist for the alpha-test programs: an untested draw
        // takes them with a range that lets every alpha pass. Not for textures
        // from our targets: the nearest texel there, as before.
        // Every grid draw left at the nearest texel this way counts as
        // missed (renderstats `texel_snap_missed`: where twins are lacking).
        let snap = snap.filter(|_| SNAP_PROGRAMS.load(Ordering::Relaxed) != 0);
        let snap = snap.filter(|_| {
            let fits = !from_target && uv_scale == [1.0, 1.0];
            if !fits {
                stats().texel_snap_missed += 1;
            }
            fits
        });
        if snap.is_some() && !tested && !read {
            tested = true;
            alpha_range = ALPHA_ALL_PASS;
        }
        let mut flat = false;
        // The constant-colour program's uTint, if the draw took it.
        let mut const_tint = None;
        // Several colors, each triangle of one: drawn run by run below if
        // `const_tint` (the first run's) is still set then.
        let mut color_runs = None;
        // The stencil value through a BLEND_FIX program, or 0 by GXM's
        // alpha factors (`StencilWay`).
        let mut stencil_value = match stencil_way {
            StencilWay::FixProgram(value) if !read && self.programs.textured.have_fix && (!tested || self.programs.textured.have_test) => {
                Some(StencilValue { value, own_program: own_stencil })
            }
            _ => None,
        };
        let alpha_out = match stencil_way {
            StencilWay::Zero => AlphaOut::Zero,
            _ if stencil_value.is_some() => AlphaOut::Source,
            _ => AlphaOut::AsColor,
        };
        let mut fragment = if let Some(program) = read_program {
            program
        } else if programs_ready {
            let kind = if own_stencil {
                Kind::TexturedStencil
            } else if stencil_value.is_some() {
                if tested { Kind::TexturedTestFix } else { Kind::TexturedFix }
            } else if tested && mask_program {
                stats().mask_test_draws += 1;
                Kind::TexturedTestMask
            } else if tested {
                Kind::TexturedTest
            } else if double {
                flat = true; // the flat one's uniform
                Kind::TexturedDouble
            } else if self.programs.textured.have_flat && flat_shading(frame, draw) {
                flat = true;
                // One vertex colour and no depth: the constant-colour program
                // (it samples as the flat one: `CONST_PLAIN`). Not with
                // FIX B, which goes through the BLEND_FIX programs.
                let fix_b = draw.blend & BLEND_ENABLED != 0 && draw.blend & BLEND_FIX_B_ALPHA != 0;
                let have_const = self.programs.textured.have_const && CONST_PLAIN.load(Ordering::Relaxed) != 0;
                // (Runs of the list as it is: not where triangles are
                // left out or corners placed anew below.)
                let mut color = const_color(frame, draw);
                let as_listed = turns.is_none() && near.is_none() && black.is_none() && self.index_primitive == gxm::PRIMITIVE_TRIANGLES;
                if color.is_none() && have_const && !fix_b && as_listed {
                    // Safe: `indices` holds `index_count` indices (draw_indices).
                    let list = unsafe { core::slice::from_raw_parts(indices, index_count as usize) };
                    color_runs = const_color_vertices(frame, draw).and_then(|vertices| nativeres_core::opaque_source::color_runs(vertices, list));
                    color = color_runs.as_ref().and_then(|runs| runs.as_slice().first()).map(|run| run.1);
                }
                match color {
                    Some(color) if have_const && !fix_b => {
                        const_tint = Some(nativeres_core::opaque_source::const_tint(color, fog_and_scale(draw)[3]));
                        Kind::TexturedConst
                    }
                    _ => Kind::TexturedFlat,
                }
            } else {
                Kind::Textured
            };
            let program = self.programs.blend_program_with(kind, draw.blend, keep, alpha_out);
            if const_tint.is_some() && program.is_null() {
                // No constant-colour program for this blend: the flat one.
                const_tint = None;
                self.programs.blend_program_with(Kind::TexturedFlat, draw.blend, keep, alpha_out)
            } else {
                program
            }
        } else {
            null_mut()
        };
        if stencil_value.is_some() && fragment.is_null() {
            // No BLEND_FIX program for it: the fragment's alpha, as before.
            stencil_value = None;
            fragment = self.programs.blend_program(if tested { Kind::TexturedTest } else { Kind::Textured }, draw.blend, keep);
        }
        if flat && fragment.is_null() {
            flat = false;
            const_tint = None;
            fragment = self.programs.blend_program_with(Kind::Textured, draw.blend, keep, alpha_out);
        }
        if tested && fragment.is_null() {
            // No program for this blend mode: without the test, as before.
            tested = false;
            fragment = self.programs.blend_program_with(Kind::Textured, draw.blend, keep, alpha_out);
        }
        // A target read: the GE's bilinear filter by the GE_FILTER twin of
        // the textured or BLEND_FIX program (`GE_FILTER`); the texture
        // point-filtered below, its size a uniform.
        let mut ge_size = None;
        let mut gathers_target = false;
        if !read
            && !tested
            && !fragment.is_null()
            && self.programs.textured.have_ge
            && match GE_FILTER.load(Ordering::Relaxed) {
                0 => false,
                // Measuring: onto the screen too (+18..71 ms in GoW).
                2 => nativeres_core::frame::ge_filter_read(draw.flags, draw.tests, draw.blend, stencil_way, keep, from_target, true),
                _ => {
                    let offscreen = draw.framebuffer != shown_framebuffer_of(frame);
                    nativeres_core::frame::ge_filter_read(draw.flags, draw.tests, draw.blend, stencil_way, keep, from_target, offscreen)
                }
            }
        {
            if let Some(program) = self.target_gather(fragment, texture) {
                fragment = program;
                gathers_target = true;
                stats().target_gather_draws += 1;
            } else {
                let kind = if stencil_value.is_some() { Kind::TexturedFixGe } else { Kind::TexturedGe };
                let program = self.programs.blend_program_with(kind, draw.blend, keep, alpha_out);
                if !program.is_null() {
                    fragment = program;
                    flat = false;
                    const_tint = None;
                    ge_size = Some(ge_texel_size(&texture.gxm, true));
                    stats().ge_filter_draws += 1;
                }
            }
        }
        // Such a program cuts the coordinates itself: no offset for the
        // bilinear filter (core ge_grid `shift`; the nearest one's stays).
        if (ge_size.is_some() || gathers_target) && (draw.flags & draw_flags::LINEAR_FILTER != 0 || smooth_textures()) {
            self.uv_shift = [0.0; 2];
        }
        // Setting `slopemip`: a draw in the GE's slope level mode (core
        // `draw_flags::MIP_SLOPE`) takes its program's SLOPE_LOD sibling,
        // which picks the level per pixel as the PSP does (uTexSize: the
        // draw's base, the highest level x 16, 8 for the nearest level).
        // Without a sibling it samples level 0 (below), the picture as
        // without the setting. (The constant-colour program has no 1/w.)
        self.slope_uniform = None;
        let mut slope_levels = false;
        if draw.flags & draw_flags::MIP_SLOPE != 0 && !read && ge_size.is_none() && const_tint.is_none() && !fragment.is_null() && SLOPE_PROGRAMS.load(Ordering::Relaxed) != 0 {
            // Safe: a texture description of ours.
            let levels = unsafe { gxm::sceGxmTextureGetMipmapCount(&texture.gxm) };
            if levels > 1 {
                match self.programs.slope_program(fragment) {
                    Some((program, parameter)) => {
                        fragment = program;
                        slope_levels = true;
                        let nearest = if draw.flags & draw_flags::MIP_LINEAR == 0 { 8.0 } else { 0.0 };
                        let base = draw_flags::slope_base(draw.flags) as f32;
                        self.slope_uniform = Some((parameter, [base, ((levels - 1) * 16) as f32, nearest, 0.0]));
                        stats().slope_draws += 1;
                    }
                    None => stats().slope_missed += 1,
                }
            }
        }
        // The TEXEL_SNAP sibling of the alpha-test program and the first
        // run's uTexSize (the texture's size, the offset in 1/16 texels);
        // without one the nearest texel in every triangle.
        let mut snap_first = None;
        // The twins take their four texels from one gather
        // (SnapTexel): only from a texture the texture unit gathers from as
        // the four point samples (core `gather_texture`: power-of-two, no
        // mip levels, no strided view or target texture); else the nearest
        // texel, counted as missed (none seen: KB, MHF, FF1 grid textures).
        let snap_gather = snap.is_some() && {
            // Safe: a texture description of ours.
            let (width, height, levels, strided) = unsafe {
                (
                    gxm::sceGxmTextureGetWidth(&texture.gxm),
                    gxm::sceGxmTextureGetHeight(&texture.gxm),
                    gxm::sceGxmTextureGetMipmapCount(&texture.gxm),
                    gxm::sceGxmTextureGetType(&texture.gxm) == gxm::TEXTURE_TYPE_LINEAR_STRIDED,
                )
            };
            nativeres_core::texture_cache::gpu::gather_texture(width, height, levels, strided, from_target)
        };
        let short_program = match snap {
            Some(_) if short_snaps && read && snap_gather => self.programs.short_snap_program(tested, read_variant, centre),
            _ => None,
        };
        let snap_uniform = |size: [f32; 2], offset: [i8; 2]| if short_program.is_some() { nativeres_core::texel_grid::short_snap_size(size, offset, centre) } else { snap_size(size, offset) };
        let snap = match snap {
            Some(grid) if !fragment.is_null() && snap_gather => match if short_program.is_some() {
                stats().short_snap_draws += 1;
                short_program
            } else if read {
                self.programs.read_snap_program(tested, read_variant, centre_twins)
            } else {
                self.programs.snap_program(fragment)
            } {
                Some((program, parameter)) => {
                    fragment = program;
                    stats().texel_snap_draws += 1;
                    // Safe: a texture description of ours.
                    let size = unsafe { [gxm::sceGxmTextureGetWidth(&texture.gxm).max(1) as f32, gxm::sceGxmTextureGetHeight(&texture.gxm).max(1) as f32] };
                    snap_first = Some((parameter, snap_uniform(size, grid.offset(0))));
                    Some((grid, parameter, size))
                }
                None => {
                    stats().texel_snap_missed += 1;
                    None
                }
            },
            Some(_) => {
                stats().texel_snap_missed += 1;
                None
            }
            None => None,
        };
        // Its twin with the centre texels, the same uniforms (`magnified`:
        // never with a twin of the kinds above, whose draws the rule leaves out).
        let plain_fragment = fragment;
        // Or the GE's bilinear filter (`ge_filtered`), whose draws those kinds
        // leave out too.
        if !fragment.is_null() {
            fragment = self.sampled_fragment(fragment, magnified);
        }
        // (Setting the uniforms takes it: kept for the near plane's pieces.)
        let slope_uniform = self.slope_uniform;
        let read_stencil = if read { stencil_state } else { None };
        // Sampled at the PSP pixel's centre: the corners on the PSP's whole
        // pixels and the GE's planes (core `texel_grid::placed_corners`),
        // drawn as screen-space vertices of ours whatever the draw's own are.
        // Layers at several depths take theirs from the viewport here too
        // (`draw_layers`): placed or not, the draw ties with others at them.
        // Where they can't be told apart it keeps its own vertices, and with
        // them the depths the raw program gives its neighbours.
        let mut depth_runs = [(0u32, 0u16); nativeres_core::plane_depth::MOST_RUNS];
        let depth_runs = match &snap {
            Some(_) if self.layered => {
                // Safe: `indices` holds `index_count` indices (draw_indices).
                let runs = unsafe { self.layer_runs(frame, draw, self.index_primitive, indices, index_count, &mut depth_runs) };
                runs.map_or(&[][..], |(.., count)| &depth_runs[..count])
            }
            _ => &[],
        };
        let placed = match &snap {
            _ if self.layered && depth_runs.is_empty() => None,
            Some((grid, ..)) if grid.is_centre() => match &tiles {
                Some(tiles) => Some(tiles.centre),
                None => self.placed_vertices(frame, draw, grid, ahead.entry()),
            },
            // (Without our programs, or cut at the near plane: its own.)
            _ if fragment.is_null() || near.is_some() || self.index_primitive != gxm::PRIMITIVE_TRIANGLES => None,
            _ => turns.as_ref().and_then(|grid| self.placed_vertices(frame, draw, grid, ahead.entry())),
        };
        if let Some((_, list, count)) = placed {
            (indices, index_count) = (list, count);
        }
        // Vertices in model space: the 3D program transforms them (raw
        // draws: their own blocks, `raw_transform_of` below).
        let transform = if placed.is_none() && draw.transform != 0 && draw.flags & draw_flags::RAW_VERTICES == 0 {
            if fragment.is_null() || self.programs.textured.vertex_3d.is_null() || draw.transform > frame.transform_count {
                return; // can't happen: the capture only makes these once the program exists
            }
            match frame.transforms.get(draw.transform as usize - 1) {
                Some(transform) => Some(transform),
                None => return,
            }
        } else {
            None
        };
        // GE_FILTER programs filter themselves from point samples; the
        // TEXEL_SNAP twins from the four texels of the texture unit's
        // footprint (`snap_gather`).
        let snap_linear = snap.is_some() && SNAP_GATHER.load(Ordering::Relaxed) != 0;
        let linear = snap_linear || ((draw.flags & draw_flags::LINEAR_FILTER != 0 || smooth_textures()) && ge_size.is_none());
        let out: *const c_void;
        let mut sprites = false;
        // What the GPU may read stream 0 from: the
        // mapped region, and bytes per index step / for the last vertex.
        let mut check_region: *const u8 = null();
        let mut check_region_bytes = 0u32;
        let mut check_stride = 0u32;
        let mut check_tail = 0u32;
        let checks = DRAW_CHECKS.load(Ordering::Relaxed) != 0;
        let mut sprite_stride = 0u32;
        if placed.is_none() && !fragment.is_null() && draw.flags & draw_flags::RAW_VERTICES != 0 {
            // Raw PSP vertices in the raw arena or PSP RAM: drawn from there as they are.
            sprites = draw.flags & draw_flags::RAW_SPRITES != 0;
            let colors = match draw.raw_colors {
                0 => None,
                n if n <= frame.raw_colors_count => frame.raw_colors.get(n as usize - 1),
                _ => None,
            };
            let mut raw_program = None;
            // The smallest raw program that takes the draw's weights and lights.
            let set = if sprites {
                if read && matches!(read_variant, ReadVariant::Fast { way: ReadWay::SpriteAdd, .. }) { RawSetChoice::FactorSprites } else { RawSetChoice::Sprites }
            } else {
                let (variant, color, program) = self.raw_program(frame, draw, colors);
                raw_program = Some(program);
                match variant {
                    RawVariant::Plain | RawVariant::Plain4 | RawVariant::NormalTexgen => stats().plain_draws += 1,
                    RawVariant::Lit1 | RawVariant::Lit4 => stats().lit_variant_draws += 1,
                    RawVariant::Lit1Flat | RawVariant::Lit4Flat => {
                        stats().lit_variant_draws += 1;
                        stats().flat_light_draws += 1;
                    }
                    RawVariant::Lit1Point | RawVariant::Lit4Point => {
                        stats().lit_variant_draws += 1;
                        stats().point_light_draws += 1;
                    }
                    RawVariant::Full => {}
                }
                RawSetChoice::Raw(variant, color)
            };
            let program = match set {
                RawSetChoice::Sprites => self.programs.sprites.program_for(draw.vertex_format),
                RawSetChoice::FactorSprites => self.programs.factor_sprites.program_for(draw.vertex_format),
                RawSetChoice::Raw(..) => raw_program.unwrap_or(null_mut()),
            };
            let in_psp_ram = draw.flags & draw_flags::RAW_PSP_RAM != 0;
            let (Some(blocks), Some(colors)) = (frame.raw_transform_of(draw), colors) else {
                return; // can't happen: raw draws only come with the arena, the program, their blocks and colour rules
            };
            if program.is_null() {
                // Every program place taken by other formats (or no shaders):
                // the draw is missing from the picture. Counted (render statistics).
                stats().raw_no_program += 1;
                return;
            }
            let (raw_vertices, raw_vertices_len) = raw_vertices_of(frame);
            if !in_psp_ram && (raw_vertices.is_null() || draw.first_vertex >= raw_vertices_len) {
                return; // can't happen (as above)
            }
            if in_psp_ram {
                // Zero copy: the game's own vertices in PSP RAM, or the
                // plugin's VRAM copy (`raw_arena::VRAM_DIRECT`).
                let Some((place, region, region_bytes)) = arenas::psp_ram_for_gpu(draw.first_vertex) else {
                    return; // can't happen: only recorded with zero copy on, after the mapping
                };
                out = place as *const c_void;
                check_region = region as *const u8;
                check_region_bytes = region_bytes;
            } else {
                // Safe: inside the raw arena (checked against its length).
                out = unsafe { raw_vertices.add(draw.first_vertex as usize) } as *const c_void;
                check_region = RAW_ARENA.load(Ordering::Relaxed);
                check_region_bytes = RAW_ARENA_BYTES.load(Ordering::Relaxed);
            }
            // The format's stride only where needed (layout() is not free).
            let stride = if sprites || checks { VertexFormat(draw.vertex_format).layout().size } else { 0 };
            if sprites {
                sprite_stride = stride;
            }
            if checks {
                // Sprites: streams 0 and 1 step two strides per corner
                // index; stream 1 starts one stride later.
                check_stride = if sprites { 2 * stride } else { stride };
                check_tail = check_stride;
            }
            stats().convert_us += draw_clock().wrapping_sub(convert_start);
            if !skip(2) {
                self.use_raw_transform(frame, draw, set, program, blocks, colors, uv_scale, fragment);
                if read {
                    if snap_first.is_some() {
                        self.slope_uniform = snap_first;
                    }
                    self.read_fragment_uniforms(frame, draw, read_variant, tested, Some((read_fog, read_alpha_range)), read_stencil);
                } else {
                    if snap_first.is_some() {
                        self.slope_uniform = snap_first;
                    }
                    self.textured_fragment_uniforms(tested, flat, const_tint, fog_and_scale(draw), alpha_range, draw.blend, stencil_value, ge_size);
                }
                let kept_kind = !by_vertices && !sprites && const_tint.is_none() && !slope_levels && ge_size.is_none();
                if let Some((mut hash, mut words)) = kind.filter(|_| kept_kind) {
                    let uniforms = if !read {
                        Some(KindUniforms::Textured { tested, flat, alpha_range, stencil_value })
                    } else {
                        let in_use = FRAGMENT_IN_USE.load(Ordering::Relaxed);
                        let kept = self.state.read_uniforms.as_ref().filter(|kept| kept.reserve == in_use && !kept.buffer.is_null());
                        kept.map(|kept| KindUniforms::Kept { reserve: kept.reserve, buffer: kept.buffer })
                    };
                    if let Some(uniforms) = uniforms {
                        // Safe: display thread only.
                        let kinds = unsafe { KINDS.get() };
                        let straight = self.goes_straight(frame, draw);
                        if let Some(proven) = fog_answer.filter(|_| fog_asked_first) {
                            kinds.keep(hash, words, DrawKind { straight, ..NO_KIND });
                            words[7] |= fog_answer_bits(proven);
                            hash = nativeres_core::kept::hash(words);
                        }
                        let dither = read && matches!(read_variant, ReadVariant::Fast { dither: true, .. });
                        kinds.keep(hash, words, DrawKind { set, program, fragment: plain_fragment, linear, dither, generic: read && read_variant == ReadVariant::Generic, straight, uniforms });
                    }
                }
            }
        } else if !fragment.is_null() {
            if let Some((vertices, _, count)) = placed {
                stats().pixel_edge_draws += 1;
                out = vertices as *const c_void;
                check_region = out as *const u8;
                check_region_bytes = count * core::mem::size_of::<FrameVertex>() as u32;
                check_stride = core::mem::size_of::<FrameVertex>() as u32;
                check_tail = check_stride;
            } else if draw.flags & draw_flags::CACHED_VERTICES != 0 {
                // In the vertex cache (GPU memory): drawn from there, no copy.
                // (Its program has no offset for texture coordinates.)
                stats().uv_shift_missed += (self.uv_shift != [0.0; 2]) as u32;
                let (vertex_cache, _) = vertex_cache_of(frame);
                if transform.is_none() || vertex_cache.is_null() {
                    return; // can't happen: cached draws always have both
                }
                // Its indices count from its window of the cache.
                // Safe: the capture placed the draw inside the cache.
                out = unsafe { vertex_cache.add(draw.first_vertex as usize) } as *const c_void;
                check_region = VERTEX_ARENA.load(Ordering::Relaxed) as *const u8;
                check_region_bytes =
                    VERTEX_ARENA_VERTICES.load(Ordering::Relaxed) * core::mem::size_of::<FrameVertex>() as u32;
                check_stride = core::mem::size_of::<FrameVertex>() as u32;
                check_tail = check_stride;
            } else {
                step(steps::VERTICES, 0);
                // The 3D program scales texture coordinates itself (uUvScale).
                // (Screen-space corners only: the 3D program places its own.)
                let positions = transform.is_none().then_some((ge_centre, self.positions));
                // Safe: in the frame pool since its first time, for as many vertices.
                let made = made.filter(|made| (made.uv_scale, made.uv_shift, made.positions) == (uv_scale, self.uv_shift, self.positions));
                let made = made.map(|made| unsafe { core::slice::from_raw_parts_mut(made.vertices, draw.vertex_count as usize) });
                let first_time = made.is_none();
                let keep_inside = smooth_textures() && draw.flags & draw_flags::RECTANGLES != 0;
                let mut used = None;
                // Triangles sampling black texels only (frame_loop.rs
                // `black_outside`; screen-space vertices of its own), read
                // from the frame's vertices, before they are copied: only
                // the corners of the others are.
                if let Some(black) = black.filter(|_| transform.is_none()) {
                    let first = draw.first_vertex as usize;
                    if let Some(vertex_source) = frame.vertices.get(first..first + draw.vertex_count as usize) {
                        let in_tiles = BLACK_TILES.load(Ordering::Relaxed) && self.whole_target_open();
                        (indices, index_count, black_tiles) = cull_black_triangles(draw, vertex_source, source, indices, index_count, &black, in_tiles);
                        if !keep_inside && CORNER_RUNS.load(Ordering::Relaxed) & 2 != 0 {
                            // Safe: that many indices.
                            used = Some(unsafe { core::slice::from_raw_parts(indices, index_count as usize) });
                        }
                    }
                }
                let Some(vertices) =
                    made.or_else(|| Self::textured_vertices(frame, draw, if transform.is_some() { [1.0, 1.0] } else { uv_scale }, self.uv_shift, positions, used))
                else {
                    return; // the frame pool is full
                };
                if keep_inside {
                    keep_filter_inside_sprites(vertices, &texture.gxm);
                } else if first_time && transform.is_none() && grid.is_none() && near.is_none() {
                    self.made_shades.keep(draw, MadeShade {
                        vertices: vertices.as_mut_ptr(),
                        indices,
                        index_count,
                        primitive: self.index_primitive,
                        tiles: black_tiles,
                        // Safe: that many indices. (One triangle without an area: `cull_black_triangles`.)
                        nothing: index_count == 3 && unsafe { *indices == *indices.add(1) },
                        uv_scale,
                        uv_shift: self.uv_shift,
                        positions: self.positions,
                    });
                }
                out = vertices.as_ptr() as *const c_void;
                check_region = out as *const u8;
                check_region_bytes = draw.vertex_count * core::mem::size_of::<FrameVertex>() as u32;
                check_stride = core::mem::size_of::<FrameVertex>() as u32;
                check_tail = check_stride;
            }
            stats().convert_us += draw_clock().wrapping_sub(convert_start);
            step(steps::PROGRAMS, 0);
            self.use_draw_viewport();
            if !skip(2) {
                match transform {
                    Some(transform) => self.use_transform(frame, transform, uv_scale, fragment),
                    None => {
                        let (vertex, wvp) = (self.programs.textured.vertex, self.programs.textured.wvp);
                        let matrix = self.native_matrix();
                        self.use_programs(vertex, wvp, matrix, fragment);
                    }
                }
                if read {
                    if snap_first.is_some() {
                        self.slope_uniform = snap_first;
                    }
                    self.read_fragment_uniforms(frame, draw, read_variant, tested, Some((read_fog, read_alpha_range)), read_stencil);
                } else {
                    if snap_first.is_some() {
                        self.slope_uniform = snap_first;
                    }
                    self.textured_fragment_uniforms(tested, flat, const_tint, fog_and_scale(draw), alpha_range, draw.blend, stencil_value, ge_size);
                }
            }
        } else {
            self.use_draw_viewport();
            out = self.use_basic_texture_tint(frame, draw, uv_scale);
            if out.is_null() {
                return; // the frame pool is full
            }
        }

        // Filter and wrap mode are per draw on the PSP, so set them on a copy.
        if !skip(4) {
            step(steps::TEXTURE, 0);
            self.use_draw_texture(draw, texture, palette, linear, slope_levels);
        }
        step(steps::ISSUE, 0);

        if checks && !check_region.is_null() && check_stride != 0 {
            // Safe: `indices` holds `index_count` indices (draw_indices).
            let list = unsafe { core::slice::from_raw_parts(indices, index_count as usize) };
            let highest = list.iter().copied().max().unwrap_or(0) as u64;
            let start = out as usize as i64 - check_region as usize as i64;
            let reach = highest * check_stride as u64 + check_tail as u64;
            let outside = start < 0
                || start as u64 > check_region_bytes as u64
                || reach > check_region_bytes as u64 - start as u64
                || (sprites && highest >= SPRITE_CORNERS as u64);
            if outside {
                DRAW_CHECK_FAILURES.fetch_add(1, Ordering::Relaxed);
                render_log::line(format_args!(
                    "drawcheck: frame {} draw flags {:08x} format {:08x} first {:08x} highest index {} x {} (+{}) from {:+} in a {}-byte region: skipped\n",
                    frame.frame_number,
                    draw.flags,
                    draw.vertex_format,
                    draw.first_vertex,
                    highest,
                    check_stride,
                    check_tail,
                    start,
                    check_region_bytes
                ));
                return;
            }
        }
        if skip(1) {
            return;
        }
        // Safe: the streams and indices checked or built above, for the
        // programs set above.
        unsafe {
            gxm::sceGxmSetVertexStream(context(), 0, out);
            if sprites {
                // B one stride after A; the corner numbers (SpriteSet::program_for).
                gxm::sceGxmSetVertexStream(context(), 1, (out as *const u8).add(sprite_stride as usize) as *const c_void);
                gxm::sceGxmSetVertexStream(context(), 2, self.programs.sprites.corners as *const c_void);
            }
            let primitive = self.index_primitive;
            if let Some((grid, parameter, size)) = snap {
                // A draw per run of triangles with the same offset, in order
                // (blending keeps its order); each after the first with its
                // own uniforms (the first run's are set above). (At the
                // centre: one run, of the corners given.)
                let triangles = if grid.is_centre() { index_count as usize / 3 } else { grid.triangles };
                let mut first = 0;
                while first < triangles {
                    let offset = grid.offset(first);
                    let mut end = first + 1;
                    while end < triangles && grid.offset(end) == offset && depth_runs.iter().all(|run| run.0 as usize != end) {
                        end += 1;
                    }
                    if let Some(&(_, depth)) = depth_runs.iter().rfind(|run| run.0 as usize <= first) {
                        self.take_layer_depth(frame, draw, depth, placed.is_some());
                    }
                    if first != 0 {
                        self.slope_uniform = Some((parameter, snap_uniform(size, offset)));
                        if read {
                            self.read_fragment_uniforms(frame, draw, read_variant, tested, Some((read_fog, read_alpha_range)), read_stencil);
                        } else {
                            self.textured_fragment_uniforms(tested, flat, const_tint, fog_and_scale(draw), alpha_range, draw.blend, stencil_value, ge_size);
                        }
                        stats().texel_snap_parts += 1;
                    }
                    let part = indices.add(3 * first);
                    note_draw_result(gxm::sceGxmDraw(context(), primitive, gxm::INDEX_FORMAT_U16, part as *const c_void, 3 * (end - first) as u32));
                    first = end;
                }
                if !depth_runs.is_empty() {
                    self.plane = None;
                    stats().plane_layer_draws += 1;
                }
                nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::Draw, indices as u32, index_count | primitive);
                if let Some(tiles) = tiles.filter(|_| grid.is_centre()) {
                    let draw = nativeres_core::texel_grid::line_tiles::untextured(draw);
                    let choice = wide_choice(frame, &draw, self.keep_target_alpha, self.exact_blends);
                    let (corners, list, count) = tiles.lines;
                    stats().line_tile_draws += 1;
                    self.draw_color_vertices(frame, &draw, choice, None, None, false, None, corners, list, count);
                }
                return;
            }
            if let Some(runs) = color_runs.filter(|_| const_tint.is_some()) {
                // A draw per run in order (the first one's uniforms are set above).
                let mut first = 0;
                for &(end, color) in runs.as_slice() {
                    if first != 0 {
                        let tint = nativeres_core::opaque_source::const_tint(color, fog_and_scale(draw)[3]);
                        self.textured_fragment_uniforms(tested, flat, Some(tint), fog_and_scale(draw), alpha_range, draw.blend, stencil_value, ge_size);
                    }
                    issue_draw(primitive, indices.add(first as usize), end - first, draw, out as *const c_void);
                    first = end;
                    stats().color_run_parts += 1;
                }
                stats().color_run_draws += 1;
                nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::Draw, indices as u32, index_count | primitive);
                return;
            }
            if near.is_none() && lit_tiles.is_none() && !sprites && self.draw_layers(frame, draw, primitive, indices, index_count, out as *const c_void) {
                return;
            }
            let in_tiles = match lit_tiles {
                Some(lit) if read && !tested && near.is_none() => self.draw_by_tile(&lit, draw, read_variant, primitive, indices, index_count),
                None if self.marked.is_some() && read && near.is_none() && black_tiles.is_none() && self.whole_target_open() => {
                    self.draw_in_marked(primitive, indices, index_count);
                    true
                }
                _ => match &black_tiles {
                    Some(tiles) if near.is_none() => {
                        self.draw_in_tiles(tiles, primitive, indices, index_count);
                        true
                    }
                    _ => false,
                },
            };
            if index_count != 0 && !in_tiles {
                issue_draw(primitive, indices, index_count, draw, out as *const c_void);
            }
            nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::Draw, indices as u32, index_count | primitive);
            if let Some(near) = near.filter(|near| near.corner_count != 0) {
                // The pieces: screen-space corners of ours, the same fragment program.
                // (Kept for other draws, which have their own `uv_shift`.)
                let corners = shifted_corners(near.corners, near.corner_count, self.uv_shift);
                self.use_draw_viewport();
                let (vertex, wvp) = (self.programs.textured.vertex, self.programs.textured.wvp);
                let matrix = self.native_matrix();
                self.use_programs(vertex, wvp, matrix, fragment);
                self.slope_uniform = slope_uniform;
                if read {
                    self.read_fragment_uniforms(frame, draw, read_variant, tested, Some((read_fog, read_alpha_range)), read_stencil);
                } else {
                    self.textured_fragment_uniforms(tested, flat, const_tint, fog_and_scale(draw), alpha_range, draw.blend, stencil_value, ge_size);
                }
                gxm::sceGxmSetVertexStream(context(), 0, corners as *const c_void);
                note_draw_result(gxm::sceGxmDraw(context(), gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, near.numbers as *const c_void, near.corner_count));
                return;
            }
            for _ in 0..DRAW_REPEAT.load(Ordering::Relaxed).clamp(0, 8) {
                gxm::sceGxmDraw(context(), primitive, gxm::INDEX_FORMAT_U16, indices as *const c_void, index_count);
            }
        }
    }

    /// Puts `texture` on unit 0 with `draw`'s filter (`linear`), wrap mode, mip
    /// levels (`slope_levels`: the program names the level) and `palette`.
    fn use_draw_texture(&mut self, draw: &Draw, texture: &TextureObject, palette: *const c_void, linear: bool, slope_levels: bool) {
        let mut gxm_texture = texture.gxm;
        const KEPT_FLAGS: u32 =
            draw_flags::CLAMP_U | draw_flags::CLAMP_V | draw_flags::MIPS | draw_flags::MIP_LINEAR | draw_flags::MIP_SLOPE | draw_flags::MIP_BIAS_MASK;
        let key = TextureKey { words: gxm_texture.control_words, palette: palette as usize, flags: draw.flags & KEPT_FLAGS, sampling: linear as u32 | (slope_levels as u32) << 1 };
        // Safe: display thread only.
        let kept = &mut unsafe { KEPT_TEXTURES.get() }[draw.texture as usize % TEXTURE_WORDS];
        if draw_memo(memos::TEXTURE) && kept.key.same(&key) {
            gxm_texture = kept.texture;
        } else {
            let filter = if linear { gxm::TEXTURE_FILTER_LINEAR } else { gxm::TEXTURE_FILTER_POINT };
            let address = |clamp: u32| if draw.flags & clamp != 0 { gxm::TEXTURE_ADDR_CLAMP } else { gxm::TEXTURE_ADDR_REPEAT };
            // Safe: our copy of the texture state.
            unsafe {
                gxm::sceGxmTextureSetMinFilter(&mut gxm_texture, filter);
                gxm::sceGxmTextureSetMagFilter(&mut gxm_texture, filter);
                gxm::sceGxmTextureSetUAddrMode(&mut gxm_texture, address(draw_flags::CLAMP_U));
                gxm::sceGxmTextureSetVAddrMode(&mut gxm_texture, address(draw_flags::CLAMP_V));
                // Mip levels (menu "NativeRes Distant Textures"): the GPU picks
                // the level; blended between two with the GE's "mip linear"
                // filters; the bias from the capture (lod bias field 31 + 8 x
                // levels, measured with `draw_mip_test`). Textures without
                // levels have a mip count of 0.
                if draw.flags & draw_flags::MIPS != 0 && gxm::sceGxmTextureGetMipmapCount(&gxm_texture) > 1 {
                    let mip_filter = if draw.flags & draw_flags::MIP_LINEAR != 0 {
                        gxm::TEXTURE_MIP_FILTER_ENABLED
                    } else {
                        gxm::TEXTURE_MIP_FILTER_DISABLED
                    };
                    gxm::sceGxmTextureSetMipFilter(&mut gxm_texture, mip_filter);
                    if draw.flags & draw_flags::MIP_SLOPE != 0 {
                        // Slope mode: the SLOPE_LOD program names the level
                        // (no bias: its bits hold the slope base); without
                        // one, level 0 only.
                        gxm::sceGxmTextureSetLodBias(&mut gxm_texture, 31);
                        if !slope_levels {
                            gxm::sceGxmTextureSetMipmapCount(&mut gxm_texture, 1);
                        }
                    } else {
                        let bias = 31 + ((draw.flags & draw_flags::MIP_BIAS_MASK) >> draw_flags::MIP_BIAS_SHIFT) as u8 as i8 as i32;
                        gxm::sceGxmTextureSetLodBias(&mut gxm_texture, bias.clamp(0, 63) as u32);
                    }
                }
                if !palette.is_null() {
                    gxm::sceGxmTextureSetPalette(&mut gxm_texture, palette);
                }
            }
            *kept = KeptTexture { key, texture: gxm_texture };
        }
        self.use_texture(&gxm_texture);
    }

    /// What decides how a raw draw on its own vertices is drawn, apart from its
    /// object, texture and triangles (`KINDS`): all that `draw_textured` asks
    /// from the alpha test to the fragment uniforms, where it asks no vertices.
    /// None: it asks more for this one (the texture's level), or something is
    /// measured.
    #[inline(always)]
    fn kind_of(&self, frame: &Frame, draw: &Draw, opaque_rows: u16, lowest_alpha: u8) -> Option<(u32, KindWords)> {
        // What only the indices, the culling and the texture's words depend on.
        const FREE: u32 = draw_flags::INDEX_RUNS
            | draw_flags::CULL
            | draw_flags::CULL_CCW
            | draw_flags::RAW_PSP_RAM
            | draw_flags::CLAMP_U
            | draw_flags::CLAMP_V
            | draw_flags::MIPS
            | draw_flags::MIP_LINEAR
            | draw_flags::MIP_BIAS_MASK;
        // Taken apart whole: a field added to `Draw` doesn't compile until it
        // has its place here, in the words below or among those that
        // `draw_known_kind` and `draw_straight` take from each draw anew. (A new
        // flag is part of the words unless it is put into `FREE`.)
        let Draw {
            flags,
            blend,
            tests,
            fog_color,
            vertex_format,
            raw_colors,
            // Whether it is the shown one.
            framebuffer,
            // What its lights ask of the program; the object itself anew
            // (`look`, `near_pieces`, `use_raw_transform`), as its bones.
            transform,
            bones: _,
            // Its opaque rows and lowest alpha; the texture itself anew
            // (`use_draw_texture`).
            texture: _,
            // Whether it clips inside a tile (`set_scissor`, before this).
            scissor_left: _,
            scissor_top: _,
            scissor_right: _,
            scissor_bottom: _,
            // Anew (`draw_indices`, `draw_known_kind`, `near_pieces`).
            first_vertex: _,
            vertex_count: _,
            first_index: _,
            index_count: _,
        } = *draw;
        // (Under a scissor inside a tile the vertex program is another one,
        // `raw_program`; the slot itself is bound for each draw.)
        let clips = self.state.clip_slot != Some(0);
        if !draw_memo(memos::KINDS)
            || flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_SPRITES | draw_flags::MIP_SLOPE) != draw_flags::RAW_VERTICES
            || (clips && !draw_memo(memos::MORE_KINDS))
            || REDRAW_SKIP.load(Ordering::Relaxed) & 2 != 0
            || (DRAW_CHECKS.load(Ordering::Relaxed) | DRAW_REPEAT.load(Ordering::Relaxed)) != 0
        {
            return None;
        }
        let light_set = frame.raw_transform(transform)?.light_set;
        let (lights, opaque_rows, lowest_alpha) = if draw_memo(memos::FEWER_KINDS) {
            // Safe: display thread only.
            let lights = unsafe { LIGHT_KINDS.get() }.of(light_set, || light_set_number(frame, light_set as u32));
            // (Of a raw draw only textures opaque in every row count,
            // `samples_opaque_rows`; the lowest alpha is an alpha test's.)
            let all_opaque = if opaque_rows == ALL_ROWS_OPAQUE { ALL_ROWS_OPAQUE } else { 0 };
            (lights as u32, all_opaque, if tests & test_flags::ALPHA_TEST != 0 { lowest_alpha } else { 0 })
        } else {
            (light_set as u32, opaque_rows, lowest_alpha)
        };
        let words = [
            flags & !FREE,
            blend,
            tests,
            if flags & draw_flags::FOG != 0 { fog_color } else { 0 },
            vertex_format,
            raw_colors,
            lights | (opaque_rows as u32) << 16,
            lowest_alpha as u32 | ((framebuffer == shown_framebuffer_of(frame)) as u32) << 8 | (clips as u32) << 13,
        ];
        Some((nativeres_core::kept::hash(words), words))
    }

    /// Whether a draw in the state of raw `draw` may be drawn by
    /// `draw_straight`: nothing between the draw loop and `draw_known_kind`
    /// that asks its state alone has anything to do for it.
    ///
    /// Asked once for a kind, so only of what the kind fixes, `kind_of`'s
    /// words, within one scene (`forget_state`):
    /// - flags but `FREE`: raw vertices, textured, blended, lit, fogged,
    ///   filtered, the target's format, its dither;
    /// - `blend` with its stencil state, `tests` (alpha, color, depth, logic
    ///   op), the fog's color, the vertex format, the color rules;
    /// - what its lights ask of the program, whether its texture is opaque
    ///   and its lowest alpha, whether it goes to the screen, whether its
    ///   scissor clips inside a tile.
    ///
    /// The settings too: a scene starts without kinds, so one changed while
    /// the game runs (2D Graphics, a filter, a debug switch) holds from the
    /// next scene on.
    ///
    /// Not fixed, and never to be asked here: the texture, the object, its
    /// bones, the vertices and indices, the scissor's place, culling, mip
    /// levels and clamping (`FREE`).
    ///
    /// A step added to the long way (frame_loop.rs `draw_asked`, `draw_state`,
    /// `draw_plane`, `draw_textured` up to its known kind) that does something
    /// for some raw draws needs its question here, if the words answer it, else
    /// in `draw_straight`. So far: no blend with the target's alpha (core
    /// `target_alpha`), no stencil test (the marks' passes), no triangles of
    /// alpha 0 to leave out (`cull_zero_alpha`), no filter of ours
    /// (`use_ge_grid`).
    fn goes_straight(&self, frame: &Frame, draw: &Draw) -> bool {
        let culled = || zero_alpha::keeps_target(frame, draw) || TESTED_TEXELS.load(Ordering::Relaxed) != 0 && zero_alpha::rejects_zero(draw);
        any_goes_straight()
            && !blend::reads_destination_alpha(draw.blend)
            && !frame.tests_stencil_in(draw)
            && !(ZERO_ALPHA.load(Ordering::Relaxed) != 0 && culled())
    }

    /// The whole way of raw `draw` from the draw loop to its sceGxmDraw,
    /// where an earlier draw of the scene in the same state took the long one
    /// (`draw_state`, `draw_plane`, `draw_textured`): most draws of a 3D
    /// scene. False, nothing drawn: this one has to take the long way.
    ///
    /// The long way asks each draw a dozen questions, nearly always for the same
    /// answer. Some ask only the state (`goes_straight`, kept with the kind);
    /// the texel grid, the one depth and the layers next to the camera ask how
    /// the object lies on the screen, and an object in perspective that
    /// doesn't face it has none of them (`is_off_grid`, core `plane_depth::is_several`,
    /// `near_cut::asks_facing`). What is left is asked here.
    /// `texture` and what follows it: as `draw_textured`'s, for a texture that isn't
    /// a target's, drawn at its own size.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn draw_straight(&mut self, frame: &Frame, draw: &Draw, source: DrawIndices, texture: &TextureObject, palette: *const c_void, opaque_rows: u16, lowest_alpha: u8) -> bool {
        step(steps::STATE, 0);
        let Some(look) = self.look(frame, draw) else { return false };
        if !nativeres_core::texel_grid::is_off_grid(draw, look) {
            return false;
        }
        self.set_scissor(draw); // (its clip slot is part of the kind)
        step(steps::KIND, 0);
        let Some((hash, mut words)) = self.kind_of(frame, draw, opaque_rows, lowest_alpha) else { return false };
        // Safe: display thread only.
        let kinds = unsafe { KINDS.get() };
        let Some(mut known) = kinds.find(hash, &words).copied().filter(|known| known.straight) else { return false };
        if matches!(known.uniforms, KindUniforms::AsksFog) {
            step(steps::FOG, 0);
            words[7] |= fog_answer_bits(fog_proven(frame, draw, source));
            let Some(answered) = kinds.find(nativeres_core::kept::hash(words), &words) else { return false };
            known = *answered;
        }
        // Triangles next to the camera: for positions with a range only (the
        // others are told apart by the format, or by facing the screen).
        let ahead = draw_ahead::of_draw(draw);
        if nativeres_core::near_cut::ranged_positions(VertexFormat(draw.vertex_format)) != 0 && !matches!(ahead, Ahead::Nothing) {
            step(steps::NEAR, 0);
            // (Kept for the long way: `NEAR_FOUND`.)
            if self.near_pieces(frame, draw, source, [1.0, 1.0], ahead.entry()).is_some() {
                return false;
            }
        }
        step(steps::STATE, 0);
        self.use_depth(&[], draw, None); // (corners are asked of CPU-made ones only)
        self.use_cull(draw);
        (self.plane, self.layered) = (None, false);
        nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::DepthState, draw as *const Draw as u32, 0);
        self.positions = nativeres_core::ge_math::draw_positions(true, false);
        (self.ge_filtered, self.uv_shift) = (false, [0.0; 2]);
        step(steps::INDICES, 0);
        if let Some((indices, index_count)) = self.draw_indices(frame, draw, source, true) {
            self.draw_known_kind(frame, draw, &known, texture, palette, indices, index_count, false);
        } // (else the frame pool is full)
        stats().straight_draws += 1;
        true
    }

    /// The rest of `draw_textured` for a draw of a `kind` seen before.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn draw_known_kind(&mut self, frame: &Frame, draw: &Draw, kind: &DrawKind, texture: &TextureObject, palette: *const c_void, indices: *const u16, index_count: u32, magnified: bool) {
        let (Some(blocks), Some(colors)) = (frame.raw_transform_of(draw), frame.raw_colors_of(draw)) else {
            return; // can't happen (as in `draw_textured`)
        };
        let vertices = if draw.flags & draw_flags::RAW_PSP_RAM != 0 {
            let Some((place, ..)) = arenas::psp_ram_for_gpu(draw.first_vertex) else { return };
            place as *const c_void
        } else {
            let (raw_vertices, length) = raw_vertices_of(frame);
            if raw_vertices.is_null() || draw.first_vertex >= length {
                return;
            }
            // Safe: inside the raw arena.
            unsafe { raw_vertices.add(draw.first_vertex as usize) as *const c_void }
        };
        let fragment = self.sampled_fragment(kind.fragment as *mut gxm::FragmentProgram, magnified);
        self.use_raw_transform(frame, draw, kind.set, kind.program, blocks, colors, [1.0, 1.0], fragment);
        if kind.dither {
            self.use_dither_texture(frame.dither_matrix_of(draw));
        }
        match kind.uniforms {
            KindUniforms::AsksFog => {} // can't happen (`draw_textured` asks it first)
            KindUniforms::Kept { reserve, buffer } => {
                if FRAGMENT_IN_USE.load(Ordering::Relaxed) != reserve {
                    // Safe: in the frame pool, filled for this program.
                    unsafe { gxm::sceGxmSetFragmentDefaultUniformBuffer(context(), buffer) };
                    FRAGMENT_IN_USE.store(reserve, Ordering::Relaxed);
                }
                self.state.tint = None; // the cached default buffer is no longer the one in use
            }
            KindUniforms::Textured { tested, flat, alpha_range, stencil_value } => {
                self.textured_fragment_uniforms(tested, flat, None, fog_and_scale(draw), alpha_range, draw.blend, stencil_value, None);
            }
        }
        if !skip(4) {
            step(steps::TEXTURE, 0);
            self.use_draw_texture(draw, texture, palette, kind.linear, false);
        }
        step(steps::ISSUE, 0);
        stats().generic_draws += kind.generic as u32;
        stats().kind_draws += 1;
        if skip(1) {
            return;
        }
        let primitive = self.index_primitive;
        // Safe: the vertices and indices the draw was recorded with, for the
        // programs set above.
        unsafe {
            gxm::sceGxmSetVertexStream(context(), 0, vertices);
            if self.draw_layers(frame, draw, primitive, indices, index_count, vertices) {
                return;
            }
            if index_count != 0 {
                issue_draw(primitive, indices, index_count, draw, vertices);
            }
        }
        nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::Draw, indices as u32, index_count | primitive);
    }

    /// Raw layers facing the screen at several depths, each triangle at one
    /// (`layered`): a draw per run of one depth, each with its depth from the
    /// viewport (core `plane_depth::layers`). Every way of drawing a raw
    /// draw's own vertices asks here first, also that of a draw in the state
    /// of an earlier one: Phantasy Star Portable's dialog box, split in two
    /// where the raw vertices' ring starts a window, kept its float depths in
    /// its second half, and the text over it was gone for that frame. False,
    /// nothing drawn: not such a draw.
    ///
    /// # Safety
    /// As the sceGxmDraw it stands for: inside the scene, the draw's programs
    /// and vertex stream (`out`) set, `index_count` indices at `indices`.
    #[inline(always)]
    unsafe fn draw_layers(&mut self, frame: &Frame, draw: &Draw, primitive: u32, indices: *const u16, index_count: u32, out: *const c_void) -> bool {
        self.layered
            && index_count != 0
            && draw.flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM) == draw_flags::RAW_VERTICES
            && self.draw_layer_runs(frame, draw, primitive, indices, index_count, out)
    }

    /// `draw_layers` for a `layered` draw.
    ///
    /// # Safety
    /// As `draw_layers`.
    #[inline(never)]
    unsafe fn draw_layer_runs(&mut self, frame: &Frame, draw: &Draw, primitive: u32, indices: *const u16, index_count: u32, out: *const c_void) -> bool {
        let mut runs = [(0u32, 0u16); nativeres_core::plane_depth::MOST_RUNS];
        let Some((list, list_count, count)) = self.layer_runs(frame, draw, primitive, indices, index_count, &mut runs) else {
            return false;
        };
        for (k, &(first, depth)) in runs[..count].iter().enumerate() {
            let end = if k + 1 < count { runs[k + 1].0 } else { list_count / 3 };
            self.take_layer_depth(frame, draw, depth, false);
            issue_draw(gxm::PRIMITIVE_TRIANGLES, list.add(3 * first as usize), 3 * (end - first), draw, out);
        }
        self.plane = None;
        stats().plane_layer_draws += 1;
        nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::Draw, indices as u32, index_count | primitive);
        true
    }

    /// The viewport for a run of layered `draw`'s triangles at floored `depth`:
    /// from its own raw vertices, or from corners of ours (`placed`).
    fn take_layer_depth(&mut self, frame: &Frame, draw: &Draw, depth: u16, placed: bool) {
        self.plane = Some(depth);
        match frame.raw_transform_of(draw) {
            Some((_, camera)) if !placed => self.use_raw_viewport(camera, self.state.raw_spread),
            _ => self.use_draw_viewport(),
        }
    }

    /// The runs of `layered` draw's triangles at one floored depth (core
    /// `plane_depth::layers`) into `runs`: the triangle list they count in, how
    /// many indices it has, how many runs. None: no such layers.
    ///
    /// # Safety
    /// `index_count` indices at `indices`.
    #[inline(never)]
    unsafe fn layer_runs(
        &self,
        frame: &Frame,
        draw: &Draw,
        primitive: u32,
        indices: *const u16,
        index_count: u32,
        runs: &mut [(u32, u16); nativeres_core::plane_depth::MOST_RUNS],
    ) -> Option<(*const u16, u32, usize)> {
        let given = core::slice::from_raw_parts(indices, index_count as usize);
        // (A strip, the raw draws' stitched strips: as its triangle list.)
        let (list, list_count) = match primitive {
            gxm::PRIMITIVE_TRIANGLES => (indices, index_count),
            gxm::PRIMITIVE_TRIANGLE_STRIP if nativeres_core::frame::strip_list_triangles(given) as usize <= nativeres_core::plane_depth::MOST_TRIANGLES => {
                let corners = 3 * nativeres_core::frame::strip_list_triangles(given);
                let place = frame_pool_alloc(2 * corners.max(1), 16) as *mut u16;
                if place.is_null() {
                    return None;
                }
                let written = nativeres_core::frame::write_strip_list(given, core::slice::from_raw_parts_mut(place, corners as usize));
                (place as *const u16, written as u32)
            }
            _ => return None,
        };
        let (base, end) = raw_window(frame, draw)?;
        let bytes = core::slice::from_raw_parts(base as *const u8, end - base);
        let count = nativeres_core::plane_depth::layers(frame, draw, bytes, core::slice::from_raw_parts(list, list_count as usize), runs);
        (count != 0).then_some((list, list_count, count))
    }

    /// True if the scissor set leaves all of the screen's 2x target open.
    fn whole_target_open(&self) -> bool {
        self.state.clip_slot == Some(0) && self.state.scissor == Some([0, 0, TARGET_WIDTH - 1, TARGET_HEIGHT - 1])
    }

    /// A draw onto the screen in `tiles` only: its `count` indices once per
    /// rectangle of them, under GXM's region clip. No tile is drawn twice, and
    /// the triangles are the draw's own in each, so every fragment is the
    /// one the whole draw has there.
    ///
    /// # Safety
    /// As the sceGxmDraw it stands for: inside the scene, the draw's programs,
    /// state and vertex streams set, `count` indices at `indices`.
    unsafe fn draw_in_tiles(&mut self, tiles: &Tiles, primitive: u32, indices: *const u16, count: u32) {
        const TILE: u32 = nativeres_core::scissor::TILE;
        for rect in tiles.rects() {
            let (left, top) = (rect.x as u32 * TILE, rect.y as u32 * TILE);
            let (right, bottom) = (left + rect.width as u32 * TILE - 1, top + rect.height as u32 * TILE - 1);
            gxm::sceGxmSetRegionClip(context(), gxm::REGION_CLIP_OUTSIDE, left, top, right, bottom);
            note_draw_result(gxm::sceGxmDraw(context(), primitive, gxm::INDEX_FORMAT_U16, indices as *const c_void, count));
        }
        self.state.scissor = None; // the next draw sets its own
    }

    /// The pass in `marked` (its state set), in its tiles; those old marks can
    /// be in under the visibility test (marks.rs). Takes `marked`: drawn.
    ///
    /// # Safety
    /// As `draw_in_tiles`.
    #[inline(never)]
    unsafe fn draw_in_marked(&mut self, primitive: u32, indices: *const u16, count: u32) {
        let Some(pass) = self.marked.take() else {
            return;
        };
        self.draw_in_tiles(&pass.fresh, primitive, indices, count);
        match pass.counter {
            Some(first) => {
                for (counter, part) in (first..).zip(&nativeres_core::marked_tiles::parts(&pass.covered)) {
                    if *part != Tiles::NONE {
                        self.draw_counted(part, Some(counter), primitive, indices, count);
                    }
                }
                self.draw_in_tiles(&pass.old.without(&pass.covered), primitive, indices, count);
            }
            None => self.draw_in_tiles(&pass.old, primitive, indices, count),
        }
        if pass.check.is_some() {
            let mut either = pass.fresh;
            either.add(&pass.old);
            self.draw_counted(&either.others(), pass.check, primitive, indices, count);
        }
    }

    /// `draw_in_tiles`, the fragments that pass counted in visibility counter
    /// `counter` (None: not counted).
    ///
    /// # Safety
    /// As `draw_in_tiles`.
    unsafe fn draw_counted(&mut self, tiles: &Tiles, counter: Option<u32>, primitive: u32, indices: *const u16, count: u32) {
        if let Some(counter) = counter {
            gxm::sceGxmSetFrontVisibilityTestIndex(context(), counter);
            gxm::sceGxmSetFrontVisibilityTestOp(context(), gxm::VISIBILITY_TEST_INCREMENT);
            gxm::sceGxmSetFrontVisibilityTestEnable(context(), gxm::VISIBILITY_TEST_ENABLED);
        }
        self.draw_in_tiles(tiles, primitive, indices, count);
        if counter.is_some() {
            gxm::sceGxmSetFrontVisibilityTestEnable(context(), gxm::VISIBILITY_TEST_DISABLED);
        }
    }

    /// The add of a glow buffer (its state set) over the screen: where the
    /// buffer may hold light (`lit`) as it is. Elsewhere it adds black (core
    /// `lit_tiles`): nothing, and nothing is drawn there, or with dithering
    /// the target dithered and cut again, by the short program that does just
    /// that. False, nothing drawn: not an add into a 565 target over the whole
    /// screen, hardly anything black, or undithered and writing depth.
    ///
    /// # Safety
    /// As the sceGxmDraw it stands for: inside the scene, the draw's vertex
    /// streams set, `count` indices at `indices`.
    #[inline(never)]
    unsafe fn draw_by_tile(&mut self, lit: &Tiles, draw: &Draw, variant: ReadVariant, primitive: u32, indices: *const u16, count: u32) -> bool {
        let ReadVariant::Fast { way: ReadWay::Add, dither: dithered, green6: true, wide: false, .. } = variant else {
            return false;
        };
        let writes_depth = draw.tests & test_flags::DEPTH_TEST != 0 && draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0;
        let dark = lit.others();
        if (!dithered && writes_depth) || !self.whole_target_open() || dark.count() < (COLUMNS * ROWS / 4) as u32 {
            return false;
        }
        let dither = ReadVariant::Fast { way: ReadWay::Invisible, keep_alpha: false, dither: true, green6: true, fogless: false, wide: false, stencil_test: false };
        let on_dark = if dithered {
            let Some(program) = self.programs.read_program(false, false, dither) else {
                return false;
            };
            Some((dark, program.program as *const c_void))
        } else {
            None
        };
        for (tiles, program) in [(*lit, self.state.fragment_program)].into_iter().chain(on_dark) {
            self.use_programs(self.state.vertex_program, null(), null(), program);
            self.draw_in_tiles(&tiles, primitive, indices, count);
        }
        stats().glow_tile_draws += 1;
        stats().glow_tiles += lit.count();
        true
    }

    /// An untextured draw: the basic colour program, per-vertex colour; only
    /// in the tiles `part` names (core `stencil_tiles`; None: everywhere).
    fn draw_colored(&mut self, frame: &Frame, draw: &Draw, source: DrawIndices, part: Option<Part>) {
        let fade_tiles = self.lit_tiles.take();
        let centre = nativeres_core::texel_grid::viewport_centre(frame, draw);
        self.positions = nativeres_core::ge_math::draw_positions(centre.is_some(), false);
        if part == Some(Part::default()) {
            return; // seen nowhere
        }
        // The basic program has no clip distances: under a scissor the
        // region clip can't give exactly, it may draw past it (counted).
        if self.state.clip_slot.is_some_and(|slot| slot != 0) {
            stats().scissor_clip_missed += 1;
        }
        let convert_start = draw_clock();
        let indices = self.draw_indices(frame, draw, source, false);
        if skip(8) {
            return;
        }
        let first = draw.first_vertex as usize;
        let Some(vertices) = first.checked_add(draw.vertex_count as usize).and_then(|end| frame.vertices.get(first..end)) else {
            return;
        };
        // An alpha test that fails every alpha between the vertices' lowest
        // and highest: the GE writes nothing (core `alpha_test_rejects_all`).
        // Our untextured programs have no alpha test; dithered into a 16-bit
        // target, alpha 0 under a normal blend still moves the pixels.
        if draw.tests & test_flags::ALPHA_TEST != 0 && REJECTED_COLORS.load(Ordering::Relaxed) != 0 {
            let (lowest, highest) = vertices.iter().fold((255u8, 0u8), |(low, high), vertex| {
                let alpha = (vertex.color >> 24) as u8;
                (low.min(alpha), high.max(alpha))
            });
            if lowest <= highest && zero_alpha::alpha_test_rejects_all(draw.tests, lowest, highest) {
                stats().rejected_color_draws += 1;
                return;
            }
        }
        let out = frame_pool_alloc(draw.vertex_count * core::mem::size_of::<basic_programs::ColorVertex>() as u32, 16)
            as *mut basic_programs::ColorVertex;
        let Some((indices, index_count)) = indices else {
            return;
        };
        if out.is_null() {
            return;
        }
        let mut choice = read_choice(frame, draw, self.keep_target_alpha);
        // An 8-bit target: blended as the GE does (`BLEND_8888`).
        if choice.is_none() {
            choice = wide_choice(frame, draw, self.keep_target_alpha, self.exact_blends);
        }
        // Triangles of one color, alphas 0 or 255 everywhere: less to do for
        // the same pixels (core `flat_color`).
        let mut runs = None;
        let mut plain = false;
        let flat_choice = choice.and_then(ReadVariant::for_flat_source);
        if (choice.is_none() || flat_choice.is_some())
            && part.is_none()
            && fade_tiles.is_none()
            && draw.flags & draw_flags::TARGET_FORMAT_MASK == 0
            && frame.stencil_state_of(draw).is_none()
        {
            let list = match source.stored {
                Some(stored) if draw.flags & draw_flags::INDEX_RUNS == 0 && !Frame::stored_strip(draw) && stored.len() == index_count as usize => stored,
                _ => &[],
            };
            match flat_color::plan(draw, vertices, list, flat_choice.is_some()) {
                flat_color::Plan::AsBefore => {}
                flat_color::Plan::Nothing => {
                    stats().clear_color_draws += 1;
                    return;
                }
                flat_color::Plan::NoRead { flat } => {
                    if choice.take().is_some() {
                        stats().unread_color_draws += 1;
                    }
                    plain = flat;
                }
                flat_color::Plan::Runs(found) => {
                    // Both programs, or neither is mixed in.
                    let made = [flat_choice, choice].map(|variant| variant.and_then(|variant| self.programs.read_program(false, false, variant)).map(|made| made.program));
                    if let [Some(flat), Some(_)] = made {
                        runs = Some((found, flat as *const c_void));
                    }
                }
            }
        }
        // Safe: the pool gave room for them.
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out, vertices.len()) };
        if CORNER_RUNS.load(Ordering::Relaxed) != 0 {
            let placing = Placing { centre, ways: self.positions, uv_scale: [1.0, 1.0], uv_shift: [0.0; 2] };
            // Safe: the same room as words (four a vertex, repr(C)).
            let words = unsafe { core::slice::from_raw_parts_mut(out as *mut [u32; 4], vertices.len()) };
            corner_run::place_colored(vertices, words, &placing, SCALE);
            stats().corners_placed += vertices.len() as u32;
        } else {
            for (out, vertex) in out_slice.iter_mut().zip(vertices) {
                let (x, y) = nativeres_core::ge_math::corner_position(vertex.x, vertex.y, centre, self.positions);
                *out = basic_programs::ColorVertex { x: x * SCALE, y: y * SCALE, z: gpu_depth(vertex.z), color: vertex.color };
            }
        }
        if let Some((runs, _)) = &runs {
            // The source's term in place of the color (neighbors mostly share it).
            let (mut start, mut color, mut term) = (0, 0, 0);
            for run in runs.as_slice() {
                let end = (run.vertex_end as usize).min(vertices.len());
                if run.flat {
                    for (out, vertex) in out_slice[start..end].iter_mut().zip(&vertices[start..end]) {
                        if vertex.color != color {
                            (color, term) = (vertex.color, flat_color::source_term(vertex.color));
                        }
                        out.color = term;
                    }
                }
                start = end;
            }
        }
        stats().convert_us += draw_clock().wrapping_sub(convert_start);
        // Alpha 0 at every vertex: a normal blend leaves the target as it
        // is (`ReadWay::Invisible`, MHF's full-screen fade quad).
        if INVISIBLE_SOURCES.load(Ordering::Relaxed) != 0 && vertices.iter().all(|vertex| vertex.color >> 24 == 0) {
            choice = choice.map(ReadVariant::for_invisible_source);
        }
        // White with low alphas at every vertex (`ReadWay::NormalWhite`,
        // MHF's quest haze), only with its program made (else the normal one).
        if WHITE_SOURCES.load(Ordering::Relaxed) != 0
            && matches!(choice, Some(ReadVariant::Fast { way: ReadWay::Normal, dither: true, green6: false, wide: false, .. }))
            && nativeres_core::frame::white_source(vertices)
        {
            let white = choice.map(ReadVariant::for_white_source);
            if white.is_some_and(|variant| self.programs.read_program(false, false, variant).is_some()) {
                choice = white;
                stats().white_draws += 1;
            }
        }
        self.draw_color_vertices(frame, draw, choice, fade_tiles, part, plain, runs, out, indices, index_count);
    }

    /// Untextured `draw`'s triangles: `index_count` `indices` of the corners
    /// `out`, both in the frame pool. `choice`: its frame-read program, if any;
    /// `part`: as `draw_colored`'s. `plain`: opaque, each triangle of one
    /// color (`Kind::ColorPlain`). `runs`: which triangles take the given
    /// program of one-color triangles (core `flat_color`), not `choice`'s.
    #[allow(clippy::too_many_arguments)]
    fn draw_color_vertices(
        &mut self,
        frame: &Frame,
        draw: &Draw,
        mut choice: Option<ReadVariant>,
        fade_tiles: Option<Tiles>,
        part: Option<Part>,
        plain: bool,
        runs: Option<(flat_color::Runs, *const c_void)>,
        out: *const basic_programs::ColorVertex,
        indices: *const u16,
        index_count: u32,
    ) {
        let (stencil_state, stencil_way) = self.stencil_way(frame, draw, false, false, &mut choice, true);
        let read_variant = choice.unwrap_or(ReadVariant::Generic);
        let read_program = choice.and_then(|variant| self.programs.read_program(false, false, variant).map(|program| program.program));
        let read = read_program.is_some();
        let alpha_out = if stencil_way == StencilWay::Zero { AlphaOut::Zero } else { AlphaOut::AsColor };
        let fragment = if let Some(program) = read_program {
            program
        } else {
            let handed_on = if plain { self.programs.blend_program_with(Kind::ColorPlain, draw.blend, self.keep_target_alpha, alpha_out) } else { null_mut() };
            if handed_on.is_null() {
                self.programs.blend_program_with(Kind::Color, draw.blend, self.keep_target_alpha, alpha_out)
            } else {
                stats().plain_color_draws += 1;
                handed_on
            }
        };
        self.use_draw_viewport();
        let Some(basic) = basic_programs::get() else {
            return;
        };
        if !skip(2) {
            let fragment = if fragment.is_null() { basic.color_fragment } else { fragment };
            self.use_programs(basic.color_vertex, basic.color_wvp, basic_programs::ORTHO.as_ptr(), fragment);
            if read {
                self.read_fragment_uniforms(frame, draw, read_variant, false, None, if read { stencil_state } else { None });
            }
        }
        if skip(1) {
            return;
        }
        // Safe: vertices and indices in the frame pool, the programs set.
        unsafe {
            gxm::sceGxmSetVertexStream(context(), 0, out as *const c_void);
            let in_tiles = match (part, fade_tiles) {
                (Some(part), _) => self.draw_part(&part, indices, index_count),
                (None, Some(lit)) if read => self.fade_by_tile(&lit, draw, read_variant, indices, index_count),
                _ => false,
            };
            if let Some((runs, flat_program)) = &runs {
                // A draw per run, in order.
                let any_color = self.state.fragment_program;
                let mut first = 0;
                for run in runs.as_slice() {
                    self.use_programs(self.state.vertex_program, null(), null(), if run.flat { *flat_program } else { any_color });
                    note_draw_result(gxm::sceGxmDraw(
                        context(),
                        gxm::PRIMITIVE_TRIANGLES,
                        gxm::INDEX_FORMAT_U16,
                        indices.add(first as usize) as *const c_void,
                        run.end - first,
                    ));
                    first = run.end;
                    stats().flat_source_parts += 1;
                }
                stats().flat_source_draws += 1;
                return;
            }
            if !in_tiles {
                note_draw_result(gxm::sceGxmDraw(context(), gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices as *const c_void, index_count));
            }
        }
    }

    /// An untextured draw into the screen (its state set) in `part`'s tiles:
    /// with the program set, and without the stencil test where it passes
    /// (core `stencil_tiles`). Always true: drawn.
    ///
    /// # Safety
    /// As the sceGxmDraw it stands for: inside the scene, the draw's vertex
    /// stream set, `count` indices at `indices`.
    unsafe fn draw_part(&mut self, part: &Part, indices: *const u16, count: u32) -> bool {
        const TILE: u32 = nativeres_core::scissor::TILE;
        // (There: `can_draw_part`.)
        let untested = self.programs.read_program(false, false, stencil_tiles::UNTESTED).map_or(null(), |program| program.program as *const c_void);
        for (tiles, program) in [(part.as_is, self.state.fragment_program), (part.untested, untested)] {
            for rect in tiles.rects() {
                self.use_programs(self.state.vertex_program, null(), null(), program);
                let (left, top) = (rect.x as u32 * TILE, rect.y as u32 * TILE);
                let (right, bottom) = (left + rect.width as u32 * TILE - 1, top + rect.height as u32 * TILE - 1);
                gxm::sceGxmSetRegionClip(context(), gxm::REGION_CLIP_OUTSIDE, left, top, right, bottom);
                note_draw_result(gxm::sceGxmDraw(context(), gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices as *const c_void, count));
            }
        }
        self.state.scissor = None; // the next draw sets its own
        if part.untested != Tiles::NONE {
            stats().stencil_tile_draws += 1;
            stats().stencil_tested_tiles += part.as_is.count();
            stats().stencil_free_tiles += part.untested.count();
        }
        true
    }

    /// The fade of a glow buffer (its state set, its target PSP pixels 1:1):
    /// drawn where the buffer may hold light (`lit`), as it leaves black
    /// black (core `lit_tiles`). False, nothing drawn: not a subtraction from
    /// the whole buffer, or one that writes depth.
    ///
    /// # Safety
    /// As the sceGxmDraw it stands for: inside the scene, the draw's vertex
    /// stream set, `count` indices at `indices`.
    unsafe fn fade_by_tile(&mut self, lit: &Tiles, draw: &Draw, variant: ReadVariant, indices: *const u16, count: u32) -> bool {
        const TILE: u32 = nativeres_core::lit_tiles::TILE as u32;
        let subtracts = matches!(variant, ReadVariant::Fast { way: ReadWay::Subtract, green6: true, .. });
        let writes_depth = draw.tests & test_flags::DEPTH_TEST != 0 && draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0;
        let whole = [draw.scissor_left, draw.scissor_top, draw.scissor_right, draw.scissor_bottom] == [0, 0, 479, 271];
        if !subtracts || writes_depth || !whole || *lit == Tiles::ALL {
            return false;
        }
        for rect in lit.blocks().rects() {
            let (left, top) = (rect.x as u32 * TILE, rect.y as u32 * TILE);
            let (right, bottom) = (left + rect.width as u32 * TILE - 1, top + rect.height as u32 * TILE - 1);
            gxm::sceGxmSetRegionClip(context(), gxm::REGION_CLIP_OUTSIDE, left, top, right, bottom);
            note_draw_result(gxm::sceGxmDraw(context(), gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices as *const c_void, count));
        }
        self.state.scissor = None; // the next draw sets its own
        stats().fade_tiles += lit.blocks().count();
        true
    }

    /// Draw `draw` for its depths alone (core `hidden_draws`
    /// depth-only: screen-space CPU vertices, no fragment it would
    /// discard): the basic colour program's vertices with the fragment
    /// program disabled, so depth test and writes as set (`draw_state`),
    /// no colour, no alpha, no frame read.
    fn draw_depth_only(&mut self, frame: &Frame, draw: &Draw, source: DrawIndices) {
        let indices = self.draw_indices(frame, draw, source, false);
        let first = draw.first_vertex as usize;
        let Some(vertices) = first.checked_add(draw.vertex_count as usize).and_then(|end| frame.vertices.get(first..end)) else {
            return;
        };
        let out = frame_pool_alloc(draw.vertex_count * core::mem::size_of::<basic_programs::ColorVertex>() as u32, 16)
            as *mut basic_programs::ColorVertex;
        let (Some((indices, index_count)), Some(basic)) = (indices, basic_programs::get()) else {
            return;
        };
        if out.is_null() {
            return;
        }
        // Safe: the pool gave room for them.
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out, vertices.len()) };
        // Where its colour draw puts them (`draw_textured`; a draw on the
        // texel grid takes its own corners there, not drawn depth-only).
        let centre = nativeres_core::texel_grid::viewport_centre(frame, draw);
        self.positions = nativeres_core::ge_math::draw_positions(centre.is_some(), false);
        for (out, vertex) in out_slice.iter_mut().zip(vertices) {
            let (x, y) = nativeres_core::ge_math::corner_position(vertex.x, vertex.y, centre, self.positions);
            *out = basic_programs::ColorVertex { x: x * SCALE, y: y * SCALE, z: gpu_depth(vertex.z), color: 0 };
        }
        self.use_draw_viewport();
        // A fragment program must be set; disabled, it doesn't run.
        self.use_programs(basic.color_vertex, basic.color_wvp, basic_programs::ORTHO.as_ptr(), basic.color_fragment);
        // Safe: vertices and indices in the frame pool, the programs set.
        unsafe {
            gxm::sceGxmSetFrontFragmentProgramEnable(context(), gxm::FRAGMENT_PROGRAM_DISABLED);
            gxm::sceGxmSetVertexStream(context(), 0, out as *const c_void);
            note_draw_result(gxm::sceGxmDraw(context(), gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices as *const c_void, index_count));
            gxm::sceGxmSetFrontFragmentProgramEnable(context(), gxm::FRAGMENT_PROGRAM_ENABLED);
        }
    }

    /// Writes depth `depth` (0..1) into the tiles `tiles` of the screen's
    /// target, whatever is there; no colour. False: the frame pool is full.
    fn fill_depth(&mut self, tiles: &TileRect, depth: f32) -> bool {
        const TILE: usize = nativeres_core::scissor::TILE as usize;
        let [left, top, right, bottom] =
            [tiles.x * TILE, tiles.y * TILE, (tiles.x + tiles.width) * TILE, (tiles.y + tiles.height) * TILE];
        let vertices = frame_pool_alloc(4 * core::mem::size_of::<basic_programs::ColorVertex>() as u32, 16) as *mut [basic_programs::ColorVertex; 4];
        let indices = frame_pool_alloc(4 * core::mem::size_of::<u16>() as u32, 16) as *mut [u16; 4];
        let Some(basic) = basic_programs::get().filter(|_| !vertices.is_null() && !indices.is_null()) else {
            return false;
        };
        // As `draw_depth_only` makes a draw's.
        let z = gpu_depth(depth);
        let corner = |x: usize, y: usize| basic_programs::ColorVertex { x: x as f32, y: y as f32, z, color: 0 };
        self.set_depth(gxm::DEPTH_FUNC_ALWAYS, gxm::DEPTH_WRITE_ENABLED);
        self.set_depth_bias([0, 0]);
        self.set_cull(gxm::CULL_NONE);
        self.use_default_viewport();
        self.use_programs(basic.color_vertex, basic.color_wvp, basic_programs::ORTHO.as_ptr(), basic.color_fragment);
        // Safe: room from the pool for both; the display's context, inside the
        // scene, the programs set.
        unsafe {
            vertices.write([corner(left, top), corner(right, top), corner(left, bottom), corner(right, bottom)]);
            indices.write([0, 1, 2, 3]);
            gxm::sceGxmSetRegionClip(context(), gxm::REGION_CLIP_OUTSIDE, left as u32, top as u32, right as u32 - 1, bottom as u32 - 1);
            gxm::sceGxmSetFrontFragmentProgramEnable(context(), gxm::FRAGMENT_PROGRAM_DISABLED);
            gxm::sceGxmSetVertexStream(context(), 0, vertices as *const c_void);
            note_draw_result(gxm::sceGxmDraw(context(), gxm::PRIMITIVE_TRIANGLE_STRIP, gxm::INDEX_FORMAT_U16, indices as *const c_void, 4));
            gxm::sceGxmSetFrontFragmentProgramEnable(context(), gxm::FRAGMENT_PROGRAM_ENABLED);
        }
        self.state.scissor = None; // the next draw sets its own
        true
    }

    /// The GPU-readable block of the GPU tests (index, mip): 1 MiB
    /// phycont, non-cached (no stale CPU cache lines for the GPU), made at
    /// the first test and kept. Null if there is no memory.
    fn test_block(&mut self) -> *mut u8 {
        if !self.test_block_tried {
            self.test_block_tried = true;
            // Safe: plain system calls; the block is ours alone.
            unsafe {
                let uid = sys::alloc_block(
                    b"NativeResTestBlock\0".as_ptr(),
                    sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_MAIN_PHYCONT_NC_RW,
                    TEST_BLOCK_BYTES as u32,
                    null_mut(),
                );
                let mut base: *mut c_void = null_mut();
                if uid >= 0
                    && sys::sceKernelGetMemBlockBase(uid, &mut base) >= 0
                    && gxm::sceGxmMapMemory(base, TEST_BLOCK_BYTES as u32, gxm::MEMORY_ATTRIB_READ) >= 0
                {
                    self.test_block = base as *mut u8;
                } else {
                    render_log::line(format_args!("test block: no memory ({:08x})\n", uid));
                    if uid >= 0 {
                        sys::free_block(uid);
                    }
                }
            }
        }
        self.test_block
    }

    /// The GPU tests asked for (debug `indextest`, `miptest`, `shadetest`, `depthtest`).
    fn run_gpu_tests(&mut self) {
        let due = |frames: &AtomicI32| frames.load(Ordering::Relaxed) > 0 && frames.fetch_sub(1, Ordering::Relaxed) > 0;
        // The tests' textured draws without the GE's texel rules.
        self.bind_ge_grid_off();
        if due(&INDEX_TEST_FRAMES) {
            self.draw_index_test();
        }
        if due(&MIP_TEST_FRAMES) {
            self.draw_mip_test();
        }
        if due(&SHADE_TEST_FRAMES) {
            self.draw_shade_test();
        }
        if due(&DEPTH_ONLY_TEST_FRAMES) {
            self.draw_depth_only_test();
        }
    }

    /// Are 16-bit index values from 64000 on
    /// drawn? gxm.h says SCE_GXM_INDEX_SOURCE_INDEX_16BIT values "must be
    /// lower than 64000", but the vertex cache's windows are 65536 vertices,
    /// so cached draws use 64000-65535 too. Five equal white squares in a
    /// row after the frame's draws, each from four vertices at index
    /// FIRST[k]..+3 of the test block (the basic colour program). Indices
    /// below 64000 are the control; a square missing or misplaced means
    /// those index values are not drawn as given.
    fn draw_index_test(&mut self) {
        const FIRST: [u32; 5] = [0, 63992, 64000, 65000, 65532];
        let block = self.test_block() as *mut basic_programs::ColorVertex;
        let indices = frame_pool_alloc(5 * 6 * 2, 2) as *mut u16;
        let Some(basic) = basic_programs::get() else {
            return;
        };
        if block.is_null() || indices.is_null() {
            return;
        }
        // Safe: the block holds 65536 colour vertices, the pool gave 30 indices.
        let (vertices, indices) =
            unsafe { (core::slice::from_raw_parts_mut(block, 65536), core::slice::from_raw_parts_mut(indices, 30)) };
        for (k, &first) in FIRST.iter().enumerate() {
            let (left, top, size) = (100.0 + 160.0 * k as f32, 220.0, 80.0);
            let corners = [(left, top), (left + size, top), (left, top + size), (left + size, top + size)];
            for (corner, &(x, y)) in corners.iter().enumerate() {
                vertices[first as usize + corner] = basic_programs::ColorVertex { x, y, z: 0.5, color: 0xFFFF_FFFF };
            }
            let first = first as u16;
            indices[6 * k..6 * k + 6].copy_from_slice(&[first, first + 1, first + 2, first + 1, first + 3, first + 2]);
        }
        self.prepare_test();
        self.use_programs(basic.color_vertex, basic.color_wvp, basic_programs::ORTHO.as_ptr(), basic.color_fragment);
        // Safe: the block is GPU-mapped.
        unsafe {
            gxm::sceGxmSetVertexStream(context(), 0, block as *const c_void);
            // One draw per square: a failing draw shows which one.
            for (k, first) in FIRST.iter().enumerate() {
                let result = gxm::sceGxmDraw(
                    context(),
                    gxm::PRIMITIVE_TRIANGLES,
                    gxm::INDEX_FORMAT_U16,
                    indices[6 * k..].as_ptr() as *const c_void,
                    6,
                );
                if result < 0 {
                    render_log::line(format_args!("indextest: draw from index {} failed: {:08x}\n", first, result));
                }
            }
        }
    }

    /// Do draws with the fragment program disabled (`draw_depth_only`)
    /// write depth and nothing else? After the frame's draws, in target
    /// pixels, window depths (`ORTHO` turns z around: z 0.05 -> 0.95): a
    /// black box (200..520 x 180..380, depth 0.95 written), a depth-only
    /// box inside it (280..440 x 240..320, depth 0.1, "always"), then a
    /// white box over all at depth 0.5 with "less" (no depth write).
    /// Right: a white frame around a black middle. All white: the
    /// depth-only draw wrote no depth; another colour in the middle: it
    /// wrote colour.
    fn draw_depth_only_test(&mut self) {
        let Some(basic) = basic_programs::get() else {
            return;
        };
        let vertices = frame_pool_alloc(12 * core::mem::size_of::<basic_programs::ColorVertex>() as u32, 16) as *mut basic_programs::ColorVertex;
        let indices = frame_pool_alloc(18 * 2, 2) as *mut u16;
        if vertices.is_null() || indices.is_null() {
            return;
        }
        // Safe: the pool gave room for 12 vertices and 18 indices.
        let (vertices, indices) = unsafe { (core::slice::from_raw_parts_mut(vertices, 12), core::slice::from_raw_parts_mut(indices, 18)) };
        let boxes = [
            (200.0, 180.0, 520.0, 380.0, 0.05, 0xFF00_0000u32),
            (280.0, 240.0, 440.0, 320.0, 0.9, 0xFF00_FF00),
            (200.0, 180.0, 520.0, 380.0, 0.5, 0xFFFF_FFFF),
        ];
        for (k, &(left, top, right, bottom, z, color)) in boxes.iter().enumerate() {
            let corners = [(left, top), (right, top), (left, bottom), (right, bottom)];
            for (corner, &(x, y)) in corners.iter().enumerate() {
                vertices[4 * k + corner] = basic_programs::ColorVertex { x, y, z, color };
            }
            let first = 4 * k as u16;
            indices[6 * k..6 * k + 6].copy_from_slice(&[first, first + 1, first + 2, first + 1, first + 3, first + 2]);
        }
        self.prepare_test();
        self.use_programs(basic.color_vertex, basic.color_wvp, basic_programs::ORTHO.as_ptr(), basic.color_fragment);
        let steps = [
            (gxm::DEPTH_FUNC_ALWAYS, gxm::DEPTH_WRITE_ENABLED, gxm::FRAGMENT_PROGRAM_ENABLED),
            (gxm::DEPTH_FUNC_ALWAYS, gxm::DEPTH_WRITE_ENABLED, gxm::FRAGMENT_PROGRAM_DISABLED),
            (gxm::DEPTH_FUNC_LESS, gxm::DEPTH_WRITE_DISABLED, gxm::FRAGMENT_PROGRAM_ENABLED),
        ];
        // Safe: vertices and indices in the frame pool, the programs set.
        unsafe {
            gxm::sceGxmSetVertexStream(context(), 0, vertices.as_ptr() as *const c_void);
            for (k, &(function, write, fragment)) in steps.iter().enumerate() {
                self.set_depth(function, write);
                gxm::sceGxmSetFrontFragmentProgramEnable(context(), fragment);
                note_draw_result(gxm::sceGxmDraw(context(), gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices[6 * k..].as_ptr() as *const c_void, 6));
            }
            gxm::sceGxmSetFrontFragmentProgramEnable(context(), gxm::FRAGMENT_PROGRAM_ENABLED);
        }
    }

    /// No scissor, no depth test, no culling, GXM's default viewport.
    fn prepare_test(&mut self) {
        self.clip_none();
        self.set_depth(gxm::DEPTH_FUNC_ALWAYS, gxm::DEPTH_WRITE_DISABLED);
        self.set_cull(gxm::CULL_NONE);
        self.use_default_viewport();
    }

    /// The shade test: 30x30 quads at PSP x 20 + 40 i through our textured
    /// programs exactly as a draw goes (vertex program, fragment program for
    /// no blending, uniforms), unblended over the frame:
    /// - y 60: the cases without fog and alpha test through the flat program;
    /// - y 100: `SHADE_TESTS` through the 8-bit programs;
    /// - y 140: the same through the 5551 "off" programs (cut to 5 bits);
    /// - y 180 (8-bit) and y 220 (5551): the alpha test, `SHADE_ALPHA_TESTS`
    ///   over a background quad (`SHADE_TESTS[0]`): where the test rejects,
    ///   the background shows.
    /// The PC tests never run the compiled programs; tools/shadetest.py
    /// checks these pixels against the GE's arithmetic (2026-11-18: a whole
    /// MHF scene came out black once while the PC replay was right).
    fn draw_shade_test(&mut self) {
        if !self.programs.textured_ready() {
            return;
        }
        // An 8x8 texture of one colour from the frame pool (GPU-mapped, kept
        // until the frame is drawn; not the 1 MiB test block, which a game
        // short of phycont memory like MHF doesn't leave room for).
        let texels = frame_pool_alloc(64 * 4, 64) as *mut u32;
        if texels.is_null() {
            return;
        }
        let texel = SHADE_TEST_TEXEL.load(Ordering::Relaxed);
        for i in 0..64 {
            // Safe: the pool gave room for 64 texels.
            unsafe { texels.add(i).write(texel) };
        }
        let mut texture = gxm::Texture { control_words: [0; 4] };
        // Safe: our texture struct over the block.
        unsafe {
            gxm::sceGxmTextureInitLinear(&mut texture, texels as *const c_void, gxm::TEXTURE_FORMAT_U8U8U8U8_ABGR, 8, 8, 0);
            gxm::sceGxmTextureSetMinFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
            gxm::sceGxmTextureSetMagFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
        }
        self.prepare_test();
        self.state.vertex_program = null(); // our matrix, set anew
        self.use_texture(&texture);
        for (i, case) in SHADE_TESTS.iter().enumerate() {
            let left = 20.0 + 40.0 * i as f32;
            self.shade_test_quad(left, 100.0, case, ShadeProgram::EightBit, ALPHA_ALL_PASS);
            self.shade_test_quad(left, 140.0, case, ShadeProgram::Cut5551, ALPHA_ALL_PASS);
            let no_fog = case.fog == 1.0 && case.fog_and_scale[..3] == [0.0; 3];
            if no_fog && !case.tested {
                self.shade_test_quad(left, 60.0, case, ShadeProgram::Flat, ALPHA_ALL_PASS);
            }
            let opaque = case.color.iter().all(|color| color >> 24 == 0xFF);
            if opaque && !case.tested {
                self.shade_test_quad(left, 20.0, case, ShadeProgram::Wide, ALPHA_ALL_PASS);
            }
        }
        for (i, &(function, reference)) in SHADE_ALPHA_TESTS.iter().enumerate() {
            let Some((lo, hi, outside)) = alpha_test_bounds(function, reference) else {
                continue;
            };
            let left = 20.0 + 40.0 * i as f32;
            for (top, program) in [(180.0, ShadeProgram::EightBit), (220.0, ShadeProgram::Cut5551)] {
                self.shade_test_quad(left, top, &SHADE_TESTS[0], ShadeProgram::EightBit, ALPHA_ALL_PASS);
                self.shade_test_quad(left, top, &SHADE_ALPHA_CASE, program, alpha_test_uniform(lo, hi, outside));
            }
        }
    }

    /// One shade-test quad, 30x30 PSP pixels at (`left`, `top`): `case`'s
    /// corners through `program`; `alpha_test` (`alpha_test_uniform`) for
    /// the alpha-test program where `case.tested`.
    fn shade_test_quad(&mut self, left: f32, top: f32, case: &ShadeCase, program: ShadeProgram, alpha_test: [f32; 4]) {
        let tested = case.tested && self.programs.textured.have_test;
        // As the draws: the fast program for one-sided tests, else the generic one.
        let off = if matches!(program, ShadeProgram::Wide) {
            ReadVariant::Fast { way: ReadWay::Normal, keep_alpha: true, dither: false, green6: false, fogless: false, wide: true, stencil_test: false }
        } else if tested && !alpha_test_is_one_sided(alpha_test) {
            ReadVariant::Generic
        } else {
            ReadVariant::Fast { way: ReadWay::Off, keep_alpha: false, dither: false, green6: false, fogless: false, wide: false, stencil_test: false }
        };
        let fragment = match program {
            ShadeProgram::EightBit => {
                let kind = if tested { Kind::TexturedTest } else { Kind::Textured };
                self.programs.blend_program(kind, 0, self.keep_target_alpha)
            }
            ShadeProgram::Flat if self.programs.textured.have_flat => {
                self.programs.blend_program(Kind::TexturedFlat, 0, self.keep_target_alpha)
            }
            ShadeProgram::Flat => return,
            ShadeProgram::Cut5551 | ShadeProgram::Wide => match self.programs.read_program(true, tested, off) {
                Some(read) => read.program,
                None => return,
            },
        };
        if fragment.is_null() {
            return;
        }
        let vertex = self.programs.textured.vertex as *const c_void;
        let wvp = self.programs.textured.wvp;
        let matrix = self.native_matrix();
        self.use_programs(vertex, wvp, matrix, fragment as *const c_void);
        match program {
            ShadeProgram::EightBit => self.textured_fragment_uniforms(tested, false, None, case.fog_and_scale, alpha_test, 0, None, None),
            ShadeProgram::Flat => self.textured_fragment_uniforms(false, true, None, case.fog_and_scale, alpha_test, 0, None, None),
            ShadeProgram::Cut5551 | ShadeProgram::Wide => {
                let read = self.programs.made_read_program(true, tested, off);
                let (fog_and_scale, alpha) = (read.fog_and_scale, read.alpha_test);
                let buffer = reserve_fragment_uniforms();
                set_uniform(buffer, fog_and_scale, 4, case.fog_and_scale.as_ptr());
                if !alpha.is_null() {
                    set_uniform(buffer, alpha, 4, alpha_test.as_ptr());
                }
                if off == ReadVariant::Generic {
                    // Unblended into 5551, undithered, no BLEND_FIX (as
                    // `read_fragment_uniforms` for such a draw).
                    let cut = cut_uniforms(0, false, [5, 5, 5, 1], true, !self.keep_target_alpha, false);
                    let generic = self.programs.generic_uniforms(true);
                    for (parameter, values) in generic.cut.iter().zip(&cut) {
                        set_uniform(buffer, *parameter, 4, values.as_ptr());
                    }
                    for parameter in &generic.dither {
                        set_uniform(buffer, *parameter, 4, [0.0f32; 4].as_ptr());
                    }
                    // No stencil state: everything passes, the alpha as blended
                    // (left unset, what the buffer held before decided).
                    for (parameter, values) in generic.stencil.iter().zip(&blend::stencil_uniforms(None)) {
                        set_uniform(buffer, *parameter, 4, values.as_ptr());
                    }
                    set_uniform(buffer, read.blend_fix, 4, [1.0f32, 0.0, 0.0, 0.0].as_ptr());
                }
                self.state.tint = None; // the cached default buffer is no longer the one in use
            }
        }
        let vertices = frame_pool_alloc(4 * core::mem::size_of::<FrameVertex>() as u32, 8) as *mut FrameVertex;
        let indices = frame_pool_alloc(6 * 2, 2) as *mut u16;
        if vertices.is_null() || indices.is_null() {
            return;
        }
        let size = 30.0;
        let corner = |x: f32, y: f32, side: usize, u: f32, v: f32| FrameVertex {
            x,
            y,
            z: 0.5,
            w: case.w[side],
            u,
            v,
            color: case.color[side],
            fog: case.fog,
        };
        let quad = [
            corner(left, top, 0, 0.0, 0.0),
            corner(left + size, top, 1, 1.0, 0.0),
            corner(left, top + size, 0, 0.0, 1.0),
            corner(left + size, top + size, 1, 1.0, 1.0),
        ];
        // Safe: the pool gave room for 4 vertices and 6 indices.
        unsafe {
            core::ptr::copy_nonoverlapping(quad.as_ptr(), vertices, 4);
            core::ptr::copy_nonoverlapping([0u16, 1, 2, 1, 3, 2].as_ptr(), indices, 6);
            gxm::sceGxmSetVertexStream(context(), 0, vertices as *const c_void);
            gxm::sceGxmDraw(context(), gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices as *const c_void, 6);
        }
    }

    /// The memory layout GXM wants for a linear
    /// texture's mip levels. A 64x64 texture with 7 levels, each level one
    /// colour (0 red, 1 green, 2 blue, 3 yellow, 4 cyan, 5 magenta, 6
    /// white), laid out as texture::mip_level_offset says. Row 1: ABGR8888;
    /// row 2: P8 with a palette whose entry n is level n's colour. Seven
    /// squares per row, the texture repeated 2, 4, ... 128 times across each,
    /// so the GPU (point mip filter) samples level 0, 1, ... 6. A right
    /// layout gives seven clean colours per row. In the test block.
    fn draw_mip_test(&mut self) {
        const COLORS: [u32; 7] = [0xFF00_00FF, 0xFF00_FF00, 0xFFFF_0000, 0xFF00_FFFF, 0xFFFF_FF00, 0xFFFF_00FF, 0xFFFF_FFFF];
        let block = self.test_block();
        if block.is_null() {
            return;
        }
        // 8888 texture at 0, P8 texture at 64 KiB, its palette at 96 KiB.
        // Safe: all inside the 1 MiB block.
        let (rgba, indexed, palette) = unsafe { (block, block.add(0x10000), block.add(0x18000) as *mut u32) };
        for (level, &color) in COLORS.iter().enumerate() {
            let (w, h) = ((64u32 >> level).max(1), (64u32 >> level).max(1));
            let texels = (w.div_ceil(8) * 8 * h) as usize;
            // Safe: inside the block (7 levels of 64x64 take < 64 KiB).
            unsafe {
                let level32 = rgba.add(texture::mip_level_offset(64, 64, 4, level as u32) as usize) as *mut u32;
                let level8 = indexed.add(texture::mip_level_offset(64, 64, 1, level as u32) as usize);
                for i in 0..texels {
                    level32.add(i).write(color);
                    level8.add(i).write(level as u8);
                }
                palette.add(level).write(color);
            }
        }
        let mut textures = [gxm::Texture { control_words: [0; 4] }; 2];
        // Safe: our texture structs over the block.
        unsafe {
            gxm::sceGxmTextureInitLinear(&mut textures[0], rgba as *const c_void, gxm::TEXTURE_FORMAT_U8U8U8U8_ABGR, 64, 64, 7);
            gxm::sceGxmTextureInitLinear(&mut textures[1], indexed as *const c_void, gxm::TEXTURE_FORMAT_P8_ABGR, 64, 64, 7);
            gxm::sceGxmTextureSetPalette(&mut textures[1], palette as *const c_void);
            MIP_TEST_DEFAULT_BIAS.store(gxm::sceGxmTextureGetLodBias(&textures[0]), Ordering::Relaxed);
            let bias = MIP_TEST_BIAS.load(Ordering::Relaxed);
            if bias >= 0 {
                gxm::sceGxmTextureSetLodBias(&mut textures[0], bias as u32);
                gxm::sceGxmTextureSetLodBias(&mut textures[1], bias as u32);
            }
        }
        self.prepare_test();
        // The test's own matrix (raw draws set theirs).
        self.state.vertex_program = null();
        let Some(basic) = basic_programs::get() else {
            return;
        };
        self.use_programs(basic.texture_vertex, basic.texture_wvp, basic_programs::ORTHO.as_ptr(), basic.texture_tint_fragment);
        self.use_fragment_color(basic.tint_color, [1.0; 4]);
        for (row, texture) in textures.iter().enumerate() {
            let mut texture = *texture;
            // Safe: our copy of the texture state.
            unsafe {
                gxm::sceGxmTextureSetMinFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
                gxm::sceGxmTextureSetMagFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
                gxm::sceGxmTextureSetMipFilter(&mut texture, gxm::TEXTURE_MIP_FILTER_DISABLED); // point between levels
                gxm::sceGxmTextureSetUAddrMode(&mut texture, gxm::TEXTURE_ADDR_REPEAT);
                gxm::sceGxmTextureSetVAddrMode(&mut texture, gxm::TEXTURE_ADDR_REPEAT);
            }
            self.use_texture(&texture);
            for k in 0..7 {
                let vertices = frame_pool_alloc(4 * core::mem::size_of::<basic_programs::TextureVertex>() as u32, 8)
                    as *mut basic_programs::TextureVertex;
                let indices = frame_pool_alloc(6 * 2, 2) as *mut u16;
                if vertices.is_null() || indices.is_null() {
                    return;
                }
                let (left, top, size) = (30.0 + 130.0 * k as f32, 120.0 + 160.0 * row as f32, 128.0);
                let span = (2u32 << k) as f32; // 64 * span texels over 128 pixels: level k
                let quad = [
                    basic_programs::TextureVertex { x: left, y: top, z: 0.5, w: 1.0, u: 0.0, v: 0.0 },
                    basic_programs::TextureVertex { x: left + size, y: top, z: 0.5, w: 1.0, u: span, v: 0.0 },
                    basic_programs::TextureVertex { x: left, y: top + size, z: 0.5, w: 1.0, u: 0.0, v: span },
                    basic_programs::TextureVertex { x: left + size, y: top + size, z: 0.5, w: 1.0, u: span, v: span },
                ];
                // Safe: the pool gave room for 4 vertices and 6 indices.
                unsafe {
                    core::ptr::copy_nonoverlapping(quad.as_ptr(), vertices, 4);
                    core::ptr::copy_nonoverlapping([0u16, 1, 2, 1, 3, 2].as_ptr(), indices, 6);
                    gxm::sceGxmSetVertexStream(context(), 0, vertices as *const c_void);
                    gxm::sceGxmDraw(context(), gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices as *const c_void, 6);
                }
            }
        }
    }
}

const TEST_BLOCK_BYTES: usize = 65536 * core::mem::size_of::<basic_programs::ColorVertex>();
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_phycont_test_block: u32 = sys::pages(TEST_BLOCK_BYTES);

/// Which raw program set a raw draw uses.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RawSetChoice {
    /// nativeres_raw_v.cg or one of its variants, generic or for one colour format.
    Raw(RawVariant, RawColor),
    /// nativeres_raw_sprite_v.cg.
    Sprites,
    /// nativeres_raw_sprite_factors_v.cg, for `ReadWay::SpriteAdd`.
    FactorSprites,
}

impl RawSetChoice {
    fn is_sprites(self) -> bool {
        matches!(self, RawSetChoice::Sprites | RawSetChoice::FactorSprites)
    }
}

/// The raw program for a draw with `weights` skinning weights (0 without),
/// lit with directional lights or not: the smallest that takes it
/// (nativeres_raw_v.cg's variants; the lit ones take only draws lit with
/// lights, the plain ones only the others). `variants` off (debug
/// `rawvariants 0`): only the plain and the full program, as before
/// 2026-11-17.
fn raw_variant(weights: u32, lit_with_lights: bool, plain: bool, variants: bool) -> RawVariant {
    if lit_with_lights {
        match weights {
            0..=1 if variants => RawVariant::Lit1,
            2..=4 if variants => RawVariant::Lit4,
            _ => RawVariant::Full,
        }
    } else {
        match weights {
            0..=1 if plain => RawVariant::Plain,
            0..=4 if variants => RawVariant::Plain4,
            _ => RawVariant::Full,
        }
    }
}

/// The raw programs' uniforms beyond the ones the sprite program shares
/// (the plain program has no lights).
#[derive(Clone, Copy)]
struct RawSkinning {
    variant: RawVariant,
    scale: *const ProgramParameter,
    lights: *const ProgramParameter,
    skin: *const ProgramParameter,
    bones: *const ProgramParameter,
    texgen_v: *const ProgramParameter,
}

fn raw_skinning(set: &crate::programs::RawSet) -> RawSkinning {
    RawSkinning { variant: set.variant, scale: set.scale, lights: set.lights, skin: set.skin, bones: set.bones, texgen_v: set.texgen_v }
}

/// `vertices` with their texture coordinates moved by `shift` (core ge_grid `shift`).
fn shift_texcoords(vertices: &mut [FrameVertex], shift: [f32; 2]) {
    if shift != [0.0; 2] {
        for vertex in vertices {
            vertex.u += shift[0];
            vertex.v += shift[1];
        }
    }
}

/// The `count` corners at `corners` with their texture coordinates moved by
/// `shift`, in the frame pool; as they are without a shift or without room.
///
/// # Safety
/// `corners` holds `count` corners.
unsafe fn shifted_corners(corners: *const FrameVertex, count: u32, shift: [f32; 2]) -> *const FrameVertex {
    if shift == [0.0; 2] {
        return corners;
    }
    let out = frame_pool_alloc(count * core::mem::size_of::<FrameVertex>() as u32, 16) as *mut FrameVertex;
    if out.is_null() {
        return corners;
    }
    // Safe: room for `count` corners, just allocated.
    unsafe {
        core::ptr::copy_nonoverlapping(corners, out, count as usize);
        shift_texcoords(core::slice::from_raw_parts_mut(out, count as usize), shift);
    }
    out
}

/// The uniforms all raw programs (and the sprite program) share.
#[allow(clippy::too_many_arguments)]
fn set_raw_uniforms(
    buffer: *mut c_void,
    uniforms: &RawUniforms,
    matrix: *const f32,
    (transform, camera): (&RawTransform, &RawCamera),
    uv_scale: [f32; 2],
    format: &[f32; 4],
    raw_uv: &[f32; 4],
    colors: &RawColors,
) {
    set_uniform(buffer, uniforms.wvp, 16, matrix);
    set_uniform(buffer, uniforms.world, 12, floats(&transform.world));
    set_uniform(buffer, uniforms.view, 12, floats(&camera.view));
    set_uniform(buffer, uniforms.projection, 16, floats(&camera.projection));
    set_uniform(buffer, uniforms.fog, 4, floats(&camera.fog));
    set_uniform(buffer, uniforms.viewport, 4, floats(&camera.viewport));
    set_uniform(buffer, uniforms.uv_scale, 2, uv_scale.as_ptr());
    set_uniform(buffer, uniforms.format, 4, format.as_ptr());
    set_uniform(buffer, uniforms.raw_uv, 4, raw_uv.as_ptr());
    set_uniform(buffer, uniforms.material, 4, floats(&colors.material));
    set_uniform(buffer, uniforms.ambient, 4, floats(&colors.ambient));
    set_uniform(buffer, uniforms.emissive, 4, floats(&colors.emissive));
    set_uniform(buffer, uniforms.colors, 4, floats(&colors.rules));
}

/// What makes a weight of each type (VERTEX_TYPE bits 9-10) 0..1.
const WEIGHT_SCALES: [f32; 4] = [1.0, 1.0 / 128.0, 1.0 / 32768.0, 1.0];

/// Floats of one light set (`GpuLights`), the lights uniform's size.
const LIGHT_FLOATS: u32 = (core::mem::size_of::<GpuLights>() / 4) as u32;

/// The lights of a GPU-lit transform (`GpuTransform::light_set`, 0: none).
fn light_set<'a>(frame: &'a Frame, transform: &GpuTransform) -> Option<&'a GpuLights> {
    light_set_number(frame, transform.light_set[0] as u32)
}

/// The lights of a raw draw lit by the GPU (`RawTransform::light_set`, 0: none).
fn raw_light_set<'a>(frame: &'a Frame, transform: &RawTransform) -> Option<&'a GpuLights> {
    light_set_number(frame, transform.light_set as u32)
}

fn light_set_number(frame: &Frame, set: u32) -> Option<&GpuLights> {
    if set == 0 || set > frame.light_set_count {
        return None;
    }
    frame.light_sets.get(set as usize - 1)
}

/// Depth: the PSP's depth value d (0..65535, `FrameVertex::z` = d / 65535)
/// must reach the GPU in the same order. The projection (ORTHO) turns a vertex
/// z into clip z = 1 - 2z (w = 1), so z = (1 - d) / 2 gives clip z / w = d.
fn gpu_depth(psp_depth: f32) -> f32 {
    (1.0 - psp_depth) * 0.5
}

/// The triangle corners of a draw's index runs (type, count, first vertex).
///
/// The run words are read with volatile reads: as an iterator sum, LLVM
/// vectorized this into NEON code that moves single 16-bit lanes between
/// NEON and ARM registers, which is slow on the Cortex-A9 (a draw has only a
/// few runs); with it the Rust draw loop took ~0.2 ms more per MTX race frame
/// than the C one (measured 2026-11-13).
fn run_corners(runs: &[u16]) -> u32 {
    let mut corners = 0;
    for run in runs.chunks_exact(3) {
        // Safe: plain reads of valid elements.
        let (primitive, count) = unsafe { (core::ptr::read_volatile(&run[0]), core::ptr::read_volatile(&run[1])) };
        corners += 3 * run_triangles(primitive, count);
    }
    corners
}

/// The triangles of `indices` (`index_count` corners, from `draw_indices`,
/// over the draw's `vertices`) that sample texels `black` doesn't know to
/// be black (core black_texels), copied into the frame pool: the list and
/// its length. The draw keeps the target wherever its texel is black
/// (frame_loop.rs `black_outside`), so the others change nothing. With none
/// left, one triangle of three equal corners (draws nothing; the draw's
/// uniforms are already reserved, so it is drawn anyway). All of them if
/// the pool is full. Third, `in_tiles`: the only tiles in which the kept ones
/// can sample others, where they are large (core `BlackOutside::lit_tiles`).
fn cull_black_triangles(
    draw: &Draw,
    vertices: &[FrameVertex],
    source: DrawIndices,
    indices: *const u16,
    index_count: u32,
    black: &BlackOutside,
    in_tiles: bool,
) -> (*const u16, u32, Option<Tiles>) {
    let out = frame_pool_alloc(index_count.max(3) * 2, 2) as *mut u16;
    if out.is_null() {
        return (indices, index_count, None);
    }
    // Plain index lists are the frame's own (draw_indices copied them as
    // they are, and the index ring holds only runs and raw draws' lists);
    // index runs as written out.
    let stored = source.stored.and_then(|stored| stored.get(..index_count as usize)).filter(|_| draw.flags & draw_flags::INDEX_RUNS == 0);
    // Safe: draw_indices gave `index_count` corners; the pool as many u16s.
    let (list, out) = unsafe {
        (
            stored.unwrap_or_else(|| core::slice::from_raw_parts(indices, index_count as usize)),
            core::slice::from_raw_parts_mut(out, index_count as usize),
        )
    };
    // Kept triangles gathered on the stack, copied into the pool in bursts.
    // (God of War's ~40 such draws, ~5k triangles a frame: ~1.8 ms of the
    // display thread's time, frozen-frame redraws; GPU -22 ms.)
    let mut chunk = [0u16; 3 * 256];
    let mut kept = 0;
    // Each vertex asked once, ahead (core `side_codes`), where they fit.
    let mut codes = [0u8; side_codes::MOST_CODED];
    let codes = codes.get_mut(..vertices.len()).filter(|_| BLACK_CODES.load(Ordering::Relaxed) && !black.lit.is_empty());
    let codes = codes.map(|codes| {
        side_codes::side_codes(&black.sides(), vertices, codes);
        stats().black_coded += codes.len() as u32;
        &*codes
    });
    for part in list.chunks(chunk.len()) {
        let count = match codes {
            Some(codes) => side_codes::cull_coded(codes, part, &mut chunk),
            None => black.cull_triangles(vertices, part, &mut chunk),
        };
        out[kept..kept + count].copy_from_slice(&chunk[..count]);
        kept += count;
    }
    // (Few enough to be in the last chunk: read there, not from the pool.)
    let tiles = if in_tiles && list.len() <= chunk.len() { black.lit_tiles(vertices, &chunk[..kept]) } else { None };
    let kept = if tiles == Some(Tiles::NONE) { 0 } else { kept as u32 };
    let stats = stats();
    stats.black_draws += 1;
    stats.black_kept += kept / 3;
    stats.black_culled += (index_count - kept) / 3;
    if kept == 0 {
        stats.black_skipped += 1;
        // Safe: the pool gave at least 3 u16s.
        unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr(), 3) }.fill(0);
        return (out.as_ptr(), 3, None);
    }
    if let Some(tiles) = &tiles {
        stats.black_tile_draws += 1;
        stats.black_tiles += tiles.count();
    }
    (out.as_ptr(), kept, tiles)
}

/// Writes index runs (type, count, first vertex) out as triangle lists, in
/// the order frame.rs run_indices gives (strips only: core `stitched_strip`).
pub(crate) fn write_runs(runs: &[u16], out: &mut [u16]) {
    let mut at = 0;
    for run in runs.chunks_exact(3) {
        let (primitive, count, base) = (run[0], run[1], run[2]);
        let triangles = run_triangles(primitive, count);
        match primitive {
            PRIM_TRIANGLES => {
                for t in 0..3 * triangles {
                    out[at] = base.wrapping_add(t as u16);
                    at += 1;
                }
            }
            PRIM_SPRITES => {
                // Corners 0 1 2, 1 3 2 of each sprite.
                for s in 0..count {
                    let c = base.wrapping_add(4 * s);
                    let corner = |k: u16| c.wrapping_add(k);
                    out[at..at + 6].copy_from_slice(&[c, corner(1), corner(2), corner(1), corner(3), corner(2)]);
                    at += 6;
                }
            }
            PRIM_TRIANGLE_STRIP => {
                // Every second triangle's first two corners swapped: one
                // winding for all (frame.rs strip_triangle, culling).
                for t in 0..triangles as u16 {
                    let odd = t & 1;
                    let first = base.wrapping_add(t);
                    out[at..at + 3].copy_from_slice(&[first.wrapping_add(odd), first.wrapping_add(1 - odd), first.wrapping_add(2)]);
                    at += 3;
                }
            }
            _ => {
                // fan
                for t in 0..triangles as u16 {
                    out[at..at + 3].copy_from_slice(&[base, base.wrapping_add(t + 1), base.wrapping_add(t + 2)]);
                    at += 3;
                }
            }
        }
    }
}

/// Smooth mode filters bilinearly. Sprites and tiles are cut from texture
/// atlases, so at a quad's edge the filter would blend in the neighbouring
/// sprite, which shows as seams between tiles. Pull each quad's texture
/// coordinates in by half a texel so the filter stays inside its sprite.
fn keep_filter_inside_sprites(vertices: &mut [FrameVertex], texture: &gxm::Texture) {
    // Safe: a texture we made.
    let (width, height) = unsafe { (gxm::sceGxmTextureGetWidth(texture), gxm::sceGxmTextureGetHeight(texture)) };
    let half_u = 0.5 / width as f32;
    let half_v = 0.5 / height as f32;
    for quad in vertices.chunks_exact_mut(6) {
        let (mut u_min, mut u_max, mut v_min, mut v_max) = (quad[0].u, quad[0].u, quad[0].v, quad[0].v);
        for vertex in quad.iter() {
            u_min = u_min.min(vertex.u);
            u_max = u_max.max(vertex.u);
            v_min = v_min.min(vertex.v);
            v_max = v_max.max(vertex.v);
        }
        for vertex in quad.iter_mut() {
            if u_max - u_min > 2.0 * half_u {
                vertex.u = vertex.u.max(u_min + half_u).min(u_max - half_u);
            }
            if v_max - v_min > 2.0 * half_v {
                vertex.v = vertex.v.max(v_min + half_v).min(v_max - half_v);
            }
        }
    }
}


// ------------------------------------------------------------------------
// For the frame loop, the targets and the benches (frame_loop.rs,
// targets.rs, unswizzle.rs, benches.rs), all on the display thread
// ------------------------------------------------------------------------

/// A frame's drawing begins: no flat draw of it has a depth bias level yet
/// (core `tie_levels`).
pub fn begin_frame_ties() {
    draws().ties.clear();
}

/// A scene began (other code drew in between): the GXM state is unknown.
pub fn forget_gxm_state() {
    draws().forget_state();
}

/// The basic texture-tint fragment program writing all four channels as
/// they are, for our own passes (unswizzle, target copies, presenting);
/// null if it can't be made.
pub fn copy_program() -> *mut c_void {
    draws().programs.blend_program(Kind::TextureTint, COPY_BLEND, true)
}

/// This frame's decision: draws keep the target's alpha (the PSP's
/// stencil), see frame_loop.rs.
pub fn set_keep_target_alpha(keep: bool, exact_blends: bool) {
    draws().keep_target_alpha = keep;
    draws().exact_blends = exact_blends;
}

/// The alpha kept by the frame's draws from now on: one tests the stencil.
pub fn keep_target_alpha_from_here() {
    draws().keep_target_alpha = true;
}

/// A draw's scissor, depth test and culling; `vertices`: its frame's
/// (`Frame::vertices`, for the depth bias; empty: corners not known),
/// `indices`: the draw's.
pub fn draw_state(vertices: &[FrameVertex], draw: &Draw, indices: DrawIndices) {
    let draws = draws();
    draws.set_scissor(draw);
    draws.use_depth(vertices, draw, indices.stored);
    draws.use_cull(draw);
    draws.plane = None;
    draws.layered = false;
    nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::DepthState, draw as *const Draw as u32, 0);
}

/// GXM's stencil for the draws that follow: 1 on the pixels painted since the
/// clear (core `late_sky`). Only for a scene whose depth surface has a
/// stencil. `Pass::Plain`: GXM's default.
pub fn set_marks(pass: Pass) {
    use gxm::{STENCIL_FUNC_ALWAYS as ALWAYS, STENCIL_FUNC_EQUAL as EQUAL, STENCIL_OP_KEEP as KEEP, STENCIL_OP_REPLACE as REPLACE};
    // What a pixel's mark must be, and what becomes of it where the draw's
    // fragment stays.
    let (function, mark, passed) = match pass {
        Pass::Plain => (ALWAYS, 0, KEEP),
        Pass::Clear => (ALWAYS, 0, REPLACE),
        Pass::World => (ALWAYS, 1, REPLACE),
        Pass::Shade => (EQUAL, 1, KEEP),
        Pass::Behind => (EQUAL, 0, KEEP),
    };
    // Safe: the display's context.
    unsafe {
        gxm::sceGxmSetFrontStencilRef(context(), mark);
        gxm::sceGxmSetFrontStencilFunc(context(), function, KEEP, KEEP, passed, 0xFF, if passed == KEEP { 0 } else { 0xFF });
    }
    let shades = &mut draws().made_shades;
    shades.pass = pass;
    if pass == Pass::Clear {
        shades.count = 0; // a new scene's
    }
}

/// The vertex program of the last draw.
pub fn vertex_program() -> *const c_void {
    draws().state.vertex_program as *const c_void
}

/// The bytes the GPU reads from PSP address `address` on, to the end of the
/// block mapped for it (`arenas::psp_ram_for_gpu`).
pub fn psp_ram_for_gpu(address: u32) -> Option<&'static [u8]> {
    let (place, region, bytes) = arenas::psp_ram_for_gpu(address)?;
    // Safe: `place` lies in the mapped block of `bytes` at `region`, which stays mapped.
    Some(unsafe { core::slice::from_raw_parts(place as *const u8, region + bytes as usize - place) })
}

/// After `draw_state`: whether `draw` (its indices: `indices`) lies at one
/// floored depth (core `plane_depth::depths`), which it then takes from the
/// viewport. A draw of a frame still being recorded gets
/// the answer it has in the finished one (`raw_window`, `indices`): one drawn
/// with its float depth would not tie with the later ones at its depth.
#[inline]
pub fn draw_plane(frame: &Frame, draw: &Draw, indices: DrawIndices) {
    if draw.tests & test_flags::DEPTH_TEST == 0 {
        return; // (`draw_state` said none)
    }
    // (core `depths` says `Several` to these: nothing to note, and their
    // vertices needn't be looked up for it.)
    if draws().look(frame, draw).is_some_and(|look| nativeres_core::plane_depth::is_several(draw, look.faces)) {
        return;
    }
    find_plane(frame, draw, indices);
}

/// `draw_plane` of a draw that may have one.
#[inline(never)]
fn find_plane(frame: &Frame, draw: &Draw, indices: DrawIndices) {
    use nativeres_core::plane_depth::{depths, Burst, Depths, Vertices};
    let draws = draws();
    let vertices = if draw.flags & draw_flags::RAW_VERTICES != 0 {
        let burst: Option<Burst> = if draw.flags & draw_flags::RAW_PSP_RAM != 0 { Some(crate::platform::psp_copy) } else { None };
        // Safe: from the draw's first vertex to the end of the block the GPU
        // reads it from, which stays mapped.
        raw_window(frame, draw).map(|(base, end)| Vertices::Raw { bytes: unsafe { core::slice::from_raw_parts(base as *const u8, end - base) }, burst })
    } else if draw.flags & draw_flags::CACHED_VERTICES != 0 {
        let (corners, count) = vertex_cache_of(frame);
        // Safe: the cache's arena, which outlives the frames that use it.
        let corners = if corners.is_null() { &[] } else { unsafe { core::slice::from_raw_parts(corners, count as usize) } };
        corners.get(draw.first_vertex as usize..).map(Vertices::Corners)
    } else {
        Vertices::of(frame, draw, None)
    };
    let (Some(stored), Some(vertices)) = (indices.stored, vertices) else {
        return;
    };
    match depths(frame, draw, stored, vertices) {
        Depths::One(depth) => draws.plane = Some(depth),
        Depths::Facing => draws.layered = true,
        Depths::Several => {}
    }
    stats().plane_draws += draws.plane.is_some() as u32;
}

/// Textured draw `draw` of `frame` (its indices: `indices`) with `texture` (one of our texture
/// objects or a render target's), the colour table `palette` (index
/// textures; else null) and `uv_scale`. Inside a target scene.
pub fn draw_textured(
    frame: &Frame,
    draw: &Draw,
    indices: DrawIndices,
    texture: &TextureObject,
    palette: *const c_void,
    uv_scale: [f32; 2],
    opaque_rows: u16,
    lowest_alpha: u8,
    cutout: bool,
    from_target: bool,
    black: Option<BlackOutside>,
) {
    draws().draw_textured(frame, draw, indices, texture, palette, uv_scale, opaque_rows, lowest_alpha, cutout, from_target, black);
}

/// One white texel, its texture in the frame pool. None: no room.
fn white_texture() -> Option<gxm::Texture> {
    let texels = frame_pool_alloc(32, 64) as *mut [u32; 8];
    if texels.is_null() {
        return None;
    }
    let mut texture = gxm::Texture { control_words: [0; 4] };
    // Safe: 32 bytes of the frame pool, ours this frame, GPU-readable.
    unsafe {
        texels.write([!0; 8]);
        gxm::sceGxmTextureInitLinear(&mut texture, texels as *const c_void, gxm::TEXTURE_FORMAT_U8U8U8U8_ABGR, 1, 1, 0);
    }
    Some(texture)
}

/// Raw untextured `draw` (core `recorder::RAW_UNTEXTURED`): drawn as a
/// textured raw draw of a white texture, so with the raw programs (the
/// textured ones' alpha test, fog, frame-read blends) and the textured raw
/// draws' own depth arithmetic. The GE's untextured colour is the vertex
/// colour; modulated by white (1.0, exact in the precise programs) it stays
/// that. The texture index lies past the frame's textures (no texture of the
/// frame is asked); the texels are 8 white ones in the frame pool, the same
/// for the whole scene.
pub fn draw_raw_colored(frame: &Frame, draw: &Draw, indices: DrawIndices) {
    let Some((textured, white)) = on_white(draw) else {
        return; // the frame pool is full
    };
    stats().raw_colored_draws += 1;
    draws().draw_textured(frame, &textured, indices, &white, null(), [1.0, 1.0], ALL_ROWS_OPAQUE, 0xFF, false, false, None);
}

/// `draw` with a white texture, and that. None: no room.
fn on_white(draw: &Draw) -> Option<(Draw, TextureObject)> {
    let white = draws().white.or_else(white_texture)?;
    draws().white = Some(white);
    Some((Draw { flags: draw.flags | draw_flags::TEXTURED, texture: u32::MAX, ..*draw }, TextureObject::view(white)))
}

/// Whether the settings let any draw go straight to its programs
/// (`Draws::goes_straight`). Asked once a scene: where a filter of ours is on
/// every raw draw would try the short way in vain (Phantasy Star Portable's
/// fight: 0.5 ms).
pub fn any_goes_straight() -> bool {
    [memos::STRAIGHT, memos::LOOK, memos::NO_FILTER, memos::NEAR_AGAIN].into_iter().all(draw_memo) && !nativeres_core::ge_grid::asks_textures()
}

/// Raw `draw`, with none of its state set yet, the short way
/// (`Draws::draw_straight`). `texture`: its texture, color table, opaque rows
/// and lowest alpha (as `draw_textured`'s); None: untextured. False: nothing
/// drawn, it has to go the long way.
pub fn draw_straight(frame: &Frame, draw: &Draw, indices: DrawIndices, texture: Option<(&TextureObject, *const c_void, u16, u8)>) -> bool {
    if let Some((texture, palette, opaque_rows, lowest_alpha)) = texture {
        return draws().draw_straight(frame, draw, indices, texture, palette, opaque_rows, lowest_alpha);
    }
    let drawn = on_white(draw).is_some_and(|(textured, white)| draws().draw_straight(frame, &textured, indices, &white, null(), ALL_ROWS_OPAQUE, 0xFF));
    stats().raw_colored_draws += drawn as u32;
    drawn
}

/// The next `draw_textured` adds a glow buffer onto the screen that may hold
/// light in the tiles `lit` only.
pub fn glow_tiles(lit: Tiles) {
    draws().lit_tiles = Some(lit);
}

/// The next `draw_textured` (`draw`) is a pass that shows in the tiles of
/// `pass` only. `drawn_marked` after it: whether it was drawn so.
pub fn draw_marked(pass: MarkPass) {
    draws().marked = Some(pass);
}

/// True if the pass handed to `draw_marked` was drawn by its tiles.
pub fn drawn_marked() -> bool {
    draws().marked.take().is_none()
}

/// Untextured draw `draw` of `frame` (its indices: `indices`), in `part`'s
/// tiles of the screen only, if any (core `stencil_tiles`). Inside a target scene.
pub fn draw_colored(frame: &Frame, draw: &Draw, indices: DrawIndices, part: Option<Part>) {
    draws().draw_colored(frame, draw, indices, part);
}

/// Whether this frame's stencil tests can go by tile (core `stencil_tiles`):
/// both programs made, the region clip free.
pub fn can_draw_part() -> bool {
    let draws = draws();
    GPU_CLIP_ROWS.load(Ordering::Relaxed) <= 0
        && [stencil_tiles::UNTESTED, ReadVariant::Generic].iter().all(|&variant| draws.programs.read_program(false, false, variant).is_some())
}

/// Draw `draw` of `frame` (its indices: `indices`) for its depths alone (core `hidden_draws`
/// depth-only), after `draw_state`. Inside a target scene.
pub fn draw_depth_only(frame: &Frame, draw: &Draw, indices: DrawIndices) {
    draws().draw_depth_only(frame, draw, indices);
}

/// Writes depth `depth` into the tiles `tiles` of the screen's target, before
/// a draw's `draw_state` (core `covered_tiles`). Inside its scene. False: no
/// room, nothing written.
pub fn fill_depth(tiles: &TileRect, depth: f32) -> bool {
    draws().fill_depth(tiles, depth)
}

/// After a frame's draws: the GPU tests (index, mip, shade, depth only;
/// profiling builds only, they are ~6 KiB) and the alpha log.
pub fn draw_tests() {
    let draws = draws();
    if nativeres_core::bench::INSTRUMENTED {
        draws.run_gpu_tests();
    }
    nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::GpuLab, draws.target_size.0, draws.target_size.1);
    if ALPHA_LOG.load(Ordering::Relaxed) != 0 {
        draws.write_alpha_log();
        ALPHA_LOG.store(0, Ordering::Relaxed);
    }
}

/// Before the target scene ends: GXM's defaults again, which Adrenaline's vita2d draws
/// with (all at z 0.5, no depth test, no culling, no clip).
pub fn end_draws() {
    let draws = draws();
    draws.use_default_viewport();
    draws.set_depth_bias([0, 0]);
    draws.clip_none();
    // Safe: display thread only.
    let ring = unsafe { CLIP_RING.get() };
    ring.scene = ring.scene.wrapping_add(1);
    draws.set_depth(gxm::DEPTH_FUNC_ALWAYS, gxm::DEPTH_WRITE_ENABLED);
    draws.set_cull(gxm::CULL_NONE);
}

/// The lod_bias field sceGxmTextureInitLinear left (the mip test reports it).
pub fn mip_test_default_bias() -> u32 {
    MIP_TEST_DEFAULT_BIAS.load(Ordering::Relaxed)
}

/// Makes our programs now (once; after that only a flag is read), which
/// tells the capture that the GPU transform is ready
/// (`capture::GPU_TRANSFORM_READY`), so the arenas follow. Called as soon as
/// the renderer is on, before any frame is drawn: made at the first drawn
/// frame instead, a renderer switched on in a heavy scene never got there
/// (MTX's paused race, 10,342 draws: without the GPU transform the capture
/// recorded every draw on the CPU, ~92 ms per frame, every GE sync timed
/// out and every frame was dropped as torn, 602 of 602).
pub fn make_programs() {
    let draws = draws();
    draws.programs.textured_ready();
    // Uniform buffer 1 (the scissor's clip distances) bound before any
    // program reads it; the textured programs' `uGeGrid` likewise.
    draws.state.clip_slot = None;
    draws.bind_clip_slot(0);
    draws.state.ge_grid = None;
    draws.bind_ge_grid_off();
}

/// The scissor clip slot holding `planes`: one that has them already, or
/// the one unused longest, if no scene of the last `CLIP_SLOT_SCENES` bound
/// it (the GPU may not have read it yet); None: all in use.
fn clip_slot_for(planes: &nativeres_core::scissor::ClipPlanes) -> Option<usize> {
    let slots = basic_programs::scissor_slots();
    if slots.is_null() {
        return None;
    }
    // Safe: display thread only.
    let ring = unsafe { CLIP_RING.get() };
    let mut oldest = 1;
    for slot in 1..CLIP_SLOTS {
        // Safe: inside the slots (`SCISSOR_SLOTS`).
        if unsafe { *slots.add(slot) } == *planes {
            return Some(slot);
        }
        if ring.scene.wrapping_sub(ring.used[slot]) > ring.scene.wrapping_sub(ring.used[oldest]) {
            oldest = slot;
        }
    }
    if ring.scene.wrapping_sub(ring.used[oldest]) < CLIP_SLOT_SCENES {
        return None;
    }
    // Safe: inside the slots; no draw of the last CLIP_SLOT_SCENES scenes reads it.
    unsafe { slots.add(oldest).write(*planes) };
    Some(oldest)
}

/// Makes the arenas the capture records into (once, at the display loop's
/// first pass with the renderer on and our programs made; "vertexcache 0|1|2": 1 main memory, 2 phycont
/// with the raw arena): the raw arena not without the raw vertex program;
/// 3D sprites go raw only once their program exists; zero copy only once
/// the GPU may read PSP RAM (all in arenas.rs and capture.rs).
pub fn make_arenas(phycont: bool) {
    let draws = draws();
    if phycont {
        if !draws.programs.raw.ready() {
            render_log::line(format_args!("raw arena: no raw vertex program\n"));
        } else if arenas::make_raw_arena() != 0 {
            crate::capture::set_raw_sprites(draws.programs.sprites.ready() as u32);
            // Point lights go raw only with their programs (else the CPU lights them).
            let point = draws.programs.raw_set(RawVariant::Lit1Point, RawColor::Any).ready()
                && draws.programs.raw_set(RawVariant::Lit4Point, RawColor::Any).ready();
            nativeres_core::lighting::POINT_LIGHTS_GPU.store(point, Ordering::Relaxed);
            // Texgen from the normal the same.
            let normal_texgen = draws.programs.raw_set(RawVariant::NormalTexgen, RawColor::Any).ready();
            nativeres_core::transform::RAW_TEXGEN_NORMAL.store(normal_texgen, Ordering::Relaxed);
            crate::capture::set_zero_copy(arenas::map_psp_ram_for_gpu() as u32);
            // The index memo's corners, read in place (`index_memo`).
            crate::capture::map_index_memo_for_gpu_when(true);
            // The plugin's VRAM copy too, for `raw_arena::VRAM_DIRECT`.
            nativeres_core::raw_arena::VRAM_COPY_GPU.store(arenas::map_vram_copy_for_gpu() != 0, Ordering::Relaxed);
        }
    }
    arenas::make_vertex_arena(phycont as i32);
}
