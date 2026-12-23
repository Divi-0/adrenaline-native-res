//! Our GPU programs: registered with our shader patcher (basic_programs.rs)
//! on first use, and the fragment programs per blend mode.
//!
//! The basic programs (basic_programs.rs) take a position and texture
//! coordinates, plus one tint for the whole draw. PSP draws need more per
//! vertex. Our programs (renderer/vita/shaders/<name>.cg, embedded by
//! shaders.rs) take per vertex:
//! position with w (perspective), texture coordinates, colour and the PSP
//! fog factor. They draw all textured draws; with the colour per vertex,
//! draws that differ only in their colour (Final Fantasy's menu glyphs) can
//! be joined.
//!
//! - the textured program (nativeres_textured_v/_f.cg), with the alpha-test
//!   and FIX B variants of the fragment program;
//! - the 3D program (nativeres_3d_v.cg): the same outputs for vertices in
//!   model space (the GPU transform and lighting);
//! - the raw programs (nativeres_raw_v.cg and its variants _raw_plain_v,
//!   _raw_lit1_v, _raw_lit4_v, _raw_lit1flat_v, _raw_lit4flat_v, _raw_lit1point_v, _raw_lit4point_v,
//!   _raw_normaltexgen_v): raw PSP vertices, one patched program per
//!   PSP vertex format;
//! - the raw sprite programs (nativeres_raw_sprite_v.cg);
//! - blend programs: GXM bakes blending into the fragment program, so every
//!   blend mode a game uses needs its own; made on first use and kept.
//!
//! Display thread only (draw.rs owns the one `Programs`).

use core::ffi::c_void;
use core::mem::offset_of;
use core::ptr::{null, null_mut};

use nativeres_core::uniform_layout::{reads_parameters_of, Parameter};
use nativeres_core::blend::{BLEND_ALPHA_ONLY, BLEND_ENABLED, BLEND_FIX_B_ALPHA, BLEND_STENCIL_MASK, BLEND_WRITES_ALPHA};
use nativeres_core::frame::{FrameVertex, ReadVariant, ReadWay};
use nativeres_core::vertex::VertexFormat;

use crate::gxm::{self, PatcherId, ProgramParameter, VertexAttribute, VertexStream};
use crate::basic_programs::{self, gxp, parameter, register, resource};
use crate::raw_uniforms::RawSlots;
use crate::{render_log, shaders};

/// The PSP's blend words' FIX B value and premultiply bits: uniforms of the
/// BLEND_FIX programs, not part of a program (NATIVERES_BLEND_FIX_B_VALUES).
pub const BLEND_FIX_B_VALUES: u32 = 0x3FF << 12;

/// Which fragment program: the basic colour and texture-tint programs, our
/// textured program without and with the PSP's alpha test, and both with
/// grey FIX B blending through the alpha (BLEND_FIX).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Color,
    /// `Color` for opaque draws of one color per triangle
    /// (nativeres_color_plain_f.cg, core `flat_color`): the same pixels.
    ColorPlain,
    TextureTint,
    Textured,
    /// `Textured` for draws without fog and without a separate specular
    /// colour (nativeres_textured_flat_f.cg): the same pixels, less work.
    TexturedFlat,
    /// `TexturedFlat` with the colour times 2 x its alpha (core
    /// `blend::doubles_source_alpha`; nativeres_textured_double_f.cg); its
    /// uniform lies where the flat one's does. Not in the PSP-depth set.
    TexturedDouble,
    /// `TexturedFlat` for draws whose vertices share one colour and that
    /// need no PSP depth (nativeres_textured_const_f.cg): the colour as a
    /// uniform, the same pixels, half the work again.
    TexturedConst,
    /// `Textured` for draws whose specular part is 0 (nativeres_textured_nospec_f.cg,
    /// NO_SPECULAR; only in the PSP-depth set, and only with `Textured`'s
    /// uniform layout: draws set the same uniforms).
    TexturedNoSpec,
    TexturedTest,
    /// `TexturedTest` with the GE's alpha-test mask (nativeres_textured_testmask_f.cg,
    /// ALPHA_MASK; only in the PSP-depth set): masked tests of draws GXM blends.
    TexturedTestMask,
    TexturedFix,
    TexturedTestFix,
    /// `Textured` / `TexturedFix` with the GE's bilinear filter
    /// (nativeres_textured_(fix_)ge_f.cg, GE_FILTER): draws reading one of
    /// our targets (core `ge_filter_read`), the texture point-filtered.
    TexturedGe,
    TexturedFixGe,
}

/// Formats per program set (MTX uses a handful).
const RAW_PROGRAMS: usize = 32;
/// Blend programs kept.
const MAX_BLEND_PROGRAMS: usize = 96;

/// GE-filtered fragment programs of the PSP-depth set that may get a wide
/// sibling (`Programs::wide_program`), or the normal set's that may get one
/// with the centre texels (`Programs::magnified_program`): blend and
/// frame-read programs.
const MAX_WIDE_SIBLINGS: usize = 96;

/// Entries of `Programs::magnified_last` (a power of two).
const MAGNIFIED_LAST: usize = 16;

/// A GE_FILTER fragment program of the PSP-depth set and, made on first
/// use, the same program from its GE_WIDE twin (nativeres_x_pspwide_f:
/// two LINEAR reads of a U16x4 texture instead of four point samples),
/// with the same blending and vertex
/// program. Its uniforms are the point program's own (made only if their
/// layout is the same: `same_uniforms`), so draws set them as before.
///
/// In the normal set: a textured program and, as `wide`, the same from its
/// GE_MAGNIFIED twin (nativeres_x_magnified_f: core ge_grid's centre texels).
#[derive(Clone, Copy)]
struct WideSibling {
    point: *mut gxm::FragmentProgram,
    /// Null: not made (yet, or it couldn't be: `tried`).
    wide: *mut gxm::FragmentProgram,
    tried: bool,
    /// The same from its GE_GATHER twin (nativeres_x_pspgather_f: one gather
    /// of the texture as it is).
    gather: *mut gxm::FragmentProgram,
    gather_tried: bool,
    /// The point, wide and gather program again without the PSP depth
    /// output (`Programs::nodepth_program`; null: not made).
    nodepth: [*mut gxm::FragmentProgram; 3],
    nodepth_tried: [bool; 3],
    /// The gather program again that ends fragments of transparent texels at
    /// once (`Programs::skip_program`; null: not made).
    skip: *mut gxm::FragmentProgram,
    skip_tried: bool,
    /// In the normal set: the same with the GE's bilinear filter, without and
    /// with the centre texels (`Programs::getexel_program`; null: not made).
    getexel: [*mut gxm::FragmentProgram; 2],
    getexel_tried: [bool; 2],
    fragment_gxp: *const gxm::Program,
    vertex_gxp: *const gxm::Program,
    info: Option<gxm::BlendInfo>,
}

const NO_WIDE_SIBLING: WideSibling = WideSibling {
    point: null_mut(),
    wide: null_mut(),
    tried: false,
    gather: null_mut(),
    gather_tried: false,
    nodepth: [null_mut(); 3],
    nodepth_tried: [false; 3],
    skip: null_mut(),
    skip_tried: false,
    getexel: [null_mut(); 2],
    getexel_tried: [false; 2],
    fragment_gxp: null(),
    vertex_gxp: null(),
    info: None,
};

/// Textured blend programs that may get a SLOPE_LOD sibling
/// (`Programs::slope_program`).
const MAX_SLOPE_SIBLINGS: usize = 64;

/// A textured blend program of the normal set and, made on first use, the
/// same program from its SLOPE_LOD twin (setting `slopemip`: the GE's slope
/// level mode per pixel), with the same blending and vertex program. The
/// twin has the program's uniforms where it has them, plus uTexSize last
/// (`extends_uniforms`), so draws set the others through the program's own
/// parameters and the level constants through `tex_size`.
///
/// The alpha-test programs also get a TEXEL_SNAP twin the same way (`snap`:
/// draws on the texel grid whose triangles the GE samples off the texel's
/// centre, core texel_grid.rs `GridSampling`), uTexSize last too.
#[derive(Clone, Copy)]
struct SlopeSibling {
    point: *mut gxm::FragmentProgram,
    slope: *mut gxm::FragmentProgram,
    tex_size: *const ProgramParameter,
    tried: bool,
    fragment_gxp: *const gxm::Program,
    slope_gxp: *const gxm::Program,
    vertex_gxp: *const gxm::Program,
    info: Option<gxm::BlendInfo>,
    snap_gxp: *const gxm::Program,
    snap: *mut gxm::FragmentProgram,
    snap_tex_size: *const ProgramParameter,
    snap_tried: bool,
}

const NO_SLOPE_SIBLING: SlopeSibling = SlopeSibling {
    point: null_mut(),
    slope: null_mut(),
    tex_size: null(),
    tried: false,
    fragment_gxp: null(),
    slope_gxp: null(),
    vertex_gxp: null(),
    info: None,
    snap_gxp: null(),
    snap: null_mut(),
    snap_tex_size: null(),
    snap_tried: false,
};

/// The TEXEL_SNAP twin of textured `kind`'s program (normal set only; the
/// alpha-test programs, which also take untested draws with a range that
/// passes everything).
fn snap_gxp(kind: Kind) -> Option<*const gxm::Program> {
    Some(match kind {
        Kind::TexturedTest => gxp(&shaders::nativeres_textured_test_snap_f),
        Kind::TexturedTestFix => gxp(&shaders::nativeres_textured_test_fix_snap_f),
        _ => return None,
    })
}

/// The SLOPE_LOD twin of textured `kind`'s program (normal set only).
fn slope_gxp(kind: Kind) -> Option<*const gxm::Program> {
    Some(match kind {
        Kind::Textured => gxp(&shaders::nativeres_textured_slope_f),
        Kind::TexturedFlat => gxp(&shaders::nativeres_textured_flat_slope_f),
        Kind::TexturedTest => gxp(&shaders::nativeres_textured_test_slope_f),
        Kind::TexturedFix => gxp(&shaders::nativeres_textured_fix_slope_f),
        Kind::TexturedTestFix => gxp(&shaders::nativeres_textured_test_fix_slope_f),
        _ => return None,
    })
}

/// True if program `b` has every parameter of program `a` as `a` has it
/// (`same_uniforms`' test, by name) and one more, named `extra` (with its
/// 0): uniforms set through the parameters of `a` land where `b` reads them.
/// (`extra` in a buffer of its own adds an unnamed parameter for the buffer.)
fn extends_uniforms(a: *const gxm::Program, b: *const gxm::Program, extra: &[u8]) -> bool {
    if a.is_null() || b.is_null() {
        return false; // (a packed program that couldn't be unpacked)
    }
    // Safe: checked programs; parameters and names come from them.
    unsafe {
        let count = gxm::sceGxmProgramGetParameterCount(a);
        let added = gxm::sceGxmProgramFindParameterByName(b, extra.as_ptr());
        if added.is_null() {
            return false;
        }
        let of_b = gxm::sceGxmProgramGetParameterCount(b);
        let buffers = (0..of_b).filter(|&index| {
            let p = gxm::sceGxmProgramGetParameter(b, index);
            !p.is_null() && gxm::sceGxmProgramParameterGetCategory(p) == gxm::PARAMETER_CATEGORY_UNIFORM_BUFFER
        });
        if of_b != count + 1 + buffers.count() as u32 {
            return false;
        }
        (0..count).all(|index| {
            let p = gxm::sceGxmProgramGetParameter(a, index);
            if p.is_null() {
                return false;
            }
            let q = gxm::sceGxmProgramFindParameterByName(b, gxm::sceGxmProgramParameterGetName(p));
            !q.is_null()
                && gxm::sceGxmProgramParameterGetCategory(p) == gxm::sceGxmProgramParameterGetCategory(q)
                && gxm::sceGxmProgramParameterGetResourceIndex(p) == gxm::sceGxmProgramParameterGetResourceIndex(q)
                && gxm::sceGxmProgramParameterGetContainerIndex(p) == gxm::sceGxmProgramParameterGetContainerIndex(q)
                && gxm::sceGxmProgramParameterGetComponentCount(p) == gxm::sceGxmProgramParameterGetComponentCount(q)
                && gxm::sceGxmProgramParameterGetArraySize(p) == gxm::sceGxmProgramParameterGetArraySize(q)
        })
    }
}

/// The parameters of program `program`, for core `reads_parameters_of`.
///
/// # Safety
/// `program` is a checked program.
unsafe fn parameters_of(program: *const gxm::Program) -> impl Iterator<Item = Option<Parameter<'static>>> + Clone {
    (0..gxm::sceGxmProgramGetParameterCount(program)).map(move |index| {
        let p = gxm::sceGxmProgramGetParameter(program, index);
        if p.is_null() {
            return None;
        }
        // (A uniform buffer's own entry has no name.)
        let name = gxm::sceGxmProgramParameterGetName(p);
        Some(Parameter {
            name: (!name.is_null()).then(|| core::ffi::CStr::from_ptr(name as *const _).to_bytes()),
            category: gxm::sceGxmProgramParameterGetCategory(p),
            components: gxm::sceGxmProgramParameterGetComponentCount(p),
            container: gxm::sceGxmProgramParameterGetContainerIndex(p),
            array: gxm::sceGxmProgramParameterGetArraySize(p),
            index: gxm::sceGxmProgramParameterGetResourceIndex(p),
        })
    })
}

/// True if program `b` has a default uniform buffer of program `a`'s size and
/// reads every parameter where `a` has it (names, kinds, places, sizes):
/// uniforms set through the parameters of `a` land where `b` reads them.
fn same_uniforms(a: *const gxm::Program, b: *const gxm::Program) -> bool {
    if a.is_null() || b.is_null() {
        return false; // (a packed program that couldn't be unpacked)
    }
    // Safe: checked programs; parameters and names come from them.
    unsafe {
        gxm::sceGxmProgramGetDefaultUniformBufferSize(a) == gxm::sceGxmProgramGetDefaultUniformBufferSize(b)
            && reads_parameters_of(parameters_of(b), parameters_of(a))
    }
}

/// `same_uniforms` for program `b` that also reads a texture `a` doesn't:
/// sampler `extra` on texture unit 1.
fn adds_sampler(a: *const gxm::Program, b: *const gxm::Program, extra: &core::ffi::CStr) -> bool {
    if a.is_null() || b.is_null() {
        return false; // (a packed program that couldn't be unpacked)
    }
    // Safe: checked programs; parameters and names come from them.
    unsafe {
        let is_extra = |p: &Option<Parameter>| p.as_ref().is_some_and(|p| p.name == Some(extra.to_bytes()));
        gxm::sceGxmProgramGetDefaultUniformBufferSize(a) == gxm::sceGxmProgramGetDefaultUniformBufferSize(b)
            && parameters_of(b).any(|p| is_extra(&p) && p.is_some_and(|p| p.index == 1))
            && reads_parameters_of(parameters_of(b).filter(|p| !is_extra(p)), parameters_of(a))
    }
}

/// Where `format` is in `formats`. Looked up for every raw draw: as an
/// iterator search, LLVM vectorized it into NEON compares whose results went
/// back to ARM registers lane by lane (slow on the Cortex-A9; a set has a
/// handful of formats). Volatile reads keep it a plain loop.
fn find_format(formats: &[u32], format: u32) -> Option<usize> {
    // Safe: plain reads of valid elements.
    (0..formats.len()).find(|&index| unsafe { core::ptr::read_volatile(&formats[index]) } == format)
}

fn attribute(stream: u16, offset: u32, format: u8, count: u8, parameter: *const ProgramParameter) -> VertexAttribute {
    VertexAttribute { stream_index: stream, offset: offset as u16, format, component_count: count, register_index: resource(parameter) }
}

/// Makes a vertex program from registered program `id`; null if it fails
/// (logged with `what`).
fn vertex_program(id: PatcherId, attributes: &[VertexAttribute], streams: &[VertexStream], what: core::fmt::Arguments) -> *mut c_void {
    match basic_programs::vertex_program(id, attributes, streams) {
        Ok(program) => program,
        Err(result) => {
            render_log::line(format_args!("{}: vertex program {:08x}
", what, result));
            null_mut()
        }
    }
}

/// The textured, 3D and fragment variants' parameters.
pub struct Textured {
    tried: bool,
    vertex_id: PatcherId,
    fragment_id: PatcherId,
    pub vertex: *mut gxm::VertexProgram,
    pub wvp: *const ProgramParameter,
    /// uDepthFar: which end of the PSP depth is far for the draw (1: 65535,
    /// -1: 0), see nativeres_textured_v.cg; draw.rs `set_textured_depth_far`.
    pub depth_far: *const ProgramParameter,
    pub fog_and_scale: *const ProgramParameter,
    /// uTexSize of the textured, flat, alpha-test and BLEND_FIX programs:
    /// set only where the program filters as the GE (`GeTexel`: the
    /// PSP-depth set's twins, core game_quirks.rs `PSP_DEPTH_GAMES`), else null.
    pub tex_size: *const ProgramParameter,
    pub tex_size_flat: *const ProgramParameter,
    pub tex_size_test: *const ProgramParameter,
    pub tex_size_fix: *const ProgramParameter,
    pub tex_size_test_fix: *const ProgramParameter,
    pub tex_size_test_mask: *const ProgramParameter,
    /// nativeres_textured_flat_f.cg: without fog and specular.
    pub have_flat: bool,
    fragment_flat_id: PatcherId,
    /// nativeres_textured_double_f.cg (`Kind::TexturedDouble`).
    pub have_double: bool,
    fragment_double_id: PatcherId,
    /// nativeres_textured_nospec_f.cg: without the specular part; its
    /// uniforms are `fog_and_scale` and `tex_size` (the same layout).
    pub have_nospec: bool,
    fragment_nospec_id: PatcherId,
    pub fog_and_scale_flat: *const ProgramParameter,
    /// nativeres_textured_const_f.cg: one vertex colour (uTint), no PSP depth.
    pub have_const: bool,
    fragment_const_id: PatcherId,
    pub tint_const: *const ProgramParameter,
    pub tex_size_const: *const ProgramParameter,
    /// nativeres_textured_test_f.cg: the fragment program with the alpha test.
    pub have_test: bool,
    fragment_test_id: PatcherId,
    pub fog_and_scale_test: *const ProgramParameter,
    pub alpha_test: *const ProgramParameter,
    /// nativeres_textured_testmask_f.cg: the alpha test on the alpha ANDed
    /// with the GE's mask (uAlphaTest.w); the PSP-depth set only.
    pub have_test_mask: bool,
    fragment_test_mask_id: PatcherId,
    pub fog_and_scale_test_mask: *const ProgramParameter,
    pub alpha_test_mask: *const ProgramParameter,
    /// nativeres_textured_(test_)fix_f.cg: grey FIX B blending through the alpha.
    pub have_fix: bool,
    fragment_fix_id: PatcherId,
    fragment_test_fix_id: PatcherId,
    pub fog_and_scale_fix: *const ProgramParameter,
    pub blend_fix: *const ProgramParameter,
    pub fog_and_scale_test_fix: *const ProgramParameter,
    pub alpha_test_fix: *const ProgramParameter,
    pub blend_fix_test: *const ProgramParameter,
    /// nativeres_textured_(fix_)ge_f.cg: the GE's bilinear filter (uTexSize:
    /// the texture's size and the filter, draw.rs `ge_texel_size`).
    pub have_ge: bool,
    fragment_ge_id: PatcherId,
    fragment_fix_ge_id: PatcherId,
    pub fog_and_scale_ge: *const ProgramParameter,
    pub tex_size_ge: *const ProgramParameter,
    pub fog_and_scale_fix_ge: *const ProgramParameter,
    pub blend_fix_ge: *const ProgramParameter,
    pub tex_size_fix_ge: *const ProgramParameter,
    /// nativeres_3d_v.cg; null if it couldn't be made (the capture then
    /// transforms on the CPU).
    pub vertex_3d: *mut gxm::VertexProgram,
    pub wvp_3d: *const ProgramParameter,
    pub rows_3d: *const ProgramParameter,
    pub fog_row_3d: *const ProgramParameter,
    pub viewport_3d: *const ProgramParameter,
    pub depth_3d: *const ProgramParameter,
    pub uv_scale_3d: *const ProgramParameter,
    pub normal_rows_3d: *const ProgramParameter,
    pub lights_3d: *const ProgramParameter,
}

/// Which raw program: nativeres_raw_v.cg or one of its variants (see the
/// shader's comment). Each takes the draws that need no more than it has;
/// the smaller the program, the less the GPU spends per draw and vertex.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RawVariant {
    /// Up to eight bones, lights (nativeres_raw_v.cg).
    Full,
    /// One bone, no directional lights (nativeres_raw_plain_v.cg).
    Plain,
    /// Up to four bones, no directional lights (nativeres_raw_plain4_v.cg).
    Plain4,
    /// One bone, lights (nativeres_raw_lit1_v.cg). The lit variants take
    /// only draws lit with directional lights (`lights_only`).
    Lit1,
    /// Up to four bones, lights (nativeres_raw_lit4_v.cg).
    Lit4,
    /// `Lit1` / `Lit4` for flat light sets: specular coefficient <= 0 and
    /// at most three lights (nativeres_raw_lit1flat_v.cg, _lit4flat_v.cg;
    /// draw.rs `flat_lights`).
    Lit1Flat,
    Lit4Flat,
    /// `Lit1` / `Lit4` for light sets with point lights
    /// (nativeres_raw_lit1point_v.cg, _lit4point_v.cg: uLights[26]; generic
    /// colour only, no fixed-colour programs: few vertices, little memory).
    Lit1Point,
    Lit4Point,
    /// `Plain` with texture coordinates from the vertex's normal (core
    /// `RawColors::texgen_from_normal`; nativeres_raw_normaltexgen_v.cg:
    /// uTexgenV, aNormal instead of aTexcoord; generic colour only, no
    /// PSP-depth twin).
    NormalTexgen,
}

impl RawVariant {
    /// The most bones (skinning weights) the program takes.
    pub fn bones(self) -> u32 {
        match self {
            RawVariant::Full => 8,
            RawVariant::Plain4 | RawVariant::Lit4 | RawVariant::Lit4Flat | RawVariant::Lit4Point => 4,
            RawVariant::Plain | RawVariant::Lit1 | RawVariant::Lit1Flat | RawVariant::Lit1Point | RawVariant::NormalTexgen => 1,
        }
    }

    /// Whether the program lights with directional lights (uLights, aNormal).
    pub fn lights(self) -> bool {
        !matches!(self, RawVariant::Plain | RawVariant::Plain4 | RawVariant::NormalTexgen)
    }

    /// Whether the program takes only draws lit with directional lights
    /// (nativeres_raw_v.cg RAW_LIGHTS_ONLY: without the unlit colour rules,
    /// so without uAmbient, uEmissive, uScale).
    pub fn lights_only(self) -> bool {
        self.lights() && self != RawVariant::Full
    }

    fn label(self) -> &'static str {
        match self {
            RawVariant::Full => "",
            RawVariant::Plain => " (plain)",
            RawVariant::Plain4 => " (plain, four bones)",
            RawVariant::Lit1 => " (lit, one bone)",
            RawVariant::Lit4 => " (lit, four bones)",
            RawVariant::Lit1Flat => " (flat lights, one bone)",
            RawVariant::Lit4Flat => " (flat lights, four bones)",
            RawVariant::Lit1Point => " (point lights, one bone)",
            RawVariant::Lit4Point => " (point lights, four bones)",
            RawVariant::NormalTexgen => " (normal texgen)",
        }
    }

    /// The place among the variants with fixed-colour programs
    /// (`fixed_raw_sets`); None for those with the generic colour only.
    pub fn fixed_index(self) -> Option<usize> {
        match self {
            RawVariant::Full | RawVariant::Lit1Point | RawVariant::Lit4Point | RawVariant::NormalTexgen => None,
            RawVariant::Plain => Some(0),
            RawVariant::Plain4 => Some(1),
            RawVariant::Lit1 => Some(2),
            RawVariant::Lit4 => Some(3),
            RawVariant::Lit1Flat => Some(4),
            RawVariant::Lit4Flat => Some(5),
        }
    }

    /// The same program for a flat light set (`Lit1Flat` / `Lit4Flat`);
    /// the others as they are.
    pub fn flat(self) -> RawVariant {
        match self {
            RawVariant::Lit1 => RawVariant::Lit1Flat,
            RawVariant::Lit4 => RawVariant::Lit4Flat,
            other => other,
        }
    }

    /// The program for a light set with point lights (`Lit1Point` /
    /// `Lit4Point`) of a lit variant (core `LightingRegisters::raw_ready`
    /// lets only draws of up to four bones have them); the others as they are.
    pub fn point(self) -> RawVariant {
        match self {
            RawVariant::Lit1 | RawVariant::Lit1Flat => RawVariant::Lit1Point,
            RawVariant::Lit4 | RawVariant::Lit4Flat | RawVariant::Full => RawVariant::Lit4Point,
            other => other,
        }
    }

    /// Whether the program reads the point lights' part of a light set
    /// (`GpuLights::light_ambient`: all of it; the others read
    /// `DIRECTIONAL_LIGHT_FLOATS`).
    pub fn point_lights(self) -> bool {
        matches!(self, RawVariant::Lit1Point | RawVariant::Lit4Point)
    }
}

/// A raw program's vertex colour format (VERTEX_TYPE bits 2-4): any (the
/// program decodes all, by uFormat.y) or one fixed (nativeres_raw_v.cg
/// RAW_COLOR_*: only that format's decode and attribute, 50-70 fewer
/// instructions per vertex, 2026-11-18). The full program is always `Any`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RawColor {
    Any,
    /// No vertex colour (the material colour; also the unused field values 1-3).
    Material,
    Bits5650,
    Bits5551,
    Bits4444,
    Bits8888,
}

/// The fixed colour formats per variant (`Programs::raw_fixed`).
const FIXED_COLORS: usize = 5;
/// The variants with fixed-colour programs (all but the full one).
const FIXED_VARIANTS: usize = 6;

impl RawColor {
    /// The fixed colour format of VERTEX_TYPE `format`.
    pub fn of_format(format: u32) -> RawColor {
        match (format >> 2) & 7 {
            4 => RawColor::Bits5650,
            5 => RawColor::Bits5551,
            6 => RawColor::Bits4444,
            7 => RawColor::Bits8888,
            _ => RawColor::Material,
        }
    }

    /// Whether a program of `variant` with this colour format reads
    /// uMaterial: not a lit-only one for a vertex colour format (its
    /// lighting takes the vertex colour, and it has no unlit rules).
    fn uses_material(self, variant: RawVariant) -> bool {
        !variant.lights_only() || matches!(self, RawColor::Any | RawColor::Material)
    }

    /// Whether the program reads the two bytes of a 16-bit colour (aColorBytes).
    fn reads_bytes(self) -> bool {
        matches!(self, RawColor::Any | RawColor::Bits5650 | RawColor::Bits5551 | RawColor::Bits4444)
    }

    /// Whether the program reads an 8888 colour (aColor32).
    fn reads_32(self) -> bool {
        matches!(self, RawColor::Any | RawColor::Bits8888)
    }

    /// The place among the fixed formats (`FIXED_COLORS`); None for `Any`.
    fn fixed_index(self) -> Option<usize> {
        match self {
            RawColor::Any => None,
            RawColor::Material => Some(0),
            RawColor::Bits5650 => Some(1),
            RawColor::Bits5551 => Some(2),
            RawColor::Bits4444 => Some(3),
            RawColor::Bits8888 => Some(4),
        }
    }

    fn label(self) -> &'static str {
        match self {
            RawColor::Any => "",
            RawColor::Material => " [no colour]",
            RawColor::Bits5650 => " [5650]",
            RawColor::Bits5551 => " [5551]",
            RawColor::Bits4444 => " [4444]",
            RawColor::Bits8888 => " [8888]",
        }
    }
}

/// The compiled program of `variant` with colour format `color` (the full
/// program has only the generic one).
fn raw_gxp(variant: RawVariant, color: RawColor) -> *const gxm::Program {
    use RawColor::*;
    use RawVariant::*;
    match (variant, color) {
        (Full, _) => gxp(&shaders::nativeres_raw_v),
        (Lit1Point, _) => gxp(&shaders::nativeres_raw_lit1point_v),
        (Lit4Point, _) => gxp(&shaders::nativeres_raw_lit4point_v),
        (NormalTexgen, _) => gxp(&shaders::nativeres_raw_normaltexgen_v),
        (Plain, Any) => gxp(&shaders::nativeres_raw_plain_v),
        (Plain, Material) => gxp(&shaders::nativeres_raw_plain_none_v),
        (Plain, Bits5650) => gxp(&shaders::nativeres_raw_plain_5650_v),
        (Plain, Bits5551) => gxp(&shaders::nativeres_raw_plain_5551_v),
        (Plain, Bits4444) => gxp(&shaders::nativeres_raw_plain_4444_v),
        (Plain, Bits8888) => gxp(&shaders::nativeres_raw_plain_8888_v),
        (Plain4, Any) => gxp(&shaders::nativeres_raw_plain4_v),
        (Plain4, Material) => gxp(&shaders::nativeres_raw_plain4_none_v),
        (Plain4, Bits5650) => gxp(&shaders::nativeres_raw_plain4_5650_v),
        (Plain4, Bits5551) => gxp(&shaders::nativeres_raw_plain4_5551_v),
        (Plain4, Bits4444) => gxp(&shaders::nativeres_raw_plain4_4444_v),
        (Plain4, Bits8888) => gxp(&shaders::nativeres_raw_plain4_8888_v),
        (Lit1, Any) => gxp(&shaders::nativeres_raw_lit1_v),
        (Lit1, Material) => gxp(&shaders::nativeres_raw_lit1_none_v),
        (Lit1, Bits5650) => gxp(&shaders::nativeres_raw_lit1_5650_v),
        (Lit1, Bits5551) => gxp(&shaders::nativeres_raw_lit1_5551_v),
        (Lit1, Bits4444) => gxp(&shaders::nativeres_raw_lit1_4444_v),
        (Lit1, Bits8888) => gxp(&shaders::nativeres_raw_lit1_8888_v),
        (Lit4, Any) => gxp(&shaders::nativeres_raw_lit4_v),
        (Lit4, Material) => gxp(&shaders::nativeres_raw_lit4_none_v),
        (Lit4, Bits5650) => gxp(&shaders::nativeres_raw_lit4_5650_v),
        (Lit4, Bits5551) => gxp(&shaders::nativeres_raw_lit4_5551_v),
        (Lit4, Bits4444) => gxp(&shaders::nativeres_raw_lit4_4444_v),
        (Lit4, Bits8888) => gxp(&shaders::nativeres_raw_lit4_8888_v),
        (Lit1Flat, Any) => gxp(&shaders::nativeres_raw_lit1flat_v),
        (Lit1Flat, Material) => gxp(&shaders::nativeres_raw_lit1flat_none_v),
        (Lit1Flat, Bits5650) => gxp(&shaders::nativeres_raw_lit1flat_5650_v),
        (Lit1Flat, Bits5551) => gxp(&shaders::nativeres_raw_lit1flat_5551_v),
        (Lit1Flat, Bits4444) => gxp(&shaders::nativeres_raw_lit1flat_4444_v),
        (Lit1Flat, Bits8888) => gxp(&shaders::nativeres_raw_lit1flat_8888_v),
        (Lit4Flat, Any) => gxp(&shaders::nativeres_raw_lit4flat_v),
        (Lit4Flat, Material) => gxp(&shaders::nativeres_raw_lit4flat_none_v),
        (Lit4Flat, Bits5650) => gxp(&shaders::nativeres_raw_lit4flat_5650_v),
        (Lit4Flat, Bits5551) => gxp(&shaders::nativeres_raw_lit4flat_5551_v),
        (Lit4Flat, Bits4444) => gxp(&shaders::nativeres_raw_lit4flat_4444_v),
        (Lit4Flat, Bits8888) => gxp(&shaders::nativeres_raw_lit4flat_8888_v),
    }
}

/// The fixed-colour raw sets in `Programs::raw_fixed`'s order: per variant
/// (`RawVariant::fixed_index`) its five colour formats.
const fn fixed_raw_sets() -> [RawSet; FIXED_VARIANTS * FIXED_COLORS] {
    let mut sets = [const { RawSet::new(RawVariant::Full, RawColor::Any) }; FIXED_VARIANTS * FIXED_COLORS];
    let mut i = 0;
    while i < sets.len() {
        sets[i] = fixed_raw_set(i);
        i += 1;
    }
    sets
}

/// Entry `i` of `fixed_raw_sets`.
const fn fixed_raw_set(i: usize) -> RawSet {
    const VARIANTS: [RawVariant; FIXED_VARIANTS] = [
        RawVariant::Plain,
        RawVariant::Plain4,
        RawVariant::Lit1,
        RawVariant::Lit4,
        RawVariant::Lit1Flat,
        RawVariant::Lit4Flat,
    ];
    const COLORS: [RawColor; FIXED_COLORS] =
        [RawColor::Material, RawColor::Bits5650, RawColor::Bits5551, RawColor::Bits4444, RawColor::Bits8888];
    RawSet::new(VARIANTS[i / FIXED_COLORS], COLORS[i % FIXED_COLORS])
}

/// A raw program's name in the log: variant and colour format.
struct Label(RawVariant, RawColor);

impl core::fmt::Display for Label {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        f.write_str(self.0.label())?;
        f.write_str(self.1.label())
    }
}

/// A raw program (nativeres_raw_v.cg or a variant) and its programs per PSP
/// vertex format.
pub struct RawSet {
    pub variant: RawVariant,
    pub color: RawColor,
    tried: bool,
    ready: bool,
    id: PatcherId,
    position: *const ProgramParameter,
    texcoord: *const ProgramParameter,
    color_bytes: *const ProgramParameter,
    color32: *const ProgramParameter,
    normal: *const ProgramParameter,
    weights0: *const ProgramParameter,
    weights1: *const ProgramParameter,
    /// The one-bone programs' first weight (aWeight).
    weight: *const ProgramParameter,
    pub uniforms: RawUniforms,
    pub lights: *const ProgramParameter,
    pub skin: *const ProgramParameter,
    pub bones: *const ProgramParameter,
    pub scale: *const ProgramParameter,
    /// uTexgenV (`RawVariant::NormalTexgen` only, else null).
    pub texgen_v: *const ProgramParameter,
    /// Where all of these lie, for direct writes (None: through the library).
    pub slots: Option<RawSlots>,
    formats: [u32; RAW_PROGRAMS],
    programs: [*mut gxm::VertexProgram; RAW_PROGRAMS],
    count: usize,
}

/// The uniforms the raw and sprite programs share (same names).
#[derive(Clone, Copy)]
pub struct RawUniforms {
    pub wvp: *const ProgramParameter,
    pub world: *const ProgramParameter,
    pub view: *const ProgramParameter,
    pub projection: *const ProgramParameter,
    pub fog: *const ProgramParameter,
    pub viewport: *const ProgramParameter,
    pub uv_scale: *const ProgramParameter,
    pub format: *const ProgramParameter,
    pub raw_uv: *const ProgramParameter,
    pub material: *const ProgramParameter,
    pub ambient: *const ProgramParameter,
    pub emissive: *const ProgramParameter,
    pub colors: *const ProgramParameter,
    /// uDepth: the camera's depth centre and scale (`RawCamera::depth`), for
    /// the PSP depth the fragment programs write (nativeres_textured_f.cg).
    pub depth: *const ProgramParameter,
    /// uGeZ, uGeW, uGeDepth: the GE's own depth arithmetic (GE_DEPTH twins,
    /// nativeres_raw_v.cg; draw.rs `ge_depth_uniforms`); null in the others.
    pub ge_z: *const ProgramParameter,
    pub ge_w: *const ProgramParameter,
    pub ge_depth: *const ProgramParameter,
}

impl RawUniforms {
    const NONE: RawUniforms = RawUniforms {
        wvp: null(),
        world: null(),
        view: null(),
        projection: null(),
        fog: null(),
        viewport: null(),
        uv_scale: null(),
        format: null(),
        raw_uv: null(),
        material: null(),
        ambient: null(),
        emissive: null(),
        colors: null(),
        depth: null(),
        ge_z: null(),
        ge_w: null(),
        ge_depth: null(),
    };

    fn find(program: *const gxm::Program) -> RawUniforms {
        RawUniforms {
            wvp: parameter(program, b"wvp\0"),
            world: parameter(program, b"uWorld\0"),
            view: parameter(program, b"uView\0"),
            projection: parameter(program, b"uProj\0"),
            fog: parameter(program, b"uFog\0"),
            viewport: parameter(program, b"uViewport\0"),
            uv_scale: parameter(program, b"uUvScale\0"),
            format: parameter(program, b"uFormat\0"),
            raw_uv: parameter(program, b"uRawUv\0"),
            material: parameter(program, b"uMaterial\0"),
            ambient: parameter(program, b"uAmbient\0"),
            emissive: parameter(program, b"uEmissive\0"),
            colors: parameter(program, b"uColors\0"),
            depth: parameter(program, b"uDepth\0"),
            ge_z: parameter(program, b"uGeZ\0"),
            ge_w: parameter(program, b"uGeW\0"),
            ge_depth: parameter(program, b"uGeDepth\0"),
        }
    }

    /// All found but the unlit colour rules' uAmbient and uEmissive (the
    /// lit-only raw programs have none: `unlit_rules_found`) and uMaterial
    /// (not in lit-only programs for a vertex colour format: `RawColor::uses_material`).
    fn all_found(&self) -> bool {
        [
            self.wvp,
            self.world,
            self.view,
            self.projection,
            self.fog,
            self.viewport,
            self.uv_scale,
            self.format,
            self.raw_uv,
            self.colors,
        ]
        .iter()
        .all(|parameter| !parameter.is_null())
    }

    /// uAmbient and uEmissive found (programs with the unlit colour rules).
    fn unlit_rules_found(&self) -> bool {
        !self.ambient.is_null() && !self.emissive.is_null()
    }
}

/// The raw sprite program (nativeres_raw_sprite_v.cg) and its programs per
/// format, plus the corner table.
pub struct SpriteSet {
    tried: bool,
    ready: bool,
    id: PatcherId,
    position: *const ProgramParameter,
    texcoord: *const ProgramParameter,
    position_b: *const ProgramParameter,
    texcoord_b: *const ProgramParameter,
    color_bytes_b: *const ProgramParameter,
    color32_b: *const ProgramParameter,
    corner: *const ProgramParameter,
    /// nativeres_raw_sprite_factors_v.cg (`ReadWay::SpriteAdd`), which has
    /// no corner table of its own.
    factors: bool,
    pub uniforms: RawUniforms,
    /// Vertex k's corner number, k % 4, for every vertex number a raw window
    /// can hold (192 KiB, at least 3 bytes per vertex, two per pair: <
    /// 32768). GPU-readable, filled once.
    pub corners: *mut u8,
    formats: [u32; RAW_PROGRAMS],
    programs: [*mut gxm::VertexProgram; RAW_PROGRAMS],
    count: usize,
}

pub const SPRITE_CORNERS: usize = 32768;
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_fixed_sprite_corners: u32 = crate::sys::pages(SPRITE_CORNERS);

/// A frame-read fragment program for draws into the PSP's 16-bit
/// framebuffers (nativeres_textured_read*_f.cg, the untextured
/// nativeres_color_read*_f.cg): it reads the pixel under it, blends itself
/// and cuts the result to the target's bits as the GE does. Made without
/// GXM blending. The generic one does every blend mode (uniforms); the fast
/// ones one blend each, 5551 only (core frame.rs `read_variant`); the fast
/// "off" ones (no blending) read no frame.
pub struct ReadProgram {
    tried: bool,
    pub program: *mut gxm::FragmentProgram,
    /// Textured only (null for the untextured ones).
    pub fog_and_scale: *const ProgramParameter,
    /// The generic one and the fast tested ones only (else null).
    pub alpha_test: *const ProgramParameter,
    /// The generic one and the FIX B one (`ReadWay::FixB`), else null.
    pub blend_fix: *const ProgramParameter,
    /// uStencilTest of the FIX B one and the stencil-tested ones
    /// (`ReadVariant::Fast::stencil_test`), uStencilWrite of the 8-bit targets'
    /// stencil-writing ones (`writes_stencil`; the generic one's:
    /// `GenericUniforms`), else null.
    pub stencil_test: *const ProgramParameter,
    /// Textured ones that filter as the GE (`GeTexel`, the PSP-depth set's
    /// twins), else null.
    pub tex_size: *const ProgramParameter,
    /// Its TEXEL_SNAP twin and that one's uTexSize (`Programs::read_snap_program`).
    snap: *mut gxm::FragmentProgram,
    snap_tex_size: *const ProgramParameter,
    snap_tried: bool,
}

/// The generic frame-read programs' own parameters (`Programs::
/// generic_uniforms`; one per texturedness, kept apart so the ~200 fast
/// programs' slots stay small: the plugin's image is short of memory).
pub struct GenericUniforms {
    /// uSource, uDestination, uBlend, uMinMax, uStep, uWiden, uWidenLow,
    /// uWrite, uPath (the shader's comment), in this order.
    pub cut: [*const ProgramParameter; 9],
    /// The matrix rows (the fast dithered ones read the matrix from a
    /// texture, draw.rs `use_dither_texture`).
    pub dither: [*const ProgramParameter; 4],
    /// uStencilTest, uStencilWrite (core `blend::stencil_uniforms`). Null
    /// in programs compiled before them: stencil states are then
    /// approximated as before.
    pub stencil: [*const ProgramParameter; 2],
}

impl GenericUniforms {
    const fn new() -> GenericUniforms {
        GenericUniforms { cut: [null(); 9], dither: [null(); 4], stencil: [null(); 2] }
    }
}

/// Fast frame-read ways of the 16-bit targets (`ReadWay` up to `SpriteAdd`).
const READ_WAYS: usize = 11;

/// The 8-bit targets' ways (`wide_way`): normal, add, FIX B (any other:
/// no program).
const WIDE_WAYS: usize = 3;

/// Fast programs per texturedness (before the alpha test): 5551 (ways x
/// alpha kept or not x dithered or not), 565 (ways x dithered or not x
/// fogless or not; 565 keeps no alpha), 8-bit targets (`wide`: their ways
/// x fogless or not with the alpha kept, never dithered; then the normal
/// and the add way that write the stencil value, `writes_stencil`, each
/// fogless or not; then the normal way with the stencil test,
/// `ReadVariant::Fast::stencil_test`, fogless or not; then the normal and
/// the add way that test and write, `tests_and_writes_stencil`).
const READ_FAST_SLOTS: usize = 2 * READ_WAYS * 4 + WIDE_WAYS * 2 + 4 + 2 + 2;

/// Whether `variant` is one of the 8-bit targets' programs that write the
/// draw's stencil value as the alpha (core `wide_stencil_variant`,
/// uStencilWrite).
pub fn writes_stencil(variant: ReadVariant) -> bool {
    matches!(variant, ReadVariant::Fast { wide: true, keep_alpha: false, .. })
}

/// Whether `variant` also tests the stencil (core `wide_stencil_mark_variant`):
/// one uniform for both, uStencilTest (core `blend::stencil_mark_uniform`).
pub fn tests_and_writes_stencil(variant: ReadVariant) -> bool {
    matches!(variant, ReadVariant::Fast { wide: true, keep_alpha: false, stencil_test: true, .. })
}

/// The place of an 8-bit target's way among `WIDE_WAYS`.
fn wide_way(way: ReadWay) -> usize {
    match way {
        ReadWay::Normal => 0,
        ReadWay::Add => 1,
        _ => 2, // FixB (textured), NormalFlat (untextured)
    }
}

/// Frame-read programs (`read_index`): untextured generic + the fast ones,
/// textured the same, the fast ones also with and without the alpha test
/// (`ReadWay::Invisible` is untextured only, its textured slots stay
/// unused; most ways have programs for some targets only).
const READ_PROGRAMS: usize = READ_TEXTURED + 1 + 2 * READ_FAST_SLOTS + READ_SHORT_SLOTS + READ_WHITE_SLOTS;

/// `ReadWay::NormalWhite`: untextured, 5551, dithered only (alpha kept or
/// not), after all others in `read_index` (outside the ways' grid, which
/// would give it slots for every target and texturedness).
const READ_WHITE_SLOTS: usize = 2;

/// The textured 5551 programs without fog (core `SHORT_5551`), the alpha
/// written, before the white ones: their places (`short_slot`).
const READ_SHORT_SLOTS: usize = 8;

/// The place of the textured 5551 program without fog among
/// `READ_SHORT_SLOTS`; None: there is none for this way. (The opaque way
/// drops its alpha test; Phantasy Star Portable's 2D is tested, added or
/// blended, some of it dithered.)
fn short_slot(way: ReadWay, tested: bool, dither: bool) -> Option<usize> {
    Some(match (way, tested, dither) {
        (ReadWay::Normal, false, false) => 0,
        (ReadWay::Off, false, false) => 1,
        (ReadWay::AddWhite, ..) => 2,
        (ReadWay::Normal, true, _) => 3 + dither as usize,
        (ReadWay::Add, true, _) => 5 + dither as usize,
        (ReadWay::Off, false, true) => 7,
        _ => return None,
    })
}

/// `variant` as a program exists for it: a 5551 draw without fog of another
/// way (`short_slot`) takes the program with fog (the fog step then changes
/// nothing), and so does every one in the PSP-depth set, which has no twins
/// of the programs without it.
fn with_made_fog(tested: bool, variant: ReadVariant) -> ReadVariant {
    match variant {
        ReadVariant::Fast { way: way @ (ReadWay::Normal | ReadWay::Add | ReadWay::Off), keep_alpha, dither, green6: false, fogless: true, wide: false, stencil_test }
            if short_slot(way, tested, dither).is_none() || shaders::psp_depth() =>
        {
            ReadVariant::Fast { way, keep_alpha, dither, green6: false, fogless: false, wide: false, stencil_test }
        }
        other => other,
    }
}

/// The first textured one in `read_index` (the textured generic program).
const READ_TEXTURED: usize = 1 + READ_FAST_SLOTS;

/// The place of a frame-read program in `Programs::read`; `tested`: with
/// the alpha test (textured only; the generic one always has it).
fn read_index(textured: bool, tested: bool, variant: ReadVariant) -> usize {
    // 5551: 0..READ_WAYS * 4; 565 after them (never keeping the alpha);
    // then the 8-bit ones (never dithered).
    let fast = |way: ReadWay, keep_alpha: bool, dither: bool, green6: bool, fogless: bool, wide: bool, stencil_test: bool| {
        if stencil_test && wide && !keep_alpha {
            // `tests_and_writes_stencil`: a program per way.
            READ_WAYS * 8 + 2 * WIDE_WAYS + 6 + (wide_way(way) & 1)
        } else if stencil_test {
            // The normal way with the stencil test, fogless or not.
            READ_WAYS * 8 + 2 * WIDE_WAYS + 4 + fogless as usize
        } else if wide && !keep_alpha {
            // The stencil-writing ones (`writes_stencil`): normal, add,
            // each fogless or not.
            READ_WAYS * 8 + 2 * WIDE_WAYS + 2 * (wide_way(way) & 1) + fogless as usize
        } else if wide {
            READ_WAYS * 8 + 2 * wide_way(way) + fogless as usize
        } else if green6 {
            READ_WAYS * 4 + (2 * way as usize + dither as usize) * 2 + fogless as usize
        } else {
            (2 * way as usize + keep_alpha as usize) * 2 + dither as usize
        }
    };
    match (textured, with_made_fog(tested, variant)) {
        (true, ReadVariant::Fast { way, dither, green6: false, fogless: true, wide: false, .. }) => {
            let slot = short_slot(way, tested, dither).unwrap_or(0); // (`with_made_fog`: there is one)
            READ_PROGRAMS - READ_WHITE_SLOTS - READ_SHORT_SLOTS + slot
        }
        // Untextured dithered 5551 only (`ReadVariant::for_white_source`);
        // a textured one takes the normal program's slot (`read_gxp`).
        (false, ReadVariant::Fast { way: ReadWay::NormalWhite, keep_alpha, .. }) => READ_PROGRAMS - READ_WHITE_SLOTS + keep_alpha as usize,
        (true, ReadVariant::Fast { way: ReadWay::NormalWhite, keep_alpha, dither, green6, fogless, wide, stencil_test }) => {
            read_index(true, tested, ReadVariant::Fast { way: ReadWay::Normal, keep_alpha, dither, green6, fogless, wide, stencil_test })
        }
        (false, ReadVariant::Generic) => 0,
        (false, ReadVariant::Fast { way, keep_alpha, dither, green6, fogless, wide, stencil_test }) => {
            1 + fast(way, keep_alpha, dither, green6, fogless, wide, stencil_test)
        }
        (true, ReadVariant::Generic) => READ_TEXTURED,
        (true, ReadVariant::Fast { way, keep_alpha, dither, green6, fogless, wide, stencil_test }) => {
            READ_TEXTURED + 1 + 2 * fast(way, keep_alpha, dither, green6, fogless, wide, stencil_test) + tested as usize
        }
    }
}

/// The compiled frame-read program of `variant` (as `read_index`). The
/// "off" ones keep the alpha by GXM's colour mask: one program for both,
/// and for `ReadWay::Precut` (GXM blends).
/// The TEXEL_SNAP twin of the textured frame-read program `read_gxp` gives
/// (the generic one, the 8-bit targets' ways and the 5551 normal, off and
/// precut ways, normal set; in the PSP-depth set the SNAP-marked twins
/// without the PSP depth, `shaders::snap_twin`), or None.
/// Whether frame-read `variant` has a TEXEL_SNAP twin (`read_snap_gxp`), for
/// a draw sampled at the PSP pixel's centre (`centre`) also one of
/// `read_centre_gxp`.
pub fn has_read_snap(tested: bool, variant: ReadVariant, centre: bool) -> bool {
    read_snap_gxp(tested, variant).is_some() || (centre && read_centre_gxp(tested, variant).is_some())
}

/// The twin of a fogless 565 normal or off way that samples at the PSP
/// pixel's centre and nowhere else (TEXEL_SNAP with SNAP_CENTRE; normal set
/// only): for `GridSampling::is_centre` draws, never for one on the texel
/// grid. Need for Speed Underground Rivals draws all its 2D this way; the
/// ways it doesn't take have none.
fn read_centre_gxp(tested: bool, variant: ReadVariant) -> Option<*const gxm::Program> {
    use shaders::*;
    if shaders::psp_depth() {
        return None;
    }
    let ReadVariant::Fast { way, dither, green6: true, fogless: true, wide: false, stencil_test: false, .. } = variant else {
        return None;
    };
    Some(match (way, dither, tested) {
        (ReadWay::Normal, false, false) => gxp(&nativeres_textured_read_normal565nofogcentre_f),
        (ReadWay::Normal, true, false) => gxp(&nativeres_textured_read_normal565nofogdithercentre_f),
        (ReadWay::Normal, false, true) => gxp(&nativeres_textured_read_normal565nofogtestcentre_f),
        (ReadWay::Off | ReadWay::Precut, false, false) => gxp(&nativeres_textured_read_off565nofogcentre_f),
        (ReadWay::Off | ReadWay::Precut, true, false) => gxp(&nativeres_textured_read_off565nofogdithercentre_f),
        (ReadWay::Off | ReadWay::Precut, false, true) => gxp(&nativeres_textured_read_off565nofogtestcentre_f),
        _ => return None,
    })
}

/// The short twins (`short_snap`) and their places in `Programs::short_snaps`.
const SHORT_SNAPS: usize = 5;

/// The place of the shorter TEXEL_SNAP twin (SNAP_SHORT, fogless) of a 5551
/// way: the normal and add ones with the alpha test at the PSP pixel's centre
/// (`centre`), the opaque one at a triangle's offset from the texel's centre.
/// Phantasy Star Portable's 2D takes these; the other ways have none.
fn short_snap(tested: bool, variant: ReadVariant, centre: bool) -> Option<usize> {
    let ReadVariant::Fast { way, keep_alpha: false, dither, green6: false, wide: false, stencil_test: false, .. } = variant else {
        return None;
    };
    match (way, centre, tested, dither) {
        (ReadWay::Normal, true, true, _) => Some(dither as usize),
        (ReadWay::Add, true, true, _) => Some(2 + dither as usize),
        (ReadWay::Off, false, false, false) => Some(4),
        _ => None,
    }
}

/// Whether frame-read `variant` has a short twin (`Programs::
/// short_snap_program`) for a draw without fog; not in the PSP-depth set.
pub fn has_short_snap(tested: bool, variant: ReadVariant, centre: bool) -> bool {
    !shaders::psp_depth() && short_snap(tested, variant, centre).is_some()
}

fn read_snap_gxp(tested: bool, variant: ReadVariant) -> Option<*const gxm::Program> {
    use ReadWay::{Add, FixB, Normal, Off, Precut};
    use shaders::*;
    if shaders::psp_depth() {
        // The PSP-depth set (God of War): the program's twin without the
        // PSP depth + TEXEL_SNAP from the depth pack (marked SNAP in
        // psp_depth_twins.txt: the generic way and the 8-bit targets' normal
        // and FIX B ways its 2D panels take), with the program's own
        // uniforms; for draws without depth test only (draw.rs).
        return shaders::snap_twin(read_gxp(true, tested, variant));
    }
    let ReadVariant::Fast { way, keep_alpha, dither, green6, fogless, wide, stencil_test } = variant else {
        return Some(gxp(&nativeres_textured_read_snap_f));
    };
    // (The stencil-tested ones have none: draw.rs sends their grid draws to
    // the generic program.)
    if stencil_test {
        return None;
    }
    if !wide && !green6 && way == Normal {
        // 5551 (Monster Hunter Freedom's menu backgrounds: sprites on the grid).
        return Some(match (keep_alpha, tested, dither) {
            (false, false, false) => gxp(&nativeres_textured_read_normalsnap_f),
            (false, true, false) => gxp(&nativeres_textured_read_normaltestsnap_f),
            (true, false, false) => gxp(&nativeres_textured_read_normalkeepsnap_f),
            (true, true, false) => gxp(&nativeres_textured_read_normalkeeptestsnap_f),
            (false, false, true) => gxp(&nativeres_textured_read_normaldithersnap_f),
            (false, true, true) => gxp(&nativeres_textured_read_normaltestdithersnap_f),
            (true, false, true) => gxp(&nativeres_textured_read_normalkeepdithersnap_f),
            (true, true, true) => gxp(&nativeres_textured_read_normalkeeptestdithersnap_f),
        });
    }
    if !wide && !green6 && (way == Off || way == Precut) {
        // Opaque textures (blend and test dropped): MHF's character select.
        return Some(match (tested, dither) {
            (false, false) => gxp(&nativeres_textured_read_offsnap_f),
            (true, false) => gxp(&nativeres_textured_read_offtestsnap_f),
            (false, true) => gxp(&nativeres_textured_read_offdithersnap_f),
            (true, true) => gxp(&nativeres_textured_read_offtestdithersnap_f),
        });
    }
    // (The stencil-writing ones, `writes_stencil`, have none: draw.rs sends
    // their grid draws to the generic program.)
    if !wide || dither || green6 || !keep_alpha {
        return None;
    }
    Some(match (way, fogless, tested) {
        (Normal, false, false) => gxp(&nativeres_textured_read_normalwidekeepsnap_f),
        (Normal, false, true) => gxp(&nativeres_textured_read_normalwidekeeptestsnap_f),
        (Normal, true, false) => gxp(&nativeres_textured_read_normalwidekeepnofogsnap_f),
        (Normal, true, true) => gxp(&nativeres_textured_read_normalwidekeepnofogtestsnap_f),
        (Add, false, false) => gxp(&nativeres_textured_read_addwidekeepsnap_f),
        (Add, false, true) => gxp(&nativeres_textured_read_addwidekeeptestsnap_f),
        (Add, true, false) => gxp(&nativeres_textured_read_addwidekeepnofogsnap_f),
        (Add, true, true) => gxp(&nativeres_textured_read_addwidekeepnofogtestsnap_f),
        (FixB, _, false) => gxp(&nativeres_textured_read_fixbwidekeepsnap_f),
        _ => return None,
    })
}

fn read_gxp(textured: bool, tested: bool, variant: ReadVariant) -> *const gxm::Program {
    use ReadWay::{Add, AddWhite, FixB, Invisible, Max, Normal, NormalFlat, NormalSpecular, NormalWhite, Off, OffSpecular, One, Precut, Subtract};
    use shaders::*;
    let ReadVariant::Fast { way, keep_alpha, dither, green6, fogless, wide, stencil_test } = with_made_fog(tested, variant) else {
        return if textured { gxp(&nativeres_textured_read_f) } else { gxp(&nativeres_color_read_f) };
    };
    // The 8-bit targets' normal way with the stencil test (core
    // `wide_stencil_test_variant`): textured, the normal set only (the
    // PSP-depth set's draws take the generic program).
    if stencil_test && !keep_alpha {
        // The PSP-depth set only; the normal way's has the fog step, the add way's not.
        return match (textured && shaders::psp_depth() && wide && !tested, way, fogless) {
            (true, Normal, _) => gxp(&nativeres_textured_read_normalwidemark_f),
            (true, Add, true) => gxp(&nativeres_textured_read_addwidemarknofog_f),
            _ => null(),
        };
    }
    if stencil_test {
        if !textured || shaders::psp_depth() || !wide || !keep_alpha || way != Normal || dither || green6 {
            return null();
        }
        return match (fogless, tested) {
            (false, false) => gxp(&nativeres_textured_read_normalwidestest_f),
            (false, true) => gxp(&nativeres_textured_read_normalwidestesttest_f),
            (true, false) => gxp(&nativeres_textured_read_normalwidestestnofog_f),
            (true, true) => gxp(&nativeres_textured_read_normalwidestestnofogtest_f),
        };
    }
    // `ReadWay::NormalWhite`: untextured dithered 5551 only
    // (`for_white_source` gives it no other draw); null otherwise.
    if way == NormalWhite {
        if textured || wide || green6 || !dither {
            return null();
        }
        return if keep_alpha { gxp(&nativeres_color_read_normalwhitekeepdither_f) } else { gxp(&nativeres_color_read_normalwhitedither_f) };
    }
    // 8-bit targets (core `wide_variant`): the normal and add ways without
    // a cut, keeping the target's alpha; nothing else.
    if wide {
        if dither || green6 {
            return null();
        }
        if !keep_alpha {
            // The stencil value written (`writes_stencil`): textured. The
            // PSP-depth set has twins of the untested ones without fog only
            // (God of War's second pass over a mesh, its flames); its other
            // draws take the generic program.
            // `fogless`: for draws whose fog changes nothing (core
            // fog_proof.rs, draw.rs `fog_proven`).
            return match (textured && (!shaders::psp_depth() || (fogless && !tested)), way, fogless, tested) {
                (true, Normal, false, false) => gxp(&nativeres_textured_read_normalwidestencil_f),
                (true, Normal, false, true) => gxp(&nativeres_textured_read_normalwidestenciltest_f),
                (true, Normal, true, false) => gxp(&nativeres_textured_read_normalwidestencilnofog_f),
                (true, Normal, true, true) => gxp(&nativeres_textured_read_normalwidestencilnofogtest_f),
                (true, Add, false, false) => gxp(&nativeres_textured_read_addwidestencil_f),
                (true, Add, false, true) => gxp(&nativeres_textured_read_addwidestenciltest_f),
                (true, Add, true, false) => gxp(&nativeres_textured_read_addwidestencilnofog_f),
                (true, Add, true, true) => gxp(&nativeres_textured_read_addwidestencilnofogtest_f),
                _ => null(),
            };
        }
        let fogless = fogless && textured;
        return match (textured, way, fogless, tested) {
            (false, Normal, _, _) => gxp(&nativeres_color_read_normalwidekeep_f),
            // (An empty file until it is compiled: no such program then.)
            (false, NormalFlat, _, _) if nativeres_color_read_normalflatwidekeep_f.bytes() != 0 => gxp(&nativeres_color_read_normalflatwidekeep_f),
            (false, Add, _, _) => gxp(&nativeres_color_read_addwidekeep_f),
            (true, Normal, false, false) => gxp(&nativeres_textured_read_normalwidekeep_f),
            (true, Normal, false, true) => gxp(&nativeres_textured_read_normalwidekeeptest_f),
            (true, Normal, true, false) => gxp(&nativeres_textured_read_normalwidekeepnofog_f),
            (true, Normal, true, true) => gxp(&nativeres_textured_read_normalwidekeepnofogtest_f),
            (true, Add, false, false) => gxp(&nativeres_textured_read_addwidekeep_f),
            (true, Add, false, true) => gxp(&nativeres_textured_read_addwidekeeptest_f),
            (true, Add, true, false) => gxp(&nativeres_textured_read_addwidekeepnofog_f),
            (true, Add, true, true) => gxp(&nativeres_textured_read_addwidekeepnofogtest_f),
            // FIX B: fog included, never alpha-tested (draw.rs takes the generic one).
            (true, FixB, _, false) => gxp(&nativeres_textured_read_fixbwidekeep_f),
            _ => null(),
        };
    }
    // `ReadWay::Subtract` has one program: untextured 565 undithered
    // (`read_variant` gives it no other draw). Null: no program.
    if way == Subtract {
        return if green6 && !textured && !dither { gxp(&nativeres_color_read_subtract565_f) } else { null() };
    }
    // `ReadWay::NormalSpecular` and `OffSpecular`: textured 565 without fog,
    // undithered (`ReadVariant::with_specular` makes no other).
    if matches!(way, NormalSpecular | OffSpecular) {
        return match (green6 && fogless && textured && !dither, way, tested) {
            (true, NormalSpecular, false) => gxp(&nativeres_textured_read_normalspec565nofog_f),
            (true, NormalSpecular, true) => gxp(&nativeres_textured_read_normalspec565nofogtest_f),
            (true, _, false) => gxp(&nativeres_textured_read_offspec565nofog_f),
            (true, _, true) => gxp(&nativeres_textured_read_offspec565nofogtest_f),
            _ => null(),
        };
    }
    // `ReadWay::SpriteAdd`, alpha-tested only: raw sprites, their vertices from the program
    // with the factors (`Programs::factor_sprites`).
    if way == ReadWay::SpriteAdd {
        return if green6 && fogless && textured && !dither && tested { gxp(&nativeres_sprite_add565test_f) } else { null() };
    }
    // `ReadWay::One` has one program too: textured 565 without fog,
    // undithered, untested (draw.rs sends its tested draws to the generic one).
    if way == One {
        return if green6 && fogless && textured && !dither && !tested { gxp(&nativeres_textured_read_one565nofog_f) } else { null() };
    }
    // `ReadWay::Max`, as `One`.
    if way == Max {
        return if green6 && fogless && textured && !dither && !tested { gxp(&nativeres_textured_read_max565nofog_f) } else { null() };
    }
    if green6 && fogless && textured {
        // Textured 565 draws without fog.
        return match (way, tested, dither) {
            (Normal | Invisible, false, false) => gxp(&nativeres_textured_read_normal565nofog_f),
            (Normal | Invisible, true, false) => gxp(&nativeres_textured_read_normal565nofogtest_f),
            (Normal | Invisible, false, true) => gxp(&nativeres_textured_read_normal565nofogdither_f),
            (Normal | Invisible, true, true) => gxp(&nativeres_textured_read_normal565nofogtestdither_f),
            (Add, false, false) => gxp(&nativeres_textured_read_add565nofog_f),
            (Add, true, false) => gxp(&nativeres_textured_read_add565nofogtest_f),
            (Add, false, true) => gxp(&nativeres_textured_read_add565nofogdither_f),
            (Add, true, true) => gxp(&nativeres_textured_read_add565nofogtestdither_f),
            (Off | Precut, false, false) => gxp(&nativeres_textured_read_off565nofog_f),
            (Off | Precut, true, false) => gxp(&nativeres_textured_read_off565nofogtest_f),
            (Off | Precut, false, true) => gxp(&nativeres_textured_read_off565nofogdither_f),
            (Off | Precut, true, true) => gxp(&nativeres_textured_read_off565nofogtestdither_f),
            (Subtract | One | Max | NormalSpecular | OffSpecular | ReadWay::SpriteAdd | FixB | NormalWhite | AddWhite | NormalFlat, _, _) => null(), // above; FixB: 8-bit targets only
        };
    }
    if green6 {
        // 565 targets (no keep-alpha programs: `read_variant` never asks).
        return match (textured, way, tested, dither) {
            (false, Normal, _, false) => gxp(&nativeres_color_read_normal565_f),
            (false, Normal, _, true) => gxp(&nativeres_color_read_normal565dither_f),
            (false, Add, _, false) => gxp(&nativeres_color_read_add565_f),
            (false, Add, _, true) => gxp(&nativeres_color_read_add565dither_f),
            (false, Off | Precut, _, false) => gxp(&nativeres_color_read_off565_f),
            (false, Off | Precut, _, true) => gxp(&nativeres_color_read_off565dither_f),
            (false, Invisible, _, false) => gxp(&nativeres_color_read_invisible565_f),
            (false, Invisible, _, true) => gxp(&nativeres_color_read_invisible565dither_f),
            (true, Normal | Invisible, false, false) => gxp(&nativeres_textured_read_normal565_f),
            (true, Normal | Invisible, true, false) => gxp(&nativeres_textured_read_normal565test_f),
            (true, Normal | Invisible, false, true) => gxp(&nativeres_textured_read_normal565dither_f),
            (true, Normal | Invisible, true, true) => gxp(&nativeres_textured_read_normal565testdither_f),
            (true, Add, false, false) => gxp(&nativeres_textured_read_add565_f),
            (true, Add, true, false) => gxp(&nativeres_textured_read_add565test_f),
            (true, Add, false, true) => gxp(&nativeres_textured_read_add565dither_f),
            (true, Add, true, true) => gxp(&nativeres_textured_read_add565testdither_f),
            (true, Off | Precut, false, false) => gxp(&nativeres_textured_read_off565_f),
            (true, Off | Precut, true, false) => gxp(&nativeres_textured_read_off565test_f),
            (true, Off | Precut, false, true) => gxp(&nativeres_textured_read_off565dither_f),
            (true, Off | Precut, true, true) => gxp(&nativeres_textured_read_off565testdither_f),
            (_, Subtract | One | Max | NormalSpecular | OffSpecular | ReadWay::SpriteAdd | FixB | NormalWhite | AddWhite | NormalFlat, _, _) => null(), // above; FixB: 8-bit targets only
        };
    }
    if !textured {
        return match (way, keep_alpha, dither) {
            (Normal, false, false) => gxp(&nativeres_color_read_normal_f),
            (Normal, true, false) => gxp(&nativeres_color_read_normalkeep_f),
            (Add, false, false) => gxp(&nativeres_color_read_add_f),
            (Add, true, false) => gxp(&nativeres_color_read_addkeep_f),
            (Off | Precut, _, false) => gxp(&nativeres_color_read_off_f),
            (Normal, false, true) => gxp(&nativeres_color_read_normaldither_f),
            (Normal, true, true) => gxp(&nativeres_color_read_normalkeepdither_f),
            (Add, false, true) => gxp(&nativeres_color_read_adddither_f),
            (Add, true, true) => gxp(&nativeres_color_read_addkeepdither_f),
            (Off | Precut, _, true) => gxp(&nativeres_color_read_offdither_f),
            (Invisible, false, false) => gxp(&nativeres_color_read_invisible_f),
            (Invisible, true, false) => gxp(&nativeres_color_read_invisiblekeep_f),
            (Invisible, false, true) => gxp(&nativeres_color_read_invisibledither_f),
            (Invisible, true, true) => gxp(&nativeres_color_read_invisiblekeepdither_f),
            (Subtract | One | Max | NormalSpecular | OffSpecular | ReadWay::SpriteAdd | FixB | NormalWhite | AddWhite | NormalFlat, _, _) => null(), // above; FixB: 8-bit targets only
        };
    }
    // Without fog (`SHORT_5551`).
    if fogless {
        return match (way, keep_alpha, tested, dither) {
            (Normal, false, false, false) => gxp(&nativeres_textured_read_normalnofog_f),
            (Off, false, false, false) => gxp(&nativeres_textured_read_offnofog_f),
            (Off, false, false, true) => gxp(&nativeres_textured_read_offnofogdither_f),
            (Normal, false, true, false) => gxp(&nativeres_textured_read_normalnofogtest_f),
            (Normal, false, true, true) => gxp(&nativeres_textured_read_normalnofogtestdither_f),
            (Add, false, true, false) => gxp(&nativeres_textured_read_addnofogtest_f),
            (Add, false, true, true) => gxp(&nativeres_textured_read_addnofogtestdither_f),
            (AddWhite, false, false, true) => gxp(&nativeres_textured_read_addwhitedither_f),
            _ => null(),
        };
    }
    // `ReadWay::Invisible` is untextured only (a textured draw never gets
    // it); should one come, the normal blend gives the same picture.
    match (way, keep_alpha, tested, dither) {
        (Normal | Invisible, false, false, false) => gxp(&nativeres_textured_read_normal_f),
        (Normal | Invisible, false, true, false) => gxp(&nativeres_textured_read_normaltest_f),
        (Normal | Invisible, true, false, false) => gxp(&nativeres_textured_read_normalkeep_f),
        (Normal | Invisible, true, true, false) => gxp(&nativeres_textured_read_normalkeeptest_f),
        (Add, false, false, false) => gxp(&nativeres_textured_read_add_f),
        (Add, false, true, false) => gxp(&nativeres_textured_read_addtest_f),
        (Add, true, false, false) => gxp(&nativeres_textured_read_addkeep_f),
        (Add, true, true, false) => gxp(&nativeres_textured_read_addkeeptest_f),
        (Off | Precut, _, false, false) => gxp(&nativeres_textured_read_off_f),
        (Off | Precut, _, true, false) => gxp(&nativeres_textured_read_offtest_f),
        (Normal | Invisible, false, false, true) => gxp(&nativeres_textured_read_normaldither_f),
        (Normal | Invisible, false, true, true) => gxp(&nativeres_textured_read_normaltestdither_f),
        (Normal | Invisible, true, false, true) => gxp(&nativeres_textured_read_normalkeepdither_f),
        (Normal | Invisible, true, true, true) => gxp(&nativeres_textured_read_normalkeeptestdither_f),
        (Add, false, false, true) => gxp(&nativeres_textured_read_adddither_f),
        (Add, false, true, true) => gxp(&nativeres_textured_read_addtestdither_f),
        (Add, true, false, true) => gxp(&nativeres_textured_read_addkeepdither_f),
        (Add, true, true, true) => gxp(&nativeres_textured_read_addkeeptestdither_f),
        (Off | Precut, _, false, true) => gxp(&nativeres_textured_read_offdither_f),
        (Off | Precut, _, true, true) => gxp(&nativeres_textured_read_offtestdither_f),
        (Subtract | One | Max | NormalSpecular | OffSpecular | ReadWay::SpriteAdd | FixB | NormalWhite | AddWhite | NormalFlat, _, _, _) => null(), // above; FixB: 8-bit targets only
    }
}

impl ReadProgram {
    const fn new() -> ReadProgram {
        ReadProgram {
            tried: false,
            program: null_mut(),
            fog_and_scale: null(),
            alpha_test: null(),
            blend_fix: null(),
            stencil_test: null(),
            tex_size: null(),
            snap: null_mut(),
            snap_tex_size: null(),
            snap_tried: false,
        }
    }

    /// Makes the program on first use: `textured` a textured one (linked
    /// to nativeres_textured_v), else an untextured one (nativeres_color_v).
    /// False if it can't be made (the draw then goes the 8-bit way).
    fn ready(&mut self, generic_uniforms: &mut GenericUniforms, textured: bool, tested: bool, variant: ReadVariant) -> bool {
        if self.tried {
            return !self.program.is_null();
        }
        self.tried = true;
        let fragment_gxp = read_gxp(textured, tested, variant);
        if fragment_gxp.is_null() {
            return false; // no such program (`read_gxp`)
        }
        let (vertex_gxp, label) = if textured {
            (gxp(&shaders::nativeres_textured_v), "textured")
        } else {
            (gxp(&shaders::nativeres_color_v), "untextured")
        };
        let Some(id) = register(fragment_gxp) else {
            render_log::line(format_args!("16-bit target program ({label}, {variant:?}): invalid GXP\n"));
            return false;
        };
        let generic = variant == ReadVariant::Generic;
        if generic {
            generic_uniforms.cut = [
                parameter(fragment_gxp, b"uSource\0"),
                parameter(fragment_gxp, b"uDestination\0"),
                parameter(fragment_gxp, b"uBlend\0"),
                parameter(fragment_gxp, b"uMinMax\0"),
                parameter(fragment_gxp, b"uStep\0"),
                parameter(fragment_gxp, b"uWiden\0"),
                parameter(fragment_gxp, b"uWidenLow\0"),
                parameter(fragment_gxp, b"uWrite\0"),
                parameter(fragment_gxp, b"uPath\0"),
            ];
            generic_uniforms.dither = [
                parameter(fragment_gxp, b"uDither0\0"),
                parameter(fragment_gxp, b"uDither1\0"),
                parameter(fragment_gxp, b"uDither2\0"),
                parameter(fragment_gxp, b"uDither3\0"),
            ];
            generic_uniforms.stencil = [parameter(fragment_gxp, b"uStencilTest\0"), parameter(fragment_gxp, b"uStencilWrite\0")];
        }
        let mut missing = generic && generic_uniforms.cut.iter().chain(&generic_uniforms.dither).any(|parameter| parameter.is_null());
        if textured {
            self.fog_and_scale = parameter(fragment_gxp, b"uFogAndScale\0");
            // (The sprites' program has the colour scale in its vertices' factors.)
            missing |= self.fog_and_scale.is_null() && !matches!(variant, ReadVariant::Fast { way: ReadWay::SpriteAdd, .. });
            self.tex_size = parameter(fragment_gxp, b"uTexSize\0");
            if generic || tested {
                self.alpha_test = parameter(fragment_gxp, b"uAlphaTest\0");
                missing |= self.alpha_test.is_null();
            }
            let fix_b = matches!(variant, ReadVariant::Fast { way: ReadWay::FixB, .. });
            if generic || fix_b {
                self.blend_fix = parameter(fragment_gxp, b"uBlendFix\0");
                missing |= self.blend_fix.is_null();
            }
            let stencil_tested = matches!(variant, ReadVariant::Fast { stencil_test: true, .. });
            if fix_b || stencil_tested {
                self.stencil_test = parameter(fragment_gxp, b"uStencilTest\0");
                missing |= self.stencil_test.is_null();
            }
            if writes_stencil(variant) && !stencil_tested {
                self.stencil_test = parameter(fragment_gxp, b"uStencilWrite\0");
                missing |= self.stencil_test.is_null();
            }
        }
        if missing {
            render_log::line(format_args!("16-bit target program ({label}, {variant:?}): parameters missing\n"));
            return false;
        }
        let info = read_blend_info(variant);
        let info_pointer = info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
        self.program = basic_programs::fragment_program(id, info_pointer, vertex_gxp);
        render_log::line(format_args!(
            "16-bit target program ({label}, {variant:?}) {}\n",
            if self.program.is_null() { "failed" } else { "ready" }
        ));
        !self.program.is_null()
    }
}

/// GXM's blending for frame-read program `variant`: the "off" ones read no
/// frame: GXM keeps the alpha by its colour mask; the precut ones get GXM's
/// normal alpha blending (the others are made without GXM blending).
fn read_blend_info(variant: ReadVariant) -> Option<gxm::BlendInfo> {
    let rgb = gxm::COLOR_MASK_R | gxm::COLOR_MASK_G | gxm::COLOR_MASK_B;
    // GXM's factors and functions as in `blend_program` (source alpha
    // 4, one minus source alpha 5, add 0 + 1).
    let normal = |mask| gxm::BlendInfo::new(mask, 1, 4, 5);
    match variant {
        ReadVariant::Fast { way: ReadWay::Off, keep_alpha: true, .. } => {
            Some(gxm::BlendInfo::new(rgb, gxm::BLEND_FUNC_NONE, gxm::BLEND_FACTOR_ONE, gxm::BLEND_FACTOR_ZERO))
        }
        ReadVariant::Fast { way: ReadWay::Precut, keep_alpha: true, .. } => Some(normal(rgb)),
        ReadVariant::Fast { way: ReadWay::Precut, keep_alpha: false, .. } => Some(normal(gxm::COLOR_MASK_ALL)),
        _ => None,
    }
}

struct BlendProgram {
    kind: Kind,
    blend: u32,
    alpha: AlphaOut,
    program: *mut gxm::FragmentProgram,
}

/// What GXM's blending writes into the alpha channel (`blend_program_with`):
/// as the colour's blend says (`AsColor`), or, for a stencil value written
/// exactly (core `blend::StencilWay`), 0 (`Zero`: alpha factors ZERO, ZERO)
/// or the program's alpha as it is (`Source`: ONE, ZERO; the BLEND_FIX
/// programs write the value there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaOut {
    AsColor,
    Zero,
    Source,
}

pub struct Programs {
    pub textured: Textured,
    pub raw: RawSet,
    pub raw_plain: RawSet,
    pub raw_plain4: RawSet,
    pub raw_lit1: RawSet,
    pub raw_lit4: RawSet,
    pub raw_lit1_flat: RawSet,
    pub raw_lit4_flat: RawSet,
    pub raw_lit1_point: RawSet,
    pub raw_lit4_point: RawSet,
    pub raw_normal_texgen: RawSet,
    /// The variants with a fixed colour format (`fixed_raw_sets`).
    raw_fixed: [RawSet; FIXED_VARIANTS * FIXED_COLORS],
    pub sprites: SpriteSet,
    /// The same with the fragment program's factors worked out per vertex
    /// (`ReadWay::SpriteAdd`).
    pub factor_sprites: SpriteSet,
    blend: [BlendProgram; MAX_BLEND_PROGRAMS],
    blend_count: usize,
    /// Draws into 16-bit PSP targets (`read_index`).
    read: [ReadProgram; READ_PROGRAMS],
    /// The generic programs' own parameters: untextured, textured.
    read_generic: [GenericUniforms; 2],
    /// GE-filtered programs and their wide siblings (`wide_program`).
    wide: [WideSibling; MAX_WIDE_SIBLINGS],
    wide_count: usize,
    /// The last `wide_program` answer (point, wide): consecutive draws
    /// mostly share their program.
    wide_last: (*mut gxm::FragmentProgram, *mut gxm::FragmentProgram),
    /// The programs `magnified_program` found last, by their address (a
    /// frame's draws take turns with a few of them, and the list is long).
    magnified_last: [(*mut gxm::FragmentProgram, *mut gxm::FragmentProgram); MAGNIFIED_LAST],
    /// The same for `getexel_program`, per form.
    getexel_last: [[(*mut gxm::FragmentProgram, *mut gxm::FragmentProgram); MAGNIFIED_LAST]; 2],
    /// The same for `gather_program`.
    gather_last: (*mut gxm::FragmentProgram, *mut gxm::FragmentProgram),
    /// The last `nodepth_program` answer (program, its sibling or null).
    nodepth_last: (*mut gxm::FragmentProgram, *mut gxm::FragmentProgram),
    /// The same for `skip_program`.
    skip_last: (*mut gxm::FragmentProgram, *mut gxm::FragmentProgram),
    /// Textured programs and their SLOPE_LOD siblings (`slope_program`).
    slope: [SlopeSibling; MAX_SLOPE_SIBLINGS],
    slope_count: usize,
    /// The short TEXEL_SNAP twins and their uTexSize (`short_snap_program`).
    short_snaps: [ShortSnap; SHORT_SNAPS],
}

#[derive(Clone, Copy)]
struct ShortSnap {
    tried: bool,
    program: *mut gxm::FragmentProgram,
    tex_size: *const ProgramParameter,
}

const NO_SHORT_SNAP: ShortSnap = ShortSnap { tried: false, program: null_mut(), tex_size: null() };

const NO_BLEND_PROGRAM: BlendProgram = BlendProgram { kind: Kind::Color, blend: 0, alpha: AlphaOut::AsColor, program: null_mut() };

impl RawSet {
    const fn new(variant: RawVariant, color: RawColor) -> RawSet {
        RawSet {
            variant,
            color,
            tried: false,
            ready: false,
            id: null_mut(),
            position: null(),
            texcoord: null(),
            color_bytes: null(),
            color32: null(),
            normal: null(),
            weights0: null(),
            weights1: null(),
            weight: null(),
            uniforms: RawUniforms::NONE,
            lights: null(),
            skin: null(),
            bones: null(),
            scale: null(),
            texgen_v: null(),
            slots: None,
            formats: [0; RAW_PROGRAMS],
            programs: [null_mut(); RAW_PROGRAMS],
            count: 0,
        }
    }

    fn label(&self) -> Label {
        Label(self.variant, self.color)
    }

    /// Registers the program and finds its parameters (once).
    pub fn ready(&mut self) -> bool {
        if self.tried {
            return self.ready;
        }
        self.tried = true;
        let program = raw_gxp(self.variant, self.color);
        let Some(id) = register(program) else {
            render_log::line(format_args!("raw program{}: invalid or not registered\n", self.label()));
            return false;
        };
        self.id = id;
        self.position = parameter(program, b"aPosition\0");
        self.texcoord = parameter(program, b"aTexcoord\0");
        self.color_bytes = parameter(program, b"aColorBytes\0");
        self.color32 = parameter(program, b"aColor32\0");
        self.normal = parameter(program, b"aNormal\0");
        self.lights = parameter(program, b"uLights\0");
        self.weights0 = parameter(program, b"aWeights0\0");
        self.weights1 = parameter(program, b"aWeights1\0");
        self.weight = parameter(program, b"aWeight\0");
        self.skin = parameter(program, b"uSkin\0");
        self.bones = parameter(program, b"uBones\0");
        self.scale = parameter(program, b"uScale\0");
        self.texgen_v = parameter(program, b"uTexgenV\0");
        let normal_texgen = self.variant == RawVariant::NormalTexgen;
        self.uniforms = RawUniforms::find(program);
        let bones = self.variant.bones();
        // The lit-only programs have no unlit colour rules: no uAmbient,
        // uEmissive, uScale (left null; `set_uniform` skips null ones).
        let unlit_rules = !self.variant.lights_only();
        // A fixed colour format reads only its own attribute (none without colour).
        if self.position.is_null()
            || (!normal_texgen && self.texcoord.is_null())
            || (normal_texgen && (self.normal.is_null() || self.texgen_v.is_null()))
            || (self.color.reads_bytes() && self.color_bytes.is_null())
            || (self.color.reads_32() && self.color32.is_null())
            || (unlit_rules && (self.scale.is_null() || !self.uniforms.unlit_rules_found()))
            || self.skin.is_null()
            || self.bones.is_null()
            || !self.uniforms.all_found()
            || (self.color.uses_material(self.variant) && self.uniforms.material.is_null())
            || (bones == 1 && self.weight.is_null())
            || (bones > 1 && self.weights0.is_null())
            || (bones > 4 && self.weights1.is_null())
            || (self.variant.lights() && (self.normal.is_null() || self.lights.is_null()))
        {
            render_log::line(format_args!("raw program{}: parameters missing\n", self.label()));
            return false;
        }
        self.slots = RawSlots::of(self);
        self.ready = true;
        render_log::line(format_args!("raw program{} ready\n", self.label()));
        true
    }

    /// The program patched for VERTEX_TYPE `format`, made at its first use;
    /// null if it can't be made. VERTEX_TYPE fields: texture coordinates
    /// bits 0-1 (none, u8, u16, float), colour bits 2-4 (4 5650, 5 5551,
    /// 6 4444, 7 8888), normal bits 5-6 and position bits 7-8 (s8, s16,
    /// float), weights bits 9-10 (u8, u16, float; always at byte 0, as many
    /// as bits 14-16 + 1). Fields a format lacks are read from byte 0 (the
    /// shader ignores them: texture scale 0, colour mode 0).
    pub fn program_for(&mut self, format: u32) -> *mut gxm::VertexProgram {
        if let Some(index) = find_format(&self.formats[..self.count], format) {
            return self.programs[index];
        }
        if !self.ready() || self.count == RAW_PROGRAMS {
            return null_mut();
        }
        let layout = VertexFormat(format).layout();
        let (texcoord_offset, texcoord_format) = texcoord_attribute(format, &layout);
        let color_offset = layout.color_offset.unwrap_or(0);
        let normal_offset = layout.normal_offset.unwrap_or(0);
        debug_assert!(self.color == RawColor::Any || self.color == RawColor::of_format(format));
        // Weights 1-4 and 5-8 (aWeights0, aWeights1); without (more) weights
        // one byte from byte 0, unused (the bones beyond the format's are zero).
        let weight_type = ((format >> 9) & 3) as usize;
        let weights = if weight_type != 0 { ((format >> 14) & 7) + 1 } else { 0 };
        let weights0 = if weights > 4 { 4 } else { weights.max(1) } as u8;
        let weights1 = if weights > 4 { weights - 4 } else { 1 } as u8;
        let weights1_offset = if weights > 4 { 4 * WEIGHT_SIZES[weight_type] } else { 0 };
        let weights1_format = if weights > 4 { WEIGHT_FORMATS[weight_type] } else { gxm::ATTRIBUTE_FORMAT_U8 };
        let position = attribute(0, layout.position_offset, POSITION_FORMATS[((format >> 7) & 3) as usize], 3, self.position);
        let mut attributes = [position; 8];
        let normal = attribute(0, normal_offset, POSITION_FORMATS[((format >> 5) & 3) as usize], 3, self.normal);
        // Texture coordinates from the normal: no attribute of their own.
        attributes[1] = match self.variant {
            RawVariant::NormalTexgen => normal,
            _ => attribute(0, texcoord_offset, texcoord_format, 2, self.texcoord),
        };
        let mut used = 2;
        if self.color.reads_bytes() {
            attributes[used] = attribute(0, color_offset, gxm::ATTRIBUTE_FORMAT_U8, 2, self.color_bytes);
            used += 1;
        }
        if self.color.reads_32() {
            attributes[used] = attribute(0, color_offset, gxm::ATTRIBUTE_FORMAT_U8N, 4, self.color32);
            used += 1;
        }
        let bones = self.variant.bones();
        if bones == 1 {
            // The first weight (one byte from byte 0 without weights: the
            // program multiplies it by 0 then).
            attributes[used] = attribute(0, 0, WEIGHT_FORMATS[weight_type], 1, self.weight);
            used += 1;
        } else {
            attributes[used] = attribute(0, 0, WEIGHT_FORMATS[weight_type], weights0, self.weights0);
            used += 1;
            if bones > 4 {
                attributes[used] = attribute(0, weights1_offset, weights1_format, weights1, self.weights1);
                used += 1;
            }
        }
        if self.variant.lights() {
            attributes[used] = normal;
            used += 1;
        }
        let vertices = VertexStream { stride: layout.size as u16, index_source: gxm::INDEX_SOURCE_INDEX_16BIT };
        let program = vertex_program(
            self.id,
            &attributes[..used],
            &[vertices],
            format_args!("raw program{} for format {:08x}", self.label(), format),
        );
        if !program.is_null() {
            render_log::line(format_args!("raw program{} for format {:08x} (stride {})\n", self.label(), format, layout.size));
        }
        self.formats[self.count] = format;
        self.programs[self.count] = program;
        self.count += 1;
        program
    }
}

const TEXCOORD_FORMATS: [u8; 4] =
    [gxm::ATTRIBUTE_FORMAT_U8, gxm::ATTRIBUTE_FORMAT_U8, gxm::ATTRIBUTE_FORMAT_U16, gxm::ATTRIBUTE_FORMAT_F32];
const POSITION_FORMATS: [u8; 4] =
    [gxm::ATTRIBUTE_FORMAT_S8, gxm::ATTRIBUTE_FORMAT_S8, gxm::ATTRIBUTE_FORMAT_S16, gxm::ATTRIBUTE_FORMAT_F32];
const WEIGHT_FORMATS: [u8; 4] = TEXCOORD_FORMATS;
const WEIGHT_SIZES: [u32; 4] = [1, 1, 2, 4];

impl SpriteSet {
    const fn new(factors: bool) -> SpriteSet {
        SpriteSet {
            tried: false,
            ready: false,
            id: null_mut(),
            position: null(),
            texcoord: null(),
            position_b: null(),
            texcoord_b: null(),
            color_bytes_b: null(),
            color32_b: null(),
            corner: null(),
            factors,
            uniforms: RawUniforms::NONE,
            corners: null_mut(),
            formats: [0; RAW_PROGRAMS],
            programs: [null_mut(); RAW_PROGRAMS],
            count: 0,
        }
    }

    /// Registers the program, finds its parameters and makes the corner
    /// table (once).
    pub fn ready(&mut self) -> bool {
        if self.tried {
            return self.ready;
        }
        self.tried = true;
        let program = if self.factors { gxp(&shaders::nativeres_raw_sprite_factors_v) } else { gxp(&shaders::nativeres_raw_sprite_v) };
        let Some(id) = register(program) else {
            render_log::line(format_args!("sprite program: invalid or not registered\n"));
            return false;
        };
        self.id = id;
        self.position = parameter(program, b"aPosition\0");
        self.texcoord = parameter(program, b"aTexcoord\0");
        self.position_b = parameter(program, b"aPositionB\0");
        self.texcoord_b = parameter(program, b"aTexcoordB\0");
        self.color_bytes_b = parameter(program, b"aColorBytesB\0");
        self.color32_b = parameter(program, b"aColor32B\0");
        self.corner = parameter(program, b"aCorner\0");
        self.uniforms = RawUniforms::find(program);
        let inputs = [self.position, self.texcoord, self.position_b, self.texcoord_b, self.color_bytes_b, self.color32_b, self.corner];
        if inputs.iter().any(|parameter| parameter.is_null()) || !self.uniforms.all_found() || self.uniforms.material.is_null() || !self.uniforms.unlit_rules_found() {
            render_log::line(format_args!("sprite program: parameters missing\n"));
            return false;
        }
        if self.factors {
            self.ready = true;
            return true;
        }
        let Some(block) = crate::gpu_memory::gpu_input(b"NativeResSpriteCorners\0", SPRITE_CORNERS as u32) else {
            render_log::line(format_args!("sprite program: no corner table\n"));
            return false;
        };
        // Safe: the block holds SPRITE_CORNERS bytes and is ours.
        let corners = unsafe { core::slice::from_raw_parts_mut(block.base, SPRITE_CORNERS) };
        for (k, corner) in corners.iter_mut().enumerate() {
            *corner = (k & 3) as u8;
        }
        self.corners = block.base;
        self.ready = true;
        render_log::line(format_args!("sprite program ready\n"));
        true
    }

    /// The sprite program patched for VERTEX_TYPE `format` (as
    /// `RawSet::program_for`): each corner's vertex pair read as two streams
    /// over the same bytes (A at the pair's start, B one stride later, both
    /// a pair apart), the corner number from `corners`.
    pub fn program_for(&mut self, format: u32) -> *mut gxm::VertexProgram {
        if let Some(index) = find_format(&self.formats[..self.count], format) {
            return self.programs[index];
        }
        if !self.ready() || self.count == RAW_PROGRAMS {
            return null_mut();
        }
        let layout = VertexFormat(format).layout();
        let (texcoord_offset, texcoord_format) = texcoord_attribute(format, &layout);
        let color_offset = layout.color_offset.unwrap_or(0);
        let position_format = POSITION_FORMATS[((format >> 7) & 3) as usize];
        let attributes = [
            attribute(0, layout.position_offset, position_format, 3, self.position),
            attribute(0, texcoord_offset, texcoord_format, 2, self.texcoord),
            attribute(1, layout.position_offset, position_format, 3, self.position_b),
            attribute(1, texcoord_offset, texcoord_format, 2, self.texcoord_b),
            attribute(1, color_offset, gxm::ATTRIBUTE_FORMAT_U8, 2, self.color_bytes_b),
            attribute(1, color_offset, gxm::ATTRIBUTE_FORMAT_U8N, 4, self.color32_b),
            attribute(2, 0, gxm::ATTRIBUTE_FORMAT_U8, 1, self.corner),
        ];
        let pair = VertexStream { stride: (2 * layout.size) as u16, index_source: gxm::INDEX_SOURCE_INDEX_16BIT };
        let streams = [pair, pair, VertexStream { stride: 1, index_source: gxm::INDEX_SOURCE_INDEX_16BIT }];
        let program = vertex_program(self.id, &attributes, &streams, format_args!("sprite program for format {:08x}", format));
        if !program.is_null() {
            render_log::line(format_args!("sprite program for format {:08x} (stride {})\n", format, layout.size));
        }
        self.formats[self.count] = format;
        self.programs[self.count] = program;
        self.count += 1;
        program
    }
}

impl Textured {
    const fn new() -> Textured {
        Textured {
            tried: false,
            vertex_id: null_mut(),
            fragment_id: null_mut(),
            vertex: null_mut(),
            wvp: null(),
            depth_far: null(),
            fog_and_scale: null(),
            have_flat: false,
            have_double: false,
            fragment_double_id: null_mut(),
            have_nospec: false,
            fragment_nospec_id: null_mut(),
            have_const: false,
            fragment_const_id: null_mut(),
            tint_const: null(),
            tex_size_const: null(),
            fragment_flat_id: null_mut(),
            fog_and_scale_flat: null(),
            tex_size: null(),
            tex_size_flat: null(),
            tex_size_test: null(),
            tex_size_fix: null(),
            tex_size_test_fix: null(),
            tex_size_test_mask: null(),
            have_test: false,
            fragment_test_id: null_mut(),
            fog_and_scale_test: null(),
            alpha_test: null(),
            have_test_mask: false,
            fragment_test_mask_id: null_mut(),
            fog_and_scale_test_mask: null(),
            alpha_test_mask: null(),
            have_fix: false,
            fragment_fix_id: null_mut(),
            fragment_test_fix_id: null_mut(),
            fog_and_scale_fix: null(),
            blend_fix: null(),
            fog_and_scale_test_fix: null(),
            alpha_test_fix: null(),
            have_ge: false,
            fragment_ge_id: null_mut(),
            fragment_fix_ge_id: null_mut(),
            fog_and_scale_ge: null(),
            tex_size_ge: null(),
            fog_and_scale_fix_ge: null(),
            blend_fix_ge: null(),
            tex_size_fix_ge: null(),
            blend_fix_test: null(),
            vertex_3d: null_mut(),
            wvp_3d: null(),
            rows_3d: null(),
            fog_row_3d: null(),
            viewport_3d: null(),
            depth_3d: null(),
            uv_scale_3d: null(),
            normal_rows_3d: null(),
            lights_3d: null(),
        }
    }
}

impl Programs {
    pub const fn new() -> Programs {
        Programs {
            textured: Textured::new(),
            raw: RawSet::new(RawVariant::Full, RawColor::Any),
            raw_plain: RawSet::new(RawVariant::Plain, RawColor::Any),
            raw_plain4: RawSet::new(RawVariant::Plain4, RawColor::Any),
            raw_lit1: RawSet::new(RawVariant::Lit1, RawColor::Any),
            raw_lit4: RawSet::new(RawVariant::Lit4, RawColor::Any),
            raw_lit1_flat: RawSet::new(RawVariant::Lit1Flat, RawColor::Any),
            raw_lit4_flat: RawSet::new(RawVariant::Lit4Flat, RawColor::Any),
            raw_lit1_point: RawSet::new(RawVariant::Lit1Point, RawColor::Any),
            raw_lit4_point: RawSet::new(RawVariant::Lit4Point, RawColor::Any),
            raw_normal_texgen: RawSet::new(RawVariant::NormalTexgen, RawColor::Any),
            raw_fixed: fixed_raw_sets(),
            sprites: SpriteSet::new(false),
            factor_sprites: SpriteSet::new(true),
            blend: [NO_BLEND_PROGRAM; MAX_BLEND_PROGRAMS],
            blend_count: 0,
            read: [const { ReadProgram::new() }; READ_PROGRAMS],
            read_generic: [const { GenericUniforms::new() }; 2],
            wide: [NO_WIDE_SIBLING; MAX_WIDE_SIBLINGS],
            wide_count: 0,
            wide_last: (null_mut(), null_mut()),
            magnified_last: [(null_mut(), null_mut()); MAGNIFIED_LAST],
            getexel_last: [[(null_mut(), null_mut()); MAGNIFIED_LAST]; 2],
            gather_last: (null_mut(), null_mut()),
            nodepth_last: (null_mut(), null_mut()),
            skip_last: (null_mut(), null_mut()),
            slope: [NO_SLOPE_SIBLING; MAX_SLOPE_SIBLINGS],
            slope_count: 0,
            short_snaps: [NO_SHORT_SNAP; SHORT_SNAPS],
        }
    }

    /// Writes `Programs::new()` at `place` part by part: no 20 KB value on
    /// the stack or in the image (draw.rs makes the second program set in a
    /// memory block this way, `Draws::choose_programs`). Must write every
    /// field `new` sets.
    ///
    /// # Safety
    /// `place` must be valid for writing a `Programs` and aligned for it.
    pub unsafe fn init_at(place: *mut Programs) {
        use core::ptr::addr_of_mut;
        addr_of_mut!((*place).textured).write(Textured::new());
        addr_of_mut!((*place).raw).write(RawSet::new(RawVariant::Full, RawColor::Any));
        addr_of_mut!((*place).raw_plain).write(RawSet::new(RawVariant::Plain, RawColor::Any));
        addr_of_mut!((*place).raw_plain4).write(RawSet::new(RawVariant::Plain4, RawColor::Any));
        addr_of_mut!((*place).raw_lit1).write(RawSet::new(RawVariant::Lit1, RawColor::Any));
        addr_of_mut!((*place).raw_lit4).write(RawSet::new(RawVariant::Lit4, RawColor::Any));
        addr_of_mut!((*place).raw_lit1_flat).write(RawSet::new(RawVariant::Lit1Flat, RawColor::Any));
        addr_of_mut!((*place).raw_lit4_flat).write(RawSet::new(RawVariant::Lit4Flat, RawColor::Any));
        addr_of_mut!((*place).raw_lit1_point).write(RawSet::new(RawVariant::Lit1Point, RawColor::Any));
        addr_of_mut!((*place).raw_lit4_point).write(RawSet::new(RawVariant::Lit4Point, RawColor::Any));
        addr_of_mut!((*place).raw_normal_texgen).write(RawSet::new(RawVariant::NormalTexgen, RawColor::Any));
        let fixed = addr_of_mut!((*place).raw_fixed) as *mut RawSet;
        for i in 0..FIXED_VARIANTS * FIXED_COLORS {
            fixed.add(i).write(fixed_raw_set(i));
        }
        addr_of_mut!((*place).sprites).write(SpriteSet::new(false));
        addr_of_mut!((*place).factor_sprites).write(SpriteSet::new(true));
        let blend = addr_of_mut!((*place).blend) as *mut BlendProgram;
        for i in 0..MAX_BLEND_PROGRAMS {
            blend.add(i).write(NO_BLEND_PROGRAM);
        }
        addr_of_mut!((*place).blend_count).write(0);
        let read = addr_of_mut!((*place).read) as *mut ReadProgram;
        for i in 0..READ_PROGRAMS {
            read.add(i).write(ReadProgram::new());
        }
        let generic = addr_of_mut!((*place).read_generic) as *mut GenericUniforms;
        for i in 0..2 {
            generic.add(i).write(GenericUniforms::new());
        }
        let wide = addr_of_mut!((*place).wide) as *mut WideSibling;
        for i in 0..MAX_WIDE_SIBLINGS {
            wide.add(i).write(NO_WIDE_SIBLING);
        }
        addr_of_mut!((*place).wide_count).write(0);
        addr_of_mut!((*place).wide_last).write((null_mut(), null_mut()));
        addr_of_mut!((*place).magnified_last).write([(null_mut(), null_mut()); MAGNIFIED_LAST]);
        addr_of_mut!((*place).getexel_last).write([[(null_mut(), null_mut()); MAGNIFIED_LAST]; 2]);
        addr_of_mut!((*place).gather_last).write((null_mut(), null_mut()));
        addr_of_mut!((*place).nodepth_last).write((null_mut(), null_mut()));
        addr_of_mut!((*place).skip_last).write((null_mut(), null_mut()));
        let slope = addr_of_mut!((*place).slope) as *mut SlopeSibling;
        for i in 0..MAX_SLOPE_SIBLINGS {
            slope.add(i).write(NO_SLOPE_SIBLING);
        }
        addr_of_mut!((*place).slope_count).write(0);
        addr_of_mut!((*place).short_snaps).write([NO_SHORT_SNAP; SHORT_SNAPS]);
    }

    /// Notes `point`, made from `fragment_gxp` with `info` for `vertex_gxp`,
    /// as a program that may get a sibling: a wide one, only GE_FILTER twins of
    /// the PSP-depth set have one (`shaders::wide_twin`), or one with the
    /// centre texels, in the normal set (`shaders::magnified_twins`).
    fn note_wide_candidate(
        &mut self,
        point: *mut gxm::FragmentProgram,
        fragment_gxp: *const gxm::Program,
        info: Option<gxm::BlendInfo>,
        vertex_gxp: *const gxm::Program,
    ) {
        let has_twin = if shaders::psp_depth() { shaders::wide_twin(fragment_gxp).is_some() } else { shaders::has_magnified_twin(fragment_gxp) };
        if point.is_null() || self.wide_count == MAX_WIDE_SIBLINGS || !has_twin {
            return;
        }
        self.wide[self.wide_count] = WideSibling { point, fragment_gxp, vertex_gxp, info, ..NO_WIDE_SIBLING };
        self.wide_count += 1;
    }

    /// The wide sibling of fragment program `point` (for draws of a wide
    /// texture, core `GpuFormat::Wide16`), made on first use; None if
    /// `point` has none (not a GE-filtered program of the PSP-depth set, or
    /// its twin couldn't be made or has other uniforms): the draw then keeps
    /// `point`, whose four point samples of the wide texture give the same
    /// pixels.
    pub fn wide_program(&mut self, point: *mut gxm::FragmentProgram) -> Option<*mut gxm::FragmentProgram> {
        if self.wide_last.0 == point && !point.is_null() {
            return (!self.wide_last.1.is_null()).then_some(self.wide_last.1);
        }
        let index = (0..self.wide_count).find(|&i| self.wide[i].point == point)?;
        let sibling = &mut self.wide[index];
        if !sibling.tried {
            sibling.tried = true;
            let wide_gxp = shaders::wide_twin(sibling.fragment_gxp).unwrap_or(null());
            let fits = !wide_gxp.is_null() && same_uniforms(sibling.fragment_gxp, wide_gxp);
            if fits {
                if let Some(id) = register(wide_gxp) {
                    let info = sibling.info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                    sibling.wide = basic_programs::fragment_program(id, info, sibling.vertex_gxp);
                }
            }
            render_log::line(format_args!(
                "wide program {}: {}\n",
                index,
                if !fits { "other uniforms (not used)" } else if sibling.wide.is_null() { "failed" } else { "ready" }
            ));
        }
        self.wide_last = (point, sibling.wide);
        (!sibling.wide.is_null()).then_some(sibling.wide)
    }

    /// The sibling of the normal set's fragment program `point` with the centre
    /// texels (core ge_grid; draw.rs `use_ge_grid`), made on first use: the
    /// same uniforms and `uGeGrid` in its own buffer. None if `point` has
    /// none, or it couldn't be made.
    pub fn magnified_program(&mut self, point: *mut gxm::FragmentProgram) -> Option<*mut gxm::FragmentProgram> {
        let last = (point as usize >> 5 ^ point as usize >> 9) & (MAGNIFIED_LAST - 1);
        if self.magnified_last[last].0 == point && !point.is_null() {
            return (!self.magnified_last[last].1.is_null()).then_some(self.magnified_last[last].1);
        }
        if shaders::psp_depth() {
            return None;
        }
        let index = (0..self.wide_count).find(|&i| self.wide[i].point == point)?;
        let sibling = &mut self.wide[index];
        if !sibling.tried {
            sibling.tried = true;
            let twin_gxp = shaders::magnified_twin(sibling.fragment_gxp).unwrap_or(null());
            let fits = !twin_gxp.is_null() && extends_uniforms(sibling.fragment_gxp, twin_gxp, b"uGeGrid\0");
            if fits {
                if let Some(id) = register(twin_gxp) {
                    let info = sibling.info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                    sibling.wide = basic_programs::fragment_program(id, info, sibling.vertex_gxp);
                }
            }
            render_log::line(format_args!(
                "magnified program {}: {}\n",
                index,
                if twin_gxp.is_null() { "not unpacked" } else if !fits { "other uniforms (not used)" } else if sibling.wide.is_null() { "failed" } else { "ready" }
            ));
        }
        self.magnified_last[last] = (point, sibling.wide);
        (!sibling.wide.is_null()).then_some(sibling.wide)
    }

    /// The sibling of the normal set's fragment program `point` with the GE's
    /// bilinear filter (core ge_grid `GE_TEXTURES`), `magnified`: with the centre
    /// texels too; made on first use: the same uniforms and `uGeTexel` in the
    /// centre texels' buffer. None as `magnified_program`.
    pub fn getexel_program(&mut self, point: *mut gxm::FragmentProgram, magnified: bool) -> Option<*mut gxm::FragmentProgram> {
        let form = magnified as usize;
        let last = (point as usize >> 5 ^ point as usize >> 9) & (MAGNIFIED_LAST - 1);
        if self.getexel_last[form][last].0 == point && !point.is_null() {
            return (!self.getexel_last[form][last].1.is_null()).then_some(self.getexel_last[form][last].1);
        }
        if shaders::psp_depth() {
            return None;
        }
        let index = (0..self.wide_count).find(|&i| self.wide[i].point == point)?;
        let sibling = &mut self.wide[index];
        if !sibling.getexel_tried[form] {
            sibling.getexel_tried[form] = true;
            let twin_gxp = shaders::getexel_twin(sibling.fragment_gxp, magnified).unwrap_or(null());
            let fits = !twin_gxp.is_null() && extends_uniforms(sibling.fragment_gxp, twin_gxp, b"uGeTexel\0");
            if fits {
                if let Some(id) = register(twin_gxp) {
                    let info = sibling.info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                    sibling.getexel[form] = basic_programs::fragment_program(id, info, sibling.vertex_gxp);
                }
            }
            render_log::line(format_args!(
                "getexel program {} (magnified {}): {}\n",
                index,
                magnified,
                if twin_gxp.is_null() { "none" } else if !fits { "other uniforms (not used)" } else if sibling.getexel[form].is_null() { "failed" } else { "ready" }
            ));
        }
        self.getexel_last[form][last] = (point, sibling.getexel[form]);
        (!sibling.getexel[form].is_null()).then_some(sibling.getexel[form])
    }

    /// The gather sibling of fragment program `point` (for GE-filtered draws
    /// of a texture the gather can read: draw.rs `GE_GATHER`), made on first
    /// use; None as `wide_program`: the draw then keeps `point` and its four
    /// point samples, the same pixels.
    pub fn gather_program(&mut self, point: *mut gxm::FragmentProgram) -> Option<*mut gxm::FragmentProgram> {
        if self.gather_last.0 == point && !point.is_null() {
            return (!self.gather_last.1.is_null()).then_some(self.gather_last.1);
        }
        let index = (0..self.wide_count).find(|&i| self.wide[i].point == point)?;
        let sibling = &mut self.wide[index];
        if !sibling.gather_tried {
            sibling.gather_tried = true;
            let gather_gxp = shaders::gather_twin(sibling.fragment_gxp).unwrap_or(null());
            let fits = !gather_gxp.is_null() && same_uniforms(sibling.fragment_gxp, gather_gxp);
            if fits {
                if let Some(id) = register(gather_gxp) {
                    let info = sibling.info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                    sibling.gather = basic_programs::fragment_program(id, info, sibling.vertex_gxp);
                }
            }
            render_log::line(format_args!(
                "gather program {}: {}\n",
                index,
                if !fits { "other uniforms (not used)" } else if sibling.gather.is_null() { "failed" } else { "ready" }
            ));
        }
        self.gather_last = (point, sibling.gather);
        (!sibling.gather.is_null()).then_some(sibling.gather)
    }

    /// The sibling of fragment program `program` WITHOUT the PSP depth
    /// output, for a draw without depth test: such a draw does not use the
    /// depth its program writes (draw.rs `use_depth`: ALWAYS, no depth
    /// writes), and a program without it runs in one pass with 16
    /// instructions less. `program`: a
    /// GE-filtered program of the PSP-depth set (`note_wide_candidate`) or
    /// its wide or gather sibling. Made on first use from the twin
    /// `shaders::nodepth_twin` names, with the same blending and vertex
    /// program; None if there is none (only a few programs have one:
    /// psp_depth_twins.txt NO_DEPTH), it has other uniforms or it couldn't be
    /// made: the draw then keeps `program`, the same pixels.
    pub fn nodepth_program(&mut self, program: *mut gxm::FragmentProgram) -> Option<*mut gxm::FragmentProgram> {
        if program.is_null() {
            return None;
        }
        if self.nodepth_last.0 == program {
            return (!self.nodepth_last.1.is_null()).then_some(self.nodepth_last.1);
        }
        self.nodepth_last = (program, null_mut());
        // Which sibling entry `program` belongs to, and as which form.
        let (index, form) = (0..self.wide_count).find_map(|i| {
            let sibling = &self.wide[i];
            [sibling.point, sibling.wide, sibling.gather].iter().position(|&known| known == program).map(|form| (i, form))
        })?;
        let sibling = &mut self.wide[index];
        if !sibling.nodepth_tried[form] {
            sibling.nodepth_tried[form] = true;
            let form_gxp = match form {
                0 => Some(sibling.fragment_gxp),
                1 => shaders::wide_twin(sibling.fragment_gxp),
                _ => shaders::gather_twin(sibling.fragment_gxp),
            };
            if let Some(twin_gxp) = form_gxp.and_then(shaders::nodepth_twin) {
                let fits = same_uniforms(form_gxp.unwrap_or(null()), twin_gxp);
                if fits {
                    if let Some(id) = register(twin_gxp) {
                        let info = sibling.info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                        sibling.nodepth[form] = basic_programs::fragment_program(id, info, sibling.vertex_gxp);
                    }
                }
                render_log::line(format_args!(
                    "no-depth program {} (form {}): {}\n",
                    index,
                    form,
                    if !fits { "other uniforms (not used)" } else if sibling.nodepth[form].is_null() { "failed" } else { "ready" }
                ));
            }
        }
        self.nodepth_last = (program, sibling.nodepth[form]);
        (!sibling.nodepth[form].is_null()).then_some(sibling.nodepth[form])
    }

    /// The sibling of fragment program `program` that ends fragments whose
    /// texels are all transparent before the filter and the blend, for a draw
    /// that leaves the target as it is there (draw.rs `SKIP_CLEAR`): it also
    /// reads the texture's picture of shown texels, on texture unit 1.
    /// `program`: the gather sibling of a GE-filtered program of the PSP-depth
    /// set (the wide ones draw copies of our targets, which have none). Made on first use from the twin `shaders::skip_twin`
    /// names, with the same blending and vertex program; None as
    /// `nodepth_program`: the draw then keeps `program`, the same pixels.
    pub fn skip_program(&mut self, program: *mut gxm::FragmentProgram) -> Option<*mut gxm::FragmentProgram> {
        if program.is_null() {
            return None;
        }
        if self.skip_last.0 == program {
            return (!self.skip_last.1.is_null()).then_some(self.skip_last.1);
        }
        self.skip_last = (program, null_mut());
        let index = self.wide[..self.wide_count].iter().position(|sibling| sibling.gather == program)?;
        let sibling = &mut self.wide[index];
        if !sibling.skip_tried {
            sibling.skip_tried = true;
            let gather_gxp = shaders::gather_twin(sibling.fragment_gxp);
            if let Some(twin_gxp) = gather_gxp.and_then(shaders::skip_twin) {
                let fits = adds_sampler(gather_gxp.unwrap_or(null()), twin_gxp, c"uShownTexels");
                if fits {
                    if let Some(id) = register(twin_gxp) {
                        let info = sibling.info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                        sibling.skip = basic_programs::fragment_program(id, info, sibling.vertex_gxp);
                    }
                }
                render_log::line(format_args!(
                    "skip program {}: {}\n",
                    index,
                    if !fits { "other uniforms (not used)" } else if sibling.skip.is_null() { "failed" } else { "ready" }
                ));
            }
        }
        self.skip_last = (program, sibling.skip);
        (!sibling.skip.is_null()).then_some(sibling.skip)
    }

    /// The SLOPE_LOD sibling of textured blend program `point` and its
    /// uTexSize (setting `slopemip`: draws in the GE's slope level mode),
    /// made on first use; None if `point` has none (not a textured program
    /// of the normal set, or the twin couldn't be made or doesn't extend its
    /// uniforms): the draw then samples level 0 (draw.rs).
    pub fn slope_program(&mut self, point: *mut gxm::FragmentProgram) -> Option<(*mut gxm::FragmentProgram, *const ProgramParameter)> {
        let index = (0..self.slope_count).find(|&i| self.slope[i].point == point)?;
        let sibling = &mut self.slope[index];
        if !sibling.tried {
            sibling.tried = true;
            let fits = extends_uniforms(sibling.fragment_gxp, sibling.slope_gxp, b"uTexSize\0");
            if fits {
                if let Some(id) = register(sibling.slope_gxp) {
                    let info = sibling.info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                    sibling.slope = basic_programs::fragment_program(id, info, sibling.vertex_gxp);
                    // Safe: a checked program.
                    sibling.tex_size = unsafe { gxm::sceGxmProgramFindParameterByName(sibling.slope_gxp, b"uTexSize\0".as_ptr()) };
                }
            }
            render_log::line(format_args!(
                "slope program {}: {}\n",
                index,
                if !fits { "other uniforms (not used)" } else if sibling.slope.is_null() { "failed" } else { "ready" }
            ));
        }
        (!sibling.slope.is_null() && !sibling.tex_size.is_null()).then_some((sibling.slope, sibling.tex_size))
    }

    /// The TEXEL_SNAP sibling of alpha-test blend program `point` and its
    /// uTexSize (core texel_grid.rs `GridSampling`: draws on the texel grid
    /// with a triangle the GE samples off the texel's centre), made on first
    /// use; None if `point` has none (not an alpha-test program of the normal
    /// set, or the twin couldn't be made or doesn't extend its uniforms): the
    /// draw then takes the nearest texel (draw.rs).
    pub fn snap_program(&mut self, point: *mut gxm::FragmentProgram) -> Option<(*mut gxm::FragmentProgram, *const ProgramParameter)> {
        let index = (0..self.slope_count).find(|&i| self.slope[i].point == point)?;
        let sibling = &mut self.slope[index];
        if sibling.snap_gxp.is_null() {
            return None;
        }
        if !sibling.snap_tried {
            sibling.snap_tried = true;
            let fits = extends_uniforms(sibling.fragment_gxp, sibling.snap_gxp, b"uTexSize ");
            if fits {
                if let Some(id) = register(sibling.snap_gxp) {
                    let info = sibling.info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                    sibling.snap = basic_programs::fragment_program(id, info, sibling.vertex_gxp);
                    // Safe: a checked program.
                    sibling.snap_tex_size = unsafe { gxm::sceGxmProgramFindParameterByName(sibling.snap_gxp, b"uTexSize ".as_ptr()) };
                }
            }
            render_log::line(format_args!(
                "snap program {}: {}
",
                index,
                if !fits { "other uniforms (not used)" } else if sibling.snap.is_null() { "failed" } else { "ready" }
            ));
        }
        (!sibling.snap.is_null() && !sibling.snap_tex_size.is_null()).then_some((sibling.snap, sibling.snap_tex_size))
    }

    /// The frame-read program `variant` for a draw into a 16-bit PSP
    /// target (`textured` or not, `tested`: with the alpha test), or None
    /// if it can't be made.
    pub fn read_program(&mut self, textured: bool, tested: bool, variant: ReadVariant) -> Option<&ReadProgram> {
        let index = read_index(textured, tested, variant);
        let program = &mut self.read[index];
        let first = !program.tried;
        let ready = program.ready(&mut self.read_generic[textured as usize], textured, tested, variant);
        if ready && first && textured {
            let made = self.read[index].program;
            self.note_wide_candidate(made, read_gxp(textured, tested, variant), read_blend_info(variant), gxp(&shaders::nativeres_textured_v));
        }
        ready.then_some(&self.read[index])
    }

    /// The generic frame-read program's own parameters (made with it,
    /// `read_program` with `ReadVariant::Generic`; null before).
    pub fn generic_uniforms(&self, textured: bool) -> &GenericUniforms {
        &self.read_generic[textured as usize]
    }

    /// The TEXEL_SNAP twin of textured frame-read program `variant` (made
    /// with `read_program` before) and its uTexSize, made on first use; None
    /// if it has none (`read_snap_gxp`) or it couldn't be made: the draw then
    /// takes the nearest texel.
    pub fn read_snap_program(&mut self, tested: bool, variant: ReadVariant, centre: bool) -> Option<(*mut gxm::FragmentProgram, *const ProgramParameter)> {
        let index = read_index(true, tested, variant);
        let program = &mut self.read[index];
        // (A way has either kind of twin, never both: one place for it.)
        let only_centre = read_snap_gxp(tested, variant).is_none();
        if program.program.is_null() || (only_centre && !centre) {
            return None;
        }
        if !program.snap_tried {
            program.snap_tried = true;
            let base = read_gxp(true, tested, variant);
            let twin = if only_centre { read_centre_gxp(tested, variant) } else { read_snap_gxp(tested, variant) };
            // The PSP-depth set's twins keep the program's uniforms (its GE
            // filter's uTexSize takes the offset); the others add uTexSize last.
            let fits = twin.is_some_and(|twin| {
                !base.is_null() && if shaders::psp_depth() { same_uniforms(base, twin) } else { extends_uniforms(base, twin, b"uTexSize\0") }
            });
            if let (true, Some(twin)) = (fits, twin) {
                if let Some(id) = register(twin) {
                    let info = read_blend_info(variant);
                    let info_pointer = info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                    program.snap = basic_programs::fragment_program(id, info_pointer, gxp(&shaders::nativeres_textured_v));
                    program.snap_tex_size = parameter(twin, b"uTexSize\0");
                }
            }
            if twin.is_some() {
                render_log::line(format_args!(
                    "snap read program ({variant:?}, tested {tested}): {}\n",
                    if !fits { "other uniforms (not used)" } else if program.snap.is_null() { "failed" } else { "ready" }
                ));
            }
        }
        (!program.snap.is_null() && !program.snap_tex_size.is_null()).then_some((program.snap, program.snap_tex_size))
    }

    /// The short twin of textured frame-read program `variant`
    /// (`short_snap`; made with `read_program` before) and its uTexSize
    /// (draw.rs `short_snap_size`), made on first use; None if it has none or
    /// it couldn't be made. For draws without fog; `centre`: at the PSP
    /// pixel's centre, triangles that are halves of upright rectangles.
    pub fn short_snap_program(&mut self, tested: bool, variant: ReadVariant, centre: bool) -> Option<(*mut gxm::FragmentProgram, *const ProgramParameter)> {
        if !has_short_snap(tested, variant, centre) {
            return None;
        }
        let place = short_snap(tested, variant, centre)?;
        let short = &mut self.short_snaps[place];
        if !short.tried {
            short.tried = true;
            let twin = match place {
                0 => gxp(&shaders::nativeres_textured_read_normaltestcentreshort_f),
                1 => gxp(&shaders::nativeres_textured_read_normaltestdithercentreshort_f),
                2 => gxp(&shaders::nativeres_textured_read_addtestcentreshort_f),
                3 => gxp(&shaders::nativeres_textured_read_addtestdithercentreshort_f),
                _ => gxp(&shaders::nativeres_textured_read_offsnapshort_f),
            };
            let fits = extends_uniforms(read_gxp(true, tested, variant), twin, b"uTexSize\0");
            if fits {
                if let Some(id) = register(twin) {
                    let info = read_blend_info(variant);
                    let info_pointer = info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
                    short.program = basic_programs::fragment_program(id, info_pointer, gxp(&shaders::nativeres_textured_v));
                    short.tex_size = parameter(twin, b"uTexSize\0");
                }
            }
            render_log::line(format_args!(
                "short snap program ({variant:?}): {}\n",
                if !fits { "other uniforms (not used)" } else if short.program.is_null() { "failed" } else { "ready" }
            ));
        }
        (!short.program.is_null() && !short.tex_size.is_null()).then_some((short.program, short.tex_size))
    }

    /// The frame-read program made before (`read_program`).
    pub fn made_read_program(&self, textured: bool, tested: bool, variant: ReadVariant) -> &ReadProgram {
        &self.read[read_index(textured, tested, variant)]
    }

    /// The raw program set of `variant` with colour format `color` (the
    /// full program only as `RawColor::Any`, whatever `color` says).
    pub fn raw_set(&mut self, variant: RawVariant, color: RawColor) -> &mut RawSet {
        if let (Some(place), Some(color)) = (variant.fixed_index(), color.fixed_index()) {
            return &mut self.raw_fixed[place * FIXED_COLORS + color];
        }
        match variant {
            RawVariant::Full => &mut self.raw,
            RawVariant::Plain => &mut self.raw_plain,
            RawVariant::Plain4 => &mut self.raw_plain4,
            RawVariant::Lit1 => &mut self.raw_lit1,
            RawVariant::Lit4 => &mut self.raw_lit4,
            RawVariant::Lit1Flat => &mut self.raw_lit1_flat,
            RawVariant::Lit4Flat => &mut self.raw_lit4_flat,
            RawVariant::Lit1Point => &mut self.raw_lit1_point,
            RawVariant::Lit4Point => &mut self.raw_lit4_point,
            RawVariant::NormalTexgen => &mut self.raw_normal_texgen,
        }
    }

    /// Our textured programs, made on first use (with the alpha-test, FIX B
    /// and 3D variants). False if they can't be made (textured draws then use
    /// the basic texture-tint program: one colour per draw, no perspective,
    /// no fog).
    pub fn textured_ready(&mut self) -> bool {
        let textured = &mut self.textured;
        if textured.tried {
            return !textured.vertex.is_null();
        }
        textured.tried = true;
        let vertex_gxp = gxp(&shaders::nativeres_textured_v);
        let fragment_gxp = gxp(&shaders::nativeres_textured_f);
        let (Some(vertex_id), Some(fragment_id)) = (register(vertex_gxp), register(fragment_gxp)) else {
            render_log::line(format_args!("our programs: invalid GXP\n"));
            return false;
        };
        textured.vertex_id = vertex_id;
        textured.fragment_id = fragment_id;
        let position = parameter(vertex_gxp, b"aPosition\0");
        let texcoord = parameter(vertex_gxp, b"aTexcoord\0");
        let color = parameter(vertex_gxp, b"aColor\0");
        let fog = parameter(vertex_gxp, b"aFog\0");
        textured.wvp = parameter(vertex_gxp, b"wvp\0");
        textured.depth_far = parameter(vertex_gxp, b"uDepthFar\0");
        textured.fog_and_scale = parameter(fragment_gxp, b"uFogAndScale\0");
        textured.tex_size = parameter(fragment_gxp, b"uTexSize\0");
        if [position, texcoord, color, fog, textured.wvp, textured.fog_and_scale].iter().any(|parameter| parameter.is_null()) {
            render_log::line(format_args!("our programs: parameters missing\n"));
            return false;
        }
        let attributes = [
            attribute(0, offset_of!(FrameVertex, x) as u32, gxm::ATTRIBUTE_FORMAT_F32, 4, position),
            attribute(0, offset_of!(FrameVertex, u) as u32, gxm::ATTRIBUTE_FORMAT_F32, 2, texcoord),
            attribute(0, offset_of!(FrameVertex, color) as u32, gxm::ATTRIBUTE_FORMAT_U8N, 4, color),
            attribute(0, offset_of!(FrameVertex, fog) as u32, gxm::ATTRIBUTE_FORMAT_F32, 1, fog),
        ];
        let stream = [VertexStream { stride: core::mem::size_of::<FrameVertex>() as u16, index_source: gxm::INDEX_SOURCE_INDEX_16BIT }];
        textured.vertex = vertex_program(vertex_id, &attributes, &stream, format_args!("our programs"));
        if textured.vertex.is_null() {
            return false;
        }
        render_log::line(format_args!("our programs ready\n"));
        self.make_flat_program();
        self.make_nospec_program();
        self.make_const_program();
        self.make_alpha_test_program();
        self.make_alpha_mask_program();
        self.make_blend_fix_programs();
        self.make_ge_filter_programs();
        self.make_3d_program();
        true
    }

    /// The variant without fog and specular (nativeres_textured_flat_f.cg).
    fn make_flat_program(&mut self) {
        let textured = &mut self.textured;
        let program = gxp(&shaders::nativeres_textured_flat_f);
        let Some(id) = register(program) else {
            render_log::line(format_args!("flat program: invalid GXP\n"));
            return;
        };
        textured.fragment_flat_id = id;
        textured.fog_and_scale_flat = parameter(program, b"uFogAndScale\0");
        textured.tex_size_flat = parameter(program, b"uTexSize\0");
        if textured.fog_and_scale_flat.is_null() {
            render_log::line(format_args!("flat program: parameters missing\n"));
            return;
        }
        textured.have_flat = true;
        let program = gxp(&shaders::nativeres_textured_double_f);
        if crate::shaders::psp_depth() || !same_uniforms(gxp(&shaders::nativeres_textured_flat_f), program) {
            return;
        }
        if let Some(id) = register(program) {
            textured.fragment_double_id = id;
            textured.have_double = true;
        }
    }

    /// The variant without the specular part (nativeres_textured_nospec_f.cg),
    /// only where its program filters as the GE (the PSP-depth set: its twins
    /// are in the depth pack) and only if its uniforms lie where the
    /// textured program's do, so a draw sets them as for `Kind::Textured`.
    fn make_nospec_program(&mut self) {
        if !crate::shaders::psp_depth() {
            return;
        }
        let program = gxp(&shaders::nativeres_textured_nospec_f);
        if !same_uniforms(gxp(&shaders::nativeres_textured_f), program) {
            render_log::line(format_args!("no-specular program: uniforms differ from the textured program's
"));
            return;
        }
        let Some(id) = register(program) else {
            render_log::line(format_args!("no-specular program: invalid GXP
"));
            return;
        };
        self.textured.fragment_nospec_id = id;
        self.textured.have_nospec = true;
    }

    /// The variant for one vertex colour (nativeres_textured_const_f.cg).
    fn make_const_program(&mut self) {
        let textured = &mut self.textured;
        let program = gxp(&shaders::nativeres_textured_const_f);
        let Some(id) = register(program) else {
            render_log::line(format_args!("constant-colour program: invalid GXP\n"));
            return;
        };
        textured.fragment_const_id = id;
        textured.tint_const = parameter(program, b"uTint\0");
        textured.tex_size_const = parameter(program, b"uTexSize\0");
        if textured.tint_const.is_null() {
            render_log::line(format_args!("constant-colour program: parameters missing\n"));
            return;
        }
        textured.have_const = true;
    }

    /// The alpha-test variant (nativeres_textured_test_f.cg). Once it is
    /// registered, the capture leaves textured draws' alpha test to it
    /// instead of standing in with blending.
    fn make_alpha_test_program(&mut self) {
        let textured = &mut self.textured;
        let program = gxp(&shaders::nativeres_textured_test_f);
        let Some(id) = register(program) else {
            render_log::line(format_args!("alpha test program: invalid GXP\n"));
            return;
        };
        textured.fragment_test_id = id;
        textured.fog_and_scale_test = parameter(program, b"uFogAndScale\0");
        textured.alpha_test = parameter(program, b"uAlphaTest\0");
        textured.tex_size_test = parameter(program, b"uTexSize\0");
        if textured.fog_and_scale_test.is_null() || textured.alpha_test.is_null() {
            render_log::line(format_args!("alpha test program: parameters missing\n"));
            return;
        }
        textured.have_test = true;
        crate::capture::set_alpha_test_ready(1);
        render_log::line(format_args!("alpha test program ready\n"));
    }

    /// The alpha-test variant with the GE's mask (nativeres_textured_testmask_f.cg),
    /// only where its program filters as the GE (the PSP-depth set: its twins
    /// are in the depth pack); elsewhere masked tests keep the generic
    /// frame-read program.
    fn make_alpha_mask_program(&mut self) {
        if !crate::shaders::psp_depth() || !self.textured.have_test {
            return;
        }
        let textured = &mut self.textured;
        let program = gxp(&shaders::nativeres_textured_testmask_f);
        let Some(id) = register(program) else {
            render_log::line(format_args!("alpha mask program: invalid GXP
"));
            return;
        };
        textured.fragment_test_mask_id = id;
        textured.fog_and_scale_test_mask = parameter(program, b"uFogAndScale ");
        textured.alpha_test_mask = parameter(program, b"uAlphaTest ");
        textured.tex_size_test_mask = parameter(program, b"uTexSize ");
        if textured.fog_and_scale_test_mask.is_null() || textured.alpha_test_mask.is_null() || textured.tex_size_test_mask.is_null() {
            render_log::line(format_args!("alpha mask program: parameters missing
"));
            return;
        }
        textured.have_test_mask = true;
    }

    /// The BLEND_FIX variants (grey FIX B through the alpha, core blend.rs).
    fn make_blend_fix_programs(&mut self) {
        let textured = &mut self.textured;
        let program = gxp(&shaders::nativeres_textured_fix_f);
        let test_program = gxp(&shaders::nativeres_textured_test_fix_f);
        let (Some(id), Some(test_id)) = (register(program), register(test_program)) else {
            render_log::line(format_args!("blend fix programs: invalid GXP\n"));
            return;
        };
        textured.fragment_fix_id = id;
        textured.fragment_test_fix_id = test_id;
        textured.fog_and_scale_fix = parameter(program, b"uFogAndScale\0");
        textured.blend_fix = parameter(program, b"uBlendFix\0");
        textured.fog_and_scale_test_fix = parameter(test_program, b"uFogAndScale\0");
        textured.alpha_test_fix = parameter(test_program, b"uAlphaTest\0");
        textured.blend_fix_test = parameter(test_program, b"uBlendFix\0");
        textured.tex_size_fix = parameter(program, b"uTexSize\0");
        textured.tex_size_test_fix = parameter(test_program, b"uTexSize\0");
        let all = [
            textured.fog_and_scale_fix,
            textured.blend_fix,
            textured.fog_and_scale_test_fix,
            textured.alpha_test_fix,
            textured.blend_fix_test,
        ];
        if all.iter().any(|parameter| parameter.is_null()) {
            render_log::line(format_args!("blend fix programs: parameters missing\n"));
            return;
        }
        textured.have_fix = true;
        render_log::line(format_args!("blend fix programs ready\n"));
    }

    /// The GE_FILTER variants (the GE's bilinear filter for draws reading
    /// our targets). Failing leaves those draws with the GPU's filter. Not
    /// in the PSP-depth set: its textured programs all filter as the GE
    /// (`Textured::tex_size`), these would be the same programs again.
    fn make_ge_filter_programs(&mut self) {
        if shaders::psp_depth() {
            return;
        }
        let textured = &mut self.textured;
        let program = gxp(&shaders::nativeres_textured_ge_f);
        let fix_program = gxp(&shaders::nativeres_textured_fix_ge_f);
        let (Some(id), Some(fix_id)) = (register(program), register(fix_program)) else {
            render_log::line(format_args!("ge filter programs: invalid GXP\n"));
            return;
        };
        textured.fragment_ge_id = id;
        textured.fragment_fix_ge_id = fix_id;
        textured.fog_and_scale_ge = parameter(program, b"uFogAndScale\0");
        textured.tex_size_ge = parameter(program, b"uTexSize\0");
        textured.fog_and_scale_fix_ge = parameter(fix_program, b"uFogAndScale\0");
        textured.blend_fix_ge = parameter(fix_program, b"uBlendFix\0");
        textured.tex_size_fix_ge = parameter(fix_program, b"uTexSize\0");
        let all = [
            textured.fog_and_scale_ge,
            textured.tex_size_ge,
            textured.fog_and_scale_fix_ge,
            textured.blend_fix_ge,
            textured.tex_size_fix_ge,
        ];
        if all.iter().any(|parameter| parameter.is_null()) {
            render_log::line(format_args!("ge filter programs: parameters missing\n"));
            return;
        }
        textured.have_ge = true;
        render_log::line(format_args!("ge filter programs ready\n"));
    }

    /// The 3D vertex program. Failing only leaves the GPU transform off.
    fn make_3d_program(&mut self) {
        let textured = &mut self.textured;
        let program = gxp(&shaders::nativeres_3d_v);
        let Some(id) = register(program) else {
            render_log::line(format_args!("3d program: invalid or not registered\n"));
            return;
        };
        let position = parameter(program, b"aPosition\0");
        let normal = parameter(program, b"aNormal\0");
        let texcoord = parameter(program, b"aTexcoord\0");
        let color = parameter(program, b"aColor\0");
        textured.normal_rows_3d = parameter(program, b"uNormalRows\0");
        textured.lights_3d = parameter(program, b"uLights\0");
        textured.wvp_3d = parameter(program, b"wvp\0");
        textured.rows_3d = parameter(program, b"uRows\0");
        textured.fog_row_3d = parameter(program, b"uFogRow\0");
        textured.viewport_3d = parameter(program, b"uViewport\0");
        textured.depth_3d = parameter(program, b"uDepth\0");
        textured.uv_scale_3d = parameter(program, b"uUvScale\0");
        let all = [
            position,
            normal,
            texcoord,
            color,
            textured.normal_rows_3d,
            textured.lights_3d,
            textured.wvp_3d,
            textured.rows_3d,
            textured.fog_row_3d,
            textured.viewport_3d,
            textured.depth_3d,
            textured.uv_scale_3d,
        ];
        if all.iter().any(|parameter| parameter.is_null()) {
            render_log::line(format_args!("3d program: parameters missing\n"));
            return;
        }
        // The frame's vertices as they are, x, y, z = model position; w holds
        // GPU-lit vertices' normal as four signed bytes (lighting.rs
        // pack_normal; read only for lit draws).
        let attributes = [
            attribute(0, offset_of!(FrameVertex, x) as u32, gxm::ATTRIBUTE_FORMAT_F32, 3, position),
            attribute(0, offset_of!(FrameVertex, w) as u32, gxm::ATTRIBUTE_FORMAT_S8N, 4, normal),
            attribute(0, offset_of!(FrameVertex, u) as u32, gxm::ATTRIBUTE_FORMAT_F32, 2, texcoord),
            attribute(0, offset_of!(FrameVertex, color) as u32, gxm::ATTRIBUTE_FORMAT_U8N, 4, color),
        ];
        let stream = [VertexStream { stride: core::mem::size_of::<FrameVertex>() as u16, index_source: gxm::INDEX_SOURCE_INDEX_16BIT }];
        textured.vertex_3d = vertex_program(id, &attributes, &stream, format_args!("3d program"));
        if textured.vertex_3d.is_null() {
            return;
        }
        crate::capture::GPU_TRANSFORM_READY.store(1, core::sync::atomic::Ordering::Release);
        render_log::line(format_args!("3d program ready\n"));
    }

    /// Our textured fragment program of `kind` with `blend_info` (null:
    /// blending off, all channels written); null if it can't be made.
    fn textured_fragment_program(&mut self, kind: Kind, blend_info: *const gxm::BlendInfo) -> *mut gxm::FragmentProgram {
        if !self.textured_ready() {
            return null_mut();
        }
        let textured = &self.textured;
        let id = match kind {
            Kind::TexturedTest if textured.have_test => textured.fragment_test_id,
            Kind::TexturedTestMask if textured.have_test_mask => textured.fragment_test_mask_id,
            Kind::TexturedFix if textured.have_fix => textured.fragment_fix_id,
            Kind::TexturedTestFix if textured.have_test && textured.have_fix => textured.fragment_test_fix_id,
            Kind::Textured => textured.fragment_id,
            Kind::TexturedFlat if textured.have_flat => textured.fragment_flat_id,
            Kind::TexturedDouble if textured.have_double => textured.fragment_double_id,
            Kind::TexturedNoSpec if textured.have_nospec => textured.fragment_nospec_id,
            Kind::TexturedConst if textured.have_const => textured.fragment_const_id,
            Kind::TexturedGe if textured.have_ge => textured.fragment_ge_id,
            Kind::TexturedFixGe if textured.have_ge => textured.fragment_fix_ge_id,
            _ => return null_mut(),
        };
        basic_programs::fragment_program(id, blend_info, gxp(&shaders::nativeres_textured_v))
    }

    /// The fragment program of `kind` for a draw's blending (`Draw::blend`),
    /// or null if it can't be made (the caller then falls back to the basic
    /// normal alpha-blending program). `keep_target_alpha`: draws keep the
    /// target's alpha (the PSP's stencil) unless they write it.
    pub fn blend_program(&mut self, kind: Kind, blend: u32, keep_target_alpha: bool) -> *mut gxm::FragmentProgram {
        self.blend_program_with(kind, blend, keep_target_alpha, AlphaOut::AsColor)
    }

    /// `blend_program` with GXM's alpha blending as `alpha` says (only
    /// with the alpha written, `BLEND_WRITES_ALPHA`; else as the colour).
    pub fn blend_program_with(&mut self, kind: Kind, blend: u32, keep_target_alpha: bool, alpha: AlphaOut) -> *mut gxm::FragmentProgram {
        let mut kind = kind;
        let mut blend = blend;
        if !keep_target_alpha && blend & BLEND_ALPHA_ONLY == 0 {
            blend |= BLEND_WRITES_ALPHA; // nobody reads it: every draw writes alpha (cheaper)
        }
        // FIX B through the alpha: the BLEND_FIX variants; the value is a
        // uniform (draw.rs textured_fragment_uniforms), not part of the program.
        if blend & BLEND_ENABLED != 0 && blend & BLEND_FIX_B_ALPHA != 0 {
            kind = match kind {
                Kind::Textured | Kind::TexturedFlat | Kind::TexturedNoSpec => Kind::TexturedFix,
                Kind::TexturedTest => Kind::TexturedTestFix,
                Kind::TexturedGe => Kind::TexturedFixGe,
                other => other,
            };
            blend &= !BLEND_FIX_B_VALUES;
        }
        // The stencil state's index doesn't change the program.
        blend &= !BLEND_STENCIL_MASK;
        // Blending off and the program's alpha written as it is: no GXM
        // blending at all (a blending draw is translucent to the GPU: no
        // hidden-surface removal; GoW's gameplay +1.8 ms with ONE, ZERO).
        let alpha = match alpha {
            _ if blend & BLEND_WRITES_ALPHA == 0 || blend & BLEND_ALPHA_ONLY != 0 => AlphaOut::AsColor,
            AlphaOut::Source if blend & BLEND_ENABLED == 0 => AlphaOut::AsColor,
            other => other,
        };
        if let Some(known) = self.blend[..self.blend_count].iter().find(|known| known.kind == kind && known.blend == blend && known.alpha == alpha) {
            return known.program;
        }
        if self.blend_count == MAX_BLEND_PROGRAMS {
            return null_mut();
        }
        // The alpha channel is the PSP's stencil: kept unless the draw
        // writes it (WRITES_ALPHA; MTX's blur weights the sampled
        // framebuffer by it). Stencil-only clears write the alpha alone.
        let writes_alpha = blend & BLEND_WRITES_ALPHA != 0;
        let alpha_only = writes_alpha && blend & BLEND_ALPHA_ONLY != 0;
        let mask = if alpha_only {
            gxm::COLOR_MASK_A
        } else if writes_alpha {
            gxm::COLOR_MASK_ALL
        } else {
            gxm::COLOR_MASK_R | gxm::COLOR_MASK_G | gxm::COLOR_MASK_B
        };
        let info = if alpha != AlphaOut::AsColor {
            // The colour as its blend says (blending off: ONE, ZERO), the
            // alpha the stencil value: ZERO, ZERO or ONE, ZERO, added.
            let (source, destination, equation) =
                if blend & BLEND_ENABLED != 0 { (blend & 0xF, (blend >> 4) & 0xF, (blend >> 8) & 7) } else { (1, 0, 0) };
            if source > 9 || destination > 9 || equation > 4 {
                return null_mut();
            }
            let alpha_source = if alpha == AlphaOut::Source { gxm::BLEND_FACTOR_ONE } else { gxm::BLEND_FACTOR_ZERO };
            Some(gxm::BlendInfo {
                color_mask: mask,
                functions: (equation as u8 + 1) | (1 << 4),
                color_factors: source as u8 | (destination as u8) << 4,
                alpha_factors: alpha_source | gxm::BLEND_FACTOR_ZERO << 4,
            })
        } else if blend & BLEND_ENABLED != 0 && !alpha_only {
            let (source, destination, equation) = (blend & 0xF, (blend >> 4) & 0xF, (blend >> 8) & 7);
            if source > 9 || destination > 9 || equation > 4 {
                return null_mut();
            }
            // GXM's factors are the PSP's numbers; its functions the PSP's
            // equations + 1 (0 is NONE).
            Some(gxm::BlendInfo::new(mask, equation as u8 + 1, source as u8, destination as u8))
        } else if nativeres_core::blend::adds_alpha(blend) {
            // A stencil mark that counts up: the target's alpha + 1 / 255.
            Some(gxm::BlendInfo::new(mask, gxm::BLEND_FUNC_ADD, gxm::BLEND_FACTOR_ONE, gxm::BLEND_FACTOR_ONE))
        } else if mask != gxm::COLOR_MASK_ALL {
            Some(gxm::BlendInfo::new(mask, gxm::BLEND_FUNC_NONE, gxm::BLEND_FACTOR_ONE, gxm::BLEND_FACTOR_ZERO))
        } else {
            None // blending off, all channels written
        };
        let info_pointer = info.as_ref().map_or(null(), |info| info as *const gxm::BlendInfo);
        let program = match kind {
            Kind::Color => basic_programs::blend_fragment_program(false, info_pointer),
            Kind::ColorPlain => basic_programs::plain_fragment_program(info_pointer),
            Kind::TextureTint => basic_programs::blend_fragment_program(true, info_pointer),
            _ => self.textured_fragment_program(kind, info_pointer),
        };
        if !program.is_null() {
            self.blend[self.blend_count] = BlendProgram { kind, blend, alpha, program };
            self.blend_count += 1;
            if let Some(fragment_gxp) = textured_gxp(kind) {
                self.note_wide_candidate(program, fragment_gxp, info, gxp(&shaders::nativeres_textured_v));
                // A SLOPE_LOD sibling for the normal set's textured programs.
                if let Some(slope_gxp) = slope_gxp(kind).filter(|_| !shaders::psp_depth() && self.slope_count < MAX_SLOPE_SIBLINGS) {
                    self.slope[self.slope_count] = SlopeSibling {
                        point: program,
                        fragment_gxp,
                        slope_gxp,
                        vertex_gxp: gxp(&shaders::nativeres_textured_v),
                        info,
                        snap_gxp: snap_gxp(kind).unwrap_or(null()),
                        ..NO_SLOPE_SIBLING
                    };
                    self.slope_count += 1;
                }
            }
        }
        program
    }
}

/// The compiled fragment program of our textured `kind`
/// (`Programs::textured_fragment_program`'s); None for the basic ones.
fn textured_gxp(kind: Kind) -> Option<*const gxm::Program> {
    Some(match kind {
        Kind::Textured => gxp(&shaders::nativeres_textured_f),
        Kind::TexturedFlat => gxp(&shaders::nativeres_textured_flat_f),
        Kind::TexturedDouble => gxp(&shaders::nativeres_textured_double_f),
        Kind::TexturedNoSpec => gxp(&shaders::nativeres_textured_nospec_f),
        Kind::TexturedConst => gxp(&shaders::nativeres_textured_const_f),
        Kind::TexturedTest => gxp(&shaders::nativeres_textured_test_f),
        Kind::TexturedTestMask => gxp(&shaders::nativeres_textured_testmask_f),
        Kind::TexturedFix => gxp(&shaders::nativeres_textured_fix_f),
        Kind::TexturedTestFix => gxp(&shaders::nativeres_textured_test_fix_f),
        Kind::TexturedGe => gxp(&shaders::nativeres_textured_ge_f),
        Kind::TexturedFixGe => gxp(&shaders::nativeres_textured_fix_ge_f),
        Kind::Color | Kind::ColorPlain | Kind::TextureTint => return None,
    })
}

/// Where a raw program reads aTexcoord for `format`: its texture coordinates.
fn texcoord_attribute(format: u32, layout: &nativeres_core::vertex::VertexLayout) -> (u32, u8) {
    (layout.texcoord_offset.unwrap_or(0), TEXCOORD_FORMATS[(format & 3) as usize])
}
