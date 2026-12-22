//! The shader patcher all our GPU programs are made with, our two basic
//! programs and the 960x544 projection. These were vita2d's (Adrenaline's drawing library); a plugin
//! of our own can't reach vita2d, so they are ours now, the same programs:
//!
//! - colour (nativeres_color_v/_f.cg): untextured draws, and the clear of a
//!   new render target (a black triangle over the whole scene);
//! - texture-tint (nativeres_texture_v.cg, nativeres_texture_tint_f.cg):
//!   full-screen quads (render-target copies, presenting our picture, the
//!   GPU unswizzle) and textured draws when our textured program is
//!   missing.
//!
//! Their default fragment programs blend as vita2d's did (source alpha, one
//! minus source alpha); other blend modes come from `blend_fragment_program`
//! (programs.rs keeps them).
//!
//! Display thread only (made on first use there).

use core::ffi::c_void;
use core::ptr::{null, null_mut};

use crate::gxm::{self, PatcherId, ProgramParameter, VertexAttribute, VertexStream};
use crate::{heap, render_log, shaders, sys, SingleThreaded};

/// A vertex of the colour program (16 bytes): position and an RGBA colour.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ColorVertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub color: u32,
}

/// A vertex of the texture program (24 bytes): position (w is not read,
/// kept 1), texture coordinates.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextureVertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
    pub u: f32,
    pub v: f32,
}

/// The 960x544 projection, as vita2d made it (matrix_init_orthographic with
/// left 0, right 960, bottom 544, top 0, near 0, far 1): row-major, applied
/// as position x matrix, so the translation is the last row. Pixel (0, 0)
/// is the top left corner; z 0..1 becomes 1..-1.
pub const ORTHO: [f32; 16] = [
    2.0 / 960.0, 0.0, 0.0, 0.0, //
    0.0, -2.0 / 544.0, 0.0, 0.0, //
    0.0, 0.0, -2.0, 0.0, //
    -1.0, 1.0, 1.0, 1.0,
];

/// The shader patcher's memory, as vita2d gave its own: a buffer for the
/// programs' data and the GPU code (USSE) of vertex and fragment programs,
/// each in uncached main memory mapped for the GPU.
const PATCHER_BUFFER_BYTES: usize = 64 * 1024;
const VERTEX_USSE_BYTES: usize = 64 * 1024;
const FRAGMENT_USSE_BYTES: usize = 64 * 1024;
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_fixed_shader_patcher: u32 =
    sys::pages(PATCHER_BUFFER_BYTES) + sys::pages(VERTEX_USSE_BYTES) + sys::pages(FRAGMENT_USSE_BYTES);

/// More USSE memory when the fixed blocks are full (`usse_growth`; GXM takes
/// either fixed USSE memory or callbacks, 0x805B0003 with both: the fixed
/// blocks are the callbacks' first chunks): God of
/// War's GE_DEPTH vertex programs are ~6 KB each once patched per vertex
/// format; with the float set made earlier, 64 KB ran out (0x805B0023,
/// Kratos's four-bone programs missing, 2026-11-24). Only a game that needs
/// it takes it, in chunks of this size, at most USSE_GROWTH_CHUNKS per kind.
const USSE_GROWTH_BYTES: usize = 64 * 1024;
const USSE_GROWTH_CHUNKS: usize = 4;
#[no_mangle]
#[used]
#[allow(non_upper_case_globals)]
pub static nativeres_plan_optin_usse_growth: u32 = 2 * (USSE_GROWTH_CHUNKS * USSE_GROWTH_BYTES) as u32;

/// One kind's grown USSE memory: the chunk in use and how much of it is taken.
struct UsseGrowth {
    base: *mut u8,
    offset: u32,
    used: usize,
    /// The chunk's size (the first chunk: the fixed block).
    bytes: usize,
    chunks: usize,
    vertex: bool,
}

static VERTEX_GROWTH: SingleThreaded<UsseGrowth> = SingleThreaded::new(UsseGrowth { base: null_mut(), offset: 0, used: 0, bytes: 0, chunks: 0, vertex: true });
static FRAGMENT_GROWTH: SingleThreaded<UsseGrowth> = SingleThreaded::new(UsseGrowth { base: null_mut(), offset: 0, used: 0, bytes: 0, chunks: 0, vertex: false });

/// `size` bytes of USSE memory from `growth`'s chunk (a new one when it is
/// full), 16-byte aligned; its USSE offset in `usse_offset`. Null if no
/// memory is left. Never freed (programs are never released).
unsafe fn usse_growth(growth: &mut UsseGrowth, size: u32, usse_offset: *mut u32) -> *mut c_void {
    let size = (size as usize).next_multiple_of(16);
    if size > USSE_GROWTH_BYTES {
        return null_mut();
    }
    if growth.base.is_null() || growth.used + size > growth.bytes {
        if growth.chunks == USSE_GROWTH_CHUNKS {
            render_log::line(format_args!("shader patcher: {} USSE memory full\n", if growth.vertex { "vertex" } else { "fragment" }));
            return null_mut();
        }
        let base = usse_block(if growth.vertex { b"NativeResVertexUsse2\0" } else { b"NativeResFragmentUsse2\0" }, USSE_GROWTH_BYTES);
        let mut offset = 0;
        let mapped = !base.is_null()
            && if growth.vertex {
                gxm::sceGxmMapVertexUsseMemory(base, USSE_GROWTH_BYTES as u32, &mut offset) >= 0
            } else {
                gxm::sceGxmMapFragmentUsseMemory(base, USSE_GROWTH_BYTES as u32, &mut offset) >= 0
            };
        if !mapped {
            render_log::line(format_args!("shader patcher: no more USSE memory\n"));
            return null_mut();
        }
        growth.chunks += 1;
        render_log::line(format_args!("shader patcher: {} USSE memory grown to chunk {}\n", if growth.vertex { "vertex" } else { "fragment" }, growth.chunks));
        (growth.base, growth.offset, growth.used, growth.bytes) = (base as *mut u8, offset, 0, USSE_GROWTH_BYTES);
    }
    let memory = growth.base.add(growth.used);
    *usse_offset = growth.offset + growth.used as u32;
    growth.used += size;
    memory as *mut c_void
}

unsafe extern "C" fn vertex_usse_alloc(_user_data: *mut c_void, size: u32, usse_offset: *mut u32) -> *mut c_void {
    // Safe: the patcher runs on the display thread only.
    usse_growth(VERTEX_GROWTH.get(), size, usse_offset)
}

unsafe extern "C" fn fragment_usse_alloc(_user_data: *mut c_void, size: u32, usse_offset: *mut u32) -> *mut c_void {
    // Safe: the patcher runs on the display thread only.
    usse_growth(FRAGMENT_GROWTH.get(), size, usse_offset)
}

/// Grown USSE memory is never given back (programs are never released).
unsafe extern "C" fn usse_free(_user_data: *mut c_void, _memory: *mut c_void) {}

/// The patcher's bookkeeping lives on our heap.
unsafe extern "C" fn host_alloc(_user_data: *mut c_void, size: u32) -> *mut c_void {
    heap::alloc(size as usize)
}

unsafe extern "C" fn host_free(_user_data: *mut c_void, memory: *mut c_void) {
    heap::free(memory)
}

/// `bytes` of uncached main memory under `name`; null if there is none.
fn usse_block(name: &'static [u8], bytes: usize) -> *mut c_void {
    // Safe: plain system calls; the block is ours alone.
    unsafe {
        let uid = sys::alloc_block(name.as_ptr(), sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE, bytes as u32, null_mut());
        let mut base: *mut c_void = null_mut();
        if uid < 0 || sys::sceKernelGetMemBlockBase(uid, &mut base) < 0 {
            return null_mut();
        }
        base
    }
}

/// Makes the shader patcher; null if it can't be made (logged).
fn make_patcher() -> *mut gxm::ShaderPatcher {
    let buffer = match crate::gpu_memory::for_gpu(b"NativeResPatcherBuffer\0", PATCHER_BUFFER_BYTES as u32) {
        Some(block) => block.base as *mut c_void,
        None => null_mut(),
    };
    let vertex_usse = usse_block(b"NativeResVertexUsse\0", VERTEX_USSE_BYTES);
    let fragment_usse = usse_block(b"NativeResFragmentUsse\0", FRAGMENT_USSE_BYTES);
    if buffer.is_null() || vertex_usse.is_null() || fragment_usse.is_null() {
        render_log::line(format_args!("shader patcher: no memory\n"));
        return null_mut();
    }
    let mut vertex_offset = 0;
    let mut fragment_offset = 0;
    // Safe: our blocks, whole pages.
    let mapped = unsafe {
        gxm::sceGxmMapVertexUsseMemory(vertex_usse, VERTEX_USSE_BYTES as u32, &mut vertex_offset) >= 0
            && gxm::sceGxmMapFragmentUsseMemory(fragment_usse, FRAGMENT_USSE_BYTES as u32, &mut fragment_offset) >= 0
    };
    if !mapped {
        render_log::line(format_args!("shader patcher: USSE memory not mapped\n"));
        return null_mut();
    }
    // The fixed blocks: the USSE callbacks' first chunks.
    // Safe: display thread only, before the patcher exists.
    unsafe {
        *VERTEX_GROWTH.get() = UsseGrowth { base: vertex_usse as *mut u8, offset: vertex_offset, used: 0, bytes: VERTEX_USSE_BYTES, chunks: 0, vertex: true };
        *FRAGMENT_GROWTH.get() = UsseGrowth { base: fragment_usse as *mut u8, offset: fragment_offset, used: 0, bytes: FRAGMENT_USSE_BYTES, chunks: 0, vertex: false };
    }
    let params = gxm::ShaderPatcherParams {
        user_data: null_mut(),
        host_alloc: Some(host_alloc),
        host_free: Some(host_free),
        buffer_alloc: 0,
        buffer_free: 0,
        buffer_memory: buffer,
        buffer_bytes: PATCHER_BUFFER_BYTES as u32,
        vertex_usse_alloc: Some(vertex_usse_alloc),
        vertex_usse_free: Some(usse_free),
        vertex_usse_memory: null_mut(),
        vertex_usse_bytes: 0,
        vertex_usse_offset: 0,
        fragment_usse_alloc: Some(fragment_usse_alloc),
        fragment_usse_free: Some(usse_free),
        fragment_usse_memory: null_mut(),
        fragment_usse_bytes: 0,
        fragment_usse_offset: 0,
    };
    let mut patcher: *mut gxm::ShaderPatcher = null_mut();
    // Safe: valid parameters, memory that stays ours.
    let result = unsafe { gxm::sceGxmShaderPatcherCreate(&params, &mut patcher) };
    if result < 0 {
        render_log::line(format_args!("shader patcher: not made ({:08x})\n", result));
        return null_mut();
    }
    render_log::line(format_args!("shader patcher ready\n"));
    patcher
}

/// The basic programs and their parameters.
pub struct Basic {
    pub color_vertex: *mut gxm::VertexProgram,
    /// Alpha blending, as vita2d's.
    pub color_fragment: *mut gxm::FragmentProgram,
    /// No blending, all channels written (clears).
    clear_fragment: *mut gxm::FragmentProgram,
    /// The clear's 3 vertices (null: no memory, no clears).
    clear_triangle: *mut ColorVertex,
    pub color_wvp: *const ProgramParameter,
    pub texture_vertex: *mut gxm::VertexProgram,
    /// Alpha blending, as vita2d's.
    pub texture_tint_fragment: *mut gxm::FragmentProgram,
    pub texture_wvp: *const ProgramParameter,
    pub tint_color: *const ProgramParameter,
    color_fragment_id: PatcherId,
    /// nativeres_color_plain_f.cg (null if it can't be registered).
    plain_fragment_id: PatcherId,
    texture_tint_fragment_id: PatcherId,
}

struct State {
    patcher_tried: bool,
    patcher: *mut gxm::ShaderPatcher,
    basic_tried: bool,
    basic: Option<Basic>,
}

static STATE: SingleThreaded<State> = SingleThreaded::new(State { patcher_tried: false, patcher: null_mut(), basic_tried: false, basic: None });

fn state() -> &'static mut State {
    // Safe: display thread only (see the module's head).
    unsafe { STATE.get() }
}

/// The shader patcher, made on the first call; null if it can't be made.
pub fn patcher() -> *mut gxm::ShaderPatcher {
    let state = state();
    if !state.patcher_tried {
        state.patcher_tried = true;
        state.patcher = make_patcher();
    }
    state.patcher
}

/// Our programs are made for this (no multisampling: neither vita2d's nor
/// Sony's display buffers use it).
pub const MULTISAMPLE_MODE: u32 = gxm::MULTISAMPLE_NONE as u32;

/// A pointer to a GXP's bytes as GXM wants it.
/// For a `Twin`, the one this game uses (`shaders::psp_depth`).
pub fn gxp<P: shaders::Program>(program: &P) -> *const gxm::Program {
    program.start() as *const gxm::Program
}

/// Checks and registers `program` with the shader patcher.
pub fn register(program: *const gxm::Program) -> Option<PatcherId> {
    let patcher = patcher();
    let mut id: PatcherId = null_mut();
    // Safe: plain calls; the program is embedded or unpacked for good (null:
    // no memory for it), and 16-byte aligned.
    unsafe {
        (!patcher.is_null()
            && !program.is_null()
            && gxm::sceGxmProgramCheck(program) >= 0
            && gxm::sceGxmShaderPatcherRegisterProgram(patcher, program, &mut id) >= 0)
            .then_some(id)
    }
}

/// `program`'s parameter `name` (NUL-terminated), or null.
pub fn parameter(program: *const gxm::Program, name: &[u8]) -> *const ProgramParameter {
    debug_assert!(name.last() == Some(&0));
    // Safe: a checked program and a NUL-terminated name.
    let parameter = unsafe { gxm::sceGxmProgramFindParameterByName(program, name.as_ptr()) };
    // A uniform written directly is checked against the library first.
    crate::uniforms::check(parameter);
    parameter
}

/// The register a vertex attribute goes to (0 for a missing parameter).
pub fn resource(parameter: *const ProgramParameter) -> u16 {
    if parameter.is_null() {
        return 0;
    }
    // Safe: a parameter GXM gave us.
    unsafe { gxm::sceGxmProgramParameterGetResourceIndex(parameter) as u16 }
}

/// Makes a vertex program from registered program `id`; null if it fails.
pub fn vertex_program(id: PatcherId, attributes: &[VertexAttribute], streams: &[VertexStream]) -> Result<*mut gxm::VertexProgram, i32> {
    let mut program: *mut gxm::VertexProgram = null_mut();
    // Safe: valid arrays and a registered program.
    let result = unsafe {
        gxm::sceGxmShaderPatcherCreateVertexProgram(
            patcher(),
            id,
            attributes.as_ptr(),
            attributes.len() as u32,
            streams.as_ptr(),
            streams.len() as u32,
            &mut program,
        )
    };
    if result < 0 {
        Err(result)
    } else {
        let made = [id as u32, attributes.as_ptr() as u32, attributes.len() as u32, streams.as_ptr() as u32, streams.len() as u32];
        nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::VertexMade, program as u32, made.as_ptr() as u32);
        Ok(program)
    }
}

/// Makes a fragment program from registered program `id`, linked to vertex
/// program `vertex_gxp`, with `blend` (null: blending off, all channels
/// written); null if it fails.
pub fn fragment_program(id: PatcherId, blend: *const gxm::BlendInfo, vertex_gxp: *const gxm::Program) -> *mut gxm::FragmentProgram {
    let mut program: *mut gxm::FragmentProgram = null_mut();
    // Safe: a registered program, a valid (or null) blend info.
    let result = unsafe {
        gxm::sceGxmShaderPatcherCreateFragmentProgram(
            patcher(),
            id,
            gxm::OUTPUT_REGISTER_FORMAT_UCHAR4,
            MULTISAMPLE_MODE,
            blend,
            vertex_gxp,
            &mut program,
        )
    };
    if result < 0 {
        // Was silent: a missing program skips its draws (2026-11-18, an MHF
        // scene went black; is the patcher's USSE memory full?).
        render_log::line(format_args!("fragment program not made: {:08x}
", result));
        null_mut()
    } else {
        let made = [id as u32, blend as u32, vertex_gxp as u32];
        nativeres_core::debug_hooks::call(nativeres_core::debug_hooks::Point::FragmentMade, program as u32, made.as_ptr() as u32);
        program
    }
}

fn attribute(offset: u32, format: u8, count: u8, parameter: *const ProgramParameter) -> VertexAttribute {
    VertexAttribute { stream_index: 0, offset: offset as u16, format, component_count: count, register_index: resource(parameter) }
}

/// vita2d's blending: source alpha, one minus source alpha, all channels.
const ALPHA_BLEND: gxm::BlendInfo = gxm::BlendInfo::new(
    gxm::COLOR_MASK_ALL,
    gxm::BLEND_FUNC_ADD,
    gxm::BLEND_FACTOR_SRC_ALPHA,
    gxm::BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
);

fn make_basic() -> Option<Basic> {
    let color_v = gxp(&shaders::nativeres_color_v);
    let color_f = gxp(&shaders::nativeres_color_f);
    let texture_v = gxp(&shaders::nativeres_texture_v);
    let texture_tint_f = gxp(&shaders::nativeres_texture_tint_f);
    let (Some(color_vertex_id), Some(color_fragment_id), Some(texture_vertex_id), Some(texture_tint_fragment_id)) =
        (register(color_v), register(color_f), register(texture_v), register(texture_tint_f))
    else {
        render_log::line(format_args!("basic programs: invalid GXP or no shader patcher\n"));
        return None;
    };
    let color_position = parameter(color_v, b"aPosition\0");
    let color_color = parameter(color_v, b"aColor\0");
    let texture_position = parameter(texture_v, b"aPosition\0");
    let texture_texcoord = parameter(texture_v, b"aTexcoord\0");
    let color_wvp = parameter(color_v, b"wvp\0");
    let texture_wvp = parameter(texture_v, b"wvp\0");
    let tint_color = parameter(texture_tint_f, b"uTintColor\0");
    if [color_position, color_color, texture_position, texture_texcoord, color_wvp, texture_wvp, tint_color].iter().any(|p| p.is_null()) {
        render_log::line(format_args!("basic programs: parameters missing\n"));
        return None;
    }
    let color_attributes = [
        attribute(0, gxm::ATTRIBUTE_FORMAT_F32, 3, color_position),
        attribute(12, gxm::ATTRIBUTE_FORMAT_U8N, 4, color_color),
    ];
    let color_stream = [VertexStream { stride: core::mem::size_of::<ColorVertex>() as u16, index_source: gxm::INDEX_SOURCE_INDEX_16BIT }];
    let texture_attributes = [
        attribute(0, gxm::ATTRIBUTE_FORMAT_F32, 3, texture_position),
        attribute(16, gxm::ATTRIBUTE_FORMAT_F32, 2, texture_texcoord),
    ];
    let texture_stream = [VertexStream { stride: core::mem::size_of::<TextureVertex>() as u16, index_source: gxm::INDEX_SOURCE_INDEX_16BIT }];
    let color_vertex = vertex_program(color_vertex_id, &color_attributes, &color_stream);
    let texture_vertex = vertex_program(texture_vertex_id, &texture_attributes, &texture_stream);
    let (Ok(color_vertex), Ok(texture_vertex)) = (color_vertex, texture_vertex) else {
        render_log::line(format_args!("basic programs: vertex programs not made\n"));
        return None;
    };
    let color_fragment = fragment_program(color_fragment_id, &ALPHA_BLEND, color_v);
    let clear_fragment = fragment_program(color_fragment_id, null(), color_v);
    let texture_tint_fragment = fragment_program(texture_tint_fragment_id, &ALPHA_BLEND, texture_v);
    if color_fragment.is_null() || clear_fragment.is_null() || texture_tint_fragment.is_null() {
        render_log::line(format_args!("basic programs: fragment programs not made\n"));
        return None;
    }
    render_log::line(format_args!("basic programs ready\n"));
    Some(Basic {
        color_vertex,
        color_fragment,
        clear_fragment,
        clear_triangle: make_clear_triangle(),
        color_wvp,
        texture_vertex,
        texture_tint_fragment,
        texture_wvp,
        tint_color,
        color_fragment_id,
        plain_fragment_id: register(gxp(&shaders::nativeres_color_plain_f)).unwrap_or(null_mut()),
        texture_tint_fragment_id,
    })
}

/// The basic programs, made on the first call; None if they can't be made.
pub fn get() -> Option<&'static Basic> {
    let state = state();
    if !state.basic_tried {
        state.basic_tried = true;
        state.basic = make_basic();
    }
    state.basic.as_ref()
}

/// The colour (`textured` false) or texture-tint fragment program with
/// `blend` (null: blending off, all channels written); null if it can't be
/// made. Each call makes a new one: programs.rs keeps them.
pub fn blend_fragment_program(textured: bool, blend: *const gxm::BlendInfo) -> *mut gxm::FragmentProgram {
    let Some(basic) = get() else {
        return null_mut();
    };
    if textured {
        fragment_program(basic.texture_tint_fragment_id, blend, gxp(&shaders::nativeres_texture_v))
    } else {
        fragment_program(basic.color_fragment_id, blend, gxp(&shaders::nativeres_color_v))
    }
}

/// `blend_fragment_program` of the program that hands the color on
/// (nativeres_color_plain_f.cg).
pub fn plain_fragment_program(blend: *const gxm::BlendInfo) -> *mut gxm::FragmentProgram {
    match get() {
        Some(basic) if !basic.plain_fragment_id.is_null() => fragment_program(basic.plain_fragment_id, blend, gxp(&shaders::nativeres_color_v)),
        _ => null_mut(),
    }
}

/// Sets the texture programs (the vertex program with the projection,
/// `fragment` with a white tint) for our own passes: unswizzle, target
/// copies, presenting. False if the programs don't exist (draw nothing then).
///
/// # Safety
/// Display thread, inside a scene; `fragment` a texture-tint program.
pub unsafe fn use_texture_programs(fragment: *const gxm::FragmentProgram) -> bool {
    let Some(basic) = get() else {
        return false;
    };
    let context = gxm::context();
    gxm::sceGxmSetVertexProgram(context, basic.texture_vertex);
    gxm::sceGxmSetFragmentProgram(context, fragment);
    let mut vertex_uniforms = null_mut();
    gxm::sceGxmReserveVertexDefaultUniformBuffer(context, &mut vertex_uniforms);
    gxm::sceGxmSetUniformDataF(vertex_uniforms, basic.texture_wvp, 0, 16, ORTHO.as_ptr());
    const WHITE: [f32; 4] = [1.0; 4];
    let mut fragment_uniforms = null_mut();
    gxm::sceGxmReserveFragmentDefaultUniformBuffer(context, &mut fragment_uniforms);
    gxm::sceGxmSetUniformDataF(fragment_uniforms, basic.tint_color, 0, 4, WHITE.as_ptr());
    true
}

/// Fills the current scene with opaque black (alpha 1), no blending, as
/// vita2d_clear_screen did with its clear colour: one triangle over the
/// whole scene at depth 0 (z 1 after the projection).
///
/// # Safety
/// Display thread, inside a scene.
pub unsafe fn clear_screen() {
    let Some(basic) = get() else {
        return;
    };
    let indices = crate::targets::linear_indices();
    if indices.is_null() || basic.clear_triangle.is_null() {
        return;
    }
    let context = gxm::context();
    gxm::sceGxmSetVertexProgram(context, basic.color_vertex);
    gxm::sceGxmSetFragmentProgram(context, basic.clear_fragment);
    let mut vertex_uniforms = null_mut();
    gxm::sceGxmReserveVertexDefaultUniformBuffer(context, &mut vertex_uniforms);
    gxm::sceGxmSetUniformDataF(vertex_uniforms, basic.color_wvp, 0, 16, ORTHO.as_ptr());
    gxm::sceGxmSetVertexStream(context, 0, basic.clear_triangle as *const c_void);
    gxm::sceGxmDraw(context, gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices as *const c_void, 3);
}

/// Where the GE's reciprocal segments lie in the clear triangle's page
/// (`ge_recip_table`): its 48 bytes leave the rest of the page free.
const GE_RECIP_OFFSET: usize = 1024;

/// The GE's reciprocal segments (core ge_math `RECIP`: start, slope as
/// 128 float2) for the raw vertex programs' GE_DEPTH (nativeres_raw_v.cg
/// uRecip, uniform buffer 0); null without memory. They live in the clear
/// triangle's page (made with the basic programs), so they cost no memory.
pub fn ge_recip_table() -> *const c_void {
    match get() {
        Some(basic) if !basic.clear_triangle.is_null() => (basic.clear_triangle as *const u8).wrapping_add(GE_RECIP_OFFSET) as *const c_void,
        _ => null(),
    }
}

/// Where the GE's texel rules switched off lie in the clear triangle's page
/// (`ge_grid_off`), between its vertices and the reciprocal table.
const GE_GRID_OFF_OFFSET: usize = 512;

/// The textured fragment programs' `uGeGrid` without the centre texels (core
/// ge_grid `OFF`, draw.rs `bind_ge_grid`): bound when the rules are off for
/// a draw, and before any program reads it; null without memory.
pub fn ge_grid_off() -> *const c_void {
    match get() {
        Some(basic) if !basic.clear_triangle.is_null() => (basic.clear_triangle as *const u8).wrapping_add(GE_GRID_OFF_OFFSET) as *const c_void,
        _ => null(),
    }
}

/// Where the scissor's clip slots lie in the clear triangle's page
/// (`scissor_slots`), after the reciprocal table.
const SCISSOR_SLOTS_OFFSET: usize = GE_RECIP_OFFSET + 1024;
/// How many clip slots fit the rest of the page: slot 0 clips nothing.
pub const SCISSOR_SLOTS: usize = (4096 - SCISSOR_SLOTS_OFFSET) / core::mem::size_of::<nativeres_core::scissor::ClipPlanes>();

/// The vertex programs' scissor clip slots (core scissor.rs `ClipPlanes`,
/// uniform buffer 1: draw.rs `set_scissor`), `SCISSOR_SLOTS` of them, slot 0
/// `NO_CLIP`; null without memory. In the clear triangle's page too.
pub fn scissor_slots() -> *mut nativeres_core::scissor::ClipPlanes {
    match get() {
        Some(basic) if !basic.clear_triangle.is_null() => (basic.clear_triangle as *mut u8).wrapping_add(SCISSOR_SLOTS_OFFSET) as *mut _,
        _ => null_mut(),
    }
}

/// The clear's triangle in GPU memory: (-1, -1), (3, -1), (-1, 3) after
/// the projection, twice the screen in both directions; opaque black. The
/// GE's reciprocal table, the scissor's clip slots and the texel rules
/// switched off go into the same page (`ge_recip_table`, `scissor_slots`,
/// `ge_grid_off`).
fn make_clear_triangle() -> *mut ColorVertex {
    const _: () = assert!(GE_RECIP_OFFSET + 1024 <= SCISSOR_SLOTS_OFFSET && 3 * core::mem::size_of::<ColorVertex>() <= GE_RECIP_OFFSET);
    const _: () = assert!(3 * core::mem::size_of::<ColorVertex>() <= GE_GRID_OFF_OFFSET && GE_GRID_OFF_OFFSET + 16 <= GE_RECIP_OFFSET);
    const _: () = assert!(SCISSOR_SLOTS >= 8 && SCISSOR_SLOTS_OFFSET + SCISSOR_SLOTS * core::mem::size_of::<nativeres_core::scissor::ClipPlanes>() <= 4096);
    let Some(block) = crate::gpu_memory::gpu_input(b"NativeResClearTriangle\0", sys::pages(3 * core::mem::size_of::<ColorVertex>())) else {
        return null_mut();
    };
    let vertices = block.base as *mut ColorVertex;
    const BLACK: u32 = 0xFF00_0000;
    for (i, (x, y)) in [(0.0, 544.0), (1920.0, 544.0), (0.0, -544.0)].into_iter().enumerate() {
        // Safe: inside the block.
        unsafe { vertices.add(i).write(ColorVertex { x, y, z: 0.0, color: BLACK }) };
    }
    let table = block.base.wrapping_add(GE_RECIP_OFFSET) as *mut f32;
    for (i, (start, slope)) in nativeres_core::ge_math::RECIP.iter().enumerate() {
        // Safe: 256 floats from GE_RECIP_OFFSET fit the page (checked above).
        unsafe {
            table.add(2 * i).write(*start as f32);
            table.add(2 * i + 1).write(*slope as f32);
        }
    }
    let slots = block.base.wrapping_add(SCISSOR_SLOTS_OFFSET) as *mut nativeres_core::scissor::ClipPlanes;
    for i in 0..SCISSOR_SLOTS {
        // Safe: SCISSOR_SLOTS slots from SCISSOR_SLOTS_OFFSET fit the page (checked above).
        unsafe { slots.add(i).write(nativeres_core::scissor::NO_CLIP) };
    }
    let off = block.base.wrapping_add(GE_GRID_OFF_OFFSET) as *mut [f32; 4];
    // Safe: 16 bytes from GE_GRID_OFF_OFFSET fit before the table (checked above).
    unsafe { off.write(nativeres_core::ge_grid::OFF) };
    vertices
}
