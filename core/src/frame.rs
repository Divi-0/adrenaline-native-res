//! The description of one finished PSP frame, handed from the capture thread
//! to the Vita's display thread.
//!
//! A [`Frame`] is a plain `#[repr(C)]` struct with fixed-size arrays: it is
//! handed between threads in fixed memory blocks, and the dumps for the PC
//! replay hold it as bytes. All
//! positions are in PSP screen pixels (480x272); the display side scales
//! them to the Vita screen.

/// Upper limits per frame. Final Fantasy needs at most ~9000 vertices, MTX
/// Mototrax's Los Angeles race ~54,000 (10,400 draws, mostly 4-6 vertex
/// strips; as plain triangles that would be ~93,000, which is why 3D draws
/// are indexed).
pub const VITA_VERTICES: usize = 65536;
/// `VITA_VERTICES`, or with the feature `large-frame` (the PC replay) four
/// times that: replayed with every vertex decoded, the way a frame takes most
/// room, Need for Speed's races need ~97,000 vertices, and in a Vita's frame
/// a third of their draws was left out.
pub const MAX_VERTICES: usize = if cfg!(feature = "large-frame") { 4 * VITA_VERTICES } else { VITA_VERTICES };
/// Three per triangle.
pub const MAX_INDICES: usize = 3 * MAX_VERTICES;
/// A draw's indices are 16 bits, counted from its first vertex (the Vita
/// draws with 16-bit index buffers), so one draw has at most this many.
pub const MAX_DRAW_VERTICES: u32 = 65536;
pub const MAX_DRAWS: usize = 8192;
pub const MAX_TEXTURES: usize = 512;
/// MTX Mototrax loads a palette for nearly every one of its ~5000 index
/// texture draws; ~60 different ones per frame.
pub const MAX_PALETTE_WORDS: usize = 65536;
/// Slots of `Frame::texture_lookup` (twice MAX_TEXTURES: short probes).
pub const TEXTURE_LOOKUP_SLOTS: usize = 2 * MAX_TEXTURES;
/// Palettes one frame can hold (`Frame::palettes`): one per palette address
/// and length its draws use. MTX's Los Angeles race start: 470.
pub const MAX_FRAME_PALETTES: usize = 1024;
/// Slots of `Frame::palette_slots` (twice MAX_FRAME_PALETTES: short probes).
pub const PALETTE_SLOTS: usize = 2 * MAX_FRAME_PALETTES;
/// Entries of `Frame::transforms` (48 KiB; every frame slot has them): only
/// draws decoded on the CPU and left to the GPU's 3D program use them since
/// raw draws have their own (`raw_transforms`, 2026-11-16; MTX's race start
/// used 42 when raw draws were in here too). When the table is full, the CPU
/// transforms.
pub const MAX_TRANSFORMS: usize = 256;
/// Entries of `Frame::raw_transforms` (64 KiB): one per object a frame's raw
/// draws place (world matrix). Monster Hunter Freedom's village ~300+.
/// When the table is full, runs go the old way.
pub const MAX_RAW_TRANSFORMS: usize = 1024;
/// Entries of `Frame::raw_cameras` (11 KiB): view, projection, viewport and
/// the other registers raw draws share; a frame mostly has one or two.
pub const MAX_RAW_CAMERAS: usize = 64;
/// Entries of `Frame::light_sets` (39 KiB; every frame slot has them): the
/// lighting of GPU-lit draws (`GpuLights`), consecutive equal ones stored
/// once. When the table is full, the CPU lights the vertices. 104 since the
/// point lights' fields (2026-11-22; was 128 of 352 bytes, the same memory),
/// 96 since the stencil states' table (2026-11-22: memcheck was a page
/// short): the regression dumps use at most 32 (MHF's intro; GoW's game 24).
pub const MAX_LIGHT_SETS: usize = 96;
/// Entries of `Frame::raw_colors` (5 KiB; every frame slot has them): the
/// colour rules of raw draws, consecutive equal ones stored once. When the
/// table is full, runs go the old way. MTX's race start uses 3.
pub const MAX_RAW_COLORS: usize = 64;
/// Entries of `Frame::stencil_states` (the exact stencil states of the
/// frame's draws, `blend::StencilState`; 63: the index + 1 has 6 bits in
/// `Draw::blend`). God of War's gameplay uses ~10. When full, draws are
/// approximated as before (fragment alpha, no test).
pub const MAX_STENCIL_STATES: usize = 63;
/// Entries of `Frame::dither_matrices` (two bits in `Draw::tests`). Phantasy
/// Star Portable sets three matrices in a frame, Monster Hunter Freedom two.
pub const MAX_DITHER_MATRICES: usize = 4;
/// Each draw dithered with the matrix the GE has when it is drawn (true, the
/// default; PPSSPP: GPU/Software/DrawPixel.cpp, the matrix is part of the
/// draw's pixel state). False: the frame's last one for all of them, the old
/// way: Phantasy Star Portable's character creator had its background's
/// pattern turned around for races whose page ends on another matrix. Debug
/// `drawdither`; acts at capture.
pub static DITHER_PER_DRAW: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
/// Floats of `Frame::bone_floats` (96 KiB; every frame slot has them): the
/// bones of raw draws skinned in the shader, 12 per bone. MTX's race start
/// changes bones before nearly every rider part (4,584 floats used). When
/// full, runs go the old way: Monster Hunter Freedom's village intro needs
/// 17,280 (2026-11-16: with 8,192, 1,077 PRIMs / 5,919 vertices per frame
/// were decoded on the CPU, `cpu=tables_full`).
pub const MAX_BONE_FLOATS: usize = 24576;

/// One corner of a triangle.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameVertex {
    /// PSP screen pixels.
    pub x: f32,
    pub y: f32,
    /// Depth, the PSP's 16-bit depth value / 65535 (0..1, clamped). Only
    /// matters for draws with a depth test or depth writes (`Draw::tests`).
    pub z: f32,
    /// The clip-space w of a 3D vertex (1 for 2D): the GPU interpolates
    /// texture coordinates, colours and fog with it, for perspective.
    pub w: f32,
    /// Texture coordinates, 0..1 across the texture.
    pub u: f32,
    pub v: f32,
    /// RGBA, 0xAABBGGRR. Textured draws: the colour the texture is
    /// multiplied with (the texture function already applied).
    pub color: u32,
    /// PSP fog factor (draws with `draw_flags::FOG`): 1 = no fog, 0 = all
    /// fog colour; not clamped (the GPU interpolates, then clamps).
    pub fog: f32,
}

/// `Draw::flags` bits.
pub mod draw_flags {
    /// Uses `Draw::texture`; otherwise only vertex colours.
    pub const TEXTURED: u32 = 1 << 0;
    /// The draw blends (see `Draw::blend`).
    pub const BLEND: u32 = 1 << 1;
    /// Bilinear texture filtering (otherwise nearest).
    pub const LINEAR_FILTER: u32 = 1 << 2;
    /// Texture coordinates clamp instead of repeating.
    pub const CLAMP_U: u32 = 1 << 3;
    pub const CLAMP_V: u32 = 1 << 4;
    /// Colour doubling: the result of texture x colour is doubled (RGB only).
    pub const DOUBLE_COLOR: u32 = 1 << 5;
    /// Made of rectangles (sprites, tiles): every 6 vertices are one
    /// axis-aligned quad cut from the texture.
    pub const RECTANGLES: u32 = 1 << 6;
    /// 3D draw with fog: mixed toward `Draw::fog_color` by the vertices' `fog`.
    pub const FOG: u32 = 1 << 7;
    /// The vertices are in the vertex cache (`Frame::vertex_cache`), not in
    /// `Frame::vertices`: `first_vertex` and `vertex_count` are 0 and the
    /// indices count from the cache's first vertex. Always with a transform.
    pub const CACHED_VERTICES: u32 = 1 << 8;
    /// The draw's `first_index` / `index_count` are index runs, not
    /// indices: three words per run (primitive type, vertex count, first
    /// vertex), turned into triangle corners by whoever draws them
    /// (`Frame::draw_indices`; the display thread's DrawIndices writes them
    /// straight into the GPU's index buffer). The recorder thread's fast
    /// path writes runs (3 words per PRIM instead of 3 per triangle: the
    /// index writing moved to the display thread, which has time to spare).
    pub const INDEX_RUNS: u32 = 1 << 9;
    /// Back-face culling (CULL_FACE_ENABLE): only triangles of one winding
    /// on the screen are drawn. With `CULL_CCW` (the CULL register's 1) those
    /// whose corners a, b, c turn clockwise on the screen (y down: (b - a) x
    /// (c - a) > 0), without it the others: PPSSPP's software rasterizer
    /// (GPU/Software/TransformUnit.cpp SendTriangle, BinManager::AddTriangle
    /// keeps that cross product > 0). Strip triangles are stored with every
    /// second one's first two corners swapped (`strip_triangle`), so one
    /// winding holds for every triangle. Never on rectangles.
    pub const CULL: u32 = 1 << 10;
    pub const CULL_CCW: u32 = 1 << 11;
    /// The vertices are raw PSP vertices in the raw arena
    /// (`Frame::raw_vertices`, `raw_arena`), in the layout of
    /// `Draw::vertex_format`, read by the GPU as they are
    /// (nativeres_raw_v.cg). `first_vertex` is the byte offset of the
    /// arena window the indices count vertices from (`vertex_count` 0, but
    /// see `Draw::listed_span`).
    /// The indices are index runs (`INDEX_RUNS`: PRIMs whose vertices follow
    /// each other), or, for indexed PRIMs, a plain triangle list
    /// (`recorder::record_raw_converted`: the PSP's indices converted, each
    /// counted from the window; `Geometry::finish_raw_listed_draw`). Always
    /// with a transform (its `raw_uv`) and an entry of `Frame::raw_colors`
    /// (`Draw::raw_colors`), which finish the decoding. Only vertices in
    /// front of the near plane are drawn: the GPU clips triangles there (the
    /// CPU doesn't look at the positions).
    pub const RAW_VERTICES: u32 = 1 << 12;
    /// With `RAW_VERTICES`: the vertices are in PSP RAM, not the raw arena
    /// (zero copy, `raw_arena::ZERO_COPY`): `first_vertex` is the PSP
    /// address the indices (runs or a list) count vertices from (any
    /// alignment; the display maps PSP RAM for the GPU). The CPU never saw
    /// them, so `Frame::screen_corners` gives none.
    pub const RAW_PSP_RAM: u32 = 1 << 13;
    /// With `RAW_VERTICES`: rectangles (PRIM type 6, 3D) as raw sprites.
    /// Each sprite's two PSP vertices (A, the first corner, and B, the
    /// opposite one) are in the arena four times as A B pairs, one pair per
    /// corner, so vertex k of the window is pair k (A at 2k strides, B one
    /// stride after) and corner k % 4 of its sprite: 0 at A, 1 at (B x, A y),
    /// 2 at (A x, B y), 3 at B (nativeres_raw_sprite_v.cg; the CPU path's
    /// rules: colour and depth from B, flat, `raw_vertex::RawCorners`). Its
    /// index runs are `[RECTANGLES, sprites, first corner]`.
    pub const RAW_SPRITES: u32 = 1 << 14;
    /// The texture has mip levels (`texture_flags::LEVELS_SHIFT`, menu
    /// option "NativeRes Distant Textures" not "Sharp"): sampled with them,
    /// the GPU choosing the level, plus the bias in `MIP_BIAS_SHIFT`.
    pub const MIPS: u32 = 1 << 15;
    /// With `MIPS`: the GPU blends between two levels (the GE's "mip
    /// linear" minification filters).
    pub const MIP_LINEAR: u32 = 1 << 24;
    /// With `MIPS`: a level bias in 1/8 levels, signed (bits 16..24, i8):
    /// the GE's TEXLEVEL offset in "auto" mode, plus one level where the
    /// PSP's choice is wanted (the picture is twice the PSP's size, so the
    /// GPU would pick one level sharper). The display adds it to the GXM
    /// texture's lod bias field (31 + this).
    pub const MIP_BIAS_SHIFT: u32 = 16;
    pub const MIP_BIAS_MASK: u32 = 0xFF << MIP_BIAS_SHIFT;
    /// The PSP target's pixel format when it has 16 bits (bits 25..27,
    /// `TARGET_565` / `TARGET_5551` / `TARGET_4444`; 0 = 8888). The PSP
    /// cuts every pixel it writes there to 4..6 bits per channel, after
    /// blending: faint additive passes (MHF's fire glow) add nothing where
    /// our 8-bit targets add them up. The display then blends in the
    /// fragment program and cuts the colour the same way
    /// (`quantize_like_the_ge`).
    pub const TARGET_FORMAT_SHIFT: u32 = 25;
    pub const TARGET_FORMAT_MASK: u32 = 3 << TARGET_FORMAT_SHIFT;
    pub const TARGET_565: u32 = 1;
    pub const TARGET_5551: u32 = 2;
    pub const TARGET_4444: u32 = 3;
    /// With a 16-bit target: dithering on, `Frame::dither_matrix_of` added to
    /// the colour before it is cut.
    pub const DITHER: u32 = 1 << 27;
    /// With `MIPS`: the draw is in the GE's "slope" level mode and setting
    /// `slopemip` is on (`texture::SLOPE_MIP`): the level comes per pixel
    /// from its 1/w (`texture::slope_level`), not from the GPU. Its
    /// `texture::slope_base` (11 bits, signed, clamped: |GELog16(1/w)| stays
    /// far below 1024 for any depth, so the clamp changes no level) is in the
    /// `MIP_BIAS` bits (low 8) and bits 28..30 (high 3); no bias then.
    pub const MIP_SLOPE: u32 = 1 << 31;
    pub const MIP_SLOPE_HIGH_SHIFT: u32 = 28;

    /// `MIP_SLOPE` with `base` in its bits.
    pub fn pack_slope_base(base: i32) -> u32 {
        let bits = base.clamp(-1024, 1023) as u32 & 0x7FF;
        MIP_SLOPE | ((bits & 0xFF) << MIP_BIAS_SHIFT) | ((bits >> 8) << MIP_SLOPE_HIGH_SHIFT)
    }

    /// The slope base of a `MIP_SLOPE` draw's flags.
    pub fn slope_base(flags: u32) -> i32 {
        let bits = ((flags & MIP_BIAS_MASK) >> MIP_BIAS_SHIFT) | (((flags >> MIP_SLOPE_HIGH_SHIFT) & 7) << 8);
        ((bits << 21) as i32) >> 21
    }
}

#[cfg(test)]
mod slope_flag_tests {
    use super::draw_flags::*;

    #[test]
    fn the_slope_base_survives_the_flags() {
        for base in [-1024, -79, -1, 0, 1, 255, 256, 1023] {
            let flags = pack_slope_base(base) | MIPS | MIP_LINEAR | DITHER | TEXTURED;
            assert_eq!(slope_base(flags), base);
            assert_ne!(flags & MIP_SLOPE, 0);
        }
        assert_eq!(slope_base(pack_slope_base(5000)), 1023);
        assert_eq!(pack_slope_base(-1) & (MIP_LINEAR | TARGET_FORMAT_MASK | DITHER), 0, "other bits untouched");
    }
}

/// What the GE writes into a 16-bit target for an 8-bit colour channel
/// (0..255, already blended): `dither` added (-8..7, 0 without), clamped,
/// cut to `bits` bits (the GE drops the low bits), and widened back to 8
/// bits the way a 16-bit framebuffer is read (the top bits repeated below,
/// `color.rs` `expand`), since our targets keep 8 bits per channel.
/// One bit (5551's alpha) widens to 0 or 255.
pub fn quantize_like_the_ge(value: i32, dither: i32, bits: u32) -> u32 {
    let cut = ((value + dither).clamp(0, 255) as u32) >> (8 - bits);
    match bits {
        1 => cut * 255,
        _ => (cut << (8 - bits)) | (cut >> (2 * bits - 8)),
    }
}

/// Bits per channel (R, G, B, A) of a 16-bit target
/// (`draw_flags::TARGET_FORMAT_SHIFT`); None for 8888.
pub fn target_channel_bits(flags: u32) -> Option<[u32; 4]> {
    match (flags & draw_flags::TARGET_FORMAT_MASK) >> draw_flags::TARGET_FORMAT_SHIFT {
        draw_flags::TARGET_565 => Some([5, 6, 5, 0]),
        draw_flags::TARGET_5551 => Some([5, 5, 5, 1]),
        draw_flags::TARGET_4444 => Some([4, 4, 4, 4]),
        _ => None,
    }
}

/// Entry (`x`, `y`) of a dither matrix as the GE keeps it
/// (`Frame::dither_matrices`: row r in bits 16r..16r+16, four signed 4-bit
/// entries, column 0 lowest), for PSP pixel (`x`, `y`).
pub fn dither_value(matrix: u64, x: usize, y: usize) -> i32 {
    let nibble = (matrix >> (16 * (y % 4) + 4 * (x % 4))) & 0xF;
    ((nibble as i32) << 28) >> 28
}

/// The fast frame-read programs' cut of an 8-bit channel to 5 bits,
/// widened back, as bit operations (nativeres_textured_read_f.cg
/// READ_FAST: `v & 0xF8 | v >> 5`, four channels per instruction).
/// The same as `quantize_like_the_ge(v, 0, 5)` (tests).
pub fn cut_to_5_bits(value: u8) -> u8 {
    (value & 0xF8) | (value >> 5)
}

/// The blend of a fast frame-read program (`ReadVariant`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReadWay {
    /// Source alpha, one minus source alpha, add.
    Normal,
    /// Source alpha, one, add.
    Add,
    /// No blending.
    Off,
    /// Normal alpha blending by GXM, of the source cut to 5 bits first (no
    /// frame read): exact where the source alpha is 255 or 0 (most pixels
    /// of alpha-tested foliage), elsewhere GXM's rounding and no cut after
    /// the blend (one 5-bit step at most). Frame-read draws cost MHF's
    /// intro ~12-16 ms of GPU time (`read_variant`'s `exact_normal`).
    Precut,
    /// Normal alpha blending of an untextured source whose alpha is 0 at
    /// every vertex (`ReadVariant::for_invisible_source`): the GE's blend
    /// gives the target back unchanged (`ge_blend_term`), so the program
    /// only adds the dither to the target and cuts it again. Exact, and
    /// no colour maths: Monster Hunter Freedom draws a full-screen quad of
    /// alpha 0, dithered, every frame in the field (~6.5 ms of GPU time
    /// with the normal program).
    Invisible,
    /// One, one, reverse subtract (target minus colour, clamped at 0),
    /// untextured, into 565 without dither: NFS UR fades its trail buffer
    /// (an off-screen target) by a grey every frame. A term with factor
    /// 255 is the colour itself (`ge_blend_term`), so the GE's blend is
    /// max(d - s, 0), as the generic program works it out.
    Subtract,
    /// One, one, add: textured, without fog, undithered, into 565 (Need for
    /// Speed Underground Rivals' lamps mirrored on the road). A term with
    /// factor 255 is the colour itself (`ge_blend_term`), so the GE's blend
    /// is min(c + d, 255). No alpha test: a tested draw takes the generic
    /// program (vita draw.rs).
    One,
    /// The larger of colour and target per channel (the GE's MAX, which
    /// ignores its factors: packed one, one), textured, without fog,
    /// undithered, into 565. Need for Speed Underground Rivals' speed
    /// effect smears a small copy of the screen with several layers of
    /// it. No alpha test, as `One`.
    Max,
    /// `Normal` for draws lit with a separate specular colour (LIGHTMODE 1),
    /// which the other fast programs leave out: added after texturing, as
    /// the generic program does. Textured, without fog, undithered, into 565
    /// (`ReadVariant::with_specular`): the cars of Need for Speed
    /// Underground Rivals.
    NormalSpecular,
    /// `Off` with the separate specular colour, as `NormalSpecular`: an
    /// opaque source's normal blend (`for_opaque_source`).
    OffSpecular,
    /// `Add` for raw 3D sprites (`ReadVariant::for_sprites`): flat, so what
    /// is the same all over a sprite comes from its vertices
    /// (nativeres_sprite_add565test_f.cg: 23 instructions a pixel instead of 34,
    /// 8 instead of 14 where the alpha test kills it). Textured, alpha-tested, without
    /// fog, undithered, into 565: the tyre smoke and sparks of Need for Speed
    /// Underground Rivals, up to 4.5 million pixels a frame. Its texels' alpha
    /// is `SPRITE_FILTER_LOSS` lower than the texture unit's.
    SpriteAdd,
    /// Normal alpha blending of an untextured white source whose vertex
    /// alphas are all at most `WHITE_SOURCE_MAX_ALPHA`, dithered, into
    /// 5551 (`ReadVariant::for_white_source`, `white_source`): the source's
    /// terms need no floor (`ge_blend_term(255, a)` is a, and
    /// `ge_blend_term(a, a)` is 0 for such alphas), so the program blends
    /// with three multiply-adds and adds the dither without its floor and
    /// clamp. The same picture as `Normal` in fewer instructions: Monster
    /// Hunter Freedom's quest fields draw a full-screen white haze of
    /// vertex alphas 4, 0 and 13 every frame (~4.6 ms of GPU time with the
    /// normal program). Dithered programs only: a frame-read program
    /// without any iterated input hung the Vita's GPU (an undithered one
    /// would still read the colour, but stays out until a lab says which
    /// shape hangs).
    NormalWhite,
    /// `Add` of a textured draw without fog whose vertices are all white
    /// with one alpha and whose texels are all opaque, dithered, into 5551,
    /// untested (`ReadVariant::for_white_add`): the texel is the source
    /// colour, so its term is a multiply-add of it (`add_white_uniform`), no
    /// vertex colour, no perspective divide. Monster Hunter Freedom lays such
    /// a light over the whole screen in its forest camp: 54 -> 17
    /// instructions for every pixel.
    AddWhite,
    /// 8-bit targets only (`wide_variant`): source factor one, destination
    /// FIX B (through the alpha, `BLEND_FIX_B_ALPHA`), add, the source
    /// premultiplied as its BLEND_FIX says; with the stencil test, no
    /// stencil value (nativeres_textured_read_f.cg READ_FIXB). God of War's
    /// full-screen stencil-tested pass (~27 ms of its gameplay frame with
    /// the generic program) and its bloom downsampling.
    FixB,
    /// 8-bit targets only: `Normal` of untextured triangles of one color each,
    /// whose vertices bring the source's term in place of the color (core
    /// `flat_color`): 17 -> ~8 instructions. Persona 2's dark panels.
    NormalFlat,
}

/// `ReadWay::AddWhite`'s uniform for source alpha `alpha`: the source's term
/// ((2t + 1)(2a + 1)) / 1024 as texel share x [0] + [1]. Never whole (odd
/// numerator), so adding it to the target needs no floor before the cut's.
pub fn add_white_uniform(alpha: u32) -> [f32; 2] {
    let factor = (2 * alpha + 1) as f32;
    [factor * (255.0 / 512.0), factor / 1024.0]
}

/// One term of the GE's blend: colour `c` times factor `f` (both 0..255)
/// as ((2c + 1)(2f + 1)) >> 10 (PPSSPP GPU/Software/DrawPixel.cpp, probed
/// on hardware; nativeres_textured_read_f.cg does the same in floats).
pub fn ge_blend_term(c: u32, f: u32) -> u32 {
    ((2 * c + 1) * (2 * f + 1)) >> 10
}

/// The frame-read program a draw into a 16-bit target gets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReadVariant {
    /// The generic program: any format, blend and dithering, in floating
    /// point (uniforms).
    Generic,
    /// A fast one (5551, or 565 with `green6`): its blend; `keep_alpha` =
    /// the target's alpha stays (else the alpha is written, as blended);
    /// `dither` = the GE's dither value is added after the blend
    /// (`draw_flags::DITHER`); `green6` = a 565 target: green cut to 6 bits,
    /// the alpha written uncut as the generic program writes it (565 has no
    /// alpha; never `keep_alpha`); `fogless` = a textured 565 draw without
    /// fog: the program leaves the fog part out (exact: without fog the GE's
    /// fog formula gives the colour back); 5551 draws too, the normal and off
    /// ways undithered (`SHORT_5551`; with the alpha test they take the
    /// program with fog).
    ///
    /// `wide`: an 8-bit target (`wide_variant`): no cut, the alpha kept,
    /// never dithered or `green6`; `fogless` as for 565. `wide` without
    /// `keep_alpha` (`wide_stencil_variant`): the draw's stencil value is
    /// written as the alpha. A textured draw with fog whose fog is proven
    /// to change nothing (`fogless_twin`, core `fog_proof`) is `fogless` too.
    ///
    /// `stencil_test`: with `wide` and `keep_alpha`, the normal way only: the
    /// program also does the draw's stencil test on the target's alpha (its
    /// stencil state tests and writes nothing: `wide_stencil_test_variant`),
    /// as the generic program does. With `wide` and not `keep_alpha`: tested
    /// and the value written (`wide_stencil_mark_variant`: the normal way, and
    /// the additive one `fogless`). False everywhere else.
    Fast { way: ReadWay, keep_alpha: bool, dither: bool, green6: bool, fogless: bool, wide: bool, stencil_test: bool },
}

impl ReadVariant {
    /// The variant for an untextured draw whose vertices are all white
    /// with low alphas (`white_source`): a dithered normal alpha blend into
    /// 5551 becomes `ReadWay::NormalWhite` (the same picture), anything
    /// else stays as it is.
    pub fn for_white_source(self) -> ReadVariant {
        match self {
            ReadVariant::Fast { way: ReadWay::Normal, keep_alpha, dither: true, green6: false, fogless, wide: false, stencil_test: false } => {
                ReadVariant::Fast { way: ReadWay::NormalWhite, keep_alpha, dither: true, green6: false, fogless, wide: false, stencil_test: false }
            }
            other => other,
        }
    }

    /// The variant for a textured draw without fog and alpha test whose
    /// vertices are white with one alpha and whose texels are all opaque: a
    /// dithered add into 5551 becomes `ReadWay::AddWhite` (the same picture);
    /// None for any other.
    pub fn for_white_add(self) -> Option<ReadVariant> {
        match self {
            ReadVariant::Fast { way: ReadWay::Add, keep_alpha: false, dither: true, green6: false, wide: false, stencil_test: false, .. } => {
                Some(ReadVariant::Fast { way: ReadWay::AddWhite, keep_alpha: false, dither: true, green6: false, fogless: true, wide: false, stencil_test: false })
            }
            _ => None,
        }
    }

    /// The variant for a textured draw whose fragments get a separate
    /// specular colour: the fast program that adds it (`NormalSpecular`)
    /// where there is one, else the generic program; every other fast one
    /// leaves it out.
    pub fn with_specular(self) -> ReadVariant {
        match self {
            ReadVariant::Fast { way: ReadWay::Normal, keep_alpha: false, dither: false, green6: true, fogless: true, wide: false, stencil_test: false } => {
                ReadVariant::Fast { way: ReadWay::NormalSpecular, keep_alpha: false, dither: false, green6: true, fogless: true, wide: false, stencil_test: false }
            }
            _ => ReadVariant::Generic,
        }
    }

    /// The variant for raw 3D sprites without colour doubling that would
    /// take this one: `SpriteAdd`, if it has a program for it.
    pub fn for_sprites(self) -> Option<ReadVariant> {
        match self {
            ReadVariant::Fast { way: ReadWay::Add, keep_alpha: false, dither: false, green6: true, fogless: true, wide: false, stencil_test: false } => {
                Some(ReadVariant::Fast { way: ReadWay::SpriteAdd, keep_alpha: false, dither: false, green6: true, fogless: true, wide: false, stencil_test: false })
            }
            _ => None,
        }
    }

    /// The program of untextured triangles of one color each (core
    /// `flat_color`) in place of this one, if there is one: the normal blend
    /// into 8-bit targets that keeps the alpha.
    pub fn for_flat_source(self) -> Option<ReadVariant> {
        match self {
            ReadVariant::Fast { way: ReadWay::Normal, keep_alpha: true, dither: false, green6: false, wide: true, stencil_test: false, .. } => {
                Some(ReadVariant::Fast { way: ReadWay::NormalFlat, keep_alpha: true, dither: false, green6: false, fogless: false, wide: true, stencil_test: false })
            }
            _ => None,
        }
    }

    /// The same program without the fog step, for a textured draw whose
    /// fog changes nothing (every vertex's factor cut to 255: core
    /// `fog_proof`), if there is one: the 8-bit targets' normal and add
    /// ways (alpha kept or stencil written) and the 565 ones; None for the
    /// others (5551, FIX B, the generic program) and for one already
    /// fogless.
    pub fn fogless_twin(self) -> Option<ReadVariant> {
        match self {
            ReadVariant::Fast { way: way @ (ReadWay::Normal | ReadWay::Add), keep_alpha, dither: false, green6: false, fogless: false, wide: true, stencil_test } => {
                Some(ReadVariant::Fast { way, keep_alpha, dither: false, green6: false, fogless: true, wide: true, stencil_test })
            }
            ReadVariant::Fast {
                way: way @ (ReadWay::Normal | ReadWay::Invisible | ReadWay::Add | ReadWay::Off | ReadWay::Precut),
                keep_alpha,
                dither,
                green6: true,
                fogless: false,
                wide: false, stencil_test: false
            } => Some(ReadVariant::Fast { way, keep_alpha, dither, green6: true, fogless: true, wide: false, stencil_test: false }),
            _ => None,
        }
    }

    /// The variant for an untextured draw whose vertex alphas are all 0
    /// (so is every fragment's alpha: interpolated zeros): a normal alpha
    /// blend becomes `ReadWay::Invisible` (the same picture), anything
    /// else stays as it is.
    pub fn for_invisible_source(self) -> ReadVariant {
        match self {
            ReadVariant::Fast { way: ReadWay::Normal, keep_alpha, dither, green6, fogless, wide: false, stencil_test: false } => {
                ReadVariant::Fast { way: ReadWay::Invisible, keep_alpha, dither, green6, fogless, wide: false, stencil_test: false }
            }
            other => other,
        }
    }
}

/// The highest vertex alpha `ReadWay::NormalWhite` takes: up to 15 the
/// alpha lane's source term t(a, a) = ((2a + 1)^2) >> 10 is 0 (31^2 =
/// 961), from 16 on it is not.
pub const WHITE_SOURCE_MAX_ALPHA: u32 = 15;

/// True if every vertex is white (rgb 255) with an alpha of at most
/// `WHITE_SOURCE_MAX_ALPHA`: an untextured draw whose fragments are then
/// white too, their alphas interpolated between the vertices' (no higher).
pub fn white_source(vertices: &[FrameVertex]) -> bool {
    !vertices.is_empty()
        && vertices.iter().all(|vertex| vertex.color & 0x00FF_FFFF == 0x00FF_FFFF && vertex.color >> 24 <= WHITE_SOURCE_MAX_ALPHA)
}

/// 5551 draws without fog take their own shorter programs (`fogless` of the
/// normal and off ways, `ReadWay::AddWhite`), the same picture. Debug
/// `short5551`; off: the programs with fog, whose fog step changes nothing.
pub static SHORT_5551: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// What `ReadWay::SpriteAdd` takes off a sprite's alpha, in levels. The GE's
/// bilinear filter cuts twice, after the lerp along the row and after the one
/// between the rows (ppsspp-ref GPU/Software/Sampler.cpp SampleLinearLevelT),
/// so a texel between different ones comes out about a level below the exact
/// mix; the Vita's texture unit rounds it once, about half a level above and
/// below. One layer hardly shows it, but Need for Speed Underground Rivals
/// adds a hundred smoke sprites over each other, all soft in their alpha: 3 to
/// 14 levels too bright. A whole level off gives the GE's picture on the
/// average, without the cost of its filter. Not off the colour as well: that
/// came out 3 levels too dark against the PSP's picture.
pub const SPRITE_FILTER_LOSS: u32 = 1;

/// The sprite program (`ReadWay::SpriteAdd`) for an alpha-tested draw that
/// would take `variant`, if it is one of raw 3D sprites without colour
/// doubling, filtered (a nearest texel loses nothing).
pub fn sprite_program(flags: u32, variant: ReadVariant) -> Option<ReadVariant> {
    let raw = draw_flags::RAW_VERTICES | draw_flags::RAW_SPRITES | draw_flags::LINEAR_FILTER;
    if flags & (raw | draw_flags::DOUBLE_COLOR) != raw {
        return None;
    }
    variant.for_sprites()
}

/// The frame-read program for a draw into a 16-bit target with `flags`
/// and packed `blend` (`Draw::blend`), `keep_target_alpha` while a game
/// reads its targets' alpha (the PSP's stencil). As the Vita's 8-bit
/// path: without `keep_target_alpha` every draw writes the alpha (nobody
/// reads it, so its cut doesn't matter). The fast programs only cut to 5
/// bits: a draw that writes an alpha that is read (5551's one bit) gets
/// the generic one; so do BLEND_FIX draws (FIX B through the alpha: the
/// generic program's premultiply). `exact_normal`: normal alpha blends
/// read the frame and blend as the GE does, else `ReadWay::Precut`
/// (dithered ones always read: the dither comes after the blend, which
/// GXM would do). Dithered draws took the generic program until
/// 2026-11-18: MHF's full-screen fade quad cost ~9.6 ms of GPU time there.
pub fn read_variant(flags: u32, blend: u32, keep_target_alpha: bool, exact_normal: bool) -> ReadVariant {
    use crate::blend::{BLEND_ALPHA_ONLY, BLEND_ENABLED, BLEND_FIX_B_ALPHA, BLEND_WRITES_ALPHA};
    let format = (flags & draw_flags::TARGET_FORMAT_MASK) >> draw_flags::TARGET_FORMAT_SHIFT;
    let alpha_only = blend & BLEND_WRITES_ALPHA != 0 && blend & BLEND_ALPHA_ONLY != 0;
    let fix = blend & BLEND_ENABLED != 0 && blend & BLEND_FIX_B_ALPHA != 0;
    // 565 (NFS UR): the same programs with green cut to 6 bits.
    let green6 = format == draw_flags::TARGET_565;
    if !(format == draw_flags::TARGET_5551 || green6) || alpha_only || fix {
        return ReadVariant::Generic;
    }
    let dither = flags & draw_flags::DITHER != 0;
    let writes_alpha = !keep_target_alpha || blend & BLEND_WRITES_ALPHA != 0;
    if writes_alpha && keep_target_alpha && !(green6 && FAST_565_ALPHA.load(core::sync::atomic::Ordering::Relaxed)) {
        return ReadVariant::Generic;
    }
    let way = if blend & BLEND_ENABLED == 0 {
        ReadWay::Off
    } else {
        match (blend & 0xF, (blend >> 4) & 0xF, (blend >> 8) & 7) {
            (4, 5, 0) if exact_normal || dither => ReadWay::Normal,
            (4, 5, 0) => ReadWay::Precut,
            (4, 1, 0) => ReadWay::Add,
            // Zero, one (565, untextured): the target itself (source term
            // 0, destination term the target, as `ReadWay::Invisible`),
            // dithered and cut again.
            (0, 1, 0) if green6 && flags & draw_flags::TEXTURED == 0 => ReadWay::Invisible,
            // One, one, reverse subtract (565, untextured, undithered: the
            // one program made of it).
            (1, 1, 2) if green6 && flags & draw_flags::TEXTURED == 0 && !dither => ReadWay::Subtract,
            // One, one, add (565, textured, undithered, no fog: the one
            // program made of it).
            (1, 1, 0) if green6 && !dither && flags & (draw_flags::TEXTURED | draw_flags::FOG) == draw_flags::TEXTURED => ReadWay::One,
            // The larger of both, under the same conditions.
            (1, 1, 4) if green6 && !dither && flags & (draw_flags::TEXTURED | draw_flags::FOG) == draw_flags::TEXTURED => ReadWay::Max,
            _ => return ReadVariant::Generic,
        }
    };
    if green6 && !writes_alpha {
        return ReadVariant::Generic; // no 565 programs keep the alpha
    }
    // Textured draws without fog: the fog-free programs (565: every way;
    // 5551: the normal, add and off ways that write the alpha, where there
    // is one: vita programs.rs `with_made_fog`).
    let short_5551 = writes_alpha
        && matches!(way, ReadWay::Normal | ReadWay::Add | ReadWay::Off)
        && SHORT_5551.load(core::sync::atomic::Ordering::Relaxed);
    let fogless = (green6 || short_5551) && flags & draw_flags::TEXTURED != 0 && flags & draw_flags::FOG == 0;
    ReadVariant::Fast { way, keep_alpha: !writes_alpha, dither, green6, fogless, wide: false, stencil_test: false }
}

/// Whether 565 draws that write the alpha while the game reads its targets'
/// alpha take the fast 565 programs (`read_variant`) rather than the generic
/// one. The same pixels: 565 has no alpha bits, so the generic program's cut
/// leaves the blended alpha as it is (step 1), and without a stencil value
/// it writes that, as the fast ones do (`cut.a = value.a`). Draws with a
/// stencil state still take the generic one (vita draw.rs `stencil_way`).
/// Kenka Bancho's fight afterimage draws a 256x256 trail sprite into a 565
/// framebuffer: frozen frame GPU 56.2 -> 42.5 ms, 0 px in all four channels
/// (2026-12-08). Debug `fast565alpha 0|1`.
pub static FAST_565_ALPHA: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Whether normal and additive blends into 8-bit targets whose stencil
/// state writes a value without a test go through a frame-read program
/// (`wide_stencil_write`; which one: `wide_stencil_variant`). Debug
/// `widestencil 0|1|2`, replay `--no-wide-stencil`.
pub static WIDE_STENCIL_WRITE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Whether a normal or additive blend into an 8-bit target (`flags`,
/// packed `blend`) with stencil state `state` (`Frame::stencil_state_of`,
/// in frames that keep the target's alpha) blends as the GE does by a
/// frame-read program (the generic one, or `wide_stencil_variant`'s): a
/// value written without a test, which the program writes as the alpha
/// (nativeres_textured_read_f.cg uStencilWrite) while it blends the
/// colour with the GE's terms.
/// `wide_variant` leaves such draws to GXM (they write the alpha), whose
/// blending rounds once: Kenka Bancho draws its whole world so (stencil
/// ZERO, palettes of alpha 254 under a normal blend), the PSP's
/// ((2s + 1) 509) >> 10 + ((2d + 1) 3) >> 10 put the yard floor's
/// 160 / 158 / 157 over its sky (127 / 191 / 255) at 159 / 158 / 157,
/// GXM at 160: one level of red too bright over the screen (2026-12-05).
pub fn wide_stencil_write(flags: u32, blend: u32, state: Option<crate::blend::StencilState>) -> bool {
    WIDE_STENCIL_WRITE.load(core::sync::atomic::Ordering::Relaxed)
        && state.is_some_and(|state| state.test().is_none() && state.write().is_some())
        && matches!(wide_variant(flags, blend, false), Some(ReadVariant::Fast { way: ReadWay::Normal | ReadWay::Add, .. }))
}

/// The fast program for a draw `wide_stencil_write` names (`flags`, packed
/// `blend`): the 8-bit targets' normal or additive blend that writes the
/// draw's stencil value as the alpha (nativeres_textured_read_f.cg
/// READ_STENCIL, uStencilWrite), the same pixels as the generic program.
/// One program per way, with fog: a draw without fog gets its colour back
/// from the fog's formula (f = 255).
/// Kenka Bancho, GPU per frame, generic -> fast: temple yard 41.3 -> 17.4 ms
/// (frozen frame, 156 such draws), train 63 -> 18 ms (2026-12-05).
pub fn wide_stencil_variant(flags: u32, blend: u32) -> Option<ReadVariant> {
    match wide_variant(flags, blend, false) {
        Some(ReadVariant::Fast { way: way @ (ReadWay::Normal | ReadWay::Add), .. }) => {
            Some(ReadVariant::Fast { way, keep_alpha: false, dither: false, green6: false, fogless: false, wide: true, stencil_test: false })
        }
        _ => None,
    }
}

/// The frame-read program for a draw into an 8-bit target with `flags`
/// and packed `blend` (`Draw::blend`) that blends as the GE does: normal
/// alpha blends and additive ones (source alpha, one), `ReadWay::Normal` /
/// `Add` without the cut; textured blends with FIX B (`BLEND_FIX_B_ALPHA`)
/// the generic program, which blends any factors as the GE. None for GXM's
/// blending as before: other blends, dithered draws, draws that write an
/// alpha the game reads (`keep_target_alpha` and `BLEND_WRITES_ALPHA`: the
/// stencil's ways).
///
/// GXM rounds the whole blend once where the GE truncates each term
/// (`ge_blend_term`): every normal alpha blend came out ~0.5 levels
/// brighter, which piles up under overdraw (God of War's smoke and glow,
/// its bloom amplifying it: its picture 3-10 % brighter than Sony's,
/// 2026-11-23). The programs keep the target's alpha: either the game reads
/// it (its stencil, which these blends leave alone) or nobody does.
/// Measured instead and dropped: the GE's source term by the program with
/// GXM's rounded destination term (no frame read): half the gain at half
/// the GPU cost.
///
/// FIX B: God of War's bloom downsampling blends its small 1x targets as
/// texel x 0x55 + target x FIX B 0x55; GXM's rounded target term left the
/// bloom brighter (replay: title vs Sony's screen 2.87 -> 2.71, signed red
/// +1.33 -> +0.91; Vita: signed green / blue -0.35 each).
/// The generic program costs GoW's title ~+5..10 ms GPU (two passes into
/// the small 1x targets).
pub fn wide_variant(flags: u32, blend: u32, keep_target_alpha: bool) -> Option<ReadVariant> {
    use crate::blend::{BLEND_ENABLED, BLEND_FIX_B_ALPHA, BLEND_WRITES_ALPHA};
    let format = (flags & draw_flags::TARGET_FORMAT_MASK) >> draw_flags::TARGET_FORMAT_SHIFT;
    // The source times 2 x its alpha: no GXM blend does it, the generic
    // program always.
    if format == 0 && flags & draw_flags::TEXTURED != 0 && crate::blend::doubles_source_alpha(blend) {
        return Some(ReadVariant::Generic);
    }
    if format != 0 || blend & BLEND_ENABLED == 0 || flags & draw_flags::DITHER != 0 {
        return None;
    }
    if keep_target_alpha && blend & BLEND_WRITES_ALPHA != 0 {
        return None;
    }
    if blend & BLEND_FIX_B_ALPHA != 0 {
        // Textured only: the untextured way sets no uBlendFix. Source one,
        // destination FIX B (source alpha), add: the fast program.
        if flags & draw_flags::TEXTURED == 0 {
            return None;
        }
        if (blend & 0xF, (blend >> 4) & 0xF, (blend >> 8) & 7) == (1, 4, 0) {
            return Some(ReadVariant::Fast { way: ReadWay::FixB, keep_alpha: true, dither: false, green6: false, fogless: false, wide: true, stencil_test: false });
        }
        return Some(ReadVariant::Generic);
    }
    let way = match (blend & 0xF, (blend >> 4) & 0xF, (blend >> 8) & 7) {
        (4, 5, 0) => ReadWay::Normal,
        (4, 1, 0) => ReadWay::Add,
        _ => return None,
    };
    let fogless = flags & draw_flags::TEXTURED != 0 && flags & draw_flags::FOG == 0;
    Some(ReadVariant::Fast { way, keep_alpha: true, dither: false, green6: false, fogless, wide: true, stencil_test: false })
}

/// The fast program for a textured draw into an 8-bit target whose stencil
/// state (`state`) tests the target's alpha (the PSP's stencil) and writes
/// nothing, while the game reads that alpha: the normal blend of
/// `wide_variant` with the stencil test (nativeres_textured_read_f.cg
/// READ_STENCIL_TEST, uStencilTest as the generic program's), the same
/// pixels as the generic program, which these draws took before. None for
/// anything else (other blends, a stencil value written, FIX B).
/// Kenka Bancho's HUD flames (12 sprites over the fight, the generic program
/// costing ~2.2 ms of GPU a frame).
pub fn wide_stencil_test_variant(flags: u32, blend: u32, state: Option<crate::blend::StencilState>) -> Option<ReadVariant> {
    if flags & draw_flags::TEXTURED == 0 || !state.is_some_and(|state| state.test().is_some() && state.write().is_none()) {
        return None;
    }
    match wide_variant(flags, blend, true) {
        Some(ReadVariant::Fast { way: ReadWay::Normal, keep_alpha: true, fogless, wide: true, .. }) => Some(ReadVariant::Fast {
            way: ReadWay::Normal,
            keep_alpha: true,
            dither: false,
            green6: false,
            fogless,
            wide: true,
            stencil_test: true,
        }),
        _ => None,
    }
}

/// The fast program for a textured draw into an 8-bit target whose stencil
/// state (`state`) tests the target's alpha and writes a value where it
/// passes, while the game reads that alpha: the normal blend (one program,
/// with fog) or the additive one without fog
/// (nativeres_textured_read_f.cg READ_STENCIL with READ_STENCIL_TEST), the
/// same pixels as the generic program. None for anything else.
/// God of War draws blood, smoke and glow sprites so ("greater, 0x10", 0x10
/// written: each pixel once), up to ten in a frame of its fights.
pub fn wide_stencil_mark_variant(flags: u32, blend: u32, state: Option<crate::blend::StencilState>) -> Option<ReadVariant> {
    if flags & draw_flags::TEXTURED == 0 || !state.is_some_and(|state| state.test().is_some() && state.write().is_some()) {
        return None;
    }
    let (way, fogless) = match wide_variant(flags, blend, false) {
        Some(ReadVariant::Fast { way: ReadWay::Normal, .. }) => (ReadWay::Normal, false),
        Some(ReadVariant::Fast { way: ReadWay::Add, fogless: true, .. }) => (ReadWay::Add, true),
        _ => return None,
    };
    Some(ReadVariant::Fast { way, keep_alpha: false, dither: false, green6: false, fogless, wide: true, stencil_test: true })
}

/// Whether a draw filters its texture as the GE does (the GE_FILTER
/// programs: four point samples, positions in 1/16 texels, each lerp
/// truncated), not with the Vita's texture unit, which returns the
/// bilinear result rounded to 8 bits: a draw that samples one of our own
/// targets (`from_target`, a picture drawn this frame) with the linear
/// filter into an off-screen target (`into_offscreen`), drawn by our
/// textured or BLEND_FIX program. Not: 16-bit targets, alpha-tested draws,
/// the 8-bit normal / additive blends of `wide_variant` and stencil states
/// done by the generic program (`StencilWay::FrameRead`): frame-read
/// programs, which have no such variant.
///
/// God of War's bloom chain (2026-11-23): each pass sampling a target came
/// out ~0.5 levels brighter than the GE's truncating filter, the bloom
/// ~1.6 levels over the whole picture.
/// Off-screen draws only: the program costs ~27 ns a pixel (four dependent
/// texture reads); the off-screen ones are 1x and small (GoW +5..7 ms GPU,
/// ~80 % of the gain), draws onto the 2x screen cost +18 ms (title, its
/// bloom added) to +71 ms (gameplay, shadow textures). Textures from VRAM
/// or RAM keep the GPU's filter in most games (cost; the others:
/// game_quirks.rs `GE_TEXTURE_GAMES`).
/// (2026-11-23 the GE filter everywhere seemed to move other games further
/// from the PSP; re-measured 2026-11-24 with the current replay it is closer
/// in 27 of 28 scenes.)
pub fn ge_filter_read(
    flags: u32,
    tests: u32,
    blend: u32,
    stencil: crate::blend::StencilWay,
    keep_target_alpha: bool,
    from_target: bool,
    into_offscreen: bool,
) -> bool {
    from_target
        && into_offscreen
        && flags & draw_flags::TEXTURED != 0
        && flags & draw_flags::LINEAR_FILTER != 0
        && target_channel_bits(flags).is_none()
        && tests & test_flags::ALPHA_TEST == 0
        && match wide_variant(flags, blend, keep_target_alpha) {
            None => true,
            // FIX B (the generic or the FIX B program): frame-read
            // programs only while the game reads its targets' alpha (the
            // Vita's `BLEND_8888` 1).
            Some(ReadVariant::Generic | ReadVariant::Fast { way: ReadWay::FixB, .. }) => !keep_target_alpha,
            Some(_) => false,
        }
        && !matches!(stencil, crate::blend::StencilWay::FrameRead(_))
}

/// The corners of triangle `t` of a strip, counted from its first vertex:
/// t, t + 1, t + 2, with the first two swapped for odd t, so every triangle
/// of the strip turns the same way on the screen (the GE alternates the
/// winding it expects along a strip: `draw_flags::CULL`). The last corner
/// stays the newest vertex.
#[inline]
pub fn strip_triangle(t: u32) -> [u32; 3] {
    if t % 2 == 0 {
        [t, t + 1, t + 2]
    } else {
        [t + 1, t, t + 2]
    }
}

/// `Draw::tests` bits and fields.
pub mod test_flags {
    pub const ALPHA_TEST: u32 = 1 << 0;
    pub const DEPTH_TEST: u32 = 1 << 1;
    pub const STENCIL_TEST: u32 = 1 << 2;
    pub const LOGIC_OP: u32 = 1 << 3;
    pub const COLOR_TEST: u32 = 1 << 4;
    /// Depth writes off. Like on the PSP, a draw writes depth only when
    /// DEPTH_TEST is set (clears that write depth: DEPTH_TEST with "always").
    pub const DEPTH_WRITE_DISABLED: u32 = 1 << 5;
    /// Depth compare function (ZTEST register) in bits 8..11.
    pub const DEPTH_FUNCTION_SHIFT: u32 = 8;
    /// The draw's dither matrix (`draw_flags::DITHER`) in bits 6..8: its
    /// index in `Frame::dither_matrices`. Here because draws merge only with
    /// equal `tests`.
    pub const DITHER_MATRIX_SHIFT: u32 = 6;
    pub const DITHER_MATRIX_MASK: u32 = 3 << DITHER_MATRIX_SHIFT;
    /// Alpha compare function (ALPHA_TEST bits 0..3) in bits 12..15,
    /// reference value in bits 16..24, mask in bits 24..32 (both sides
    /// are ANDed with it before the compare).
    pub const ALPHA_FUNCTION_SHIFT: u32 = 12;
    pub const ALPHA_REFERENCE_SHIFT: u32 = 16;
    pub const ALPHA_MASK_SHIFT: u32 = 24;
}

/// `TextureDescriptor::flags` bits.
pub mod texture_flags {
    /// The draw ignores the texture's alpha (texture function "RGB"): decode
    /// it fully opaque so only the vertex alpha counts.
    pub const IGNORE_ALPHA: u16 = 1 << 0;
    /// The game's CPU copy of a framebuffer as it was a frame before
    /// (`copy_back`): the display reads it from its target's last picture.
    pub const PREVIOUS: u16 = 1 << 1;
    /// Mip levels beyond level 0 (bits 8..11, 0 = none): the texture comes
    /// with `levels + 1` levels, described in `Frame::texture_levels` at
    /// the texture's index. Part of the texture's identity, so a texture
    /// used with and without levels is cached twice.
    pub const LEVELS_SHIFT: u16 = 8;
    pub const LEVELS_MASK: u16 = 0x7 << LEVELS_SHIFT;
}

/// The GE's mip levels of a texture (`Frame::texture_levels`), level 0
/// included: where each level's texels are (physical PSP address), its row
/// stride in texels and its size (log2 width in bits 0..4, log2 height in
/// bits 4..8). Only `levels` of `texture_flags::LEVELS_SHIFT` + 1 entries
/// are used; each level is half the one before (the GPU's mip chains are),
/// else fewer levels are kept (`texture::describe_levels`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureLevels {
    pub address: [u32; 8],
    pub buffer_width: [u16; 8],
    pub log2_size: [u8; 8],
}

/// The level count of a texture (1: level 0 only).
pub fn texture_level_count(texture: &TextureDescriptor) -> u32 {
    (((texture.flags & texture_flags::LEVELS_MASK) >> texture_flags::LEVELS_SHIFT) + 1) as u32
}

/// A run of triangles (`index_count / 3`) drawn with the same state.
/// Triangle corners are `Frame::indices[first_index..][..index_count]`,
/// each counted from `first_vertex` (so 0 is `vertices[first_vertex]`).
/// Rectangles and 2D draws use their vertices in order (indices 0, 1, 2,
/// ...); 3D strips and fans share vertices between triangles.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Draw {
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub first_index: u32,
    pub index_count: u32,
    /// Index into `Frame::textures` when `TEXTURED` is set.
    pub texture: u32,
    pub flags: u32,
    /// The PSP framebuffer (VRAM address) this was drawn into.
    pub framebuffer: u32,
    /// GPU blending (`blend::Blend::pack`), 0 = blending off.
    pub blend: u32,
    /// Per-pixel tests that were enabled, see `test_flags`.
    pub tests: u32,
    /// Scissor rectangle in PSP pixels, inclusive.
    pub scissor_left: u16,
    pub scissor_top: u16,
    pub scissor_right: u16,
    pub scissor_bottom: u16,
    /// Fog colour (RGB, 0x00BBGGRR) when `FOG` is set.
    pub fog_color: u32,
    /// 0: the vertices are in screen space (PSP pixels, depth, w), as
    /// described at `FrameVertex`. n > 0: the vertices are in model space
    /// and the GPU turns them into screen space with
    /// `Frame::transforms[n - 1]` (`GpuTransform`; their u, v, colour are as
    /// usual, w and fog unused).
    pub transform: u32,
    /// `draw_flags::RAW_VERTICES`: the PSP's VERTEX_TYPE of the vertices
    /// (their layout and field formats). Other draws: 0, or for textured,
    /// linear-filtered ones the CPU transformed (`transform` 0), the
    /// viewport's centre on the screen (`set_screen_centre`).
    pub vertex_format: u32,
    /// `draw_flags::RAW_VERTICES`: how its vertices get their colour,
    /// `Frame::raw_colors[n - 1]`; 0 otherwise.
    pub raw_colors: u32,
    /// `draw_flags::RAW_VERTICES` skinned in the shader: where its bones
    /// start in `Frame::bone_floats`, + 1 (0: not skinned). As many bones as
    /// the format has weights, each 3 rows of 4 floats (row r: the bone's
    /// r-th coordinate from the raw x, y, z, 1). The skinned position is the
    /// weighted sum (weights times `VertexFormat::weight_scale`); the
    /// transform's rows (`Transform::skinned_row_transform`) take it on.
    /// Normals skin with the same 3x3 parts. On the draw, not the
    /// transform: bones change for nearly every rider part, and different
    /// transforms filled the table.
    pub bones: u32,
}

/// How the GPU turns a model-space vertex (x, y, z) into the screen-space
/// vertex the CPU used to work out (`transform::RowTransform::apply`, the
/// same formula; `to_screen` is it on the CPU):
///
/// ```text
/// clip  = rows . (x, y, z, 1)            (one dot product per row)
/// x     = viewport[0] + viewport[2] * clip.x / clip.w
/// y     = viewport[1] + viewport[3] * clip.y / clip.w
/// depth = clamp(depth[0] + depth[1] * clip.z / clip.w, 0, 1)
/// fog   = fog_row . (x, y, z, 1)          (draws with draw_flags::FOG)
/// ```
///
/// Only vertices in front of the near plane (clip.z >= -clip.w, clip.w > 0)
/// are drawn this way; the CPU clips the others as before.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuTransform {
    /// Projection x view x world (and the bone, the position scale), row
    /// by row.
    pub rows: [[f32; 4]; 4],
    /// Fog factor row; (0, 0, 0, 1) without fog (fog 1 = none).
    pub fog_row: [f32; 4],
    /// Viewport origin x, y and scale x, y.
    pub viewport: [f32; 4],
    /// Depth centre and scale (already divided by 65535), then two zeros.
    pub depth: [f32; 4],
    /// Lit draws lit by the GPU: the 3x3 matrix taking the vertices'
    /// normals to world space (world x bone; negated for REVERSENORMAL), row
    /// by row, w 0. Zeros for other draws.
    pub normal_rows: [[f32; 4]; 3],
    /// Lit draws lit by the GPU: the number of their `Frame::light_sets`
    /// entry + 1 (0: the vertex colour as it is), a float for the shader,
    /// then three zeros. Their vertices hold the raw vertex colour and the
    /// normal packed into `w` (`lighting::pack_normal`).
    pub light_set: [f32; 4],
    /// Raw draws (`draw_flags::RAW_VERTICES`; zeros for others): texture
    /// coordinates are raw x (u, v scale) + (u, v offset): TEXTURE_SCALE and
    /// OFFSET with the format's scale (1/128, 1/32768, 1) folded in, as
    /// `RowTransform` has them. Positions need nothing: `rows` already
    /// hold the position scale. (The colour rules are a table of their own,
    /// `RawColors`: in the transform they made neighbouring entries differ
    /// and filled the table at MTX's race start.)
    pub raw_uv: [f32; 4],
}

/// What a raw draw's vertex program multiplies its vertices with, apart from
/// the object (`RawTransform`): the GE's view and projection matrices and the
/// registers the transform reads, as they are (`raw_blocks`). Shared by every
/// object a camera sees; a new entry only when one of them changes.
///
/// A raw vertex goes as the PSP's GE (and PPSSPP's vertex shaders,
/// VertexShaderGenerator.cpp) takes it: the raw position times the format's
/// scale, skinned (`Draw::bones`), world, view, projection, one after the
/// other (`raw_blocks::clip_vertex`):
///
/// ```text
/// model = skin(position x scale)              (or position x scale)
/// world = world rows . (model, 1)
/// view  = view rows . (world, 1)
/// clip  = projection rows . (view, 1)
/// x     = viewport[0] + viewport[2] * clip.x / clip.w   (as GpuTransform)
/// depth = depth[0] + depth[1] * clip.z / clip.w
/// fog   = (view.z * fog[0] + fog[1]) * fog[2]
/// u, v  = raw u, v x format scale x texture[0..2] + texture[2..4]
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawCamera {
    /// The view matrix (4x3), row by row.
    pub view: [[f32; 4]; 3],
    /// The projection matrix (4x4), row by row.
    pub projection: [[f32; 4]; 4],
    /// Viewport origin x, y (the screen offset taken off) and scale x, y.
    pub viewport: [f32; 4],
    /// Depth centre and scale (already divided by 65535), then the screen
    /// offset x, y (the raw programs read only the first two; `near_cut`).
    pub depth: [f32; 4],
    /// With fog: 1, FOG_END, FOG_SCALE, 0, so fog = (view z + end) x scale;
    /// without: 0, 1, 1, 0 (fog 1 = none).
    pub fog: [f32; 4],
    /// TEXTURE_SCALE u, v and TEXTURE_OFFSET u, v.
    pub texture: [f32; 4],
}

/// One object of a frame's raw draws (`Draw::transform` of a draw with
/// `draw_flags::RAW_VERTICES`): its world matrix, the camera that sees it
/// and, for draws lit by the GPU, its lights. Written by `raw_blocks` only
/// when the GE's world matrix, registers or lights changed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawTransform {
    /// The world matrix (4x3), row by row.
    pub world: [[f32; 4]; 3],
    /// Its `Frame::raw_cameras` entry (an index, not + 1).
    pub camera: u16,
    /// Its `Frame::light_sets` entry + 1 (0: not lit by the GPU).
    pub light_set: u16,
    /// What it was written from (`raw_blocks`): the transform inputs' change
    /// numbers and the lighting's key, so the next draw with the same inputs
    /// finds it without comparing anything.
    pub inputs_change: u32,
    pub lighting_change: u32,
    pub lighting_key: u32,
}

impl RawTransform {
    /// Whether a draw with `other` in this one's place is the same: the world
    /// matrix (its bits), the camera and the lights. (The rest is bookkeeping.)
    #[inline]
    pub fn same_object(&self, other: &RawTransform) -> bool {
        (self.camera, self.light_set) == (other.camera, other.light_set)
            && self.world.iter().flatten().zip(other.world.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// The same for two that are the `same_object`.
    #[inline]
    pub fn object_hash(&self) -> u32 {
        let matrix = self.world.iter().flatten().map(|value| value.to_bits());
        crate::kept::hash(matrix.chain([self.camera as u32 | (self.light_set as u32) << 16]))
    }
}

/// How a raw draw's vertices get their colour (`raw_vertex`,
/// nativeres_raw_v.cg): what the CPU path's `base_color` and `frame_color`
/// do. Colours as whole numbers 0..255 per channel (RGBA), so the shader's
/// integer steps are exact.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawColors {
    /// The colour of vertices without one, or the material of lit ones.
    pub material: [f32; 4],
    /// Lit without lights: AMBIENT_COLOR and AMBIENT_ALPHA; MATERIAL_EMISSIVE
    /// (RGB, alpha 0).
    pub ambient: [f32; 4],
    pub emissive: [f32; 4],
    /// [lighting (`raw_vertex::lighting`): 0 none, 1 lit without lights with
    /// the vertex colour as material (MATERIAL_UPDATE), 2 lit with
    /// `material`, 3 lit with lights by the GPU (the transform's light set);
    /// 1 = alpha made 255 (unblended draws); texture function "replace": 0
    /// no, 1 RGB white (vertex alpha kept), 2 all white; 1 = alpha doubled
    /// (at most 255; blend factor "doubled source alpha", after the opaque
    /// rule, before replace)].
    pub rules: [f32; 4],
    /// Blend factor FIX A (`blend::Blend::source_scale`): RGB 0..255 and
    /// w 1, last of all the colour becomes `blend::scale_color` of it;
    /// zeros (w 0) = none. Raw like the draws they cover: MTX's puddles
    /// draw water with FIX A over raw ground with an equal-depth GEQUAL, and
    /// the two paths' depths differed by a few ulps (32x32 tile squares).
    pub scale: [f32; 4],
    /// Texgen (`transform::Texgen::raw_form`): the texture coordinates'
    /// scale u, v and offset u, v (the program's uRawUv) in place of the
    /// camera's (`raw_blocks::raw_uv_of`), where `texgen_source[0]` is 1
    /// (texgen from the raw texture coordinates); 0: no texgen. 2: texgen
    /// from the normalized normal n (`Texgen::raw_rows`): u = `texgen` . (n, 1),
    /// v = `texgen_v` . (n, 1) (nativeres_raw_normaltexgen_v.cg).
    pub texgen: [f32; 4],
    pub texgen_v: [f32; 4],
    pub texgen_source: [f32; 4],
}

/// The lighting of GPU-lit draws (`lighting::Lights::gpu`), world space:
/// what nativeres_3d_v.cg gets as uniforms (same names, same order) and
/// `GpuLights::color` computes on the CPU (the PC replay). Unused lights are
/// all zeros.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuLights {
    /// Per light: towards it (normalized), w 0 (directional lights); a
    /// point light's position (world space), w 1.
    pub to_light: [[f32; 4]; 4],
    /// Per light: the specular half vector (normalized; 0 if none), w 0
    /// (directional lights); a point light's constant, linear and quadratic
    /// attenuation, w 0 (its lights have no specular on the GPU: the half
    /// vector would depend on the vertex).
    pub half: [[f32; 4]; 4],
    /// Per light: its diffuse colour (0..1); a: 1 = powered diffuse.
    pub diffuse: [[f32; 4]; 4],
    /// Per light: its specular colour (0..1); a: 1 = it has specular.
    pub specular: [[f32; 4]; 4],
    /// The global ambient light plus every directional light's ambient
    /// colour (RGB), AMBIENT_ALPHA (a).
    pub ambient: [f32; 4],
    /// MATERIAL_EMISSIVE (RGB); a: the specular coefficient.
    pub emissive: [f32; 4],
    /// MATERIAL_AMBIENT and MATERIAL_ALPHA.
    pub material_ambient: [f32; 4],
    /// MATERIAL_DIFFUSE (RGB); a: 1 = the result's alpha is 1 (unblended
    /// draws, as `recorder::Prepared::frame_color` makes them).
    pub material_diffuse: [f32; 4],
    /// MATERIAL_SPECULAR (RGB); a: 1 = separate specular (LIGHTMODE 1):
    /// the shader adds the specular part after texturing.
    pub material_specular: [f32; 4],
    /// 1 where the ambient, diffuse, specular colour (x, y, z) is the
    /// vertex colour (MATERIAL_UPDATE, vertices with a colour); w 1 =
    /// REVERSE_NORMAL: raw draws turn their normals around (the 3D program
    /// has its normal rows negated instead and doesn't read w).
    pub from_vertex: [f32; 4],
    /// Per point light: its ambient colour (RGB, attenuated with its
    /// diffuse part, as PPSSPP's shader does), w 0; zeros for directional
    /// lights (theirs is in `ambient`). Only the point-light raw programs
    /// read it (`DIRECTIONAL_LIGHT_FLOATS` is what the others get).
    pub light_ambient: [[f32; 4]; 4],
}

/// The floats of `GpuLights` the programs for directional lights read
/// (nativeres_3d_v.cg, the raw programs but the point-light ones): all but
/// `light_ambient`.
pub const DIRECTIONAL_LIGHT_FLOATS: u32 = (core::mem::offset_of!(GpuLights, light_ambient) / 4) as u32;
const _: () = assert!(DIRECTIONAL_LIGHT_FLOATS == 88);

/// `Geometry::add_*` check whether an entry repeats the last one by its
/// bits rather than as floats (`PartialEq`: on the A9 each float compare is
/// a VFP compare plus a `vmrs` that stalls the pipeline, up to 44 for a
/// transform, 88 for a light set). Exact for that: equal bits are equal
/// entries; only +0.0 / -0.0 count as different, at worst one more entry.
/// Live A/B 2026-11-08: no measurable difference (recorder busy ~31.5 ms
/// either way; the float compare stops at the first difference).
const GPU_TRANSFORM_WORDS: usize = core::mem::size_of::<GpuTransform>() / 4;
const GPU_LIGHTS_WORDS: usize = core::mem::size_of::<GpuLights>() / 4;
const _: () = assert!(core::mem::size_of::<GpuTransform>() == 48 * 4);
const RAW_COLORS_WORDS: usize = core::mem::size_of::<RawColors>() / 4;
const _: () = assert!(core::mem::size_of::<RawColors>() == 32 * 4);
const _: () = assert!(core::mem::size_of::<GpuLights>() == 104 * 4);

impl GpuTransform {
    /// Its floats as bits.
    pub fn words(&self) -> &[u32; GPU_TRANSFORM_WORDS] {
        // Safe: `repr(C)`, nothing but f32s (no padding, size checked above),
        // and any f32's bits are a valid u32.
        unsafe { &*(self as *const GpuTransform as *const [u32; GPU_TRANSFORM_WORDS]) }
    }
}

impl RawColors {
    /// Its floats as bits.
    pub fn words(&self) -> &[u32; RAW_COLORS_WORDS] {
        // Safe: as `GpuTransform::words`.
        unsafe { &*(self as *const RawColors as *const [u32; RAW_COLORS_WORDS]) }
    }
}

const RAW_CAMERA_WORDS: usize = core::mem::size_of::<RawCamera>() / 4;

impl RawCamera {
    /// Its floats as bits.
    pub fn words(&self) -> &[u32; RAW_CAMERA_WORDS] {
        // Safe: as `GpuTransform::words` (size checked below).
        unsafe { &*(self as *const RawCamera as *const [u32; RAW_CAMERA_WORDS]) }
    }
}

impl GpuLights {
    /// Its floats as bits.
    pub fn words(&self) -> &[u32; GPU_LIGHTS_WORDS] {
        // Safe: as `GpuTransform::words`.
        unsafe { &*(self as *const GpuLights as *const [u32; GPU_LIGHTS_WORDS]) }
    }
}

impl GpuTransform {
    /// The screen-space vertex the GPU makes of `vertex` (model space), with
    /// the same operations in the same order as `RowTransform::apply`, so
    /// the same numbers to the bit (the PC replay draws with it).
    pub fn to_screen(&self, vertex: &FrameVertex) -> FrameVertex {
        let (x, y, z) = (vertex.x, vertex.y, vertex.z);
        let dot = |r: &[f32; 4]| r[0] * x + r[1] * y + r[2] * z + r[3];
        let [clip_x, clip_y, clip_z, clip_w] = self.rows.map(|row| dot(&row));
        let over_w = 1.0 / clip_w;
        FrameVertex {
            x: self.viewport[0] + self.viewport[2] * clip_x * over_w,
            y: self.viewport[1] + self.viewport[3] * clip_y * over_w,
            z: (self.depth[0] + self.depth[1] * clip_z * over_w).clamp(0.0, 1.0),
            w: clip_w,
            u: vertex.u,
            v: vertex.v,
            color: vertex.color,
            // Cut to 8 bits as the GE does (nativeres_3d_v.cg too); without
            // fog (row 0, 0, 0, 1) 1 stays, which draws the same as 255/256.
            fog: match dot(&self.fog_row) {
                fog if self.fog_row != [0.0, 0.0, 0.0, 1.0] => crate::transform::ge_fog_factor(fog),
                fog => fog,
            },
        }
    }
}

/// Depth bias units the GPU gives a draw whose corners the CPU transformed
/// (no `Draw::transform`, no raw vertices) with an "or equal" depth test
/// (`<=` 5: minus, `>=` 7: plus; `units` > 0), so it passes where the GE's
/// equal depths pass. The CPU's float maths and the GPU's vertex programs
/// round differently: Kenka Bancho's cars draw their paint as raw vertices
/// (GPU) and an additive reflection over the same triangles on the CPU
/// route (texgen), ">=" against the paint; the two depths differed by up
/// to ~3 GXM units, the reflection failed at scattered pixels and the
/// pattern moved with the car (a stipple flicker). 0 for every other draw
/// and test (a strict test must still fail on equal depths, as on the PSP).
///
/// Nor for a flat draw that writes depth (every corner at one depth, read
/// from `vertices`, the frame's: a HUD panel; `UNBIASED_FLAT_WRITES`):
/// GXM's bias moves the depth it writes too, the whole plane, so the next
/// element drawn at its depth fails against it as a whole where the GE
/// passes. NFS UR's race minimap: its box (CPU corners all at screen depth
/// 31042.55, "<=", depth written) wrote 8 units nearer and the track line
/// drawn over it at the same depth (raw, GPU; the GE floors both to 31042,
/// ppsspp-ref GPU/Software/TransformUnit.cpp `Floor4(scaled[2])`, and
/// passes the tie) was left out; unbiased, the line passes (Vita,
/// 2026-12-10). 3D draws that write depth keep the bias: NFS's cars draw a
/// CPU-route pass over their GPU-drawn one, which without it loses pixels
/// along the edges (menu and race: farther from Sony).
pub fn cpu_corner_depth_bias(draw: &Draw, vertices: &[FrameVertex], units: i32) -> i32 {
    if units <= 0 || draw.transform != 0 || draw.flags & draw_flags::RAW_VERTICES != 0 || draw.tests & test_flags::DEPTH_TEST == 0 {
        return 0;
    }
    if draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0
        && UNBIASED_FLAT_WRITES.load(core::sync::atomic::Ordering::Relaxed)
        && corners_at_one_depth(draw, vertices)
    {
        return 0;
    }
    match (draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 7 {
        5 => -units,
        7 => units,
        _ => 0,
    }
}

/// The whole GXM depth bias of a draw with CPU-made corners: [factor, units],
/// the units from `cpu_corner_depth_bias` and, where there are any, `slope`
/// times the triangle's depth slope per pixel the same way.
///
/// A corner that lies on a step of the GPU's sub-pixel grid can snap to the
/// one step as the CPU made it and to the next as the vertex program did:
/// the positions differ by ~0.0001 pixel. The triangle's depth plane then
/// tilts by slope x one grid step, on steep triangles past any units, and
/// the whole triangle fails its test for that frame (measured on the Vita,
/// 2026-12-17: one paused frame redrawn at random shifts under 1/16 pixel,
/// Kenka Bancho's bus 13 losses in 1,831 redraws, with slope 1 none). One
/// whole pixel of slope is GXM's smallest step and more than needed; it
/// moved 20 pixels of that frame, at the tyre's edge.
pub fn cpu_corner_bias(draw: &Draw, vertices: &[FrameVertex], units: i32, slope: i32) -> [i32; 2] {
    let units = cpu_corner_depth_bias(draw, vertices, units);
    [units.signum() * slope, units]
}

/// Flat draws that write depth take no CPU-corner depth bias
/// (`cpu_corner_depth_bias`; true, default since 2026-12-10), or take it as
/// the others (false, before). Debug `flatwrites`.
pub static UNBIASED_FLAT_WRITES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The draw's corners (its range of `vertices`, at least one) all have the
/// same depth. Stops at the first that differs.
fn corners_at_one_depth(draw: &Draw, vertices: &[FrameVertex]) -> bool {
    let first = draw.first_vertex as usize;
    let Some(corners) = first.checked_add(draw.vertex_count as usize).and_then(|end| vertices.get(first..end)) else {
        return false;
    };
    corners.first().is_some_and(|head| corners.iter().all(|corner| corner.z == head.z))
}

impl Draw {
    /// Its dither matrix's index in `Frame::dither_matrices`.
    pub fn dither_matrix_index(&self) -> usize {
        ((self.tests & test_flags::DITHER_MATRIX_MASK) >> test_flags::DITHER_MATRIX_SHIFT) as usize
    }

    /// Notes the viewport's centre (PSP pixels, screen offset taken off) of
    /// a draw the CPU transformed, in `vertex_format`: x and y in 1/16
    /// pixels, 16 bits each (the GE's registers are multiples of it). The GE
    /// rounds a transformed vertex toward it (texel_grid `subpixel`), a
    /// through-mode one down. Left 0 (as through mode) if it doesn't fit.
    pub fn set_screen_centre(&mut self, (x, y): (f32, f32)) {
        let fits = |value: f32| value.abs() < 2047.0;
        self.vertex_format = if fits(x) && fits(y) { ((x * 16.0) as i32 as u32) << 16 | ((y * 16.0) as i32 as u32 & 0xFFFF) } else { 0 };
    }

    /// The centre noted by `set_screen_centre`.
    pub fn screen_centre(&self) -> Option<(f32, f32)> {
        if self.vertex_format == 0 || self.transform != 0 || self.flags & draw_flags::RAW_VERTICES != 0 {
            return None;
        }
        let part = |bits: u32| bits as u16 as i16 as f32 / 16.0;
        Some((part(self.vertex_format >> 16), part(self.vertex_format)))
    }

    /// Everything but the vertex and index ranges is the same: the two can
    /// be one GPU draw. Field by field rather than comparing copies, as it
    /// runs for every PSP draw (MTX: ~10,000 per frame). Keep it complete
    /// when `Draw` gets a field (the size check below notices a new one).
    #[inline]
    /// A listed raw draw in PSP RAM (`draw_flags::RAW_PSP_RAM` without
    /// `INDEX_RUNS`): the vertex numbers its indices can hold, `first..end`,
    /// as the capture bounded them (`Geometry::finish_raw_listed_draw`,
    /// `span_words`), if known. Every index lies in it, so those vertices
    /// hold every vertex the draw uses (`first` may be lower than its lowest
    /// index, down to 0).
    pub fn listed_span(&self) -> Option<(u32, u32)> {
        let listed_in_psp_ram = self.flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM | draw_flags::INDEX_RUNS)
            == draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM;
        (listed_in_psp_ram && self.vertex_count != 0).then_some((self.vertex_count >> 17, self.vertex_count & 0x1_FFFF))
    }

    pub fn same_state(&self, other: &Draw) -> bool {
        self.texture == other.texture
            && self.flags == other.flags
            && self.framebuffer == other.framebuffer
            && self.blend == other.blend
            && self.tests == other.tests
            && self.scissor_left == other.scissor_left
            && self.scissor_top == other.scissor_top
            && self.scissor_right == other.scissor_right
            && self.scissor_bottom == other.scissor_bottom
            && self.fog_color == other.fog_color
            && self.transform == other.transform
            && self.vertex_format == other.vertex_format
            && self.raw_colors == other.raw_colors
            && self.bones == other.bones
    }
}

/// Everything needed to decode one PSP texture on the display side.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureDescriptor {
    /// Physical PSP address of the pixel data.
    pub address: u32,
    /// Row stride in pixels.
    pub buffer_width: u32,
    pub width: u16,
    pub height: u16,
    /// TEXTURE_FORMAT value (see `command::TEXTURE_FORMAT_NAMES`).
    pub format: u8,
    /// Pixels are stored in 16-byte x 8-row blocks.
    pub swizzled: u8,
    /// `texture_flags` bits.
    pub flags: u16,
    /// The raw CLUT_FORMAT register: palette entry format, index shift,
    /// mask and start. Only used by palette formats.
    pub clut_format: u32,
    /// Where the palette was copied in `Frame::palette_words`.
    pub palette_offset: u32,
    pub palette_word_count: u32,
    /// Identifies the palette contents, for texture caching. While the
    /// frame is recorded: the palette's index in `Frame::palettes` (its
    /// words aren't copied yet); the hash of its words once the frame is
    /// finished (`Frame::resolve_palette_hashes`).
    pub palette_hash: u32,
}

/// One palette of a frame (`Frame::palettes`): the PSP memory a CLUT_LOAD
/// loaded it from and where its words go in `Frame::palette_words`. The
/// capture thread only reserves the place; the words are copied from PSP
/// memory by the draw stream's copier and stored by the recorder thread
/// (`Geometry::fill_palette`), off the capture thread (see
/// `recorder::LoadedPalette`); for the capture thread's own draws the
/// copier stores them itself (`copy_tasks::Layout::Palette`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FramePalette {
    /// Physical address of the loaded words; 0 for words restored from a
    /// saved state (`recorder::LoadedPalette::load_state`).
    pub address: u32,
    pub word_count: u32,
    /// Where its words are in `Frame::palette_words`.
    pub offset: u32,
}

#[repr(C)]
pub struct Frame {
    pub frame_number: u32,
    /// The framebuffer the game displayed; draws into other framebuffers
    /// (off-screen rendering) are not shown.
    pub shown_framebuffer: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub draw_count: u32,
    pub texture_count: u32,
    pub palette_word_count: u32,
    /// Set when something didn't fit into the fixed-size arrays.
    pub overflowed: u32,
    /// The index `add_texture` returned last, checked first next time
    /// (consecutive draws mostly use the same texture). Only meaningful
    /// while recording.
    pub last_texture: u32,
    pub vertices: [FrameVertex; MAX_VERTICES],
    pub indices: [u16; MAX_INDICES],
    pub draws: [Draw; MAX_DRAWS],
    pub textures: [TextureDescriptor; MAX_TEXTURES],
    /// The palettes' words (`Frame::palettes`). Part of the geometry: the
    /// recorder thread fills them (the capture thread only reserves them).
    pub palette_words: [u32; MAX_PALETTE_WORDS],
    /// Only used while recording: the frame's textures by a hash of their
    /// descriptor (index + 1, 0 = empty; linear probing), so `add_texture`
    /// finds one without comparing it with every texture of the frame (MTX:
    /// ~400 textures, ~900 lookups per frame; PPSSPP's texture cache is a
    /// hash map too).
    pub texture_lookup: [u16; TEXTURE_LOOKUP_SLOTS],
    /// Set when the vertices, indices or draws didn't fit (written by
    /// `Geometry`, merged into `overflowed` when the frame is finished:
    /// see `merge_overflow`).
    pub geometry_overflowed: u32,
    /// The transforms of draws whose vertices are in model space
    /// (`Draw::transform`). Part of the geometry.
    pub transform_count: u32,
    pub transforms: [GpuTransform; MAX_TRANSFORMS],
    /// The vertex cache's vertices (`vertex_cache::VertexCache`), which
    /// draws with `draw_flags::CACHED_VERTICES` use; null without a cache.
    /// Set when the frame is finished. GPU memory on the Vita.
    pub vertex_cache_len: u32,
    pub vertex_cache: *const FrameVertex,
    /// The lighting of GPU-lit draws (`GpuTransform::light_set`). Part of
    /// the geometry.
    pub light_set_count: u32,
    pub light_sets: [GpuLights; MAX_LIGHT_SETS],
    /// The raw arena (`raw_arena::RawArena`), which draws with
    /// `draw_flags::RAW_VERTICES` read; null without one. Set when the frame
    /// is finished. GPU memory on the Vita.
    pub raw_vertices_len: u32,
    pub raw_vertices: *const u8,
    /// The colour rules of raw draws (`Draw::raw_colors`). Part of the geometry.
    pub raw_colors_count: u32,
    pub raw_colors: [RawColors; MAX_RAW_COLORS],
    /// The bones of raw draws skinned in the shader (`Draw::bones`).
    /// Part of the geometry.
    pub bone_float_count: u32,
    pub bone_floats: [f32; MAX_BONE_FLOATS],
    /// The frame's palettes, one per palette address and length its draws
    /// use (a palette texture's `palette_hash` is its index here while the
    /// frame is recorded). Part of the catalog.
    pub palette_count: u32,
    pub palettes: [FramePalette; MAX_FRAME_PALETTES],
    /// Only used while recording: `palettes` by address and length (index +
    /// 1, 0 = empty; linear probing), so a palette loaded again later in the
    /// frame gets the same place. Part of the catalog.
    pub palette_slots: [u16; PALETTE_SLOTS],
    /// The hash of each palette's words (`texture::hash_words`), worked out
    /// by whoever stored them (`Geometry::fill_palette`). Part of the
    /// geometry.
    pub palette_hashes: [u32; MAX_FRAME_PALETTES],
    /// The mip levels of each texture that has them (`texture_flags::
    /// LEVELS_SHIFT`), at its index in `textures`; other entries are stale.
    /// Part of the catalog.
    pub texture_levels: [TextureLevels; MAX_TEXTURES],
    /// The index ring (`raw_arena::RawArena` with 2-byte steps, owned by the
    /// vertex cache): draws with `draw_flags::INDEX_RUNS` have their corners
    /// written there as a triangle list when the frame is finished
    /// (`write_ring_indices`), so the display passes the GPU a pointer
    /// instead of building the list. Null without a ring. GPU memory on the
    /// Vita. Length in indices.
    pub ring_indices_len: u32,
    pub ring_indices: *const u16,
    /// Per draw: where its triangle list starts in `ring_indices` (in
    /// indices), or `NO_RING_INDICES` (no runs, or the ring was full: the
    /// display builds the list as before). Only meaningful with a ring.
    pub draw_ring_index: [u32; MAX_DRAWS],
    /// Per draw whose entry there is a strip of its own (`RING_STRIP` without
    /// `RING_MEMO`): the strip's length, 0 if it is longer than this holds.
    /// The display needs nothing else of the draw's index runs then, which
    /// lie in memory it hasn't touched yet.
    pub draw_ring_count: [u16; MAX_DRAWS],
    /// The index memo's corners (`index_memo`, kept from frame to frame):
    /// draws whose `first_index` has `MEMO_INDICES` have their triangle list
    /// there, at `first_index & !MEMO_INDICES`, and nothing in `indices`.
    /// Null without a memo. GPU memory on the Vita. Length in indices.
    pub memo_indices_len: u32,
    pub memo_indices: *const u16,
    /// Per texture: `texture::quick_sample` of its data, taken by the
    /// capture at the texture's first use in the frame, while the GE sync
    /// holds the game at this frame; 0 = not sampled (unreadable). A
    /// VRAM texture's: `texture_cache::drawn_sample`.
    /// The texture cache compares it with the data it decoded. Part of the
    /// catalog; entries of textures not in the frame are stale.
    ///
    /// Then per texture its top sample (`texture::top_sample_words`), at
    /// `MAX_TEXTURES + index`: taken with the first for textures taller
    /// than `texture::TOP_SAMPLE_ROWS`, 0 otherwise.
    pub texture_samples: [u32; 2 * MAX_TEXTURES],
    /// Per texture one bit: its sample was taken in this frame, or handed
    /// to the copier (`Catalog::texture_sample_place`). Only used while
    /// recording; a texture's bit is cleared when it is added. Part of the
    /// catalog.
    pub texture_sampled: [u32; MAX_TEXTURES / 32],
    /// The objects and cameras of raw draws (`Draw::transform` of draws with
    /// `draw_flags::RAW_VERTICES`, `RawTransform::camera`). Part of the
    /// geometry.
    pub raw_transform_count: u32,
    pub raw_transforms: [RawTransform; MAX_RAW_TRANSFORMS],
    pub raw_camera_count: u32,
    pub raw_cameras: [RawCamera; MAX_RAW_CAMERAS],
    /// Only used while recording: the camera change number
    /// (`TransformInputs::camera_change`) of the newest camera lookup
    /// (`RawTables::add_raw_camera_of`) and the camera it gave; `[0, _]`:
    /// none. Part of the geometry's raw tables.
    pub raw_camera_last: [u32; 2],
    /// Only used while recording: the lights and camera change numbers and
    /// the lighting key of the newest light set lookup
    /// (`RawTables::add_light_set_of`) and the light set it gave; `[0, ..]`:
    /// none. Part of the geometry's raw tables.
    pub light_set_last: [u32; 4],
    /// Only used while recording: draws before this one are never merged
    /// with a new one (`Geometry::seal`): the capture thread's draws
    /// (`frame_builder`) go between them when the frame is finished. Part of
    /// the geometry.
    pub draw_merge_floor: u32,
    /// The GE's dither matrices (`dither_value`) of the frame's draws with
    /// `draw_flags::DITHER` (`Frame::dither_matrix_of`). Part of the catalog.
    pub dither_matrix_count: u32,
    pub dither_matrices: [u64; MAX_DITHER_MATRICES],
    /// The exact stencil states draws name (`blend::stencil_index`). Part
    /// of the catalog.
    pub stencil_state_count: u32,
    pub stencil_states: [crate::blend::StencilState; MAX_STENCIL_STATES],
    /// 1 + the last draw index a draw that may paint over what is before it
    /// can have (core `hidden_draws::maybe_cover`, checked when each
    /// draw is finished, while its state and vertices are at hand; 0: none):
    /// `hidden_draws::find` looks no further (MHF: only the clear at draw
    /// 0; looking through all draws cost its intro ~0.25 ms on the display
    /// thread, a cache miss per draw). Part of the geometry. At the end: the
    /// offsets above stay.
    pub occluders_end: u32,
    /// The run the game copies to RAM with its CPU, drawn into a
    /// framebuffer at the copy (`copy_back::apply`, at the frame's end).
    pub copy_back: crate::copy_back::CopyBack,
    /// The depth the PSP's depth buffer holds everywhere as the frame
    /// begins, what the frame before left (`depth_carry`); NaN: unknown.
    pub start_depth: f32,
    /// The depth buffer each framebuffer's depth-testing draws use
    /// (`Catalog::note_depth_buffer`), in the order first seen; at most
    /// `MAX_DEPTH_BUFFERS` framebuffers (later ones: not known). Part of
    /// the catalog.
    pub depth_buffer_count: u32,
    pub depth_buffers: [FramebufferDepth; MAX_DEPTH_BUFFERS],
    /// The frame's glow buffer that carries its picture on, with the
    /// sprites of the frames before (`feedback`, at the frame's end).
    pub feedback: crate::feedback::Feedback,
    /// The frame's copies of textures the game rewrites in place
    /// (`texture_copies`). Part of the catalog.
    pub texture_copy_count: u32,
    pub texture_copies: [crate::texture_copies::TextureCopy; crate::texture_copies::MAX_FRAME_COPIES],
}

/// The depth buffer (`GeState::depth_buffer`: address, stride) the draws
/// into `framebuffer` test and write depth in; `address` `MIXED_DEPTH`: more
/// than one in the frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FramebufferDepth {
    pub framebuffer: u32,
    pub address: u32,
    pub stride: u32,
}

/// Framebuffers whose depth buffer a frame notes (`Frame::depth_buffers`).
pub const MAX_DEPTH_BUFFERS: usize = 8;
/// `FramebufferDepth::address` of a framebuffer drawn with more than one.
pub const MIXED_DEPTH: u32 = u32::MAX;

/// The bytes of `words` as they lie in memory: on this little-endian
/// target, each u16 low byte first, as the GPU reads an index.
fn u16_bytes(words: &[u16]) -> &[u8] {
    const _: () = assert!(cfg!(target_endian = "little"));
    // Safe: the same memory, 2 bytes per u16, u8 has no alignment needs and
    // every byte value is valid; borrowed as long as `words`.
    unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, 2 * words.len()) }
}

/// `Frame::draw_ring_index` of a draw whose list isn't in the ring.
pub const NO_RING_INDICES: u32 = u32::MAX;

/// The ring entry of a draw with `MEMO_INDICES`: its place in
/// `Frame::memo_indices`, marked `RING_STRIP` if its words are one strip
/// (`MEMO_STRIP`).
#[inline]
pub fn memo_ring_entry(draw: &Draw) -> u32 {
    let strip = if draw.first_index & MEMO_STRIP != 0 { RING_STRIP } else { 0 };
    memo_place(draw.first_index) | RING_MEMO | strip
}

/// Where in `Frame::memo_indices` the words of a draw with `MEMO_INDICES`
/// start (`first_index` without its memo bits).
#[inline]
pub fn memo_place(first_index: u32) -> u32 {
    first_index & !(MEMO_INDICES | MEMO_STRIP)
}

/// `Draw::first_index` bit, only with `MEMO_INDICES`: the draw's words in
/// the index memo are one triangle strip (`list_as_strip` of its triangle
/// list; `index_count` is the strip's length), not a list. The GPU draws it
/// as a strip; CPU readers take its triangles (`Frame::draw_indices`,
/// `strip_list`).
pub const MEMO_STRIP: u32 = 1 << 30;

/// The index memo keeps indexed draws' triangle lists as one triangle strip
/// where that is shorter (`list_as_strip`; debug `liststrips`): the GPU
/// shades every index (no post-transform reuse in lists), and
/// Monster Hunter's models, short indexed GE strips (~5 vertices), take
/// ~18 % fewer indices as one strip. 0: lists; 1:
/// strips (default); 2: strips kept, but drawn as the lists they hold (the
/// display writes their triangles out: a frozen frame's A/B of the GPU
/// side). A change clears the memo (`index_memo::ask_clear`).
pub static LIST_STRIPS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(1);

/// `Frame::draw_ring_index` bit: the draw's ring entry is one triangle strip
/// (`stitched_strip`), not a triangle list.
pub const RING_STRIP: u32 = 1 << 31;

/// `Frame::draw_ring_index` bit: the entry is in `Frame::memo_indices`, not
/// in the ring (a draw with `MEMO_INDICES`).
pub const RING_MEMO: u32 = 1 << 30;

/// `Draw::first_index` bit: the draw's triangle list is in the index memo
/// (`Frame::memo_indices`, from `first_index & !MEMO_INDICES`), not in
/// `Frame::indices` (raw draws of indexed PRIMs left in place whose
/// converted indices the memo held: the GPU reads them there, nothing is
/// copied). Index offsets in a frame stay far below it (and below
/// `MEMO_STRIP`).
pub const MEMO_INDICES: u32 = 1 << 31;

/// Raw draws whose index runs are all triangle strips go to the GPU as one
/// triangle strip (`stitched_strip`; debug `stripdraws`, default on): the
/// Vita's GPU shades a vertex once per index, so a strip vertex once instead
/// of up to three times as a triangle-list corner (God of War's gameplay:
/// ~87k indices instead of ~131k corners a frame, vertex-only GPU time
/// 71 -> 60 ms, same pixels). The capture writes them so
/// into the index ring (`write_ring_indices`); the display draws ring strips
/// as strips and builds whichever way this says for draws it builds itself.
pub static STRIP_RUNS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The frame's end copies in blocks (debug `ringstretch`, bits; default 3):
/// 1 = `write_ring_indices` copies a stretch of plain raw draws whose
/// indices follow each other in `indices` (the capture's direct draws do)
/// with one ring reserve and one block copy, instead of one per draw; 2 =
/// the frame builder moves the capture's direct draws into the frame with
/// one block copy, then adds the index offset (`frame_builder::finish_frame`).
/// Same bytes either way: each draw's ring indices are its stored ones, only
/// where in the ring they lie differs. MHF's quest: ~83k
/// indices in ~640 draws; the ring write 1.07 -> 0.48 ms and the draw moves
/// 0.37 -> 0.15 ms (per-piece overhead, not bandwidth: the same indices
/// copied as one block take 0.37 ms), flip read -> publish 1.92 -> 1.10 ms.
pub static FRAME_END_BLOCKS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(3);
/// A ring stretch's largest size (bytes): far below a ring window
/// (`raw_arena::WINDOW_BYTES`), so a window's unused tail stays small.
const RING_STRETCH_BYTES: usize = 16 * 1024;

// The sizes the dumps and the GPU uniform layouts rely on.
const _: () = assert!(core::mem::size_of::<FrameVertex>() == 32);
const _: () = assert!(core::mem::size_of::<Draw>() == 64);
const _: () = assert!(core::mem::size_of::<GpuTransform>() == 192);
const _: () = assert!(core::mem::size_of::<GpuLights>() == 416);
const _: () = assert!(core::mem::size_of::<TextureDescriptor>() == 32);
// 9 header words, vertices, indices: draws start here (the header checks the same).
const _: () = assert!(cfg!(feature = "large-frame") || core::mem::offset_of!(Frame, draws) == 2_490_404);
// The transform table at the end (the header checks the same).
const _: () = assert!(cfg!(feature = "large-frame") || core::mem::offset_of!(Frame, transforms) == 3_295_276);
const _: () = assert!(cfg!(feature = "large-frame") || core::mem::offset_of!(Frame, vertex_cache) == 3_344_432);
const _: () = assert!(core::mem::size_of::<RawCamera>() == 44 * 4);
const _: () = assert!(core::mem::size_of::<RawTransform>() == 64);
const _: () = assert!(core::mem::size_of::<FramePalette>() == 12);
const _: () = assert!(core::mem::size_of::<TextureLevels>() == 56);

/// `texture` with its palette hash as `Frame::resolve_palette_hashes` gives
/// it: a palette texture's `palette_hash` holds its palette's index while
/// the frame is recorded, the hash of that palette's words (in
/// `palette_hashes`, the frame's stored palettes) once it is finished, 0 if
/// there is no such palette. A texture drawn before its frame is finished
/// (Stage C) is looked up with this copy.
pub fn resolved_palette_hash(texture: &TextureDescriptor, palette_hashes: &[u32]) -> TextureDescriptor {
    let mut resolved = *texture;
    if crate::texture::is_palette_format(texture.format) {
        resolved.palette_hash = palette_hashes.get(texture.palette_hash as usize).copied().unwrap_or(0);
    }
    resolved
}

impl Frame {
    /// Empties the frame so it can be filled again.
    pub fn clear(&mut self) {
        self.frame_number = 0;
        self.copy_back = crate::copy_back::CopyBack::NONE;
        self.feedback = crate::feedback::Feedback::NONE;
        self.start_depth = f32::NAN;
        self.depth_buffer_count = 0;
        self.texture_copy_count = 0;
        self.shown_framebuffer = 0;
        self.vertex_count = 0;
        self.index_count = 0;
        self.draw_count = 0;
        self.texture_count = 0;
        self.palette_word_count = 0;
        self.overflowed = 0;
        self.last_texture = 0;
        self.texture_lookup = [0; TEXTURE_LOOKUP_SLOTS];
        self.geometry_overflowed = 0;
        self.transform_count = 0;
        self.light_set_count = 0;
        self.vertex_cache_len = 0;
        self.vertex_cache = core::ptr::null();
        self.raw_vertices_len = 0;
        self.raw_vertices = core::ptr::null();
        self.ring_indices_len = 0;
        self.ring_indices = core::ptr::null();
        self.memo_indices_len = 0;
        self.memo_indices = core::ptr::null();
        self.raw_colors_count = 0;
        self.stencil_state_count = 0;
        self.dither_matrix_count = 0;
        self.bone_float_count = 0;
        self.raw_transform_count = 0;
        self.raw_camera_count = 0;
        self.raw_camera_last = [0, 0];
        self.light_set_last = [0; 4];
        self.draw_merge_floor = 0;
        self.occluders_end = 0;
        self.palette_count = 0;
        self.palette_slots = [0; PALETTE_SLOTS];
    }

    /// The vertex cache's vertices this frame's cached draws use.
    pub fn cached_vertices(&self) -> &[FrameVertex] {
        if self.vertex_cache.is_null() {
            return &[];
        }
        // Safe: set from the cache's arena, which outlives every frame that
        // uses it (`VertexCache`: runs of frames still shown stay put).
        unsafe { core::slice::from_raw_parts(self.vertex_cache, self.vertex_cache_len as usize) }
    }

    /// The raw arena's bytes this frame's raw draws use.
    pub fn raw_bytes(&self) -> &[u8] {
        if self.raw_vertices.is_null() {
            return &[];
        }
        // Safe: set from the raw arena, which outlives every frame that
        // uses it (`RawArena`: runs of recent frames stay put).
        unsafe { core::slice::from_raw_parts(self.raw_vertices, self.raw_vertices_len as usize) }
    }

    /// The one depth buffer (address, stride) the draws into `framebuffer`
    /// test or write depth in; None if they don't, use more than one, or the
    /// table was full (`Frame::depth_buffers`).
    pub fn depth_buffer_of(&self, framebuffer: u32) -> Option<(u32, u32)> {
        let count = (self.depth_buffer_count as usize).min(MAX_DEPTH_BUFFERS);
        self.depth_buffers[..count]
            .iter()
            .find(|known| known.framebuffer == framebuffer && known.address != MIXED_DEPTH)
            .map(|known| (known.address, known.stride))
    }

    /// The frame's two parts while recording: its geometry (vertices,
    /// indices, draws) and its catalog (textures and palettes). Recording
    /// fills them from two halves that may run on different cores (see
    /// `draw_stream`); each part only touches its own fields.
    pub fn split(&mut self) -> (Geometry<'_>, Catalog<'_>) {
        let Frame {
            vertex_count,
            index_count,
            draw_count,
            texture_count,
            palette_word_count,
            overflowed,
            last_texture,
            dither_matrix_count,
            dither_matrices,
            stencil_state_count,
            stencil_states,
            vertices,
            indices,
            draws,
            textures,
            palette_words,
            texture_lookup,
            geometry_overflowed,
            transform_count,
            transforms,
            light_set_count,
            light_sets,
            raw_colors_count,
            raw_colors,
            bone_float_count,
            bone_floats,
            palette_count,
            palettes,
            palette_slots,
            palette_hashes,
            texture_levels,
            texture_samples,
            texture_sampled,
            raw_transform_count,
            raw_transforms,
            raw_camera_count,
            raw_cameras,
            raw_camera_last,
            light_set_last,
            draw_merge_floor,
            occluders_end,
            depth_buffer_count,
            depth_buffers,
            texture_copy_count,
            texture_copies,
            ..
        } = self;
        (
            Geometry {
                vertex_count,
                index_count,
                draw_count,
                overflowed: geometry_overflowed,
                merge_floor: draw_merge_floor,
                occluders_end,
                vertices,
                indices,
                draws,
                transform_count,
                transforms,
                palette_words,
                palette_hashes,
                raw: Some(RawTables {
                    light_set_count,
                    light_sets,
                    raw_colors_count,
                    raw_colors,
                    bone_float_count,
                    bone_floats,
                    raw_transform_count,
                    raw_transforms,
                    raw_camera_count,
                    raw_cameras,
                    raw_camera_last,
                    light_set_last,
                }),
            },
            Catalog {
                texture_count,
                palette_word_count,
                overflowed,
                last_texture,
                dither_matrix_count,
                dither_matrices,
                stencil_state_count,
                stencil_states,
                textures,
                texture_lookup,
                palette_count,
                palettes,
                palette_slots,
                texture_levels,
                texture_samples: texture_samples.as_mut_ptr(),
                texture_sampled,
                depth_buffer_count,
                depth_buffers,
                texture_copy_count,
                texture_copies,
            },
        )
    }

    /// The geometry part of `split`, from a pointer: for the recorder's
    /// consumer thread, while the producer works on the catalog. Without
    /// `with_raw_tables` the geometry has no raw tables (`Geometry::raw`):
    /// the producer owns them then (`raw_tables_raw`, `frame_builder`).
    ///
    /// # Safety
    /// `frame` must point to a frame whose geometry (and with
    /// `with_raw_tables` its raw tables) nobody else uses for `'a` (its
    /// catalog may be in use).
    pub unsafe fn geometry_raw<'a>(frame: *mut Frame, with_raw_tables: bool) -> Geometry<'a> {
        use core::ptr::addr_of_mut;
        Geometry {
            vertex_count: &mut *addr_of_mut!((*frame).vertex_count),
            index_count: &mut *addr_of_mut!((*frame).index_count),
            draw_count: &mut *addr_of_mut!((*frame).draw_count),
            overflowed: &mut *addr_of_mut!((*frame).geometry_overflowed),
            merge_floor: &mut *addr_of_mut!((*frame).draw_merge_floor),
            occluders_end: &mut *addr_of_mut!((*frame).occluders_end),
            vertices: &mut *addr_of_mut!((*frame).vertices),
            indices: &mut *addr_of_mut!((*frame).indices),
            draws: &mut *addr_of_mut!((*frame).draws),
            transform_count: &mut *addr_of_mut!((*frame).transform_count),
            transforms: &mut *addr_of_mut!((*frame).transforms),
            palette_words: &mut *addr_of_mut!((*frame).palette_words),
            palette_hashes: &mut *addr_of_mut!((*frame).palette_hashes),
            raw: if with_raw_tables { Some(Frame::raw_tables_raw(frame)) } else { None },
        }
    }

    /// The tables of raw draws (`RawTables`), from a pointer: for whoever
    /// records the raw draws (the recorder, or the capture thread's
    /// `frame_builder`).
    ///
    /// # Safety
    /// `frame` must point to a frame whose raw tables nobody else uses for
    /// `'a`.
    pub unsafe fn raw_tables_raw<'a>(frame: *mut Frame) -> RawTables<'a> {
        use core::ptr::addr_of_mut;
        RawTables {
            light_set_count: &mut *addr_of_mut!((*frame).light_set_count),
            light_sets: &mut *addr_of_mut!((*frame).light_sets),
            raw_colors_count: &mut *addr_of_mut!((*frame).raw_colors_count),
            raw_colors: &mut *addr_of_mut!((*frame).raw_colors),
            bone_float_count: &mut *addr_of_mut!((*frame).bone_float_count),
            bone_floats: &mut *addr_of_mut!((*frame).bone_floats),
            raw_transform_count: &mut *addr_of_mut!((*frame).raw_transform_count),
            raw_transforms: &mut *addr_of_mut!((*frame).raw_transforms),
            raw_camera_count: &mut *addr_of_mut!((*frame).raw_camera_count),
            raw_cameras: &mut *addr_of_mut!((*frame).raw_cameras),
            raw_camera_last: &mut *addr_of_mut!((*frame).raw_camera_last),
            light_set_last: &mut *addr_of_mut!((*frame).light_set_last),
        }
    }

    /// Where palette `place`'s words and its hash go, as pointers for the
    /// copy task that stores them (`copy_tasks::Layout::Palette`, the
    /// capture thread's draws); `None` if the place lies outside the lists.
    /// Nobody else writes them: the place is this palette's alone
    /// (`Catalog::add_palette`), and the recorder stores only the palettes
    /// its jobs carry.
    ///
    /// # Safety
    /// `frame` must point to a frame.
    pub unsafe fn palette_place_raw(frame: *mut Frame, place: PalettePlace) -> Option<(*mut u32, *mut u32)> {
        use core::ptr::addr_of_mut;
        let end = (place.offset as usize).checked_add(place.word_count as usize)?;
        if end > MAX_PALETTE_WORDS || place.index as usize >= MAX_FRAME_PALETTES {
            return None;
        }
        let words = addr_of_mut!((*frame).palette_words) as *mut u32;
        let hashes = addr_of_mut!((*frame).palette_hashes) as *mut u32;
        Some((words.add(place.offset as usize), hashes.add(place.index as usize)))
    }

    /// The catalog part of `split`, from a pointer: for the recorder's
    /// producer, while the consumer works on the geometry.
    ///
    /// # Safety
    /// `frame` must point to a frame whose catalog nobody else uses for `'a`.
    pub unsafe fn catalog_raw<'a>(frame: *mut Frame) -> Catalog<'a> {
        use core::ptr::addr_of_mut;
        Catalog {
            texture_count: &mut *addr_of_mut!((*frame).texture_count),
            palette_word_count: &mut *addr_of_mut!((*frame).palette_word_count),
            overflowed: &mut *addr_of_mut!((*frame).overflowed),
            last_texture: &mut *addr_of_mut!((*frame).last_texture),
            dither_matrix_count: &mut *addr_of_mut!((*frame).dither_matrix_count),
            dither_matrices: &mut *addr_of_mut!((*frame).dither_matrices),
            stencil_state_count: &mut *addr_of_mut!((*frame).stencil_state_count),
            stencil_states: &mut *addr_of_mut!((*frame).stencil_states),
            textures: &mut *addr_of_mut!((*frame).textures),
            texture_lookup: &mut *addr_of_mut!((*frame).texture_lookup),
            palette_count: &mut *addr_of_mut!((*frame).palette_count),
            palettes: &mut *addr_of_mut!((*frame).palettes),
            palette_slots: &mut *addr_of_mut!((*frame).palette_slots),
            texture_levels: &mut *addr_of_mut!((*frame).texture_levels),
            depth_buffer_count: &mut *addr_of_mut!((*frame).depth_buffer_count),
            depth_buffers: &mut *addr_of_mut!((*frame).depth_buffers),
            texture_copy_count: &mut *addr_of_mut!((*frame).texture_copy_count),
            texture_copies: &mut *addr_of_mut!((*frame).texture_copies),
            texture_samples: addr_of_mut!((*frame).texture_samples) as *mut u32,
            texture_sampled: &mut *addr_of_mut!((*frame).texture_sampled),
        }
    }

    /// True if something didn't fit into the frame.
    pub fn is_overflowed(&self) -> bool {
        self.overflowed != 0 || self.geometry_overflowed != 0
    }

    /// Folds the geometry's overflow flag into `overflowed` (which the
    /// display side reads), when the frame is finished.
    pub fn merge_overflow(&mut self) {
        self.overflowed |= self.geometry_overflowed;
    }

    /// When the frame is finished (every palette stored): gives each
    /// palette texture the hash of its palette's words in place of the
    /// palette's index (`TextureDescriptor::palette_hash`): the display side
    /// tells palettes and textures apart by their contents.
    pub fn resolve_palette_hashes(&mut self) {
        let palette_count = self.palette_count as usize;
        let hashes = &self.palette_hashes[..palette_count.min(MAX_FRAME_PALETTES)];
        for texture in &mut self.textures[..self.texture_count as usize] {
            if crate::texture::is_palette_format(texture.format) {
                texture.palette_hash = hashes.get(texture.palette_hash as usize).copied().unwrap_or(0);
            }
        }
    }

    /// The mip levels of the texture at `index` (meaningful when its flags
    /// have `texture_flags::LEVELS_SHIFT`).
    /// The frame's copy of `texture`'s data, as the GE read it
    /// (`texture_copies`); `TextureCopy::NONE` without one.
    pub fn texture_copy(&self, texture: &TextureDescriptor) -> crate::texture_copies::TextureCopy {
        use crate::texture_copies::TextureCopy;
        let copies = &self.texture_copies[..(self.texture_copy_count as usize).min(crate::texture_copies::MAX_FRAME_COPIES)];
        if copies.is_empty() {
            return TextureCopy::NONE;
        }
        let Some((address, bytes)) = crate::texture_copies::source(texture) else {
            return TextureCopy::NONE;
        };
        copies.iter().find(|copy| copy.place(address, bytes).is_some()).copied().unwrap_or(TextureCopy::NONE)
    }

    /// `texture_samples` of texture `index` (0 = not sampled).
    pub fn texture_sample(&self, index: usize) -> u32 {
        self.texture_samples[..MAX_TEXTURES].get(index).copied().unwrap_or(0)
    }

    /// Texture `index`'s top sample (`texture::top_sample_words`; 0 = none).
    pub fn texture_top_sample(&self, index: usize) -> u32 {
        self.texture_samples[MAX_TEXTURES..].get(index).copied().unwrap_or(0)
    }

    pub fn texture_levels(&self, index: usize) -> &TextureLevels {
        &self.texture_levels[index.min(MAX_TEXTURES - 1)]
    }

    /// The frame's palettes (`Frame::palettes`).
    pub fn palettes(&self) -> &[FramePalette] {
        &self.palettes[..self.palette_count as usize]
    }

    // The parts' methods on the whole frame (tests, the replay).

    pub fn add_vertex(&mut self, first_vertex: u32, vertex: FrameVertex) -> Option<u16> {
        self.split().0.add_vertex(first_vertex, vertex)
    }

    pub fn add_index(&mut self, number: u16) -> Option<()> {
        self.split().0.add_index(number)
    }

    pub fn add_corner(&mut self, first_vertex: u32, vertex: FrameVertex) -> Option<()> {
        self.split().0.add_corner(first_vertex, vertex)
    }

    pub fn undo_draw(&mut self, draw: &Draw) {
        self.split().0.undo_draw(draw)
    }

    pub fn finish_draw(&mut self, draw: Draw) {
        self.split().0.finish_draw(draw)
    }

    pub fn add_texture(&mut self, texture: TextureDescriptor) -> Option<u32> {
        self.split().1.add_texture(texture)
    }

    pub fn add_palette(&mut self, address: u32, word_count: u32) -> Option<PalettePlace> {
        self.split().1.add_palette(address, word_count)
    }

    pub fn fill_palette(&mut self, place: PalettePlace, words: &[u32]) {
        self.split().0.fill_palette(place, words)
    }

    pub fn draws(&self) -> &[Draw] {
        &self.draws[..self.draw_count as usize]
    }

    /// The frame's draws, then those of frames before it (`missed_draws`).
    pub fn with_missed_draws(&self) -> &[Draw] {
        let end = if self.feedback.framebuffer == 0 { 0 } else { self.feedback.missed[crate::feedback::PASSES] };
        &self.draws[..end.max(self.draw_count) as usize]
    }

    /// The sprites the frames before added to the frame's glow buffer
    /// (`feedback::Feedback::missed`): not draws of this frame.
    pub fn missed_draws(&self) -> &[Draw] {
        &self.with_missed_draws()[self.draw_count as usize..]
    }

    /// Writes the corners of every draw with index runs or raw vertices into
    /// `ring` as a triangle list, or for raw draws of strips only as one
    /// triangle strip marked `RING_STRIP` (`STRIP_RUNS`) (index runs written out in the display's
    /// `DrawIndices` order, `run_indices`; a raw draw's plain indices, the
    /// converted ones of indexed PRIMs, copied as they are), notes where in
    /// `draw_ring_index` and points `ring_indices` at the ring, so the GPU
    /// reads them there. Draws whose list doesn't fit get `NO_RING_INDICES`
    /// (the display copies them then). Returns how many didn't fit.
    pub fn write_ring_indices(&mut self, ring: &mut crate::raw_arena::RawArena) -> u32 {
        let mut full = 0;
        let mut stretches = FRAME_END_BLOCKS.load(core::sync::atomic::Ordering::Relaxed) & 1 != 0;
        // Draws below this were written with a stretch.
        let mut stretch_end = 0;
        for i in 0..self.draw_count as usize {
            if i < stretch_end {
                continue;
            }
            let draw = self.draws[i];
            self.draw_ring_index[i] = NO_RING_INDICES;
            if draw.first_index & MEMO_INDICES != 0 {
                // Read where they are (`memo_indices`): nothing to write.
                self.draw_ring_index[i] = memo_ring_entry(&draw);
                continue;
            }
            let plain_raw = draw.flags & (draw_flags::INDEX_RUNS | draw_flags::RAW_VERTICES) == draw_flags::RAW_VERTICES;
            if stretches && plain_raw && draw.index_count != 0 {
                match self.write_ring_stretch(ring, i) {
                    Some(end) => {
                        stretch_end = end;
                        continue;
                    }
                    // The ring is short: draw by draw from here, as before
                    // (some may still fit).
                    None => stretches = false,
                }
            }
            let stored = &self.indices[draw.first_index as usize..][..draw.index_count as usize];
            let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
            if !runs && draw.flags & draw_flags::RAW_VERTICES == 0 {
                continue; // the display copies the CPU path's indices with their vertices
            }
            let strip = if runs && draw.flags & draw_flags::RAW_VERTICES != 0 && STRIP_RUNS.load(core::sync::atomic::Ordering::Relaxed) {
                stitched_strip_count(stored)
            } else {
                None
            };
            let corners: u32 = match strip {
                Some(count) => count,
                None if runs => stored.chunks_exact(3).map(|run| 3 * run_triangles(run[0], run[1])).sum(),
                None => draw.index_count,
            };
            if corners == 0 {
                continue;
            }
            let Some((placed, out)) = ring.reserve(corners * 2, 2) else {
                full += 1;
                continue;
            };
            if strip.is_some() {
                write_stitched_strip(stored, out);
                self.draw_ring_index[i] = placed.offset / 2 | RING_STRIP;
                self.draw_ring_count[i] = corners.try_into().unwrap_or(0);
                continue;
            }
            if runs {
                let mut at = 0;
                for run in stored.chunks_exact(3) {
                    for corner in run_indices(run) {
                        out[at..at + 2].copy_from_slice(&corner.to_le_bytes());
                        at += 2;
                    }
                }
            } else {
                // One block copy: a little-endian u16's bytes are its ring
                // bytes. Index by index it cost ~8 cycles each (MHF's quest:
                // ~81k corners, 1.45 ms at the frame's end).
                out[..2 * stored.len()].copy_from_slice(u16_bytes(stored));
            }
            self.draw_ring_index[i] = placed.offset / 2;
        }
        self.ring_indices = ring.bytes().as_ptr() as *const u16;
        self.ring_indices_len = (ring.bytes().len() / 2) as u32;
        full
    }

    /// `write_ring_indices` for the plain raw draw `first` and the plain raw
    /// draws after it whose stored indices follow on in `indices` (draws
    /// without ring indices in between are passed over), up to
    /// `RING_STRETCH_BYTES`: one ring reserve, one block copy, each draw's
    /// entry its place in the block. The end of the draws done, None if the
    /// ring had no room (nothing written then).
    fn write_ring_stretch(&mut self, ring: &mut crate::raw_arena::RawArena, first: usize) -> Option<usize> {
        let count = self.draw_count as usize;
        let start = self.draws[first].first_index as usize;
        let mut next = start;
        let mut end = first;
        while end < count {
            let draw = &self.draws[end];
            let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
            // Passed over: no ring indices, or none in `indices` (the memo's).
            if (!runs && draw.flags & draw_flags::RAW_VERTICES == 0) || draw.first_index & MEMO_INDICES != 0 {
                end += 1;
                continue;
            }
            let length = draw.index_count as usize;
            let joins = draw.first_index as usize == next && (end == first || 2 * (next + length - start) <= RING_STRETCH_BYTES);
            if runs || length == 0 || !joins {
                break;
            }
            next += length;
            end += 1;
        }
        let words = &self.indices[start..next];
        let (placed, out) = ring.reserve(2 * words.len() as u32, 2)?;
        out.copy_from_slice(u16_bytes(words));
        let base = placed.offset / 2;
        for k in first..end {
            let draw = &self.draws[k];
            self.draw_ring_index[k] = if draw.first_index & MEMO_INDICES != 0 {
                memo_ring_entry(draw)
            } else if draw.flags & draw_flags::RAW_VERTICES != 0 && draw.flags & draw_flags::INDEX_RUNS == 0 {
                base + (draw.first_index - start as u32)
            } else {
                NO_RING_INDICES
            };
        }
        Some(end)
    }

    pub fn vertices(&self) -> &[FrameVertex] {
        &self.vertices[..self.vertex_count as usize]
    }

    /// The index words as stored (index runs for draws with
    /// `draw_flags::INDEX_RUNS`; `draw_indices` gives a draw's corners).
    pub fn indices(&self) -> &[u16] {
        &self.indices[..self.index_count as usize]
    }

    /// A draw's index words as stored: in `indices`, or for a draw with
    /// `MEMO_INDICES` in the index memo (`memo_indices`; one strip if it has
    /// `MEMO_STRIP`, see `stored_strip`). None if they lie outside.
    pub fn stored_indices(&self, draw: &Draw) -> Option<&[u16]> {
        let count = draw.index_count as usize;
        if draw.first_index & MEMO_INDICES == 0 {
            let first = draw.first_index as usize;
            return self.indices.get(first..first.checked_add(count)?);
        }
        let first = memo_place(draw.first_index) as usize;
        if self.memo_indices.is_null() || first.checked_add(count)? > self.memo_indices_len as usize {
            return None;
        }
        // Safe: inside the memo's corners (checked above), which stay put
        // while a frame that uses them may be read (`index_memo`).
        Some(unsafe { core::slice::from_raw_parts(self.memo_indices.add(first), count) })
    }

    /// Whether a draw's stored words are one triangle strip (`MEMO_STRIP`).
    #[inline]
    pub fn stored_strip(draw: &Draw) -> bool {
        draw.first_index & (MEMO_INDICES | MEMO_STRIP) == MEMO_INDICES | MEMO_STRIP
    }

    /// A draw's stored words if they are a plain triangle list (not index
    /// runs, not a strip).
    pub fn stored_list(&self, draw: &Draw) -> Option<&[u16]> {
        self.stored_indices(draw).filter(|_| draw.flags & draw_flags::INDEX_RUNS == 0 && !Self::stored_strip(draw))
    }

    /// A draw's triangle corners as vertex numbers (three per triangle),
    /// its index runs written out; a strip's (`MEMO_STRIP`) the triangles it
    /// draws (`strip_list`: without the joins' and other degenerate ones).
    pub fn draw_indices<'a>(&'a self, draw: &Draw) -> impl Iterator<Item = u16> + 'a {
        Self::corners_of_stored(draw, self.stored_indices(draw).unwrap_or(&[]))
    }

    /// `draw_indices` for a draw whose stored words are `stored`.
    pub fn corners_of_stored<'a>(draw: &Draw, stored: &'a [u16]) -> impl Iterator<Item = u16> + 'a {
        let (plain, runs, strip) = if draw.flags & draw_flags::INDEX_RUNS != 0 {
            (&[][..], stored, &[][..])
        } else if Self::stored_strip(draw) {
            (&[][..], &[][..], stored)
        } else {
            (stored, &[][..], &[][..])
        };
        plain.iter().copied().chain(runs.chunks_exact(3).flat_map(run_indices)).chain(strip_list(strip))
    }

    /// How many triangle corners a draw has (`index_count`, or its runs'
    /// triangles x 3, or its strip's drawn triangles x 3).
    pub fn draw_index_count(&self, draw: &Draw) -> u32 {
        if Self::stored_strip(draw) {
            return self.stored_indices(draw).map_or(0, |strip| 3 * strip_list_triangles(strip));
        }
        if draw.flags & draw_flags::INDEX_RUNS == 0 {
            return draw.index_count;
        }
        let runs = &self.indices[draw.first_index as usize..(draw.first_index + draw.index_count) as usize];
        runs.chunks_exact(3).map(|run| 3 * run_triangles(run[0], run[1])).sum()
    }

    /// All draws' triangle corners (as if every index were stored).
    pub fn corner_count(&self) -> u32 {
        self.draws().iter().map(|draw| self.draw_index_count(draw)).sum()
    }

    /// A draw's triangle corners, in order (three per triangle), as stored
    /// (in model space for draws with a `transform`).
    /// Raw draws have no stored corners (see `screen_corners`): none.
    pub fn draw_corners<'a>(&'a self, draw: &Draw) -> impl Iterator<Item = &'a FrameVertex> + 'a {
        let vertices = if draw.flags & draw_flags::RAW_VERTICES != 0 {
            &[][..]
        } else if draw.flags & draw_flags::CACHED_VERTICES != 0 {
            // Indices count from the draw's window (`finish_cached_draw`).
            &self.cached_vertices()[draw.first_vertex as usize..]
        } else {
            &self.vertices[draw.first_vertex as usize..(draw.first_vertex + draw.vertex_count) as usize]
        };
        let raw = draw.flags & draw_flags::RAW_VERTICES != 0;
        self.draw_indices(draw).filter(move |_| !raw).map(move |index| &vertices[index as usize])
    }

    /// A draw's transform (`Draw::transform`), if its vertices are in model
    /// space.
    pub fn transform_of(&self, draw: &Draw) -> Option<&GpuTransform> {
        if draw.flags & draw_flags::RAW_VERTICES != 0 {
            return None; // `raw_transform_of`
        }
        let index = (draw.transform as usize).checked_sub(1)?;
        self.transforms[..self.transform_count as usize].get(index)
    }

    /// A raw draw's object and camera (`Draw::transform`, `RawTransform`).
    pub fn raw_transform_of(&self, draw: &Draw) -> Option<(&RawTransform, &RawCamera)> {
        if draw.flags & draw_flags::RAW_VERTICES == 0 {
            return None;
        }
        let transform = self.raw_transform(draw.transform)?;
        let camera = self.raw_cameras[..self.raw_camera_count as usize].get(transform.camera as usize)?;
        Some((transform, camera))
    }

    /// The raw transform with this `Draw::transform` number.
    #[inline]
    pub fn raw_transform(&self, number: u32) -> Option<&RawTransform> {
        self.raw_transforms[..self.raw_transform_count as usize].get((number as usize).checked_sub(1)?)
    }

    /// A draw's triangle corners in screen space, as the GPU draws them
    /// (`GpuTransform::to_screen` for draws with a transform; raw draws
    /// decoded and cut at the near plane, `raw_vertex::RawCorners`).
    pub fn screen_corners<'a>(&'a self, draw: &Draw) -> impl Iterator<Item = FrameVertex> + 'a {
        self.screen_corners_part(draw, crate::lighting::LitPart::Whole)
    }

    /// Whether `draw` is lit by the GPU with a separate specular colour
    /// (LIGHTMODE 1, `GpuLights::separate_specular`): its programs add the
    /// specular after texturing (`screen_corners_part`).
    pub fn separate_specular(&self, draw: &Draw) -> bool {
        let lights = match self.raw_transform_of(draw) {
            Some(_) => self.raw_light_set_of(draw),
            None => self.transform_of(draw).and_then(|transform| self.light_set_of(transform)),
        };
        draw.flags & draw_flags::RAW_SPRITES == 0 && lights.is_some_and(GpuLights::separate_specular)
    }

    /// The lighting of a raw draw lit by the GPU (its colour rules say
    /// `raw_vertex::lighting::LIGHTS`, its `RawTransform::light_set`).
    pub fn raw_light_set_of(&self, draw: &Draw) -> Option<&GpuLights> {
        let (transform, _) = self.raw_transform_of(draw)?;
        self.raw_colors_of(draw).filter(|colors| colors.rules[0] == crate::raw_vertex::lighting::LIGHTS)?;
        self.light_sets[..self.light_set_count as usize].get((transform.light_set as usize).checked_sub(1)?)
    }

    /// `screen_corners` with `part` of a GPU-lit colour as the corners'
    /// colour (`lighting::LitPart`; corners not lit by the GPU keep theirs).
    pub fn screen_corners_part<'a>(&'a self, draw: &Draw, part: crate::lighting::LitPart) -> impl Iterator<Item = FrameVertex> + 'a {
        self.corners_part_over(draw, part, None)
    }

    /// `screen_corners`, those of a raw draw from `copied` if it is given: a
    /// copy of the vertices the GPU reads in place (`draw_flags::
    /// RAW_PSP_RAM`), which gives no corners without one.
    pub fn screen_corners_over<'a>(&'a self, draw: &Draw, copied: Option<crate::vertex_room::Copied<'a>>) -> impl Iterator<Item = FrameVertex> + 'a {
        self.corners_part_over(draw, crate::lighting::LitPart::Whole, copied)
    }

    fn corners_part_over<'a>(
        &'a self,
        draw: &Draw,
        part: crate::lighting::LitPart,
        copied: Option<crate::vertex_room::Copied<'a>>,
    ) -> impl Iterator<Item = FrameVertex> + 'a {
        let transform = self.transform_of(draw).copied();
        let raw = match self.raw_transform_of(draw) {
            Some((transform, camera)) if copied.is_some() || draw.flags & draw_flags::RAW_PSP_RAM == 0 => {
                let corners = crate::raw_vertex::RawCorners::new(
                    self,
                    draw.first_vertex,
                    draw.vertex_format,
                    (*transform, *camera),
                    self.raw_colors_of(draw).copied().unwrap_or_default(),
                    self.bones_of(draw),
                    self.draw_indices(draw),
                    draw.flags & draw_flags::RAW_SPRITES != 0,
                )
                .with_part(part);
                Some(match copied {
                    Some(copied) => corners.over_from(copied.bytes, copied.skipped),
                    None => corners,
                })
            }
            _ => None,
        };
        let lights = transform.and_then(|transform| self.light_set_of(&transform)).copied();
        let stored = self.draw_corners(draw).map(move |vertex| match &transform {
            Some(transform) => {
                let mut screen = transform.to_screen(vertex);
                // GPU-lit: the colour the 3D program lights (nativeres_3d_v.cg).
                if let Some(lights) = &lights {
                    let normal = crate::lighting::unpack_normal(vertex.w.to_bits());
                    // The 3D program has no point lights (`Lights::gpu_ready`).
                    screen.color = lights.color_part(vertex.color, normal, &transform.normal_rows, [0.0; 3], part);
                }
                screen
            }
            None => *vertex,
        });
        stored.chain(raw.into_iter().flatten())
    }

    /// The bones of a raw draw skinned in the shader (`Draw::bones`): 12
    /// floats per bone, one bone per weight of its format; empty if not skinned.
    pub fn bones_of(&self, draw: &Draw) -> &[f32] {
        let Some(first) = (draw.bones as usize).checked_sub(1) else {
            return &[];
        };
        let count = crate::vertex::VertexFormat(draw.vertex_format).weight_count() as usize;
        self.bone_floats[..self.bone_float_count as usize].get(first..first + 12 * count).unwrap_or(&[])
    }

    /// The GE's dither matrix for `draw` (one with `draw_flags::DITHER`).
    pub fn dither_matrix_of(&self, draw: &Draw) -> u64 {
        self.dither_matrices[draw.dither_matrix_index()]
    }

    /// A draw's exact stencil state (`blend::stencil_index`), if it has one.
    pub fn stencil_state_of(&self, draw: &Draw) -> Option<crate::blend::StencilState> {
        let index = crate::blend::stencil_index(draw.blend)?;
        self.stencil_states[..self.stencil_state_count as usize].get(index).copied()
    }

    /// Whether `draw` tests the stencil (the target's alpha) exactly.
    pub fn tests_stencil_in(&self, draw: &Draw) -> bool {
        draw.blend & crate::blend::BLEND_STENCIL_MASK != 0 && self.stencil_state_of(draw).is_some_and(|state| state.test().is_some())
    }

    /// Whether any draw of the frame does.
    pub fn tests_stencil(&self) -> bool {
        self.stencil_states[..self.stencil_state_count as usize].iter().any(|state| state.test().is_some())
    }

    /// A raw draw's colour rules (`Draw::raw_colors`).
    pub fn raw_colors_of(&self, draw: &Draw) -> Option<&RawColors> {
        let index = (draw.raw_colors as usize).checked_sub(1)?;
        self.raw_colors[..self.raw_colors_count as usize].get(index)
    }

    /// The lighting of a GPU-lit draw's transform (`GpuTransform::light_set`).
    pub fn light_set_of(&self, transform: &GpuTransform) -> Option<&GpuLights> {
        let number = transform.light_set[0] as usize;
        self.light_sets[..self.light_set_count as usize].get(number.checked_sub(1)?)
    }

    pub fn textures(&self) -> &[TextureDescriptor] {
        &self.textures[..self.texture_count as usize]
    }

    /// The framebuffer at `address` is read as colours by one of this
    /// frame's draws (render to texture: MTX blends the other framebuffer,
    /// i.e. the previous frame, over each new one at up to 95 %).
    pub fn samples_framebuffer(&self, address: u32) -> bool {
        address != 0
            && self.textures().iter().any(|texture| texture.address == address && !crate::texture::is_palette_format(texture.format))
    }



    /// Identifies the frame description exactly, to check that a change to
    /// the capture leaves its output the same (FNV-1a over all recorded
    /// data; the regression test's "hash", tests/expected.txt). Hashes the
    /// triangles as drawn (each draw's corners via its indices), so how they
    /// are stored (shared vertices or not) doesn't change it, and in screen
    /// space (`screen_corners`), so neither does whether the CPU or the GPU
    /// transforms them. Leaves out the vertices' depth and fog (see
    /// `vertex_hash`).
    pub fn description_hash(&self) -> u64 {
        let mut hash = 0xCBF2_9CE4_8422_2325u64;
        let mut add = |word: u32| hash = (hash ^ word as u64).wrapping_mul(0x0100_0000_01B3);
        // The corners as if every index were stored: index runs are only a
        // way of storing them (`draw_flags::INDEX_RUNS`).
        let mut first_corner = 0;
        for draw in self.draws() {
            let corners = self.draw_index_count(draw);
            let flags = draw.flags & !draw_flags::INDEX_RUNS;
            let fields = [first_corner, corners, draw.texture, flags, draw.framebuffer, draw.blend, draw.tests];
            first_corner += corners;
            fields.into_iter().for_each(&mut add);
            add((draw.scissor_left as u32) << 16 | draw.scissor_top as u32);
            add((draw.scissor_right as u32) << 16 | draw.scissor_bottom as u32);
        }
        for draw in self.draws() {
            for vertex in self.screen_corners(draw) {
                [vertex.x.to_bits(), vertex.y.to_bits(), vertex.w.to_bits(), vertex.u.to_bits(), vertex.v.to_bits(), vertex.color]
                    .into_iter()
                    .for_each(&mut add);
            }
        }
        for texture in self.textures() {
            let fields = [
                texture.address,
                texture.buffer_width,
                (texture.width as u32) << 16 | texture.height as u32,
                (texture.format as u32) << 24 | (texture.swizzled as u32) << 16 | texture.flags as u32,
                texture.clut_format,
                texture.palette_offset,
                texture.palette_word_count,
                texture.palette_hash,
            ];
            fields.into_iter().for_each(&mut add);
        }
        self.palette_words[..self.palette_word_count as usize].iter().copied().for_each(&mut add);
        hash
    }

    /// Every field of every triangle corner, depth and fog included: with
    /// `description_hash`, a dumped frame captured on the Vita and on the PC
    /// shows that code only the Vita runs (NEON) gives the same frame.
    /// Draws without `draw_flags::FOG` that have a vertex whose fog isn't 1.
    /// Always 0: the Vita copies a draw's vertices to the GPU as they are,
    /// and its program fogs every draw by the vertices' fog (1 = none).
    /// (Draws with a transform get their fog from it: 1 without FOG.)
    pub fn unfogged_draws_with_fog(&self) -> u32 {
        let vertices = self.vertices();
        self.draws()
            .iter()
            .filter(|draw| draw.flags & draw_flags::FOG == 0 && draw.transform == 0)
            .filter(|draw| {
                let start = draw.first_vertex as usize;
                let end = (start + draw.vertex_count as usize).min(vertices.len());
                vertices[start.min(end)..end].iter().any(|vertex| vertex.fog != 1.0)
            })
            .count() as u32
    }

    pub fn vertex_hash(&self) -> u64 {
        let mut hash = 0xCBF2_9CE4_8422_2325u64;
        let mut add = |word: u32| hash = (hash ^ word as u64).wrapping_mul(0x0100_0000_01B3);
        for draw in self.draws() {
            let fogged = draw.flags & draw_flags::FOG != 0;
            for v in self.screen_corners(draw) {
                // Without FOG the GPU ignores the fog (always 1 on the CPU path).
                let fog = if fogged { v.fog } else { 1.0 };
                [v.x, v.y, v.z, v.w, v.u, v.v, fog].into_iter().for_each(|value| add(value.to_bits()));
                add(v.color);
            }
        }
        hash
    }

    /// Debug `rawhash`: a hash of what the raw draws give the GPU, the same
    /// for the same PSP frame in every run of a deterministic scene (MHF's
    /// intro): per raw draw its flags, format and colour rule, its corners
    /// counted from its lowest one (where a run lands in the arena differs
    /// from run to run), the vertex bytes from the lowest to the highest
    /// corner, its bones and its transform and camera. Taken on the capture
    /// thread when the frame is complete and on the display thread before
    /// the GPU gets it: which side a one-frame glitch comes from.
    /// Zero-copy draws (`RAW_PSP_RAM`) hash their corners and their PSP
    /// address (not the bytes there), raw sprites their corners only.
    pub fn raw_draw_hash(&self) -> u64 {
        let parts = self.raw_draw_hash_parts();
        parts.iter().fold(0xCBF2_9CE4_8422_2325u64, |hash, &part| (hash ^ part).wrapping_mul(0x0100_0000_01B3))
    }

    /// Debug `rawhash`: a hash of the bytes the zero-copy draws
    /// (`RAW_PSP_RAM`) give the GPU, from the lowest to the highest corner,
    /// read from `ram` (PSP RAM from 0x08000000); and how many draws it
    /// covered (every fourth word). Taken when the capture completes the
    /// frame, before the GPU draws it and after it finished:
    /// did the game write there meanwhile?
    pub fn raw_psp_ram_hash(&self, ram: &[u8]) -> (u64, u32) {
        let mut hash = 0xCBF2_9CE4_8422_2325u64;
        let mut covered = 0;
        for draw in self.draws() {
            if draw.flags & draw_flags::RAW_PSP_RAM == 0 || draw.flags & draw_flags::RAW_SPRITES != 0 {
                continue;
            }
            let (mut lowest, mut highest) = (u16::MAX, 0u16);
            self.draw_indices(draw).for_each(|corner| (lowest, highest) = (lowest.min(corner), highest.max(corner)));
            if lowest > highest {
                continue;
            }
            let format = crate::vertex::VertexFormat(draw.vertex_format);
            let layout = format.layout();
            let base = (draw.first_vertex & 0x1FFF_FFFF).wrapping_sub(0x0800_0000) as usize;
            let start = base + lowest as usize * layout.size as usize;
            let end = base + highest as usize * layout.size as usize + format.bytes_used(&layout) as usize;
            if let Some(bytes) = ram.get(start & !3..end) {
                covered += 1;
                // Every fourth word: cheap enough for the capture thread
                // (~1.2 MiB of God of War's runs per frame), enough to see
                // a buffer written again.
                bytes.chunks_exact(4).step_by(4).for_each(|word| {
                    hash = (hash ^ u32::from_le_bytes([word[0], word[1], word[2], word[3]]) as u64).wrapping_mul(0x0100_0000_01B3)
                });
            }
        }
        (hash, covered)
    }

    /// `raw_draw_hash` in four parts: draw fields, corners, vertex bytes,
    /// bones with transforms (which of them differs between runs).
    pub fn raw_draw_hash_parts(&self) -> [u64; 4] {
        let mut hashes = [0xCBF2_9CE4_8422_2325u64; 4];
        let mut add = |part: usize, word: u32| hashes[part] = (hashes[part] ^ word as u64).wrapping_mul(0x0100_0000_01B3);
        let arena = self.raw_bytes();
        for (index, draw) in self.draws().iter().enumerate() {
            if draw.flags & draw_flags::RAW_VERTICES == 0 {
                continue;
            }
            add(0, draw.flags & !draw_flags::INDEX_RUNS);
            add(0, draw.vertex_format);
            add(0, draw.raw_colors);
            let mut corners = self.draw_index_count(draw) as usize;
            let mut at = self.draw_ring_index[index];
            if at != NO_RING_INDICES && at & RING_MEMO != 0 {
                // In the memo, not the ring: its triangles (`draw_indices`).
                at = NO_RING_INDICES;
            } else if at != NO_RING_INDICES && at & RING_STRIP != 0 {
                // One strip: the same corner values, fewer of them.
                at &= !RING_STRIP;
                let runs = &self.indices[draw.first_index as usize..][..draw.index_count as usize];
                corners = stitched_strip_count(runs).unwrap_or(0) as usize;
            }
            let in_ring = at != NO_RING_INDICES && !self.ring_indices.is_null() && at as usize + corners <= self.ring_indices_len as usize;
            let ring: &[u16] = if in_ring {
                // Safe: inside the ring the frame's draws were written to
                // (checked against its length), which outlives the frame.
                unsafe { core::slice::from_raw_parts(self.ring_indices.add(at as usize), corners) }
            } else {
                &[]
            };
            let (mut lowest, mut highest) = (u16::MAX, 0u16);
            let mut note = |corner: u16| (lowest, highest) = (lowest.min(corner), highest.max(corner));
            if in_ring {
                ring.iter().for_each(|&corner| note(corner));
            } else {
                self.draw_indices(draw).for_each(note);
            }
            if corners == 0 || lowest > highest {
                continue;
            }
            if in_ring {
                ring.iter().for_each(|&corner| add(1, (corner - lowest) as u32));
            } else {
                self.draw_indices(draw).for_each(|corner| add(1, (corner - lowest) as u32));
            }
            let format = crate::vertex::VertexFormat(draw.vertex_format);
            if draw.flags & (draw_flags::RAW_PSP_RAM | draw_flags::RAW_SPRITES) == 0 {
                let layout = format.layout();
                let stride = layout.size as usize;
                let start = draw.first_vertex as usize + lowest as usize * stride;
                let end = draw.first_vertex as usize + highest as usize * stride + format.bytes_used(&layout) as usize;
                match arena.get(start..end) {
                    Some(bytes) => {
                        let mut words = bytes.chunks_exact(4);
                        words.by_ref().for_each(|w| add(2, u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
                        words.remainder().iter().for_each(|&byte| add(2, byte as u32));
                    }
                    None => add(2, 0xDEAD_0000),
                }
            } else if draw.flags & draw_flags::RAW_PSP_RAM != 0 {
                // Where the GPU reads it in PSP RAM (the bytes may change
                // there after the hash; the place is the frame's).
                add(2, draw.first_vertex);
            }
            if draw.bones != 0 {
                let first = draw.bones as usize - 1;
                let floats = 12 * format.weight_count() as usize;
                match self.bone_floats.get(first..first + floats) {
                    Some(bones) => bones.iter().for_each(|value| add(3, value.to_bits())),
                    None => add(3, 0xDEAD_0001),
                }
            }
            if let Some((transform, camera)) = self.raw_transform_of(draw) {
                transform.world.iter().flatten().for_each(|value| add(3, value.to_bits()));
                camera.view.iter().flatten().chain(camera.projection.iter().flatten()).for_each(|value| add(3, value.to_bits()));
                camera.viewport.iter().for_each(|value| add(3, value.to_bits()));
                // What else the raw programs read: depth, fog, texture
                // scale and offset; the light set.
                [camera.depth, camera.fog, camera.texture].iter().flatten().for_each(|value| add(3, value.to_bits()));
                let set = transform.light_set as usize;
                if let Some(lights) = (set != 0 && set <= self.light_set_count as usize).then(|| &self.light_sets[set - 1]) {
                    // Safe: plain f32 fields (repr(C)), read as words.
                    let words = unsafe {
                        core::slice::from_raw_parts(lights as *const GpuLights as *const u32, core::mem::size_of::<GpuLights>() / 4)
                    };
                    words.iter().for_each(|&word| add(3, word));
                }
            }
            if let Some(colors) = self.raw_colors_of(draw) {
                [colors.material, colors.ambient, colors.emissive, colors.rules, colors.scale]
                    .iter()
                    .flatten()
                    .for_each(|value| add(0, value.to_bits()));
            }
        }
        hashes
    }

    /// Debug `skinwatch` / `dump-glitch`: the longest triangle edge (PSP
    /// pixels) among the skinned raw draws' triangles that reach the screen,
    /// after the near-plane cut (`screen_corners`, the CPU twin of the raw
    /// vertex programs), the draw it is in (`u32::MAX`: none) and how many
    /// skinned triangles there were. MHF's one-frame streaks start at
    /// skinned characters, whose triangles are small: a streak is one huge
    /// triangle. Zero-copy draws (`RAW_PSP_RAM`) give no corners: not seen.
    pub fn longest_skinned_edge(&self) -> (f32, u32, u32) {
        let (mut longest, mut at, mut triangles) = (0.0f32, u32::MAX, 0u32);
        for (index, draw) in self.draws().iter().enumerate() {
            if draw.flags & draw_flags::RAW_VERTICES == 0 || draw.bones == 0 {
                continue;
            }
            let (edge, count) = longest_edge_on_screen(self.screen_corners(draw));
            triangles += count;
            if edge > longest {
                (longest, at) = (edge, index as u32);
            }
        }
        (longest, at, triangles)
    }
}

/// `Frame::longest_skinned_edge` for one draw's corners (three per
/// triangle): the longest edge (its larger extent, x or y) of a triangle
/// whose bounds overlap the PSP's 480 x 272 screen (infinite for a NaN corner), and the triangle count.
pub fn longest_edge_on_screen(mut corners: impl Iterator<Item = FrameVertex>) -> (f32, u32) {
    let (mut longest, mut count) = (0.0f32, 0u32);
    while let (Some(a), Some(b), Some(c)) = (corners.next(), corners.next(), corners.next()) {
        count += 1;
        let (xs, ys) = ([a.x, b.x, c.x], [a.y, b.y, c.y]);
        if xs.iter().chain(&ys).any(|value| value.is_nan()) {
            longest = f32::INFINITY;
            continue;
        }
        let low = |values: [f32; 3]| values[0].min(values[1]).min(values[2]);
        let high = |values: [f32; 3]| values[0].max(values[1]).max(values[2]);
        if high(xs) < 0.0 || low(xs) >= 480.0 || high(ys) < 0.0 || low(ys) >= 272.0 {
            continue;
        }
        // No sqrt in core: an edge's length as the larger of its x and y extents.
        let edge = |p: &FrameVertex, q: &FrameVertex| (p.x - q.x).abs().max((p.y - q.y).abs());
        longest = longest.max(edge(&a, &b)).max(edge(&b, &c)).max(edge(&c, &a));
    }
    (longest, count)
}

/// A frame's vertices, indices and draws while recording (`Frame::split`).
/// The lists are slices so that the capture thread's draws can be built in
/// lists of their own with the same rules (`frame_builder`): such a geometry
/// has no vertices, transforms or palettes (empty slices).
pub struct Geometry<'a> {
    vertex_count: &'a mut u32,
    index_count: &'a mut u32,
    draw_count: &'a mut u32,
    /// `Frame::geometry_overflowed`.
    overflowed: &'a mut u32,
    /// `Frame::draw_merge_floor`: draws below it are never merged with.
    merge_floor: &'a mut u32,
    /// `Frame::occluders_end`.
    occluders_end: &'a mut u32,
    vertices: &'a mut [FrameVertex],
    indices: &'a mut [u16],
    draws: &'a mut [Draw],
    transform_count: &'a mut u32,
    transforms: &'a mut [GpuTransform],
    palette_words: &'a mut [u32],
    palette_hashes: &'a mut [u32],
    /// The tables of raw draws, if whoever records into this geometry owns
    /// them: `None` while the capture thread records the raw draws itself
    /// (`frame_builder`); the recorder then draws everything on the CPU path.
    pub raw: Option<RawTables<'a>>,
}

/// The tables raw draws name (`Draw::transform`, `raw_colors`, `bones`, the
/// light sets of `RawTransform` and of GPU-lit CPU-path draws): written by
/// one thread at a time, the recorder or the capture thread's
/// `frame_builder` (`Frame::geometry_raw`, `Frame::raw_tables_raw`).
pub struct RawTables<'a> {
    light_set_count: &'a mut u32,
    light_sets: &'a mut [GpuLights; MAX_LIGHT_SETS],
    raw_colors_count: &'a mut u32,
    raw_colors: &'a mut [RawColors; MAX_RAW_COLORS],
    bone_float_count: &'a mut u32,
    bone_floats: &'a mut [f32; MAX_BONE_FLOATS],
    raw_transform_count: &'a mut u32,
    raw_transforms: &'a mut [RawTransform; MAX_RAW_TRANSFORMS],
    raw_camera_count: &'a mut u32,
    raw_cameras: &'a mut [RawCamera; MAX_RAW_CAMERAS],
    raw_camera_last: &'a mut [u32; 2],
    light_set_last: &'a mut [u32; 4],
}

/// How many of the newest table entries `RawTables::add_raw_colors` checks
/// for the same one (draws alternate between a few materials).
const RAW_COLORS_RECENT: usize = 8;
/// The same for `RawTables::add_raw_camera`.
const RAW_CAMERAS_RECENT: usize = 8;
/// The same for `RawTables::add_light_set`: the parts of an object alternate
/// between its materials (NFS UR's cars: 134 lit draws at the start line).
const LIGHT_SETS_RECENT: usize = 8;

impl<'a> Geometry<'a> {
    /// A geometry over lists of its own (`frame_builder`): draws and indices
    /// only (no vertices, transforms or palettes), with `raw` as its raw
    /// tables.
    pub fn of_lists(
        counts: &'a mut ListCounts,
        draws: &'a mut [Draw],
        indices: &'a mut [u16],
        raw: Option<RawTables<'a>>,
    ) -> Geometry<'a> {
        let ListCounts { vertex_count, index_count, draw_count, overflowed, merge_floor, transform_count, occluders_end } = counts;
        Geometry {
            vertex_count,
            index_count,
            draw_count,
            overflowed,
            merge_floor,
            occluders_end,
            vertices: &mut [],
            indices,
            draws,
            transform_count,
            transforms: &mut [],
            palette_words: &mut [],
            palette_hashes: &mut [],
            raw,
        }
    }

    /// The raw tables, if this geometry has them.
    pub fn raw_tables(&mut self) -> Option<&mut RawTables<'a>> {
        self.raw.as_mut()
    }

    /// Draws added from now on are never merged with those before (another
    /// writer's draws will go between them, `frame_builder`).
    pub fn seal(&mut self) {
        *self.merge_floor = *self.draw_count;
    }

    pub fn draw_count(&self) -> u32 {
        *self.draw_count
    }

    pub fn is_overflowed(&self) -> bool {
        *self.overflowed != 0
    }

    /// Stores the words of the palette at `place` (`Catalog::add_palette`)
    /// and their hash: `words` as copied from PSP memory, fewer than
    /// `place.word_count` if the rest couldn't be read (zeros then).
    pub fn fill_palette(&mut self, place: PalettePlace, words: &[u32]) {
        let stored = &mut self.palette_words[place.offset as usize..][..place.word_count as usize];
        let readable = words.len().min(stored.len());
        stored[..readable].copy_from_slice(&words[..readable]);
        stored[readable..].fill(0);
        self.palette_hashes[place.index as usize] = crate::texture::hash_words(stored);
    }

    /// `RawTables::add_light_set`; `None` without raw tables too (the
    /// caller lights on the CPU then).
    pub fn add_light_set(&mut self, lights: &GpuLights) -> Option<u32> {
        self.raw.as_mut()?.add_light_set(lights)
    }
}

/// A listed draw's span `first..end` as kept in `Draw::vertex_count`
/// (`Draw::listed_span`): `end` (at most 65,536) in bits 0-16, `first` in
/// bits 17-31; a `first` that doesn't fit is kept as 0 (the span then holds
/// more vertices than the draw uses). 0: not known (`end` 0, or too large).
pub fn span_words(first: u32, end: u32) -> u32 {
    if end == 0 || end > 65_536 {
        return 0;
    }
    let first = if first < end && first < 1 << 15 { first } else { 0 };
    end | first << 17
}

/// Two joined draws' spans (`span_words`): the one holding both; one
/// unknown leaves it unknown.
fn joined_span(a: u32, b: u32) -> u32 {
    if a == 0 || b == 0 {
        return 0;
    }
    span_words((a >> 17).min(b >> 17), (a & 0x1_FFFF).max(b & 0x1_FFFF))
}

/// The newest of the first `count` draws, the one a new draw may be merged
/// with, unless it lies below `floor` (`Geometry::seal`).
fn mergeable(draws: &mut [Draw], floor: u32, count: u32) -> Option<&mut Draw> {
    draws[floor.min(count) as usize..count as usize].last_mut()
}

/// The counts of a `Geometry::of_lists` geometry.
#[derive(Clone, Copy, Debug, Default)]
pub struct ListCounts {
    pub vertex_count: u32,
    pub index_count: u32,
    pub draw_count: u32,
    pub overflowed: u32,
    pub merge_floor: u32,
    pub transform_count: u32,
    /// Unused: such a geometry holds raw draws only, never occluders.
    pub occluders_end: u32,
}

impl ListCounts {
    pub const EMPTY: ListCounts = ListCounts {
        vertex_count: 0,
        index_count: 0,
        draw_count: 0,
        overflowed: 0,
        merge_floor: 0,
        transform_count: 0,
        occluders_end: 0,
    };
}

impl RawTables<'_> {
    /// Stores `bones` (4x3, column by column, as uploaded) for the vertex
    /// programs, each as 3 rows of 4 floats (`Draw::bones`), and returns
    /// where they start in `Frame::bone_floats`; the last bones stored again
    /// if equal. `None` if the pool is full.
    ///
    /// Written behind the newest ones first, then compared with them by
    /// their bits (one pass; float compares stall the A9's pipeline, see
    /// `GPU_TRANSFORM_WORDS`): MTX's riders change bones before nearly every
    /// part.
    pub fn add_bones(&mut self, bones: &[[f32; 12]]) -> Option<u32> {
        let count = *self.bone_float_count as usize;
        let size = 12 * bones.len();
        if count + size > MAX_BONE_FLOATS {
            // No room behind them: only the newest ones can still be used.
            let same = count >= size
                && bones.iter().enumerate().all(|(b, bone)| {
                    let stored = &self.bone_floats[count - size + 12 * b..][..12];
                    (0..12).all(|i| stored[i].to_bits() == bone[(i % 4) * 3 + i / 4].to_bits())
                });
            return same.then(|| (count - size) as u32);
        }
        for (b, bone) in bones.iter().enumerate() {
            let rows = &mut self.bone_floats[count + 12 * b..][..12];
            for (i, value) in rows.iter_mut().enumerate() {
                // Row i / 4, column i % 4.
                *value = bone[(i % 4) * 3 + i / 4];
            }
        }
        if count >= size {
            let (stored, new) = self.bone_floats[count - size..count + size].split_at(size);
            if stored.iter().zip(new).all(|(a, b)| a.to_bits() == b.to_bits()) {
                return Some((count - size) as u32);
            }
        }
        *self.bone_float_count += size as u32;
        Some(count as u32)
    }

    /// The `Draw::raw_colors` value for `colors`: one of the newest entries
    /// if equal (by bits), else a new one. `None` if the table is full (the
    /// run goes the old way).
    pub fn add_raw_colors(&mut self, colors: &RawColors) -> Option<u32> {
        let count = *self.raw_colors_count as usize;
        let recent = count.saturating_sub(RAW_COLORS_RECENT);
        if let Some(found) = (recent..count).rev().find(|&index| self.raw_colors[index].words() == colors.words()) {
            return Some(found as u32 + 1);
        }
        if count == MAX_RAW_COLORS {
            return None;
        }
        self.raw_colors[count] = *colors;
        *self.raw_colors_count += 1;
        Some(count as u32 + 1)
    }

    /// The `GpuTransform::light_set` number for `lights`: one of the newest
    /// entries if it is the same (by bits), else a new one. `None` if the
    /// table is full (the caller lights on the CPU instead).
    pub fn add_light_set(&mut self, lights: &GpuLights) -> Option<u32> {
        // The table may change: `add_light_set_of`'s note no longer holds.
        self.light_set_last[0] = 0;
        let count = *self.light_set_count as usize;
        let recent = count.saturating_sub(LIGHT_SETS_RECENT);
        if let Some(found) = (recent..count).rev().find(|&index| self.light_sets[index].words() == lights.words()) {
            return Some(found as u32 + 1);
        }
        if count == MAX_LIGHT_SETS {
            return None;
        }
        self.light_sets[count] = *lights;
        *self.light_set_count += 1;
        Some(count as u32 + 1)
    }

    /// The newest raw transform (`Frame::raw_transforms`) and its
    /// `Draw::transform` number, if the frame has one (`raw_blocks`).
    pub fn last_raw_transform(&self) -> Option<(u32, &RawTransform)> {
        let count = *self.raw_transform_count as usize;
        count.checked_sub(1).map(|last| (count as u32, &self.raw_transforms[last]))
    }

    /// The raw transform with this `Draw::transform` number.
    pub fn raw_transform(&self, number: u32) -> Option<&RawTransform> {
        self.raw_transforms[..*self.raw_transform_count as usize].get((number as usize).checked_sub(1)?)
    }

    /// Replaces the newest raw transform's bookkeeping (`raw_blocks`: the
    /// same entry found again for other inputs).
    pub fn restamp_last_raw_transform(&mut self, inputs_change: u32, lighting_change: u32) {
        if let Some(last) = (*self.raw_transform_count as usize).checked_sub(1) {
            self.raw_transforms[last].inputs_change = inputs_change;
            self.raw_transforms[last].lighting_change = lighting_change;
        }
    }

    /// Adds a raw transform; its `Draw::transform` number. `None` if the
    /// table is full (the run goes the old way).
    pub fn push_raw_transform(&mut self, transform: RawTransform) -> Option<u32> {
        let count = *self.raw_transform_count as usize;
        if count == MAX_RAW_TRANSFORMS {
            return None;
        }
        self.raw_transforms[count] = transform;
        *self.raw_transform_count += 1;
        Some(count as u32 + 1)
    }

    /// Whether `count` more raw transforms fit.
    pub fn has_raw_transforms_for(&self, count: u32) -> bool {
        *self.raw_transform_count as usize + count as usize <= MAX_RAW_TRANSFORMS
    }

    /// Raw transform `number` of an unlit draw with another world matrix:
    /// the newest if it is that (so draws can be joined), else a new one.
    /// `None` if the table is full.
    pub fn moved_raw_transform(&mut self, number: u32, world: [[f32; 4]; 3]) -> Option<u32> {
        let moved = RawTransform { world, inputs_change: 0, ..*self.raw_transform(number)? };
        if let Some((newest, last)) = self.last_raw_transform() {
            let same_world = (0..3).all(|r| (0..4).all(|c| last.world[r][c].to_bits() == world[r][c].to_bits()));
            if same_world && (last.camera, last.light_set, last.lighting_key) == (moved.camera, moved.light_set, moved.lighting_key) {
                return Some(newest);
            }
        }
        self.push_raw_transform(moved)
    }

    /// The `RawTransform::camera` index for `camera`: one of the newest
    /// entries if it is the same (by bits; MTX switches between a few texture
    /// scales: 45 entries per race-start frame with only the newest checked),
    /// else a new one. `None` if the table is full.
    pub fn add_raw_camera(&mut self, camera: &RawCamera) -> Option<u16> {
        // The table may change: `add_raw_camera_of`'s note no longer holds.
        self.raw_camera_last[0] = 0;
        let count = *self.raw_camera_count as usize;
        let recent = count.saturating_sub(RAW_CAMERAS_RECENT);
        if let Some(found) = (recent..count).rev().find(|&index| self.raw_cameras[index].words() == camera.words()) {
            return Some(found as u16);
        }
        if count == MAX_RAW_CAMERAS {
            return None;
        }
        self.raw_cameras[count] = *camera;
        *self.raw_camera_count += 1;
        Some(count as u16)
    }

    /// `add_raw_camera(&inputs.raw_camera())`, but a draw whose camera
    /// change number is the one of the newest lookup takes that lookup's
    /// camera without building and comparing a `RawCamera` (equal numbers,
    /// equal view, projection and registers: `TransformCache`). MTX race:
    /// ~230 lookups per frame, ~1,600 cycles each, for one or two cameras.
    pub fn add_raw_camera_of(&mut self, inputs: &crate::transform::TransformInputs) -> Option<u16> {
        let change = inputs.camera_change();
        if change != 0 && self.raw_camera_last[0] == change && !crate::bench::experiment(crate::bench::NO_CAMERA_MEMO) {
            return Some(self.raw_camera_last[1] as u16);
        }
        let number = self.add_raw_camera(&inputs.raw_camera())?;
        *self.raw_camera_last = [change, number as u32];
        Some(number)
    }

    /// `add_light_set` of the light set `work_out` gives for a draw with
    /// `inputs` the GPU lights with lighting `key` (`raw_blocks::lighting_key`),
    /// but with the lights, camera and key of the newest lookup it takes that
    /// lookup's set without working it out or comparing it (equal numbers:
    /// equal lighting registers and view, `TransformCache`). MTX race start:
    /// 88 % of the lit lookups, ~1,900 cycles each.
    pub fn add_light_set_of(
        &mut self,
        inputs: &crate::transform::TransformInputs,
        key: u32,
        work_out: impl FnOnce() -> Option<GpuLights>,
    ) -> Option<u32> {
        let numbers = [inputs.lights_change(), inputs.camera_change(), key];
        if numbers[0] != 0
            && numbers[1] != 0
            && self.light_set_last[..3] == numbers
            && !crate::bench::experiment(crate::bench::NO_LIGHTS_MEMO)
        {
            return Some(self.light_set_last[3]);
        }
        let number = self.add_light_set(&work_out()?)?;
        *self.light_set_last = [numbers[0], numbers[1], numbers[2], number];
        Some(number)
    }

    /// The light set `number` (+ 1, as `GpuTransform::light_set`) holds.
    pub fn light_set(&self, number: u32) -> Option<&GpuLights> {
        self.light_sets[..*self.light_set_count as usize].get((number as usize).checked_sub(1)?)
    }
}

impl Geometry<'_> {
    /// The `Draw::transform` value for `transform`: the last one added if
    /// it is the same (consecutive draws mostly share it), else a new
    /// entry. `None` if the table is full (the caller transforms on the
    /// CPU instead; not an overflow).
    pub fn add_transform(&mut self, transform: &GpuTransform) -> Option<u32> {
        let count = *self.transform_count as usize;
        if count > 0 && self.transforms[count - 1].words() == transform.words() {
            return Some(count as u32);
        }
        if count == self.transforms.len() {
            return None;
        }
        self.transforms[count] = *transform;
        *self.transform_count += 1;
        Some(count as u32 + 1)
    }

    pub fn vertex_count(&self) -> u32 {
        *self.vertex_count
    }

    pub fn index_count(&self) -> u32 {
        *self.index_count
    }

    /// The index words added from `first` on.
    pub fn indices_from(&self, first: u32) -> &[u16] {
        &self.indices[first as usize..*self.index_count as usize]
    }

    /// The vertices added from `start` on.
    pub fn vertices_from(&self, start: u32) -> &[FrameVertex] {
        &self.vertices[start as usize..*self.vertex_count as usize]
    }

    /// Like `finish_draw`, for a draw whose vertices are in the vertex cache
    /// (`draw_flags::CACHED_VERTICES`; its indices count from the cache's
    /// first vertex, so merging needs no shift).
    ///
    /// `window`: the first vertex of the cache's window the indices count
    /// from (`vertex_cache::window_of`), kept in `first_vertex`; draws merge
    /// only within one window.
    pub fn finish_cached_draw(&mut self, mut draw: Draw, window: u32) {
        draw.flags |= draw_flags::CACHED_VERTICES;
        draw.first_vertex = window;
        draw.vertex_count = 0;
        draw.index_count = *self.index_count - draw.first_index;
        if draw.index_count == 0 {
            return;
        }
        if let Some(previous) = mergeable(self.draws, *self.merge_floor, *self.draw_count) {
            if previous.same_state(&draw)
                && previous.first_vertex == draw.first_vertex
                && previous.first_index + previous.index_count == draw.first_index
            {
                previous.index_count += draw.index_count;
                return;
            }
        }
        if *self.draw_count as usize == self.draws.len() {
            *self.overflowed = 1;
            *self.index_count = draw.first_index;
            return;
        }
        self.draws[*self.draw_count as usize] = draw;
        *self.draw_count += 1;
        crate::debug_hooks::call(crate::debug_hooks::Point::DrawAdded, *self.draw_count, self.draws.as_ptr() as usize as u32);
    }

    /// Finishes a raw draw whose vertices stay in PSP RAM (zero copy,
    /// `draw_flags::RAW_PSP_RAM`): its index runs (added since `draw`
    /// started) count from `address`. Joined to the draw before when that
    /// one is the same but for an earlier address a whole number of
    /// `stride`s before (the next chunk of a batch, the next PRIM): its runs
    /// are counted from there instead, while the vertex numbers fit 16 bits.
    pub fn finish_raw_psp_draw(&mut self, draw: Draw, address: u32, stride: u32) {
        let runs = &self.indices[draw.first_index as usize..*self.index_count as usize];
        let end = runs.chunks_exact(3).map(|run| run[1] as u32 + run[2] as u32).max().unwrap_or(0);
        self.finish_raw_psp_draw_to(draw, address, stride, end);
    }

    /// `finish_raw_psp_draw` where the vertex after the runs' last one is
    /// known (`end`, counted from `address`).
    pub fn finish_raw_psp_draw_to(&mut self, mut draw: Draw, address: u32, stride: u32, end: u32) {
        draw.flags |= draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM | draw_flags::INDEX_RUNS;
        draw.flags &= !draw_flags::CACHED_VERTICES;
        draw.first_vertex = address;
        draw.vertex_count = 0;
        draw.index_count = *self.index_count - draw.first_index;
        if draw.index_count == 0 {
            return;
        }
        if let Some(previous) = mergeable(self.draws, *self.merge_floor, *self.draw_count) {
            let skip = address.wrapping_sub(previous.first_vertex);
            let joinable = previous.flags & draw_flags::RAW_PSP_RAM != 0
                && previous.same_state(&draw)
                && previous.first_index + previous.index_count == draw.first_index
                && address >= previous.first_vertex
                && stride > 0
                && skip % stride == 0;
            if joinable {
                let skipped = skip / stride;
                let runs = &mut self.indices[draw.first_index as usize..(draw.first_index + draw.index_count) as usize];
                // Each run is [primitive type, vertex count, first vertex].
                if skipped + end <= 65_536 {
                    for run in runs.chunks_exact_mut(3) {
                        run[2] += skipped as u16;
                    }
                    previous.index_count += draw.index_count;
                    return;
                }
            }
        }
        self.add_raw_draw(draw);
    }

    /// Finishes a raw draw of indexed PRIMs whose indices (added since
    /// `draw` started) are a plain triangle list counted from `place`: the
    /// byte offset of a raw arena window, or with `in_psp_ram` a PSP address
    /// (zero copy, `draw_flags::RAW_PSP_RAM`). Joined to the draw before
    /// when that one is the same, listed too and counts from the same place
    /// (the indices then go on as they are).
    ///
    /// `span` (with `in_psp_ram`): the vertex numbers the indices can hold,
    /// the producer's bounds (`span_words`: from the span's first vertex at
    /// `place`, 0..`highest - lowest + 1`, or from the vertex address,
    /// `lowest..highest + 1`), kept in `vertex_count` for the display
    /// (`Draw::listed_span`); a join keeps the span holding both. 0: not
    /// known (the display scans the indices).
    pub fn finish_raw_listed_draw(&mut self, mut draw: Draw, place: u32, in_psp_ram: bool, span: u32) {
        draw.flags |= draw_flags::RAW_VERTICES;
        if in_psp_ram {
            draw.flags |= draw_flags::RAW_PSP_RAM;
        }
        draw.flags &= !(draw_flags::CACHED_VERTICES | draw_flags::INDEX_RUNS);
        draw.first_vertex = place;
        draw.vertex_count = if in_psp_ram { span } else { 0 };
        draw.index_count = *self.index_count - draw.first_index;
        if draw.index_count == 0 {
            return;
        }
        if let Some(previous) = mergeable(self.draws, *self.merge_floor, *self.draw_count) {
            if previous.same_state(&draw)
                && previous.first_vertex == draw.first_vertex
                && previous.first_index + previous.index_count == draw.first_index
            {
                previous.index_count += draw.index_count;
                // Both parts' indices count from `place`.
                previous.vertex_count = joined_span(previous.vertex_count, draw.vertex_count);
                return;
            }
        }
        self.add_raw_draw(draw);
    }

    /// `finish_raw_listed_draw` for a draw left in place (`RAW_PSP_RAM`)
    /// whose triangle list is the index memo's (`Frame::memo_indices`, from
    /// `memo_at`, `corners` long; one triangle strip that long if `strip`,
    /// `MEMO_STRIP`): nothing added to the indices. Joined to the draw
    /// before as listed draws are: a memo list follows on a memo list whose
    /// list ends where this one's starts; a strip follows on a strip only
    /// across a bridge (`bridge` words in front of `memo_at`, the memo's
    /// `Found::bridge`; 0: never joined, two strips one after the other are
    /// no strip), which continues the strip before into this one with
    /// triangles of no area and this one's first triangle at an even place:
    /// the same triangles, each with its winding, in the same order. The
    /// joined draw counts from the same place, so every corner names the
    /// same vertex as in its own draw.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_raw_memo_draw(&mut self, mut draw: Draw, place: u32, span: u32, memo_at: u32, corners: u32, strip: bool, bridge: u32) {
        if corners == 0 || memo_at & (MEMO_INDICES | MEMO_STRIP) != 0 {
            return;
        }
        draw.flags |= draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM;
        draw.flags &= !(draw_flags::CACHED_VERTICES | draw_flags::INDEX_RUNS);
        draw.first_vertex = place;
        draw.vertex_count = span;
        draw.first_index = memo_at | MEMO_INDICES | if strip { MEMO_STRIP } else { 0 };
        draw.index_count = corners;
        if let Some(previous) = mergeable(self.draws, *self.merge_floor, *self.draw_count) {
            // Between the two draws' corners: nothing (lists), the bridge
            // (strips), else no join (a list and a strip, or no bridge).
            let gap = match (previous.first_index & MEMO_STRIP != 0, strip) {
                (false, false) => Some(0),
                (true, true) if bridge != 0 => Some(bridge),
                _ => None,
            };
            if let Some(gap) = gap.filter(|&gap| {
                previous.same_state(&draw)
                    && previous.first_vertex == draw.first_vertex
                    && previous.first_index.wrapping_add(previous.index_count).wrapping_add(gap) == draw.first_index
            }) {
                previous.index_count += gap + draw.index_count;
                previous.vertex_count = joined_span(previous.vertex_count, draw.vertex_count);
                crate::debug_hooks::call(crate::debug_hooks::Point::DrawJoined, previous.first_index & !(MEMO_INDICES | MEMO_STRIP), memo_at | gap << 24);
                return;
            }
        }
        self.add_raw_draw(draw);
    }

    /// Adds a finished raw draw as a new draw (its vertices aren't in
    /// `Frame::vertices`); drops its indices if the draw list is full.
    fn add_raw_draw(&mut self, draw: Draw) {
        if *self.draw_count as usize == self.draws.len() {
            *self.overflowed = 1;
            if draw.first_index & MEMO_INDICES == 0 {
                *self.index_count = draw.first_index;
            }
            return;
        }
        self.draws[*self.draw_count as usize] = draw;
        *self.draw_count += 1;
        crate::debug_hooks::call(crate::debug_hooks::Point::DrawAdded, *self.draw_count, self.draws.as_ptr() as usize as u32);
    }

    /// Like `finish_cached_draw`, for a draw of raw PSP vertices
    /// (`draw_flags::RAW_VERTICES`): `window` is the byte offset of the raw
    /// arena's window its index runs count from, kept in `first_vertex`;
    /// draws merge within one window (and one vertex format, `same_state`).
    pub fn finish_raw_draw(&mut self, mut draw: Draw, window: u32) {
        draw.flags |= draw_flags::RAW_VERTICES | draw_flags::INDEX_RUNS;
        draw.flags &= !draw_flags::CACHED_VERTICES;
        draw.first_vertex = window;
        draw.vertex_count = 0;
        draw.index_count = *self.index_count - draw.first_index;
        if draw.index_count == 0 {
            return;
        }
        if let Some(previous) = mergeable(self.draws, *self.merge_floor, *self.draw_count) {
            if previous.same_state(&draw)
                && previous.first_vertex == draw.first_vertex
                && previous.first_index + previous.index_count == draw.first_index
            {
                previous.index_count += draw.index_count;
                return;
            }
        }
        self.add_raw_draw(draw);
    }

    /// Drops the vertices from `count` on (a run that went back to the
    /// general path).
    pub fn truncate_vertices(&mut self, count: u32) {
        *self.vertex_count = count.min(*self.vertex_count);
    }

    /// Adds a vertex to the draw that starts at `first_vertex` and returns
    /// its number within that draw. `None` (and `overflowed` set) if the
    /// frame or the draw is full.
    #[inline]
    pub fn add_vertex(&mut self, first_vertex: u32, vertex: FrameVertex) -> Option<u16> {
        let number = *self.vertex_count - first_vertex;
        if *self.vertex_count as usize == self.vertices.len() || number >= MAX_DRAW_VERTICES {
            *self.overflowed = 1;
            return None;
        }
        self.vertices[*self.vertex_count as usize] = vertex;
        *self.vertex_count += 1;
        Some(number as u16)
    }
    /// Room for `count` more vertices of the draw that starts at
    /// `first_vertex`, right after the frame's last one, to be written
    /// before `commit_vertices` adds them (or left unused). `None` if
    /// the frame or the draw hasn't that much room (`overflowed` not set:
    /// the caller adds them with `add_vertex` then).
    #[inline]
    pub fn spare_vertices(&mut self, first_vertex: u32, count: u32) -> Option<&mut [FrameVertex]> {
        let start = *self.vertex_count as usize;
        let fits = start + count as usize <= self.vertices.len() && *self.vertex_count - first_vertex + count <= MAX_DRAW_VERTICES;
        fits.then(|| &mut self.vertices[start..start + count as usize])
    }
    /// Adds the first `count` of the vertices written into `spare_vertices`.
    #[inline]
    pub fn commit_vertices(&mut self, count: u32) {
        *self.vertex_count += count;
    }
    /// Adds a triangle corner: vertex `number` of the current draw. `None`
    /// (and `overflowed` set) if the index list is full.
    #[inline]
    pub fn add_index(&mut self, number: u16) -> Option<()> {
        if *self.index_count as usize == self.indices.len() {
            *self.overflowed = 1;
            return None;
        }
        self.indices[*self.index_count as usize] = number;
        *self.index_count += 1;
        Some(())
    }
    /// Room for `count` more triangle corners, to be filled in by the
    /// caller (all of them). `None` (and `overflowed` set) if the index
    /// list is full. One check for a whole draw instead of one per index.
    #[inline]
    pub fn reserve_indices(&mut self, count: usize) -> Option<&mut [u16]> {
        let start = *self.index_count as usize;
        if start + count > self.indices.len() {
            *self.overflowed = 1;
            return None;
        }
        *self.index_count += count as u32;
        Some(&mut self.indices[start..start + count])
    }
    /// Adds a vertex used once, as the next triangle corner (rectangles,
    /// 2D and triangles cut at the near plane).
    #[inline]
    pub fn add_corner(&mut self, first_vertex: u32, vertex: FrameVertex) -> Option<()> {
        let number = self.add_vertex(first_vertex, vertex)?;
        self.add_index(number)
    }
    /// Drops everything added since `draw` started (an unreadable or
    /// overflowing draw).
    pub fn undo_draw(&mut self, draw: &Draw) {
        *self.vertex_count = draw.first_vertex;
        *self.index_count = draw.first_index;
    }
    /// Adds the vertices and indices added since `draw.first_vertex` /
    /// `draw.first_index` as a draw, merging it into the previous draw when
    /// the state is identical, everything follows on directly and the
    /// merged draw stays within `MAX_DRAW_VERTICES`. Fewer, larger draws
    /// are much cheaper on the GPU.
    pub fn finish_draw(&mut self, mut draw: Draw) {
        draw.vertex_count = *self.vertex_count - draw.first_vertex;
        draw.index_count = *self.index_count - draw.first_index;
        if draw.index_count == 0 {
            self.undo_draw(&draw);
            return;
        }
        let vertices = &self.vertices[draw.first_vertex as usize..*self.vertex_count as usize];
        if crate::hidden_draws::maybe_cover(&draw, vertices) {
            // Its index if it stays a draw of its own (merged: one less).
            *self.occluders_end = *self.draw_count + 1;
        }

        if let Some(previous) = mergeable(self.draws, *self.merge_floor, *self.draw_count) {
            if previous.same_state(&draw)
                && previous.first_vertex + previous.vertex_count == draw.first_vertex
                && previous.first_index + previous.index_count == draw.first_index
                && previous.vertex_count + draw.vertex_count <= MAX_DRAW_VERTICES
            {
                // The new indices count from the new draw's first vertex;
                // from now on they count from the previous draw's.
                let shift = previous.vertex_count as u16;
                let added = &mut self.indices[draw.first_index as usize..*self.index_count as usize];
                if draw.flags & draw_flags::INDEX_RUNS != 0 {
                    for run in added.chunks_exact_mut(3) {
                        run[2] += shift;
                    }
                } else {
                    for index in added {
                        *index += shift;
                    }
                }
                previous.vertex_count += draw.vertex_count;
                previous.index_count += draw.index_count;
                return;
            }
        }

        if *self.draw_count as usize == self.draws.len() {
            *self.overflowed = 1;
            self.undo_draw(&draw);
            return;
        }
        self.draws[*self.draw_count as usize] = draw;
        *self.draw_count += 1;
        crate::debug_hooks::call(crate::debug_hooks::Point::DrawAdded, *self.draw_count, self.draws.as_ptr() as usize as u32);
    }
}

/// The triangles of an index run (`draw_flags::INDEX_RUNS`) of `count`
/// vertices: lists (3 per triangle), strips and fans.
pub fn run_triangles(primitive_type: u16, count: u16) -> u32 {
    match primitive_type as u32 {
        crate::command::primitive::TRIANGLES => count as u32 / 3,
        // Raw sprites (`draw_flags::RAW_SPRITES`): `count` sprites, two each.
        crate::command::primitive::RECTANGLES => 2 * count as u32,
        _ => (count as u32).saturating_sub(2),
    }
}

/// An index run's triangle corners (`[primitive type, count, first vertex]`),
/// in the GE's order: lists 3t, 3t+1, 3t+2; strips t, t+1, t+2; fans 0,
/// t+1, t+2 (the order the recorder wrote indices in before runs).
pub fn run_indices(run: &[u16]) -> impl Iterator<Item = u16> {
    let (kind, base) = (run[0] as u32, run[2]);
    (0..run_triangles(run[0], run[1]) as u16).flat_map(move |t| {
        let corners = match kind {
            crate::command::primitive::TRIANGLES => [3 * t, 3 * t + 1, 3 * t + 2],
            // Sprite t / 2's corners 0 1 2, then 1 3 2 (the CPU path's order).
            crate::command::primitive::RECTANGLES if t % 2 == 0 => [2 * t, 2 * t + 1, 2 * t + 2],
            crate::command::primitive::RECTANGLES => [2 * t - 1, 2 * t + 1, 2 * t],
            crate::command::primitive::TRIANGLE_STRIP => strip_triangle(t as u32).map(|corner| corner as u16),
            _ => [0, t + 1, t + 2], // TRIANGLE_FAN
        };
        corners.map(|corner| base + corner)
    })
}

/// How many indices `stitched_strip` gives for `runs`; None unless every
/// run is a triangle strip and one of them has a triangle.
pub fn stitched_strip_count(runs: &[u16]) -> Option<u32> {
    stitched_strip_counts(runs).map(|(count, _)| count)
}

/// `stitched_strip_count`, and the corners of the runs' triangles as a list
/// (3 x `run_triangles` of each), in one pass over the runs.
pub fn stitched_strip_counts(runs: &[u16]) -> Option<(u32, u32)> {
    let (mut count, mut triangles) = (0u32, 0u32);
    for run in runs.chunks_exact(3) {
        if run[0] as u32 != crate::command::primitive::TRIANGLE_STRIP {
            return None;
        }
        if run[1] < 3 {
            continue; // no triangle
        }
        if count > 0 {
            count += 2;
            count += count % 2;
        }
        count += run[1] as u32;
        triangles += run[1] as u32 - 2;
    }
    (count > 0).then_some((count, 3 * triangles))
}

/// Triangle-strip runs as ONE triangle strip with the same triangles in the
/// same order and winding as `run_indices` gives them as a list. Strips turn
/// every second triangle around (i + 1, i, i + 2 for odd i, as
/// `strip_triangle`), so each run starts at an even position: runs are
/// joined by repeating the last index before the join and the first after
/// it (plus the first once more where the length so far is odd). Every
/// triangle across a join has a repeated corner: no area, nothing drawn.
/// Runs of fewer than three vertices have no triangles and are left out.
/// Only for runs that are all strips (`stitched_strip_count`).
pub fn stitched_strip(runs: &[u16]) -> impl Iterator<Item = u16> + '_ {
    let (mut length, mut last) = (0u32, 0u16);
    runs.chunks_exact(3).filter(|run| run[1] >= 3).flat_map(move |run| {
        let (count, base) = (run[1], run[2]);
        let (mut join, mut joins) = ([0u16; 3], 0usize);
        if length > 0 {
            join = [last, base, base];
            joins = if length % 2 == 0 { 2 } else { 3 };
        }
        length += joins as u32 + count as u32;
        last = base.wrapping_add(count - 1);
        join.into_iter().take(joins).chain((0..count).map(move |k| base.wrapping_add(k)))
    })
}

/// `stitched_strip`'s indices as little-endian bytes into `out`, which has
/// room for all of them (`stitched_strip_count`, two bytes each). Run by run
/// with one counting loop each: through the iterator an index cost the frame's
/// end ~17 cycles (Need for Speed's race: 84,000 a frame, 3.3 ms).
pub fn write_stitched_strip(runs: &[u16], out: &mut [u8]) {
    let mut rest = out;
    let (mut odd, mut last) = (false, None);
    for run in runs.chunks_exact(3).filter(|run| run[1] >= 3) {
        let (count, base) = (run[1], run[2]);
        if let Some(last) = last {
            let join = [last, base, base];
            let joins = if odd { 3 } else { 2 };
            let (to, after) = rest.split_at_mut(2 * joins);
            for (bytes, index) in to.chunks_exact_mut(2).zip(join) {
                bytes.copy_from_slice(&index.to_le_bytes());
            }
            rest = after;
            odd = false; // (an odd length takes three: even again)
        }
        let (to, after) = rest.split_at_mut(2 * count as usize);
        for (bytes, k) in to.chunks_exact_mut(2).zip(0..count) {
            bytes.copy_from_slice(&base.wrapping_add(k).to_le_bytes());
        }
        rest = after;
        odd ^= count % 2 != 0;
        last = Some(base.wrapping_add(count - 1));
    }
}

/// A triangle list (`list`, 3 corners a triangle) as one triangle strip with
/// the same triangles in the same order, each with its corners in the same
/// order (`strip_triangle`: i + 1, i, i + 2 at odd places), so the same
/// winding for `draw_flags::CULL`. A triangle whose first two corners are
/// the strip's last two, in the order its place takes them, adds its third
/// corner only (a converted GE strip continues so). Any other starts again
/// at an even place after a join, as in `stitched_strip`: the last index
/// repeated, then its first corner (once more where the length so far is
/// odd); every triangle across a join has a repeated corner: no area,
/// nothing drawn. Written into `out`; its length, or None if that is not
/// shorter than the list, `out` is too short, or the list is no whole
/// number of triangles.
pub fn list_as_strip(list: &[u16], out: &mut [u16]) -> Option<usize> {
    if list.len() % 3 != 0 || list.is_empty() {
        return None;
    }
    // Never longer than the list: a strip that would be is no use.
    let room = out.len().min(list.len() - 1);
    let out = &mut out[..room];
    let mut length = 0usize;
    for triangle in list.chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]];
        if length >= 2 {
            let (p, q) = (out[length - 2], out[length - 1]);
            // The next place is length - 2: even takes (p, q, c), odd (q, p, c).
            let continues = if length % 2 == 0 { (a, b) == (p, q) } else { (a, b) == (q, p) };
            if continues {
                *out.get_mut(length)? = c;
                length += 1;
                continue;
            }
            let joins = if length % 2 == 0 { 2 } else { 3 };
            let slots = out.get_mut(length..length + joins + 3)?;
            slots[0] = q;
            slots[1..joins].fill(a);
            slots[joins..].copy_from_slice(&[a, b, c]);
            length += joins + 3;
        } else {
            out.get_mut(..3)?.copy_from_slice(&[a, b, c]);
            length = 3;
        }
    }
    Some(length)
}

/// Whether a triangle has a repeated corner (no area: nothing drawn).
#[inline]
pub(crate) fn degenerate([a, b, c]: [u16; 3]) -> bool {
    a == b || b == c || a == c
}

/// The triangles a strip (`list_as_strip`, `MEMO_STRIP`) draws, as a
/// triangle list in order, each with its corners as `strip_triangle` orders
/// them; the degenerate ones left out (a join's, and any the list had:
/// nothing drawn either way). The list it was made from, without those.
pub fn strip_list(strip: &[u16]) -> impl Iterator<Item = u16> + '_ {
    (0..strip.len().saturating_sub(2) as u32)
        .map(move |t| strip_triangle(t).map(|k| strip[k as usize]))
        .filter(|&triangle| !degenerate(triangle))
        .flatten()
}

/// How many triangles `strip_list` gives.
pub fn strip_list_triangles(strip: &[u16]) -> u32 {
    strip.windows(3).filter(|w| !degenerate([w[0], w[1], w[2]])).count() as u32
}

/// Whether `strip` draws the triangles of `list` (`strip_list`: the same
/// non-degenerate triangles, in order, each with its corners in order).
pub fn strip_draws_list(strip: &[u16], list: &[u16]) -> bool {
    let triangles = list.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).filter(|&t| !degenerate(t)).flatten();
    list.len() % 3 == 0 && strip_list(strip).eq(triangles)
}

/// `strip_list` written into `out` (at most its length); how many corners.
pub fn write_strip_list(strip: &[u16], out: &mut [u16]) -> usize {
    let mut at = 0;
    for (slot, corner) in out.iter_mut().zip(strip_list(strip)) {
        *slot = corner;
        at += 1;
    }
    at
}

/// A frame's textures and palettes while recording (`Frame::split`).
pub struct Catalog<'a> {
    texture_count: &'a mut u32,
    palette_word_count: &'a mut u32,
    overflowed: &'a mut u32,
    last_texture: &'a mut u32,
    dither_matrix_count: &'a mut u32,
    dither_matrices: &'a mut [u64; MAX_DITHER_MATRICES],
    stencil_state_count: &'a mut u32,
    stencil_states: &'a mut [crate::blend::StencilState; MAX_STENCIL_STATES],
    textures: &'a mut [TextureDescriptor; MAX_TEXTURES],
    texture_lookup: &'a mut [u16; TEXTURE_LOOKUP_SLOTS],
    palette_count: &'a mut u32,
    palettes: &'a mut [FramePalette; MAX_FRAME_PALETTES],
    palette_slots: &'a mut [u16; PALETTE_SLOTS],
    texture_levels: &'a mut [TextureLevels; MAX_TEXTURES],
    /// `Frame::texture_samples` (`2 * MAX_TEXTURES` entries), by pointer: the
    /// copier writes the entries it was handed (`texture_sample_place`)
    /// while the catalog is in use.
    texture_samples: *mut u32,
    texture_sampled: &'a mut [u32; MAX_TEXTURES / 32],
    depth_buffer_count: &'a mut u32,
    depth_buffers: &'a mut [FramebufferDepth; MAX_DEPTH_BUFFERS],
    texture_copy_count: &'a mut u32,
    texture_copies: &'a mut [crate::texture_copies::TextureCopy; crate::texture_copies::MAX_FRAME_COPIES],
}

/// A palette's place in a frame (`Catalog::add_palette`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalettePlace {
    /// Its index in `Frame::palettes`.
    pub index: u32,
    /// Where its words go in `Frame::palette_words`.
    pub offset: u32,
    pub word_count: u32,
}

impl Catalog<'_> {
    /// Notes that draws into `framebuffer` test or write depth in the depth
    /// buffer at `address` with `stride` (`Frame::depth_buffers`); a second,
    /// different one marks it `MIXED_DEPTH`.
    pub fn note_depth_buffer(&mut self, framebuffer: u32, address: u32, stride: u32) {
        let count = *self.depth_buffer_count as usize;
        if let Some(known) = self.depth_buffers[..count].iter_mut().find(|known| known.framebuffer == framebuffer) {
            if (known.address, known.stride) != (address, stride) {
                known.address = MIXED_DEPTH;
            }
            return;
        }
        if let Some(slot) = self.depth_buffers.get_mut(count) {
            *slot = FramebufferDepth { framebuffer, address, stride };
            *self.depth_buffer_count += 1;
        }
    }

    /// The frame's texture copies so far (`Frame::texture_copies`).
    pub fn texture_copies(&self) -> &[crate::texture_copies::TextureCopy] {
        &self.texture_copies[..(*self.texture_copy_count as usize).min(crate::texture_copies::MAX_FRAME_COPIES)]
    }

    /// Adds a texture copy to the frame, if there is room (the caller asked
    /// `texture_copies`).
    pub fn add_texture_copy(&mut self, copy: crate::texture_copies::TextureCopy) {
        if let Some(slot) = self.texture_copies.get_mut(*self.texture_copy_count as usize) {
            *slot = copy;
            *self.texture_copy_count += 1;
        }
    }

    /// The index of the GE's dither matrix `matrix` in
    /// `Frame::dither_matrices`, added if new; with the table full it takes
    /// the last entry's place.
    pub fn add_dither_matrix(&mut self, matrix: u64) -> usize {
        let count = (*self.dither_matrix_count as usize).min(MAX_DITHER_MATRICES);
        if !DITHER_PER_DRAW.load(core::sync::atomic::Ordering::Relaxed) {
            self.dither_matrices[0] = matrix;
            *self.dither_matrix_count = 1;
            return 0;
        }
        if let Some(index) = self.dither_matrices[..count].iter().position(|&known| known == matrix) {
            return index;
        }
        let index = count.min(MAX_DITHER_MATRICES - 1);
        self.dither_matrices[index] = matrix;
        *self.dither_matrix_count = index as u32 + 1;
        index
    }

    /// The dither matrix `draw` names, if the frame has it.
    pub fn dither_matrix_of(&self, draw: &Draw) -> Option<u64> {
        self.dither_matrices[..(*self.dither_matrix_count as usize).min(MAX_DITHER_MATRICES)].get(draw.dither_matrix_index()).copied()
    }

    /// The index of `state` in `Frame::stencil_states`, added if new;
    /// `None` if the table is full.
    pub fn add_stencil_state(&mut self, state: crate::blend::StencilState) -> Option<usize> {
        let count = *self.stencil_state_count as usize;
        if let Some(index) = self.stencil_states[..count].iter().position(|&known| known == state) {
            return Some(index);
        }
        let slot = self.stencil_states.get_mut(count)?;
        *slot = state;
        *self.stencil_state_count += 1;
        Some(count)
    }

    /// The stencil state at `index` (`add_stencil_state`), if there is one.
    pub fn stencil_state(&self, index: usize) -> Option<crate::blend::StencilState> {
        self.stencil_states[..*self.stencil_state_count as usize].get(index).copied()
    }

    pub fn textures(&self) -> &[TextureDescriptor] {
        &self.textures[..*self.texture_count as usize]
    }

    /// The mip levels of the texture at `index` (one with
    /// `texture_flags::LEVELS_SHIFT`).
    /// True if texture `index`'s sample was taken in this frame or handed
    /// to the copier (`texture_sample_place`); also for an index out of
    /// range (nothing to sample).
    pub fn is_sampled(&self, index: u32) -> bool {
        let index = index as usize;
        index >= MAX_TEXTURES || self.texture_sampled[index / 32] & (1 << (index % 32)) != 0
    }

    /// Takes back `texture_sample_place`'s note for a sample that wasn't
    /// handed to the copier after all.
    pub fn unmark_sampled(&mut self, index: u32) {
        let index = index as usize;
        if index < MAX_TEXTURES {
            self.texture_sampled[index / 32] &= !(1 << (index % 32));
        }
    }

    /// Stores texture `index`'s sample, taken now (`texture::quick_sample`).
    pub fn set_texture_sample(&mut self, index: u32, sample: u32) {
        if let Some(entry) = self.texture_sample_place(index) {
            // Safe: the entry is in the frame and this texture's alone.
            unsafe { entry.write(sample) };
        }
    }

    /// Texture `index`'s `Frame::texture_samples` entry, noted as sampled:
    /// for a sample task (`copy_tasks::Layout::Sample`), whose copier writes
    /// it. Nobody else writes it until the texture is added again in a later
    /// frame (`add_texture`), when every task is done. `None` out of range.
    pub fn texture_sample_place(&mut self, index: u32) -> Option<*mut u32> {
        let index = index as usize;
        if index >= MAX_TEXTURES {
            return None;
        }
        self.texture_sampled[index / 32] |= 1 << (index % 32);
        // Safe: `texture_samples` points to `2 * MAX_TEXTURES` entries.
        Some(unsafe { self.texture_samples.add(index) })
    }

    /// Texture `index`'s top sample entry (`Frame::texture_top_sample`),
    /// written like `texture_sample_place`'s, by the copier or the capture,
    /// after the texture's first sample was placed. `None` out of range.
    pub fn texture_top_sample_place(&mut self, index: u32) -> Option<*mut u32> {
        let index = index as usize;
        if index >= MAX_TEXTURES {
            return None;
        }
        // Safe: `texture_samples` points to `2 * MAX_TEXTURES` entries.
        Some(unsafe { self.texture_samples.add(MAX_TEXTURES + index) })
    }

    pub fn set_texture_levels(&mut self, index: u32, levels: &TextureLevels) {
        if let Some(entry) = self.texture_levels.get_mut(index as usize) {
            *entry = *levels;
        }
    }

    /// Returns the index of an identical texture already in this frame, or
    /// adds it. `None` if the texture table is full.
    pub fn add_texture(&mut self, texture: TextureDescriptor) -> Option<u32> {
        if self.textures().get(*self.last_texture as usize) == Some(&texture) {
            return Some(*self.last_texture);
        }
        let mut slot = texture_slot(&texture);
        loop {
            match self.texture_lookup[slot] {
                0 => break,
                entry => {
                    let index = entry as u32 - 1;
                    if self.textures[index as usize] == texture {
                        *self.last_texture = index;
                        return Some(index);
                    }
                }
            }
            slot = (slot + 1) % TEXTURE_LOOKUP_SLOTS;
        }
        if *self.texture_count as usize == MAX_TEXTURES {
            *self.overflowed = 1;
            return None;
        }
        self.textures[*self.texture_count as usize] = texture;
        // Not sampled yet (`recorder::sample_texture`). Safe: the index is
        // below MAX_TEXTURES (checked above), and no task of this frame has
        // its entry yet.
        let index = *self.texture_count as usize;
        unsafe {
            self.texture_samples.add(index).write(0);
            self.texture_samples.add(MAX_TEXTURES + index).write(0);
        }
        self.texture_sampled[index / 32] &= !(1 << (index % 32));
        *self.texture_count += 1;
        self.texture_lookup[slot] = *self.texture_count as u16;
        *self.last_texture = *self.texture_count - 1;
        Some(*self.last_texture)
    }
    /// The place of the palette of `word_count` words loaded from physical
    /// `address` (0: words restored from a saved state): the one it got
    /// earlier in this frame, or a new one (`palette_count` grows by one:
    /// its words are still to be stored, `Geometry::fill_palette`). Only
    /// the place is reserved here; nothing is read. `None` if the frame's
    /// palette table or words are full.
    pub fn add_palette(&mut self, address: u32, word_count: u32) -> Option<PalettePlace> {
        let mut slot = palette_slot(address, word_count);
        loop {
            match self.palette_slots[slot] {
                0 => break,
                entry => {
                    let index = entry as u32 - 1;
                    let known = self.palettes[index as usize];
                    if known.address == address && known.word_count == word_count {
                        return Some(PalettePlace { index, offset: known.offset, word_count });
                    }
                }
            }
            slot = (slot + 1) % PALETTE_SLOTS;
        }
        let index = *self.palette_count;
        let offset = *self.palette_word_count;
        if index as usize == MAX_FRAME_PALETTES || (offset + word_count) as usize > MAX_PALETTE_WORDS {
            *self.overflowed = 1;
            return None;
        }
        self.palettes[index as usize] = FramePalette { address, word_count, offset };
        *self.palette_count += 1;
        *self.palette_word_count += word_count;
        self.palette_slots[slot] = *self.palette_count as u16;
        Some(PalettePlace { index, offset, word_count })
    }

    /// Palettes placed in this frame so far (`add_palette`).
    pub fn palette_count(&self) -> u32 {
        *self.palette_count
    }
}

/// Where `Frame::palette_slots` starts looking for a palette.
fn palette_slot(address: u32, word_count: u32) -> usize {
    let mixed = (address ^ word_count.rotate_left(24)).wrapping_mul(0x9E37_79B1);
    (mixed >> 20) as usize % PALETTE_SLOTS
}

/// Where `Frame::texture_lookup` starts looking for a texture.
fn texture_slot(texture: &TextureDescriptor) -> usize {
    let mixed = texture.address.wrapping_mul(0x9E37_79B1)
        ^ texture.palette_hash.wrapping_mul(0x85EB_CA6B)
        ^ texture.clut_format.rotate_left(13)
        ^ (texture.format as u32) << 27
        ^ (texture.width as u32) << 16
        ^ texture.height as u32;
    (mixed.wrapping_mul(0x9E37_79B1) >> 22) as usize % TEXTURE_LOOKUP_SLOTS
}

/// No frame drawn for this long: the display's render targets may hold
/// pictures of before. A savestate load stops the game for seconds
/// ("Please wait..."), and its frame numbers go on as before (same capture
/// session), so this is how the display notices one. After a plain pause
/// Sony's picture is the same frame, so re-seeding then does no harm.
pub const TARGETS_OUTDATED_AFTER_US: u64 = 1_000_000;

/// The display's render targets hold pictures of before (see
/// `TARGETS_OUTDATED_AFTER_US`): the frame numbers started again (a new
/// capture session) or no frame was drawn for a second or more.
pub fn targets_outdated(last_drawn: u32, frame_number: u32, idle_us: u64) -> bool {
    last_drawn != 0 && (frame_number < last_drawn || idle_us >= TARGETS_OUTDATED_AFTER_US)
}

#[cfg(test)]
mod cpu_corner_depth_bias_tests {
    use super::*;

    /// A draw with depth test `function` that doesn't write depth (KB's
    /// car reflections: tests ff007727).
    fn draw(function: u32, flags: u32, transform: u32) -> Draw {
        let tests = test_flags::DEPTH_TEST | test_flags::DEPTH_WRITE_DISABLED | function << test_flags::DEPTH_FUNCTION_SHIFT;
        Draw { tests, flags, transform, ..Draw::default() }
    }

    /// Corners of a CPU-transformed 3D draw: depths across the triangle.
    fn sloped() -> [FrameVertex; 3] {
        [0.473_679f32, 0.51, 0.502_31].map(|z| FrameVertex { z, w: 1.7, ..FrameVertex::default() })
    }

    /// NFS UR's race minimap box (2026-12-10, tests/dumps/nfs_ULES00025/
    /// race-start.bin draw 544): CPU corners all at 0.473679 (31042.55),
    /// "<=" (tests 502), depth written. With 8 units of bias it wrote that
    /// much nearer and the track line drawn next at the same depth ("<=")
    /// failed on the Vita; the GE passes it (both floored to 31042). No
    /// bias for a flat draw that writes depth; a sloped one keeps it (NFS's
    /// car passes), so does a flat one that doesn't write.
    #[test]
    fn flat_draws_that_write_depth_take_no_bias() {
        let box_corners = [(13.03, 185.68), (88.18, 185.68), (13.03, 260.96), (88.18, 185.68), (88.18, 260.96), (13.03, 260.96)]
            .map(|(x, y)| FrameVertex { x, y, z: 0.473_679, w: 1.0, color: 0x4000_0000, ..FrameVertex::default() });
        let minimap_box = Draw { tests: 0x502, flags: 0x0a00_0042, vertex_count: 6, ..Draw::default() };
        assert_eq!(cpu_corner_depth_bias(&minimap_box, &box_corners, 8), 0);
        let car_pass = Draw { tests: 0x502, flags: 0x0a00_0007, vertex_count: 3, ..Draw::default() };
        assert_eq!(cpu_corner_depth_bias(&car_pass, &sloped(), 8), -8);
        let not_writing = Draw { tests: 0x522, ..minimap_box };
        assert_eq!(cpu_corner_depth_bias(&not_writing, &box_corners, 8), -8);
        // Corners not known (outside `vertices`): biased as before.
        assert_eq!(cpu_corner_depth_bias(&minimap_box, &[], 8), -8);
    }

    /// KB's car reflection: CPU corners, ">=": pushed toward passing.
    #[test]
    fn cpu_corner_draws_pass_or_equal_depth_tests_like_the_ge() {
        assert_eq!(cpu_corner_depth_bias(&draw(7, 0x487, 0), &sloped(), 8), 8);
        assert_eq!(cpu_corner_depth_bias(&draw(5, 0x487, 0), &sloped(), 8), -8);
        // Strict tests, equality, always / never: no bias.
        for function in [0, 1, 2, 3, 4, 6] {
            assert_eq!(cpu_corner_depth_bias(&draw(function, 0x487, 0), &sloped(), 8), 0, "function {function}");
        }
        // GPU-transformed or raw draws (the paint): no bias.
        assert_eq!(cpu_corner_depth_bias(&draw(7, 0x487, 41), &sloped(), 8), 0);
        assert_eq!(cpu_corner_depth_bias(&draw(7, 0x487 | draw_flags::RAW_VERTICES, 0), &sloped(), 8), 0);
        // No depth test, or the bias switched off.
        assert_eq!(cpu_corner_depth_bias(&Draw { tests: 7 << test_flags::DEPTH_FUNCTION_SHIFT, ..draw(7, 0x487, 0) }, &sloped(), 8), 0);
        assert_eq!(cpu_corner_depth_bias(&draw(7, 0x487, 0), &sloped(), 0), 0);
    }

    /// The deepest a triangle's plane lies behind its twin's, at the twin's
    /// corners, when one corner of it snapped `step` pixels away (depth in
    /// GXM units, ">=": nearer is greater).
    fn behind_by(corners: [[f32; 3]; 3], step: f32) -> (f32, f32) {
        let plane = |c: [[f32; 3]; 3]| {
            let (d1, d2) = ([0, 1, 2].map(|i| c[1][i] - c[0][i]), [0, 1, 2].map(|i| c[2][i] - c[0][i]));
            let area = d1[0] * d2[1] - d2[0] * d1[1];
            ((d1[2] * d2[1] - d2[2] * d1[1]) / area, (d2[2] * d1[0] - d1[2] * d2[0]) / area)
        };
        let (a, b) = plane(corners);
        let worst = (0..6)
            .map(|way| {
                let mut snapped = corners;
                snapped[way / 2][0] += if way % 2 == 0 { step } else { -step };
                let (sa, sb) = plane(snapped);
                let at = |c: [f32; 3]| snapped[0][2] + sa * (c[0] - snapped[0][0]) + sb * (c[1] - snapped[0][1]);
                corners.iter().map(|&c| c[2] - at(c)).fold(0.0, f32::max)
            })
            .fold(0.0, f32::max);
        (worst, a.abs().max(b.abs()))
    }

    /// A corner on a step of the GPU's sub-pixel grid can snap to the one
    /// step from the CPU and to the next from the GPU. On a steep triangle
    /// that tilts the depth by more than any units allow (the wheel arch of
    /// Kenka Bancho's bus: black for a frame at 1 sub-pixel position in
    /// 150), so the bias takes the triangle's slope along. The way the units
    /// go: toward passing.
    #[test]
    fn a_corner_snapped_one_grid_step_off_still_passes() {
        let steep = [[0.0, 0.0, 0.0], [6.0, 0.0, 38_000.0], [5.0, 44.0, 31_000.0]];
        let (behind, slope) = behind_by(steep, 1.0 / 256.0);
        assert!(behind > 15.0, "{behind}: more than the units field holds");
        let [factor, units] = cpu_corner_bias(&draw(7, 0x487, 0), &sloped(), 8, 1);
        assert!(units as f32 + factor as f32 * slope >= behind, "factor {factor}, units {units}, slope {slope}, behind by {behind}");
        assert_eq!(cpu_corner_bias(&draw(5, 0x487, 0), &sloped(), 8, 1), [-1, -8]);
        // Off, or no bias for the draw: none.
        assert_eq!(cpu_corner_bias(&draw(7, 0x487, 0), &sloped(), 8, 0), [0, 8]);
        assert_eq!(cpu_corner_bias(&draw(7, 0x487 | draw_flags::RAW_VERTICES, 0), &sloped(), 8, 1), [0, 0]);
        assert_eq!(cpu_corner_bias(&draw(6, 0x487, 0), &sloped(), 8, 1), [0, 0]);
    }
}

#[cfg(test)]
pub fn new_boxed_frame() -> Box<Frame> {
    // Frame is ~2.2 MiB; build it on the heap directly.
    let layout = std::alloc::Layout::new::<Frame>();
    // Safe: all fields are plain integers/floats, for which zero is valid.
    unsafe { Box::from_raw(std::alloc::alloc_zeroed(layout) as *mut Frame) }
}

#[cfg(test)]
mod tests {
    /// God of War's title bloom chain (dump tests/dumps/gow_UCES00842/title.bin,
    /// replay REPLAY_LIST_TARGET_READS): its target reads into off-screen
    /// targets filter as the GE does; the add onto the screen, point-sampled
    /// ones, those into 16-bit targets, frame-read stencil states and
    /// textures that aren't our targets don't.
    #[test]
    fn target_reads_filter_as_the_ge_in_god_of_wars_bloom() {
        use super::ge_filter_read;
        use crate::blend::{StencilState, StencilWay};
        let none = StencilWay::None;
        // 85: the screen into bloom target A, ONE ZERO; 87: A into B, blending off;
        // 89: FIX B through the alpha; 90: C added into B, ONE ONE.
        for (flags, blend) in [(0x43f, 0x8000_0001), (0x41d, 0), (0x41f, 0xc005_5041), (0x41f, 0x8000_0011)] {
            let keep = blend != 0xc005_5041; // 89 below
            assert!(ge_filter_read(flags, 0x20, blend, none, keep, true, true), "{flags:x} {blend:x}");
            assert!(!ge_filter_read(flags, 0x20, blend, none, keep, false, true), "not our target: {flags:x}");
        }
        // 89 while the game reads its targets' alpha: the generic frame-read
        // program blends it as the GE (`wide_variant`), with the GPU's filter.
        assert!(!ge_filter_read(0x41f, 0x20, 0xc005_5041, none, true, true, true));
        // 93: B added onto the screen: the GPU's filter (cost).
        assert!(!ge_filter_read(0x41f, 0x20, 0x8000_0011, none, true, true, false));
        // 86: the bright pass, point-sampled, masked alpha test.
        assert!(!ge_filter_read(0x43b, 0x2020_2021, 0x8000_0011, none, true, true, true));
        // 7: into a 16-bit shadow target.
        assert!(!ge_filter_read(0x0200_005d, 0x20, 0x2000_0000, none, true, true, true));
        // A stencil test done by the generic frame-read program.
        let read = StencilWay::FrameRead(StencilState::new(Some((2, 0x10, 0x10)), None));
        assert!(!ge_filter_read(0x41f, 0x24, 0x8000_0011, read, true, true, true));
        // A normal alpha blend into an 8-bit target the game reads: the wide program.
        assert!(!ge_filter_read(0x41f, 0x20, 0x8000_0054, none, true, true, true));
    }

    #[test]
    fn strip_triangles_keep_one_winding() {
        use super::{run_indices, strip_triangle};
        assert_eq!([0, 1, 2, 3].map(strip_triangle), [[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]]);
        let run = [crate::command::primitive::TRIANGLE_STRIP as u16, 5, 10];
        assert_eq!(run_indices(&run).collect::<Vec<_>>(), [10, 11, 12, 12, 11, 13, 12, 13, 14]);
    }

    #[test]
    fn stitched_strips_draw_the_runs_triangles_in_order() {
        use super::{run_indices, stitched_strip, stitched_strip_count};
        let strip = crate::command::primitive::TRIANGLE_STRIP as u16;
        // A strip's triangles as the GPU reads them, joins (repeated corners) left out.
        let triangles = |indices: &[u16]| -> Vec<[u16; 3]> {
            (0..indices.len().saturating_sub(2))
                .map(|i| if i % 2 == 0 { [indices[i], indices[i + 1], indices[i + 2]] } else { [indices[i + 1], indices[i], indices[i + 2]] })
                .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
                .collect()
        };
        let mut seed = 0x2545_F491u32;
        let mut next = move |range: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % range
        };
        for _ in 0..2000 {
            let mut runs = Vec::new();
            for _ in 0..1 + next(12) {
                // Counts 0..=9 (0-2: no triangle), bases anywhere (runs may share vertices).
                runs.extend_from_slice(&[strip, next(10) as u16, next(200) as u16]);
            }
            let list: Vec<u16> = runs.chunks_exact(3).flat_map(run_indices).collect();
            let expected: Vec<[u16; 3]> = list.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            let stitched: Vec<u16> = stitched_strip(&runs).collect();
            assert_eq!(stitched_strip_count(&runs), (!stitched.is_empty()).then_some(stitched.len() as u32), "{runs:?}");
            assert_eq!(triangles(&stitched), expected, "{runs:?}");
            assert_eq!(super::stitched_strip_counts(&runs), (!stitched.is_empty()).then_some((stitched.len() as u32, list.len() as u32)), "{runs:?}");
        }
        // Not only strips, or no triangle: none.
        assert_eq!(stitched_strip_count(&[strip, 4, 0, crate::command::primitive::TRIANGLES as u16, 3, 10]), None);
        assert_eq!(stitched_strip_count(&[strip, 2, 0]), None);
        // Two runs: the second starts at an even position.
        assert_eq!(stitched_strip(&[strip, 3, 0, strip, 3, 10]).collect::<Vec<_>>(), [0, 1, 2, 2, 10, 10, 10, 11, 12]);
        assert_eq!(stitched_strip(&[strip, 4, 0, strip, 3, 10]).collect::<Vec<_>>(), [0, 1, 2, 3, 3, 10, 10, 11, 12]);
    }

    /// The frame end's block writer gives the iterator's indices, for runs of
    /// every length, odd and even joins, runs without a triangle and indices
    /// past 65,535.
    #[test]
    fn a_stitched_strip_written_run_by_run_is_the_iterators() {
        let strip = crate::command::primitive::TRIANGLE_STRIP as u16;
        let mut seed = 9u32;
        let mut next = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 12) % below
        };
        for round in 0..3_000 {
            let longest = if round % 2 == 0 { 7 } else { 90 };
            let runs: Vec<u16> = (0..1 + next(9)).flat_map(|_| [strip, next(longest) as u16, next(65_536) as u16]).collect();
            let Some(count) = stitched_strip_count(&runs) else { continue };
            let wanted: Vec<u8> = stitched_strip(&runs).flat_map(|index| index.to_le_bytes()).collect();
            assert_eq!(wanted.len(), 2 * count as usize);
            let mut written = vec![0xAA; wanted.len()];
            write_stitched_strip(&runs, &mut written);
            assert_eq!(written, wanted, "{runs:?}");
        }
    }

    #[test]
    fn the_longest_edge_counts_triangles_on_the_screen_only() {
        use super::{longest_edge_on_screen, FrameVertex};
        let at = |x: f32, y: f32| FrameVertex { x, y, ..FrameVertex::default() };
        // A small one on screen, a streak reaching in from far away, one off screen.
        let small = [at(100.0, 100.0), at(110.0, 100.0), at(100.0, 104.0)];
        let streak = [at(200.0, 100.0), at(-3000.0, 150.0), at(201.0, 102.0)];
        let off = [at(600.0, 10.0), at(5000.0, 10.0), at(600.0, 20.0)];
        assert_eq!(longest_edge_on_screen(small.into_iter()), (10.0, 1));
        assert_eq!(longest_edge_on_screen(small.into_iter().chain(off)), (10.0, 2));
        assert_eq!(longest_edge_on_screen(small.into_iter().chain(streak).chain(off)), (3201.0, 3));
        let nan = [at(f32::NAN, 0.0), at(1.0, 1.0), at(2.0, 2.0)];
        assert_eq!(longest_edge_on_screen(nan.into_iter()).0, f32::INFINITY);
        assert_eq!(longest_edge_on_screen(core::iter::empty()), (0.0, 0));
    }

    use super::*;

    #[test]
    fn a_faint_additive_pass_adds_nothing_to_a_16_bit_target() {
        // MHF's guild hall (2026-11-17): the hearth glow is drawn as many
        // faint additive passes into a 5551 target. On the PSP each adds a
        // few levels that the cut to 5 bits drops; in an 8-bit target they
        // added up to a grey haze over the room.
        let floor = quantize_like_the_ge(40, 0, 5);
        assert_eq!(floor, 41); // 5 << 3 | 5 >> 2
        let mut psp = floor;
        let mut ours = floor;
        for _ in 0..4 {
            psp = quantize_like_the_ge(psp as i32 + 3, 0, 5);
            ours += 3;
        }
        assert_eq!(psp, 41);
        assert_eq!(ours, 53);
        // A bigger step still gets through.
        assert_eq!(quantize_like_the_ge(41 + 12, 0, 5), 49);
    }

    #[test]
    fn widening_keeps_black_and_white() {
        for bits in [4, 5, 6] {
            assert_eq!(quantize_like_the_ge(255, 0, bits), 255, "{bits} bits");
            assert_eq!(quantize_like_the_ge(0, 0, bits), 0, "{bits} bits");
            assert_eq!(quantize_like_the_ge(300, 7, bits), 255, "{bits} bits, clamped");
            assert_eq!(quantize_like_the_ge(2, -8, bits), 0, "{bits} bits, clamped");
        }
        assert_eq!([quantize_like_the_ge(127, 0, 1), quantize_like_the_ge(128, 0, 1)], [0, 255]);
        // Every widened value cuts back to itself (no drift across passes).
        for bits in [4, 5, 6] {
            for value in 0..256 {
                let once = quantize_like_the_ge(value, 0, bits);
                assert_eq!(quantize_like_the_ge(once as i32, 0, bits), once);
            }
        }
    }

    #[test]
    fn the_fast_cut_is_the_ges_cut() {
        for value in 0..=255u8 {
            assert_eq!(cut_to_5_bits(value) as u32, quantize_like_the_ge(value as i32, 0, 5), "{value}");
        }
    }

    /// Kenka Bancho's yard floor (2026-12-05): palette texel 160 / 158 / 157
    /// at alpha 254 over its sky 127 / 191 / 255, normal blend, stencil ZERO.
    /// The PSP (Sony's picture of the frame) shows 159 / 158 / 157: the GE's
    /// truncated terms; GXM's blending, rounded once, gives 160 / 158 / 157.
    /// Such draws go to the generic program (`wide_stencil_write`).
    #[test]
    fn blends_writing_a_stencil_value_blend_as_the_ge() {
        use crate::blend::{StencilState, BLEND_ENABLED, BLEND_WRITES_ALPHA};
        let ge = |s: u32, d: u32, a: u32| ge_blend_term(s, a) + ge_blend_term(d, 255 - a);
        let gxm = |s: u32, d: u32, a: u32| ((s * a + d * (255 - a)) as f32 / 255.0 + 0.5) as u32;
        let (texel, sky) = ([160, 158, 157], [127, 191, 255]);
        let psp = [159, 158, 157];
        assert_eq!([0, 1, 2].map(|i| ge(texel[i], sky[i], 254)), psp);
        assert_eq!([0, 1, 2].map(|i| gxm(texel[i], sky[i], 254)), [160, 158, 157], "GXM: one level of red too bright");

        let normal = BLEND_ENABLED | BLEND_WRITES_ALPHA | 4 | 5 << 4;
        let add = BLEND_ENABLED | BLEND_WRITES_ALPHA | 4 | 1 << 4;
        let textured = draw_flags::TEXTURED | draw_flags::FOG;
        let zero = Some(StencilState::new(None, Some(0)));
        assert_eq!(wide_variant(textured, normal, true), None, "writes the alpha: left to GXM by wide_variant");
        assert!(wide_stencil_write(textured, normal, zero));
        assert!(wide_stencil_write(textured, add, Some(StencilState::new(None, Some(0x10)))));
        assert!(!wide_stencil_write(textured, normal, None), "no state: GXM's alpha as blended");
        assert!(!wide_stencil_write(textured, normal, Some(StencilState::new(Some((2, 0x10, 0xFF)), Some(0)))), "a test: stencil_way's FrameRead");
        assert!(!wide_stencil_write(textured, normal, Some(StencilState::new(Some((2, 0x10, 0xFF)), None))));
        assert!(!wide_stencil_write(textured | draw_flags::DITHER, normal, zero), "dithered: GXM");
        assert!(!wide_stencil_write(textured, BLEND_ENABLED | BLEND_WRITES_ALPHA | 2 | 3 << 4, zero), "other factors: GXM");
        WIDE_STENCIL_WRITE.store(false, core::sync::atomic::Ordering::Relaxed);
        let off = wide_stencil_write(textured, normal, zero);
        WIDE_STENCIL_WRITE.store(true, core::sync::atomic::Ordering::Relaxed);
        assert!(!off, "widestencil 0: GXM as before");

        // Their fast programs: the way of the blend, the alpha not kept
        // (the stencil value is written), one program with fog per way.
        let fast = |way| Some(ReadVariant::Fast { way, keep_alpha: false, dither: false, green6: false, fogless: false, wide: true, stencil_test: false });
        assert_eq!(wide_stencil_variant(textured, normal), fast(ReadWay::Normal));
        assert_eq!(wide_stencil_variant(textured, add), fast(ReadWay::Add));
        assert_eq!(wide_stencil_variant(draw_flags::TEXTURED, normal), fast(ReadWay::Normal), "no fog: the same program");
        assert_eq!(wide_stencil_variant(textured, BLEND_ENABLED | BLEND_WRITES_ALPHA | 2 | 3 << 4), None);
    }

    #[test]
    fn only_programs_with_a_twin_without_fog_get_one() {
        let fast = |way, keep_alpha, dither, green6, fogless, wide| ReadVariant::Fast { way, keep_alpha, dither, green6, fogless, wide, stencil_test: false };
        // 8-bit targets: normal and add, alpha kept or the stencil written.
        for way in [ReadWay::Normal, ReadWay::Add] {
            for keep in [true, false] {
                assert_eq!(fast(way, keep, false, false, false, true).fogless_twin(), Some(fast(way, keep, false, false, true, true)));
            }
        }
        assert_eq!(fast(ReadWay::FixB, true, false, false, false, true).fogless_twin(), None);
        // 565: every textured way with programs.
        assert_eq!(fast(ReadWay::Off, false, true, true, false, false).fogless_twin(), Some(fast(ReadWay::Off, false, true, true, true, false)));
        assert_eq!(fast(ReadWay::Subtract, false, false, true, false, false).fogless_twin(), None);
        // 5551, the generic one, already fogless: none.
        assert_eq!(fast(ReadWay::Normal, true, false, false, false, false).fogless_twin(), None);
        assert_eq!(ReadVariant::Generic.fogless_twin(), None);
        assert_eq!(fast(ReadWay::Normal, false, false, false, true, true).fogless_twin(), None);
    }

    #[test]
    fn stencil_tests_without_a_write_take_the_tested_twin() {
        use crate::blend::{StencilState, BLEND_ENABLED, BLEND_WRITES_ALPHA};
        let normal = BLEND_ENABLED | 4 | 5 << 4;
        let add = BLEND_ENABLED | 4 | 1 << 4;
        let fogged = draw_flags::TEXTURED | draw_flags::FOG;
        let tested = Some(StencilState::new(Some((3, 0x10, 0xFF)), None)); // not equal 0x10
        let twin = |fogless| Some(ReadVariant::Fast { way: ReadWay::Normal, keep_alpha: true, dither: false, green6: false, fogless, wide: true, stencil_test: true });
        assert_eq!(wide_stencil_test_variant(fogged, normal, tested), twin(false));
        assert_eq!(wide_stencil_test_variant(draw_flags::TEXTURED, normal, tested), twin(true));
        // Its fog-free twin keeps the test.
        assert_eq!(twin(false).unwrap().fogless_twin(), twin(true));
        // Not: no test, a value written too, untextured, the add way (no
        // program), an alpha the game reads written, 16-bit targets.
        assert_eq!(wide_stencil_test_variant(fogged, normal, None), None);
        assert_eq!(wide_stencil_test_variant(fogged, normal, Some(StencilState::new(None, Some(0x20)))), None);
        assert_eq!(wide_stencil_test_variant(fogged, normal, Some(StencilState::new(Some((3, 0x10, 0xFF)), Some(0x20)))), None);
        assert_eq!(wide_stencil_test_variant(draw_flags::FOG, normal, tested), None);
        assert_eq!(wide_stencil_test_variant(fogged, add, tested), None);
        assert_eq!(wide_stencil_test_variant(fogged, normal | BLEND_WRITES_ALPHA, tested), None);
        assert_eq!(wide_stencil_test_variant(fogged | 2 << draw_flags::TARGET_FORMAT_SHIFT, normal, tested), None);
    }

    #[test]
    fn stencil_tests_with_a_write_take_the_marking_program() {
        use crate::blend::{StencilState, BLEND_ENABLED, BLEND_WRITES_ALPHA};
        // God of War's sprites (the fight dump's draws 857 and 867..878).
        let normal = BLEND_ENABLED | BLEND_WRITES_ALPHA | 4 | 5 << 4;
        let add = BLEND_ENABLED | BLEND_WRITES_ALPHA | 4 | 1 << 4;
        let fogged = draw_flags::TEXTURED | draw_flags::FOG;
        let marks = Some(StencilState::new(Some((6, 0x10, 0xFF)), Some(0x10)));
        let mark = |way, fogless| Some(ReadVariant::Fast { way, keep_alpha: false, dither: false, green6: false, fogless, wide: true, stencil_test: true });
        assert_eq!(wide_stencil_mark_variant(fogged, normal, marks), mark(ReadWay::Normal, false));
        assert_eq!(wide_stencil_mark_variant(draw_flags::TEXTURED, normal, marks), mark(ReadWay::Normal, false), "one program, with fog");
        assert_eq!(wide_stencil_mark_variant(draw_flags::TEXTURED, add, marks), mark(ReadWay::Add, true));
        assert_eq!(wide_stencil_mark_variant(fogged, add, marks), None, "no program: the generic one");
        assert_eq!(wide_stencil_mark_variant(draw_flags::FOG, normal, marks), None);
        assert_eq!(wide_stencil_mark_variant(fogged, normal, Some(StencilState::new(Some((6, 0x10, 0xFF)), None))), None);
        assert_eq!(wide_stencil_mark_variant(fogged, normal, Some(StencilState::new(None, Some(0x10)))), None);
        assert_eq!(wide_stencil_mark_variant(fogged | draw_flags::DITHER, normal, marks), None);
        assert_eq!(wide_stencil_mark_variant(fogged, BLEND_ENABLED | BLEND_WRITES_ALPHA | 2 | 3 << 4, marks), None);
    }

    #[test]
    fn eight_bit_targets_blend_as_the_ge_by_mode() {
        use crate::blend::{BLEND_ENABLED, BLEND_FIX_B_ALPHA, BLEND_WRITES_ALPHA};
        let normal = BLEND_ENABLED | 4 | 5 << 4;
        let add = BLEND_ENABLED | 4 | 1 << 4;
        let fogged = draw_flags::TEXTURED | draw_flags::FOG;
        let wide = |way, fogless| Some(ReadVariant::Fast { way, keep_alpha: true, dither: false, green6: false, fogless, wide: true, stencil_test: false });
        // Read and blended as the GE does; the alpha kept (read or not).
        assert_eq!(wide_variant(fogged, normal, true), wide(ReadWay::Normal, false));
        assert_eq!(wide_variant(fogged, add, true), wide(ReadWay::Add, false));
        assert_eq!(wide_variant(draw_flags::TEXTURED, normal, false), wide(ReadWay::Normal, true));
        assert_eq!(wide_variant(draw_flags::TEXTURED, normal | BLEND_WRITES_ALPHA, false), wide(ReadWay::Normal, true), "nobody reads it");
        assert_eq!(wide_variant(0, add, false), wide(ReadWay::Add, false), "untextured: never fogless");
        // FIX B (God of War's bloom downsampling, d x 0x55): source one,
        // destination FIX B: the FIX B program (GXM rounded d x FIX B);
        // other source factors the generic program, which blends any
        // factors as the GE.
        let fix_b = BLEND_ENABLED | BLEND_FIX_B_ALPHA | 1 | 4 << 4 | 0x55 << crate::blend::BLEND_FIX_B_SHIFT;
        let fix_way = Some(ReadVariant::Fast { way: ReadWay::FixB, keep_alpha: true, dither: false, green6: false, fogless: false, wide: true, stencil_test: false });
        assert_eq!(wide_variant(fogged, fix_b, true), fix_way);
        assert_eq!(wide_variant(draw_flags::TEXTURED, fix_b, false), fix_way, "fog or not: one program");
        let fix_b_dest_color = BLEND_ENABLED | BLEND_FIX_B_ALPHA | 6 | 4 << 4 | 0x55 << crate::blend::BLEND_FIX_B_SHIFT;
        assert_eq!(wide_variant(fogged, fix_b_dest_color, true), Some(ReadVariant::Generic));
        assert_eq!(wide_variant(0, fix_b, true), None, "untextured: no uBlendFix there");
        assert_eq!(wide_variant(fogged | draw_flags::DITHER, fix_b, true), None);
        assert_eq!(wide_variant(fogged | 2 << draw_flags::TARGET_FORMAT_SHIFT, fix_b, true), None);
        assert_eq!(wide_variant(fogged, fix_b | BLEND_WRITES_ALPHA, true), None);
        // Not: blending off, other factors, dithered, 16-bit targets,
        // an alpha written that the game reads (its stencil).
        assert_eq!(wide_variant(fogged, 4 | 5 << 4, true), None);
        assert_eq!(wide_variant(fogged, BLEND_ENABLED | 1 | 1 << 4, true), None);
        assert_eq!(wide_variant(fogged | draw_flags::DITHER, normal, true), None);
        assert_eq!(wide_variant(fogged | draw_flags::TARGET_5551 << draw_flags::TARGET_FORMAT_SHIFT, normal, true), None);
        assert_eq!(wide_variant(fogged, normal | BLEND_WRITES_ALPHA, true), None);
    }

    /// GXM's blending (each blend rounded once, c f / 255 to the nearest)
    /// against the GE's two truncated terms, over all source colours,
    /// alphas and targets: ~0.5 levels brighter on average, which the
    /// `wide_variant` programs take away.
    #[test]
    fn gxm_normal_blends_are_half_a_level_brighter_than_the_ges() {
        let (mut bias, mut total) = (0i64, 0i64);
        for s in (0..=255u32).step_by(3) {
            for a in 0..=255u32 {
                for d in (0..=255u32).step_by(5) {
                    let ge = (ge_blend_term(s, a) + ge_blend_term(d, 255 - a)).min(255) as i64;
                    let gxm = ((s * a + d * (255 - a) + 127) / 255).min(255) as i64;
                    assert!((gxm - ge).abs() <= 2, "{s} {a} {d}");
                    bias += gxm - ge;
                    total += 1;
                }
            }
        }
        assert!((40..60).contains(&(bias * 100 / total)), "{bias} of {total}");
    }

    #[test]
    fn draws_into_5551_get_fast_programs_for_common_blends() {
        use crate::blend::{BLEND_ALPHA_ONLY, BLEND_ENABLED, BLEND_FIX_B_ALPHA, BLEND_WRITES_ALPHA};
        let target = |format: u32| format << draw_flags::TARGET_FORMAT_SHIFT;
        let normal = BLEND_ENABLED | 4 | 5 << 4;
        let add = BLEND_ENABLED | 4 | 1 << 4;
        let fast = |way, keep_alpha| ReadVariant::Fast { way, keep_alpha, dither: false, green6: false, fogless: false, wide: false, stencil_test: false };
        let dithered = |way, keep_alpha| ReadVariant::Fast { way, keep_alpha, dither: true, green6: false, fogless: false, wide: false, stencil_test: false };
        let f5551 = target(draw_flags::TARGET_5551);
        // Nobody reads the alpha: every draw writes it.
        assert_eq!(read_variant(f5551, normal, false, true), fast(ReadWay::Normal, false));
        assert_eq!(read_variant(f5551, add, false, true), fast(ReadWay::Add, false));
        assert_eq!(read_variant(f5551, 0, false, true), fast(ReadWay::Off, false));
        // Normal alpha blends without the frame read: GXM over the cut source.
        assert_eq!(read_variant(f5551, normal, false, false), fast(ReadWay::Precut, false));
        assert_eq!(read_variant(f5551, add, false, false), fast(ReadWay::Add, false));
        // The alpha is read: kept by draws that don't write it...
        assert_eq!(read_variant(f5551, normal, true, true), fast(ReadWay::Normal, true));
        assert_eq!(read_variant(f5551, 0, true, true), fast(ReadWay::Off, true));
        // ...and cut to one bit by the generic program where they do.
        assert_eq!(read_variant(f5551, normal | BLEND_WRITES_ALPHA, true, true), ReadVariant::Generic);
        // Dithered: the fast ones with the dither; normal blends read the
        // frame even without `exact_normal` (the dither follows the blend).
        let f5551_dither = f5551 | draw_flags::DITHER;
        assert_eq!(read_variant(f5551_dither, normal, false, true), dithered(ReadWay::Normal, false));
        assert_eq!(read_variant(f5551_dither, normal, false, false), dithered(ReadWay::Normal, false));
        assert_eq!(read_variant(f5551_dither, add, true, true), dithered(ReadWay::Add, true));
        assert_eq!(read_variant(f5551_dither, 0, false, true), dithered(ReadWay::Off, false));
        // Stencil-only clears, other factors and equations, BLEND_FIX and
        // other formats: generic.
        assert_eq!(read_variant(f5551, BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(f5551, BLEND_ENABLED | 1 | 1 << 4, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(f5551, normal | 1 << 8, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(f5551, normal | BLEND_FIX_B_ALPHA, false, true), ReadVariant::Generic);
        // Without blending the FIX bit means nothing.
        assert_eq!(read_variant(f5551, BLEND_FIX_B_ALPHA, false, true), fast(ReadWay::Off, false));
        assert_eq!(read_variant(target(draw_flags::TARGET_4444), normal, false, true), ReadVariant::Generic);
        // Zero, one stays generic on 5551.
        assert_eq!(read_variant(f5551, BLEND_ENABLED | 1 << 4, false, true), ReadVariant::Generic);
    }

    #[test]
    fn draws_into_565_get_fast_programs_with_green_cut_to_6_bits() {
        use crate::blend::BLEND_ENABLED;
        let f565 = draw_flags::TARGET_565 << draw_flags::TARGET_FORMAT_SHIFT;
        let normal = BLEND_ENABLED | 4 | 5 << 4;
        let add = BLEND_ENABLED | 4 | 1 << 4;
        let zero_one = BLEND_ENABLED | 1 << 4;
        let fast = |way, dither| ReadVariant::Fast { way, keep_alpha: false, dither, green6: true, fogless: false, wide: false, stencil_test: false };
        let fogless = |way, dither| ReadVariant::Fast { way, keep_alpha: false, dither, green6: true, fogless: true, wide: false, stencil_test: false };
        // NFS UR's title: dithered normal (logo, cars), add (trail buffer),
        // zero/one (untextured).
        let dithered = f565 | draw_flags::DITHER;
        // Textured without fog: the fog-free programs; with fog: the full ones.
        assert_eq!(read_variant(dithered | draw_flags::TEXTURED, normal, false, true), fogless(ReadWay::Normal, true));
        assert_eq!(read_variant(dithered | draw_flags::TEXTURED, add, false, true), fogless(ReadWay::Add, true));
        assert_eq!(read_variant(dithered | draw_flags::TEXTURED | draw_flags::FOG, normal, false, true), fast(ReadWay::Normal, true));
        assert_eq!(read_variant(dithered, zero_one, false, true), fast(ReadWay::Invisible, true));
        assert_eq!(read_variant(f565, 0, false, true), fast(ReadWay::Off, false));
        assert_eq!(read_variant(f565, normal, false, false), fast(ReadWay::Precut, false));
        // Textured zero/one: no textured invisible program.
        assert_eq!(read_variant(f565 | draw_flags::TEXTURED, zero_one, false, true), ReadVariant::Generic);
        // Keeping the alpha: generic (565 has none to keep).
        assert_eq!(read_variant(f565, normal, true, true), ReadVariant::Generic);
        // Writing it while a game reads its targets' alpha: the fast ones,
        // which write the blended alpha as the generic one does into 565
        // (no alpha bits: no cut). Kenka Bancho's fight afterimage, its
        // 256x256 trail sprite (2026-12-08): 13.7 ms of GPU less a frame.
        let writes = normal | crate::blend::BLEND_WRITES_ALPHA;
        assert_eq!(read_variant(f565 | draw_flags::TEXTURED, writes, true, true), fogless(ReadWay::Normal, false));
        assert_eq!(read_variant(f565, writes, true, true), fast(ReadWay::Normal, false));
        let f5551 = draw_flags::TARGET_5551 << draw_flags::TARGET_FORMAT_SHIFT;
        assert_eq!(read_variant(f5551, writes, true, true), ReadVariant::Generic, "5551's alpha bit is read");
        // NFS UR's trail fade: one, one, reverse subtract, alpha written,
        // untextured and undithered only.
        let fade = BLEND_ENABLED | crate::blend::BLEND_WRITES_ALPHA | 1 | 1 << 4 | 2 << 8;
        assert_eq!(fade, 0xA000_0211);
        assert_eq!(read_variant(f565 | draw_flags::BLEND, fade, false, true), fast(ReadWay::Subtract, false));
        // One, one, add: textured, undithered, without fog only.
        let one = BLEND_ENABLED | 1 | 1 << 4;
        let sky = f565 | draw_flags::TEXTURED;
        assert_eq!(read_variant(sky, one, false, true), fogless(ReadWay::One, false));
        assert_eq!(read_variant(sky | draw_flags::FOG, one, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(sky | draw_flags::DITHER, one, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(sky & !draw_flags::TEXTURED, one, false, true), ReadVariant::Generic);
        // The larger of both (packed one, one), as one, one, add.
        let larger = BLEND_ENABLED | 1 | 1 << 4 | 4 << 8;
        assert_eq!(read_variant(sky, larger | crate::blend::BLEND_WRITES_ALPHA, false, true), fogless(ReadWay::Max, false));
        assert_eq!(read_variant(sky | draw_flags::FOG, larger, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(sky | draw_flags::DITHER, larger, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(sky & !draw_flags::TEXTURED, larger, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(sky, BLEND_ENABLED | 1 | 1 << 4 | 3 << 8, false, true), ReadVariant::Generic, "the smaller has no program");
        for c in 0..256 {
            assert_eq!(ge_blend_term(c, 255), c);
        }
        // A separate specular colour: the one fast program that adds it.
        assert_eq!(fogless(ReadWay::Normal, false).with_specular(), fogless(ReadWay::NormalSpecular, false));
        assert_eq!(crate::opaque_source::for_opaque_source(fogless(ReadWay::NormalSpecular, false)), fogless(ReadWay::OffSpecular, false));
        for without in [fogless(ReadWay::Normal, true), fogless(ReadWay::Add, false), fogless(ReadWay::Off, false), fast(ReadWay::Normal, false)] {
            assert_eq!(without.with_specular(), ReadVariant::Generic);
        }
        assert_eq!(read_variant(dithered, fade, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(f565 | draw_flags::TEXTURED, fade, false, true), ReadVariant::Generic);
        assert_eq!(read_variant(draw_flags::TARGET_5551 << draw_flags::TARGET_FORMAT_SHIFT, fade, false, true), ReadVariant::Generic);
        // Plain subtract (source minus target): generic.
        assert_eq!(read_variant(f565, BLEND_ENABLED | 1 | 1 << 4 | 1 << 8, false, true), ReadVariant::Generic);
    }

    /// ReadWay::Subtract: the GE's one, one, reverse subtract (terms with
    /// factor 255, then the difference clamped) is max(d - s, 0), cut as
    /// the 565 programs cut.
    #[test]
    fn a_reverse_subtract_of_one_one_is_the_difference() {
        for target in 0..=255 {
            for color in 0..=255 {
                let ge = (ge_blend_term(target, 255) as i32 - ge_blend_term(color, 255) as i32).clamp(0, 255);
                assert_eq!(ge, (target as i32 - color as i32).max(0), "colour {color}, target {target}");
            }
        }
    }

    /// nativeres_sprite_add565test_f.cg's arithmetic against the GE's, for every
    /// vertex colour, texel, alpha and target value.
    #[test]
    fn sprites_are_added_as_the_ge_adds_them() {
        let floor = |x: f32| x.floor();
        // (p + 1) t >> 8, the texel an ulp or two off its place.
        for p in 0..256u32 {
            let factor = p as f32 * (255.0 / 256.0) + 255.0 / 256.0;
            for t in 0..256u32 {
                for off in [0, 1, 2, u32::MAX, u32::MAX - 1] {
                    let texel = f32::from_bits((t as f32 / 255.0).to_bits().wrapping_add(if t == 0 { 0 } else { off }));
                    assert_eq!(floor(factor * texel + 1.0 / 512.0) as u32, ((p + 1) * t) >> 8, "{p} {t}");
                }
            }
        }
        // Blended and cut to 5 and 6 bits.
        for a in 0..256u32 {
            let k = [a as f32 / 256.0 + 1.0 / 512.0, a as f32 / 512.0 + 1.0 / 1024.0];
            for c in 0..256u32 {
                let term = ge_blend_term(c, a);
                for d in 0..256u32 {
                    let sum = c as f32 * k[0] + (d as f32 + k[1]);
                    let wanted = (term + d).min(255) as i32;
                    for (step, scale, less, bits) in [(0.125, 8.25, 0.375, 5), (0.25, 4.0625, 0.46875, 6)] {
                        let widened = floor(sum * step) * scale - less;
                        let byte = widened.clamp(0.0, 255.0).round_ties_even() as u32;
                        assert_eq!(byte, quantize_like_the_ge(wanted, 0, bits), "{c} {a} {d} {bits}");
                    }
                }
            }
        }
    }

    /// nativeres_sprite_add565test_f.cg's alpha, the filter's loss taken off in
    /// the constant before its floor, for every vertex and texel alpha: one
    /// level below the texture function's, 0 stays 0 (|x| there), and the test
    /// before the floor keeps what the whole alpha would pass.
    #[test]
    fn a_sprites_alpha_is_the_texture_functions_less_the_filters_loss() {
        for p in 0..256u32 {
            let factor = p as f32 * (255.0 / 256.0) + 255.0 / 256.0;
            for t in 0..256u32 {
                for off in [0, 1, 2, u32::MAX, u32::MAX - 1] {
                    let texel = f32::from_bits((t as f32 / 255.0).to_bits().wrapping_add(if t == 0 { 0 } else { off }));
                    let x = factor * texel + (1.0 / 512.0 - SPRITE_FILTER_LOSS as f32);
                    let wanted = (((p + 1) * t) >> 8).saturating_sub(SPRITE_FILTER_LOSS);
                    assert_eq!(x.abs().floor() as u32, wanted, "{p} {t}");
                    for lo in 1..=255u32 {
                        assert_eq!(x < lo as f32, wanted < lo, "{p} {t} test {lo}");
                    }
                }
            }
        }
    }

    /// The loss against the GE's filter itself: over a set of soft edges (two
    /// rows of two texels up to 64 levels apart, every 1/16 position between
    /// them) the GE is on the average 0.6 to 1.1 levels below the texture
    /// unit's rounded mix, a whole level when rounded.
    #[test]
    fn the_ges_filter_is_about_a_level_below_the_texture_units() {
        let (mut sum, mut count) = (0.0f64, 0.0f64);
        for base in [16u32, 90, 180] {
            for (b, c, d) in [(7, 13, 29), (21, 3, 40), (1, 2, 3), (64, 33, 50), (11, 0, 11), (5, 60, 17)] {
                let texels = [base, base + b, base + c, base + d];
                for fx in 1..16u32 {
                    for fy in 1..16u32 {
                        let lerp = |a: u32, b: u32, f: u32| (a * (16 - f) + b * f) >> 4;
                        let ge = lerp(lerp(texels[0], texels[1], fx), lerp(texels[2], texels[3], fx), fy);
                        let [a, b, c, d] = texels.map(f64::from);
                        let (x, y) = (fx as f64 / 16.0, fy as f64 / 16.0);
                        let exact = (a * (1.0 - x) + b * x) * (1.0 - y) + (c * (1.0 - x) + d * x) * y;
                        sum += (exact + 0.5).floor() - ge as f64;
                        count += 1.0;
                    }
                }
            }
        }
        let loss = sum / count;
        assert!((0.6..1.1).contains(&loss), "{loss}");
        assert_eq!(loss.round() as u32, SPRITE_FILTER_LOSS);
    }

    #[test]
    fn the_sprite_program_is_for_raw_sprites_without_colour_doubling() {
        let f565 = draw_flags::TEXTURED | draw_flags::BLEND | draw_flags::TARGET_565 << draw_flags::TARGET_FORMAT_SHIFT;
        let add = crate::blend::BLEND_ENABLED | crate::blend::BLEND_WRITES_ALPHA | 0x14;
        let variant = read_variant(f565, add, false, true);
        let raw = f565 | draw_flags::RAW_VERTICES | draw_flags::RAW_SPRITES | draw_flags::LINEAR_FILTER;
        assert_eq!(sprite_program(raw, variant), variant.for_sprites());
        for flags in [f565, f565 | draw_flags::RAW_VERTICES, raw | draw_flags::DOUBLE_COLOR, raw & !draw_flags::LINEAR_FILTER] {
            assert_eq!(sprite_program(flags, variant), None);
        }
    }

    #[test]
    fn only_the_fogless_undithered_565_add_has_a_sprite_program() {
        let f565 = draw_flags::TEXTURED | draw_flags::BLEND | draw_flags::TARGET_565 << draw_flags::TARGET_FORMAT_SHIFT;
        let add = crate::blend::BLEND_ENABLED | crate::blend::BLEND_WRITES_ALPHA | 0x14;
        let sprites = read_variant(f565, add, false, true).for_sprites();
        assert!(matches!(sprites, Some(ReadVariant::Fast { way: ReadWay::SpriteAdd, green6: true, fogless: true, dither: false, .. })));
        for (flags, blend) in [(f565 | draw_flags::FOG, add), (f565 | draw_flags::DITHER, add), (f565, add ^ 0x40)] {
            assert_eq!(read_variant(flags, blend, false, true).for_sprites(), None);
        }
        let f5551 = f565 & !draw_flags::TARGET_FORMAT_MASK | draw_flags::TARGET_5551 << draw_flags::TARGET_FORMAT_SHIFT;
        assert_eq!(read_variant(f5551, add, false, true).for_sprites(), None);
    }

    /// The 565 programs' green cut: 6 bits widened = v & 0xFC | v >> 6, and
    /// the "off" programs' float form of it (nativeres_textured_read_f.cg:
    /// h = floor(v / 4), h x 4.0625 - 0.46875 rounded by the cast).
    #[test]
    fn the_fast_6_bit_cut_is_the_ges_cut() {
        for value in 0..=255u32 {
            let bits = (value & 0xFC) | (value >> 6);
            assert_eq!(bits, quantize_like_the_ge(value as i32, 0, 6), "{value}");
            let h = (value / 4) as f32;
            let float = h * 4.0625 - 0.46875;
            assert!((float - bits as f32).abs() < 0.47, "{value}: {float}");
        }
    }

    /// The 565 programs without fog (nativeres_textured_read_f.cg, ONE_CUT)
    /// in their own arithmetic, for every input: the relative bias in place
    /// of an added one, the cut's floor joined with the one before it, the
    /// offsets of the widening and of the blend's 2c + 1 taken into the
    /// floors before them, the target as a share of 1 (the add also in
    /// nativeres_sprite_add565test_f.cg).
    /// `to_byte`: the conversion at the end (nearest, ties to even, saturating).
    mod one_cut {
        use super::*;

        const BIAS: f32 = 1.0 + 1.0 / 524288.0;
        /// (bits, the cut's step, the widening's factor).
        const CHANNELS: [(u32, f32, f32); 2] = [(5, 0.125, 8.25), (6, 0.25, 4.0625)];
        /// What the target's share may be off.
        const ULPS: [f32; 3] = [1.0 - 2.0e-7, 1.0, 1.0 + 2.0e-7];

        fn floor(value: f32) -> f32 {
            value.floor()
        }

        /// The conversion to a byte, which takes a share of 1.
        fn to_byte(value: f32) -> u32 {
            (value * 255.0).round_ties_even().clamp(0.0, 255.0) as u32
        }

        /// The program's end: |offset - floor(|y|)| x factor.
        fn widened(y: f32, widen: f32) -> u32 {
            to_byte((0.46875 / widen - floor(y.abs())).abs() * (widen / 255.0))
        }

        fn cut(value: i32, bits: u32) -> u32 {
            quantize_like_the_ge(value, 0, bits)
        }

        /// -(c + 1/2) of a whole colour c, as the programs hold it.
        fn half_below(x: f32) -> f32 {
            -0.5 - floor(x.abs())
        }

        #[test]
        fn the_modulated_colour_is_cut_once() {
            for scale in [1u32, 2] {
                for (bits, step, widen) in CHANNELS {
                    for color in 0..=255u32 {
                        for texel in 0..=255u32 {
                            let shaded = (((color + 1) * texel * scale) >> 8).min(255);
                            // The texel and the per-draw factor a few ulp off either way.
                            for error in [1.0 - 3.0e-7f32, 1.0, 1.0 + 3.0e-7] {
                                let share = texel as f32 / 255.0 * error;
                                let q = -((color + 1) as f32);
                                let x = q * share * (scale as f32 * step * (255.0 / 256.0) * BIAS);
                                assert_eq!(widened(x, widen), cut(shaded as i32, bits), "{color} x {texel} x {scale}, {bits} bits");
                                // Whole, for the blends.
                                let x = q * share * (scale as f32 * (255.0 / 256.0) * BIAS);
                                assert_eq!((-half_below(x)).min(255.5), shaded as f32 + 0.5);
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn the_alpha_and_its_test_are_the_whole_ones() {
            for color in 0..=255u32 {
                for texel in 0..=255u32 {
                    let alpha = ((color + 1) * texel) >> 8;
                    let x = -((color + 1) as f32) * (texel as f32 / 255.0) * (255.0 / 256.0 * BIAS);
                    assert_eq!(widened(x, 1.0), alpha);
                    // "alpha < lo" before the floor and after it; uAlphaTest.x = lo - 0.5.
                    for lo in [alpha, alpha + 1] {
                        let limit = lo as f32 - 0.5;
                        assert_eq!(x.abs() < limit + 0.5, alpha < lo, "{color} x {texel}, {lo}");
                        assert_eq!(half_below(x) > -limit - 0.5, alpha < lo, "{color} x {texel}, {lo}");
                    }
                }
            }
        }

        #[test]
        fn blends_are_cut_as_the_ges() {
            for (bits, step, widen) in CHANNELS {
                for target in 0..=255u32 {
                    for error in ULPS {
                        let d = target as f32 / 255.0 * error;
                        for color in 0..=255u32 {
                            // One, one, add: the colour with its fraction (the last one is the hardest).
                            for fraction in [0.0, 255.0 / 256.0] {
                                let x = (color as f32 + fraction) * step * BIAS;
                                assert_eq!(widened(d * (255.0 * step * BIAS) + x, widen), cut((target + color).min(255) as i32, bits), "{target} + {color}");
                                // The larger of both, and its alpha, which isn't cut.
                                assert_eq!(widened((d * (255.0 * step * BIAS)).max(x), widen), cut(target.max(color) as i32, bits), "max {target} {color}");
                                let whole = (color as f32 + fraction) * BIAS;
                                assert_eq!(widened((d * (255.0 * BIAS)).max(whole), 1.0), target.max(color), "max alpha {target} {color}");
                            }
                            let c = color as f32 + 0.5;
                            for alpha in 0..=255u32 {
                                let a = -(alpha as f32) - 0.5;
                                let [x, y, z, w] = [a * (1.0 / 256.0), a * (255.0 / 256.0) + 255.0, a * (1.0 / 512.0) - 0.5, a * (1.0 / 1048576.0)];
                                let value = (d * y + z) - floor(c * x + w);
                                let wanted = (ge_blend_term(color, alpha) + ge_blend_term(target, 255 - alpha)) as i32;
                                assert_eq!(widened(value * step, widen), cut(wanted, bits), "normal {color} {alpha} {target}");

                                let y = c * -a * (step * (1.0 / 256.0)) + d * (255.0 * step * BIAS);
                                let wanted = (ge_blend_term(color, alpha) + target).min(255) as i32;
                                assert_eq!(widened(y, widen), cut(wanted, bits), "add {color} {alpha} {target}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The 5551 programs (nativeres_textured_read_f.cg, ONE_CUT without
    /// READ_565) in their own arithmetic, for every input: as `one_cut`, with
    /// the fog worked out from "fog colour - colour" (one floor gives it) and
    /// the dither added before the cut's floor.
    mod one_cut_5551 {
        use super::*;

        const BIAS: f32 = 1.0 + 1.0 / 524288.0;
        /// What the target's and the texel's shares may be off.
        const ULPS: [f32; 3] = [1.0 - 2.0e-7, 1.0, 1.0 + 2.0e-7];
        /// How far from a whole number every blended value stays, at least.
        const MARGIN: f32 = 1.0 / 4096.0;

        /// The conversion to a byte, which takes a share of 1 (nearest, ties to even, saturating).
        fn to_byte(value: f32) -> u32 {
            (value * 255.0).round_ties_even().clamp(0.0, 255.0) as u32
        }

        /// The programs' end: y in steps of the cut.
        fn widened(y: f32) -> u32 {
            to_byte((0.46875 / 8.25 - y.abs().floor()).abs() * (8.25 / 255.0))
        }

        /// The same with the dither texture's value (its byte is the dither + 8).
        fn dithered(y: f32, dither: i32, error: f32) -> u32 {
            let sample = (dither + 8) as f32 / 255.0 * error;
            widened((y + (sample * (255.0 / 8.0) - 1.0)).max(0.0))
        }

        /// `value` is the whole number `wanted` and a fraction well inside 0..1.
        fn lies_in(value: f32, wanted: u32) -> bool {
            value > wanted as f32 + MARGIN && value < wanted as f32 + 1.0 - MARGIN
        }

        /// The GE's fog on a colour 0..255.
        fn fogged(color: u32, fog: u32, factor: u32) -> u32 {
            (color * factor + fog * (255 - factor) + 255) >> 8
        }

        #[test]
        fn the_fog_is_cut_once() {
            for fog in 0..=255u32 {
                for factor in 0..=255u32 {
                    // Doubled colours reach 510 and are clamped first.
                    for color in (0..=256u32).chain([510]) {
                        let wanted = fogged(color.min(255), fog, factor);
                        let below = (fog as f32 - color as f32).max(fog as f32 - 255.0);
                        let y = below * (-(factor as f32) / 2048.0) + (fog as f32 * 255.0 + 255.0) / 2048.0;
                        assert_eq!(widened(y), quantize_like_the_ge(wanted as i32, 0, 5), "{color} fog {fog} x {factor}");
                        // Whole, for the blends: -(c + 1/2).
                        let y = below * (-(factor as f32) / 256.0) + (fog as f32 * 255.0 + 255.0) / 256.0;
                        assert_eq!((-0.5 - y.abs().floor()).abs(), wanted as f32 + 0.5);
                        // Opaque and dithered: a multiple of 1/256 (+ 1/512), so each dither is checked by its own.
                        if factor % 5 == 0 && fog % 3 == 0 {
                            for dither in -8..=7 {
                                let y = below * (-(factor as f32) / 2048.0) + (fog as f32 * 255.0 + 255.0) / 2048.0 + 1.0 / 4096.0;
                                assert_eq!(dithered(y, dither, 1.0), quantize_like_the_ge(wanted as i32, dither, 5), "{color} fog {fog} x {factor}, dither {dither}");
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn the_fog_factor_is_the_ges() {
            for step in -2048..=20480i32 {
                let fog = step as f32 / 8192.0;
                let old = ((fog.clamp(0.0, 1.0) * 256.0 + 0.01).floor()).min(255.0);
                assert_eq!((fog * 256.0 + 0.01).clamp(0.0, 255.5).floor(), old, "{fog}");
            }
        }

        #[test]
        fn the_alpha_test_is_the_whole_alphas() {
            for alpha in 0..=255u32 {
                for lo in 0..=256u32 {
                    for offset in [0.46875f32, -0.5] {
                        // uAlphaTest.x = lo - 0.5.
                        let m = offset - alpha as f32;
                        assert_eq!(m > offset - (lo as f32 - 0.5), alpha < lo, "{alpha} {lo}");
                    }
                }
                assert_eq!(to_byte((0.46875 - alpha as f32).abs() / 255.0), alpha, "the alpha of an opaque draw");
            }
        }

        #[test]
        fn blends_stay_inside_their_whole_number() {
            for target in 0..=255u32 {
                for error in ULPS {
                    let d = target as f32 / 255.0 * error;
                    for alpha in 0..=255u32 {
                        let a = -(alpha as f32) - 0.5;
                        let [x, y, z, w] = [a * (1.0 / 256.0), a * (255.0 / 256.0) + 255.0, a * (1.0 / 512.0) - 0.5, a * (1.0 / 1048576.0)];
                        for color in 0..=255u32 {
                            let c = color as f32 + 0.5;
                            let value = (d * y + z) - (c * x + w).floor();
                            assert!(lies_in(value, ge_blend_term(color, alpha) + ge_blend_term(target, 255 - alpha)), "normal {color} {alpha} {target}: {value}");
                            let value = (c * -a * (1.0 / 256.0) + d * (255.0 * BIAS)).min(255.5);
                            assert!(lies_in(value, (ge_blend_term(color, alpha) + target).min(255)), "add {color} {alpha} {target}: {value}");
                            // `ReadWay::AddWhite`: `color` is the texel.
                            let value = (color as f32 / 255.0 * error * add_white_uniform(alpha)[0] + add_white_uniform(alpha)[1] + d * (255.0 * BIAS)).min(255.5);
                            assert!(lies_in(value, (ge_blend_term(color, alpha) + target).min(255)), "white add {color} {alpha} {target}: {value}");
                        }
                    }
                }
            }
        }

        /// nativeres_textured_read_f.cg WIDE_CUT: as above, the target's term
        /// half a level further down for the conversion to bytes of a target
        /// that isn't cut, which rounds to the nearest.
        #[test]
        fn wide_blends_round_to_the_ges() {
            for target in 0..=255u32 {
                for error in ULPS {
                    let d = target as f32 / 255.0 * error;
                    for alpha in 0..=255u32 {
                        let a = -(alpha as f32) - 0.5;
                        let [x, y, z, w] = [a * (1.0 / 256.0), a * (255.0 / 256.0) + 255.0, a * (1.0 / 512.0) - 1.0, a * (1.0 / 1048576.0)];
                        for color in 0..=255u32 {
                            let c = color as f32 + 0.5;
                            let value = (d * y + z) - (c * x + w).floor();
                            let wanted = (ge_blend_term(color, alpha) + ge_blend_term(target, 255 - alpha)).min(255);
                            assert_eq!(value.round_ties_even().clamp(0.0, 255.0) as u32, wanted, "normal {color} {alpha} {target}: {value}");
                            // As every frame-read program: nothing below -1/2 into the conversion.
                            assert!(value > -0.5, "normal {color} {alpha} {target}: {value}");
                        }
                    }
                }
            }
        }

        /// The programs of 8-bit targets that GXM blends or nobody does
        /// (nativeres_textured_f.cg STENCIL_OUT, nativeres_textured_test_f.cg,
        /// nativeres_textured_flat_f.cg, nativeres_textured_const_f.cg) and the
        /// additive ones that read the frame (WIDE_CUT): the same bytes as the
        /// GE's whole numbers, for every input.
        mod one_cut_wide {
            use super::*;

            /// The conversion to bytes: nearest, ties to even, saturating.
            fn byte(value: f32) -> u32 {
                value.round_ties_even().clamp(0.0, 255.0) as u32
            }

            /// (p + 1) t scale >> 8 before the clamp.
            fn modulated(plus_one: u32, texel: u32, scale: u32) -> u32 {
                (plus_one * texel * scale) >> 8
            }

            #[test]
            fn an_unrounded_texel_gives_the_whole_product() {
                for scale in [1u32, 2] {
                    for plus_one in 1..=256u32 {
                        for texel in 0..=255u32 {
                            let wanted = modulated(plus_one, texel, scale);
                            for error in ULPS {
                                let share = texel as f32 / 255.0 * error;
                                let x = -(plus_one as f32) * share * (scale as f32 * (255.0 / 256.0 * BIAS));
                                assert_eq!(x.abs().floor() as u32, wanted, "{plus_one} x {texel} x {scale}");
                                // The flat program: no floor, the conversion rounds.
                                let flat = plus_one as f32 * (share * (255.0 / 256.0)) * scale as f32 - 127.5 / 256.0;
                                assert_eq!(byte(flat), wanted.min(255), "flat {plus_one} x {texel} x {scale}");
                                // The one of one color: uTint = (p + 1) scale / 256.
                                let tint = (plus_one * scale) as f32 / 256.0;
                                assert_eq!(byte(share * (tint * 255.0) - 127.5 / 256.0), wanted.min(255), "const {plus_one} x {texel} x {scale}");
                                assert!(flat > -0.5);
                            }
                        }
                    }
                }
            }

            /// Colour plus specular, clamped, fogged, half a level down.
            #[test]
            fn the_conversion_is_the_fogs_floor() {
                for fog in 0..=255u32 {
                    for factor in 0..=255u32 {
                        for color in (0..=256u32).chain([400, 510, 1020]) {
                            let below = (fog as f32 - color as f32).max(fog as f32 - 255.0);
                            let y = below * (-(factor as f32) * (1.0 / 256.0)) + (fog as f32 * 255.0 + (255.0 - 127.5)) * (1.0 / 256.0);
                            assert_eq!(byte(y), fogged(color.min(255), fog, factor), "{color} fog {fog} x {factor}");
                            assert!(y > -0.5);
                        }
                    }
                }
            }

            #[test]
            fn an_added_term_rounds_to_its_floor() {
                for alpha in 0..=255u32 {
                    for color in 0..=255u32 {
                        let term = (color as f32 + 0.5) * ((-0.5 - alpha as f32) * (-1.0 / 256.0)) - 0.5;
                        assert_eq!(byte(term), ge_blend_term(color, alpha), "{color} x {alpha}");
                        assert!(term > -0.5);
                    }
                }
            }
        }

        /// nativeres_textured_double_f.cg: the source's term for the factor 2 x
        /// source alpha, ((2c + 1)(4a + 1)) >> 10, from -(c + 1/2) and -a.
        #[test]
        fn doubled_alphas_give_the_ges_term() {
            for alpha in 0..=255u32 {
                let k = -(alpha as f32) * (1.0 / 128.0) - 1.0 / 512.0;
                // Doubled colors reach 510 and are clamped first.
                for color in (0..=256u32).chain([510]) {
                    let c = (-0.5 - color as f32).max(-255.5);
                    let wanted = (((2 * color.min(255) + 1) * (4 * alpha + 1)) >> 10).min(255);
                    assert_eq!((c * k - 0.5).round_ties_even().clamp(0.0, 255.0) as u32, wanted, "{color} x 2 x {alpha}");
                }
            }
        }

        /// The opaque way without fog, dithered: clamped, then the dither, then the cut's one floor.
        #[test]
        fn an_opaque_colour_without_fog_is_dithered_and_cut_once() {
            for scale in [1u32, 2] {
                for plus_one in 1..=256u32 {
                    for texel in (0..=255u32).step_by(if plus_one % 16 == 0 { 1 } else { 15 }) {
                        let wanted = ((plus_one * texel * scale) >> 8).min(255) as i32;
                        for error in ULPS {
                            let x = plus_one as f32 * (texel as f32 / 255.0 * error) * (scale as f32 * (0.125 * (255.0 / 256.0) * BIAS));
                            for dither in -8..=7 {
                                let sample = (dither + 8) as f32 / 255.0 * error;
                                let y = (x.min(255.5 / 8.0) + (sample * (255.0 / 8.0) + (1.0 / 4096.0 - 1.0))).max(0.0);
                                assert_eq!(widened(y), quantize_like_the_ge(wanted, dither, 5), "{plus_one} x {texel} x {scale}, dither {dither}");
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn blended_values_are_cut_as_the_ges() {
            for value in 0..=255u32 {
                for inside in [MARGIN, 0.5, 1.0 - MARGIN] {
                    let y = (value as f32 + inside) * 0.125;
                    assert_eq!(widened(y), quantize_like_the_ge(value as i32, 0, 5));
                    for dither in -8..=7 {
                        for error in ULPS {
                            assert_eq!(dithered(y, dither, error), quantize_like_the_ge(value as i32, dither, 5), "{value} + {inside}, dither {dither}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_normal_blend_of_alpha_0_leaves_the_target_as_it_is() {
        // ReadWay::Invisible's reason: source term 0 for every colour, the
        // destination term (factor 255 - 0) the target itself.
        for target in 0..=255 {
            for color in 0..=255 {
                assert_eq!(ge_blend_term(color, 0) + ge_blend_term(target, 255), target, "colour {color}, target {target}");
            }
        }
        // Not so for alpha 1: a target of 255 comes back as 254.
        assert_eq!(ge_blend_term(0, 1) + ge_blend_term(255, 254), 254);
    }

    #[test]
    fn textured_5551_draws_without_fog_take_the_short_programs() {
        let fast = |way, dither, fogless| ReadVariant::Fast { way, keep_alpha: false, dither, green6: false, fogless, wide: false, stencil_test: false };
        let textured = draw_flags::TARGET_5551 << draw_flags::TARGET_FORMAT_SHIFT | draw_flags::TEXTURED;
        let (normal, add) = (crate::blend::BLEND_ENABLED | 4 | 5 << 4, crate::blend::BLEND_ENABLED | 4 | 1 << 4);
        let variant = |flags, blend| read_variant(flags, blend, false, true);
        // MHF's sky and HUD.
        assert_eq!(variant(textured, 0), fast(ReadWay::Off, false, true));
        assert_eq!(variant(textured, normal), fast(ReadWay::Normal, false, true));
        assert_eq!(crate::opaque_source::for_opaque_source(variant(textured, normal)), fast(ReadWay::Off, false, true));
        // Phantasy Star Portable's 2D: added, or dithered.
        assert_eq!(variant(textured, add), fast(ReadWay::Add, false, true));
        assert_eq!(variant(textured | draw_flags::DITHER, normal), fast(ReadWay::Normal, true, true));
        assert_eq!(variant(textured | draw_flags::DITHER, 0), fast(ReadWay::Off, true, true));
        // With fog, untextured, or keeping the alpha: as before.
        assert_eq!(variant(textured | draw_flags::FOG, normal), fast(ReadWay::Normal, false, false));
        assert_eq!(variant(textured | draw_flags::FOG | draw_flags::DITHER, add), fast(ReadWay::Add, true, false));
        assert_eq!(variant(textured & !draw_flags::TEXTURED, normal), fast(ReadWay::Normal, false, false));
        assert!(matches!(read_variant(textured, normal, true, true), ReadVariant::Fast { keep_alpha: true, fogless: false, .. }));
        // The camp's light: only the dithered add has a white program.
        let light = variant(textured | draw_flags::DITHER, add);
        assert_eq!(light, fast(ReadWay::Add, true, true));
        assert_eq!(light.for_white_add(), Some(fast(ReadWay::AddWhite, true, true)));
        for other in [variant(textured, add), variant(textured | draw_flags::DITHER, normal), ReadVariant::Generic] {
            assert_eq!(other.for_white_add(), None);
        }
    }

    #[test]
    fn only_dithered_normal_5551_blends_take_the_white_program() {
        let fast = |way, keep_alpha, dither, green6, wide| ReadVariant::Fast { way, keep_alpha, dither, green6, fogless: false, wide, stencil_test: false };
        for keep_alpha in [false, true] {
            assert_eq!(fast(ReadWay::Normal, keep_alpha, true, false, false).for_white_source(), fast(ReadWay::NormalWhite, keep_alpha, true, false, false));
            for unchanged in [
                fast(ReadWay::Normal, keep_alpha, false, false, false),
                fast(ReadWay::Normal, keep_alpha, true, true, false),
                fast(ReadWay::Normal, keep_alpha, false, false, true),
                fast(ReadWay::Add, keep_alpha, true, false, false),
                fast(ReadWay::Invisible, keep_alpha, true, false, false),
                fast(ReadWay::Off, keep_alpha, true, false, false),
            ] {
                assert_eq!(unchanged.for_white_source(), unchanged);
            }
        }
        assert_eq!(ReadVariant::Generic.for_white_source(), ReadVariant::Generic);
    }

    #[test]
    fn only_wide_normal_blends_have_a_flat_program() {
        let fast = |way, keep_alpha, wide, stencil_test| ReadVariant::Fast { way, keep_alpha, dither: false, green6: false, fogless: false, wide, stencil_test };
        let panel = wide_variant(0, crate::blend::BLEND_ENABLED | 4 | 5 << 4, false).unwrap();
        assert_eq!(panel, fast(ReadWay::Normal, true, true, false));
        assert_eq!(panel.for_flat_source(), Some(fast(ReadWay::NormalFlat, true, true, false)));
        for other in [fast(ReadWay::Add, true, true, false), fast(ReadWay::Normal, false, true, false), fast(ReadWay::Normal, true, false, false), fast(ReadWay::Normal, true, true, true), ReadVariant::Generic] {
            assert_eq!(other.for_flat_source(), None);
        }
    }

    #[test]
    fn white_sources_are_white_with_low_alphas() {
        let vertex = |color: u32| FrameVertex { x: 0.0, y: 0.0, z: 0.0, w: 1.0, u: 0.0, v: 0.0, color, fog: 1.0 };
        // MHF's quest haze.
        assert!(white_source(&[vertex(0x04FF_FFFF), vertex(0x00FF_FFFF), vertex(0x0DFF_FFFF)]));
        assert!(!white_source(&[vertex(0x04FF_FFFF), vertex(0x10FF_FFFF)]), "alpha 16");
        assert!(!white_source(&[vertex(0x04FF_FFFF), vertex(0x04FF_FFFE)]), "not white");
        assert!(!white_source(&[]));
        // Why 15: the alpha lane's source term.
        assert_eq!(ge_blend_term(15, 15), 0);
        assert_eq!(ge_blend_term(16, 16), 1);
        // Why white: its term is the alpha itself, for every alpha.
        for alpha in 0..=255 {
            assert_eq!(ge_blend_term(255, alpha), alpha);
        }
    }

    /// `ReadWay::NormalWhite` (nativeres_textured_read_f.cg READ_WHITE)
    /// against the GE, for every alpha it takes, every target byte and every
    /// dither value: ky = a (-1/256) + 511/512, the offsets a (511/512 for
    /// rgb, -1/512 for alpha) - 1/1024 (rgb - 8 more: the dither texture
    /// holds the value + 8), value = d ky + offset (+ the sample x 255 on
    /// rgb, within 1e-4 of its byte), rounded to the nearest byte with
    /// saturation (the conversion; measured on the Vita from -256 to 768),
    /// cut to 5 bits. Also with the target read 1/4096 off and each step's
    /// rounding separate or fused.
    #[test]
    fn the_white_normal_blend_is_the_ges_blend() {
        fn to_byte(value: f32) -> u32 {
            value.round_ties_even().clamp(0.0, 255.0) as u32
        }
        let mut checked = 0u64;
        for alpha in 0..=WHITE_SOURCE_MAX_ALPHA {
            let a = alpha as f32;
            let ky = a.mul_add(-1.0 / 256.0, 511.0 / 512.0);
            assert_eq!(ky, a * (-1.0 / 256.0) + 511.0 / 512.0, "exact");
            let rgb_offset = a.mul_add(511.0 / 512.0, -1.0 / 1024.0 - 8.0);
            let alpha_offset = a.mul_add(-1.0 / 512.0, -1.0 / 1024.0);
            assert_eq!(rgb_offset, a * (511.0 / 512.0) + (-1.0 / 1024.0 - 8.0), "exact");
            for target in 0..=255u32 {
                let rgb_blend = (ge_blend_term(255, alpha) + ge_blend_term(target, 255 - alpha)) as i32;
                let alpha_blend = (ge_blend_term(alpha, alpha) + ge_blend_term(target, 255 - alpha)) as i32;
                for d in [target as f32, target as f32 - 1.0 / 4096.0, target as f32 + 1.0 / 4096.0] {
                    // The alpha lane: undithered.
                    let value = d.mul_add(ky, alpha_offset);
                    if d == target as f32 {
                        assert_eq!(value, d * ky + alpha_offset, "exact");
                    }
                    assert_eq!(cut_to_5_bits(to_byte(value) as u8) as u32, quantize_like_the_ge(alpha_blend, 0, 5), "alpha {alpha}, target {target}");
                    for dither in -8..=7 {
                        let expected = quantize_like_the_ge(rgb_blend, dither, 5);
                        let base = d.mul_add(ky, rgb_offset);
                        let sample = (dither + 8) as f32;
                        for read in [sample, sample - 1e-4, sample + 1e-4] {
                            for value in [read.mul_add(1.0, base), base + read] {
                                assert_eq!(cut_to_5_bits(to_byte(value) as u8) as u32, expected, "alpha {alpha}, target {target}, dither {dither}");
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 500_000, "{checked}");
    }

    #[test]
    fn only_normal_blends_become_invisible() {
        let fast = |way, keep_alpha, dither| ReadVariant::Fast { way, keep_alpha, dither, green6: false, fogless: false, wide: false, stencil_test: false };
        for keep_alpha in [false, true] {
            for dither in [false, true] {
                let normal = fast(ReadWay::Normal, keep_alpha, dither);
                assert_eq!(normal.for_invisible_source(), fast(ReadWay::Invisible, keep_alpha, dither));
                for way in [ReadWay::Add, ReadWay::Off, ReadWay::Precut] {
                    assert_eq!(fast(way, keep_alpha, dither).for_invisible_source(), fast(way, keep_alpha, dither));
                }
            }
        }
        assert_eq!(ReadVariant::Generic.for_invisible_source(), ReadVariant::Generic);
    }

    #[test]
    fn dither_entries_are_signed_nibbles() {
        // MHF's matrix: DITH0..3 = 000f0f, 00f0f1, 000f0f, 0000f1.
        let matrix = 0x0f0f | 0xf0f1 << 16 | 0x0f0f << 32 | 0x00f1 << 48;
        let rows: Vec<Vec<i32>> = (0..4).map(|y| (0..4).map(|x| dither_value(matrix, x, y)).collect()).collect();
        assert_eq!(rows, [[-1, 0, -1, 0], [1, -1, 0, -1], [-1, 0, -1, 0], [1, -1, 0, 0]]);
        assert_eq!(dither_value(matrix, 4, 5), dither_value(matrix, 0, 1), "the matrix repeats");
        assert_eq!(dither_value(0x7 | 0x8 << 4, 1, 0), -8);
        assert_eq!(dither_value(0x7, 0, 0), 7);
    }

    /// MTX's ghost pictures and dark blur (2026-11-10): its motion blur keeps
    /// 95 % of the other framebuffer each frame, so whatever our target for
    /// it held before (the picture before a savestate load, black after the
    /// renderer was switched on) faded only over seconds. The display seeds
    /// such targets from Sony's picture; these say when.
    #[test]
    fn a_frame_sampling_the_other_framebuffer_and_outdated_targets_are_seen() {
        let mut frame = new_boxed_frame();
        frame.textures[0] = TextureDescriptor { address: 0x0408_8000, format: 3, width: 512, height: 512, ..Default::default() };
        frame.textures[1] = TextureDescriptor { address: 0x0400_0000, format: 5, width: 512, height: 512, ..Default::default() };
        frame.texture_count = 2;
        assert!(frame.samples_framebuffer(0x0408_8000));
        assert!(!frame.samples_framebuffer(0x0400_0000), "read as palette indices: not its colours");
        assert!(!frame.samples_framebuffer(0x0411_0000));
        assert!(!frame.samples_framebuffer(0));
        assert!(targets_outdated(8904, 12, 33_000), "frame numbers started again");
        assert!(targets_outdated(8904, 8905, 9_000_000), "seconds without a frame (savestate load)");
        assert!(!targets_outdated(8904, 8905, 33_000));
        assert!(!targets_outdated(8904, 8904, 16_000), "the same frame drawn again");
        assert!(!targets_outdated(0, 12, 9_000_000), "nothing drawn yet");
    }

    /// Adds a triangle (corners with x = 0, 1, 2) as a draw with `texture`.
    fn add_triangle(frame: &mut Frame, texture: u32) {
        let draw = Draw {
            first_vertex: frame.vertex_count,
            first_index: frame.index_count,
            texture,
            flags: draw_flags::TEXTURED,
            ..Draw::default()
        };
        for x in 0..3 {
            if frame.add_corner(draw.first_vertex, FrameVertex { x: x as f32, ..FrameVertex::default() }).is_none() {
                frame.undo_draw(&draw);
                return;
            }
        }
        frame.finish_draw(draw);
    }

    #[test]
    fn identical_consecutive_draws_are_merged() {
        let mut frame = new_boxed_frame();
        add_triangle(&mut frame, 0);
        add_triangle(&mut frame, 0);
        assert_eq!(frame.draws().len(), 1);
        assert_eq!(frame.draws()[0].vertex_count, 6);
        assert_eq!(frame.draws()[0].index_count, 6);
        // The second triangle's indices now count from the merged draw's start.
        assert_eq!(frame.indices(), &[0, 1, 2, 3, 4, 5]);
        let xs: Vec<f32> = frame.draw_corners(&frame.draws()[0]).map(|corner| corner.x).collect();
        assert_eq!(xs, [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]);

        add_triangle(&mut frame, 1);
        assert_eq!(frame.draws().len(), 2, "different texture starts a new draw");
        assert_eq!(frame.draws()[1].first_index, 6);
        assert_eq!(&frame.indices()[6..], &[0, 1, 2], "a new draw counts from its own first vertex");
    }

    /// Zero copy: runs left in PSP RAM join the draw before when they lie a
    /// whole number of vertices after its address; their runs then count
    /// from that address.
    #[test]
    fn psp_ram_runs_join_when_whole_vertices_apart() {
        let mut frame = new_boxed_frame();
        let stride = 12;
        let add_run = |frame: &mut Frame, address: u32, count: u16| {
            let draw = Draw { first_index: frame.index_count, ..Draw::default() };
            let mut geometry = frame.split().0;
            geometry.reserve_indices(3).unwrap().copy_from_slice(&[4, count, 0]);
            geometry.finish_raw_psp_draw(draw, address, stride);
        };
        add_run(&mut frame, 0x0890_0000, 10);
        add_run(&mut frame, 0x0890_0000 + 10 * stride, 6);
        assert_eq!(frame.draws().len(), 1, "the next run of the batch joins");
        assert_eq!(&frame.indices()[3..6], &[4, 6, 10], "counted from the first run's address");
        add_run(&mut frame, 0x0890_0000 + 10 * stride + 2, 4);
        assert_eq!(frame.draws().len(), 2, "not a whole vertex apart: a new draw");
        assert_eq!(frame.draws()[1].first_vertex, 0x0890_0000 + 10 * stride + 2);
        add_run(&mut frame, 0x0890_0000 + 10 * stride + 2 + 70_000 * stride, 4);
        assert_eq!(frame.draws().len(), 3, "beyond 16-bit vertex numbers: a new draw");
        assert!(frame.draws().iter().all(|draw| draw.flags & draw_flags::RAW_PSP_RAM != 0));
        assert_eq!(frame.screen_corners(&frame.draws()[0]).count(), 0, "the CPU never sees them");
    }

    /// Listed draws in PSP RAM keep the capture's span (`span_words`); a
    /// join keeps the span holding both, an unknown one (0) leaves it
    /// unknown; the span bounds every index, as `raw_vertex_span` finds
    /// them; arena windows and index runs have none.
    #[test]
    fn listed_psp_ram_draws_keep_their_span() {
        let mut frame = new_boxed_frame();
        let add_list = |frame: &mut Frame, place: u32, indices: &[u16], in_psp_ram: bool, span: u32| {
            let draw = Draw { first_index: frame.index_count, ..Draw::default() };
            let mut geometry = frame.split().0;
            geometry.reserve_indices(indices.len()).unwrap().copy_from_slice(indices);
            geometry.finish_raw_listed_draw(draw, place, in_psp_ram, span);
        };
        add_list(&mut frame, 0x0420_0000, &[0, 1, 2, 2, 1, 3], true, span_words(0, 4));
        assert_eq!(frame.draws()[0].listed_span(), Some((0, 4)));
        add_list(&mut frame, 0x0420_0000, &[5, 6, 7], true, span_words(5, 8));
        assert_eq!(frame.draws().len(), 1, "same place: joined");
        assert_eq!(frame.draws()[0].listed_span(), Some((0, 8)), "the span holding both");
        let (first, end) = raw_vertex_span_of(&frame, &frame.draws()[0]);
        assert!(first == 0 && end <= 8, "every index in the span");
        add_list(&mut frame, 0x0420_0000, &[1, 2, 3], true, 0);
        assert_eq!(frame.draws()[0].listed_span(), None, "one part unknown");
        add_list(&mut frame, 0x0430_0000, &[0, 1, 2], false, span_words(0, 3));
        assert_eq!(frame.draws()[1].listed_span(), None, "an arena window: none");
        assert_eq!(frame.draws()[1].vertex_count, 0);
        let run = Draw { first_index: frame.index_count, ..Draw::default() };
        let mut geometry = frame.split().0;
        geometry.reserve_indices(3).unwrap().copy_from_slice(&[4, 3, 0]);
        geometry.finish_raw_psp_draw(run, 0x0890_0000, 12);
        assert_eq!(frame.draws()[2].listed_span(), None, "index runs: none");
        // Counted from the vertex address: a span starting further in; one
        // starting too far in for its bits starts at 0 (more vertices).
        add_list(&mut frame, 0x0440_0000, &[40, 41, 42], true, span_words(40, 43));
        assert_eq!(frame.draws()[3].listed_span(), Some((40, 43)));
        add_list(&mut frame, 0x0440_0000, &[20, 21, 22], true, span_words(20, 23));
        assert_eq!(frame.draws()[3].listed_span(), Some((20, 43)), "joined: from the lower first to the higher end");
        assert_eq!(span_words(40_000, 40_003), span_words(0, 40_003));
        assert_eq!(span_words(0, 65_536) & 0x1_FFFF, 65_536);
        assert_eq!(span_words(0, 65_537), 0, "too large: not known");
    }

    fn raw_vertex_span_of(frame: &Frame, draw: &Draw) -> (u32, u32) {
        crate::opaque_source::raw_vertex_span(frame, draw).unwrap()
    }

    /// Written in stretches (`FRAME_END_BLOCKS` 1) or draw by draw (0), the
    /// ring gives every draw the same words: its stored indices (plain raw
    /// draws), its corners (runs) or none (CPU path, no indices).
    #[test]
    fn ring_stretches_give_each_draw_its_own_indices() {
        use crate::command::primitive;
        let mut frame = new_boxed_frame();
        for (i, word) in frame.indices[..9100].iter_mut().enumerate() {
            *word = (i * 7 + 1) as u16;
        }
        frame.indices[13..16].copy_from_slice(&[primitive::TRIANGLES as u16, 3, 50]);
        let raw = draw_flags::RAW_VERTICES;
        let draw = |first_index: u32, index_count: u32, flags: u32| Draw { first_index, index_count, flags, vertex_count: 3, ..Draw::default() };
        let draws = [
            draw(0, 6, raw),
            draw(100, 3, 0), // CPU path between: passed over
            draw(6, 3, raw), // follows on
            draw(9, 0, raw), // no indices: none, ends the stretch
            draw(9, 4, raw),
            draw(13, 3, raw | draw_flags::INDEX_RUNS),
            draw(16, 3, raw),
            draw(30, 3, raw),   // a gap: another stretch
            draw(33, 9000, raw), // larger than a stretch alone
            draw(9033, 3, raw),
        ];
        frame.draws[..draws.len()].copy_from_slice(&draws);
        frame.draw_count = draws.len() as u32;
        frame.index_count = 9100;
        let written_by = |frame: &mut Frame, blocks: u32| -> Vec<Option<Vec<u16>>> {
            FRAME_END_BLOCKS.store(blocks, core::sync::atomic::Ordering::Relaxed);
            let bytes: &'static mut [u8] = Box::leak(vec![0u8; 2 * crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice());
            let mut ring = crate::raw_arena::RawArena::new(bytes);
            ring.put(&[7; 6], 2).unwrap(); // not at the ring's start
            assert_eq!(frame.write_ring_indices(&mut ring), 0);
            FRAME_END_BLOCKS.store(3, core::sync::atomic::Ordering::Relaxed);
            (0..draws.len())
                .map(|i| {
                    let at = frame.draw_ring_index[i];
                    (at != NO_RING_INDICES).then(|| {
                        let corners = frame.draw_indices(&frame.draws[i]).count();
                        let at = (at & !RING_STRIP) as usize;
                        ring.bytes()[2 * at..2 * (at + corners)].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
                    })
                })
                .collect()
        };
        let per_draw = written_by(&mut frame, 0);
        let stretched = written_by(&mut frame, 1);
        assert_eq!(stretched, per_draw);
        for (i, words) in stretched.iter().enumerate() {
            let d = draws[i];
            match i {
                1 | 3 => assert_eq!(*words, None, "draw {i}"),
                5 => assert_eq!(words.as_deref(), Some(&[50, 51, 52][..])),
                _ => assert_eq!(words.as_deref(), Some(&frame.indices[d.first_index as usize..][..d.index_count as usize]), "draw {i}"),
            }
        }
    }

    /// Draws reading the index memo (`MEMO_INDICES`) get ring entries into
    /// `memo_indices` (nothing written to the ring) and are passed over by
    /// a stretch, whose other draws keep their words; `stored_indices` and
    /// `draw_indices` read them there.
    #[test]
    fn memo_draws_are_read_where_they_lie() {
        let mut frame = new_boxed_frame();
        for (i, word) in frame.indices[..64].iter_mut().enumerate() {
            *word = (i * 3 + 1) as u16;
        }
        let memo: &'static [u16] = Box::leak((0..200u16).map(|i| 1000 + i).collect::<Vec<_>>().into_boxed_slice());
        frame.memo_indices = memo.as_ptr();
        frame.memo_indices_len = memo.len() as u32;
        let raw = draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM;
        let draw = |first_index: u32, index_count: u32| Draw { first_index, index_count, flags: raw, vertex_count: 3, ..Draw::default() };
        let draws = [
            draw(0, 6),
            draw(MEMO_INDICES | 30, 9), // between two that follow on
            draw(6, 3),
            draw(MEMO_INDICES | 195, 6), // past the memo's end: none
            draw(9, 3),
        ];
        frame.draws[..draws.len()].copy_from_slice(&draws);
        frame.draw_count = draws.len() as u32;
        frame.index_count = 64;
        assert_eq!(frame.stored_indices(&draws[1]), Some(&memo[30..39]));
        assert_eq!(frame.draw_indices(&draws[1]).collect::<Vec<_>>(), memo[30..39].to_vec());
        assert_eq!(frame.stored_indices(&draws[3]), None);
        assert_eq!(frame.draw_indices(&draws[3]).count(), 0);
        for blocks in [0, 1] {
            FRAME_END_BLOCKS.store(blocks, core::sync::atomic::Ordering::Relaxed);
            let bytes: &'static mut [u8] = Box::leak(vec![0u8; 2 * crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice());
            let mut ring = crate::raw_arena::RawArena::new(bytes);
            assert_eq!(frame.write_ring_indices(&mut ring), 0);
            FRAME_END_BLOCKS.store(3, core::sync::atomic::Ordering::Relaxed);
            assert_eq!(frame.draw_ring_index[1], 30 | RING_MEMO, "blocks {blocks}");
            assert_eq!(frame.draw_ring_index[3], 195 | RING_MEMO);
            for i in [0, 2, 4] {
                let (at, d) = (frame.draw_ring_index[i] as usize, draws[i]);
                assert_eq!(at as u32 & RING_MEMO, 0);
                let words: Vec<u16> = ring.bytes()[2 * at..2 * (at + d.index_count as usize)].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                assert_eq!(words, frame.indices[d.first_index as usize..][..d.index_count as usize].to_vec(), "blocks {blocks} draw {i}");
            }
        }
    }

    /// `finish_raw_memo_draw` adds no indices; a memo draw joins only a
    /// memo draw of the same state and place whose list ends where its own
    /// starts, never a listed draw; the draw list full, the indices stay.
    #[test]
    fn memo_draws_join_only_memo_draws_that_follow_on() {
        let mut frame = new_boxed_frame();
        let mut geometry = frame.split().0;
        let base = Draw { flags: draw_flags::TEXTURED, ..Draw::default() };
        let first = Draw { first_index: geometry.index_count(), ..base };
        geometry.reserve_indices(3).unwrap();
        geometry.finish_raw_listed_draw(first, 0x0880_0000, true, 4);
        let before = geometry.index_count();
        // Not after the listed draw, though its indices end at index 3.
        geometry.finish_raw_memo_draw(Draw { first_index: before, ..base }, 0x0880_0000, 5, before, 6, false, 0);
        geometry.finish_raw_memo_draw(Draw { first_index: before, ..base }, 0x0880_0000, 7, before + 6, 3, false, 0); // follows on
        geometry.finish_raw_memo_draw(Draw { first_index: before, ..base }, 0x0880_0000, 7, 100, 3, false, 0); // elsewhere
        geometry.finish_raw_memo_draw(Draw { first_index: before, ..base }, 0x0880_0400, 7, 103, 3, false, 0); // another place
        assert_eq!(geometry.index_count(), before, "no indices added");
        drop(geometry);
        let draws = frame.draws();
        assert_eq!(draws.len(), 4);
        assert_eq!((draws[1].first_index, draws[1].index_count, draws[1].vertex_count), (MEMO_INDICES | 3, 9, 7));
        assert_eq!(draws[1].flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM), draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM);
        assert_eq!(draws[2].first_index, MEMO_INDICES | 100);
        assert_eq!(draws[3].first_index, MEMO_INDICES | 103);
    }

    /// Memo strips of one state and place join across the bridges the memo
    /// put between them (`index_memo::bridge_words`): one draw whose strip
    /// draws the parts' triangles, each with its winding, in their order;
    /// not across a missing bridge, a gap or another place.
    #[test]
    fn memo_strips_join_across_their_bridges() {
        // Strips [0 1 2 3], [4 5 6 7 8], [9 10 11 12], laid out as the memo
        // stores them: bridge [3 4] after the even length, [8 9 9] after
        // the odd one.
        let memo: Vec<u16> = vec![0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 10, 11, 12];
        let parts = [(0u32, 4u32, 0u32), (6, 5, 2), (14, 4, 3)];
        let mut frame = new_boxed_frame();
        let mut geometry = frame.split().0;
        let base = Draw { flags: draw_flags::TEXTURED, ..Draw::default() };
        for &(at, length, bridge) in &parts {
            geometry.finish_raw_memo_draw(base, 0x0880_0000, 13, at, length, true, bridge);
        }
        drop(geometry);
        let draws = frame.draws();
        assert_eq!(draws.len(), 1, "joined");
        assert_eq!((draws[0].first_index, draws[0].index_count), (MEMO_INDICES | MEMO_STRIP, 18));
        let joined: Vec<u16> = strip_list(&memo[..18]).collect();
        let own: Vec<u16> = parts.iter().flat_map(|&(at, length, _)| strip_list(&memo[at as usize..(at + length) as usize]).collect::<Vec<_>>()).collect();
        assert_eq!(joined, own, "the same triangles, windings and order");
        assert_eq!(joined.len(), 3 * 7);

        // No bridge (0), a gap, another place: three draws each time.
        let cases = [
            [(0u32, 4u32, 0u32, 0x0880_0000u32), (6, 5, 0, 0x0880_0000), (14, 4, 0, 0x0880_0000)],
            [(0, 4, 0, 0x0880_0000), (7, 4, 2, 0x0880_0000), (15, 3, 3, 0x0880_0000)],
            [(0, 4, 0, 0x0880_0000), (6, 5, 2, 0x0880_0010), (14, 4, 3, 0x0880_0020)],
        ];
        for case in cases {
            let mut frame = new_boxed_frame();
            let mut geometry = frame.split().0;
            for (at, length, bridge, place) in case {
                geometry.finish_raw_memo_draw(base, place, 13, at, length, true, bridge);
            }
            drop(geometry);
            assert_eq!(frame.draws().len(), 3, "{case:?}");
        }
    }

    /// Memo strips (`MEMO_STRIP`) are never joined, neither to each other
    /// nor to a memo list, though their words follow on.
    #[test]
    fn memo_strips_are_never_joined() {
        let mut frame = new_boxed_frame();
        let mut geometry = frame.split().0;
        let base = Draw { flags: draw_flags::TEXTURED, ..Draw::default() };
        geometry.finish_raw_memo_draw(base, 0x0880_0000, 5, 0, 7, true, 0);
        geometry.finish_raw_memo_draw(base, 0x0880_0000, 5, 7, 5, true, 0); // follows on
        geometry.finish_raw_memo_draw(base, 0x0880_0000, 5, 12, 6, false, 0); // a list after a strip
        geometry.finish_raw_memo_draw(base, 0x0880_0000, 5, 18, 5, true, 0); // a strip after a list
        drop(geometry);
        let draws = frame.draws();
        assert_eq!(draws.len(), 4);
        let firsts: Vec<u32> = draws.iter().map(|draw| draw.first_index).collect();
        assert_eq!(firsts, [MEMO_INDICES | MEMO_STRIP, MEMO_INDICES | MEMO_STRIP | 7, MEMO_INDICES | 12, MEMO_INDICES | MEMO_STRIP | 18]);
        assert_eq!(draws.iter().map(|draw| draw.index_count).collect::<Vec<_>>(), [7, 5, 6, 5]);
    }

    /// A memo strip's ring entry is its memo place marked `RING_STRIP`;
    /// `stored_indices` gives its words, `stored_list` none, and
    /// `draw_indices` / `draw_index_count` the triangles it draws.
    #[test]
    fn memo_strips_are_read_as_their_triangles() {
        let mut frame = new_boxed_frame();
        // A GE strip 0..4 and one 5..7, as list_as_strip joins them.
        let list = [0u16, 1, 2, 2, 1, 3, 2, 3, 4, 5, 6, 7];
        let mut strip = vec![0u16; list.len()];
        let length = list_as_strip(&list, &mut strip).expect("shorter");
        strip.truncate(length);
        assert_eq!(strip, [0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 7], "an odd length: three join words");
        let mut memo = vec![9u16; 40];
        memo[20..20 + length].copy_from_slice(&strip);
        let memo: &'static [u16] = Box::leak(memo.into_boxed_slice());
        frame.memo_indices = memo.as_ptr();
        frame.memo_indices_len = memo.len() as u32;
        let raw = draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM;
        let draw = Draw { first_index: MEMO_INDICES | MEMO_STRIP | 20, index_count: length as u32, flags: raw, vertex_count: 8, ..Draw::default() };
        frame.draws[0] = draw;
        frame.draw_count = 1;
        assert!(Frame::stored_strip(&draw));
        assert_eq!(memo_ring_entry(&draw), 20 | RING_MEMO | RING_STRIP);
        assert_eq!(frame.stored_indices(&draw), Some(&strip[..]));
        assert_eq!(frame.stored_list(&draw), None);
        assert_eq!(frame.draw_indices(&draw).collect::<Vec<_>>(), list);
        assert_eq!(frame.draw_index_count(&draw), list.len() as u32);
        let as_list = Draw { first_index: MEMO_INDICES | 20, ..draw };
        assert_eq!(frame.stored_list(&as_list), Some(&strip[..]));
        let bytes: &'static mut [u8] = Box::leak(vec![0u8; 2 * crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice());
        let mut ring = crate::raw_arena::RawArena::new(bytes);
        assert_eq!(frame.write_ring_indices(&mut ring), 0);
        assert_eq!(frame.draw_ring_index[0], 20 | RING_MEMO | RING_STRIP);
        // The hash reads the memo's triangles, not the ring.
        let _ = frame.raw_draw_hash_parts();
    }

    /// The triangles a strip draws, in order, degenerate ones (a repeated
    /// corner) left out, each with its corners as `strip_triangle` orders
    /// them (an independent spelling of `strip_list`).
    fn strip_triangles(strip: &[u16]) -> Vec<[u16; 3]> {
        (0..strip.len().saturating_sub(2) as u32)
            .map(|t| super::strip_triangle(t).map(|k| strip[k as usize]))
            .filter(|[a, b, c]| a != b && b != c && a != c)
            .collect()
    }

    #[test]
    fn list_strips_draw_the_lists_triangles_in_order() {
        use super::{list_as_strip, run_indices, strip_draws_list, strip_list, strip_list_triangles, write_strip_list};
        let strip = crate::command::primitive::TRIANGLE_STRIP as u16;
        // GE strips converted to lists (as the capture converts them), of
        // every length 3..9, joined in every order of parities.
        for lengths in [&[5u16][..], &[3, 3], &[4, 3], &[3, 4, 5], &[6, 7, 3, 8], &[9, 4, 4, 5, 3], &[3; 7]] {
            let mut runs = Vec::new();
            let mut base = 0;
            for &count in lengths {
                runs.extend([strip, count, base]);
                base += count + 3;
            }
            let list: Vec<u16> = runs.chunks_exact(3).flat_map(run_indices).collect();
            let mut out = vec![0u16; list.len()];
            // As short as the runs stitched (the same joins), where that is
            // shorter than the list; else none.
            let stitched = super::stitched_strip_count(&runs).unwrap() as usize;
            let Some(length) = list_as_strip(&list, &mut out) else {
                assert!(stitched >= list.len(), "{lengths:?}");
                continue;
            };
            assert_eq!(length, stitched, "{lengths:?}");
            let triangles: Vec<[u16; 3]> = list.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
            let out = &out[..length];
            assert_eq!(strip_triangles(out), triangles, "{lengths:?}");
            // The readers' expansion gives the list back (none degenerate).
            assert_eq!(strip_list(out).collect::<Vec<_>>(), list, "{lengths:?}");
            assert_eq!(strip_list_triangles(out) as usize, triangles.len());
            assert!(strip_draws_list(out, &list));
            let mut written = vec![0u16; list.len()];
            assert_eq!(write_strip_list(out, &mut written), list.len());
            assert_eq!(written, list);
        }
        let check = |list: &[u16], expected: usize| {
            let mut out = vec![0u16; list.len()];
            let length = list_as_strip(list, &mut out).expect("shorter than the list");
            let triangles: Vec<[u16; 3]> = list.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
            assert_eq!(strip_triangles(&out[..length]), triangles, "{list:?}");
            assert_eq!(length, expected, "{list:?}");
        };
        // Indexed GE strips that share corners (0 1 2 3, then 2 3 4 5 6):
        // one strip, no join.
        check(&[0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5, 4, 5, 6], 7);
        // A triangle whose first corners are the strip's last two in the
        // order of the other place (1 2 3 at an odd place wants 2 1 x): a
        // join, then the run 1..8.
        check(&[0, 1, 2, 1, 2, 3, 3, 2, 4, 3, 4, 5, 5, 4, 6, 5, 6, 7, 7, 6, 8], 14);
        // Single triangles: a strip would be longer, so none.
        assert_eq!(list_as_strip(&[0, 1, 2, 3, 4, 5], &mut [0; 32]), None);
        assert_eq!(list_as_strip(&[0, 1, 2], &mut [0; 32]), None);
        // Too little room, no whole triangles, nothing: none.
        assert_eq!(list_as_strip(&[0, 1, 2, 2, 1, 3, 2, 3, 4], &mut [0; 4]), None);
        assert_eq!(list_as_strip(&[0, 1, 2, 2], &mut [0; 32]), None);
        assert_eq!(list_as_strip(&[], &mut [0; 32]), None);
    }

    /// A list with degenerate triangles of its own (a GE strip stitched with
    /// repeated indices, as games join strips in one PRIM): the strip draws
    /// the same non-degenerate triangles; the readers leave the degenerate
    /// ones out (they draw nothing).
    #[test]
    fn list_strips_keep_the_drawn_triangles_of_lists_with_degenerate_ones() {
        use super::{list_as_strip, run_indices, strip_draws_list, strip_list};
        let strip = crate::command::primitive::TRIANGLE_STRIP as u16;
        // One GE strip 10 11 12 13 13 20 20 21 22 23 (vertex 13 and 20 repeated).
        let mut list = Vec::new();
        let words = [10u16, 11, 12, 13, 13, 20, 20, 21, 22, 23];
        for t in 0..words.len() as u32 - 2 {
            list.extend(super::strip_triangle(t).map(|k| words[k as usize]));
        }
        assert_eq!(list[..6], run_indices(&[strip, 4, 10]).collect::<Vec<_>>()[..], "as the capture converts it");
        let mut out = vec![0u16; list.len()];
        let length = list_as_strip(&list, &mut out).expect("shorter");
        assert_eq!(&out[..length], &words, "the GE strip again");
        assert!(strip_draws_list(&out[..length], &list));
        let drawn: Vec<u16> = list.chunks_exact(3).filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]).flatten().copied().collect();
        assert_eq!(strip_list(&out[..length]).collect::<Vec<_>>(), drawn);
        // Another order of a corner: not the same triangles.
        let mut wrong = out[..length].to_vec();
        wrong.swap(0, 1);
        assert!(!strip_draws_list(&wrong, &list));
    }

    /// The index ring holds each run draw's corners as the display would
    /// build them (`draw_indices`, the CPU's reference), for every run type.
    #[test]
    fn ring_indices_are_the_draws_corners() {
        use crate::command::primitive;
        let mut frame = new_boxed_frame();
        let runs: [u16; 12] = [
            primitive::TRIANGLE_STRIP as u16, 6, 0,
            primitive::TRIANGLES as u16, 6, 10,
            primitive::TRIANGLE_FAN as u16, 5, 20,
            primitive::RECTANGLES as u16, 2, 40,
        ];
        frame.indices[..12].copy_from_slice(&runs);
        frame.indices[12..15].copy_from_slice(&[0, 1, 2]);
        frame.draws[0] = Draw { first_index: 0, index_count: 12, flags: draw_flags::INDEX_RUNS, ..Draw::default() };
        frame.draws[1] = Draw { first_index: 12, index_count: 3, vertex_count: 3, ..Draw::default() };
        frame.draw_count = 2;
        frame.index_count = 15;
        let bytes: &'static mut [u8] =
            Box::leak(vec![0u8; 2 * crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice());
        let mut ring = crate::raw_arena::RawArena::new(bytes);
        ring.put(&[7; 6], 2).unwrap(); // not at the ring's start
        assert_eq!(frame.write_ring_indices(&mut ring), 0);
        let expected: Vec<u16> = frame.draw_indices(&frame.draws[0]).collect();
        assert_eq!(expected.len(), 3 * (4 + 2 + 3 + 4));
        let at = frame.draw_ring_index[0] as usize;
        let written: Vec<u16> = ring.bytes()[2 * at..2 * (at + expected.len())]
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(written, expected);
        assert_eq!(frame.draw_ring_index[1], NO_RING_INDICES, "CPU path: not in the ring");
        // A raw draw's plain indices (converted indexed PRIMs) are copied.
        frame.draws[1].flags = draw_flags::RAW_VERTICES;
        assert_eq!(frame.write_ring_indices(&mut ring), 0);
        let at = frame.draw_ring_index[1] as usize;
        assert_ne!(at, NO_RING_INDICES as usize);
        let plain: Vec<u16> = ring.bytes()[2 * at..2 * (at + 3)].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        assert_eq!(plain, [0, 1, 2]);
        assert_eq!(frame.ring_indices, ring.bytes().as_ptr() as *const u16);
        // A raw draw of strips only: one strip, marked.
        let strip = crate::command::primitive::TRIANGLE_STRIP as u16;
        frame.indices[15..21].copy_from_slice(&[strip, 4, 0, strip, 3, 10]);
        frame.draws[2] = Draw { first_index: 15, index_count: 6, flags: draw_flags::INDEX_RUNS | draw_flags::RAW_VERTICES, ..Draw::default() };
        frame.draw_count = 3;
        frame.index_count = 21;
        assert_eq!(frame.write_ring_indices(&mut ring), 0);
        let marked = frame.draw_ring_index[2];
        assert_ne!(marked & RING_STRIP, 0);
        let at = (marked & !RING_STRIP) as usize;
        let written: Vec<u16> = ring.bytes()[2 * at..2 * (at + 9)].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        assert_eq!(written, [0, 1, 2, 3, 3, 10, 10, 11, 12]);
        assert_eq!(frame.draw_ring_count[2], 9, "the display doesn't count the runs");
        assert_eq!(frame.draw_ring_index[0] & RING_STRIP, 0, "not raw: a list");
        // The longest strip whose length is kept, and one longer.
        for (extra, kept) in [(0, u16::MAX), (1, 0)] {
            frame.indices[15..21].copy_from_slice(&[strip, 32000, 0, strip, 33533 + extra, 10]);
            assert_eq!(frame.write_ring_indices(&mut ring), 0);
            assert_eq!(frame.draw_ring_count[2], kept);
            assert_eq!(stitched_strip_count(&frame.indices[15..21]), Some(65535 + extra as u32));
        }
    }

    #[test]
    fn a_draw_can_use_every_vertex_of_the_frame() {
        // 16-bit indices reach vertex 65535: one draw can fill the frame.
        let mut frame = new_boxed_frame();
        let draw = Draw::default();
        for _ in 0..MAX_DRAW_VERTICES {
            frame.add_corner(0, FrameVertex::default()).unwrap();
        }
        frame.finish_draw(draw);
        assert_eq!(frame.draws()[0].vertex_count, MAX_DRAW_VERTICES);
        assert_eq!(frame.indices()[MAX_DRAW_VERTICES as usize - 1], 65535);
        assert!(!frame.is_overflowed());
    }

    #[test]
    fn a_full_frame_drops_the_draw() {
        let mut frame = new_boxed_frame();
        frame.vertex_count = MAX_VERTICES as u32 - 2;
        frame.index_count = 30;
        add_triangle(&mut frame, 0);
        assert!(frame.is_overflowed());
        assert_eq!(frame.draws().len(), 0);
        assert_eq!((frame.vertex_count, frame.index_count), (MAX_VERTICES as u32 - 2, 30), "nothing of it kept");
    }

    #[test]
    fn a_palette_loaded_again_gets_its_place_again() {
        let mut frame = new_boxed_frame();
        let red = frame.add_palette(0x0900_0000, 16).unwrap();
        let blue = frame.add_palette(0x0900_0040, 16).unwrap();
        assert_eq!((red.index, red.offset, blue.index, blue.offset), (0, 0, 1, 16));
        assert_eq!(frame.add_palette(0x0900_0000, 16), Some(red), "not only the last palette is found");
        assert_eq!(frame.add_palette(0x0900_0040, 16), Some(blue));
        // Another length at the same address is another palette.
        let longer = frame.add_palette(0x0900_0000, 32).unwrap();
        assert_eq!((longer.index, longer.offset), (2, 32));
        assert_eq!((frame.palette_count, frame.palette_word_count), (3, 64));
        frame.clear();
        assert_eq!(frame.add_palette(0x0900_0040, 16).map(|place| place.offset), Some(0), "forgotten with the frame");
    }

    #[test]
    fn a_full_palette_table_overflows_the_frame() {
        let mut frame = new_boxed_frame();
        for index in 0..MAX_FRAME_PALETTES as u32 {
            assert!(frame.add_palette(0x0900_0000 + 64 * index, 8).is_some());
        }
        assert!(!frame.is_overflowed());
        assert_eq!(frame.add_palette(0x0880_0000, 8), None);
        assert!(frame.is_overflowed());
        assert!(frame.add_palette(0x0900_0040, 8).is_some(), "the ones placed are still found");
    }

    /// The words are stored where the palette was placed (zeros for what
    /// couldn't be read), and at the frame's end its textures carry the
    /// words' hash instead of the palette's index.
    #[test]
    fn palette_textures_get_the_hash_of_their_words_at_the_end() {
        let mut frame = new_boxed_frame();
        let first = frame.add_palette(0x0900_0000, 4).unwrap();
        let second = frame.add_palette(0x0900_0100, 4).unwrap();
        frame.fill_palette(second, &[5, 6]);
        frame.fill_palette(first, &[1, 2, 3, 4]);
        assert_eq!(frame.palette_words[..8], [1, 2, 3, 4, 5, 6, 0, 0]);
        let clut8 = |palette: u32| TextureDescriptor { address: 0x0910_0000, format: 5, palette_hash: palette, ..Default::default() };
        let direct = TextureDescriptor { address: 0x0920_0000, format: 3, palette_hash: 1, ..Default::default() };
        let missing = clut8(7);
        for texture in [clut8(1), clut8(0), direct, missing] {
            frame.add_texture(texture).unwrap();
        }
        // Stage C: a copy resolved while the frame is recorded is what the
        // frame's end makes of it.
        let early: Vec<TextureDescriptor> =
            frame.textures().iter().map(|texture| resolved_palette_hash(texture, &frame.palette_hashes[..frame.palette_count as usize])).collect();
        frame.resolve_palette_hashes();
        let hashes: Vec<u32> = frame.textures().iter().map(|texture| texture.palette_hash).collect();
        let hash = crate::texture::hash_words;
        assert_eq!(hashes, [hash(&[5, 6, 0, 0]), hash(&[1, 2, 3, 4]), 1, 0], "direct colour textures keep theirs, no palette: 0");
        assert_eq!(early, frame.textures());
    }

    #[test]
    fn textures_are_found_again_among_many() {
        let mut frame = new_boxed_frame();
        let texture = |n: u32| TextureDescriptor { address: 0x0890_0000 + 0x400 * n, width: 64, height: 32, ..Default::default() };
        for n in 0..MAX_TEXTURES as u32 {
            assert_eq!(frame.add_texture(texture(n)), Some(n));
        }
        for n in (0..MAX_TEXTURES as u32).rev() {
            assert_eq!(frame.add_texture(texture(n)), Some(n), "texture {n} found again");
        }
        assert_eq!(frame.add_texture(texture(MAX_TEXTURES as u32)), None, "table full");
        frame.clear();
        assert_eq!(frame.add_texture(texture(7)), Some(0), "forgotten with the frame");
    }

    #[test]
    fn same_texture_is_stored_once() {
        let mut frame = new_boxed_frame();
        let texture = TextureDescriptor { address: 0x0890_0000, width: 16, height: 16, ..Default::default() };
        assert_eq!(frame.add_texture(texture), Some(0));
        assert_eq!(frame.add_texture(texture), Some(0));
        assert_eq!(frame.textures().len(), 1);
    }
}
