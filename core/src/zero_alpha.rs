//! Triangles whose source alpha is 0 everywhere, in draws that then keep
//! the target.
//!
//! The GE blends "source alpha, one minus source alpha, add" (normal) and
//! "source alpha, one, add" (additive) from terms ((2c + 1)(2f + 1)) >> 10
//! (`frame::ge_blend_term`). With a source alpha of 0 the source's term is
//! (2c + 1) >> 10 = 0 for every colour, and the target's term has factor 255
//! either way, which gives the target's colour itself: the fragment changes
//! nothing. GXM's own blend (s x 0 + d x 1) and the frame-read programs
//! (nativeres_textured_read_f.cg READ_NORMAL, READ_ADD) come out the same.
//!
//! A fragment's alpha is the texel's times the vertex's, (p + 1) t >> 8
//! (`GeShade`): 0 for p = 0 whatever the texel. The vertex alpha between
//! three corners of alpha 0 is 0 (0 b0 + 0 b1 + 0 b2 in any float order).
//! So a triangle whose three corners end up with alpha 0 draws nothing, as
//! long as the draw writes nothing but its blended colour: no depth, no
//! stencil. Such a triangle is left out; God of War's cloud layer is a dome
//! of ~100 triangles that fades to alpha 0 over most of the sky (62 % of the
//! layer's fragments in its first gameplay scene, ~0.9 screens a frame).
//!
//! An alpha test that fails alpha 0 does the same for any blend, target
//! format, dither, depth or stencil write: the GE writes nothing for such a
//! fragment (`rejects_zero`). Phantasy Star Portable's title draws layers
//! that are faded out over up to the whole screen, "alpha > 0" into 5551.
//!
//! - `keeps_target`: the draw's blend and state.
//! - `raw_zero_stays_zero`, `RawAlphas`: raw vertices (in PSP RAM or the
//!   raw arena), whose final alpha the vertex program works out from the
//!   vertex's own (`RawColors::color`).
//! - `cull_list`, `cull_strip_runs`: the draw's triangles without those.
//! - `Memo`: which draws in PSP RAM (not cached) are worth reading at all.

use crate::blend::{Equation, Factor, BLEND_ALPHA_ONLY, BLEND_ENABLED, BLEND_FIX_B_ALPHA, BLEND_WRITES_ALPHA};
use crate::frame::{draw_flags, test_flags, Draw, Frame, RawColors};
use crate::raw_vertex::lighting;
use crate::vertex::VertexFormat;

/// True if a fragment of `draw` whose source alpha is 0 leaves the target
/// exactly as it is: an 8-bit target (a 16-bit one is dithered and cut
/// again), blended "source alpha, one minus source alpha or one, add", and
/// nothing else written: no depth, no alpha (the PSP's stencil), no logic
/// op. Fog, colour doubling and a separate specular colour only change the
/// source's colour, which factor 0 drops. An alpha or stencil test can only
/// kill the fragment, which keeps the target too.
pub fn keeps_target(frame: &Frame, draw: &Draw) -> bool {
    let target = (draw.flags & draw_flags::TARGET_FORMAT_MASK) >> draw_flags::TARGET_FORMAT_SHIFT;
    let writes_depth = draw.tests & test_flags::DEPTH_TEST != 0 && draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0;
    let (source, destination, equation) = (draw.blend & 0xF, (draw.blend >> 4) & 0xF, (draw.blend >> 8) & 7);
    draw.flags & draw_flags::BLEND != 0
        && draw.flags & draw_flags::DITHER == 0
        && target == 0
        && draw.blend & BLEND_ENABLED != 0
        && draw.blend & (BLEND_FIX_B_ALPHA | BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY) == 0
        && equation == Equation::Add as u32
        && source == Factor::SourceAlpha as u32
        && (destination == Factor::OneMinusSourceAlpha as u32 || destination == Factor::One as u32)
        && draw.tests & test_flags::LOGIC_OP == 0
        && !writes_depth
        && frame.stencil_state_of(draw).is_none_or(|state| state.write().is_none())
}

/// True if a fragment with alpha 0 leaves the target as it was: no depth
/// (or stencil) write, and blending that weights the source by its alpha
/// and keeps the destination (factor 1 - source alpha or 1, added; alpha
/// blends the same way). Not a dithered draw (16-bit targets): the blend
/// gives the target's colour, but the GE adds the dither value before it
/// cuts, which moves many values by a step; a rejected fragment isn't
/// written at all (Monster Hunter Freedom's character select: the
/// texels around the letters of its text). A test that only rejects alpha 0 then needs no
/// discard: the fragments it throws away change nothing. Worth it: the
/// discard program costs the GPU (2026-11-10, MTX race, `ALPHA_SHADER` 0:
/// ~30 ms per frame with it, ~14-18 without); a discarding draw can't
/// use the PowerVR GPU's early hidden-surface removal.
pub fn rejecting_zero_changes_nothing(draw: &Draw) -> bool {
    let writes_depth = draw.tests & test_flags::DEPTH_TEST != 0 && draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0;
    let blend = draw.blend;
    let destination = (blend >> 4) & 0xF;
    !writes_depth
        && draw.flags & draw_flags::DITHER == 0
        && draw.tests & test_flags::STENCIL_TEST == 0
        && blend & BLEND_ENABLED != 0
        && (blend >> 8) & 7 == 0 // add
        && blend & 0xF == 4 // source alpha
        && (destination == 5 || destination == 1) // one minus source alpha, one
}

/// The GE's alpha test of `tests` (`test_flags`) on a fragment of alpha
/// `alpha`: both sides ANDed with the mask, then compared (0 never, 1
/// always, 2 equal, 3 not equal, 4 less, 5 less or equal, 6 greater, 7
/// greater or equal; ppsspp-ref GPU/Software/DrawPixel.cpp
/// AlphaTestPassed). Without a test every alpha passes.
pub fn alpha_test_passes(tests: u32, alpha: u8) -> bool {
    if tests & test_flags::ALPHA_TEST == 0 {
        return true;
    }
    let mask = (tests >> test_flags::ALPHA_MASK_SHIFT) & 0xFF;
    let (value, reference) = (alpha as u32 & mask, (tests >> test_flags::ALPHA_REFERENCE_SHIFT) & mask);
    match (tests >> test_flags::ALPHA_FUNCTION_SHIFT) & 7 {
        0 => false,
        1 => true,
        2 => value == reference,
        3 => value != reference,
        4 => value < reference,
        5 => value <= reference,
        6 => value > reference,
        _ => value >= reference,
    }
}

/// True if a fragment of `draw` with alpha 0 fails its alpha test: the GE
/// writes nothing for it then, no colour, depth or stencil (DrawPixel.cpp
/// DrawSinglePixel, the `return` after AlphaTestPassed).
pub fn rejects_zero(draw: &Draw) -> bool {
    !alpha_test_passes(draw.tests, 0)
}

/// True if the alpha test of `tests` may fail some alpha: not without a test,
/// "always", or ">=" a reference of 0 (Need for Speed leaves that on).
pub fn alpha_test_can_fail(tests: u32) -> bool {
    let reference = (tests >> test_flags::ALPHA_REFERENCE_SHIFT) & (tests >> test_flags::ALPHA_MASK_SHIFT) & 0xFF;
    let function = (tests >> test_flags::ALPHA_FUNCTION_SHIFT) & 7;
    tests & test_flags::ALPHA_TEST != 0 && function != 1 && (function != 7 || reference != 0)
}

/// True if the alpha test of `tests` fails every alpha from `lowest` to
/// `highest`: the alphas an untextured draw's fragments can have when its
/// vertices' alphas lie there (Gouraud between them, or the provoking
/// vertex's). The GE then writes nothing for any fragment of the draw: the
/// test comes before stencil, depth, blend, dither and the write
/// (DrawPixel.cpp DrawSinglePixel, the `return` after AlphaTestPassed), so
/// the draw can be left out. Not the same as a source alpha of 0 under a
/// normal blend (what the fast untextured programs stand on): into a
/// 16-bit target that still adds the dither and cuts again. Phantasy Star
/// Portable's character creator draws a full-screen white quad of alpha 0,
/// dithered, "alpha > 0": drawn, it took the whole screen ~4 levels darker.
pub fn alpha_test_rejects_all(tests: u32, lowest: u8, highest: u8) -> bool {
    tests & test_flags::ALPHA_TEST != 0 && (lowest..=highest).all(|alpha| !alpha_test_passes(tests, alpha))
}

/// True if a raw vertex whose own alpha is 0 ends up with alpha 0 under
/// colour rules `colors` (`RawColors::color`: lit without lights
/// ((2 x 0 + 1)(2a + 1)) >> 10 = 0, doubled 0; not the texture function
/// "replace" with the texture's alpha, not a draw made opaque). The rules
/// take the alpha by itself, so one colour of alpha 0 answers for all. Lit
/// by the GPU's lights: no (their alpha is not looked at here).
pub fn raw_zero_stays_zero(colors: &RawColors) -> bool {
    colors.rules[0] != lighting::LIGHTS && colors.color(Some(0x00FF_FFFF)) >> 24 == 0
}

/// The alphas of raw vertices of one format, back to back in `bytes` (the
/// draw's window: vertex 0 at the start).
#[derive(Clone, Copy)]
pub struct RawAlphas<'a> {
    bytes: &'a [u8],
    stride: usize,
    /// The byte holding the alpha's bits, from the vertex's start, and its mask.
    at: usize,
    mask: u8,
}

impl<'a> RawAlphas<'a> {
    /// None where no vertex can have alpha 0 or it isn't the vertex's own:
    /// no colour (the material's), 565 (opaque), morphed vertices (their
    /// colours are mixed).
    pub fn new(format: VertexFormat, bytes: &'a [u8]) -> Option<Self> {
        if format.morph_count() != 1 {
            return None;
        }
        let layout = format.layout();
        let color = layout.color_offset? as usize;
        // The alpha's bits, little endian: 5551 bit 15, 4444 bits 12..15, 8888 the fourth byte.
        let (at, mask) = match format.color_format_bits() {
            5 => (color + 1, 0x80),
            6 => (color + 1, 0xF0),
            7 => (color + 3, 0xFF),
            _ => return None,
        };
        let stride = layout.size as usize;
        (stride > at).then_some(Self { bytes, stride, at, mask })
    }

    /// One vertex's size in bytes.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The same vertices' alphas in `bytes` (a copy of some of them: vertex
    /// 0 at its start).
    pub fn over<'b>(&self, bytes: &'b [u8]) -> RawAlphas<'b> {
        RawAlphas { bytes, stride: self.stride, at: self.at, mask: self.mask }
    }

    /// True if vertex number `vertex` has alpha 0 (a vertex outside the
    /// bytes: no).
    #[inline]
    pub fn is_zero(&self, vertex: u16) -> bool {
        self.bytes.get(vertex as usize * self.stride + self.at).is_some_and(|byte| byte & self.mask == 0)
    }
}

/// What a cull left: how many indices it wrote, and the triangles kept and
/// left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Culled {
    pub indices: usize,
    pub kept: u32,
    pub culled: u32,
}

/// The triangles of triangle list `list` without those whose three corners
/// all are `zero`, written to `out` in their order. None if none goes (the
/// list stays as it is) or `out` is shorter than the list.
pub fn cull_list(list: &[u16], zero: impl FnMut(u16) -> bool, out: &mut [u16]) -> Option<Culled> {
    cull_list_by(list, true, zero, |a, b, c| *a && *b && *c, out)
}

/// `cull_list` with what is read of each corner (`corner`, e.g. its alpha
/// and texture coordinates: `Corner`) and which triangles go (`gone`). A
/// corner the triangle before had is not read again with `once` (a strip
/// written out as a list names each of its vertices three times).
pub fn cull_list_by<C: Copy>(list: &[u16], once: bool, mut corner: impl FnMut(u16) -> C, mut gone: impl FnMut(&C, &C, &C) -> bool, out: &mut [u16]) -> Option<Culled> {
    if out.len() < list.len() {
        return None;
    }
    let (mut indices, mut culled) = (0, 0);
    let mut last: Option<([u16; 3], [C; 3])> = None;
    for triangle in list.chunks_exact(3) {
        let triangle = [triangle[0], triangle[1], triangle[2]];
        let mut read = |index: u16| match &last {
            Some(([a, _, _], corners)) if *a == index => corners[0],
            Some(([_, b, _], corners)) if *b == index => corners[1],
            Some(([_, _, c], corners)) if *c == index => corners[2],
            _ => corner(index),
        };
        let corners = [read(triangle[0]), read(triangle[1]), read(triangle[2])];
        last = once.then_some((triangle, corners));
        if gone(&corners[0], &corners[1], &corners[2]) {
            culled += 1;
        } else {
            out[indices..indices + 3].copy_from_slice(&triangle);
            indices += 3;
        }
    }
    (culled > 0).then_some(Culled { indices, kept: (indices / 3) as u32, culled })
}

/// Triangle-strip runs (`[type, count, first vertex]` each, all strips:
/// `frame::stitched_strip_count`) as one triangle strip, like
/// `frame::stitched_strip`, without the triangles whose three corners all
/// are `zero`: the others in their order, each with the winding it had.
///
/// A strip turns every second triangle around, so a stretch of kept
/// triangles that began at triangle k of its run must begin at a place of
/// k's parity. Stretches are joined as the runs are: the last index before
/// the join and the first after it repeated (the first once more where the
/// parity asks for it; a strip that begins with an odd stretch begins with
/// its first index twice). Every triangle across a join has a repeated
/// corner and draws nothing.
///
/// None if no triangle goes (the draw's strip stays as it is) or the result
/// doesn't fit `out` (single kept triangles between left-out ones take up
/// to six indices each: where that is longer than the strip was, the cull
/// isn't worth its vertices).
pub fn cull_strip_runs(runs: &[u16], zero: impl FnMut(u16) -> bool, out: &mut [u16]) -> Option<Culled> {
    cull_strip_runs_by(runs, zero, |a, b, c| *a && *b && *c, out)
}

/// `cull_strip_runs` with what is read of each corner (`corner`, once per
/// vertex) and which triangles go (`gone`, given the corners in the run's
/// order: k, k + 1, k + 2).
pub fn cull_strip_runs_by<C>(runs: &[u16], mut corner: impl FnMut(u16) -> C, mut gone: impl FnMut(&C, &C, &C) -> bool, out: &mut [u16]) -> Option<Culled> {
    let (mut length, mut kept, mut culled) = (0usize, 0u32, 0u32);
    // Appends the stretch of triangles `first..=last` of the run starting at vertex `base`.
    let mut append = |length: &mut usize, base: u16, first: u16, last: u16| -> Option<()> {
        let start = base.wrapping_add(first);
        let joins = match *length {
            0 => (first & 1) as usize,
            before => 2 + ((before + first as usize) & 1),
        };
        let count = (last - first) as usize + 3;
        let end = *length + joins + count;
        if end > out.len() {
            return None;
        }
        if *length > 0 {
            out[*length] = out[*length - 1];
            out[*length + 1..*length + joins].fill(start);
        } else {
            out[..joins].fill(start);
        }
        for (k, slot) in out[*length + joins..end].iter_mut().enumerate() {
            *slot = start.wrapping_add(k as u16);
        }
        *length = end;
        Some(())
    };
    for run in runs.chunks_exact(3).filter(|run| run[1] >= 3) {
        let (count, base) = (run[1], run[2]);
        // The corners of triangle k are vertices k, k + 1, k + 2 of the run.
        let (mut corner_0, mut corner_1) = (corner(base), corner(base.wrapping_add(1)));
        // The first triangle of the stretch of kept ones being gathered.
        let mut open = None;
        for k in 0..count - 2 {
            let corner_2 = corner(base.wrapping_add(k + 2));
            let goes = gone(&corner_0, &corner_1, &corner_2);
            (corner_0, corner_1) = (corner_1, corner_2);
            if goes {
                culled += 1;
                if let Some(first) = open.take() {
                    append(&mut length, base, first, k - 1)?;
                }
            } else {
                kept += 1;
                open.get_or_insert(k);
            }
        }
        if let Some(first) = open {
            append(&mut length, base, first, count - 3)?;
        }
    }
    (culled > 0).then_some(Culled { indices: length, kept, culled })
}

/// What a cull reads of a triangle corner: whether its alpha is 0 (false
/// where the draw's alphas aren't known) and its texture coordinates in
/// 1/16 texels of the draw's texture (`TexelTest::corner`; `UNKNOWN` where
/// they aren't known). Integers: the box of three corners then takes no
/// float compares, each of which stalls the Cortex-A9 on `vmrs` (God of
/// War's light streaks: ~1.6 ms a frame of the display thread with floats).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Corner {
    pub zero: bool,
    pub u: i32,
    pub v: i32,
}

impl Corner {
    /// Texture coordinates not known (or not finite, or far outside the
    /// texture): the triangle is kept.
    pub const UNKNOWN: i32 = i32::MIN;

    /// A corner whose alpha is (`zero`) or isn't 0, coordinates unknown.
    pub const fn alpha_only(zero: bool) -> Corner {
        Corner { zero, u: Self::UNKNOWN, v: Self::UNKNOWN }
    }
}

/// Coordinates beyond this many 1/16 texels (64 times the largest texture
/// across) count as unknown: the casts stay in range, and the GPU's floats
/// there are not ours to predict.
const FIXED_LIMIT: i32 = 64 * 512 * 16;

/// `value` (0..1 across the texture) times `scale` (16 x its size) as an
/// integer, cut toward zero (at most 1/16 texel off); `Corner::UNKNOWN` for
/// NaN, infinities and values past `FIXED_LIMIT`. No float compare: the
/// NaN test looks at the bits, and the cast saturates.
#[inline]
fn to_fixed(value: f32, scale: f32) -> i32 {
    let product = value * scale;
    let fixed = product as i32;
    let not_finite = product.to_bits() & 0x7FFF_FFFF >= 0x7F80_0000;
    if not_finite || fixed <= -FIXED_LIMIT || fixed >= FIXED_LIMIT {
        Corner::UNKNOWN
    } else {
        fixed
    }
}

/// Triangles that sample only transparent texels: a fragment's alpha is
/// (p + 1) t >> 8 (`GeShade`) with the filtered texel's alpha t, and t is 0
/// where every texel the filter reads has alpha 0 (the GE's filter, the
/// GPU's bilinear and the gather all weigh texels: zeros give zero; the
/// renderer draws every texture function as "modulate", the others folded
/// into the vertex colour, and textures whose alpha is ignored are decoded
/// opaque). Between three corners the texture coordinates stay inside
/// their box (perspective weighs them by positive weights; clipping makes
/// corners on the edges), so the texels such a triangle reads lie in the
/// box widened by the filter: nearest texel floor(u w), or the two around
/// u w - 0.5. One texel more on each side covers rounding (the corners cut
/// to 1/16 texel, the GE filter program's own steps of 1/16, float
/// interpolation).
///
/// Only for draws without mip levels (one texture level, `texture::TexelMask`).
/// Made once per draw (`new`): its rows of visible cells make a triangle's
/// test a few bit operations per row of cells (~1 KiB: not `Copy`).
#[derive(Clone)]
pub struct TexelTest<'a> {
    mask: &'a crate::texture::TexelMask,
    /// The texture's size in texels, log2.
    size_shift: [u8; 2],
    linear: bool,
    clamp: [bool; 2],
    /// Per row of cells: bit c set if cell c of it holds a raw value that is
    /// not transparent (the mask has at most 32 columns).
    visible: [u32; crate::texture::MASK_CELLS],
}

impl<'a> TexelTest<'a> {
    /// The test for a draw whose texture has `mask`, `transparent` the raw
    /// values that are transparent (`TexelMask::used` bits: for 4-bit index
    /// textures the indices whose palette entry has alpha 0,
    /// `TexelMask::DIRECT_TRANSPARENT` for the others), the texture's size
    /// log2, its filter and clamping.
    pub fn new(mask: &'a crate::texture::TexelMask, transparent: u16, size_shift: [u8; 2], linear: bool, clamp: [bool; 2]) -> Self {
        let mut visible = [0u32; crate::texture::MASK_CELLS];
        let columns = 1usize << mask.grid_shift[0];
        for (row, cells) in visible.iter_mut().zip(mask.cells().chunks_exact(columns)) {
            *row = cells.iter().enumerate().fold(0, |bits, (column, &used)| bits | ((used & !transparent != 0) as u32) << column);
        }
        Self { mask, size_shift, linear, clamp, visible }
    }

    /// True if some cell of the texture holds only transparent values (else
    /// no triangle can go).
    pub fn any_transparent(&self) -> bool {
        let full = column_bits(0, (1 << self.mask.grid_shift[0]) - 1, self.mask.grid_shift[0]);
        self.visible[..1 << self.mask.grid_shift[1]].iter().any(|&row| row != full)
    }

    /// A corner with alpha `zero` (or not) and texture coordinates `uv`
    /// (0..1 across the texture; None: unknown) as `gone` reads it.
    #[inline]
    pub fn corner(&self, zero: bool, uv: Option<[f32; 2]>) -> Corner {
        match uv {
            Some([u, v]) => Corner {
                zero,
                u: to_fixed(u, (16u32 << self.size_shift[0]) as f32),
                v: to_fixed(v, (16u32 << self.size_shift[1]) as f32),
            },
            None => Corner::alpha_only(zero),
        }
    }

    /// The corner that is vertex number `vertex` of `bytes`: `corner` of
    /// `uvs`' coordinates, worked out side by side.
    #[inline(always)]
    pub fn raw_corner(&self, zero: bool, uvs: &RawUv, bytes: &[u8], vertex: u16) -> Corner {
        let size = [(16u32 << self.size_shift[0]) as f32, (16u32 << self.size_shift[1]) as f32];
        match uvs.fixed(bytes, vertex, size) {
            Some([u, v]) => Corner { zero, u, v },
            None => Corner::alpha_only(zero),
        }
    }

    /// True if a triangle with these corners (`corner`) reads only texels
    /// of alpha 0.
    #[inline]
    pub fn gone(&self, a: &Corner, b: &Corner, c: &Corner) -> bool {
        let Some((first_column, last_column)) = self.cells(0, [a.u, b.u, c.u]) else { return false };
        let Some((first_row, last_row)) = self.cells(1, [a.v, b.v, c.v]) else { return false };
        let columns = column_bits(first_column, last_column, self.mask.grid_shift[0]);
        let rows = 1i32 << self.mask.grid_shift[1];
        let (first_row, count) = if last_row - first_row + 1 >= rows { (0, rows) } else { (first_row, last_row - first_row + 1) };
        (0..count).all(|k| self.visible[((first_row + k) & (rows - 1)) as usize] & columns == 0)
    }

    /// The cells (first, last; may run past the grid: they wrap) that the
    /// texels read along axis `axis` (0: u) fall into, from the corners'
    /// coordinates in 1/16 texels. (All below `FIXED_LIMIT`, 2^19: 32 bits do.)
    #[inline]
    fn cells(&self, axis: usize, values: [i32; 3]) -> Option<(i32, i32)> {
        let (low, high) = (values[0].min(values[1]).min(values[2]), values[0].max(values[1]).max(values[2]));
        // (`UNKNOWN` is the smallest number there is.)
        if low == Corner::UNKNOWN {
            return None;
        }
        let size = 1i32 << self.size_shift[axis];
        // Texels: `>> 4` is the floor of a 1/16 value; linear reads the two
        // around x - 0.5 (8/16), nearest the one at x; one texel of margin more.
        let (first, last) = if self.linear { (((low - 8) >> 4) - 1, ((high - 8) >> 4) + 2) } else { ((low >> 4) - 1, (high >> 4) + 1) };
        let (first, last) = if self.clamp[axis] {
            (first.clamp(0, size - 1), last.clamp(0, size - 1))
        } else if last - first + 1 >= size {
            (0, size - 1)
        } else {
            (first, last)
        };
        let shift = self.mask.cell_shift[axis];
        Some((first >> shift, last >> shift))
    }
}

/// The columns `first..=last` of a row of `1 << shift` cells (at most 32;
/// they wrap) as bits.
#[inline]
fn column_bits(first: i32, last: i32, shift: u8) -> u32 {
    let count = 1i32 << shift;
    let bits = |from: i32, to: i32| (u32::MAX << from) & (u32::MAX >> (31 - to));
    if last - first + 1 >= count {
        return bits(0, count - 1);
    }
    let (from, to) = (first & (count - 1), last & (count - 1));
    if from <= to {
        bits(from, to)
    } else {
        bits(from, count - 1) | bits(0, to)
    }
}

/// The texture coordinates of raw vertices as the raw vertex programs work
/// them out: the raw values (8 or 16 bits unsigned, or floats) times the
/// scale and plus the offset of `raw_blocks::raw_uv` (the GE's texture
/// scale and offset, 1/128 or 1/32768 for integers), 0..1 across the
/// texture.
#[derive(Clone, Copy)]
pub struct RawUv {
    stride: usize,
    at: usize,
    kind: u32,
    uv: [f32; 4],
}

impl RawUv {
    /// None where the coordinates aren't the vertex's own in this way: none
    /// in the format, morphed vertices, texgen from the normal. Other texgen draws that go raw take their
    /// texgen's scale and offset (`raw_blocks::raw_uv_of`).
    pub fn new(format: VertexFormat, camera: &crate::frame::RawCamera, colors: &crate::frame::RawColors) -> Option<Self> {
        if format.morph_count() != 1 || format.0 & 3 == 0 || colors.texgen_from_normal() {
            return None;
        }
        let layout = format.layout();
        let at = layout.texcoord_offset? as usize;
        let stride = layout.size as usize;
        let kind = format.0 & 3;
        let bytes = [0, 2, 4, 8][kind as usize];
        (stride >= at + bytes).then(|| Self { stride, at, kind, uv: crate::raw_blocks::raw_uv_of(camera, format, colors) })
    }

    /// One vertex's size in bytes.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The texture coordinates of vertex number `vertex` of `bytes` (vertex 0
    /// at its start); None outside the bytes.
    #[inline]
    pub fn uv(&self, bytes: &[u8], vertex: u16) -> Option<[f32; 2]> {
        let at = vertex as usize * self.stride + self.at;
        let raw = match self.kind {
            1 => bytes.get(at..at + 2).map(|b| [b[0] as f32, b[1] as f32])?,
            2 => bytes.get(at..at + 4).map(|b| [u16::from_le_bytes([b[0], b[1]]) as f32, u16::from_le_bytes([b[2], b[3]]) as f32])?,
            _ => bytes.get(at..at + 8).map(|b| [f32::from_le_bytes([b[0], b[1], b[2], b[3]]), f32::from_le_bytes([b[4], b[5], b[6], b[7]])])?,
        };
        Some([raw[0] * self.uv[0] + self.uv[2], raw[1] * self.uv[1] + self.uv[3]])
    }

    /// `uv` times `size` as `to_fixed` takes it: whole 1/16 texels,
    /// `Corner::UNKNOWN` where that isn't known.
    #[cfg(not(target_arch = "arm"))]
    fn fixed(&self, bytes: &[u8], vertex: u16, size: [f32; 2]) -> Option<[i32; 2]> {
        self.uv(bytes, vertex).map(|[u, v]| [to_fixed(u, size[0]), to_fixed(v, size[1])])
    }

    /// The same bits with NEON: u and v side by side, and one transfer to the
    /// integer side for both instead of four (each stalls the Cortex-A9).
    /// Whole numbers that lie inside `FIXED_LIMIT` are those whose float does,
    /// as the limit is whole; a NaN is not below it.
    #[cfg(target_arch = "arm")]
    #[inline(always)]
    fn fixed(&self, bytes: &[u8], vertex: u16, size: [f32; 2]) -> Option<[i32; 2]> {
        use core::arch::arm::*;
        let at = vertex as usize * self.stride + self.at;
        let bytes = bytes.get(at..at + [0, 2, 4, 8][self.kind as usize & 3])?;
        // Safe: NEON (the target has it) on values; the loads read `bytes`, as long as the kind says.
        unsafe {
            let raw = match self.kind {
                1 => vcvt_f32_u32(vset_lane_u32::<1>(bytes[1] as u32, vdup_n_u32(bytes[0] as u32))),
                2 => {
                    let both = (bytes.as_ptr() as *const u32).read_unaligned();
                    vcvt_f32_u32(vset_lane_u32::<1>(both >> 16, vdup_n_u32(both & 0xFFFF)))
                }
                _ => {
                    let both = (bytes.as_ptr() as *const [u32; 2]).read_unaligned();
                    vreinterpret_f32_u32(vset_lane_u32::<1>(both[1], vdup_n_u32(both[0])))
                }
            };
            let uv = vadd_f32(vmul_f32(raw, vld1_f32(self.uv.as_ptr())), vld1_f32(self.uv.as_ptr().add(2)));
            let product = vmul_f32(uv, vld1_f32(size.as_ptr()));
            let inside = vclt_f32(vabs_f32(product), vdup_n_f32(FIXED_LIMIT as f32));
            let fixed = vbsl_s32(inside, vcvt_s32_f32(product), vdup_n_s32(Corner::UNKNOWN));
            // (Both at once: VMOV r, r, d.)
            let both = vget_lane_u64::<0>(vreinterpret_u64_s32(fixed));
            Some([both as u32 as i32, (both >> 32) as u32 as i32])
        }
    }
}

/// Which raw draws are worth reading for their alphas.
///
/// A raw draw's vertices are in PSP RAM (`draw_flags::RAW_PSP_RAM`), which
/// is not cached (a single load costs ~0.8 us under load), or in the raw
/// arena, cold on the display thread. Reading the alphas of God of War's
/// ~45 blended draws cost the display thread 3.1-3.5 ms a frame
/// (2026-11-26), and half of those draws have no such triangle at all. So a
/// draw (`key`: its vertices' PSP address, or its texture's for one in the
/// arena, and its index count) that lost next to none is asked again only
/// some frames later; one that lost some is read every frame, since its
/// alphas may change. The memo only decides whether a draw is read: what is
/// left out is always decided from the bytes of the frame drawn.
pub struct Memo {
    entries: [MemoEntry; Memo::SLOTS],
}

#[derive(Clone, Copy)]
struct MemoEntry {
    address: u32,
    indices: u32,
    /// Frames to let pass before the draw is read again.
    wait: u8,
}

impl Memo {
    /// Sets of `WAYS` entries (draws whose keys fall into one set); only
    /// waiting draws take an entry. (One entry per key threw God of War's
    /// ~45 draws out of each other's places: a third of them were read
    /// every frame.)
    const SETS: usize = 32;
    const WAYS: usize = 4;
    const SLOTS: usize = Self::SETS * Self::WAYS;
    /// A draw is worth reading every frame if at least one in `WORTH` of
    /// its triangles went. No more than that can be asked: the CPU cannot
    /// tell how large they are on the screen (two glow draws of God of
    /// War's title lose ~25 of ~300 triangles each, 2 ms of GPU time;
    /// counting only draws that lose many, its cloud layer's ~800, kept
    /// 7.2 of the title's 9.2 ms).
    const WORTH: u32 = 16;
    /// The frames a draw not worth it waits: `MIN_WAIT` and up to 31 more,
    /// by its address, so that a scene's draws don't all come back in the
    /// same frame.
    const MIN_WAIT: u8 = 24;

    pub const fn new() -> Self {
        Self { entries: [MemoEntry { address: 0, indices: 0, wait: 0 }; Self::SLOTS] }
    }

    fn hash(address: u32) -> u32 {
        address.wrapping_mul(0x9E37_79B1)
    }

    /// The entries of the set `address` falls into.
    fn set(&mut self, address: u32) -> &mut [MemoEntry] {
        let first = (Self::hash(address) >> 27) as usize * Self::WAYS; // the top 5 bits: `SETS`
        &mut self.entries[first..first + Self::WAYS]
    }

    /// True if the draw with key `address` and `indices` indices is to be
    /// read now; false (and one frame less to wait) while it waits.
    pub fn due(&mut self, address: u32, indices: u32) -> bool {
        match self.set(address).iter_mut().find(|entry| entry.wait > 0 && entry.address == address && entry.indices == indices) {
            Some(entry) => {
                entry.wait -= 1;
                false
            }
            None => true,
        }
    }

    /// What reading that draw gave: `culled` triangles left out, `kept` not.
    pub fn note(&mut self, address: u32, indices: u32, culled: u32, kept: u32) {
        let worth = culled.saturating_mul(Self::WORTH) >= culled.saturating_add(kept).max(1);
        let wait = if worth { 0 } else { Self::MIN_WAIT + ((Self::hash(address) >> 12) & 31) as u8 };
        let set = self.set(address);
        // Its own entry, else a free one (nobody waiting in it), else the one closest to its next read.
        let own = set.iter().position(|entry| entry.address == address && entry.indices == indices);
        let free = || set.iter().position(|entry| entry.wait == 0);
        let soonest = || (0..set.len()).min_by_key(|&k| set[k].wait).unwrap_or(0);
        match own {
            Some(place) => set[place].wait = wait,
            None if worth => {}
            None => {
                let place = free().unwrap_or_else(soonest);
                set[place] = MemoEntry { address, indices, wait };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::Blend;
    use crate::command::primitive::TRIANGLE_STRIP;
    use crate::frame::{ge_blend_term, stitched_strip, stitched_strip_count};
    use crate::raw_vertex::replace;

    /// "Can't fail" is never said of a test that fails an alpha.
    #[test]
    fn alpha_tests_that_cant_fail_pass_every_alpha() {
        for (function, reference, mask) in (0..8).flat_map(|f| [0, 1, 0x0F, 0x80, 0xFF].map(|r| (f, r))).flat_map(|(f, r)| [0, 0x0F, 0xF0, 0xFF].map(|m| (f, r, m))) {
            let tests = test_flags::ALPHA_TEST | function << test_flags::ALPHA_FUNCTION_SHIFT | reference << test_flags::ALPHA_REFERENCE_SHIFT | mask << test_flags::ALPHA_MASK_SHIFT;
            assert!(alpha_test_can_fail(tests) || (0..=255).all(|alpha| alpha_test_passes(tests, alpha)), "{tests:08x}");
        }
        assert!(!alpha_test_can_fail(0xFF00_7123) && alpha_test_can_fail(0xFF00_6123) && !alpha_test_can_fail(0x20));
    }

    #[test]
    fn a_source_of_alpha_0_keeps_the_target_in_the_ges_blend() {
        for source in 0..=255 {
            for target in 0..=255 {
                // Normal: source x alpha + target x (255 - alpha); additive: source x alpha + target x 255.
                assert_eq!(ge_blend_term(source, 0) + ge_blend_term(target, 255 - 0), target, "source {source}, target {target}");
                assert_eq!((ge_blend_term(source, 0) + ge_blend_term(target, 255)).min(255), target);
            }
        }
    }

    #[test]
    fn a_vertex_alpha_of_0_gives_a_fragment_alpha_of_0() {
        // GeShade: (p + 1) t >> 8 with the vertex alpha p and the texel's t.
        for texel in 0..=255u32 {
            assert_eq!(((0 + 1) * texel) >> 8, 0);
        }
    }

    fn blended(source: Factor, destination: Factor, equation: Equation) -> Draw {
        Draw {
            flags: draw_flags::TEXTURED | draw_flags::BLEND | draw_flags::FOG | draw_flags::DOUBLE_COLOR,
            blend: Blend { equation, source, destination, ..Blend::ALPHA }.pack(),
            tests: test_flags::DEPTH_TEST | test_flags::DEPTH_WRITE_DISABLED | test_flags::ALPHA_TEST,
            ..Default::default()
        }
    }

    #[test]
    fn normal_and_additive_blends_that_write_only_colour_keep_the_target() {
        let frame = crate::frame::new_boxed_frame();
        let normal = blended(Factor::SourceAlpha, Factor::OneMinusSourceAlpha, Equation::Add);
        assert!(keeps_target(&frame, &normal));
        assert!(keeps_target(&frame, &blended(Factor::SourceAlpha, Factor::One, Equation::Add)));
        // Other factors and equations: the source's term or the target's is not the identity.
        assert!(!keeps_target(&frame, &blended(Factor::One, Factor::OneMinusSourceAlpha, Equation::Add)));
        assert!(!keeps_target(&frame, &blended(Factor::SourceAlpha, Factor::Zero, Equation::Add)));
        assert!(!keeps_target(&frame, &blended(Factor::SourceAlpha, Factor::OneMinusSourceColor, Equation::Add)));
        assert!(!keeps_target(&frame, &blended(Factor::SourceAlpha, Factor::One, Equation::Subtract)));
        assert!(!keeps_target(&frame, &blended(Factor::SourceAlpha, Factor::One, Equation::Min)));
        // Not blended.
        assert!(!keeps_target(&frame, &Draw { flags: normal.flags & !draw_flags::BLEND, ..normal }));
        assert!(!keeps_target(&frame, &Draw { blend: normal.blend & !BLEND_ENABLED, ..normal }));
        // A 16-bit target (cut again, dithered) or dither.
        for format in [draw_flags::TARGET_565, draw_flags::TARGET_5551, draw_flags::TARGET_4444] {
            assert!(!keeps_target(&frame, &Draw { flags: normal.flags | format << draw_flags::TARGET_FORMAT_SHIFT, ..normal }));
        }
        assert!(!keeps_target(&frame, &Draw { flags: normal.flags | draw_flags::DITHER, ..normal }));
        // Depth written, the alpha written, FIX B, alpha only, a logic op.
        assert!(!keeps_target(&frame, &Draw { tests: test_flags::DEPTH_TEST, ..normal }));
        for bit in [BLEND_WRITES_ALPHA, BLEND_FIX_B_ALPHA, BLEND_ALPHA_ONLY] {
            assert!(!keeps_target(&frame, &Draw { blend: normal.blend | bit, ..normal }));
        }
        assert!(!keeps_target(&frame, &Draw { tests: normal.tests | test_flags::LOGIC_OP, ..normal }));
        // No depth test at all: nothing written either.
        assert!(keeps_target(&frame, &Draw { tests: 0, ..normal }));
    }

    #[test]
    fn a_dithered_draw_keeps_its_test_against_alpha_0() {
        use crate::frame::quantize_like_the_ge;
        // Blended with alpha 0 the target's colour comes out, but the GE adds
        // the dither value before it cuts: 10 of 31 under -4 becomes 9, 20
        // under +3 becomes 21. Without dither the cut leaves it.
        let widened = |value: i32| value << 3 | value >> 2;
        assert_ne!(quantize_like_the_ge(widened(10), -4, 5) as i32, widened(10));
        assert_ne!(quantize_like_the_ge(widened(20), 3, 5) as i32, widened(20));
        for value in 0..32 {
            assert_eq!(quantize_like_the_ge(widened(value), 0, 5) as i32, widened(value));
        }
        for destination in [Factor::OneMinusSourceAlpha, Factor::One] {
            let draw = blended(Factor::SourceAlpha, destination, Equation::Add);
            assert!(rejecting_zero_changes_nothing(&draw));
            for format in [draw_flags::TARGET_565, draw_flags::TARGET_5551, draw_flags::TARGET_4444] {
                let cut = Draw { flags: draw.flags | format << draw_flags::TARGET_FORMAT_SHIFT, ..draw };
                assert!(rejecting_zero_changes_nothing(&cut));
                assert!(!rejecting_zero_changes_nothing(&Draw { flags: cut.flags | draw_flags::DITHER, ..cut }));
            }
        }
    }

    #[test]
    fn an_alpha_test_failed_by_every_vertex_alpha_draws_nothing() {
        let test = |function: u32, reference: u32, mask: u32| {
            test_flags::ALPHA_TEST
                | function << test_flags::ALPHA_FUNCTION_SHIFT
                | reference << test_flags::ALPHA_REFERENCE_SHIFT
                | mask << test_flags::ALPHA_MASK_SHIFT
        };
        // Phantasy Star Portable's character creator: a white quad of alpha
        // 0, dithered into 565, "alpha > 0" with depth ">=" (Draw::tests
        // ff006703): the GE writes none of it.
        assert_eq!(test(6, 0, 0xFF) | test_flags::DEPTH_TEST | 7 << test_flags::DEPTH_FUNCTION_SHIFT, 0xFF00_6703);
        assert!(alpha_test_rejects_all(0xFF00_6703, 0, 0));
        assert!(!alpha_test_rejects_all(0xFF00_6703, 0, 1));
        assert!(!alpha_test_rejects_all(0xFF00_6703, 255, 255));
        // No test, "always": everything passes; "never": nothing does.
        assert!(!alpha_test_rejects_all(0, 0, 0));
        // `rejects_zero`: Phantasy Star Portable's title layers ("alpha > 0"
        // into 5551, dithered, depth written); not without a test or one that
        // passes 0 (">= 0", "always").
        let layer = Draw { blend: BLEND_ENABLED | 4 | 1 << 4, tests: 0xFF00_6703, ..Draw::default() };
        assert!(rejects_zero(&layer));
        assert!([test_flags::DEPTH_TEST, 0xFF00_7703, 0xFF00_1703].iter().all(|&tests| !rejects_zero(&Draw { tests, ..layer })));
        assert!(!alpha_test_rejects_all(test(1, 0, 0xFF), 0, 0));
        assert!(alpha_test_rejects_all(test(0, 0, 0xFF), 0, 255));
        // ">= 128" of alphas 0..127, both ends; "< 64" of 64..255.
        assert!(alpha_test_rejects_all(test(7, 128, 0xFF), 0, 127));
        assert!(!alpha_test_rejects_all(test(7, 128, 0xFF), 0, 128));
        assert!(alpha_test_rejects_all(test(4, 64, 0xFF), 64, 255));
        assert!(!alpha_test_rejects_all(test(4, 64, 0xFF), 63, 255));
        // "== 16" under mask F0: 5..15 are all 0 there; 31 is 16.
        assert!(alpha_test_rejects_all(test(2, 0x10, 0xF0), 5, 15));
        assert!(!alpha_test_rejects_all(test(2, 0x10, 0xF0), 5, 31));
        // "!= 0" passes only what the mask keeps above 0.
        assert!(alpha_test_rejects_all(test(3, 0, 0x80), 0, 127));
        assert!(!alpha_test_rejects_all(test(3, 0, 0x80), 0, 128));
        // Every alpha against the plain compare.
        for function in 0..8 {
            for alpha in 0..=255u8 {
                let passes = alpha_test_passes(test(function, 100, 0xFF), alpha);
                let expected = match function {
                    0 => false,
                    1 => true,
                    2 => alpha == 100,
                    3 => alpha != 100,
                    4 => alpha < 100,
                    5 => alpha <= 100,
                    6 => alpha > 100,
                    _ => alpha >= 100,
                };
                assert_eq!(passes, expected, "function {function} alpha {alpha}");
                assert_eq!(alpha_test_rejects_all(test(function, 100, 0xFF), alpha, alpha), !expected);
            }
        }
    }

    #[test]
    fn raw_rules_that_keep_an_alpha_of_0() {
        let plain = RawColors { material: [255.0; 4], ..Default::default() };
        assert!(raw_zero_stays_zero(&plain));
        // Lit without lights: ((2 x 0 + 1)(2a + 1)) >> 10 = 0 for every ambient alpha.
        for lit in [lighting::VERTEX_MATERIAL] {
            let colors = RawColors { ambient: [255.0; 4], rules: [lit, 0.0, 0.0, 0.0], ..plain };
            assert!(raw_zero_stays_zero(&colors));
        }
        // The material's alpha instead of the vertex's, lights, opaque, replace with the texture's alpha.
        assert!(!raw_zero_stays_zero(&RawColors { ambient: [255.0; 4], rules: [lighting::MATERIAL, 0.0, 0.0, 0.0], ..plain }));
        assert!(!raw_zero_stays_zero(&RawColors { rules: [lighting::LIGHTS, 0.0, 0.0, 0.0], ..plain }));
        assert!(!raw_zero_stays_zero(&RawColors { rules: [0.0, 1.0, 0.0, 0.0], ..plain }));
        assert!(!raw_zero_stays_zero(&RawColors { rules: [0.0, 0.0, replace::ALL, 0.0], ..plain }));
        // Replace keeping the vertex alpha, doubled alpha, FIX A (colour only): 0 stays.
        assert!(raw_zero_stays_zero(&RawColors { rules: [0.0, 0.0, replace::RGB, 1.0], ..plain }));
        assert!(raw_zero_stays_zero(&RawColors { scale: [128.0, 128.0, 128.0, 1.0], ..plain }));
        // And whatever the rules say for alpha 0 they say for every colour with it.
        for rgb in [0x00_0000, 0x12_3456, 0xFF_FFFF] {
            assert_eq!(plain.color(Some(rgb)) >> 24, 0);
        }
    }

    /// Vertex format bits: texture coordinates 16-bit (2), colour `color` (bits 2..4), position float (3 << 7).
    fn format(color: u32) -> VertexFormat {
        VertexFormat(2 | color << 2 | 3 << 7)
    }

    #[test]
    fn raw_alphas_read_each_colour_format() {
        for (color, zero, some) in [(7u32, 0x00FF_FFFFu32, 0x0100_0000u32), (6, 0x0FFF, 0x1000), (5, 0x7FFF, 0x8000)] {
            let format = format(color);
            let layout = format.layout();
            let (stride, at) = (layout.size as usize, layout.color_offset.unwrap() as usize);
            let mut bytes = vec![0xAAu8; 3 * stride];
            for (vertex, value) in [zero, some, zero].into_iter().enumerate() {
                let field = &mut bytes[vertex * stride + at..];
                if color == 7 {
                    field[..4].copy_from_slice(&value.to_le_bytes());
                } else {
                    field[..2].copy_from_slice(&(value as u16).to_le_bytes());
                }
            }
            let alphas = RawAlphas::new(format, &bytes).unwrap();
            assert_eq!([0, 1, 2, 3].map(|vertex| alphas.is_zero(vertex)), [true, false, true, false], "colour format {color}");
            // A copy of vertices 1 and 2 alone.
            assert_eq!(alphas.stride(), stride);
            let copy = alphas.over(&bytes[stride..]);
            assert_eq!([0, 1, 2].map(|vertex| copy.is_zero(vertex)), [false, true, false]);
            // What the decoder makes of the same bytes.
            assert_eq!(crate::opaque_source::lowest_vertex_alpha(format, &bytes[..stride]), Some(0));
            assert_ne!(crate::opaque_source::lowest_vertex_alpha(format, &bytes[stride..2 * stride]), Some(0));
        }
        // No colour, 565 (no alpha), morphed vertices: nothing to tell.
        assert!(RawAlphas::new(format(0), &[0; 64]).is_none());
        assert!(RawAlphas::new(format(4), &[0; 64]).is_none());
        assert!(RawAlphas::new(VertexFormat(format(7).0 | 1 << 18), &[0; 64]).is_none());
    }

    #[test]
    fn a_list_loses_its_zero_triangles() {
        let zero = |vertex: u16| vertex < 4;
        let list = [0, 1, 2, 2, 3, 4, 1, 2, 3, 7, 8, 9];
        let mut out = [0u16; 12];
        assert_eq!(cull_list(&list, zero, &mut out), Some(Culled { indices: 6, kept: 2, culled: 2 }));
        assert_eq!(out[..6], [2, 3, 4, 7, 8, 9]);
        // Nothing to leave out; no room.
        assert_eq!(cull_list(&[2, 3, 4], zero, &mut out), None);
        assert_eq!(cull_list(&list, zero, &mut out[..11]), None);
        // All of them.
        assert_eq!(cull_list(&[0, 1, 2, 3, 2, 1], zero, &mut out), Some(Culled { indices: 0, kept: 0, culled: 2 }));
    }

    /// A triangle strip's triangles as the GPU draws them (every second one
    /// turned around), without those with a repeated corner.
    fn strip_triangles(strip: &[u16]) -> Vec<[u16; 3]> {
        strip
            .windows(3)
            .enumerate()
            .map(|(i, w)| if i % 2 == 0 { [w[0], w[1], w[2]] } else { [w[1], w[0], w[2]] })
            .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
            .collect()
    }

    /// Culls `runs` with `zero` (with room for any result) and checks the
    /// result against the stitched strip's triangles without the zero ones;
    /// returns it.
    fn check_strip(runs: &[u16], zero: impl Fn(u16) -> bool + Copy) -> Option<Culled> {
        let whole: Vec<u16> = stitched_strip(runs).collect();
        assert_eq!(stitched_strip_count(runs).unwrap_or(0) as usize, whole.len());
        let mut out = vec![0xFFFFu16; 6 * whole.len() + 8];
        let result = cull_strip_runs(runs, zero, &mut out);
        let all = strip_triangles(&whole);
        let wanted: Vec<[u16; 3]> = all.iter().copied().filter(|t| !t.iter().all(|&vertex| zero(vertex))).collect();
        if let Some(culled) = result {
            assert_eq!(strip_triangles(&out[..culled.indices]), wanted, "runs {runs:?}");
            assert_eq!(culled.kept as usize, wanted.len());
            assert_eq!((culled.kept + culled.culled) as usize, all.len());
            assert!(culled.culled > 0);
        }
        result
    }

    #[test]
    fn a_strip_loses_its_zero_triangles_and_keeps_the_windings() {
        let strip = |count: u16, base: u16| [TRIANGLE_STRIP as u16, count, base];
        // One run of 10 vertices (8 triangles); zero vertices 0..=4: triangles 0, 1, 2 go.
        let runs = strip(10, 0);
        assert_eq!(check_strip(&runs, |v| v <= 4), Some(Culled { indices: 1 + 7, kept: 5, culled: 3 }));
        // Triangles 0 and 1 go: the rest begins at an even triangle, no extra index.
        assert_eq!(check_strip(&runs, |v| v <= 3), Some(Culled { indices: 8, kept: 6, culled: 2 }));
        // The middle goes: two stretches and a join. Of two indices where the
        // second stretch's first triangle (5, odd) lands at an odd place by
        // itself (5 + 2), of three where it doesn't (triangle 5 after 6 + 2).
        assert_eq!(check_strip(&runs, |v| (3..=6).contains(&v)), Some(Culled { indices: 5 + 2 + 5, kept: 6, culled: 2 }));
        assert_eq!(check_strip(&runs, |v| (4..=7).contains(&v)), Some(Culled { indices: 6 + 2 + 4, kept: 6, culled: 2 }));
        assert_eq!(check_strip(&runs, |v| (4..=6).contains(&v)), Some(Culled { indices: 6 + 3 + 5, kept: 7, culled: 1 }));
        // The end goes; everything goes; nothing goes.
        assert_eq!(check_strip(&runs, |v| v >= 6), Some(Culled { indices: 8, kept: 6, culled: 2 }));
        assert_eq!(check_strip(&runs, |_| true), Some(Culled { indices: 0, kept: 0, culled: 8 }));
        assert_eq!(check_strip(&runs, |_| false), None);
        // Several runs (one without a triangle), every pattern of zero vertices in turn.
        let runs: Vec<u16> = [strip(5, 0), strip(2, 5), strip(4, 7), strip(7, 11), strip(3, 18)].concat();
        let mut culled_some = 0;
        for pattern in 0u32..1 << 21 {
            if pattern % 7 != 0 && pattern.count_ones() < 12 {
                continue; // a seventh of them, and all the dense ones
            }
            if check_strip(&runs, |v| pattern >> v & 1 != 0).is_some() {
                culled_some += 1;
            }
        }
        assert!(culled_some > 1000);
    }

    #[test]
    fn the_memo_lets_a_draw_without_zero_triangles_wait() {
        let mut memo = Memo::new();
        let (sky, effect) = (0x0912_3400, 0x09AB_CD00);
        // Nothing known: read.
        assert!(memo.due(sky, 114));
        assert!(memo.due(effect, 63));
        // The sky lost half its triangles: read every frame.
        memo.note(sky, 114, 400, 420);
        // The effect lost one of a hundred: it waits 24..55 frames, then is read again.
        memo.note(effect, 63, 1, 99);
        let mut waited = 0;
        while !memo.due(effect, 63) {
            waited += 1;
            assert!(memo.due(sky, 114));
        }
        assert!((24..=55).contains(&waited), "waited {waited}");
        // Read again and nothing still: waits again. Then it has some: every frame.
        memo.note(effect, 63, 0, 101);
        assert!(!memo.due(effect, 63));
        memo.note(effect, 63, 25, 275);
        assert!(memo.due(effect, 63) && memo.due(effect, 63));
        // One in twenty: not worth it. One in sixteen is.
        memo.note(effect, 63, 5, 95);
        assert!(!memo.due(effect, 63));
        memo.note(effect, 63, 10, 150);
        assert!(memo.due(effect, 63));
        // Another draw at the address (another index count): read at once.
        memo.note(effect, 63, 0, 101);
        assert!(memo.due(effect, 64));
        // Draws falling into one set wait side by side (four of them); a fifth takes
        // the place of one of the others, which is then read again.
        let set_of = |address: u32| Memo::hash(address) >> 27;
        let same: Vec<u32> = (0..u32::MAX).map(|k| 0x0800_0000 + 4 * k).filter(|&a| set_of(a) == set_of(effect)).take(5).collect();
        let mut memo = Memo::new();
        for &address in &same[..4] {
            memo.note(address, 30, 0, 10);
        }
        assert!(same[..4].iter().all(|&address| !memo.due(address, 30)));
        memo.note(same[4], 30, 0, 10);
        assert!(!memo.due(same[4], 30));
        assert_eq!(same[..4].iter().filter(|&&address| memo.due(address, 30)).count(), 1);
        // A draw worth reading takes no entry.
        let mut memo = Memo::new();
        memo.note(sky, 114, 400, 420);
        assert!(memo.entries.iter().all(|entry| entry.wait == 0 && entry.address == 0));
    }

    #[test]
    fn a_cull_that_needs_more_indices_than_the_strip_is_not_made() {
        // 13 vertices, 11 triangles; zero vertices 3 4 5 and 9 10 11: triangles 3 and 9 go,
        // and three stretches with two joins need more than 13 indices.
        let runs = [TRIANGLE_STRIP as u16, 13, 0];
        let zero = |v: u16| (3..=5).contains(&v) || (9..=11).contains(&v);
        let mut out = [0u16; 13];
        assert_eq!(cull_strip_runs(&runs, zero, &mut out), None);
        // With room it is right.
        let mut out = [0u16; 32];
        let culled = cull_strip_runs(&runs, zero, &mut out).unwrap();
        assert_eq!((culled.kept, culled.culled), (9, 2));
        let whole: Vec<u16> = stitched_strip(&runs).collect();
        let wanted: Vec<[u16; 3]> = strip_triangles(&whole).into_iter().filter(|t| !t.iter().all(|&v| zero(v))).collect();
        assert_eq!(strip_triangles(&out[..culled.indices]), wanted);
    }

    /// A 4-bit index texture `width` x `height`, row by row: index 0
    /// (transparent) but for index 5 in columns 0..=2 and index 9 at (100, 20).
    fn streak_texture(width: u16, height: u16, swizzled: bool) -> (crate::frame::TextureDescriptor, Vec<u8>) {
        let index = |x: usize, y: usize| if x <= 2 { 5u8 } else if (x, y) == (100, 20) { 9 } else { 0 };
        let row = width as usize / 2;
        let mut data = vec![0u8; row * height as usize];
        for y in 0..height as usize {
            for x in 0..width as usize {
                let at = if swizzled { (y / 8) * (row / 16) * 128 + (x / 2 / 16) * 128 + (y % 8) * 16 + (x / 2) % 16 } else { y * row + x / 2 };
                data[at] |= index(x, y) << (4 * (x & 1));
            }
        }
        let texture = crate::frame::TextureDescriptor {
            address: 0x0900_0000,
            buffer_width: width as u32,
            width,
            height,
            format: crate::texture::format::CLUT4,
            swizzled: swizzled as u8,
            flags: 0,
            clut_format: 0,
            palette_offset: 0,
            palette_word_count: 0,
            palette_hash: 0,
        };
        (texture, data)
    }

    #[test]
    fn a_texel_mask_holds_which_indices_each_cell_has() {
        let (texture, data) = streak_texture(256, 32, false);
        let mask = crate::texture::texel_mask(&data, &texture).unwrap();
        // 8x8 cells, 32 across, 4 down.
        assert_eq!((mask.cell_shift, mask.grid_shift), ([3, 3], [5, 2]));
        assert!((0..4).all(|row| mask.used[row * 32] == 1 << 0 | 1 << 5));
        assert_eq!(mask.used[2 * 32 + 12], 1 << 0 | 1 << 9); // (100, 20)
        assert_eq!(mask.cells().len(), 128);
        assert_eq!(mask.cells().iter().filter(|&&used| used == 1).count(), 128 - 4 - 1);
        // Swizzled the same.
        let (swizzled, data) = streak_texture(256, 32, true);
        assert_eq!(crate::texture::texel_mask(&data, &swizzled), Some(mask));
        // Too big, 8-bit indices, ignored alpha: none.
        let (big, data) = streak_texture(512, 128, false);
        assert_eq!(crate::texture::texel_mask(&data, &big), None);
        let (mut eight, data) = streak_texture(256, 32, false);
        eight.format = crate::texture::format::CLUT8;
        assert_eq!(crate::texture::texel_mask(&data, &eight), None);
        let (mut ignored, data) = streak_texture(256, 32, false);
        ignored.flags = crate::frame::texture_flags::IGNORE_ALPHA;
        assert_eq!(crate::texture::texel_mask(&data, &ignored), None);
    }

    #[test]
    fn a_triangle_whose_texture_box_holds_only_transparent_texels_goes() {
        let (texture, data) = streak_texture(256, 32, false);
        let mask = crate::texture::texel_mask(&data, &texture).unwrap();
        let test = |linear: bool, clamp: [bool; 2]| TexelTest::new(&mask, 1 << 0, [8, 5], linear, clamp);
        let gone = |test: &TexelTest, a: (f32, f32), b: (f32, f32), c: (f32, f32)| {
            let corner = |(x, y): (f32, f32)| test.corner(false, Some([x / 256.0, y / 32.0]));
            test.gone(&corner(a), &corner(b), &corner(c))
        };
        let linear = test(true, [false, false]);
        // Columns 20..60: only index 0.
        assert!(gone(&linear, (20.0, 1.0), (60.0, 1.0), (40.0, 30.0)));
        // Near the streak at columns 0..2 (cells of 8: its cell ends at 7): the box reaches it.
        assert!(!gone(&linear, (9.0, 1.0), (60.0, 1.0), (40.0, 30.0)));
        assert!(gone(&linear, (18.0, 1.0), (60.0, 1.0), (40.0, 30.0)));
        // Repeat: u just below 1 filters from column 0 too.
        assert!(!gone(&linear, (250.0, 1.0), (255.9, 1.0), (252.0, 30.0)));
        assert!(gone(&test(true, [true, false]), (230.0, 1.0), (255.9, 1.0), (240.0, 30.0)));
        // Nearest is narrower: 255.9 reads column 255 (and the margin 254..=0 wraps to the streak).
        assert!(!gone(&test(false, [false, false]), (230.0, 1.0), (255.9, 1.0), (240.0, 30.0)));
        assert!(gone(&test(false, [false, false]), (200.0, 1.0), (247.0, 1.0), (240.0, 7.0)));
        // The texel at (100, 20).
        assert!(!gone(&linear, (90.0, 10.0), (110.0, 10.0), (100.0, 25.0)));
        // A box as wide as the texture, or coordinates far out: everything.
        assert!(!gone(&linear, (20.0, 1.0), (300.0, 1.0), (40.0, 30.0)));
        assert!(!gone(&linear, (20.0, 1.0), (1.0e9, 1.0), (40.0, 30.0)));
        assert!(!gone(&linear, (f32::NAN, 1.0), (60.0, 1.0), (40.0, 30.0)));
        // Index 5 transparent too: the streak goes with it.
        let both = TexelTest::new(&mask, 1 << 0 | 1 << 5, [8, 5], true, [false, false]);
        assert!(gone(&both, (0.0, 1.0), (60.0, 1.0), (40.0, 30.0)));
    }

    #[test]
    fn a_corner_without_a_finite_texture_coordinate_keeps_the_triangle() {
        // Regression: `f32::min` / `max` pass a NaN over, so a NaN
        // corner dropped out of the box and a triangle over the streak counted as
        // transparent. Every corner, both axes, NaN and infinities.
        let (texture, data) = streak_texture(256, 32, false);
        let mask = crate::texture::texel_mask(&data, &texture).unwrap();
        let test = TexelTest::new(&mask, 1 << 0, [8, 5], true, [false, false]);
        // Without the bad corner the box lies in transparent texels only.
        let fine = [[20.0 / 256.0, 1.0 / 32.0], [60.0 / 256.0, 1.0 / 32.0], [40.0 / 256.0, 30.0 / 32.0]];
        let corners = |uvs: [[f32; 2]; 3]| uvs.map(|uv| test.corner(false, Some(uv)));
        let [a, b, c] = corners(fine);
        assert!(test.gone(&a, &b, &c));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e9, -1.0e9] {
            for at in 0..3 {
                for axis in 0..2 {
                    let mut uvs = fine;
                    uvs[at][axis] = bad;
                    let [a, b, c] = corners(uvs);
                    assert!(!test.gone(&a, &b, &c), "{bad} at corner {at}, axis {axis}");
                }
            }
        }
        // Unknown coordinates (`alpha_only`) keep it too.
        let [a, b, _] = corners(fine);
        assert!(!test.gone(&a, &b, &Corner::alpha_only(false)));
    }

    #[test]
    fn the_rows_of_visible_cells_answer_as_the_cells_themselves() {
        // Random masks, transparent sets and boxes (wrapping, clamped, past the
        // ends): `gone` by its bit rows against `TexelMask::transparent_cells`.
        let mut seed = 0x1234_5678u32;
        let mut next = |n: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % n
        };
        for (width, height) in [(256u16, 32u16), (64, 64), (8, 256), (128, 16)] {
            let (texture, _) = streak_texture(width, height, false);
            let mut data = vec![0u8; width as usize * height as usize / 2];
            for byte in data.iter_mut() {
                *byte = if next(8) == 0 { (next(16) | next(16) << 4) as u8 } else { 0 };
            }
            let mask = crate::texture::texel_mask(&data, &texture).unwrap();
            for _ in 0..2000 {
                let transparent = 1 | (next(0x10000) as u16 & next(0x10000) as u16);
                let (linear, clamp) = (next(2) == 1, [next(3) == 0, next(3) == 0]);
                let size_shift = [width.trailing_zeros() as u8, height.trailing_zeros() as u8];
                let test = TexelTest::new(&mask, transparent, size_shift, linear, clamp);
                let mut uv = |n: u32| (next(n) as f32 - n as f32 / 4.0) / (n as f32 / 2.0);
                let corners = [0, 1, 2].map(|_| test.corner(false, Some([uv(400), uv(400)])));
                let reference = match (test.cells(0, corners.map(|c| c.u)), test.cells(1, corners.map(|c| c.v))) {
                    (Some(columns), Some(rows)) => mask.transparent_cells((columns.0 as i64, columns.1 as i64), (rows.0 as i64, rows.1 as i64), transparent),
                    _ => false,
                };
                assert_eq!(test.gone(&corners[0], &corners[1], &corners[2]), reference, "{width}x{height} {corners:?} {transparent:x}");
            }
        }
    }

    #[test]
    fn raw_texture_coordinates_are_the_raw_programs_ones() {
        use crate::frame::{RawCamera, RawTransform};
        let camera = RawCamera { texture: [2.0, 0.5, 0.25, -0.125], ..Default::default() };
        let colors = RawColors::default();
        // u8 / u16 / float coordinates, 4444 colour, 8-bit normal, float position (God of War's 0x1b9 is the first).
        for format in [0x1B9u32, 0x1BA, 0x1BB] {
            let format = VertexFormat(format);
            let layout = format.layout();
            let raw = RawUv::new(format, &camera, &colors).unwrap();
            let stride = layout.size as usize;
            let mut bytes = vec![0u8; 3 * stride];
            for (k, vertex) in bytes.chunks_exact_mut(stride).enumerate() {
                let at = layout.texcoord_offset.unwrap() as usize;
                match format.0 & 3 {
                    1 => vertex[at..at + 2].copy_from_slice(&[17 + k as u8 * 50, 200 - k as u8]),
                    2 => {
                        vertex[at..at + 2].copy_from_slice(&(1234u16 + 9000 * k as u16).to_le_bytes());
                        vertex[at + 2..at + 4].copy_from_slice(&(65000u16 - k as u16).to_le_bytes());
                    }
                    _ => {
                        vertex[at..at + 4].copy_from_slice(&(0.3f32 + k as f32).to_le_bytes());
                        vertex[at + 4..at + 8].copy_from_slice(&(-1.7f32).to_le_bytes());
                    }
                }
            }
            let uv = crate::raw_blocks::raw_uv(&camera, format);
            for k in 0..3u16 {
                let fields = crate::raw_vertex::decode_raw(&bytes, k as usize * stride, format, &layout).unwrap();
                let clip = crate::raw_blocks::clip_vertex(&RawTransform::default(), &camera, &colors, &uv, [0.0; 3], fields.texcoord, fields.color);
                assert_eq!(raw.uv(&bytes, k), Some([clip.u, clip.v]), "format {:x} vertex {k}", format.0);
            }
            assert_eq!(raw.uv(&bytes, 3), None);
        }
        // Formats without coordinates: none.
        assert!(RawUv::new(VertexFormat(0x1B8), &camera, &colors).is_none());
        // Texgen draws gone raw: the texgen's scale and offset, not the camera's.
        let texgen = RawColors { texgen: [64.0 / 32768.0, 64.0 / 32768.0, -32.0, -32.0], texgen_source: [1.0, 0.0, 0.0, 0.0], ..colors };
        let format = VertexFormat(0x1BA);
        let at = format.layout().texcoord_offset.unwrap() as usize;
        let mut bytes = vec![0u8; format.layout().size as usize];
        bytes[at..at + 4].copy_from_slice(&[0x00, 0x40, 0x00, 0x20]); // 16384, 8192
        assert_eq!(RawUv::new(format, &camera, &texgen).unwrap().uv(&bytes, 0), Some([0.0, -16.0]));
    }

    #[test]
    fn the_cull_reads_each_strip_vertex_once_and_tests_whole_triangles() {
        // A strip of 6 vertices (4 triangles); triangle k goes if k is 1 or 2.
        let runs = [TRIANGLE_STRIP as u16, 6, 10];
        let mut reads = 0;
        let mut out = [0u16; 32];
        let culled = cull_strip_runs_by(
            &runs,
            |v| {
                reads += 1;
                v
            },
            |a, _, _| *a == 11 || *a == 12,
            &mut out,
        )
        .unwrap();
        assert_eq!(reads, 6);
        assert_eq!((culled.kept, culled.culled), (2, 2));
        let whole: Vec<u16> = stitched_strip(&runs).collect();
        let wanted: Vec<[u16; 3]> = strip_triangles(&whole).into_iter().enumerate().filter(|(k, _)| *k != 1 && *k != 2).map(|(_, t)| t).collect();
        assert_eq!(strip_triangles(&out[..culled.indices]), wanted);
        // A list by triangles.
        let list = [0u16, 1, 2, 3, 4, 5, 6, 7, 8];
        let culled = cull_list_by(&list, true, |v| v, |a, b, c| a + b + c == 12, &mut out).unwrap();
        assert_eq!(&out[..culled.indices], &[0, 1, 2, 6, 7, 8]);
    }

    /// Bits for bits what `corner` makes of `uv` (on the Pi too: NEON there).
    #[test]
    fn a_raw_corner_is_the_corner_of_its_coordinates() {
        let (texture, data) = streak_texture(256, 32, false);
        let mask = crate::texture::texel_mask(&data, &texture).unwrap();
        let test = TexelTest::new(&mask, 1, [8, 5], true, [false, false]);
        let floats = [0.0f32, -0.0, 0.5, 1.0, 127.99, 128.0, 128.01, -128.0, -128.01, 2047.9, 2048.0, -2048.0, 1.0e-40, 1.0e20, -1.0e20, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        for uv in [[1.0f32, 1.0, 0.0, 0.0], [1.0 / 128.0, 1.0 / 32768.0, 0.25, -3.7], [-900.0, 1.0e30, 0.1, f32::NAN]] {
            let mut bytes = Vec::new();
            for (k, a) in floats.iter().enumerate() {
                bytes.extend(a.to_le_bytes());
                bytes.extend(floats[(k * 5 + 1) % floats.len()].to_le_bytes());
            }
            bytes.extend((0..=255u8).flat_map(|b| [b, b.wrapping_mul(37)]));
            for (kind, size) in [(1u32, 2usize), (2, 4), (3, 8)] {
                let uvs = RawUv { stride: size, at: 0, kind, uv };
                for vertex in 0..(bytes.len() / size) as u16 + 1 {
                    for zero in [false, true] {
                        assert_eq!(test.raw_corner(zero, &uvs, &bytes, vertex), test.corner(zero, uvs.uv(&bytes, vertex)), "{uv:?} kind {kind} vertex {vertex}");
                    }
                }
            }
        }
    }

    /// Each vertex read once, and the same triangles left out.
    #[test]
    fn a_strip_written_out_reads_no_corner_twice_in_a_row() {
        let list = [0u16, 1, 2, 2, 1, 3, 2, 3, 4, 7, 7, 8, 8, 9, 10];
        let mut asked = Vec::new();
        let mut out = [0u16; 15];
        let culled = cull_list_by(&list, true, |v| { asked.push(v); v }, |a, b, c| a + b + c == 9, &mut out).unwrap();
        assert_eq!(asked, [0, 1, 2, 3, 4, 7, 7, 8, 9, 10]);
        assert_eq!((culled.culled, &out[..culled.indices]), (1, &[0, 1, 2, 2, 1, 3, 7, 7, 8, 8, 9, 10][..]));
        let mut again = [0u16; 15];
        assert_eq!(cull_list_by(&list, false, |v| v, |a, b, c| a + b + c == 9, &mut again), Some(culled));
        assert_eq!(again, out);
    }
}
