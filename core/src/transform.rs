//! 3D draws: from the game's coordinates to screen pixels, on the CPU.
//!
//! Without through mode the GE transforms every vertex (PPSSPP: `TransformUnit`,
//! `SoftwareTransform`):
//!
//! 1. world, view and projection matrices turn the position into clip
//!    coordinates (x, y, z, w);
//! 2. the viewport turns x / w and y / w into screen pixels:
//!    `screen = center + scale * clip / w`;
//! 3. the screen offset (OFFSET_X / OFFSET_Y, in 1/16 pixels) is subtracted,
//!    which places the result in the framebuffer.
//!
//! Before step 2, triangles are clipped against the near plane (z = -w):
//! a vertex just in front of the camera has w close to 0, and dividing by it
//! threw a corner of Final Fantasy's world-map haze 38000 pixels away, a
//! triangle covering the whole screen.
//!
//! We do the same and hand the Vita the result like a 2D draw, plus each
//! vertex's w. With a perspective projection (Final Fantasy's world map is a
//! tilted plane seen with a 60 degree field of view) texture coordinates
//! must not be interpolated linearly across the screen, but in proportion to
//! 1 / w: the Vita's vertex program multiplies the position by w again so the
//! GPU divides it out and interpolates that way. Colours and fog are the
//! exception: the PSP interpolates them linearly on the screen (ppsspp-ref
//! GPU/Software/Rasterizer.cpp, "Color interpolation is not perspective
//! corrected on the PSP"; fog "through the depth plane, like Gouraud color").
//! The vertex programs hand them over times w (w in vFog.y) and the fragment
//! programs divide by the interpolated w, which undoes the perspective.
//! Monster Hunter Freedom bakes its ground light and shadow edges into vertex
//! colours of large ground triangles: with perspective they came out up to
//! 4 levels brighter.
//!
//! Skinning (vertices with weights): before step 1, the position is
//! replaced by the sum of `weight[i] * bone[i] * position` over the vertex's
//! weights, the bones being 8 more 4x3 matrices (PPSSPP: the skinning in
//! `VertexDecoder` and `TransformUnit`). MTX Mototrax draws its whole
//! stadium and rider this way, mostly with a single weight of 1 (the bone
//! matrix then simply places that piece).
//!
//! Texture coordinates of 3D draws come out as fractions of the texture size
//! (after the texture scale and offset), not texels.
//!
//! Fog (FOG_ENABLE) is worked out per vertex as in PPSSPP: the fog factor
//! `(view-space z + FOG_END) * FOG_SCALE`, cut to the GE's 8 bits per vertex
//! (`ge_fog_factor`), is interpolated linearly across the triangle on the
//! screen, where 1 keeps the colour and 0 gives the fog colour. Final Fantasy's world map fogs the far tiles white
//! (the haze along the top of the screen).

use crate::color::lerp_rgba;
use crate::command::op;
use crate::ge_state::{float24, GeState, Matrices, BONE_COUNT, TRANSFORM_REGISTERS};
use crate::frame::{FrameVertex, GpuLights, GpuTransform, RawCamera};
use crate::lighting::{LightingRegisters, Lights, ModelLights};
use crate::near_cut::ScreenRange;
use crate::texgen_run::F4;
use crate::vertex::{Raw3d, Vertex, VertexFormat, MAX_WEIGHTS};

/// Debug `vertexfog` (default on since 2026-12-05): each vertex's fog factor
/// cut to the GE's 8 bits before it is interpolated (`ge_fog_factor`); off:
/// the factor as it is, clamped only per pixel (before).
pub static FOG_8BIT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// One vertex's fog factor as the GE keeps it, k = min(floor(256 f), 255):
/// 0 for anything with the sign bit (negative values, -0, negative NaN),
/// 255 for 1 and more, infinity and NaN (ppsspp-ref TransformCommon.h
/// `GEFogFactor`, probed: "The GE converts the fog factor to 8 bits per
/// vertex ... and interpolates that linearly in screen space"), returned as
/// k / 256. The GE walks a plane through the three k and floors it at the
/// pixel's centre (ppsspp-ref Rasterizer.cpp `ComputePlane` / `PlaneWalk`,
/// "the 8-bit fog of each vertex through the depth plane"), which the pixel's
/// floor(256 f + 0.01) gives back from k / 256 interpolated, as the vertex
/// colour's floor(255 c + 1.01) does. A triangle whose corners lie on both
/// sides of 1 is fogged between them from the clamped values: Kenka Bancho's
/// tree backdrop (corners 0.834 and 1.309) is fogged ~10 % where the
/// unclamped factor passed 1 and left it unfogged.
///
/// Not the middle of the step, (k + 1/2) / 256: between corners of
/// different k that floors a step high over half of each step (2026-12-05:
/// against the dumps' PSP pictures MHF's house 2.515 -> 2.496, FF1's world
/// map 7.139 -> 7.119 with k / 256; KB's trees the same either way).
// Out of line: once per fogged vertex on the CPU paths; inlined at its six
// callers it cost a 4 KiB page of the plugin's image.
#[inline(never)]
pub fn ge_fog_factor(f: f32) -> f32 {
    if !FOG_8BIT.load(core::sync::atomic::Ordering::Relaxed) {
        return f;
    }
    if f.is_sign_negative() {
        0.0
    } else if !(f < 255.0 / 256.0) {
        255.0 / 256.0
    } else {
        // f * 256 is exact: a power of two.
        crate::ge_math::floor(f * 256.0) * (1.0 / 256.0)
    }
}

/// A vertex after the matrices, before the viewport: clip coordinates, and
/// texture coordinates as fractions of the texture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClipVertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
    pub u: f32,
    pub v: f32,
    pub color: u32,
    /// Fog factor (see the module comment), 1 without fog.
    pub fog: f32,
}

impl ClipVertex {
    /// In front of the near plane (or on it).
    pub fn visible(&self) -> bool {
        self.z >= -self.w
    }

    /// The point `t` of the way from `self` to `other`.
    pub(crate) fn lerp(&self, other: &ClipVertex, t: f32) -> ClipVertex {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        ClipVertex {
            x: mix(self.x, other.x),
            y: mix(self.y, other.y),
            z: mix(self.z, other.z),
            w: mix(self.w, other.w),
            u: mix(self.u, other.u),
            v: mix(self.v, other.v),
            color: lerp_rgba(self.color, other.color, t),
            fog: mix(self.fog, other.fog),
        }
    }
}

/// The part of a triangle in front of the near plane: 0, 3 or 4 corners
/// (a quad when one corner was behind), in the triangle's order.
pub fn clip_triangle(triangle: &[ClipVertex; 3], out: &mut [ClipVertex; 4]) -> usize {
    let mut count = 0;
    for i in 0..3 {
        let (a, b) = (&triangle[i], &triangle[(i + 1) % 3]);
        if a.visible() {
            out[count] = *a;
            count += 1;
        }
        if a.visible() != b.visible() {
            // Where the edge crosses z = -w: (z + w) goes from one sign to the other.
            let (da, db) = (a.z + a.w, b.z + b.w);
            out[count] = a.lerp(b, da / (da - db));
            count += 1;
        }
    }
    count
}

/// What turns one draw's vertices into screen space. Worked out once per
/// draw, or reused while nothing it depends on changed (`TransformCache`).
#[derive(Clone, Copy)]
pub struct Transform {
    /// projection x view x world, 4x4, column by column.
    matrix: [f32; 16],
    /// view x world: its third row gives the view-space z for fog.
    view_world: [f32; 16],
    /// FOG_END and FOG_SCALE when fog is on.
    fog: Option<(f32, f32)>,
    viewport_scale: (f32, f32),
    /// Viewport centre minus the screen offset.
    viewport_origin: (f32, f32),
    /// The screen offset in pixels (`in_screen_range`).
    screen_offset: (f32, f32),
    /// Depth = depth_center + depth_scale * z / w (0..65535).
    depth_scale: f32,
    depth_center: f32,
    position_scale: f32,
    texcoord_scale: f32,
    texture_scale: (f32, f32),
    texture_offset: (f32, f32),
    /// Skinned draws: the bone matrices (4x3, column by column) of the
    /// format's weights; `bone_count` 0 = no skinning.
    bones: [[f32; 12]; BONE_COUNT],
    bone_count: usize,
    /// Lit draws with lights on: the lighting (`lighting::Lights`), which
    /// gives the vertex colours from their normals. Kept here because it
    /// depends on the world and view matrices too.
    pub lights: Option<Lights>,
    /// The fast path (`frame_vertex`).
    fast: FastPath,
}

/// How one draw's vertices get their lit colours (`Transform::vertex_lighting`):
/// in model space where that works (`ModelLights`: MTX's riders and bikes),
/// else `Lights::color` per vertex.
pub struct VertexLighting<'a> {
    transform: &'a Transform,
    lights: &'a Lights,
    model: Option<ModelLights>,
}

impl VertexLighting<'_> {
    /// The lit colour of a vertex from its raw fields and its normal
    /// (`None`: the format has none).
    #[inline]
    pub fn color(&self, raw: &Raw3d, normal: Option<[f32; 3]>) -> u32 {
        if let (Some(model), Some(normal)) = (&self.model, normal) {
            // One bone: a weight above 0 keeps the normal's direction.
            if self.transform.bone_count == 0 || raw.weights[0] > 0.0 {
                if let Some(color) = model.color(raw.color, normal) {
                    return color;
                }
            }
        }
        self.transform.lit_color(self.lights, raw, normal)
    }

    /// Whether every vertex of a format without normals and colours gets the
    /// same lit colour: its normal is (0, 0, 1) (`lit_color`), and no light
    /// looks at the position (all directional).
    pub fn same_without_normals(&self) -> bool {
        !self.lights.needs_position
    }
}

/// Everything per draw folded together so that a vertex goes from its raw
/// fields to the finished `FrameVertex` in one go (`Transform::frame_vertex`).
/// MTX Mototrax has ~20,000 vertices per frame; going through `Vertex`,
/// `ClipVertex` and `Vertex` again cost ~700 Vita cycles per vertex.
#[derive(Clone, Copy)]
struct FastPath {
    /// Unskinned vertices, and those of single-weight draws whose weight is
    /// exactly 1: clip = rows x (raw x, y, z, 1), with the position scale
    /// and the bone folded in. Rows as 4 numbers each (row by row, unlike
    /// the GE's matrices) for 4 dot products.
    rows: [[f32; 4]; 4],
    /// Fog factor = fog_row . (raw x, y, z, 1), with FOG_END and FOG_SCALE
    /// folded in; `None` without fog.
    fog_row: Option<[f32; 4]>,
    /// Other skinned vertices: the weighted sum of `bones` (each with the
    /// position scale folded in) applied to the raw position gives the
    /// model position, then `skinned_rows` / `skinned_fog_row` as above.
    bones: [[f32; 12]; BONE_COUNT],
    skinned_rows: [[f32; 4]; 4],
    skinned_fog_row: Option<[f32; 4]>,
    /// u = raw u * u_scale + u_offset (texture coordinate format, texture
    /// scale and offset folded together); v likewise.
    u_scale: f32,
    u_offset: f32,
    v_scale: f32,
    v_offset: f32,
    /// Frame depth = depth_center + depth_scale * z / w, already divided by 65535.
    depth_scale: f32,
    depth_center: f32,
}

/// `Transform::frame_vertex` for vertices that need no skinning, as a
/// small copy for a vertex loop (`Transform::rows`). Same numbers, same
/// order of operations, so the same results to the bit.
#[derive(Clone, Copy)]
pub struct RowTransform {
    rows: [[f32; 4]; 4],
    /// The same numbers column by column (`columns[c][r] = rows[r][c]`),
    /// for the NEON version of `clip`.
    #[cfg_attr(not(target_arch = "arm"), allow(dead_code))]
    columns: [[f32; 4]; 4],
    fog_row: Option<[f32; 4]>,
    viewport_origin: (f32, f32),
    viewport_scale: (f32, f32),
    depth_scale: f32,
    depth_center: f32,
    u_scale: f32,
    u_offset: f32,
    v_scale: f32,
    v_offset: f32,
    /// Single-weight skinned draws: the weight whose bone x weight is
    /// folded into `rows` (`Transform::weighted_rows`); vertices with
    /// another weight can't use these rows. 1.0 otherwise.
    pub weight: f32,
    /// Where the GE takes corners on the screen (`Transform::screen_range`).
    range: ScreenRange,
}

/// The four edges of the GE's screen range times w, lane by lane, over the
/// model-space position (x, y, z, 1): a position lies on the range where none
/// is below 0.
struct RangeEdges {
    columns: [F4; 4],
}

impl RangeEdges {
    /// Whether they hold every position. One minimum per edge over all of
    /// them, looked at once at the end (~5 NEON instructions a position).
    #[inline(always)]
    fn hold(&self, positions: impl Iterator<Item = [f32; 3]>) -> bool {
        let [a, b, c, d] = self.columns;
        let least = positions.fold(F4::splat(f32::MAX), |least, [x, y, z]| a.mul_n(x).mla_n(b, y).mla_n(c, z).add(d).min(least));
        least.at_or_above_zero()
    }
}

impl RowTransform {
    /// The clip-space position: rows x (x, y, z, 1), each row as
    /// ((r0 x + r1 y) + r2 z) + r3.
    #[cfg(not(target_arch = "arm"))]
    #[inline(always)]
    fn clip(&self, [x, y, z]: [f32; 3]) -> [f32; 4] {
        self.rows.map(|r| r[0] * x + r[1] * y + r[2] * z + r[3])
    }

    /// The same with NEON (PPSSPP's ARM vertex code does its matrix work
    /// with NEON too): all four rows at once as columns x x + columns x y +
    /// columns x z + column 3. ARMv7 NEON multiplies and adds with a
    /// rounding after each (VMLA is not fused), in the same order as above,
    /// so the results are the same to the bit (but for denormals, which
    /// NEON flushes to zero; the frame's hashes on the Vita and on the PC
    /// are compared).
    #[cfg(target_arch = "arm")]
    #[inline(always)]
    fn clip(&self, [x, y, z]: [f32; 3]) -> [f32; 4] {
        use core::arch::arm::{vaddq_f32, vgetq_lane_f32, vld1q_f32, vmlaq_n_f32, vmulq_n_f32};
        let c = &self.columns;
        // Safe: the Vita's Cortex-A9 has NEON (the target enables it); the
        // loads read the four floats of each column.
        unsafe {
            let mut clip = vmulq_n_f32(vld1q_f32(c[0].as_ptr()), x);
            clip = vmlaq_n_f32(clip, vld1q_f32(c[1].as_ptr()), y);
            clip = vmlaq_n_f32(clip, vld1q_f32(c[2].as_ptr()), z);
            clip = vaddq_f32(clip, vld1q_f32(c[3].as_ptr()));
            [vgetq_lane_f32(clip, 0), vgetq_lane_f32(clip, 1), vgetq_lane_f32(clip, 2), vgetq_lane_f32(clip, 3)]
        }
    }

    /// The finished vertex from the raw position and texture coordinates;
    /// `None` behind the near plane (see `Transform::frame_vertex`).
    #[inline(always)]
    pub fn apply(&self, position: [f32; 3], texcoord: [f32; 2], color: u32) -> Option<FrameVertex> {
        let [clip_x, clip_y, clip_z, clip_w] = self.clip(position);
        if !(clip_z >= -clip_w && clip_w > 0.0) {
            return None;
        }
        let [x, y, z] = position;
        let dot = |r: &[f32; 4]| r[0] * x + r[1] * y + r[2] * z + r[3];
        let over_w = 1.0 / clip_w;
        Some(FrameVertex {
            x: self.viewport_origin.0 + self.viewport_scale.0 * clip_x * over_w,
            y: self.viewport_origin.1 + self.viewport_scale.1 * clip_y * over_w,
            z: (self.depth_center + self.depth_scale * clip_z * over_w).clamp(0.0, 1.0),
            w: clip_w,
            u: texcoord[0] * self.u_scale + self.u_offset,
            v: texcoord[1] * self.v_scale + self.v_offset,
            color,
            fog: self.fog_row.as_ref().map_or(1.0, |row| ge_fog_factor(dot(row))),
        })
    }
}

impl RowTransform {
    /// What the GPU needs to do `apply` itself (`GpuTransform`, the draw's
    /// entry in `Frame::transforms`).
    pub fn gpu_transform(&self) -> GpuTransform {
        GpuTransform {
            rows: self.rows,
            fog_row: self.fog_row.unwrap_or([0.0, 0.0, 0.0, 1.0]),
            viewport: [self.viewport_origin.0, self.viewport_origin.1, self.viewport_scale.0, self.viewport_scale.1],
            depth: [self.depth_center, self.depth_scale, 0.0, 0.0],
            normal_rows: [[0.0; 4]; 3],
            light_set: [0.0; 4],
            // Always set (raw draws use it): the same rows give the same
            // entry whichever path a run takes, so neighbouring raw and old
            // runs share one (`Geometry::add_transform` checks the last).
            raw_uv: self.raw_uv(),
        }
    }

    /// Texture coordinate scale u, v and offset u, v, for raw vertices
    /// (`GpuTransform::raw_uv`: raw texture coordinates x scale + offset).
    pub fn raw_uv(&self) -> [f32; 4] {
        [self.u_scale, self.v_scale, self.u_offset, self.v_offset]
    }

    /// The texture coordinate scale and offset (u, then v) as bits: part of
    /// what a decoded vertex depends on (`vertex_cache::RunKey`).
    pub fn texcoord_bits(&self) -> [u32; 4] {
        [self.u_scale.to_bits(), self.u_offset.to_bits(), self.v_scale.to_bits(), self.v_offset.to_bits()]
    }

    /// True if every point of the model-space box `bounds` is in front of
    /// the near plane (as `model_vertex` tests a vertex). The test is linear
    /// in the position, so the box's 8 corners decide it.
    pub fn in_front(&self, bounds: &[f32; 6]) -> bool {
        (0..8).all(|corner: usize| {
            let x = bounds[if corner & 1 != 0 { 3 } else { 0 }];
            let y = bounds[if corner & 2 != 0 { 4 } else { 1 }];
            let z = bounds[if corner & 4 != 0 { 5 } else { 2 }];
            let dot = |r: &[f32; 4]| r[0] * x + r[1] * y + r[2] * z + r[3];
            let (clip_z, clip_w) = (dot(&self.rows[2]), dot(&self.rows[3]));
            clip_z >= -clip_w && clip_w > 0.0
        })
    }

    /// Whether the GE takes vertices at these model-space positions, all in
    /// front of the near plane, on its screen range: a triangle with a corner
    /// off it is thrown away whole, which the GPU can't do. `bounds`: a box
    /// around them, asked first (the four edges are linear in the position,
    /// w > 0: no divide); one sticking out: every vertex.
    pub fn on_range(&self, bounds: &[f32; 6], vertices: &[FrameVertex]) -> bool {
        let Some(edges) = self.range_edges() else {
            return true;
        };
        let corner = |k: usize| [0, 1, 2].map(|axis| bounds[if k >> axis & 1 != 0 { axis + 3 } else { axis }]);
        edges.hold((0..8).map(corner)) || edges.hold(vertices.iter().map(|v| [v.x, v.y, v.z]))
    }

    /// `on_range` without a box.
    pub fn all_on_range(&self, vertices: &[FrameVertex]) -> bool {
        self.range_edges().is_none_or(|edges| edges.hold(vertices.iter().map(|v| [v.x, v.y, v.z])))
    }

    /// The range's edges over the position; `None`: no range (`NEAR_CUT` off).
    fn range_edges(&self) -> Option<RangeEdges> {
        let ScreenRange { low, high } = self.range;
        if low[0] == f32::NEG_INFINITY {
            return None;
        }
        // Screen x = origin + scale x clip x / w, at or above `low`, below `high`.
        let ([x, y, _, w], (origin_x, origin_y), (scale_x, scale_y)) = (&self.rows, self.viewport_origin, self.viewport_scale);
        Some(RangeEdges {
            columns: core::array::from_fn(|c| {
                F4::from_lanes([
                    scale_x * x[c] - (low[0] - origin_x) * w[c],
                    scale_y * y[c] - (low[1] - origin_y) * w[c],
                    (high[0] - origin_x) * w[c] - scale_x * x[c],
                    (high[1] - origin_y) * w[c] - scale_y * y[c],
                ])
            }),
        })
    }

    /// The vertex for a draw the GPU transforms: the raw position as it is
    /// (model space; `gpu_transform` has the position scale), texture
    /// coordinates and colour as `apply` makes them. `None` where `apply`
    /// gives `None` (behind the near plane): only two of the four rows are
    /// worked out for that test.
    #[inline(always)]
    pub fn model_vertex(&self, position: [f32; 3], texcoord: [f32; 2], color: u32) -> Option<FrameVertex> {
        let [x, y, z] = position;
        let dot = |r: &[f32; 4]| r[0] * x + r[1] * y + r[2] * z + r[3];
        let (clip_z, clip_w) = (dot(&self.rows[2]), dot(&self.rows[3]));
        if !(clip_z >= -clip_w && clip_w > 0.0) {
            return None;
        }
        Some(FrameVertex {
            x,
            y,
            z,
            w: 1.0,
            u: texcoord[0] * self.u_scale + self.u_offset,
            v: texcoord[1] * self.v_scale + self.v_offset,
            color,
            fog: 1.0,
        })
    }
}

/// Row `r` of `m` x `bone` (4x4 times 4x3, both column by column, the bone
/// taken as 4x4 with (0, 0, 0, 1) as its last row): 12 multiplications.
fn folded_row(m: &[f32; 16], r: usize, bone: &[f32; 12]) -> [f32; 4] {
    let (m0, m1, m2) = (m[r], m[4 + r], m[8 + r]);
    let column = |c: usize| m0 * bone[c * 3] + m1 * bone[c * 3 + 1] + m2 * bone[c * 3 + 2];
    [column(0), column(1), column(2), column(3) + m[12 + r]]
}

impl FastPath {
    /// Filled in by `Transform::new`.
    const EMPTY: FastPath = FastPath {
        rows: [[0.0; 4]; 4],
        fog_row: None,
        bones: [[0.0; 12]; BONE_COUNT],
        skinned_rows: [[0.0; 4]; 4],
        skinned_fog_row: None,
        u_scale: 0.0,
        u_offset: 0.0,
        v_scale: 0.0,
        v_offset: 0.0,
        depth_scale: 0.0,
        depth_center: 0.0,
    };
}

/// Fog values can be infinite or NaN (24-bit floats with all exponent
/// bits); PPSSPP replaces them by +-65535.
fn finite(value: f32) -> f32 {
    if value.is_finite() {
        value
    } else if value.is_sign_negative() {
        -65535.0
    } else {
        65535.0
    }
}

/// A 4x3 matrix (4 columns of 3 rows, as the GE uploads it) row by row,
/// for dot products with (x, y, z, 1).
pub fn rows_of_4x3(m: &[f32; 12]) -> [[f32; 4]; 3] {
    core::array::from_fn(|r| [m[r], m[3 + r], m[6 + r], m[9 + r]])
}

/// A 4x3 matrix (4 columns of 3 rows) as 4x4, with (0, 0, 0, 1) as the last row.
fn widen(m: &[f32; 12]) -> [f32; 16] {
    [m[0], m[1], m[2], 0.0, m[3], m[4], m[5], 0.0, m[6], m[7], m[8], 0.0, m[9], m[10], m[11], 1.0]
}

/// a x b, a 4x4, b a 4x3 matrix (taken as 4x4 with (0, 0, 0, 1) as its last
/// row), both column by column. 48 multiplications instead of 64: this runs
/// for every skinned draw (MTX Mototrax: ~6000 per frame).
fn multiply_affine(a: &[f32; 16], b: &[f32; 12]) -> [f32; 16] {
    let mut out = [0.0; 16];
    for column in 0..4 {
        let (b0, b1, b2) = (b[column * 3], b[column * 3 + 1], b[column * 3 + 2]);
        for row in 0..4 {
            let mut value = a[row] * b0 + a[4 + row] * b1 + a[8 + row] * b2;
            if column == 3 {
                value += a[12 + row]; // the translation column times b's implicit 1
            }
            out[column * 4 + row] = value;
        }
    }
    out
}

/// What a draw's `Transform` is worked out from, copied out of the GE
/// state: the matrices, VERTEX_TYPE, the registers `TRANSFORM_REGISTERS`,
/// the format's bones and the lighting registers. The capture thread (the
/// one the game waits for in the GE sync) only copies these
/// (`TransformCache`); the recorder thread works the transform out of them
/// (`TransformBuilder`). Before 2026-11-09 the capture thread built every
/// transform itself (~1.8 ms of a ~33 ms MTX race frame, live).
#[derive(Clone, Copy)]
pub struct TransformInputs {
    format: u32,
    world: [f32; 12],
    view: [f32; 12],
    projection: [f32; 16],
    /// In the order of `TRANSFORM_REGISTERS`.
    registers: [u32; TRANSFORM_REGISTERS.len()],
    /// The format's bones (`bone_count` of them; the rest unused).
    bones: [[f32; 12]; BONE_COUNT],
    bone_count: usize,
    /// `None`: no lights (lighting off, or no light on).
    lighting: Option<LightingRegisters>,
    /// When each part last changed (`TransformCache` numbers every change):
    /// a `TransformBuilder` redoes only the parts that did.
    base_change: u32,
    bone_change: u32,
    lighting_change: u32,
    /// When the camera's part of the base last changed: the view and
    /// projection matrices and `TRANSFORM_REGISTERS`, all `raw_camera`
    /// reads. Kept when the base changed but these didn't (MTX: a new
    /// world matrix per object, the camera once per frame).
    camera_change: u32,
    /// When the lighting registers last changed (`lighting`): kept when the
    /// base changed but they didn't. With `camera_change` (the view) it
    /// names a draw's GPU light set (`Lights::gpu` reads nothing else).
    lights_change: u32,
    /// When the matrices or `TRANSFORM_REGISTERS` were last taken: the base
    /// without the format. Kept when only the format changed (MHF: once per
    /// model part); with `lights_change` it names a raw draw's transform
    /// (world, camera, light set: `raw_blocks::raw_transform`).
    matrices_change: u32,
}

impl TransformInputs {
    pub const EMPTY: TransformInputs = TransformInputs {
        format: 0,
        world: [0.0; 12],
        view: [0.0; 12],
        projection: [0.0; 16],
        registers: [0; TRANSFORM_REGISTERS.len()],
        bones: [[0.0; 12]; BONE_COUNT],
        bone_count: 0,
        lighting: None,
        base_change: 0,
        bone_change: 0,
        lighting_change: 0,
        camera_change: 0,
        lights_change: 0,
        matrices_change: 0,
    };

    /// The inputs of a draw with the current GE state in `format`, on their
    /// own (no change numbers).
    pub fn of(ge: &GeState, format: VertexFormat) -> TransformInputs {
        let mut inputs = TransformInputs::EMPTY;
        inputs.take_base(ge, format);
        inputs.take_bones(ge, format);
        inputs.lighting = LightingRegisters::of(ge);
        inputs
    }

    /// The matrices, VERTEX_TYPE and `TRANSFORM_REGISTERS`. True if the
    /// camera's part (view, projection, registers) changed, bit for bit.
    fn take_base(&mut self, ge: &GeState, format: VertexFormat) -> bool {
        let Matrices { world, view, projection, .. } = &ge.matrices;
        let same_bits = |old: &[f32], new: &[f32]| old.iter().zip(new).all(|(a, b)| a.to_bits() == b.to_bits());
        let mut camera_changed = !same_bits(&self.view, view) || !same_bits(&self.projection, projection);
        self.format = format.0;
        self.world = *world;
        self.view = *view;
        self.projection = *projection;
        for (value, &opcode) in self.registers.iter_mut().zip(&TRANSFORM_REGISTERS) {
            let register = ge.register(opcode);
            camera_changed |= *value != register;
            *value = register;
        }
        camera_changed
    }

    /// The bones the format's weights use (none without weights).
    fn take_bones(&mut self, ge: &GeState, format: VertexFormat) {
        self.bone_count = if format.has_weights() { (format.weight_count() as usize).min(BONE_COUNT) } else { 0 };
        for (index, bone) in self.bones[..self.bone_count].iter_mut().enumerate() {
            *bone = *ge.matrices.bone(index);
        }
    }

    /// Register `opcode`, one of `TRANSFORM_REGISTERS` (a constant opcode:
    /// the compiler finds its place).
    #[inline(always)]
    fn register(&self, opcode: u8) -> u32 {
        let slot = TRANSFORM_REGISTERS.iter().position(|&known| known == opcode).expect("one of TRANSFORM_REGISTERS");
        self.registers[slot]
    }

    /// Whether the draw is fogged (`Transform::has_fog`): FOG_ENABLE, never
    /// for clears.
    pub fn has_fog(&self) -> bool {
        self.register(op::FOG_ENABLE) & 1 != 0 && self.register(op::CLEAR_MODE) & 1 == 0
    }

    /// The lighting registers if lights are on (`Transform::lights` is
    /// `Some` exactly then).
    pub fn lighting(&self) -> Option<&LightingRegisters> {
        self.lighting.as_ref()
    }

    /// When the matrices, VERTEX_TYPE and registers last changed, and when
    /// the lighting did (numbers from `TransformCache`; 0 for inputs made
    /// with `of`): equal numbers, equal parts.
    pub fn changes(&self) -> (u32, u32) {
        (self.base_change, self.lighting_change)
    }

    /// When the matrices and registers were last taken and when the
    /// lighting registers last changed (`TransformCache`'s numbers; 0 for
    /// inputs made with `of`): equal numbers, equal `raw_world`,
    /// `raw_camera` and light sets. The format isn't part of them.
    pub fn raw_changes(&self) -> (u32, u32) {
        (self.matrices_change, self.lights_change)
    }

    /// When the camera's part of the base last changed (`TransformCache`'s
    /// number; 0 for inputs made with `of`): equal numbers, equal
    /// `raw_camera`.
    pub fn camera_change(&self) -> u32 {
        self.camera_change
    }

    /// When the lighting registers last changed (`TransformCache`'s number;
    /// 0 for inputs made with `of`): equal numbers, equal `lighting()`.
    pub fn lights_change(&self) -> u32 {
        self.lights_change
    }

    /// When the bones last changed (`TransformCache`'s number; 0 for inputs
    /// made with `of`).
    pub fn bone_change(&self) -> u32 {
        self.bone_change
    }

    /// The bones the format's weights use (4x3 each, column by column, as
    /// uploaded); empty without weights.
    pub fn bones(&self) -> &[[f32; 12]] {
        &self.bones[..self.bone_count]
    }

    /// The world matrix as `RawTransform::world`: its rows.
    pub fn raw_world(&self) -> [[f32; 4]; 3] {
        rows_of_4x3(&self.world)
    }

    /// The view and projection matrices and the transform registers as
    /// `RawCamera` (raw draws: the vertex program does the rest, as
    /// `Transform::rebuild` does it on the CPU).
    pub fn raw_camera(&self) -> RawCamera {
        let float = |opcode: u8| float24(self.register(opcode));
        let offset = |opcode: u8| (self.register(opcode) & 0xFFFF) as f32 / 16.0;
        let p = &self.projection;
        // Fog as `Transform::fog_row` folds it: (view z + end) x scale.
        let fog = if self.has_fog() {
            [1.0, finite(float(op::FOG_END)), finite(float(op::FOG_SCALE)), 0.0]
        } else {
            [0.0, 1.0, 1.0, 0.0]
        };
        RawCamera {
            view: rows_of_4x3(&self.view),
            projection: core::array::from_fn(|r| [p[r], p[4 + r], p[8 + r], p[12 + r]]),
            viewport: [
                float(op::VIEWPORT_X_CENTER) - offset(op::SCREEN_OFFSET_X),
                float(op::VIEWPORT_Y_CENTER) - offset(op::SCREEN_OFFSET_Y),
                float(op::VIEWPORT_X_SCALE),
                float(op::VIEWPORT_Y_SCALE),
            ],
            depth: [
                float(op::VIEWPORT_Z_CENTER) / 65535.0,
                float(op::VIEWPORT_Z_SCALE) / 65535.0,
                offset(op::SCREEN_OFFSET_X),
                offset(op::SCREEN_OFFSET_Y),
            ],
            fog,
            texture: [float(op::TEXTURE_SCALE_U), float(op::TEXTURE_SCALE_V), float(op::TEXTURE_OFFSET_U), float(op::TEXTURE_OFFSET_V)],
        }
    }

    /// The light set of a draw the GPU lights with these inputs' lights
    /// (`Lights::gpu`; `None` without lights).
    pub fn gpu_lights(&self, has_vertex_color: bool, opaque: bool) -> Option<GpuLights> {
        let registers = self.lighting.as_ref()?;
        Some(Lights::from_registers(registers, &self.world, &self.view).gpu(has_vertex_color, opaque))
    }

    /// `gpu_lights` through `cache` (the same light set; the lights' part
    /// is reused while only the material changes).
    pub fn gpu_lights_cached(&self, has_vertex_color: bool, opaque: bool, cache: &mut crate::lighting::GpuLightsCache) -> Option<GpuLights> {
        let registers = self.lighting.as_ref()?;
        Some(cache.gpu_lights(registers, &self.world, &self.view, has_vertex_color, opaque))
    }

    /// Copies these inputs into `target` with only the bones they use (the
    /// draw stream's copy of each new transform, `draw_stream`). The unused
    /// bones of `target` keep what they held; nothing reads them.
    pub fn copy_to(&self, target: &mut TransformInputs) {
        // Every field is listed: a new field must be added here too (the
        // compiler checks it, see the destructuring).
        let TransformInputs {
            format,
            world,
            view,
            projection,
            registers,
            bones,
            bone_count,
            lighting,
            base_change,
            bone_change,
            lighting_change,
            camera_change,
            lights_change,
            matrices_change,
        } = self;
        target.format = *format;
        target.world = *world;
        target.view = *view;
        target.projection = *projection;
        target.registers = *registers;
        target.bones[..*bone_count].copy_from_slice(&bones[..*bone_count]);
        target.bone_count = *bone_count;
        // Most transforms have no lights: then only `None` is written.
        target.lighting = match lighting {
            Some(lighting) => Some(*lighting),
            None => None,
        };
        target.base_change = *base_change;
        target.bone_change = *bone_change;
        target.lighting_change = *lighting_change;
        target.camera_change = *camera_change;
        target.lights_change = *lights_change;
        target.matrices_change = *matrices_change;
    }
}

/// The last draw's transform inputs (capture thread). 3D games change the
/// matrices far less often than they draw (MTX: the bones change per draw,
/// the camera once per frame), so most draws reuse them and only take
/// their bones.
///
/// Whether anything changed is told by the GE state's change counters, so a
/// draw with nothing new costs a few compares (like PPSSPP's dirty flags).
pub struct TransformCache {
    /// Updated in place. Meaningful only while `valid`.
    inputs: TransformInputs,
    valid: bool,
    /// Changes whenever `inputs` do (see `generation`).
    generation: u32,
    transform_changes: u32,
    format: u32,
    matrix_generation: u32,
    bone_generation: u32,
    lighting_changes: u32,
    /// `lighting::LIGHTS_ON` when `inputs.lighting` was taken.
    lights_on: bool,
}

impl TransformCache {
    pub const fn new() -> Self {
        TransformCache {
            inputs: TransformInputs::EMPTY,
            valid: false,
            generation: 0,
            transform_changes: 0,
            format: 0,
            matrix_generation: 0,
            bone_generation: 0,
            lighting_changes: 0,
            lights_on: false,
        }
    }

    pub fn forget(&mut self) {
        self.valid = false;
    }

    /// Changes whenever the inputs `get` returns change, so the recorder's
    /// draw stream copies them only when they are new.
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// `get` and the generation of what it returned.
    pub fn get_with_generation(&mut self, ge: &GeState, format: VertexFormat) -> (&TransformInputs, u32) {
        self.get(ge, format);
        (&self.inputs, self.generation)
    }

    /// The transform inputs for a draw with the current GE state in `format`.
    pub fn get(&mut self, ge: &GeState, format: VertexFormat) -> &TransformInputs {
        let same_base = self.valid
            && self.transform_changes == ge.transform_changes()
            && self.format == format.0
            && self.matrix_generation == ge.matrix_generation();
        if !same_base {
            self.generation = self.generation.wrapping_add(1);
            let inputs = &mut self.inputs;
            // Only the format changed (MHF's intro: ~540 of ~650 redos a
            // frame): the matrices and registers are the ones taken.
            let same_matrices = self.valid
                && self.matrix_generation == ge.matrix_generation()
                && self.transform_changes == ge.transform_changes();
            let camera_changed = if same_matrices {
                inputs.format = format.0;
                false
            } else {
                inputs.matrices_change = self.generation;
                inputs.take_base(ge, format)
            };
            inputs.take_bones(ge, format);
            // The lighting registers are the ones taken last time if none
            // changed since: not copied and compared again (76 words; MHF's
            // intro changes the format ~600 times a frame, the lighting
            // ~120 times).
            let lights_on = crate::lighting::LIGHTS_ON.load(core::sync::atomic::Ordering::Relaxed);
            let same_lighting = self.valid
                && self.lighting_changes == ge.lighting_changes()
                && self.lights_on == lights_on
                && inputs.lights_change != 0;
            if !same_lighting {
                let lighting = LightingRegisters::of(ge);
                if inputs.lighting != lighting || inputs.lights_change == 0 {
                    inputs.lights_change = self.generation;
                }
                inputs.lighting = lighting;
            }
            self.lights_on = lights_on;
            inputs.base_change = self.generation;
            inputs.bone_change = self.generation;
            inputs.lighting_change = self.generation;
            // The camera's number stays while its parts are the same bits
            // (also across `forget`: the numbers only promise equal parts).
            if camera_changed || inputs.camera_change == 0 {
                inputs.camera_change = self.generation;
            }
            self.valid = true;
        } else {
            if format.has_weights() && self.bone_generation != ge.bone_generation() {
                self.generation = self.generation.wrapping_add(1);
                self.inputs.take_bones(ge, format);
                self.inputs.bone_change = self.generation;
            }
            // A lighting register changed (MTX: the material colours between
            // draws): the inputs are new only if the lighting registers of a
            // lit draw are (unlit draws: not).
            if self.lighting_changes != ge.lighting_changes() {
                let lighting = LightingRegisters::of(ge);
                self.lights_on = crate::lighting::LIGHTS_ON.load(core::sync::atomic::Ordering::Relaxed);
                if self.inputs.lighting != lighting {
                    self.generation = self.generation.wrapping_add(1);
                    self.inputs.lighting = lighting;
                    self.inputs.lighting_change = self.generation;
                    self.inputs.lights_change = self.generation;
                }
            }
        }
        self.lighting_changes = ge.lighting_changes();
        self.transform_changes = ge.transform_changes();
        self.format = format.0;
        self.matrix_generation = ge.matrix_generation();
        self.bone_generation = ge.bone_generation();
        &self.inputs
    }
}

/// Works out transforms from their inputs (recorder thread), redoing only
/// the parts whose inputs changed since the last one (`TransformInputs`'
/// change numbers): the bones per draw, the lights when a material colour
/// changed, everything when the matrices did.
pub struct TransformBuilder {
    /// Rebuilt in place (`Transform::rebuild`): a new value moved in cost
    /// ~350 instructions of copies per new transform (1.6 KB, twice).
    transform: Transform,
    valid: bool,
    base_change: u32,
    bone_change: u32,
    lighting_change: u32,
}

impl TransformBuilder {
    pub const fn new() -> Self {
        TransformBuilder { transform: Transform::EMPTY, valid: false, base_change: 0, bone_change: 0, lighting_change: 0 }
    }

    /// The transform `inputs` give. Inputs without change numbers
    /// (`TransformInputs::of`) must not be given: they all look alike.
    pub fn build(&mut self, inputs: &TransformInputs) -> &Transform {
        if !self.valid || self.base_change != inputs.base_change {
            self.transform.rebuild(inputs);
            self.valid = true;
        } else {
            if self.bone_change != inputs.bone_change {
                self.transform.set_bones(inputs);
            }
            if self.lighting_change != inputs.lighting_change {
                self.transform.set_lights(inputs);
            }
        }
        self.base_change = inputs.base_change;
        self.bone_change = inputs.bone_change;
        self.lighting_change = inputs.lighting_change;
        &self.transform
    }

    /// Builds the next transform from scratch (after a frame was dropped or
    /// the stream cleared).
    pub fn forget(&mut self) {
        self.valid = false;
    }
}

impl Default for TransformBuilder {
    fn default() -> Self {
        TransformBuilder::new()
    }
}

impl Transform {
    /// The viewport's centre on the screen (PSP pixels, screen offset taken off).
    pub fn viewport_origin(&self) -> (f32, f32) {
        self.viewport_origin
    }

    /// A placeholder (all zero) for arrays of transforms.
    pub const EMPTY: Transform = Transform {
        matrix: [0.0; 16],
        view_world: [0.0; 16],
        fog: None,
        viewport_scale: (0.0, 0.0),
        viewport_origin: (0.0, 0.0),
        screen_offset: (0.0, 0.0),
        depth_scale: 0.0,
        depth_center: 0.0,
        position_scale: 0.0,
        texcoord_scale: 0.0,
        texture_scale: (0.0, 0.0),
        texture_offset: (0.0, 0.0),
        bones: [[0.0; 12]; BONE_COUNT],
        bone_count: 0,
        lights: None,
        fast: FastPath::EMPTY,
    };

    pub fn new(ge: &GeState, format: VertexFormat) -> Transform {
        Transform::from_inputs(&TransformInputs::of(ge, format))
    }

    pub fn from_inputs(inputs: &TransformInputs) -> Transform {
        let mut transform = Transform::EMPTY;
        transform.rebuild(inputs);
        transform
    }

    /// Makes this the transform `inputs` give, in place (`TransformBuilder`).
    /// Field by field rather than a new value: on the Vita a new `Transform`
    /// was built and then copied (memcpy of its 1.6 KB, twice, and the bone
    /// tables cleared). The bone tables keep what they held beyond
    /// `bone_count`: nothing reads them.
    pub fn rebuild(&mut self, inputs: &TransformInputs) {
        self.view_world = multiply_affine(&widen(&inputs.view), &inputs.world);
        let matrix = multiply_affine(&inputs.projection, &inputs.view);
        self.matrix = multiply_affine(&matrix, &inputs.world);
        let format = VertexFormat(inputs.format);
        let float = |opcode: u8| float24(inputs.register(opcode));
        let offset = |opcode: u8| (inputs.register(opcode) & 0xFFFF) as f32 / 16.0;
        // Fog applies to 3D draws only, never to clears.
        let fog_on = inputs.has_fog();
        self.fog = fog_on.then(|| (finite(float(op::FOG_END)), finite(float(op::FOG_SCALE))));
        self.viewport_scale = (float(op::VIEWPORT_X_SCALE), float(op::VIEWPORT_Y_SCALE));
        self.screen_offset = (offset(op::SCREEN_OFFSET_X), offset(op::SCREEN_OFFSET_Y));
        self.viewport_origin = (float(op::VIEWPORT_X_CENTER) - self.screen_offset.0, float(op::VIEWPORT_Y_CENTER) - self.screen_offset.1);
        self.depth_scale = float(op::VIEWPORT_Z_SCALE);
        self.depth_center = float(op::VIEWPORT_Z_CENTER);
        self.position_scale = format.position_scale();
        self.texcoord_scale = format.texcoord_scale();
        self.texture_scale = (float(op::TEXTURE_SCALE_U), float(op::TEXTURE_SCALE_V));
        self.texture_offset = (float(op::TEXTURE_OFFSET_U), float(op::TEXTURE_OFFSET_V));
        self.bone_count = 0;
        self.set_lights(inputs);
        self.set_base_fast_path();
        self.set_bones(inputs);
    }

    /// The lights `inputs` give (`None` without).
    fn set_lights(&mut self, inputs: &TransformInputs) {
        self.lights = inputs.lighting.as_ref().map(|registers| Lights::from_registers(registers, &inputs.world, &inputs.view));
    }

    /// The parts of the fast path that don't depend on the bones.
    fn set_base_fast_path(&mut self) {
        let scale = self.position_scale;
        // Row r of a column-by-column 4x4, with x, y, z multiplied by `scale`.
        let row = |m: &[f32; 16], r: usize, scale: f32| [m[r] * scale, m[4 + r] * scale, m[8 + r] * scale, m[12 + r]];
        let rows = |m: &[f32; 16], scale: f32| [row(m, 0, scale), row(m, 1, scale), row(m, 2, scale), row(m, 3, scale)];
        let fog_row = self.fog_row(row(&self.view_world, 2, scale));
        let skinned_fog_row = self.fog_row(row(&self.view_world, 2, 1.0));
        let fast = &mut self.fast;
        fast.rows = rows(&self.matrix, scale);
        fast.fog_row = fog_row;
        fast.skinned_rows = rows(&self.matrix, 1.0);
        fast.skinned_fog_row = skinned_fog_row;
        fast.u_scale = self.texcoord_scale * self.texture_scale.0;
        fast.u_offset = self.texture_offset.0;
        fast.v_scale = self.texcoord_scale * self.texture_scale.1;
        fast.v_offset = self.texture_offset.1;
        fast.depth_scale = self.depth_scale / 65535.0;
        fast.depth_center = self.depth_center / 65535.0;
    }

    /// The fog factor row from the view-space z row: FOG_END and FOG_SCALE folded in.
    fn fog_row(&self, view_z: [f32; 4]) -> Option<[f32; 4]> {
        self.fog.map(|(end, scale)| [view_z[0] * scale, view_z[1] * scale, view_z[2] * scale, (view_z[3] + end) * scale])
    }

    /// Takes the current bone matrices (skinned formats only). Runs for
    /// nearly every draw in MTX Mototrax (new bones before each draw, ~3000
    /// per frame), so it does only what the draw needs.
    fn set_bones(&mut self, inputs: &TransformInputs) {
        self.bone_count = inputs.bone_count;
        let scale = self.position_scale;
        for index in 0..self.bone_count {
            let bone = inputs.bones[index];
            self.bones[index] = bone;
            // The fast path's bones take the raw position: x, y, z columns scaled.
            let mut scaled = bone;
            for value in &mut scaled[..9] {
                *value *= scale;
            }
            self.fast.bones[index] = scaled;
        }
        if self.bone_count == 1 {
            // The usual case: the bone folded into the rows, for vertices
            // whose weight is exactly 1.
            let bone = self.fast.bones[0];
            self.fast.rows = [0, 1, 2, 3].map(|r| folded_row(&self.matrix, r, &bone));
            if self.fog.is_some() {
                self.fast.fog_row = self.fog_row(folded_row(&self.view_world, 2, &bone));
            }
        }
    }

    /// The fast path: a vertex from its raw fields to the frame, with
    /// `color` the colour it ends up with (texture function etc. applied).
    /// `None` if it is behind the near plane (its triangles must be cut,
    /// with `to_clip`). Gives what `to_clip`, `to_screen` and the recorder's
    /// conversion give, up to float rounding.
    #[inline(always)]
    pub fn frame_vertex(&self, raw: &Raw3d, color: u32) -> Option<FrameVertex> {
        let fast = &self.fast;
        let folded = self.bone_count == 0 || (self.bone_count == 1 && raw.weights[0] == 1.0);
        let ([x, y, z], rows, fog_row) = if folded {
            (raw.position, &fast.rows, &fast.fog_row)
        } else {
            (Self::skin_raw(fast, self.bone_count, raw), &fast.skinned_rows, &fast.skinned_fog_row)
        };
        let dot = |r: &[f32; 4]| r[0] * x + r[1] * y + r[2] * z + r[3];
        let clip_w = dot(&rows[3]);
        let clip_z = dot(&rows[2]);
        if !(clip_z >= -clip_w && clip_w > 0.0) {
            return None;
        }
        let over_w = 1.0 / clip_w;
        Some(FrameVertex {
            x: self.viewport_origin.0 + self.viewport_scale.0 * dot(&rows[0]) * over_w,
            y: self.viewport_origin.1 + self.viewport_scale.1 * dot(&rows[1]) * over_w,
            // The PSP clamps depth to 0..65535 (per pixel; per vertex here).
            z: (fast.depth_center + fast.depth_scale * clip_z * over_w).clamp(0.0, 1.0),
            w: clip_w,
            u: raw.texcoord[0] * fast.u_scale + fast.u_offset,
            v: raw.texcoord[1] * fast.v_scale + fast.v_offset,
            color,
            fog: fog_row.as_ref().map_or(1.0, |row| ge_fog_factor(dot(row))),
        })
    }

    /// `frame_vertex` with `texgen`'s texture coordinates (`Texgen::uv`)
    /// for a vertex loop that works four vertices at once
    /// (`texgen_run::TexgenKernel`). `None` for skinned draws.
    pub fn texgen_kernel(&self, texgen: &Texgen) -> Option<crate::texgen_run::TexgenKernel> {
        if self.bone_count != 0 {
            return None;
        }
        let fast = &self.fast;
        Some(crate::texgen_run::TexgenKernel {
            rows: fast.rows,
            fog_row: fast.fog_row,
            viewport_origin: self.viewport_origin,
            viewport_scale: self.viewport_scale,
            depth_center: fast.depth_center,
            depth_scale: fast.depth_scale,
            source: texgen.source,
            source_scale: if texgen.source == 1 { texgen.texcoord_scale } else { texgen.position_scale },
            matrix: texgen.matrix,
            projective: texgen.projective,
            range: self.screen_range(),
        })
    }

    /// What `frame_vertex` does for a vertex that needs no skinning (no
    /// bones, or one bone with weight 1), copied out for a vertex loop
    /// (`recorder::record_3d_run`): a small value the compiler keeps in
    /// registers, where `frame_vertex` reads `self` again for every vertex.
    pub fn rows(&self) -> RowTransform {
        let fast = &self.fast;
        let r = &fast.rows;
        RowTransform {
            rows: fast.rows,
            columns: core::array::from_fn(|c| [r[0][c], r[1][c], r[2][c], r[3][c]]),
            fog_row: fast.fog_row,
            viewport_origin: self.viewport_origin,
            viewport_scale: self.viewport_scale,
            depth_scale: fast.depth_scale,
            depth_center: fast.depth_center,
            u_scale: fast.u_scale,
            u_offset: fast.u_offset,
            v_scale: fast.v_scale,
            v_offset: fast.v_offset,
            weight: 1.0,
            range: self.screen_range(),
        }
    }

    /// `rows()` for a run of single-weight vertices that all have `weight`:
    /// the GE's skinned position weight x (bone x position) is
    /// (weight x bone) x position, still one affine map, so weight x bone
    /// is folded into the rows like the bone of weight-1 vertices. MTX
    /// Mototrax's riders hang on one bone with weight 248/128; without this
    /// they went the CPU path (no GPU transform, no vertex cache). The
    /// rounding differs a little from skinning on the CPU (the weight is
    /// multiplied in before the matrices, not after).
    pub fn weighted_rows(&self, weight: f32) -> RowTransform {
        if self.bone_count != 1 || weight == 1.0 {
            return self.rows();
        }
        let bone = self.fast.bones[0].map(|value| value * weight);
        let rows = [0, 1, 2, 3].map(|r| folded_row(&self.matrix, r, &bone));
        let fog_row = if self.fog.is_some() { self.fog_row(folded_row(&self.view_world, 2, &bone)) } else { None };
        RowTransform {
            rows,
            columns: core::array::from_fn(|c| [rows[0][c], rows[1][c], rows[2][c], rows[3][c]]),
            fog_row,
            weight,
            ..self.rows()
        }
    }

    /// Draws whose vertices have several weights (bones): skinned on the CPU
    /// while decoding, the rest of the transform on the GPU, as PPSSPP does
    /// ("bones/skinning is now always handled in decode",
    /// VertexShaderGenerator.cpp; its NEON decoder skins, the GPU does world,
    /// view and projection). See `skin_position` and `skinned_row_transform`.
    pub fn skins_several_bones(&self) -> bool {
        self.bone_count > 1
    }

    /// The model-space position of a skinned vertex (from its raw fields):
    /// what `frame_vertex` transforms with the skinned rows.
    #[inline(always)]
    pub fn skin_position(&self, raw: &Raw3d) -> [f32; 3] {
        Self::skin_raw(&self.fast, self.bone_count, raw)
    }

    /// `Texgen::apply` for a vertex of this transform. The GE generates
    /// texture coordinates from the skinned vertex: the bones are applied
    /// first, to the position and the normal (PPSSPP: the vertex decoder
    /// skins both, GPU/Software/TransformUnit.cpp `ReadVertex` then takes
    /// them as the texgen's source). Phantasy Star Portable's enemies: bones
    /// into view space and one fixed matrix that spreads the normal's x and
    /// y over the glow texture; with the normals as they lie in memory only
    /// a sliver of the glow showed.
    pub fn apply_texgen(&self, texgen: &Texgen, raw: &Raw3d, normal: Option<[f32; 3]>, vertex: &mut FrameVertex) {
        (vertex.u, vertex.v, vertex.w) = divided(self.texgen_stq(texgen, raw, normal), vertex.w);
    }

    /// The s, t and q `apply_texgen` divides (q 1 when not projective).
    pub fn texgen_stq(&self, texgen: &Texgen, raw: &Raw3d, normal: Option<[f32; 3]>) -> [f32; 3] {
        if self.bone_count == 0 || !TEXGEN_SKINNED.load(core::sync::atomic::Ordering::Relaxed) {
            return texgen.stq(raw, normal);
        }
        // The skinned position has its scale already.
        let skinned = Raw3d { position: self.model_position(raw), ..*raw };
        let normal = normal.map(|normal| self.skin_normal(&raw.weights, normal));
        Texgen { position_scale: 1.0, ..*texgen }.stq(&skinned, normal)
    }

    /// A lit vertex's normal in model space (for `Lights::color`): skinned
    /// like its position, with the bones' 3x3 parts (weights x bone x
    /// normal, summed; not normalized, `Lights` does that), as PPSSPP's
    /// decoder skins normals. Unskinned: as it is.
    #[inline]
    pub fn skin_normal(&self, weights: &[f32; MAX_WEIGHTS], normal: [f32; 3]) -> [f32; 3] {
        if self.bone_count == 0 {
            return normal;
        }
        let [x, y, z] = normal;
        let mut out = [0.0; 3];
        for (bone, &weight) in self.bones[..self.bone_count].iter().zip(weights) {
            if weight == 0.0 {
                continue;
            }
            for row in 0..3 {
                out[row] += weight * (bone[row] * x + bone[3 + row] * y + bone[6 + row] * z);
            }
        }
        out
    }

    /// A vertex's model-space position from its raw fields (position scale
    /// applied, skinned): what the world matrix takes, for point and spot
    /// lights (`Lights::color`).
    #[inline]
    pub fn model_position(&self, raw: &Raw3d) -> [f32; 3] {
        if self.bone_count == 0 {
            raw.position.map(|value| value * self.position_scale)
        } else {
            Self::skin_raw(&self.fast, self.bone_count, raw)
        }
    }

    /// How this draw's vertices get their lit colours (`VertexLighting`);
    /// `None` without lights. Worked out once per run or PRIM.
    pub fn vertex_lighting(&self) -> Option<VertexLighting<'_>> {
        let lights = self.lights.as_ref()?;
        let world = lights.world();
        // Normals reach world space through the world matrix, skinned ones
        // through the bone first (weight x bone x normal: for one bone the
        // weight only scales them). Several bones mix: no model space.
        let model = match self.bone_count {
            0 => Some(core::array::from_fn(|index| world[index])),
            1 => {
                let bone = &self.bones[0];
                // (world x bone) column c = world x (bone column c).
                Some(core::array::from_fn(|index| {
                    let (column, row) = (index / 3, index % 3);
                    (0..3).map(|k| world[3 * k + row] * bone[3 * column + k]).sum()
                }))
            }
            _ => None,
        };
        let model = model.and_then(|model| lights.in_model_space(&model));
        Some(VertexLighting { transform: self, lights, model })
    }

    /// GPU-lit draws: the matrix taking the normals the vertices carry to
    /// world space (`GpuTransform::normal_rows`). One bone: world x bone
    /// (the normals are the raw ones; a positive weight only scales them).
    /// Several bones: the world matrix (the normals are skinned on the CPU,
    /// `skin_normal`). Unskinned: the world matrix.
    pub fn gpu_normal_rows(&self, lights: &Lights) -> [[f32; 4]; 3] {
        lights.normal_rows((self.bone_count == 1).then(|| &self.bones[0]))
    }

    /// The bones of a skinned draw for the GPU (raw draws skinned in the
    /// shader, `Draw::bones`): the fast path's, which take the
    /// raw position (x, y, z columns times the position scale), 4x3 column
    /// by column; with `skinned_row_transform` after them. Empty unskinned.
    pub fn gpu_bones(&self) -> &[[f32; 12]] {
        &self.fast.bones[..self.bone_count]
    }

    /// Whether GPU-lit vertices of this draw skin their normals on the CPU
    /// (several bones; see `gpu_normal_rows`).
    pub fn skins_normals(&self) -> bool {
        self.bone_count > 1
    }

    /// The lit colour of a vertex (`Lights::color`) from its raw fields
    /// and its normal (`None`: the format has none, then (0, 0, 1), as
    /// PPSSPP). Only for transforms with lights.
    #[inline]
    pub fn lit_color(&self, lights: &Lights, raw: &Raw3d, normal: Option<[f32; 3]>) -> u32 {
        let normal = match normal {
            Some(normal) => self.skin_normal(&raw.weights, normal),
            None => [0.0, 0.0, 1.0],
        };
        let position = if lights.needs_position { self.model_position(raw) } else { [0.0; 3] };
        lights.color(raw.color, normal, position)
    }

    /// `rows()` for skinned positions (`skin_position`): world, view and
    /// projection without a bone, the position scale already applied.
    pub fn skinned_row_transform(&self) -> RowTransform {
        let rows = self.fast.skinned_rows;
        RowTransform {
            rows,
            columns: core::array::from_fn(|c| [rows[0][c], rows[1][c], rows[2][c], rows[3][c]]),
            fog_row: self.fast.skinned_fog_row,
            ..self.rows()
        }
    }

    /// True if a vertex with these weights goes through `rows` (`rows()`,
    /// or `weighted_rows` with the bone x the run's weight folded in)
    /// rather than being skinned.
    #[inline(always)]
    pub fn uses_these_rows(&self, rows: &RowTransform, weights: &[f32; MAX_WEIGHTS]) -> bool {
        self.bone_count == 0 || (self.bone_count == 1 && weights[0] == rows.weight)
    }

    /// True if `frame_vertex` uses the rows (`rows()`) for a vertex with
    /// these weights rather than skinning it.
    #[inline(always)]
    pub fn uses_rows(&self, weights: &[f32; MAX_WEIGHTS]) -> bool {
        self.bone_count == 0 || (self.bone_count == 1 && weights[0] == 1.0)
    }

    /// `skin_position` and a skinned normal in one pass over the bones (each
    /// weight looked at once, as PPSSPP's software skinning blends the bones
    /// once for both). The position is exactly `skin_position`'s; the normal
    /// goes through the fast path's bones, whose 3x3 parts carry the
    /// position scale: `skin_normal` times that one scale, the same
    /// direction (all `lighting::pack_scaled_normal` keeps). For GPU-lit
    /// several-bone runs (`recorder::store_gpu_lit_run`).
    #[inline(always)]
    pub fn skin_position_and_normal(&self, raw: &Raw3d, normal: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let [x, y, z] = raw.position;
        let [nx, ny, nz] = normal;
        let mut position = [0.0; 3];
        let mut skinned_normal = [0.0; 3];
        for (bone, &weight) in self.fast.bones[..self.bone_count].iter().zip(&raw.weights) {
            // `weight == 0.0` (both zeros) as an integer test: no transfer
            // of the VFP flags.
            if weight.to_bits() << 1 == 0 {
                continue;
            }
            for row in 0..3 {
                position[row] += weight * (bone[row] * x + bone[3 + row] * y + bone[6 + row] * z + bone[9 + row]);
                skinned_normal[row] += weight * (bone[row] * nx + bone[3 + row] * ny + bone[6 + row] * nz);
            }
        }
        (position, skinned_normal)
    }

    /// The model position of a skinned vertex from its raw position: the
    /// sum of weight x bone x position (the bones take the raw position).
    #[inline(always)]
    fn skin_raw(fast: &FastPath, bone_count: usize, raw: &Raw3d) -> [f32; 3] {
        let [x, y, z] = raw.position;
        let mut out = [0.0; 3];
        for (bone, &weight) in fast.bones[..bone_count].iter().zip(&raw.weights) {
            if weight == 0.0 {
                continue;
            }
            for row in 0..3 {
                out[row] += weight * (bone[row] * x + bone[3 + row] * y + bone[6 + row] * z + bone[9 + row]);
            }
        }
        out
    }

    /// The model-space position of a skinned vertex: the bone matrices
    /// applied to `position` (x, y, z, 1), weighted and summed.
    fn skin(&self, vertex: &Vertex, position: [f32; 4]) -> [f32; 4] {
        let mut skinned = [0.0, 0.0, 0.0, 1.0];
        for (bone, weight) in self.bones[..self.bone_count].iter().zip(&vertex.weights) {
            if *weight == 0.0 {
                continue;
            }
            for row in 0..3 {
                let moved = bone[row] * position[0] + bone[3 + row] * position[1] + bone[6 + row] * position[2] + bone[9 + row];
                skinned[row] += weight * moved;
            }
        }
        skinned
    }

    /// The vertex after the matrices, with `color` (the vertex's own or the
    /// material colour).
    pub fn to_clip(&self, vertex: &Vertex, color: u32) -> ClipVertex {
        let mut position = [
            vertex.x * self.position_scale,
            vertex.y * self.position_scale,
            vertex.z * self.position_scale,
            1.0,
        ];
        if self.bone_count > 0 {
            position = self.skin(vertex, position);
        }
        let (m, view_world) = (&self.matrix, &self.view_world);
        let clip = |row: usize| (0..4).map(|column| m[column * 4 + row] * position[column]).sum::<f32>();
        let fog = match self.fog {
            None => 1.0,
            Some((end, scale)) => {
                let view_z: f32 = (0..4).map(|column| view_world[column * 4 + 2] * position[column]).sum();
                ge_fog_factor((view_z + end) * scale)
            }
        };
        ClipVertex {
            x: clip(0),
            y: clip(1),
            z: clip(2),
            w: clip(3),
            u: vertex.u * self.texcoord_scale * self.texture_scale.0 + self.texture_offset.0,
            v: vertex.v * self.texcoord_scale * self.texture_scale.1 + self.texture_offset.1,
            color,
            fog,
        }
    }

    /// A clipped vertex in screen pixels, `z` the PSP depth value (`w` must
    /// be > 0, see `clip_triangle`).
    pub fn to_screen(&self, clip: &ClipVertex) -> Vertex {
        // One division instead of three: divisions are slow on the Vita's CPU.
        let over_w = 1.0 / clip.w;
        Vertex {
            x: self.viewport_origin.0 + self.viewport_scale.0 * clip.x * over_w,
            y: self.viewport_origin.1 + self.viewport_scale.1 * clip.y * over_w,
            z: self.depth_center + self.depth_scale * clip.z * over_w,
            u: clip.u,
            v: clip.v,
            color: Some(clip.color),
            ..Vertex::default()
        }
    }

    /// Gives `corner` the corners of the triangles the GE draws of one with
    /// these vertices and colours (`near_cut::cut`), on the screen and in
    /// clip space, until it returns false: false then. `made`: their s, t
    /// and q where the GE makes the texture coordinates (`texgen_stq`): the
    /// GE interpolates those along a cut edge and divides after it
    /// (ppsspp-ref GPU/Software/TransformUnit.h `ClipVertexData::Lerp`).
    // One copy: the CPU route is compiled once per kind of memory.
    #[inline(never)]
    pub fn cut_triangle(&self, vertices: &[Vertex; 3], colors: &[u32; 3], made: Option<&[[f32; 3]; 3]>, corner: &mut dyn FnMut(&Vertex, &ClipVertex) -> bool) -> bool {
        let mut clipped = [0, 1, 2].map(|k| self.to_clip(&vertices[k], colors[k]));
        let viewport = self.ge_viewport();
        let mut pieces = [clipped[0]; 6];
        let Some(made) = made else {
            let count = crate::near_cut::cut(&clipped, &viewport, &mut pieces);
            return pieces[..count].iter().all(|clip| corner(&self.to_screen(clip), clip));
        };
        // q goes through the same cut in a second run's u.
        let mut with_q = pieces;
        clipped.iter_mut().zip(made).for_each(|(clip, &[_, _, q])| clip.u = q);
        crate::near_cut::cut(&clipped, &viewport, &mut with_q);
        clipped.iter_mut().zip(made).for_each(|(clip, &[s, t, _])| (clip.u, clip.v) = (s, t));
        let count = crate::near_cut::cut(&clipped, &viewport, &mut pieces);
        pieces[..count].iter().zip(&with_q).all(|(clip, with_q)| {
            let (u, v, w) = divided([clip.u, clip.v, with_q.u], clip.w);
            corner(&Vertex { u, v, ..self.to_screen(clip) }, &ClipVertex { u, v, w, ..*clip })
        })
    }

    /// Where corners lie on the GE's screen before the screen offset (`near_cut`).
    fn ge_viewport(&self) -> crate::near_cut::Viewport {
        crate::near_cut::Viewport {
            centre: [self.viewport_origin.0 + self.screen_offset.0, self.viewport_origin.1 + self.screen_offset.1],
            scale: [self.viewport_scale.0, self.viewport_scale.1],
        }
    }

    /// Whether a vertex on the screen (`to_screen`) lies in the GE's screen
    /// range: x and y before the screen offset in 0 .. 4095 + 15.5/16 (the
    /// 12.4 fixed-point positions' range, rounding included; ppsspp-ref
    /// GPU/Software/TransformUnit.cpp `ClipToScreenInternal`, from hardware
    /// tests). The GE throws a line or point with a vertex outside it away
    /// whole (Clipper.cpp `ProcessLine`). A NaN position is outside.
    pub fn in_screen_range(&self, screen: &Vertex) -> bool {
        crate::near_cut::in_ge_range(screen.x + self.screen_offset.0, screen.y + self.screen_offset.1)
    }

    /// `in_screen_range` for many vertices (`near_cut::ScreenRange`).
    pub fn screen_range(&self) -> ScreenRange {
        ScreenRange::new(self.screen_offset)
    }

    /// The corners of a 3D rectangle on the screen and their fog, or `None`
    /// if the GE throws it away: a corner behind the camera (w <= 0), both
    /// past the near plane, or one in front of it off the screen range
    /// (ppsspp-ref GPU/Software/Clipper.cpp:164-175 `ProcessRect`). It isn't
    /// cut: with one corner past the plane it is drawn whole. (`NEAR_CUT`
    /// off: left out with a corner past the plane, no range, as before
    /// 2026-12-22.)
    // One copy: the CPU route is compiled once per kind of memory.
    #[inline(never)]
    pub fn rectangle(&self, vertices: [&Vertex; 2], color: u32) -> Option<[(Vertex, f32); 2]> {
        if !crate::near_cut::on() {
            let [a, b] = vertices.map(|vertex| self.apply_with_fog(vertex, color));
            return Some([a?, b?]);
        }
        let corners = vertices.map(|vertex| self.to_clip(vertex, color));
        if !corners.iter().all(|corner| corner.w > 0.0) || !corners.iter().any(ClipVertex::visible) {
            return None;
        }
        let screen = corners.each_ref().map(|corner| (self.to_screen(corner), corner.fog));
        let taken = |(corner, (screen, _)): (&ClipVertex, &(Vertex, f32))| !corner.visible() || self.in_screen_range(screen);
        corners.iter().zip(&screen).all(taken).then_some(screen)
    }

    /// True if this draw has fog.
    pub fn has_fog(&self) -> bool {
        self.fog.is_some()
    }

    /// One vertex in screen pixels, or `None` if it is behind the near plane.
    pub fn apply(&self, vertex: &Vertex, color: u32) -> Option<Vertex> {
        self.apply_with_fog(vertex, color).map(|(screen, _)| screen)
    }

    /// `apply`, also returning the vertex's fog factor.
    pub fn apply_with_fog(&self, vertex: &Vertex, color: u32) -> Option<(Vertex, f32)> {
        let clip = self.to_clip(vertex, color);
        (clip.visible() && clip.w > 0.0).then(|| (self.to_screen(&clip), clip.fog))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::Command;
    use crate::vertex::Raw3d;

    fn set(ge: &mut GeState, opcode: u8, data: u32) {
        ge.set_register(Command(((opcode as u32) << 24) | data));
    }

    fn set_float(ge: &mut GeState, opcode: u8, value: f32) {
        set(ge, opcode, value.to_bits() >> 8);
    }

    /// Uploads a whole matrix, element by element like a game does.
    fn upload(ge: &mut GeState, number: u8, data: u8, values: &[f32]) {
        set(ge, number, 0);
        for value in values {
            set_float(ge, data, *value);
        }
    }

    const IDENTITY_43: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

    /// The usual sceGu setup for a 480x272 screen: viewport centred at
    /// 2048, 2048 and a screen offset of 2048 - 240, 2048 - 136.
    fn ge_with_viewport() -> GeState {
        let mut ge = GeState::new();
        set_float(&mut ge, op::VIEWPORT_X_SCALE, 240.0);
        set_float(&mut ge, op::VIEWPORT_Y_SCALE, -136.0);
        set_float(&mut ge, op::VIEWPORT_X_CENTER, 2048.0);
        set_float(&mut ge, op::VIEWPORT_Y_CENTER, 2048.0);
        set(&mut ge, op::SCREEN_OFFSET_X, (2048 - 240) << 4);
        set(&mut ge, op::SCREEN_OFFSET_Y, (2048 - 136) << 4);
        set_float(&mut ge, op::TEXTURE_SCALE_U, 1.0);
        set_float(&mut ge, op::TEXTURE_SCALE_V, 1.0);
        ge
    }

    fn vertex(x: f32, y: f32, z: f32) -> Vertex {
        Vertex { x, y, z, ..Vertex::default() }
    }

    #[test]
    fn orthographic_projection_maps_to_screen_pixels() {
        let mut ge = ge_with_viewport();
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &IDENTITY_43);
        // View: move everything 10 units right.
        let mut view = IDENTITY_43;
        view[9] = 10.0;
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &view);
        // Orthographic 0..480 x 0..272 (y down), like sceGumOrtho(0, 480, 272, 0, -1, 1).
        let projection = [
            2.0 / 480.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 272.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);

        let format = VertexFormat(3 << 7); // float positions
        let transform = Transform::new(&ge, format);
        let screen = transform.apply(&vertex(100.0, 50.0, 0.0), 0).unwrap();
        // 2/480 as a 24-bit float (16-bit mantissa) is off by ~1e-5, as on the GE.
        assert!((screen.x - 110.0).abs() < 0.01 && (screen.y - 50.0).abs() < 0.01, "{:?}", screen);
        assert_eq!(transform.to_clip(&vertex(100.0, 50.0, 0.0), 0).w, 1.0);
    }

    #[test]
    fn texture_coordinates_are_scaled_and_offset() {
        let mut ge = ge_with_viewport();
        set_float(&mut ge, op::TEXTURE_SCALE_U, 0.5);
        set_float(&mut ge, op::TEXTURE_OFFSET_V, 0.25);
        let format = VertexFormat(2 | (3 << 7)); // u16 texcoords, float positions
        let transform = Transform::new(&ge, format);
        // All-zero matrices: w = 0, nothing visible.
        assert!(transform.apply(&vertex(0.0, 0.0, 0.0), 0).is_none());

        let mut projection = [0.0; 16];
        projection[15] = 1.0; // w = 1
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        let transform = Transform::new(&ge, format);
        let screen = transform.apply(&Vertex { u: 32768.0, v: 16384.0, ..vertex(0.0, 0.0, 0.0) }, 0).unwrap();
        assert_eq!((screen.u, screen.v), (0.5, 0.75));
    }

    #[test]
    fn perspective_divides_by_w() {
        let mut ge = ge_with_viewport();
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &IDENTITY_43);
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &IDENTITY_43);
        // w = -z, z = -z - 2: the near plane 1 unit in front of the camera.
        let mut projection = [0.0; 16];
        projection[0] = 1.0;
        projection[5] = 1.0;
        projection[10] = -1.0;
        projection[11] = -1.0;
        projection[14] = -2.0;
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        let transform = Transform::new(&ge, VertexFormat(3 << 7));
        let screen = transform.apply(&vertex(1.0, 0.0, -2.0), 0).unwrap();
        assert!((screen.x - (240.0 + 240.0 * 0.5)).abs() < 1e-3);
        assert_eq!(transform.to_clip(&vertex(1.0, 0.0, -2.0), 0).w, 2.0);
        // Behind the camera, and between the camera and the near plane.
        assert!(transform.apply(&vertex(0.0, 0.0, 2.0), 0).is_none());
        assert!(transform.apply(&vertex(0.0, 0.0, -0.5), 0).is_none());
    }

    #[test]
    fn fog_factor_follows_view_space_depth() {
        let mut ge = ge_with_viewport();
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &IDENTITY_43);
        // View: everything 50 units in front of the camera (z = -50).
        let mut view = IDENTITY_43;
        view[11] = -50.0;
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &view);
        let mut projection = [0.0; 16];
        projection[15] = 1.0;
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        let format = VertexFormat(3 << 7);
        // Fog off: factor 1.
        assert_eq!(Transform::new(&ge, format).to_clip(&vertex(0.0, 0.0, 0.0), 0).fog, 1.0);
        // Final Fantasy's world map: end 65, scale 1/15.
        set(&mut ge, op::FOG_ENABLE, 1);
        set_float(&mut ge, op::FOG_END, 65.0);
        set_float(&mut ge, op::FOG_SCALE, 1.0 / 16.0);
        let transform = Transform::new(&ge, format);
        assert!(transform.has_fog());
        // z = -50: (−50 + 65) / 16 = 240 / 256; z = -65: all fog. Each cut
        // to the GE's 8 bits (`ge_fog_factor`).
        assert_eq!(transform.to_clip(&vertex(0.0, 0.0, 0.0), 0).fog, 240.0 / 256.0);
        assert_eq!(transform.to_clip(&vertex(0.0, 0.0, -15.0), 0).fog, 0.0);
    }

    /// The GE cuts each vertex's fog factor to 8 bits, min(floor(256 f),
    /// 255) and 0 below zero, and interpolates those (ppsspp-ref
    /// TransformCommon.h `GEFogFactor`, probed). Kenka Bancho's tree backdrop
    /// behind the temple yard (fog end 800, scale 1/300): one edge of a quad
    /// runs from view depth 549.8 (0.834) to 407.2 (1.309). Interpolated
    /// unclamped, the fog passes 1 a quarter of the way along and the rest
    /// is unfogged; the GE interpolates 213 to 255 and fogs all of it
    /// (Sony's frame: factor ~0.905 a third of the way, ours 1.0 before).
    #[test]
    fn the_ges_vertex_fog_is_cut_to_8_bits_before_it_is_interpolated() {
        let mut ge = ge_with_viewport();
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &IDENTITY_43);
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &IDENTITY_43);
        let mut projection = [0.0; 16];
        projection[15] = 1.0;
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        set(&mut ge, op::FOG_ENABLE, 1);
        set_float(&mut ge, op::FOG_END, 800.0);
        set_float(&mut ge, op::FOG_SCALE, 1.0 / 300.0);
        let transform = Transform::new(&ge, VertexFormat(3 << 7));
        let fog = |z: f32| transform.to_clip(&vertex(0.0, 0.0, z), 0).fog;
        // k / 256 for the GPU's interpolation.
        assert_eq!(fog(-549.8), 213.0 / 256.0, "0.834: floor(213.5)");
        assert_eq!(fog(-407.2), 255.0 / 256.0, "1.309: at most 255");
        assert_eq!(fog(-900.0), 0.0, "-0.33: none below zero");
        // The pixel's min(floor(256 f + 0.01), 255) gives k back.
        let pixel = |f: f32| crate::ge_math::floor(f * 256.0 + 0.01).min(255.0);
        assert_eq!((pixel(fog(-549.8)), pixel(fog(-407.2)), pixel(fog(-900.0))), (213.0, 255.0, 0.0));
        // A third of the way along the edge, as the GPU interpolates it: the
        // GE's plane 213 + 42 / 3 = 227.
        let third = fog(-549.8) + (fog(-407.2) - fog(-549.8)) / 3.0;
        assert_eq!(pixel(third), 227.0, "{third}");
        // The fast path (`TransformRows`) the same.
        let rows = transform.rows();
        for z in [-549.8, -407.2, -900.0, -600.0] {
            assert_eq!(rows.apply([0.0, 0.0, z], [0.0, 0.0], 0).map(|v| v.fog), Some(fog(z)), "z {z}");
        }
    }

    /// The capture thread takes inputs (`TransformCache`), the recorder
    /// builds from them redoing only what changed (`TransformBuilder`): each
    /// build must be what a transform worked out from scratch gives.
    #[test]
    fn transforms_built_part_by_part_are_the_ones_built_whole() {
        let mut ge = ge_with_viewport();
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &IDENTITY_43);
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &IDENTITY_43);
        let mut projection = [0.0; 16];
        projection[0] = 1.0;
        projection[5] = 1.0;
        projection[10] = 0.5;
        projection[15] = 1.0;
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        set(&mut ge, op::LIGHTING_ENABLE, 1);
        set(&mut ge, op::LIGHT_ENABLE_0, 1);
        set_float(&mut ge, op::LIGHT_X_0 + 2, 1.0);
        set(&mut ge, op::LIGHT_AMBIENT_0 + 1, 0xFF_FFFF);
        // Two float weights, float normals and positions.
        let format = VertexFormat((3 << 9) | (1 << 14) | (3 << 7) | (3 << 5));
        let raw = Raw3d { position: [1.0, 2.0, 0.5], texcoord: [0.0, 0.0], color: None, weights: [0.25, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] };
        let mut cache = TransformCache::new();
        let mut builder = TransformBuilder::new();
        let mut check = |ge: &GeState, what: &str| {
            let built = builder.build(cache.get(ge, format));
            let whole = Transform::new(ge, format);
            assert_eq!(built.frame_vertex(&raw, 0), whole.frame_vertex(&raw, 0), "{what}");
            assert_eq!(built.skinned_row_transform().gpu_transform(), whole.skinned_row_transform().gpu_transform(), "{what}");
            assert!(built.lights == whole.lights, "{what}: lights");
        };
        check(&ge, "first");
        let mut bones = [IDENTITY_43; 2];
        bones[0][9] = 10.0;
        bones[1][10] = 20.0;
        upload(&mut ge, op::BONE_MATRIX_NUMBER, op::BONE_MATRIX_DATA, &bones.concat());
        check(&ge, "new bones");
        set(&mut ge, op::MATERIAL_AMBIENT, 0x40_8020);
        check(&ge, "new material colour");
        set(&mut ge, op::LIGHT_ENABLE_0, 0);
        check(&ge, "lights off");
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0]);
        check(&ge, "new world matrix");
        set(&mut ge, op::LIGHT_ENABLE_0, 1);
        bones[1][9] = -5.0;
        upload(&mut ge, op::BONE_MATRIX_NUMBER, op::BONE_MATRIX_DATA, &bones.concat());
        check(&ge, "lights on, new bones");
    }

    /// A new format redoes the inputs; their lighting registers are taken
    /// again only if one changed, and must be what taking them gives.
    #[test]
    fn a_new_format_keeps_the_lighting_unless_a_lighting_register_changed() {
        let mut ge = ge_with_viewport();
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &IDENTITY_43);
        set(&mut ge, op::LIGHTING_ENABLE, 1);
        set(&mut ge, op::LIGHT_ENABLE_0, 1);
        set(&mut ge, op::MATERIAL_AMBIENT, 0x10_2030);
        let skinned = VertexFormat((3 << 9) | (1 << 14) | (3 << 7) | (3 << 5));
        let plain = VertexFormat((3 << 7) | (3 << 5));
        fn check(cache: &mut TransformCache, ge: &GeState, format: VertexFormat, what: &str) -> u32 {
            let inputs = cache.get(ge, format);
            assert_eq!(inputs.lighting(), TransformInputs::of(ge, format).lighting(), "{what}");
            let raw = Raw3d { position: [1.0, 2.0, 0.5], texcoord: [0.5, 0.25], color: None, weights: [1.0; 8] };
            let built = Transform::from_inputs(inputs);
            let whole = Transform::new(ge, format);
            assert_eq!(built.frame_vertex(&raw, 0), whole.frame_vertex(&raw, 0), "{what}");
            assert_eq!(built.rows().gpu_transform(), whole.rows().gpu_transform(), "{what}");
            assert!(built.lights == whole.lights, "{what}: lights");
            inputs.lights_change()
        }
        let mut cache = TransformCache::new();
        let first = check(&mut cache, &ge, skinned, "first");
        let camera = cache.get(&ge, skinned).camera_change();
        assert_eq!(check(&mut cache, &ge, plain, "new format"), first, "same lighting, same number");
        assert_eq!(cache.get(&ge, plain).camera_change(), camera, "same camera");
        set(&mut ge, op::VIEWPORT_X_SCALE, 0x43_0000);
        check(&mut cache, &ge, skinned, "new format and viewport");
        let mut view = IDENTITY_43;
        view[11] = -3.0;
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &view);
        check(&mut cache, &ge, plain, "new format and view");
        assert_ne!(cache.get(&ge, plain).camera_change(), camera, "new camera");
        set(&mut ge, op::MATERIAL_AMBIENT, 0x40_5060);
        let second = check(&mut cache, &ge, skinned, "new format and material colour");
        assert_ne!(second, first);
        set(&mut ge, op::LIGHT_ENABLE_0, 0);
        check(&mut cache, &ge, plain, "new format, lights off");
        set(&mut ge, op::LIGHT_ENABLE_0, 1);
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &IDENTITY_43);
        check(&mut cache, &ge, skinned, "new format and matrix, lights on again");
        cache.forget();
        set(&mut ge, op::MATERIAL_AMBIENT, 0x70_8090);
        check(&mut cache, &ge, skinned, "forgotten");
    }

    #[test]
    fn inputs_copied_with_their_used_bones_only_transform_the_same() {
        let mut ge = ge_with_viewport();
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &IDENTITY_43);
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &IDENTITY_43);
        let mut projection = [0.0; 16];
        projection[0] = 1.0;
        projection[5] = 1.0;
        projection[15] = 1.0;
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        let mut bones = [IDENTITY_43; 2];
        bones[0][9] = 10.0;
        bones[1][10] = 20.0;
        upload(&mut ge, op::BONE_MATRIX_NUMBER, op::BONE_MATRIX_DATA, &bones.concat());
        let format = VertexFormat((3 << 9) | (1 << 14) | (3 << 7));
        let original = Transform::new(&ge, format);
        // The ring slot held another draw's inputs (other bones, more of them).
        let mut other_ge = ge.clone();
        upload(&mut other_ge, op::BONE_MATRIX_NUMBER, op::BONE_MATRIX_DATA, &[[2.0; 12]; 8].concat());
        let mut inputs = TransformInputs::of(&other_ge, VertexFormat((3 << 9) | (7 << 14) | (3 << 7)));
        TransformInputs::of(&ge, format).copy_to(&mut inputs);
        let slot = Transform::from_inputs(&inputs);
        let mut skinned = vertex(1.0, 2.0, 0.0);
        skinned.weights[0] = 0.5;
        skinned.weights[1] = 0.5;
        let raw = Raw3d { position: [1.0, 2.0, 0.0], texcoord: [0.0, 0.0], color: None, weights: skinned.weights };
        assert_eq!(slot.to_clip(&skinned, 0), original.to_clip(&skinned, 0));
        assert_eq!(slot.frame_vertex(&raw, 0), original.frame_vertex(&raw, 0));
        assert_eq!(slot.skin_position(&raw), [6.0, 12.0, 0.0]);
        assert_eq!(slot.skinned_row_transform().gpu_transform(), original.skinned_row_transform().gpu_transform());
        assert_eq!(slot.rows().gpu_transform(), original.rows().gpu_transform());
    }

    #[test]
    fn skinned_positions_blend_the_bone_matrices() {
        let mut ge = ge_with_viewport();
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &IDENTITY_43);
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &IDENTITY_43);
        let mut projection = [0.0; 16];
        projection[0] = 1.0;
        projection[5] = 1.0;
        projection[15] = 1.0; // clip = (x, y, 0, 1)
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        // Bone 0 moves 10 right, bone 1 moves 20 up.
        let mut bones = [IDENTITY_43; 2];
        bones[0][9] = 10.0;
        bones[1][10] = 20.0;
        upload(&mut ge, op::BONE_MATRIX_NUMBER, op::BONE_MATRIX_DATA, &bones.concat());

        // Float weights (2 of them), float positions.
        let format = VertexFormat((3 << 9) | (1 << 14) | (3 << 7));
        let transform = Transform::new(&ge, format);
        let mut skinned = vertex(1.0, 2.0, 0.0);
        skinned.weights[0] = 1.0;
        let clip = transform.to_clip(&skinned, 0);
        assert_eq!((clip.x, clip.y), (11.0, 2.0), "one weight: that bone alone");
        skinned.weights[0] = 0.5;
        skinned.weights[1] = 0.5;
        let clip = transform.to_clip(&skinned, 0);
        assert_eq!((clip.x, clip.y), (6.0, 12.0), "half of each");

        // One weight: the bone folded into the matrix gives the same, and a
        // weight other than 1 still scales the bone's result.
        let single = Transform::new(&ge, VertexFormat((3 << 9) | (3 << 7)));
        let mut one = vertex(1.0, 2.0, 0.0);
        one.weights[0] = 1.0;
        assert_eq!(single.to_clip(&one, 0).x, 11.0);
        one.weights[0] = 0.5;
        assert_eq!(single.to_clip(&one, 0).x, 5.5);

        // The same vertex without weights in the format: bones ignored.
        let clip = Transform::new(&ge, VertexFormat(3 << 7)).to_clip(&skinned, 0);
        assert_eq!((clip.x, clip.y), (1.0, 2.0));
    }

    #[test]
    fn the_fast_path_gives_what_the_long_way_gives() {
        let mut ge = ge_with_viewport();
        let mut world = IDENTITY_43;
        world[9] = 3.0;
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &world);
        let mut view = IDENTITY_43;
        view[11] = -20.0;
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &view);
        // Perspective: w = -z, near plane at z = -1.
        let mut projection = [0.0; 16];
        projection[0] = 1.5;
        projection[5] = 2.0;
        projection[10] = -1.0;
        projection[11] = -1.0;
        projection[14] = -2.0;
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        let mut bone = IDENTITY_43;
        bone[0] = 0.5; // scales x
        bone[10] = 4.0; // moves up
        upload(&mut ge, op::BONE_MATRIX_NUMBER, op::BONE_MATRIX_DATA, &bone);
        set_float(&mut ge, op::VIEWPORT_Z_SCALE, -32767.5);
        set_float(&mut ge, op::VIEWPORT_Z_CENTER, 32767.5);
        set(&mut ge, op::FOG_ENABLE, 1);
        set_float(&mut ge, op::FOG_END, 30.0);
        set_float(&mut ge, op::FOG_SCALE, 0.05);
        set_float(&mut ge, op::TEXTURE_SCALE_U, 2.0);
        set_float(&mut ge, op::TEXTURE_OFFSET_V, 0.25);

        // u8 weight, u16 texcoords, s16 positions; and the same without weights.
        for format in [VertexFormat((1 << 9) | 2 | (2 << 7)), VertexFormat(2 | (2 << 7))] {
            let transform = Transform::new(&ge, format);
            for (x, y, z) in [(1000.0, -2000.0, 3000.0), (-16000.0, 500.0, -9000.0), (0.0, 0.0, 0.0)] {
                let vertex = Vertex { x, y, z, u: 16384.0, v: 8192.0, weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ..Vertex::default() };
                let raw = Raw3d { position: [x, y, z], texcoord: [16384.0, 8192.0], color: None, weights: vertex.weights };
                let fast = transform.frame_vertex(&raw, 0xFF00_00FF).unwrap();
                let clip = transform.to_clip(&vertex, 0xFF00_00FF);
                let screen = transform.to_screen(&clip);
                let close = |a: f32, b: f32| (a - b).abs() <= 1e-3 * (1.0 + b.abs());
                assert!(close(fast.x, screen.x) && close(fast.y, screen.y), "{fast:?} {screen:?}");
                assert!(close(fast.z, screen.z.clamp(0.0, 65535.0) / 65535.0), "{fast:?} {screen:?}");
                assert!(close(fast.w, clip.w) && close(fast.fog, clip.fog), "{fast:?} {clip:?}");
                assert!(close(fast.u, screen.u) && close(fast.v, screen.v));
            }
        }
        // Skinned with weights other than 1: two bones, and one bone at 0.5.
        let mut second = IDENTITY_43;
        second[9] = -6.0;
        upload(&mut ge, op::BONE_MATRIX_NUMBER, op::BONE_MATRIX_DATA, &[bone, second].concat());
        let two_weights = VertexFormat((1 << 9) | (1 << 14) | 2 | (2 << 7));
        for (format, weights) in [(two_weights, [0.25, 0.75]), (VertexFormat((1 << 9) | 2 | (2 << 7)), [0.5, 0.0])] {
            let transform = Transform::new(&ge, format);
            let mut vertex = Vertex { x: 3000.0, y: -1000.0, z: -500.0, ..Vertex::default() };
            vertex.weights[..2].copy_from_slice(&weights);
            let raw = Raw3d { position: [vertex.x, vertex.y, vertex.z], texcoord: [0.0; 2], color: None, weights: vertex.weights };
            let fast = transform.frame_vertex(&raw, 0).unwrap();
            let screen = transform.to_screen(&transform.to_clip(&vertex, 0));
            assert!((fast.x - screen.x).abs() < 1e-3 && (fast.y - screen.y).abs() < 1e-3, "{fast:?} {screen:?}");
        }
    }

    #[test]
    fn the_gpu_transform_gives_what_the_cpu_gives() {
        let mut ge = ge_with_viewport();
        let mut view = IDENTITY_43;
        view[11] = -20.0;
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &view);
        let mut projection = [0.0; 16];
        projection[0] = 1.5;
        projection[5] = 2.0;
        projection[10] = -1.0;
        projection[11] = -1.0;
        projection[14] = -2.0;
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        set_float(&mut ge, op::VIEWPORT_Z_SCALE, -32767.5);
        set_float(&mut ge, op::VIEWPORT_Z_CENTER, 32767.5);
        set_float(&mut ge, op::TEXTURE_SCALE_U, 2.0);
        for fog in [false, true] {
            set(&mut ge, op::FOG_ENABLE, fog as u32);
            set_float(&mut ge, op::FOG_END, 30.0);
            set_float(&mut ge, op::FOG_SCALE, 0.05);
            let rows = Transform::new(&ge, VertexFormat(2 | (2 << 7))).rows();
            let gpu = rows.gpu_transform();
            // In front, behind the near plane, behind the camera.
            for position in [[1000.0, -2000.0, 3000.0], [-16000.0, 500.0, -9000.0], [0.0, 0.0, 30000.0], [0.0, 0.0, 600000.0]] {
                let cpu = rows.apply(position, [16384.0, 8192.0], 0xFF00_00FF);
                let model = rows.model_vertex(position, [16384.0, 8192.0], 0xFF00_00FF);
                assert_eq!(cpu.is_some(), model.is_some(), "{position:?}");
                if let (Some(cpu), Some(model)) = (cpu, model) {
                    assert_eq!(gpu.to_screen(&model), cpu, "fog {fog}");
                }
            }
        }
    }

    #[test]
    fn a_runs_single_weight_folds_into_the_rows() {
        let mut ge = ge_with_viewport();
        let mut view = IDENTITY_43;
        view[11] = -20.0;
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &view);
        let mut projection = [0.0; 16];
        projection[0] = 1.5;
        projection[5] = 2.0;
        projection[10] = -1.0;
        projection[11] = -1.0;
        projection[14] = -2.0;
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
        // A bone that turns, scales and moves.
        let bone = [0.0, 1.5, 0.0, -1.5, 0.0, 0.0, 0.0, 0.0, 1.5, 4.0, -3.0, 2.0];
        upload(&mut ge, op::BONE_MATRIX_NUMBER, op::BONE_MATRIX_DATA, &bone);
        set(&mut ge, op::FOG_ENABLE, 1);
        set_float(&mut ge, op::FOG_END, 30.0);
        set_float(&mut ge, op::FOG_SCALE, 0.05);
        // 8-bit weights (one), 16-bit positions: MTX's riders.
        let transform = Transform::new(&ge, VertexFormat((1 << 9) | (2 << 7)));
        let weight = 248.0 / 128.0;
        let rows = transform.weighted_rows(weight);
        assert_eq!(rows.weight, weight);
        assert_eq!(transform.weighted_rows(1.0).weight, 1.0, "weight 1: the usual rows");
        let gpu = rows.gpu_transform();
        for position in [[1000.0, -2000.0, 3000.0], [-1600.0, 500.0, -900.0], [300.0, 200.0, 100.0]] {
            let mut weights = [0.0; MAX_WEIGHTS];
            weights[0] = weight;
            let raw = Raw3d { position, texcoord: [16384.0, 8192.0], color: None, weights };
            let cpu = transform.frame_vertex(&raw, 0xFF00_00FF);
            let model = rows.model_vertex(position, [16384.0, 8192.0], 0xFF00_00FF);
            assert_eq!(cpu.is_some(), model.is_some(), "{position:?}");
            if let (Some(cpu), Some(model)) = (cpu, model) {
                // Same up to rounding: the weight goes in before the matrices.
                let screen = gpu.to_screen(&model);
                for (a, b) in [(screen.x, cpu.x), (screen.y, cpu.y), (screen.z, cpu.z), (screen.w, cpu.w), (screen.fog, cpu.fog)] {
                    assert!((a - b).abs() <= 1e-4 * b.abs().max(1.0), "{position:?}: {a} vs {b}");
                }
            }
        }
    }

    fn clip_vertex(z: f32, w: f32, u: f32) -> ClipVertex {
        ClipVertex { x: 0.0, y: 0.0, z, w, u, v: 0.0, color: 0xFF00_00FF, fog: u }
    }

    #[test]
    fn triangles_are_cut_at_the_near_plane() {
        let mut out = [clip_vertex(0.0, 0.0, 0.0); 4];
        // All in front: unchanged.
        let triangle = [clip_vertex(0.0, 1.0, 0.0), clip_vertex(0.0, 1.0, 0.5), clip_vertex(0.0, 1.0, 1.0)];
        assert_eq!(clip_triangle(&triangle, &mut out), 3);
        assert_eq!(&out[..3], &triangle);
        // All behind: nothing.
        let behind = [clip_vertex(-2.0, 1.0, 0.0); 3];
        assert_eq!(clip_triangle(&behind, &mut out), 0);
        // One corner behind (z + w = -1, the others +1): a quad, cut halfway.
        let triangle = [clip_vertex(-2.0, 1.0, 0.0), clip_vertex(0.0, 1.0, 1.0), clip_vertex(0.0, 1.0, 1.0)];
        assert_eq!(clip_triangle(&triangle, &mut out), 4);
        assert_eq!(out[0].u, 0.5);
        assert_eq!(out[0].fog, 0.5, "fog is cut like the other values");
        assert_eq!(out[0].z + out[0].w, 0.0);
        assert_eq!((out[1].u, out[2].u), (1.0, 1.0));
        assert_eq!(out[3].u, 0.5);
    }
}

/// Generated texture coordinates, TEXTURE_MAP_MODE 1 ("texture matrix",
/// projection mapping), as PPSSPP's software transform makes them
/// (SoftwareTransformCommon.cpp, GE_TEXMAP_TEXTURE_MATRIX): u, v, w = the
/// texture generation matrix (4x3, column by column) x a source vector, and
/// the texture scale and offset don't apply. Sources (TEXTURE_MAP_MODE
/// bits 8-9): 0 the model-space position, 1 the vertex's texture
/// coordinates (unscaled, z 0), 2 its normal normalized, 3 its normal.
/// Need for Speed Underground Rivals draws its title logo, cars and menus
/// this way (vertices with only a position).
///
/// Worked out per draw from the GE state (`of`), never cached with the
/// transform: draws with it take the per-corner path (recorder.rs), which
/// sets each vertex's u, v from it (`uv`).
/// Projective texgens divide per pixel as the GE does (debug `texgenq`,
/// default on): a corner's w becomes w / q (`Texgen::apply`, the texgen
/// kernel), so the GPU's perspective interpolation of u = s / q, v = t / q
/// gives (sum l s / w) / (sum l q / w). Off: divided per corner (before
/// 2026-11-29), which made Kenka Bancho's car reflections swim and flicker
/// while the cars moved. Corners with q <= 0 keep their w.
pub static PROJECTIVE_PER_PIXEL: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Texgen draws whose texture coordinates are a scale and offset of the raw
/// ones (`Texgen::raw_form`) go raw: the GPU transforms their positions as
/// it does every other raw draw's (true, the default; debug `rawtexgen`,
/// replay `--no-raw-texgen`); false: every texgen draw on the CPU route.
/// NFS UR's race has ~100k such vertices a frame: on the CPU route they
/// overflow the frame's `MAX_VERTICES` and take ~90 ms of capture.
pub static RAW_TEXGEN: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Texgen from the normalized normal goes raw too (`Texgen::raw_rows`, the
/// program nativeres_raw_normaltexgen_v.cg; debug `normaltexgen`, replay
/// `--no-normal-texgen`; the display switches it off where the program is
/// missing). Need for Speed Underground Rivals adds its cars' reflections
/// over the paint with an equal-depth test: from the CPU route a corner
/// could snap to another step of the GPU's sub-pixel grid than the paint's,
/// and the triangle failed the test for a frame.
pub static RAW_TEXGEN_NORMAL: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Texgen of skinned vertices from the skinned position or normal
/// (`Transform::apply_texgen`; true, default) or from the vertex as it lies
/// in memory (false, before 2026-12-21). Debug `skinnedtexgen`.
pub static TEXGEN_SKINNED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Texgen {
    source: u32,
    matrix: [f32; 12],
    position_scale: f32,
    texcoord_scale: f32,
    /// PPSSPP's MatrixNeedsProjection: u and v are divided by q, per pixel
    /// on the PSP; here per corner with w / q as the corner's w, which
    /// gives the same (`PROJECTIVE_PER_PIXEL`).
    pub projective: bool,
}

impl Texgen {
    /// The texgen of a textured 3D draw with `format` in GE state `ge`;
    /// `None` unless TEXTURE_MAP_MODE is 1.
    pub fn of(ge: &GeState, format: VertexFormat) -> Option<Texgen> {
        let mode = ge.register(op::TEXTURE_MAP_MODE);
        if mode & 3 != 1 {
            return None;
        }
        let source = (mode >> 8) & 3;
        let m = ge.matrices.texgen;
        // For the texture coordinates as source, m[8] multiplies 0.
        let projective = m[2] != 0.0 || m[5] != 0.0 || (m[8] != 0.0 && source != 1) || m[11] != 1.0;
        Some(Texgen { source, matrix: m, position_scale: format.position_scale(), texcoord_scale: format.texcoord_scale(), projective })
    }

    /// The texgen as raw draws do texture coordinates (`RawColors::texgen`,
    /// the raw program's uRawUv): raw texture coordinate x scale + offset,
    /// [scale u, scale v, offset u, offset v]. Only where that is what `uv`
    /// works out, bit for bit: texture coordinates as the source (1), not
    /// projective, u from the first coordinate alone and v from the second
    /// (m[1] and m[3] zero: the other products add exact zeros), the
    /// format's scale a power of two (folded into the matrix entry
    /// exactly). NFS UR's race and menu: u = 64 s - 32. `None` otherwise,
    /// or while `RAW_TEXGEN` is off: the CPU works them out.
    pub fn raw_form(&self, format: VertexFormat) -> Option<[f32; 4]> {
        let m = &self.matrix;
        if !RAW_TEXGEN.load(core::sync::atomic::Ordering::Relaxed) || self.source != 1 || self.projective || m[1] != 0.0 || m[3] != 0.0 {
            return None;
        }
        // No texture coordinates in the format: the source is 0.
        let scale = if format.0 & 3 == 0 { 0.0 } else { self.texcoord_scale };
        Some([scale * m[0], scale * m[4], m[9], m[10]])
    }

    /// The texgen from the normalized normal as the raw program works it out
    /// (`RawColors::texgen` and `texgen_v`): u and v each the dot product of
    /// their row with (normal, 1). Not projective, no skinning weights (the
    /// source is the vertex's own normal), and not for draws lit with
    /// lights (their programs have no texgen). `None` otherwise, or while
    /// `RAW_TEXGEN_NORMAL` or `RAW_TEXGEN` is off.
    pub fn raw_rows(&self, format: VertexFormat, lit_with_lights: bool) -> Option<[[f32; 4]; 2]> {
        use core::sync::atomic::Ordering::Relaxed;
        let on = RAW_TEXGEN.load(Relaxed) && RAW_TEXGEN_NORMAL.load(Relaxed);
        if !on || self.source != 2 || self.projective || lit_with_lights || !format.has_normals() || format.0 & (3 << 9) != 0 {
            return None;
        }
        let m = &self.matrix;
        Some([0, 1].map(|row| [m[row], m[3 + row], m[6 + row], m[9 + row]]))
    }

    /// Whether the raw programs can do this texgen: `raw_form` or `raw_rows`.
    pub fn goes_raw(&self, format: VertexFormat, lit_with_lights: bool) -> bool {
        self.raw_form(format).is_some() || self.raw_rows(format, lit_with_lights).is_some()
    }

    /// Whether the source is the position.
    pub(crate) fn from_position(&self) -> bool {
        self.source == 0
    }

    /// Whether the source is the normal (lit draws decode it; others don't).
    pub fn needs_normal(&self) -> bool {
        self.source >= 2
    }

    /// Whether the source is the normal normalized (`normal_source`).
    pub(crate) fn normalizes(&self) -> bool {
        self.source == 2
    }

    /// The source vector of texgen from the normal (sources 2 and 3): the
    /// normal normalized or as it is; (0, 0, 1) for `None`.
    #[inline]
    pub fn normal_source(&self, normal: Option<[f32; 3]>) -> [f32; 3] {
        let normal = normal.unwrap_or([0.0, 0.0, 1.0]);
        if self.source == 2 {
            crate::lighting::normalize_or_001(normal)
        } else {
            normal
        }
    }

    /// The texture coordinates of a vertex from its raw fields and its
    /// normal (scaled, `VertexFormat::decode_normal`; `None`: none decoded,
    /// taken as (0, 0, 1) like PPSSPP's default source).
    pub fn uv(&self, raw: &Raw3d, normal: Option<[f32; 3]>) -> (f32, f32) {
        let (u, v, _) = divided(self.stq(raw, normal), 1.0);
        (u, v)
    }

    /// The s, t and q `uv` divides (q 1 when not projective).
    fn stq(&self, raw: &Raw3d, normal: Option<[f32; 3]>) -> [f32; 3] {
        let source = match self.source {
            0 => raw.position.map(|value| value * self.position_scale),
            1 => [raw.texcoord[0] * self.texcoord_scale, raw.texcoord[1] * self.texcoord_scale, 0.0],
            _ => self.normal_source(normal),
        };
        let m = &self.matrix;
        let row = |i: usize| source[0] * m[i] + source[1] * m[3 + i] + source[2] * m[6 + i] + m[9 + i];
        [row(0), row(1), if self.projective { row(2) } else { 1.0 }]
    }

    /// Sets the texture coordinates of `vertex` (from
    /// `Transform::frame_vertex`) from its raw fields and normal.
    pub fn apply(&self, raw: &Raw3d, normal: Option<[f32; 3]>, vertex: &mut FrameVertex) {
        (vertex.u, vertex.v, vertex.w) = divided(self.stq(raw, normal), vertex.w);
    }
}

/// The u, v and w of a corner with this s, t, q and w: s and t divided by q
/// (q 0: as they are), and with q > 0 w too (`PROJECTIVE_PER_PIXEL`): the
/// GPU's perspective interpolation of u, v then gives the GE's per-pixel
/// s / q, t / q.
#[inline]
fn divided([s, t, q]: [f32; 3], w: f32) -> (f32, f32, f32) {
    if q == 1.0 || q == 0.0 {
        return (s, t, w);
    }
    let per_pixel = q > 0.0 && PROJECTIVE_PER_PIXEL.load(core::sync::atomic::Ordering::Relaxed);
    (s / q, t / q, if per_pixel { w / q } else { w })
}

#[cfg(test)]
mod texgen_tests {
    use super::*;
    use crate::command::Command;

    fn ge_with(mode: u32, matrix: [f32; 12]) -> GeState {
        let mut ge = GeState::new();
        ge.set_register(Command(((op::TEXTURE_MAP_MODE as u32) << 24) | mode));
        ge.set_register(Command((op::TEXGEN_MATRIX_NUMBER as u32) << 24));
        for value in matrix {
            ge.set_register(Command(((op::TEXGEN_MATRIX_DATA as u32) << 24) | (value.to_bits() >> 8)));
        }
        ge
    }

    fn raw(position: [f32; 3], texcoord: [f32; 2]) -> Raw3d {
        Raw3d { position, texcoord, color: None, weights: [0.0; MAX_WEIGHTS] }
    }

    /// 16-bit positions, no texture coordinates (NFS UR's title quads).
    const POSITION_16: VertexFormat = VertexFormat(2 << 7);

    /// `raw_form` gives what `uv` works out, bit for bit: raw texture
    /// coordinate x scale + offset, as the raw program and raw_vertex.rs do
    /// it, over every 8- and 16-bit raw value and a sweep of floats, for NFS
    /// UR's race matrix (u = 64 s - 32) and others with a third column.
    #[test]
    fn raw_form_matches_uv() {
        let matrices: [[f32; 12]; 3] = [
            [64.0, 0.0, 0.0, 0.0, 64.0, 0.0, 0.0, 0.0, 1.0, -32.0, -32.0, 1.0],
            [1.0999756, 0.0, 0.0, 0.0, -0.8937378, 0.0, 3.0, 5.0, 0.0, 0.4921875, 0.390625, 1.0],
            [-3.25, 0.0, 0.0, 0.0, 0.0078125, 0.0, 0.0, 0.0, 7.0, 1.0e-3, -2.5, 1.0],
        ];
        for matrix in matrices {
            for (format, values) in [
                (VertexFormat(2 << 7 | 1), (0..256).map(|v| v as f32).collect::<Vec<_>>()),
                (VertexFormat(2 << 7 | 2), (0..65536).map(|v| v as f32).collect()),
                (VertexFormat(3 << 7 | 3), (-4000..4000).map(|v| v as f32 * 0.013_7).collect()),
            ] {
                let texgen = Texgen::of(&ge_with(1 | 1 << 8, matrix), format).unwrap();
                let [su, sv, ou, ov] = texgen.raw_form(format).expect("a raw form");
                let differing = values
                    .iter()
                    .filter(|&&value| {
                        let (u, v) = texgen.uv(&raw([0.0; 3], [value, 65535.0 - value]), None);
                        (value * su + ou).to_bits() != u.to_bits() || ((65535.0 - value) * sv + ov).to_bits() != v.to_bits()
                    })
                    .count();
                assert_eq!(differing, 0, "format {:x} matrix {matrix:?}", format.0);
            }
        }
    }

    /// Texgen the raw form can't do stays on the CPU: other sources, a
    /// coordinate from the other one, projective matrices.
    #[test]
    fn raw_form_only_for_a_scale_and_offset_of_the_texture_coordinates() {
        let format = VertexFormat(2 << 7 | 2);
        let plain = [64.0, 0.0, 0.0, 0.0, 64.0, 0.0, 0.0, 0.0, 1.0, -32.0, -32.0, 1.0];
        assert!(Texgen::of(&ge_with(1 | 1 << 8, plain), format).unwrap().raw_form(format).is_some());
        for source in [0, 2, 3] {
            assert!(Texgen::of(&ge_with(1 | source << 8, plain), format).unwrap().raw_form(format).is_none(), "source {source}");
        }
        let mut crossed = plain;
        crossed[3] = 0.5; // u from v too
        assert!(Texgen::of(&ge_with(1 | 1 << 8, crossed), format).unwrap().raw_form(format).is_none());
        let mut crossed = plain;
        crossed[1] = 0.5; // v from u too
        assert!(Texgen::of(&ge_with(1 | 1 << 8, crossed), format).unwrap().raw_form(format).is_none());
        let mut projective = plain;
        projective[11] = 2.0;
        assert!(Texgen::of(&ge_with(1 | 1 << 8, projective), format).unwrap().raw_form(format).is_none());
    }

    /// `raw_rows` only for the normalized normal of an unskinned format with
    /// normals, not projective, in draws not lit with lights; with them `uv`.
    #[test]
    fn raw_rows_only_for_the_normal_of_unlit_unskinned_draws() {
        let matrix = [-0.0849, -0.0043, 0.0, -0.4923, 0.0205, 0.0, 0.0195, 0.4996, 0.0, 0.5, -0.15, 1.0];
        let format = VertexFormat(0x142);
        let of = |source: u32, matrix| Texgen::of(&ge_with(1 | source << 8, matrix), format).unwrap();
        let texgen = of(2, matrix);
        let [u, v] = texgen.raw_rows(format, false).expect("rows");
        let normal = texgen.normal_source(Some([0.3, -0.2, 0.7]));
        let row = |r: [f32; 4]| normal[0] * r[0] + normal[1] * r[1] + normal[2] * r[2] + r[3];
        assert_eq!((row(u), row(v)), texgen.uv(&raw([0.0; 3], [0.0; 2]), Some([0.3, -0.2, 0.7])));
        assert!(texgen.goes_raw(format, false) && !texgen.goes_raw(format, true), "lit with lights: no program");
        for source in [0, 1, 3] {
            assert!(of(source, matrix).raw_rows(format, false).is_none(), "source {source}");
        }
        let mut projective = matrix;
        projective[8] = 0.5;
        assert!(of(2, projective).raw_rows(format, false).is_none());
        assert!(texgen.raw_rows(VertexFormat(0x142 | 1 << 9), false).is_none(), "skinned");
        assert!(texgen.raw_rows(VertexFormat(0x102), false).is_none(), "no normals");
    }

    #[test]
    fn only_mode_1_is_texgen() {
        let matrix = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        assert!(Texgen::of(&ge_with(0, matrix), POSITION_16).is_none());
        assert!(Texgen::of(&ge_with(2, matrix), POSITION_16).is_none());
        assert!(Texgen::of(&ge_with(1, matrix), POSITION_16).is_some());
    }

    #[test]
    fn position_source_maps_the_model_position() {
        // u = x / 2 + 0.5, v = -y / 2 + 0.5 (columns: x, y, z, translation).
        let matrix = [0.5, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0];
        let texgen = Texgen::of(&ge_with(1, matrix), POSITION_16).unwrap();
        assert!(!texgen.projective);
        // Raw 16-bit positions: 16384 = 0.5.
        assert_eq!(texgen.uv(&raw([16384.0, -32768.0, 0.0], [0.0; 2]), None), (0.75, 1.0));
    }

    #[test]
    fn texcoord_source_ignores_the_third_column() {
        // u8 texture coordinates (1/128); m[8] multiplies z = 0.
        let format = VertexFormat(1 | 2 << 7);
        let matrix = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 5.0, 0.25, 0.0, 1.0];
        let texgen = Texgen::of(&ge_with(1 | 1 << 8, matrix), format).unwrap();
        assert!(!texgen.projective);
        assert_eq!(texgen.uv(&raw([0.0; 3], [64.0, 32.0]), None), (1.25, 0.5));
    }

    #[test]
    fn normal_sources_and_projection() {
        let matrix = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let normalized = Texgen::of(&ge_with(1 | 2 << 8, matrix), POSITION_16).unwrap();
        // w = z + 1 = 1.8 for the normalized (0.6, 0, 0.8).
        assert!(normalized.projective);
        let (u, v) = normalized.uv(&raw([0.0; 3], [0.0; 2]), Some([3.0, 0.0, 4.0]));
        assert!((u - 0.6 / 1.8).abs() < 1e-6 && v == 0.0, "{u} {v}");
        let plain = Texgen::of(&ge_with(1 | 3 << 8, matrix), POSITION_16).unwrap();
        let (u, _) = plain.uv(&raw([0.0; 3], [0.0; 2]), Some([3.0, 0.0, 4.0]));
        assert!((u - 3.0 / 5.0).abs() < 1e-6, "{u}");
        assert!(plain.needs_normal() && !Texgen::of(&ge_with(1, matrix), POSITION_16).unwrap().needs_normal());
    }

    /// Phantasy Star Portable's enemies (2026-12-21): the bones turn the
    /// model into view space, the texgen matrix is a fixed map of the view
    /// space normal's x and y onto the glow texture. Source: the skinned
    /// normal (normalized), and for texgen from the position the skinned one.
    #[test]
    fn texgen_of_skinned_vertices_takes_the_skinned_vertex() {
        let upload = |ge: &mut GeState, number: u8, data: u8, values: &[f32]| {
            ge.set_register(Command((number as u32) << 24));
            for value in values {
                ge.set_register(Command(((data as u32) << 24) | (value.to_bits() >> 8)));
            }
        };
        let matrix = [0.5, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0];
        // s16 normals and positions, two u8 weights.
        let format = VertexFormat(2 << 5 | 2 << 7 | 1 << 9 | 1 << 14);
        // Both bones: model z -> view x, model x -> view y, model y -> view z, 8 times as large; the second moves too.
        let turn = [0.0, 8.0, 0.0, 0.0, 0.0, 8.0, 8.0, 0.0, 0.0];
        let vertex = Raw3d { weights: [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ..raw([16384.0, 0.0, 0.0], [0.0; 2]) };
        let texgen_of = |source: u32| {
            let mut ge = ge_with(1 | source << 8, matrix);
            for (register, value) in [(op::VIEWPORT_X_SCALE, 240.0f32), (op::VIEWPORT_Y_SCALE, -136.0), (op::VIEWPORT_Z_SCALE, -100.0)] {
                ge.set_register(Command(((register as u32) << 24) | (value.to_bits() >> 8)));
            }
            let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &identity);
            upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &identity);
            let projection = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
            upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
            let bones: Vec<f32> = turn.iter().copied().chain([0.0; 3]).chain(turn).chain([0.0, 0.5, 0.0]).collect();
            upload(&mut ge, op::BONE_MATRIX_NUMBER, op::BONE_MATRIX_DATA, &bones);
            let (transform, texgen) = (Transform::new(&ge, format), Texgen::of(&ge, format).unwrap());
            let mut made = FrameVertex::default();
            transform.apply_texgen(&texgen, &vertex, Some([0.0, 0.0, 0.7]), &mut made);
            (made.u, made.v)
        };
        // The normal along model z looks along view x: u = 0.5 + 0.5, v = 0.5.
        let (u, v) = texgen_of(2);
        assert!((u - 1.0).abs() < 1e-5 && (v - 0.5).abs() < 1e-5, "{u} {v}");
        // Position (0.5, 0, 0) -> view y 4 + 0.25: v = 0.5 - 0.5 * 4.25.
        let (u, v) = texgen_of(0);
        assert!((u - 0.5).abs() < 1e-5 && (v + 1.625).abs() < 1e-5, "{u} {v}");
    }

    /// A projective texgen (TEXTURE_MAP_MODE 1, the matrix's third row not
    /// (0, 0, 0, 1)) divides per PIXEL on the GE: s, t and q are interpolated
    /// with perspective and s / q, t / q taken at each pixel (PPSSPP: a
    /// projective texture lookup). Our corners carry u, v and w; the GPU
    /// interpolates u with weights 1 / w. With u = s / q, v = t / q and
    /// w / q as the corner's w, that is (sum l s / w) / (sum l q / w), the
    /// GE's value; the corner's position and depth stay (x, y and z are
    /// already divided, the vertex program scales them by w only to steer
    /// the interpolation). Kenka Bancho's car reflections: q per corner
    /// 0.4..1.2 from the normals; divided per corner (as before) the
    /// reflection swam over each triangle and flickered on a moving car.
    #[test]
    fn projective_texgen_interpolates_like_the_ge_per_pixel() {
        let set = |ge: &mut GeState, opcode: u8, data: u32| ge.set_register(Command(((opcode as u32) << 24) | data));
        let set_float = |ge: &mut GeState, opcode: u8, value: f32| ge.set_register(Command(((opcode as u32) << 24) | (value.to_bits() >> 8)));
        let upload = |ge: &mut GeState, number: u8, data: u8, values: &[f32]| {
            ge.set_register(Command((number as u32) << 24));
            for value in values {
                ge.set_register(Command(((data as u32) << 24) | (value.to_bits() >> 8)));
            }
        };
        // KB's taxi reflection (carmove96b.bin, prim 4636's texgen matrix), source 2: normalized normals.
        let matrix = [0.0022639632, 0.38957214, 0.017970085, -0.38694, 0.0, 0.04874897, 0.048696518, -0.018112183, 0.3865204, 0.5, 0.5, 0.7999878];
        let mut ge = ge_with(1 | 2 << 8, matrix);
        set_float(&mut ge, op::VIEWPORT_X_SCALE, 240.0);
        set_float(&mut ge, op::VIEWPORT_Y_SCALE, -136.0);
        set_float(&mut ge, op::VIEWPORT_X_CENTER, 2048.0);
        set_float(&mut ge, op::VIEWPORT_Y_CENTER, 2048.0);
        set_float(&mut ge, op::VIEWPORT_Z_SCALE, -32767.5);
        set_float(&mut ge, op::VIEWPORT_Z_CENTER, 32767.5);
        set(&mut ge, op::SCREEN_OFFSET_X, (2048 - 240) << 4);
        set(&mut ge, op::SCREEN_OFFSET_Y, (2048 - 136) << 4);
        upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        // Perspective: w = -z, near plane at z = -1.
        upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &[1.5, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, -2.0, 0.0]);
        // Float positions, normals (as a lit car's: float).
        let format = VertexFormat(3 << 5 | 3 << 7);
        let transform = Transform::new(&ge, format);
        let texgen = Texgen::of(&ge, format).unwrap();
        assert!(texgen.projective);
        // A long triangle going into the distance (w 2 .. 12), normals turning: q 0.45 .. 1.15.
        let corners = [([-1.0, -0.5, -2.0], [0.0, 0.0, 1.0]), ([1.0, -0.5, -12.0], [0.2, 0.3, -0.93]), ([0.5, 0.8, -5.0], [-0.9, 0.1, 0.4])];
        let mut ge_side = [(0.0f32, 0.0f32, 0.0f32, 0.0f32); 3]; // s, t, q, clip w
        let mut ours = [FrameVertex::default(); 3];
        for (k, &(position, normal)) in corners.iter().enumerate() {
            let raw = raw(position, [0.0; 2]);
            let mut vertex = transform.frame_vertex(&raw, 0).expect("in front");
            let n = texgen.normal_source(Some(normal));
            let row = |i: usize| n[0] * matrix[i] + n[1] * matrix[3 + i] + n[2] * matrix[6 + i] + matrix[9 + i];
            ge_side[k] = (row(0), row(1), row(2), vertex.w);
            texgen.apply(&raw, Some(normal), &mut vertex);
            ours[k] = vertex;
        }
        let spread = ge_side.iter().map(|c| c.2).fold((f32::MAX, f32::MIN), |(lo, hi), q| (lo.min(q), hi.max(q)));
        assert!(spread.1 - spread.0 > 0.3, "q should vary: {spread:?}");
        for lambda in [[1.0 / 3.0; 3], [0.6, 0.3, 0.1], [0.1, 0.1, 0.8], [0.05, 0.9, 0.05], [0.45, 0.1, 0.45]] {
            // The GE: s, t, q with perspective, divided at the pixel.
            let ge_sum = |f: &dyn Fn(&(f32, f32, f32, f32)) -> f32| -> f64 { (0..3).map(|k| lambda[k] as f64 * f(&ge_side[k]) as f64 / ge_side[k].3 as f64).sum() };
            let q = ge_sum(&|c| c.2);
            let (s_ge, t_ge) = (ge_sum(&|c| c.0) / q, ge_sum(&|c| c.1) / q);
            // The GPU: u, v with perspective by our corners' w.
            let gpu = |f: &dyn Fn(&FrameVertex) -> f32| -> f64 {
                let (sum, weight) = (0..3).fold((0.0f64, 0.0f64), |(sum, weight), k| (sum + lambda[k] as f64 * f(&ours[k]) as f64 / ours[k].w as f64, weight + lambda[k] as f64 / ours[k].w as f64));
                sum / weight
            };
            let (u, v) = (gpu(&|c| c.u), gpu(&|c| c.v));
            assert!((u - s_ge).abs() < 1e-5 && (v - t_ge).abs() < 1e-5, "at {lambda:?}: ours ({u}, {v}), the GE ({s_ge}, {t_ge})");
        }
        // The corners themselves keep the GE's s / q, t / q and their place.
        for k in 0..3 {
            let (s, t, q, _) = ge_side[k];
            assert!((ours[k].u - s / q).abs() < 1e-6 && (ours[k].v - t / q).abs() < 1e-6);
        }
    }

    /// s16 normals read four at a time (`Normals4::gather`) are
    /// `normal_source`'s, through the kernel (a matrix that shows each part),
    /// the zero vector and the ends of the range among them.
    #[test]
    fn normals_read_four_at_a_time_give_the_same_texgen() {
        for (source, matrix) in [
            (2, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            (2, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0]),
            (2, [0.31, 0.12, 0.4, -0.2, 0.45, 0.1, 0.05, -0.3, 0.7, 0.5, 0.5, 1.0]),
            (3, [0.5, 0.25, 0.0, 0.1, -0.5, 0.0, 0.2, 0.0, 0.0, 0.5, 0.5, 1.0]),
        ] {
            let format = VertexFormat(0x142);
            let ge = ge_with(1 | source << 8, matrix);
            let (transform, texgen) = (Transform::new(&ge, format), Texgen::of(&ge, format).unwrap());
            let kernel = transform.texgen_kernel(&texgen).unwrap();
            let mut seed = 0x9E37_79B9u32;
            let mut next = move || {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 16) as u16
            };
            for round in 0..5000 {
                // 16-byte vertices: texture coordinates, normal, position.
                let mut halves = [0u16; 32];
                halves.iter_mut().for_each(|half| *half = next());
                for lane in 0..4 {
                    let normal = &mut halves[8 * lane + 2..8 * lane + 5];
                    match (round + lane) % 7 {
                        0 => normal.fill(0),
                        1 => normal.copy_from_slice(&[0x8000, 0x7FFF, 0x8000]),
                        2 => normal.copy_from_slice(&[0, 1, 0]),
                        _ => {}
                    }
                }
                let first = halves.as_ptr() as *const u8;
                for count in [4usize, 2] {
                    // Safe: four whole vertices of 16 bytes.
                    let (fields, normals) = unsafe {
                        (
                            crate::texgen_run::Fields4::gather(first, 16, count, 10, 0),
                            crate::texgen_run::Normals4::gather(first, 16, count, 4, format.normal_scale(), texgen.normalizes()),
                        )
                    };
                    let mut out = [FrameVertex::default(); 4];
                    kernel.transform4(&fields, [0; 4], &normals, &mut out[..count], &mut [0; 4]);
                    for (lane, vertex) in out[..count].iter().enumerate() {
                        let normal = [0, 1, 2].map(|k| halves[8 * lane + 2 + k] as i16 as f32 * (1.0 / 32768.0));
                        let (u, v) = texgen.uv(&raw([0.0; 3], [0.0; 2]), Some(normal));
                        assert_eq!([vertex.u, vertex.v].map(f32::to_bits), [u, v].map(f32::to_bits), "source {source} {normal:?}");
                    }
                }
            }
        }
    }

    /// `TexgenKernel::transform4` gives what `frame_vertex` and `uv` give,
    /// bit for bit, and `None` lanes as its behind mask: every source,
    /// projective texgens, fog, vertices on both sides of the near plane.
    #[test]
    fn texgen_kernel_matches_frame_vertex_and_uv() {
        let set = |ge: &mut GeState, opcode: u8, data: u32| ge.set_register(Command(((opcode as u32) << 24) | data));
        let set_float = |ge: &mut GeState, opcode: u8, value: f32| ge.set_register(Command(((opcode as u32) << 24) | (value.to_bits() >> 8)));
        let upload = |ge: &mut GeState, number: u8, data: u8, values: &[f32]| {
            ge.set_register(Command((number as u32) << 24));
            for value in values {
                ge.set_register(Command(((data as u32) << 24) | (value.to_bits() >> 8)));
            }
        };
        let matrices = [
            (1, [64.0, 0.0, 0.0, 0.0, 64.0, 0.0, 0.0, 0.0, 1.0, -32.0, -32.0, 1.0]),
            (1, [1.37, 0.21, 0.5, -0.33, 0.91, 0.25, 7.0, 3.0, 1.0, 0.125, -0.75, 1.0]),
            (0, [1.0999756, 0.0, 0.0, 0.0, 0.8937378, 0.0, 0.0, 0.0, 0.0, 0.4921875, 0.390625, 1.0]),
            (0, [0.3, -0.7, 0.01, 0.2, 0.6, -0.02, -0.4, 0.1, 0.003, 0.5, 0.25, 1.5]),
            (2, [0.5, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0]),
            (2, [0.31, 0.12, 0.4, -0.2, 0.45, 0.1, 0.05, -0.3, 0.7, 0.5, 0.5, 1.0]),
            (3, [0.5, 0.25, 0.0, 0.1, -0.5, 0.0, 0.2, 0.0, 0.0, 0.5, 0.5, 1.0]),
        ];
        // s16 positions, u16 texture coordinates, 565 colours (NFS UR's 0x112).
        let format = VertexFormat(2 | 4 << 2 | 2 << 7);
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed
        };
        for (source, matrix) in matrices {
            let mut ge = ge_with(1 | source << 8, matrix);
            set_float(&mut ge, op::VIEWPORT_X_SCALE, 240.0);
            set_float(&mut ge, op::VIEWPORT_Y_SCALE, -136.0);
            set_float(&mut ge, op::VIEWPORT_X_CENTER, 2048.0);
            set_float(&mut ge, op::VIEWPORT_Y_CENTER, 2048.0);
            set_float(&mut ge, op::VIEWPORT_Z_SCALE, -32767.5);
            set_float(&mut ge, op::VIEWPORT_Z_CENTER, 32767.5);
            set(&mut ge, op::SCREEN_OFFSET_X, (2048 - 240) << 4);
            set(&mut ge, op::SCREEN_OFFSET_Y, (2048 - 136) << 4);
            upload(&mut ge, op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA, &[0.9, 0.1, -0.2, 0.05, 1.1, 0.3, 0.2, -0.1, 0.8, 0.5, -0.25, -1.6]);
            upload(&mut ge, op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
            // Perspective: w = -z, near plane at z = -1.
            let projection = [1.5, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, -2.0, 0.0];
            upload(&mut ge, op::PROJECTION_MATRIX_NUMBER, op::PROJECTION_MATRIX_DATA, &projection);
            set(&mut ge, op::FOG_ENABLE, 1);
            set_float(&mut ge, op::FOG_END, 30.0);
            set_float(&mut ge, op::FOG_SCALE, 0.05);
            let transform = Transform::new(&ge, format);
            let texgen = Texgen::of(&ge, format).unwrap();
            let kernel = transform.texgen_kernel(&texgen).expect("unskinned");
            let (mut behind_seen, mut front_seen) = (0, 0);
            for _ in 0..2000 {
                let mut lanes = [[0.0f32; 4]; 5];
                let mut colors = [0u32; 4];
                let mut sources = [[0.0f32; 4]; 3];
                let mut raws = [raw([0.0; 3], [0.0; 2]); 4];
                let mut normals = [[0.0f32; 3]; 4];
                for lane in 0..4 {
                    // Positions up to 1.5 units (x 32768), many in front of
                    // the near plane, some behind it.
                    let p = [next() as u16 as i16 as f32 * 1.5, next() as u16 as i16 as f32 * 1.5, next() as u16 as i16 as f32];
                    let t = [(next() >> 16) as f32, (next() >> 16) as f32];
                    raws[lane] = raw(p, t);
                    for (field, value) in lanes.iter_mut().zip([p[0], p[1], p[2], t[0], t[1]]) {
                        field[lane] = value;
                    }
                    colors[lane] = next();
                    // s16 normals (x 1/32768), now and then zero.
                    let n = [next() as u16 as i16 as f32, next() as u16 as i16 as f32, next() as u16 as i16 as f32].map(|value| if next() % 16 == 0 { 0.0 } else { value / 32768.0 });
                    normals[lane] = n;
                    for (row, value) in sources.iter_mut().zip(texgen.normal_source(Some(n))) {
                        row[lane] = value;
                    }
                }
                let [x, y, z, u, v] = lanes;
                let fields = crate::texgen_run::Fields4::from_lanes(x, y, z, u, v);
                let sources = crate::texgen_run::Normals4::from_lanes(&sources);
                for count in [4usize, 3, 1] {
                    let mut out = [FrameVertex::default(); 4];
                    let mut front = [0x1234u16; 4];
                    kernel.transform4(&fields, colors, &sources, &mut out[..count], &mut front);
                    assert!(front.iter().all(|&flag| flag == 0 || flag == 0xFFFF));
                    let behind = front.iter().enumerate().fold(0u32, |mask, (lane, &flag)| mask | ((flag == 0) as u32) << lane) & ((1 << count) - 1);
                    for lane in 0..count {
                        match transform.frame_vertex(&raws[lane], colors[lane]).filter(|v| transform.screen_range().holds(v.x, v.y)) {
                            None => {
                                assert!(behind & (1 << lane) != 0, "lane {lane} should be behind");
                                behind_seen += 1;
                            }
                            Some(mut expected) => {
                                texgen.apply(&raws[lane], Some(normals[lane]), &mut expected);
                                assert!(behind & (1 << lane) == 0, "lane {lane} should be in front");
                                let bits = |v: &FrameVertex| [v.x, v.y, v.z, v.w, v.u, v.v, f32::from_bits(v.color), v.fog].map(f32::to_bits);
                                assert_eq!(bits(&out[lane]), bits(&expected), "source {source} {:?}", raws[lane]);
                                front_seen += 1;
                            }
                        }
                    }
                    assert_eq!(behind >> count, 0);
                }
            }
            assert!(behind_seen > 100 && front_seen > 100, "{behind_seen} {front_seen}");
            assert_eq!(texgen.projective, matrix[2] != 0.0 || matrix[5] != 0.0 || (matrix[8] != 0.0 && source != 1) || matrix[11] != 1.0);
        }
    }
}
