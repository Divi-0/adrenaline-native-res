//! Texgen draws on the CPU route (always: the Vita's GPU doesn't round its
//! float maths like the ARM, so raw texgen draws couldn't give the CPU
//! route's positions; the raw way was removed 2026-11-26), four vertices at a
//! time: `TexgenKernel::transform4` does what `Transform::frame_vertex`
//! and `Texgen::uv` do for one vertex, with the same operations in the same
//! order, so the vertices come out the same to the bit
//! (`recorder::record_texgen_run` uses it; the frame hashes are the
//! general path's).
//!
//! On the Vita with NEON (PPSSPP's ARM vertex decoder does its matrix work
//! with NEON too): ARMv7 NEON rounds after each multiply and add (VMLA is
//! not fused) and always to nearest, flushing denormals to zero; the
//! Vita's threads run the VFP that way too (FPSCR 0x03000000: FZ, DN,
//! round to nearest; debug command `fpscr`). 1 / w and the projective
//! texgen's divides are VFP divides per lane (NEON has no exact divide). On
//! the PC the same steps lane by lane.
//!
//! The Cortex-A9 stalls when NEON results go to the ARM side through
//! memory (and the lanes of a vector built in memory by ARM stores): the
//! fields are loaded into lanes directly (`Fields4::gather`), colours and
//! normals moved into lanes register to register, lanes taken out for the
//! divides the same way (the VFP's registers are NEON's), and the lanes'
//! "in front" flags stored for the caller to read a chunk later.
//!
//! NFS Underground Rivals' main menu draws ~32,000 such vertices per frame
//! (strips of ~160 vertices, s16 positions, u16 texture coordinates, 565
//! colours, texgen from the texture coordinates); the per-vertex general
//! path took ~1,500 Vita cycles per vertex.

use crate::frame::FrameVertex;
use crate::near_cut::ScreenRange;

/// `Transform::frame_vertex` with `Texgen::uv`'s texture coordinates, for
/// an unskinned draw (`Transform::texgen_kernel`).
#[derive(Clone, Copy, Debug)]
pub struct TexgenKernel {
    /// Clip = rows x (raw x, y, z, 1), row by row (`FastPath::rows`).
    pub(crate) rows: [[f32; 4]; 4],
    pub(crate) fog_row: Option<[f32; 4]>,
    pub(crate) viewport_origin: (f32, f32),
    pub(crate) viewport_scale: (f32, f32),
    pub(crate) depth_center: f32,
    pub(crate) depth_scale: f32,
    /// Texgen source (`Texgen::source`): 0 the position, 1 the texture
    /// coordinates (each times `source_scale`, its format scale), 2 and 3
    /// the normal, normalized or not: `transform4`'s `normal` as it is.
    pub(crate) source: u32,
    pub(crate) source_scale: f32,
    /// The texgen matrix, 4x3, column by column (`Texgen::matrix`).
    pub(crate) matrix: [f32; 12],
    pub(crate) projective: bool,
    /// Where the GE takes corners on the screen (`Transform::screen_range`).
    pub(crate) range: ScreenRange,
}

/// Four vertices' raw position and texture coordinates, lane by lane, as
/// `VertexFormat::decode_3d` gives them.
#[derive(Clone, Copy)]
pub struct Fields4 {
    x: F4,
    y: F4,
    z: F4,
    u: F4,
    v: F4,
}

impl Fields4 {
    /// From the four vertices' values.
    #[inline(always)]
    pub fn from_lanes(x: [f32; 4], y: [f32; 4], z: [f32; 4], u: [f32; 4], v: [f32; 4]) -> Fields4 {
        Fields4 { x: F4::from_lanes(x), y: F4::from_lanes(y), z: F4::from_lanes(z), u: F4::from_lanes(u), v: F4::from_lanes(v) }
    }

    /// s16 positions at `position_offset` and u16 texture coordinates at
    /// `texcoord_offset` of the vertices at `first + lane x stride` (lanes
    /// from `count` on: the last vertex again), each value as `as f32`
    /// makes it (exact).
    ///
    /// # Safety
    /// The `count` vertices' fields must be readable, at even addresses.
    #[inline(always)]
    pub unsafe fn gather(first: *const u8, stride: usize, count: usize, position_offset: usize, texcoord_offset: usize) -> Fields4 {
        let vertex = |lane: usize| first.add(lane.min(count - 1) * stride);
        let p = [0, 1, 2, 3].map(|lane| vertex(lane).add(position_offset).cast::<i16>());
        let t = [0, 1, 2, 3].map(|lane| vertex(lane).add(texcoord_offset).cast::<u16>());
        Fields4 {
            x: F4::gather_i16(p),
            y: F4::gather_i16(p.map(|at| at.add(1))),
            z: F4::gather_i16(p.map(|at| at.add(2))),
            u: F4::gather_u16(t),
            v: F4::gather_u16(t.map(|at| at.add(1))),
        }
    }
}

impl Fields4 {
    /// Float positions at `position_offset` of the vertices at `first + lane
    /// x stride` (lanes as `gather`'s), for texgen from the position: the
    /// texture coordinates aren't read (0).
    ///
    /// # Safety
    /// The `count` vertices' positions must be readable, at addresses that
    /// are multiples of 4.
    #[inline(always)]
    pub unsafe fn gather_positions(first: *const u8, stride: usize, count: usize, position_offset: usize) -> Fields4 {
        let [x, y, z] = F4::gather_xyz([0, 1, 2, 3].map(|lane: usize| first.add(lane.min(count - 1) * stride + position_offset).cast::<f32>()));
        Fields4 { x, y, z, u: F4::splat(0.0), v: F4::splat(0.0) }
    }
}

/// Four vertices' texgen sources where they come from the normals
/// (`Texgen::normal_source`), lane by lane.
#[derive(Clone, Copy)]
pub struct Normals4([F4; 3]);

impl Normals4 {
    /// From the four vertices' source vectors.
    #[inline(always)]
    pub fn from_lanes(sources: &[[f32; 4]; 3]) -> Normals4 {
        Normals4(sources.map(F4::from_lanes))
    }

    /// For texgen from anything else: not read.
    #[inline(always)]
    pub fn unused() -> Normals4 {
        Normals4([F4::splat(0.0); 3])
    }

    /// The s16 normals at `normal_offset` of the vertices at `first + lane x
    /// stride` (lanes as `Fields4::gather`'s), each value times `scale`, and
    /// `normalized` (texgen source 2) as `lighting::normalize_or_001`.
    ///
    /// # Safety
    /// As `Fields4::gather`.
    #[inline(always)]
    pub unsafe fn gather(first: *const u8, stride: usize, count: usize, normal_offset: usize, scale: f32, normalized: bool) -> Normals4 {
        let at = [0, 1, 2, 3].map(|lane| first.add(lane.min(count - 1) * stride + normal_offset).cast::<i16>());
        let [x, y, z] = [0, 1, 2].map(|row| F4::gather_i16(at.map(|at| at.add(row))).mul_n(scale));
        if !normalized {
            return Normals4([x, y, z]);
        }
        // The same steps in the same order as `lighting::inverse_sqrt`: a
        // first guess from the bits, three Newton steps.
        let length2 = x.mul(x).add(y.mul(y)).add(z.mul(z));
        let half = length2.mul_n(0.5);
        let mut scale = length2.inverse_sqrt_guess();
        for _ in 0..3 {
            scale = scale.mul(F4::splat(1.5).sub(half.mul(scale).mul(scale)));
        }
        // (0, 0, 1) for the zero vector. (16 bits: never infinite.)
        let or = |value: F4, instead: f32| length2.where_above_zero(value.mul(scale), F4::splat(instead));
        Normals4([or(x, 0.0), or(y, 0.0), or(z, 1.0)])
    }
}

impl TexgenKernel {
    /// Four vertices to the frame, with their finished colours and (texgen
    /// from the normal) source vectors: `out[n]` for lanes n < out.len()
    /// (1..=4; the other lanes are worked out but not stored). `front[n]`:
    /// 0xFFFF if lane n is in front of the near plane and in the GE's screen
    /// range, else 0 (`near_cut::cut` decides about its triangles; behind the
    /// plane, where `frame_vertex` gives `None`, its `out` entry is garbage).
    #[inline(always)]
    pub fn transform4(&self, fields: &Fields4, colors: [u32; 4], normal: &Normals4, out: &mut [FrameVertex], front: &mut [u16; 4]) {
        let Fields4 { x, y, z, u: raw_u, v: raw_v } = *fields;
        // ((r0 x + r1 y) + r2 z) + r3 per row, as `frame_vertex`'s dot.
        let dot = |r: &[f32; 4]| x.mul_n(r[0]).mla_n(y, r[1]).mla_n(z, r[2]).add(F4::splat(r[3]));
        let clip_w = dot(&self.rows[3]);
        let clip_z = dot(&self.rows[2]);
        // 1 / w per lane on the VFP (exact; NEON's estimate isn't).
        let w = clip_w.lanes();
        let over_w = F4::from_lanes([1.0 / w[0], 1.0 / w[1], 1.0 / w[2], 1.0 / w[3]]);
        // origin + (scale x clip) x (1 / w).
        let screen_x = F4::splat(self.viewport_origin.0).add(dot(&self.rows[0]).mul_n(self.viewport_scale.0).mul(over_w));
        let screen_y = F4::splat(self.viewport_origin.1).add(dot(&self.rows[1]).mul_n(self.viewport_scale.1).mul(over_w));
        F4::store_front(clip_z, clip_w, screen_x, screen_y, &self.range, front);
        let depth = F4::splat(self.depth_center).add(clip_z.mul_n(self.depth_scale).mul(over_w)).clamp01();
        let fog = match &self.fog_row {
            // Cut to the GE's 8 bits per lane, as `frame_vertex`.
            Some(row) => dot(row).ge_fog_factor(),
            None => F4::splat(1.0),
        };
        // `Texgen::uv`: source x matrix, row i as
        // ((s0 m[i] + s1 m[3 + i]) + s2 m[6 + i]) + m[9 + i].
        let s = self.source_scale;
        let source = match self.source {
            0 => [x.mul_n(s), y.mul_n(s), z.mul_n(s)],
            1 => [raw_u.mul_n(s), raw_v.mul_n(s), F4::splat(0.0)],
            _ => normal.0,
        };
        let m = &self.matrix;
        let row = |i: usize| source[0].mul_n(m[i]).mla_n(source[1], m[3 + i]).mla_n(source[2], m[6 + i]).add(F4::splat(m[9 + i]));
        let (mut u, mut v) = (row(0), row(1));
        let mut corner_w = clip_w;
        if self.projective {
            // (Divided in every lane, kept where q isn't 0.)
            let q = row(2);
            (u, v) = (q.where_zero(u, u.div(q)), q.where_zero(v, v.div(q)));
            // `Texgen::apply`: w / q where q > 0, the GE's per-pixel divide.
            if crate::transform::PROJECTIVE_PER_PIXEL.load(core::sync::atomic::Ordering::Relaxed) {
                corner_w = q.where_above_zero(clip_w.div(q), clip_w);
            }
        }
        F4::store(out, [screen_x, screen_y, depth, corner_w, u, v, F4::from_bits(colors), fog]);
    }
}

/// Four f32 lanes: NEON on the Vita.
#[cfg(target_arch = "arm")]
#[derive(Clone, Copy)]
pub(crate) struct F4(pub(crate) core::arch::arm::float32x4_t);

// Safe throughout: the Vita's Cortex-A9 has NEON (the target enables it);
// loads and stores touch exactly the lanes' memory.
#[cfg(target_arch = "arm")]
impl F4 {
    /// Register to register (VMOV into the lanes).
    #[inline(always)]
    pub(crate) fn from_lanes(lanes: [f32; 4]) -> F4 {
        use core::arch::arm::{vdupq_n_f32, vsetq_lane_f32};
        unsafe {
            let v = vsetq_lane_f32::<0>(lanes[0], vdupq_n_f32(0.0));
            let v = vsetq_lane_f32::<1>(lanes[1], v);
            let v = vsetq_lane_f32::<2>(lanes[2], v);
            F4(vsetq_lane_f32::<3>(lanes[3], v))
        }
    }

    /// The four floats at `at` (4-byte aligned).
    #[inline(always)]
    pub(crate) unsafe fn load(at: *const f32) -> F4 {
        F4(core::arch::arm::vld1q_f32(at))
    }

    #[inline(always)]
    pub(crate) unsafe fn store_at(self, at: *mut f32) {
        core::arch::arm::vst1q_f32(at, self.0)
    }

    /// Lanes 0, 1 of self, then 0, 1 of `other`.
    #[inline(always)]
    pub(crate) fn low_with_low(self, other: F4) -> F4 {
        use core::arch::arm::{vcombine_f32, vget_low_f32};
        unsafe { F4(vcombine_f32(vget_low_f32(self.0), vget_low_f32(other.0))) }
    }

    /// Lanes 0, 1 of self, then 2, 3 of `other`.
    #[inline(always)]
    pub(crate) fn low_with_high(self, other: F4) -> F4 {
        use core::arch::arm::{vcombine_f32, vget_high_f32, vget_low_f32};
        unsafe { F4(vcombine_f32(vget_low_f32(self.0), vget_high_f32(other.0))) }
    }

    /// Lanes 2, 3 of self, then 2, 3 of `other`.
    #[inline(always)]
    pub(crate) fn high_with_high(self, other: F4) -> F4 {
        use core::arch::arm::{vcombine_f32, vget_high_f32};
        unsafe { F4(vcombine_f32(vget_high_f32(self.0), vget_high_f32(other.0))) }
    }

    /// Lane 0 of self, of `other`, lane 2 of self, of `other`.
    #[inline(always)]
    pub(crate) fn evens_with_evens(self, other: F4) -> F4 {
        unsafe { F4(core::arch::arm::vtrnq_f32(self.0, other.0).0) }
    }

    /// `(self as i32).wrapping_add(plus) as f32` per lane.
    #[inline(always)]
    pub(crate) fn whole_plus(self, plus: [i32; 4]) -> F4 {
        use core::arch::arm::{vaddq_s32, vcvtq_f32_s32, vcvtq_s32_f32, vld1q_s32};
        unsafe { F4(vcvtq_f32_s32(vaddq_s32(vcvtq_s32_f32(self.0), vld1q_s32(plus.as_ptr())))) }
    }

    /// `above` in the lanes where self > `than`, else `not`.
    #[inline(always)]
    pub(crate) fn where_above(self, than: F4, above: F4, not: F4) -> F4 {
        use core::arch::arm::{vbslq_f32, vcgtq_f32};
        unsafe { F4(vbslq_f32(vcgtq_f32(self.0, than.0), above.0, not.0)) }
    }

    /// `equal` in the lanes where self is `value`, else `not`.
    #[inline(always)]
    pub(crate) fn where_equal(self, value: f32, equal: F4, not: F4) -> F4 {
        use core::arch::arm::{vbslq_f32, vceqq_f32, vdupq_n_f32};
        unsafe { F4(vbslq_f32(vceqq_f32(self.0, vdupq_n_f32(value)), equal.0, not.0)) }
    }

    /// The bits as lanes (ARM registers into NEON).
    #[inline(always)]
    fn from_bits(lanes: [u32; 4]) -> F4 {
        use core::arch::arm::{vdupq_n_u32, vreinterpretq_f32_u32, vsetq_lane_u32};
        unsafe {
            let v = vsetq_lane_u32::<0>(lanes[0], vdupq_n_u32(0));
            let v = vsetq_lane_u32::<1>(lanes[1], v);
            let v = vsetq_lane_u32::<2>(lanes[2], v);
            F4(vreinterpretq_f32_u32(vsetq_lane_u32::<3>(lanes[3], v)))
        }
    }

    /// The lanes as VFP values (the same registers: no memory).
    #[inline(always)]
    pub(crate) fn lanes(self) -> [f32; 4] {
        use core::arch::arm::vgetq_lane_f32;
        unsafe { [vgetq_lane_f32::<0>(self.0), vgetq_lane_f32::<1>(self.0), vgetq_lane_f32::<2>(self.0), vgetq_lane_f32::<3>(self.0)] }
    }

    /// The i16s at `at` (2-byte aligned), each `as f32`.
    #[inline(always)]
    pub(crate) unsafe fn gather_i16(at: [*const i16; 4]) -> F4 {
        use core::arch::arm::{vcvtq_f32_s32, vdup_n_s16, vld1_lane_s16, vmovl_s16};
        let v = vld1_lane_s16::<0>(at[0], vdup_n_s16(0));
        let v = vld1_lane_s16::<1>(at[1], v);
        let v = vld1_lane_s16::<2>(at[2], v);
        let v = vld1_lane_s16::<3>(at[3], v);
        F4(vcvtq_f32_s32(vmovl_s16(v)))
    }

    /// The three floats at each of `at` (4-byte aligned): the first of each,
    /// the second, the third.
    #[inline(always)]
    pub(crate) unsafe fn gather_xyz(at: [*const f32; 4]) -> [F4; 3] {
        use core::arch::arm::{float32x4x3_t, vdupq_n_f32, vld3q_lane_f32};
        let zero = vdupq_n_f32(0.0);
        let v = vld3q_lane_f32::<0>(at[0], float32x4x3_t(zero, zero, zero));
        let v = vld3q_lane_f32::<1>(at[1], v);
        let v = vld3q_lane_f32::<2>(at[2], v);
        let v = vld3q_lane_f32::<3>(at[3], v);
        [F4(v.0), F4(v.1), F4(v.2)]
    }

    /// The u16s at `at` (2-byte aligned), each `as f32`.
    #[inline(always)]
    pub(crate) unsafe fn gather_u16(at: [*const u16; 4]) -> F4 {
        use core::arch::arm::{vcvtq_f32_u32, vdup_n_u16, vld1_lane_u16, vmovl_u16};
        let v = vld1_lane_u16::<0>(at[0], vdup_n_u16(0));
        let v = vld1_lane_u16::<1>(at[1], v);
        let v = vld1_lane_u16::<2>(at[2], v);
        let v = vld1_lane_u16::<3>(at[3], v);
        F4(vcvtq_f32_u32(vmovl_u16(v)))
    }

    #[inline(always)]
    pub(crate) fn splat(value: f32) -> F4 {
        unsafe { F4(core::arch::arm::vdupq_n_f32(value)) }
    }

    #[inline(always)]
    pub(crate) fn add(self, other: F4) -> F4 {
        unsafe { F4(core::arch::arm::vaddq_f32(self.0, other.0)) }
    }

    /// The smaller one per lane (NaN: NaN).
    #[inline(always)]
    pub(crate) fn min(self, other: F4) -> F4 {
        unsafe { F4(core::arch::arm::vminq_f32(self.0, other.0)) }
    }

    /// The larger one per lane (NaN: NaN).
    #[inline(always)]
    pub(crate) fn max(self, other: F4) -> F4 {
        unsafe { F4(core::arch::arm::vmaxq_f32(self.0, other.0)) }
    }

    #[inline(always)]
    pub(crate) fn mul(self, other: F4) -> F4 {
        unsafe { F4(core::arch::arm::vmulq_f32(self.0, other.0)) }
    }

    /// 1 / self to ~22 bits.
    #[inline(always)]
    pub(crate) fn inverse_estimate(self) -> F4 {
        use core::arch::arm::{vmulq_f32, vrecpeq_f32, vrecpsq_f32};
        unsafe {
            let guess = vrecpeq_f32(self.0);
            let guess = vmulq_f32(guess, vrecpsq_f32(guess, self.0));
            F4(vmulq_f32(guess, vrecpsq_f32(guess, self.0)))
        }
    }

    /// The floats at `at` (4-byte aligned).
    #[inline(always)]
    pub(crate) unsafe fn gather(at: [*const f32; 4]) -> F4 {
        use core::arch::arm::{vdupq_n_f32, vld1q_lane_f32};
        let v = vld1q_lane_f32::<0>(at[0], vdupq_n_f32(0.0));
        let v = vld1q_lane_f32::<1>(at[1], v);
        let v = vld1q_lane_f32::<2>(at[2], v);
        F4(vld1q_lane_f32::<3>(at[3], v))
    }

    /// self x n.
    #[inline(always)]
    pub(crate) fn mul_n(self, n: f32) -> F4 {
        unsafe { F4(core::arch::arm::vmulq_n_f32(self.0, n)) }
    }

    #[inline(always)]
    pub(crate) fn sub(self, other: F4) -> F4 {
        unsafe { F4(core::arch::arm::vsubq_f32(self.0, other.0)) }
    }

    /// self / other, lane by lane on the VFP (exact).
    #[inline(always)]
    fn div(self, other: F4) -> F4 {
        let (a, b) = (self.lanes(), other.lanes());
        F4::from_lanes([a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3]])
    }

    /// `lighting::inverse_sqrt`'s first guess.
    #[inline(always)]
    fn inverse_sqrt_guess(self) -> F4 {
        use core::arch::arm::{vdupq_n_u32, vreinterpretq_f32_u32, vreinterpretq_u32_f32, vshrq_n_u32, vsubq_u32};
        unsafe { F4(vreinterpretq_f32_u32(vsubq_u32(vdupq_n_u32(0x5F37_59DF), vshrq_n_u32::<1>(vreinterpretq_u32_f32(self.0))))) }
    }

    /// Per lane of self: `above` where it is above 0, else `not` (NaN: `not`).
    #[inline(always)]
    fn where_above_zero(self, above: F4, not: F4) -> F4 {
        use core::arch::arm::{vbslq_f32, vcgtq_f32, vdupq_n_f32};
        unsafe { F4(vbslq_f32(vcgtq_f32(self.0, vdupq_n_f32(0.0)), above.0, not.0)) }
    }

    /// Per lane of self: `zero` where it is 0 (or -0), else `not`.
    #[inline(always)]
    fn where_zero(self, zero: F4, not: F4) -> F4 {
        use core::arch::arm::{vbslq_f32, vceqq_f32, vdupq_n_f32};
        unsafe { F4(vbslq_f32(vceqq_f32(self.0, vdupq_n_f32(0.0)), zero.0, not.0)) }
    }

    /// `transform::ge_fog_factor` per lane: 0 where the sign is set, 255 / 256
    /// where it isn't below that, else cut to 1 / 256 (not negative: the
    /// conversion's cut is the floor).
    #[inline(always)]
    fn ge_fog_factor(self) -> F4 {
        use core::arch::arm::{vbslq_f32, vcltq_f32, vcltq_s32, vcvtq_f32_s32, vcvtq_s32_f32, vdupq_n_f32, vdupq_n_s32, vmulq_n_f32, vreinterpretq_s32_f32};
        if !crate::transform::FOG_8BIT.load(core::sync::atomic::Ordering::Relaxed) {
            return self;
        }
        unsafe {
            let most = vdupq_n_f32(255.0 / 256.0);
            let cut = vmulq_n_f32(vcvtq_f32_s32(vcvtq_s32_f32(vmulq_n_f32(self.0, 256.0))), 1.0 / 256.0);
            let capped = vbslq_f32(vcltq_f32(self.0, most), cut, most);
            let negative = vcltq_s32(vreinterpretq_s32_f32(self.0), vdupq_n_s32(0));
            F4(vbslq_f32(negative, vdupq_n_f32(0.0), capped))
        }
    }

    /// self + a x n, the product rounded before the add (VMLA).
    #[inline(always)]
    pub(crate) fn mla_n(self, a: F4, n: f32) -> F4 {
        unsafe { F4(core::arch::arm::vmlaq_n_f32(self.0, a.0, n)) }
    }

    /// `f32::clamp(0.0, 1.0)` per lane: below 0 -> 0, then above 1 -> 1
    /// (NaN and -0 kept, unlike VMAX / VMIN).
    #[inline(always)]
    fn clamp01(self) -> F4 {
        use core::arch::arm::{vbslq_f32, vcgtq_f32, vcltq_f32, vdupq_n_f32};
        unsafe {
            let (zero, one) = (vdupq_n_f32(0.0), vdupq_n_f32(1.0));
            let low = vbslq_f32(vcltq_f32(self.0, zero), zero, self.0);
            F4(vbslq_f32(vcgtq_f32(low, one), one, low))
        }
    }

    /// One bit per lane below 0 (a NaN is not).
    #[inline(always)]
    pub(crate) fn below_zero(self) -> u32 {
        use core::arch::arm::{vandq_u32, vcltq_f32, vdupq_n_f32, vget_high_u32, vget_lane_u32, vget_low_u32, vld1q_u32, vorr_u32, vpadd_u32};
        unsafe {
            let bits = vandq_u32(vcltq_f32(self.0, vdupq_n_f32(0.0)), vld1q_u32([1, 2, 4, 8].as_ptr()));
            let half = vorr_u32(vget_low_u32(bits), vget_high_u32(bits));
            vget_lane_u32::<0>(vpadd_u32(half, half))
        }
    }

    /// Whether every lane is 0 or above (a NaN is not).
    #[inline(always)]
    pub(crate) fn at_or_above_zero(self) -> bool {
        use core::arch::arm::{vand_u32, vcgeq_f32, vdupq_n_f32, vget_high_u32, vget_lane_u32, vget_low_u32, vpmin_u32};
        unsafe {
            let bits = vcgeq_f32(self.0, vdupq_n_f32(0.0));
            let half = vand_u32(vget_low_u32(bits), vget_high_u32(bits));
            vget_lane_u32::<0>(vpmin_u32(half, half)) != 0
        }
    }

    /// `front[n]` = 0xFFFF where z >= -w && w > 0 (in front of the near
    /// plane) and x, y lie in `range`, else 0; one NEON store, read by the
    /// caller later.
    #[inline(always)]
    fn store_front(z: F4, w: F4, x: F4, y: F4, range: &ScreenRange, front: &mut [u16; 4]) {
        use core::arch::arm::{vandq_u32, vcgeq_f32, vcgtq_f32, vcltq_f32, vdupq_n_f32, vmovn_u32, vnegq_f32, vst1_u16};
        unsafe {
            let ahead = vandq_u32(vcgeq_f32(z.0, vnegq_f32(w.0)), vcgtq_f32(w.0, vdupq_n_f32(0.0)));
            let within = |at: F4, axis: usize| vandq_u32(vcgeq_f32(at.0, vdupq_n_f32(range.low[axis])), vcltq_f32(at.0, vdupq_n_f32(range.high[axis])));
            vst1_u16(front.as_mut_ptr(), vmovn_u32(vandq_u32(ahead, vandq_u32(within(x, 0), within(y, 1)))));
        }
    }

    /// `out[n]` = lane n of the eight fields (x, y, z, w, u, v, colour,
    /// fog: `FrameVertex`'s order) for n < out.len(): two 4x4 transposes
    /// in registers and two 16-byte stores per vertex.
    #[inline(always)]
    fn store(out: &mut [FrameVertex], fields: [F4; 8]) {
        use core::arch::arm::{float32x4_t, vcombine_f32, vget_high_f32, vget_low_f32, vst1q_f32, vtrnq_f32};
        // Rows of a 4x4 block from its columns a, b, c, d.
        let transpose = |a: float32x4_t, b: float32x4_t, c: float32x4_t, d: float32x4_t| unsafe {
            let ab = vtrnq_f32(a, b); // (a0 b0 a2 b2), (a1 b1 a3 b3)
            let cd = vtrnq_f32(c, d);
            [
                vcombine_f32(vget_low_f32(ab.0), vget_low_f32(cd.0)),
                vcombine_f32(vget_low_f32(ab.1), vget_low_f32(cd.1)),
                vcombine_f32(vget_high_f32(ab.0), vget_high_f32(cd.0)),
                vcombine_f32(vget_high_f32(ab.1), vget_high_f32(cd.1)),
            ]
        };
        let low = transpose(fields[0].0, fields[1].0, fields[2].0, fields[3].0);
        let high = transpose(fields[4].0, fields[5].0, fields[6].0, fields[7].0);
        for (n, vertex) in out.iter_mut().take(4).enumerate() {
            // Safe: FrameVertex is 8 four-byte fields (repr(C)); the stores
            // write its two halves.
            unsafe {
                let at = (vertex as *mut FrameVertex).cast::<f32>();
                vst1q_f32(at, low[n]);
                vst1q_f32(at.add(4), high[n]);
            }
        }
    }
}

/// Four f32 lanes: the PC, each operation lane by lane (the same IEEE
/// single-precision results, but for denormals: NEON flushes them).
#[cfg(not(target_arch = "arm"))]
#[derive(Clone, Copy)]
pub(crate) struct F4([f32; 4]);

#[cfg(not(target_arch = "arm"))]
impl F4 {
    #[inline(always)]
    pub(crate) fn from_lanes(lanes: [f32; 4]) -> F4 {
        F4(lanes)
    }

    #[inline(always)]
    pub(crate) unsafe fn load(at: *const f32) -> F4 {
        F4((at as *const [f32; 4]).read_unaligned())
    }

    #[inline(always)]
    pub(crate) unsafe fn store_at(self, at: *mut f32) {
        (at as *mut [f32; 4]).write_unaligned(self.0)
    }

    #[inline(always)]
    pub(crate) fn low_with_low(self, other: F4) -> F4 {
        F4([self.0[0], self.0[1], other.0[0], other.0[1]])
    }

    #[inline(always)]
    pub(crate) fn low_with_high(self, other: F4) -> F4 {
        F4([self.0[0], self.0[1], other.0[2], other.0[3]])
    }

    #[inline(always)]
    pub(crate) fn high_with_high(self, other: F4) -> F4 {
        F4([self.0[2], self.0[3], other.0[2], other.0[3]])
    }

    #[inline(always)]
    pub(crate) fn evens_with_evens(self, other: F4) -> F4 {
        F4([self.0[0], other.0[0], self.0[2], other.0[2]])
    }

    #[inline(always)]
    pub(crate) fn whole_plus(self, plus: [i32; 4]) -> F4 {
        F4(core::array::from_fn(|lane| (self.0[lane] as i32).wrapping_add(plus[lane]) as f32))
    }

    #[inline(always)]
    pub(crate) fn where_above(self, than: F4, above: F4, not: F4) -> F4 {
        F4(core::array::from_fn(|lane| if self.0[lane] > than.0[lane] { above.0[lane] } else { not.0[lane] }))
    }

    #[inline(always)]
    pub(crate) fn where_equal(self, value: f32, equal: F4, not: F4) -> F4 {
        F4(core::array::from_fn(|lane| if self.0[lane] == value { equal.0[lane] } else { not.0[lane] }))
    }

    #[inline(always)]
    fn from_bits(lanes: [u32; 4]) -> F4 {
        F4(lanes.map(f32::from_bits))
    }

    #[inline(always)]
    pub(crate) fn lanes(self) -> [f32; 4] {
        self.0
    }

    #[inline(always)]
    pub(crate) unsafe fn gather_i16(at: [*const i16; 4]) -> F4 {
        F4(at.map(|at| at.read_unaligned() as f32))
    }

    #[inline(always)]
    pub(crate) unsafe fn gather_xyz(at: [*const f32; 4]) -> [F4; 3] {
        [0, 1, 2].map(|row| F4(at.map(|at| at.add(row).read_unaligned())))
    }

    #[inline(always)]
    pub(crate) unsafe fn gather_u16(at: [*const u16; 4]) -> F4 {
        F4(at.map(|at| at.read_unaligned() as f32))
    }

    #[inline(always)]
    pub(crate) fn splat(value: f32) -> F4 {
        F4([value; 4])
    }

    #[inline(always)]
    fn zip(self, other: F4, f: impl Fn(f32, f32) -> f32) -> F4 {
        F4(core::array::from_fn(|lane| f(self.0[lane], other.0[lane])))
    }

    #[inline(always)]
    pub(crate) fn add(self, other: F4) -> F4 {
        self.zip(other, |a, b| a + b)
    }

    #[inline(always)]
    pub(crate) fn min(self, other: F4) -> F4 {
        self.zip(other, |a, b| if a < b || a.is_nan() { a } else { b })
    }

    #[inline(always)]
    pub(crate) fn max(self, other: F4) -> F4 {
        self.zip(other, |a, b| if a > b || a.is_nan() { a } else { b })
    }

    #[inline(always)]
    pub(crate) fn mul(self, other: F4) -> F4 {
        self.zip(other, |a, b| a * b)
    }

    #[inline(always)]
    pub(crate) fn inverse_estimate(self) -> F4 {
        F4(self.0.map(|a| 1.0 / a))
    }

    #[inline(always)]
    pub(crate) unsafe fn gather(at: [*const f32; 4]) -> F4 {
        F4(at.map(|at| at.read_unaligned()))
    }

    #[inline(always)]
    pub(crate) fn mul_n(self, n: f32) -> F4 {
        F4(self.0.map(|a| a * n))
    }

    #[inline(always)]
    pub(crate) fn sub(self, other: F4) -> F4 {
        self.zip(other, |a, b| a - b)
    }

    #[inline(always)]
    fn div(self, other: F4) -> F4 {
        self.zip(other, |a, b| a / b)
    }

    #[inline(always)]
    fn inverse_sqrt_guess(self) -> F4 {
        F4(self.0.map(|a| f32::from_bits(0x5F37_59DFu32.wrapping_sub(a.to_bits() >> 1))))
    }

    #[inline(always)]
    fn where_above_zero(self, above: F4, not: F4) -> F4 {
        F4(core::array::from_fn(|lane| if self.0[lane] > 0.0 { above.0[lane] } else { not.0[lane] }))
    }

    #[inline(always)]
    fn where_zero(self, zero: F4, not: F4) -> F4 {
        F4(core::array::from_fn(|lane| if self.0[lane] == 0.0 { zero.0[lane] } else { not.0[lane] }))
    }

    #[inline(always)]
    fn ge_fog_factor(self) -> F4 {
        F4(self.0.map(crate::transform::ge_fog_factor))
    }

    #[inline(always)]
    pub(crate) fn mla_n(self, a: F4, n: f32) -> F4 {
        self.zip(a, |acc, a| acc + a * n)
    }

    #[inline(always)]
    fn clamp01(self) -> F4 {
        F4(self.0.map(|value| value.clamp(0.0, 1.0)))
    }

    #[inline(always)]
    pub(crate) fn below_zero(self) -> u32 {
        self.0.iter().enumerate().fold(0, |bits, (lane, &value)| bits | ((value < 0.0) as u32) << lane)
    }

    #[inline(always)]
    pub(crate) fn at_or_above_zero(self) -> bool {
        self.0.iter().all(|&lane| lane >= 0.0)
    }

    #[inline(always)]
    fn store_front(z: F4, w: F4, x: F4, y: F4, range: &ScreenRange, front: &mut [u16; 4]) {
        for (lane, flag) in front.iter_mut().enumerate() {
            *flag = if z.0[lane] >= -w.0[lane] && w.0[lane] > 0.0 && range.holds(x.0[lane], y.0[lane]) { 0xFFFF } else { 0 };
        }
    }

    #[inline(always)]
    fn store(out: &mut [FrameVertex], fields: [F4; 8]) {
        for (n, vertex) in out.iter_mut().take(4).enumerate() {
            let [x, y, z, w, u, v, color, fog] = fields.map(|field| field.0[n]);
            *vertex = FrameVertex { x, y, z, w, u, v, color: color.to_bits(), fog };
        }
    }
}
