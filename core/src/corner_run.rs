//! The screen-space corners of a draw copied to where the GPU reads them:
//! moved where the GE puts them (`ge_math::corner_position`) and their
//! texture coordinates scaled and shifted, two corners at a time in NEON.
//!
//! Corner by corner on the VFP this took ~200 cycles a corner (float
//! compares and conversions stall the Cortex-A9; God of War's shore, ~18,000
//! such corners a frame). And where most of a draw's triangles are left out
//! (`black_texels`: 2,360 of 2,655 there), only the corners of the others
//! are needed: `place_used`.
//!
//! The same numbers as the scalar functions: the same single-precision
//! operations in the same order. NEON takes a denormal for 0, which gives
//! the same position (a position is only converted, compared and, on a sample
//! line, added to; else its own bits stay; times `scale` a denormal is 0); a
//! texture coordinate that comes out denormal (below 1.2e-38) is 0. A NaN
//! stays one, with other bits.

use crate::frame::FrameVertex;
use crate::texgen_run::F4;

/// What is done to a draw's corners on the way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placing {
    /// The viewport's centre of transformed corners (`texel_grid::viewport_centre`).
    pub centre: Option<(f32, f32)>,
    /// `ge_math::draw_positions`: on the GE's 1/16 grid, off the sample lines.
    pub ways: (bool, bool),
    pub uv_scale: [f32; 2],
    pub uv_shift: [f32; 2],
}

impl Placing {
    /// One corner, by the scalar functions.
    pub fn corner(&self, vertex: &FrameVertex) -> FrameVertex {
        let mut out = *vertex;
        if self.uv_scale != [1.0, 1.0] {
            out.u *= self.uv_scale[0];
            out.v *= self.uv_scale[1];
        }
        if self.uv_shift != [0.0; 2] {
            out.u += self.uv_shift[0];
            out.v += self.uv_shift[1];
        }
        (out.x, out.y) = crate::ge_math::corner_position(out.x, out.y, self.centre, self.ways);
        out
    }

    fn lanes(&self) -> Lanes {
        let pair = |[a, b]: [f32; 2]| F4::from_lanes([a, b, a, b]);
        let (cx, cy) = self.centre.unwrap_or((0.0, 0.0));
        let whole = |centre: f32| (centre * 16.0) as i32;
        Lanes {
            grid: self.ways.0 && self.centre.is_some(),
            lines: self.ways.1,
            centre: pair([cx, cy]),
            centre_steps: [whole(cx), whole(cy), whole(cx), whole(cy)],
            scale: (self.uv_scale != [1.0, 1.0]).then(|| pair(self.uv_scale)),
            shift: (self.uv_shift != [0.0; 2]).then(|| pair(self.uv_shift)),
        }
    }
}

/// `Placing` for two corners: x, y, x, y and u, v, u, v.
struct Lanes {
    grid: bool,
    lines: bool,
    centre: F4,
    /// The centre in 1/16 pixels (`ge_math::screen_subpixel`).
    centre_steps: [i32; 4],
    scale: Option<F4>,
    shift: Option<F4>,
}

impl Lanes {
    /// `ge_math::corner_position` of two corners.
    #[inline(always)]
    fn positions(&self, mut at: F4) -> F4 {
        if self.grid {
            at = at.sub(self.centre).mul_n(16.0).whole_plus(self.centre_steps).mul_n(1.0 / 16.0);
        }
        if self.lines {
            // `ge_math::floor`, `sample_line`.
            let whole = at.whole_plus([0; 4]);
            let floor = whole.where_above(at, whole.sub(F4::splat(1.0)), whole);
            at = at.sub(floor).where_equal(0.75, at.add(F4::splat(1.0 / 32.0)), at);
        }
        at
    }

    /// The corners at `a` and `b` to `to_a` and `to_b`.
    ///
    /// # Safety
    /// All four can be read or written.
    #[inline(always)]
    unsafe fn pair(&self, a: *const FrameVertex, b: *const FrameVertex, to_a: *mut FrameVertex, to_b: *mut FrameVertex) {
        // (x, y, z, w and u, v, color, fog: repr(C).)
        let (a, b, to_a, to_b) = (a as *const f32, b as *const f32, to_a as *mut f32, to_b as *mut f32);
        let (front_a, front_b) = (F4::load(a), F4::load(b));
        let at = self.positions(front_a.low_with_low(front_b));
        at.low_with_high(front_a).store_at(to_a);
        at.high_with_high(front_b).store_at(to_b);
        let (back_a, back_b) = (F4::load(a.add(4)), F4::load(b.add(4)));
        if self.scale.is_none() && self.shift.is_none() {
            back_a.store_at(to_a.add(4));
            back_b.store_at(to_b.add(4));
            return;
        }
        let mut uv = back_a.low_with_low(back_b);
        if let Some(scale) = self.scale {
            uv = uv.mul(scale);
        }
        if let Some(shift) = self.shift {
            uv = uv.add(shift);
        }
        uv.low_with_high(back_a).store_at(to_a.add(4));
        uv.high_with_high(back_b).store_at(to_b.add(4));
    }
}

/// How many corners ahead the source is asked for (32 bytes each, a cache
/// line of the A9).
const AHEAD: usize = 8;

/// All of `corners`, placed, into `out` (as long). `ahead`: the lines
/// written are asked for ahead too (`out` in cached memory).
pub fn place_all(corners: &[FrameVertex], out: &mut [FrameVertex], placing: &Placing, ahead: bool) {
    let lanes = placing.lanes();
    let count = corners.len().min(out.len());
    let (from, to) = (corners.as_ptr(), out.as_mut_ptr());
    let mut n = 0;
    while n < count {
        // (An odd count: the last corner twice.)
        let next = (n + 1).min(count - 1);
        crate::texture::prefetch_line(from.wrapping_add(n + AHEAD) as *const u8);
        crate::texture::prefetch_line(from.wrapping_add(n + AHEAD + 1) as *const u8);
        if ahead {
            crate::texture::prefetch_line(to.wrapping_add(n + AHEAD) as *const u8);
            crate::texture::prefetch_line(to.wrapping_add(n + AHEAD + 1) as *const u8);
        }
        // Safe: both below `count`, in both slices.
        unsafe { lanes.pair(from.add(n), from.add(next), to.add(n), to.add(next)) };
        n += 2;
    }
}

/// The corners `indices` name, placed, into their places in `out`; the
/// others' places stay as they are (nothing may read them). Indices past
/// either slice are left out. (`ahead` as in `place_all`.)
pub fn place_used(corners: &[FrameVertex], indices: &[u16], out: &mut [FrameVertex], placing: &Placing, ahead: bool) {
    let lanes = placing.lanes();
    let count = corners.len().min(out.len());
    let (from, to) = (corners.as_ptr(), out.as_mut_ptr());
    for (n, pair) in indices.chunks(2).enumerate() {
        if let Some(&next) = indices.get(2 * n + AHEAD) {
            crate::texture::prefetch_line(from.wrapping_add(next as usize) as *const u8);
            if ahead {
                crate::texture::prefetch_line(to.wrapping_add(next as usize) as *const u8);
            }
        }
        let (a, b) = (pair[0] as usize, pair[pair.len() - 1] as usize);
        if a < count && b < count {
            // Safe: both in both slices. (The same one twice: the same bits.)
            unsafe { lanes.pair(from.add(a), from.add(b), to.add(a), to.add(b)) };
        } else {
            for at in [a, b] {
                if at < count {
                    out[at] = placing.corner(&corners[at]);
                }
            }
        }
    }
}

/// All of an untextured draw's `corners`, placed, into `out` as x and y times
/// `scale`, the depth as the GPU takes it ((1 - z) / 2) and the color.
/// (`Placing`'s texture coordinates don't matter.)
pub fn place_colored(corners: &[FrameVertex], out: &mut [[u32; 4]], placing: &Placing, scale: f32) {
    let lanes = placing.lanes();
    let count = corners.len().min(out.len());
    let (from, to) = (corners.as_ptr(), out.as_mut_ptr());
    let mut n = 0;
    while n < count {
        let next = (n + 1).min(count - 1);
        crate::texture::prefetch_line(from.wrapping_add(n + AHEAD) as *const u8);
        crate::texture::prefetch_line(from.wrapping_add(n + AHEAD + 1) as *const u8);
        // Safe: both below `count`, in both slices.
        unsafe {
            let (a, b) = (from.add(n) as *const f32, from.add(next) as *const f32);
            let (front_a, front_b) = (F4::load(a), F4::load(b));
            let at = lanes.positions(front_a.low_with_low(front_b)).mul_n(scale);
            let depth = F4::splat(1.0).sub(front_a.high_with_high(front_b)).mul_n(0.5);
            // z, color of one corner, then of the other.
            let rest = depth.evens_with_evens(F4::load(a.add(4)).high_with_high(F4::load(b.add(4))));
            at.low_with_low(rest).store_at(to.add(n) as *mut f32);
            at.high_with_high(rest).store_at(to.add(next) as *mut f32);
        }
        n += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(vertex: &FrameVertex) -> [u32; 8] {
        [vertex.x, vertex.y, vertex.z, vertex.w, vertex.u, vertex.v, f32::from_bits(vertex.color), vertex.fog].map(f32::to_bits)
    }

    /// Screen coordinates that matter: on and next to the 1/16 grid, the
    /// sample lines (x.75), below 0, large, not finite.
    fn values() -> Vec<f32> {
        let mut values = vec![0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0e9, -1.0e9, 3.0e9, -3.0e9, 1.0e-40, -1.0e-40];
        for whole in [-4097.0f32, -300.0, -2.0, -1.0, 0.0, 1.0, 126.0, 208.0, 479.0, 4095.0, 262_143.0, 1_048_575.0] {
            for part in [0.0, 0.0625, 0.25, 0.5, 0.6875, 0.75, 0.8125, 0.9375, 0.3] {
                let value = whole + part;
                values.extend([value, f32::from_bits(value.to_bits() + 1), f32::from_bits(value.to_bits().wrapping_sub(1))]);
            }
        }
        values
    }

    fn corners() -> Vec<FrameVertex> {
        let values = values();
        let n = values.len();
        (0..3 * n + 1)
            .map(|k| FrameVertex {
                x: values[k % n],
                y: values[(k * 7 + 3) % n],
                z: k as f32 / 999.0,
                w: 1.0 + k as f32,
                u: k as f32 * 0.013 - 1.0,
                v: 2.0 - k as f32 * 0.007,
                color: 0xFF00_0001u32.wrapping_mul(k as u32),
                fog: 0.5,
            })
            .collect()
    }

    fn placings() -> Vec<Placing> {
        let mut all = Vec::new();
        for centre in [None, Some((240.0, 136.0)), Some((239.97, 100.03)), Some((-3.5, 0.75))] {
            for ways in [(false, false), (true, false), (false, true), (true, true)] {
                for (uv_scale, uv_shift) in [([1.0, 1.0], [0.0, 0.0]), ([0.5, 0.53125], [0.0, 0.0]), ([1.0, 1.0], [-0.000_976_562_5, 0.001]), ([0.7, 1.0], [0.0, 0.3])] {
                    all.push(Placing { centre, ways, uv_scale, uv_shift });
                }
            }
        }
        all
    }

    /// Also on the Vita's kind of CPU: the Pi (tools/pi-build.sh).
    #[test]
    fn a_run_gives_the_bits_of_the_scalar_corners() {
        let corners = corners();
        for placing in placings() {
            for part in [&corners[..], &corners[..2], &corners[..1], &corners[..0]] {
                let mut out = vec![FrameVertex::default(); part.len()];
                place_all(part, &mut out, &placing, part.len() % 2 == 0);
                for (k, (out, corner)) in out.iter().zip(part).enumerate() {
                    assert_eq!(bits(out), bits(&placing.corner(corner)), "{placing:?} corner {k} {corner:?}");
                }
            }
        }
    }

    #[test]
    fn the_used_corners_are_those_of_the_whole_run_and_no_other_is_touched() {
        let corners = corners();
        let untouched = FrameVertex { x: 7.0, y: 7.0, z: 7.0, w: 7.0, u: 7.0, v: 7.0, color: 7, fog: 7.0 };
        // (Odd in number, one corner twice, one past the end beside a good one.)
        let indices = [5u16, 6, 7, 5, 100, 101, 102, 60_000, 9];
        for placing in placings() {
            let mut out = vec![untouched; corners.len()];
            place_used(&corners, &indices, &mut out, &placing, true);
            for (k, (out, corner)) in out.iter().zip(&corners).enumerate() {
                let expected = if indices.contains(&(k as u16)) { placing.corner(corner) } else { untouched };
                assert_eq!(bits(out), bits(&expected), "{placing:?} corner {k}");
            }
        }
    }

    #[test]
    fn a_colored_run_gives_the_bits_of_the_scalar_corners() {
        // (NEON takes a denormal for 0 and writes one NaN for all of them.)
        let flushed = |value: f32| match value {
            _ if value.is_nan() => f32::NAN.to_bits(),
            _ if value.abs() < f32::MIN_POSITIVE => 0.0f32.copysign(value).to_bits(),
            _ => value.to_bits(),
        };
        let corners = corners();
        for placing in placings() {
            for part in [&corners[..], &corners[..3], &corners[..1], &corners[..0]] {
                let mut out = vec![[9u32; 4]; part.len()];
                place_colored(part, &mut out, &placing, 2.0);
                for (out, corner) in out.iter().zip(part) {
                    let placed = placing.corner(corner);
                    let expected = [flushed(placed.x * 2.0), flushed(placed.y * 2.0), flushed((1.0 - corner.z) * 0.5), corner.color];
                    let out = [flushed(f32::from_bits(out[0])), flushed(f32::from_bits(out[1])), flushed(f32::from_bits(out[2])), out[3]];
                    assert_eq!(out, expected, "{placing:?} {corner:?}");
                }
            }
        }
    }
}
