//! Which triangles of a draw sample black texels only (`black_texels`
//! `BlackOutside::cull_triangles`), asked of each vertex once.
//!
//! The question of a vertex is on which sides of the lit texels it is out
//! (`BlackOutside::side_code`); a triangle goes if its three corners share a
//! side. Asked triangle by triangle that was ~90 cycles a corner of the
//! Cortex-A9, and every vertex of a strip was asked up to three times: God
//! of War's shore has ~5,000 such triangles a frame over ~6,000 vertices
//! (3.1 ms). Here the vertices are gone through once in their order in
//! memory, two at a time in NEON, into a byte each (`side_codes`); a
//! triangle is then three bytes (`cull_coded`).
//!
//! The same triangles: the codes are `side_code`'s, integer compares of the
//! same bits (no float operation, so nothing is rounded or flushed).

use crate::black_texels::{BlackOutside, Sides};
use crate::frame::FrameVertex;

/// The most vertices of a draw that are coded ahead (the room for them is on
/// the display thread's stack); longer draws are asked triangle by triangle.
pub const MOST_CODED: usize = 1024;

/// `side_code` of each of `vertices` into `out` (as many as both have).
#[cfg(not(target_arch = "arm"))]
pub fn side_codes(sides: &Sides, vertices: &[FrameVertex], out: &mut [u8]) {
    for (code, vertex) in out.iter_mut().zip(vertices) {
        *code = BlackOutside::side_code(sides, vertex);
    }
}

/// `side_code` of each of `vertices` into `out` (as many as both have).
#[cfg(target_arch = "arm")]
pub fn side_codes(sides: &Sides, vertices: &[FrameVertex], out: &mut [u8]) {
    use core::arch::arm::*;
    /// How many vertices ahead (a cache line each) memory is asked.
    const AHEAD: usize = 8;
    let [left, right, top, bottom] = sides.keys();
    let count = vertices.len().min(out.len());
    let whole = count & !3;
    // Safe: NEON (the target has it); the loads read whole vertices below
    // `count` (repr(C): x, y, z, w, u, v, color, fog), the stores four bytes
    // of `out` below `count`.
    unsafe {
        let low = vld1q_s32([left, top, left, top].as_ptr());
        let high = vld1q_s32([right, bottom, right, bottom].as_ptr());
        let (below, above) = (vld1q_u32([1, 4, 1, 4].as_ptr()), vld1q_u32([2, 8, 2, 8].as_ptr()));
        let (exponent, magnitude) = (vdupq_n_s32(0x7F80_0000), vdupq_n_s32(0x7FFF_FFFF));
        let from = vertices.as_ptr() as *const i32;
        // The codes of vertices `n` and `n + 1`.
        let pair = |n: usize| {
            crate::texture::prefetch_line(from.wrapping_add(8 * (n + AHEAD)) as *const u8);
            crate::texture::prefetch_line(from.wrapping_add(8 * (n + AHEAD + 1)) as *const u8);
            let (a, b) = (from.add(8 * n), from.add(8 * (n + 1)));
            let uv = vcombine_s32(vld1_s32(a.add(4)), vld1_s32(b.add(4)));
            // `order_key`.
            let key = veorq_s32(uv, vandq_s32(vshrq_n_s32::<31>(uv), magnitude));
            let code = vorrq_u32(vandq_u32(vcltq_s32(key, low), below), vandq_u32(vcgtq_s32(key, high), above));
            // (u's and v's bits are different ones: their sum is both.)
            let code = vpadd_u32(vget_low_u32(code), vget_high_u32(code));
            // No code where a coordinate isn't finite ...
            let endless = vceqq_s32(vandq_s32(uv, exponent), exponent);
            let endless = vpmax_u32(vget_low_u32(endless), vget_high_u32(endless));
            // ... or w isn't between 0 and infinity (0 - 1 wraps past it).
            let w = vreinterpret_u32_s32(vtrn_s32(vld1_s32(a.add(2)), vld1_s32(b.add(2))).1);
            let inside = vclt_u32(vsub_u32(w, vdup_n_u32(1)), vdup_n_u32(0x7F7F_FFFF));
            vand_u32(vbic_u32(code, endless), inside)
        };
        let mut n = 0;
        while n < whole {
            let halves = vmovn_u32(vcombine_u32(pair(n), pair(n + 2)));
            let bytes = vmovn_u16(vcombine_u16(halves, halves));
            (out.as_mut_ptr().add(n) as *mut u32).write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(bytes)));
            n += 4;
        }
    }
    for (code, vertex) in out[whole..count].iter_mut().zip(&vertices[whole..count]) {
        *code = BlackOutside::side_code(sides, vertex);
    }
}

/// `BlackOutside::cull_triangles` by the vertices' `codes` (`side_codes`):
/// copies the triangles of `indices` (three corners each) that stay to
/// `out`, which is as long; returns how many indices it wrote. A corner
/// without a code keeps its triangle.
pub fn cull_coded(codes: &[u8], indices: &[u16], out: &mut [u16]) -> usize {
    let out = &mut out[..indices.len()];
    let code = |index: u16| codes.get(index as usize).copied().unwrap_or(0);
    let mut written = 0;
    for triangle in indices.chunks_exact(3) {
        // (Written every time, counted if it stays: no branch to mispredict.)
        out[written..written + 3].copy_from_slice(triangle);
        written += 3 * (code(triangle[0]) & code(triangle[1]) & code(triangle[2]) == 0) as usize;
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::black_texels::Rect;

    /// Coordinates on, next to and far from the limits, and what is no number.
    fn values() -> Vec<f32> {
        let mut values = vec![0.0, -0.0, 1.0e-40, -1.0e-40, f32::MIN_POSITIVE, f32::MAX, f32::MIN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN];
        for texels in [-300.0f32, -1.0, 5.5, 18.5, 19.0, 21.5, 30.0, 41.5, 42.0, 63.0, 64.0, 500.0] {
            let value = texels / 64.0;
            values.extend([value, f32::from_bits(value.to_bits() + 1), f32::from_bits(value.to_bits() - 1)]);
        }
        values
    }

    fn vertices() -> Vec<FrameVertex> {
        let values = values();
        let ws = [1.0f32, 0.5, 0.0, -0.0, -1.0, 1.0e-45, f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -f32::NAN, 100.0];
        let mut out = Vec::new();
        for (i, &u) in values.iter().enumerate() {
            for (j, &v) in values.iter().enumerate() {
                let w = if (i + j) % 3 == 0 { ws[(i * 7 + j) % ws.len()] } else { 1.0 };
                out.push(FrameVertex { x: f32::NAN, y: -3.0, z: f32::INFINITY, w, u, v, color: 0xFFFF_FFFF, fog: f32::NAN });
            }
        }
        out
    }

    fn textures() -> Vec<BlackOutside> {
        let mut out = Vec::new();
        for lit in [Rect::new(20, 7, 40, 40), Rect::new(0, 20, 64, 40), Rect::new(20, 0, 40, 64), Rect::new(0, 0, 64, 64)] {
            for clamps in 0..4 {
                out.push(BlackOutside { lit, width: 64, height: 64, clamp_u: clamps & 1 != 0, clamp_v: clamps & 2 != 0 });
            }
        }
        out
    }

    #[test]
    fn the_codes_are_those_of_each_vertex() {
        let vertices = vertices();
        let mut seen = std::collections::BTreeSet::new();
        for black in textures() {
            let sides = black.sides();
            for part in [&vertices[..], &vertices[1..], &vertices[..7], &vertices[..3], &vertices[..0]] {
                let mut codes = vec![0xAA; part.len() + 2];
                side_codes(&sides, part, &mut codes);
                for (k, (code, vertex)) in codes.iter().zip(part).enumerate() {
                    assert_eq!(*code, BlackOutside::side_code(&sides, vertex), "{black:?} vertex {k} {vertex:?}");
                    seen.insert(*code);
                }
                assert_eq!(codes[part.len()..], [0xAA; 2], "written past the vertices");
            }
        }
        // Inside, each side, each corner.
        assert_eq!(seen.into_iter().collect::<Vec<_>>(), [0, 1, 2, 4, 5, 6, 8, 9, 10]);
    }

    #[test]
    fn the_same_triangles_stay() {
        let vertices = &vertices()[..MOST_CODED.min(values().len() * values().len())];
        let mut seed = 7u32;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize % n
        };
        // (Some past the vertices: their triangles stay.)
        let indices: Vec<u16> = (0..3 * 4000).map(|_| if next(50) == 0 { 60_000 } else { next(vertices.len()) as u16 }).collect();
        for black in textures().into_iter().filter(|black| !black.lit.is_empty()) {
            let (mut asked, mut coded) = (vec![0u16; indices.len()], vec![0u16; indices.len()]);
            let expected = black.cull_triangles(vertices, &indices, &mut asked);
            let mut codes = [0u8; MOST_CODED];
            side_codes(&black.sides(), vertices, &mut codes);
            let written = cull_coded(&codes[..vertices.len()], &indices, &mut coded);
            assert_eq!(coded[..written], asked[..expected], "{black:?}");
        }
    }
}
