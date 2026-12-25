//! The box on the screen around a raw draw's corners, skinned ones too
//! (`black_texels::paint_area`), four corners at a time in NEON.
//!
//! God of War draws the shadows of its characters as ~200 small meshes a
//! frame (~24 vertices each, a float position and one to four float
//! weights), and what each may paint decides which shadow tiles are still
//! black. Corner by corner, with the matrices multiplied on the VFP, that
//! was ~18 us a mesh, most of it waiting for one corner's results.
//!
//! Positions alone: model space to clip x, y and w through one matrix a bone,
//! weighted, divided by w and placed by the viewport. 1 / w to ~22 bits: a
//! corner lands within a few thousandths of a pixel of the division's, far
//! inside the pixel `paint_area` leaves around the box.

use crate::frame::{RawCamera, RawTransform};
use crate::plane_depth::Reader;
use crate::texgen_run::F4;
use crate::vertex::MAX_WEIGHTS;

/// Rows clip x, y and w of a matrix (columns: model x, y, z and 1).
type Rows = [F4; 3];

/// Where the corners' fields lie, in bytes: `stride` a vertex, its weights
/// first (a float each), its position (three floats) at `position`.
#[derive(Clone, Copy, Debug)]
pub struct Fields {
    pub stride: usize,
    pub position: usize,
}

/// `rows` x the matrix of rows `by` (its fourth row 0, 0, 0, 1).
///
/// # Safety
/// 12 floats can be read at `by`.
#[inline(always)]
unsafe fn times(rows: &Rows, by: *const f32) -> Rows {
    let (x, y, z, one) = (F4::load(by), F4::load(by.add(4)), F4::load(by.add(8)), F4::from_lanes([0.0, 0.0, 0.0, 1.0]));
    rows.map(|row| {
        let [a, b, c, d] = row.lanes();
        x.mul_n(a).mla_n(y, b).mla_n(z, c).mla_n(one, d)
    })
}

/// The box (left, top, right, bottom) of corners `first..end` of a draw with
/// `transform` and `camera`. `bones`: a skinned draw's matrices, 12 floats
/// each, one a weight; empty: not skinned. None: a corner behind the camera
/// (w <= 0) or without a finite place, or a vertex `corners` doesn't have.
pub(crate) fn edges(corners: &mut Reader, fields: Fields, (first, end): (u32, u32), bones: &[f32], transform: &RawTransform, camera: &RawCamera) -> Option<[f32; 4]> {
    let count = (bones.len() / 12).min(MAX_WEIGHTS);
    let mut matrices = [[F4::splat(0.0); 3]; MAX_WEIGHTS];
    // Safe: rows of four floats each; a bone's 12 floats below `count`.
    unsafe {
        let [x, y, _, w] = &camera.projection;
        let projection = [F4::load(x.as_ptr()), F4::load(y.as_ptr()), F4::load(w.as_ptr())];
        let world = times(&times(&projection, camera.view.as_flattened().as_ptr()), transform.world.as_flattened().as_ptr());
        matrices[0] = world;
        for (k, matrix) in matrices[..count].iter_mut().enumerate() {
            *matrix = times(&world, bones.as_ptr().add(12 * k));
        }
    }
    let matrices = &matrices[..count.max(1)];
    let [centre_x, centre_y, scale_x, scale_y] = camera.viewport.map(F4::splat);
    let (mut low, mut high) = ([F4::splat(f32::MAX); 3], [F4::splat(f32::MIN); 2]);
    let size = fields.position + 12;
    let mut vertex = first;
    while vertex < end {
        // (Fewer than four left: the last one again.)
        let last = (end - 1 - vertex).min(3) as usize;
        let bytes = corners.get(vertex as usize * fields.stride, last * fields.stride + size)?;
        let bytes = bytes.as_ptr();
        // Safe: `bytes` holds vertices 0..=last whole, each with `position`
        // bytes of weights (`count` floats at most: the layout's) before it.
        let clip = unsafe {
            let at = [0, 1.min(last), 2.min(last), last].map(|k| bytes.add(k * fields.stride) as *const f32);
            let [x, y, z] = F4::gather_xyz(at.map(|at| at.byte_add(fields.position)));
            let placed = |clip: Rows, matrix: &Rows, [x, y, z, one]: [F4; 4]| {
                let mut out = clip;
                for (out, row) in out.iter_mut().zip(matrix) {
                    let [a, b, c, d] = row.lanes();
                    *out = out.mla_n(x, a).mla_n(y, b).mla_n(z, c).mla_n(one, d);
                }
                out
            };
            let mut clip = [F4::splat(0.0); 3];
            if count == 0 {
                clip = placed(clip, &matrices[0], [x, y, z, F4::splat(1.0)]);
            }
            for (k, matrix) in matrices[..count].iter().enumerate() {
                let weight = F4::gather(at.map(|at| at.add(k)));
                clip = placed(clip, matrix, [x.mul(weight), y.mul(weight), z.mul(weight), weight]);
            }
            clip
        };
        let over_w = clip[2].inverse_estimate();
        let x = centre_x.add(clip[0].mul(scale_x).mul(over_w));
        let y = centre_y.add(clip[1].mul(scale_y).mul(over_w));
        // (The minimum and maximum of a NaN are NaN: seen below.)
        low = [low[0].min(x), low[1].min(y), low[2].min(clip[2])];
        high = [high[0].max(x), high[1].max(y)];
        vertex += 4;
    }
    let mut lanes = [[0.0f32; 4]; 5];
    for (lanes, of) in lanes.iter_mut().zip(low.iter().chain(&high)) {
        // Safe: four floats.
        unsafe { of.store_at(lanes.as_mut_ptr()) };
    }
    // Integer compares (`order_key`): a float one takes the Cortex-A9 a
    // transfer of the VFP's flags. (A NaN's exponent is all ones.)
    let finite = lanes.as_flattened().iter().all(|lane| lane.to_bits() & 0x7F80_0000 != 0x7F80_0000);
    let positive = lanes[2].iter().all(|w| w.to_bits() as i32 > 0);
    let least = |lanes: &[f32; 4]| crate::black_texels::from_order_key(lanes.iter().fold(i32::MAX, |least, lane| least.min(crate::black_texels::order_key(lane.to_bits()))));
    let most = |lanes: &[f32; 4]| crate::black_texels::from_order_key(lanes.iter().fold(i32::MIN, |most, lane| most.max(crate::black_texels::order_key(lane.to_bits()))));
    (finite && positive).then(|| [least(&lanes[0]), least(&lanes[1]), most(&lanes[3]), most(&lanes[4])])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Corner by corner in `f64`s: the box, None for a corner behind the
    /// camera or no number.
    fn expected(vertices: &[(Vec<f32>, [f32; 3])], bones: &[f32], transform: &RawTransform, camera: &RawCamera) -> Option<[f64; 4]> {
        let apply = |rows: &[f32], at: [f64; 3]| -> [f64; 3] {
            [0, 1, 2].map(|r| (0..3).map(|c| rows[4 * r + c] as f64 * at[c]).sum::<f64>() + rows[4 * r + 3] as f64)
        };
        let mut edges = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for (weights, position) in vertices {
            let position = position.map(|value| value as f64);
            let mut model = if weights.is_empty() { position } else { [0.0; 3] };
            // (The sum of the weights scales the matrices' last column too.)
            let one: f64 = if weights.is_empty() { 1.0 } else { weights.iter().map(|&weight| weight as f64).sum() };
            for (weight, bone) in weights.iter().zip(bones.chunks_exact(12)) {
                let moved = apply(bone, position);
                (0..3).for_each(|k| model[k] += *weight as f64 * moved[k]);
            }
            let scaled = |rows: &[f32], at: [f64; 3]| [0, 1, 2].map(|r| (0..3).map(|c| rows[4 * r + c] as f64 * at[c]).sum::<f64>() + rows[4 * r + 3] as f64 * one);
            let eye = scaled(camera.view.as_flattened(), scaled(transform.world.as_flattened(), model));
            let clip = [0, 1, 3].map(|r| (0..3).map(|c| camera.projection[r][c] as f64 * eye[c]).sum::<f64>() + camera.projection[r][3] as f64 * one);
            if !(clip[2] > 0.0) {
                return None;
            }
            let [centre_x, centre_y, scale_x, scale_y] = camera.viewport.map(|value| value as f64);
            let (x, y) = (centre_x + scale_x * clip[0] / clip[2], centre_y + scale_y * clip[1] / clip[2]);
            if !(x.is_finite() && y.is_finite()) {
                return None;
            }
            edges = [edges[0].min(x), edges[1].min(y), edges[2].max(x), edges[3].max(y)];
        }
        Some(edges)
    }

    fn camera() -> RawCamera {
        RawCamera {
            view: [[0.8, 0.0, 0.6, 0.5], [0.0, 1.0, 0.0, -0.25], [-0.6, 0.0, 0.8, -12.0]],
            projection: [[2.0, 0.0, 0.1, 0.0], [0.0, 2.0, 0.0, 0.25], [0.0, 0.0, -1.0, -1.0], [0.0, 0.0, -1.0, 0.0]],
            viewport: [32.0, 32.0, 32.0, -32.0],
            depth: [0.5, 0.5, 0.0, 0.0],
            texture: [1.0, 1.0, 0.0, 0.0],
            fog: [0.0, 1.0, 1.0, 0.0],
        }
    }

    struct Random(u32);
    impl Random {
        /// -1..1
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / 8_388_608.0 - 1.0
        }
    }

    /// The box of `vertices` as `edges` reads them, `first` others before
    /// them, `between` bytes between the weights and the position.
    fn boxed(vertices: &[(Vec<f32>, [f32; 3])], bones: &[f32], transform: &RawTransform, first: u32, between: usize) -> Option<[f32; 4]> {
        let weights = vertices[0].0.len();
        let fields = Fields { stride: 4 * weights + between + 12, position: 4 * weights + between };
        let mut bytes = vec![0xFFu8; first as usize * fields.stride]; // (NaNs, were they read.)
        for (weights, position) in vertices {
            bytes.extend(weights.iter().flat_map(|value| value.to_le_bytes()));
            bytes.extend(std::iter::repeat_n(0xFF, between));
            bytes.extend(position.iter().flat_map(|value| value.to_le_bytes()));
        }
        edges(&mut Reader::new(&bytes, None, bytes.len()), fields, (first, first + vertices.len() as u32), bones, transform, &camera())
    }

    #[test]
    fn the_box_holds_the_corners_of_each_number_of_bones() {
        let mut random = Random(5);
        let transform = RawTransform { world: [[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 2.0]], ..Default::default() };
        let mut boxes = 0;
        for weights in 0..=MAX_WEIGHTS {
            for count in (1..=9).chain([24, 31, 200]) {
                let mut bones = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].repeat(weights);
                for (i, value) in bones.iter_mut().enumerate() {
                    // The fourth of each row is the way the bone moves.
                    let most = if i % 4 == 3 { 1.1 } else { 0.1 };
                    *value += most * random.next();
                }
                let vertices: Vec<_> = (0..count)
                    .map(|_| {
                        let mut row: Vec<f32> = (0..weights).map(|_| random.next().abs() + 0.01).collect();
                        let sum: f32 = row.iter().sum();
                        row.iter_mut().for_each(|weight| *weight /= sum);
                        (row, [random.next(), random.next(), random.next()].map(|value| 3.0 * value))
                    })
                    .collect();
                let edges = boxed(&vertices, &bones, &transform, count as u32 % 5, 4 * (count % 3)).expect("in front of the camera");
                let expected = expected(&vertices, &bones, &transform, &camera()).unwrap();
                for (edge, expected) in edges.iter().zip(expected) {
                    assert!((*edge as f64 - expected).abs() < 0.004, "{weights} weights, {count} corners: {edges:?}, not {expected:?}");
                }
                boxes += 1;
            }
        }
        assert_eq!(boxes, 12 * (MAX_WEIGHTS + 1));
    }

    /// One corner behind the camera, no number or infinite, wherever it lies.
    #[test]
    fn a_corner_without_a_place_gives_no_box() {
        let transform = RawTransform { world: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], ..Default::default() };
        let bone = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for (weights, count) in [(0, 7), (1, 7), (1, 8), (2, 5)] {
            let bones = bone.repeat(weights);
            let plain: Vec<_> = (0..count).map(|k| (vec![1.0 / weights as f32; weights], [k as f32 * 0.1, 0.0, 0.0])).collect();
            assert!(boxed(&plain, &bones, &transform, 0, 0).is_some());
            for at in 0..count {
                for bad in [[0.0, 0.0, 20.0], [f32::NAN, 0.0, 0.0], [0.0, f32::NAN, 0.0], [0.0, 0.0, f32::NAN], [f32::INFINITY, 0.0, 0.0], [0.0, f32::NEG_INFINITY, 0.0]] {
                    let mut vertices = plain.clone();
                    vertices[at].1 = bad;
                    assert_eq!(boxed(&vertices, &bones, &transform, 0, 0), None, "{weights} weights, corner {at} of {count} at {bad:?}");
                }
            }
        }
        // And one the draw's bytes end before.
        let bytes = [0u8; 40];
        assert_eq!(edges(&mut Reader::new(&bytes, None, 48), Fields { stride: 12, position: 0 }, (0, 4), &[], &transform, &camera()), None);
    }
}
