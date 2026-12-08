//! Fog that changes nothing, proven per raw draw.
//!
//! The GE fogs per vertex: the factor (view z + FOG_END) x FOG_SCALE is cut
//! to 8 bits, k = min(floor(256 f), 255) (`transform::ge_fog_factor`,
//! nativeres_raw_v.cg `GeFogFactor`), interpolated over the triangle, and a
//! pixel's colour becomes (c k + fog (255 - k) + 255) >> 8. A factor of 1 or
//! more gives k = 255 at the vertex; a triangle whose three corners all have
//! k = 255 has k = 255 at every pixel (the fragment program floors
//! 256 f + 0.01 of the interpolated 255/256), and there the fog step gives
//! (255 c + 255) >> 8 = c for every c in 0..255: nothing. A draw whose every
//! used vertex has a factor of at least 1 draws the same picture with the
//! fog step left out (the frame-read programs' NO_FOG twins, `fogless`).
//!
//! Kenka Bancho fogs every 3D draw of its train, but only its sky has a
//! vertex below factor 1: the close-up's full-screen layers (landscape, seat
//! backs, faces) paid ~5.5 ms of GPU a frame live for a fog step that gives
//! the colour back (38.9 -> 33.4 ms without it).
//!
//! The proof needs the least view z (largest, if FOG_SCALE is negative) of
//! the vertices the draw uses, as the GPU computes it. Two ways:
//! - `format_view_z`: 8- and 16-bit positions lie in [-1, 1] (after the
//!   format's scale), 8- and 16-bit weights in [0, 2): a range from the
//!   matrices alone, no vertex read (the train's skinned faces).
//! - `used_view_z`: float positions are read, one per used vertex, each once
//!   (`seen`), in the order they lie in memory (uncached PSP RAM on the Vita:
//!   the caller copies 128-byte windows in one burst each).
//!   It also gives the draw's screen box (`ViewExtent::area`), which the caller
//!   uses to decide which draws are worth reading (`worth_reading`).
//!
//! The GPU's view z comes from its own float steps (world, then view); the
//! proof's from the same matrices folded into one row. `MARGIN` (a quarter of
//! a level of the factor, plus a relative part) covers any difference.

use crate::frame::{RawCamera, RawTransform};
use crate::vertex::VertexFormat;

/// What a factor must reach, with margin, for its vertex to cut to 255:
/// the cut gives 255 from 255/256 on; the proof asks for 1 + 1/64.
pub const LEAST_FACTOR: f32 = 1.0 + 1.0 / 64.0;

/// The relative part of the margin: view z, FOG_END and FOG_SCALE each a
/// few ulps off between the GPU's sums and ours.
const RELATIVE_MARGIN: f32 = 1.0 / 65536.0;

/// The fog factor of view z `z` under `camera` (before the 8-bit cut):
/// (z x fog[0] + fog[1]) x fog[2] (`RawCamera::fog`).
#[inline]
pub fn factor(camera: &RawCamera, z: f32) -> f32 {
    (z * camera.fog[0] + camera.fog[1]) * camera.fog[2]
}

/// True if every view z in `low..=high` gives a factor that surely cuts to
/// 255: the factor is linear in z, so its ends decide. False for a camera
/// without fog (nothing to leave out: the caller asks only for fogged draws)
/// and for any NaN.
pub fn fog_is_identity(camera: &RawCamera, (low, high): (f32, f32)) -> bool {
    if camera.fog[0] == 0.0 {
        return false;
    }
    let least = |z: f32| {
        let size = (z.abs() * camera.fog[0].abs() + camera.fog[1].abs()) * camera.fog[2].abs();
        factor(camera, z) - size * RELATIVE_MARGIN
    };
    // `>=` is false for NaN.
    least(low) >= LEAST_FACTOR && least(high) >= LEAST_FACTOR
}

/// A raw draw's view z as a row over its model-space position:
/// view z = row . (x, y, z, 1), the camera's view row after the world matrix
/// (`raw_blocks::clip_position`).
pub fn view_z_row(transform: &RawTransform, camera: &RawCamera) -> [f32; 4] {
    let view = &camera.view[2];
    let world = &transform.world;
    let mut row = [0.0; 4];
    for (column, value) in row.iter_mut().enumerate() {
        *value = view[0] * world[0][column] + view[1] * world[1][column] + view[2] * world[2][column];
    }
    row[3] += view[3];
    row
}

/// The clip x, y and w rows of a raw draw over its model-space position
/// (projection x view x world), for the screen box.
pub fn clip_rows(transform: &RawTransform, camera: &RawCamera) -> [[f32; 4]; 3] {
    // view x world (3 x 4, the bottom row 0 0 0 1).
    let mut view_world = [[0.0f32; 4]; 3];
    for (r, out) in view_world.iter_mut().enumerate() {
        let view = &camera.view[r];
        for (column, value) in out.iter_mut().enumerate() {
            *value = view[0] * transform.world[0][column] + view[1] * transform.world[1][column] + view[2] * transform.world[2][column];
        }
        out[3] += view[3];
    }
    let mut rows = [[0.0f32; 4]; 3];
    for (out, projection) in rows.iter_mut().zip([0usize, 1, 3].map(|r| camera.projection[r])) {
        for (column, value) in out.iter_mut().enumerate() {
            *value = projection[0] * view_world[0][column] + projection[1] * view_world[1][column] + projection[2] * view_world[2][column];
        }
        out[3] += projection[3];
    }
    rows
}

/// The range of view z every vertex of `format` can have under `row`
/// (`view_z_row`) and `bones` (12 floats each, `Frame::bones_of`; empty:
/// not skinned), from the format's ranges alone: 8- and 16-bit positions
/// lie in [-1, 1] after the format's scale, 8- and 16-bit weights in [0, 2).
/// None for float positions or weights, morphs and through mode.
pub fn format_view_z(format: VertexFormat, row: &[f32; 4], bones: &[f32]) -> Option<(f32, f32)> {
    let position = (format.0 >> 7) & 3;
    if !(position == 1 || position == 2) || format.is_through() || format.morph_count() != 1 {
        return None;
    }
    // |row . p| over the cube p in [-1, 1]^3.
    let spread = |c: [f32; 3]| c[0].abs() + c[1].abs() + c[2].abs();
    let linear = [row[0], row[1], row[2]];
    if bones.is_empty() {
        if format.has_weights() && format.weight_count() != 1 {
            return None; // skinned without its bones: not a draw we know
        }
        let reach = spread(linear);
        return Some((row[3] - reach, row[3] + reach));
    }
    // Skinned: model = sum w_i (B_i p + b_i) (`raw_blocks::model_space`), so
    // view z = row[3] + sum w_i g_i(p), g_i = linear . (B_i p + b_i), with
    // each w_i in [0, most].
    let most = match (format.0 >> 9) & 3 {
        1 => 255.0 / 128.0,
        2 => 65535.0 / 32768.0,
        _ => return None,
    };
    if bones.len() != 12 * format.weight_count() as usize {
        return None;
    }
    let (mut low, mut high) = (row[3], row[3]);
    for bone in bones.chunks_exact(12) {
        let column = |c: usize| linear[0] * bone[c] + linear[1] * bone[4 + c] + linear[2] * bone[8 + c];
        let centre = column(3);
        let reach = spread([column(0), column(1), column(2)]);
        low += most * (centre - reach).min(0.0);
        high += most * (centre + reach).max(0.0);
    }
    Some((low, high))
}

/// What `used_view_z` found: the used vertices' view z range and how much
/// of the screen the box of those in front of the camera covers (0..1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewExtent {
    pub low: f32,
    pub high: f32,
    pub area: f32,
    /// Vertices read.
    pub read: u32,
}

/// The view z range and screen box of the float-position vertices a raw
/// draw uses: those of its index runs (`stored` as [primitive type, count,
/// first vertex] triples, `runs`) or the ones its indices name, each read
/// once, in the order they lie in memory. `seen`: one bit per vertex of
/// `first..end`, zero, at least (end - first) / 32 words rounded up: marked
/// from the indices first (no vertex read), then walked. `position(vertex)`:
/// the vertex's raw float position as bits, or None if it can't be read;
/// called with rising vertex numbers, so that the caller can copy a window
/// of memory in one burst and answer the next vertices from it (uncached PSP
/// RAM on the Vita: ~1 us a transaction, ~4 vertices in 128 bytes). None if
/// a vertex lies outside `first..end`, can't be read, or the range has a NaN.
pub fn used_view_z(
    stored: &[u16],
    runs: bool,
    (first, end): (u32, u32),
    seen: &mut [u32],
    rows: (&[f32; 4], &[[f32; 4]; 3]),
    mut position: impl FnMut(u32) -> Option<[u32; 3]>,
) -> Option<ViewExtent> {
    let (z_row, clip) = rows;
    let mut mark = |vertex: u32| -> bool {
        let Some(slot) = vertex.checked_sub(first).filter(|_| vertex < end) else {
            return false;
        };
        match seen.get_mut((slot / 32) as usize) {
            Some(word) => {
                *word |= 1 << (slot % 32);
                true
            }
            None => false,
        }
    };
    if runs {
        for run in stored.chunks_exact(3) {
            // Sprites: two vertices per count (as `opaque_source::raw_vertex_span`).
            let vertices = if run[0] as u32 == crate::command::primitive::RECTANGLES { 2 * run[1] as u32 } else { run[1] as u32 };
            let start = run[2] as u32;
            if !(start..start + vertices).all(&mut mark) {
                return None;
            }
        }
    } else if !stored.iter().all(|&index| mark(index as u32)) {
        return None;
    }
    let mut extent = Extent::new();
    for (word_index, &word) in seen.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let vertex = first + 32 * word_index as u32 + bits.trailing_zeros();
            bits &= bits - 1;
            extent.add(position(vertex)?.map(f32::from_bits), z_row, clip);
        }
    }
    extent.finish()
}

/// Running view z range and screen box (`used_view_z`).
struct Extent {
    low: f32,
    high: f32,
    min: [f32; 2],
    max: [f32; 2],
    nan: bool,
    read: u32,
}

impl Extent {
    fn new() -> Self {
        Extent { low: f32::INFINITY, high: f32::NEG_INFINITY, min: [f32::INFINITY; 2], max: [f32::NEG_INFINITY; 2], nan: false, read: 0 }
    }

    #[inline]
    fn add(&mut self, [x, y, z]: [f32; 3], z_row: &[f32; 4], clip: &[[f32; 4]; 3]) {
        let dot = |r: &[f32; 4]| r[0] * x + r[1] * y + r[2] * z + r[3];
        let view_z = dot(z_row);
        // A NaN is remembered: `finish` refuses the range.
        self.nan |= view_z.is_nan();
        self.low = self.low.min(view_z);
        self.high = self.high.max(view_z);
        let w = dot(&clip[2]);
        if w > 1.0e-3 {
            let over_w = 1.0 / w;
            for (axis, row) in clip[..2].iter().enumerate() {
                let at = dot(row) * over_w;
                self.min[axis] = self.min[axis].min(at);
                self.max[axis] = self.max[axis].max(at);
            }
        }
        self.read += 1;
    }

    fn finish(&self) -> Option<ViewExtent> {
        if self.read == 0 || self.nan {
            return None;
        }
        // The box of the vertices in front of the camera (none: 0): only an
        // estimate of what reading the draw is worth (`worth_reading`).
        let side = |axis: usize| (self.max[axis].min(1.0) - self.min[axis].max(-1.0)).max(0.0) * 0.5;
        let area = side(0) * side(1);
        Some(ViewExtent { low: self.low, high: self.high, area, read: self.read })
    }
}

/// Whether a draw is worth reading for the proof: the fog step it would
/// save (~11 instructions a fragment, ~3 ns at 0.288 ns per instruction and
/// fragment) against ~0.4 us per vertex read from uncached PSP RAM, so
/// worth it from ~130 fragments a vertex; `ratio` asks for more (the box
/// overstates what the draw covers; `DEFAULT_RATIO`). `area`: of the screen
/// (0..1), `pixels`: the screen's, `vertices`: read.
pub fn worth_reading(area: f32, pixels: u32, vertices: u32, ratio: u32) -> bool {
    area * pixels as f32 >= ratio as f32 * vertices.max(1) as f32
}

/// Box pixels a read vertex must bring at least (`worth_reading`).
pub const DEFAULT_RATIO: u32 = 512;

/// Remembers, per draw (a key from its vertices' place, format and
/// indices: `draw_key`), the screen box and vertex count its last read
/// found, so that only draws worth reading (`worth_reading`) are read in
/// the frames after; the others are read again after `RECHECK_FRAMES`, or
/// while the frame's budget for unknown draws lasts. Only picks what to
/// read: every proof reads its vertices in its own frame.
pub struct ReadMemo {
    entries: [MemoEntry; MEMO_ENTRIES],
}

const MEMO_ENTRIES: usize = 128;

/// Frames after which a draw's remembered answer counts as unknown again.
pub const RECHECK_FRAMES: u32 = 64;

#[derive(Clone, Copy)]
struct MemoEntry {
    key: u32,
    frame: u32,
    worth: bool,
}

impl Default for ReadMemo {
    fn default() -> Self {
        Self::new()
    }
}

/// What the memo says about a draw (`ReadMemo::ask`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    /// Read: it paid off last time.
    Read,
    /// Not read: too small last time.
    Skip,
    /// Not known (or too old): read if the frame's budget allows.
    Unknown,
}

impl ReadMemo {
    pub const fn new() -> Self {
        ReadMemo { entries: [MemoEntry { key: 0, frame: 0, worth: false }; MEMO_ENTRIES] }
    }

    fn slot(key: u32) -> usize {
        (key.wrapping_mul(0x9E37_79B9) >> 25) as usize & (MEMO_ENTRIES - 1)
    }

    pub fn ask(&self, key: u32, frame: u32) -> Advice {
        let entry = &self.entries[Self::slot(key)];
        if key == 0 || entry.key != key || frame.wrapping_sub(entry.frame) > RECHECK_FRAMES {
            Advice::Unknown
        } else if entry.worth {
            Advice::Read
        } else {
            Advice::Skip
        }
    }

    /// Remembers a read's verdict (or, `worth` false, a draw that can't
    /// be proven by reading: refused, NaN, fog reached).
    pub fn tell(&mut self, key: u32, frame: u32, worth: bool) {
        if key != 0 {
            self.entries[Self::slot(key)] = MemoEntry { key, frame, worth };
        }
    }
}

/// The memo key of a raw draw: its vertices' address and format, its index
/// count and its first and last stored index words (never 0).
pub fn draw_key(vertices: usize, format: u32, stored: &[u16]) -> u32 {
    let mut hash = 0x811C_9DC5u32;
    let mut add = |value: u32| hash = (hash ^ value).wrapping_mul(0x0100_0193);
    add(vertices as u32);
    add(format);
    add(stored.len() as u32);
    add(stored.first().copied().unwrap_or(0) as u32 | (stored.last().copied().unwrap_or(0) as u32) << 16);
    hash | 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_blocks;

    fn camera(end: f32, scale: f32) -> RawCamera {
        RawCamera {
            view: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -20.0]],
            projection: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, -1.0, 0.0]],
            fog: [1.0, end, scale, 0.0],
            ..Default::default()
        }
    }

    fn transform(world: [[f32; 4]; 3]) -> RawTransform {
        RawTransform { world, ..Default::default() }
    }

    const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

    /// The fog step of a fragment whose factor cut to 255, as the programs
    /// compute it, gives every colour back for every fog colour.
    #[test]
    fn a_factor_of_255_leaves_every_colour() {
        for c in 0..=255u32 {
            for fog in 0..=255u32 {
                let f = 255.0f32;
                let value = (f * (c as f32 - fog as f32) + (fog as f32 * 255.0 + 255.0)) * (1.0 / 256.0);
                assert_eq!(value - value.fract(), c as f32, "c {c} fog {fog}");
            }
        }
    }

    #[test]
    fn the_row_gives_the_view_z_of_raw_blocks() {
        let camera = camera(200.0, 1.0 / 150.0);
        let t = transform([[0.5, 0.2, -0.3, 4.0], [0.1, 0.9, 0.4, -2.0], [0.3, -0.7, 0.6, 9.0]]);
        let row = view_z_row(&t, &camera);
        let rows = clip_rows(&t, &camera);
        for model in [[0.0, 0.0, 0.0], [1.0, -2.0, 3.0], [-7.5, 0.25, 11.0]] {
            let (clip, view_z) = raw_blocks::clip_position(&t, &camera, model);
            let dot = |r: &[f32; 4]| r[0] * model[0] + r[1] * model[1] + r[2] * model[2] + r[3];
            assert!((dot(&row) - view_z).abs() < 1.0e-4, "{model:?}");
            for (r, c) in rows.iter().zip([clip[0], clip[1], clip[3]]) {
                assert!((dot(r) - c).abs() < 1.0e-4, "{model:?}");
            }
        }
    }

    #[test]
    fn identity_needs_both_ends_past_one_with_margin() {
        // Factor 1 at view z -50 (end 200, scale 1/150): (z + 200) / 150.
        let camera = camera(200.0, 1.0 / 150.0);
        assert!(fog_is_identity(&camera, (-40.0, 10.0)));
        assert!(!fog_is_identity(&camera, (-51.0, 10.0)));
        assert!(!fog_is_identity(&camera, (-50.0, 10.0)), "exactly 1: inside the margin");
        assert!(!fog_is_identity(&camera, (f32::NAN, 10.0)));
        // A negative scale: the factor falls with z.
        let flipped = camera_with(&camera, [1.0, -100.0, -1.0 / 50.0, 0.0]);
        assert!(fog_is_identity(&flipped, (-200.0, -160.0)));
        assert!(!fog_is_identity(&flipped, (-200.0, 60.0)));
        // No fog: nothing to prove.
        assert!(!fog_is_identity(&camera_with(&camera, [0.0, 1.0, 1.0, 0.0]), (0.0, 0.0)));
    }

    fn camera_with(camera: &RawCamera, fog: [f32; 4]) -> RawCamera {
        RawCamera { fog, ..*camera }
    }

    /// The format's range holds every vertex the format can hold: unskinned
    /// 16-bit corners, and skinned ones with any weights.
    #[test]
    fn the_format_range_holds_every_vertex() {
        let camera = camera(200.0, 1.0 / 150.0);
        let t = transform([[3.0, 0.5, -1.0, 4.0], [0.1, 2.0, 0.4, -2.0], [1.5, -0.7, 4.0, 9.0]]);
        let row = view_z_row(&t, &camera);
        // 16-bit positions (0x100), not skinned.
        let format = VertexFormat(0x100);
        let (low, high) = format_view_z(format, &row, &[]).expect("16-bit positions");
        for corner in 0..8 {
            let raw = [0, 1, 2].map(|axis| if corner >> axis & 1 != 0 { 32767.0 } else { -32768.0 });
            let (model, _) = raw_blocks::model_space(format, &[], raw, &[], [0.0; 3]);
            let (_, z) = raw_blocks::clip_position(&t, &camera, model);
            assert!(z >= low - 1.0e-4 && z <= high + 1.0e-4, "corner {corner}: {z} not in {low}..{high}");
        }
        // 16-bit positions, two 16-bit weights (0x100 | 2 << 9 | 1 << 14).
        let format = VertexFormat(0x100 | 2 << 9 | 1 << 14);
        let bones = [
            [1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, -0.25, 0.0, 0.0, 1.0, 1.0],
            [0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, -3.0],
        ]
        .concat();
        let (low, high) = format_view_z(format, &row, &bones).expect("skinned 16-bit");
        for corner in 0..8 {
            for weights in [[0.0, 0.0], [65535.0 / 32768.0, 0.0], [0.0, 65535.0 / 32768.0], [65535.0 / 32768.0; 2], [0.5, 0.5]] {
                let raw = [0, 1, 2].map(|axis| if corner >> axis & 1 != 0 { 32767.0 } else { -32768.0 });
                let (model, _) = raw_blocks::model_space(format, &bones, raw, &weights, [0.0; 3]);
                let (_, z) = raw_blocks::clip_position(&t, &camera, model);
                assert!(z >= low - 1.0e-3 && z <= high + 1.0e-3, "corner {corner} {weights:?}: {z} not in {low}..{high}");
            }
        }
        // Float positions, float weights, a wrong bone count: no range.
        assert_eq!(format_view_z(VertexFormat(0x180), &row, &[]), None);
        assert_eq!(format_view_z(VertexFormat(0x100 | 3 << 9 | 1 << 14), &row, &bones), None);
        assert_eq!(format_view_z(format, &row, &bones[..12]), None);
    }

    /// Positions as stored bits, one per vertex.
    fn loader(positions: &[[f32; 3]]) -> impl FnMut(u32) -> Option<[u32; 3]> + '_ {
        |vertex| positions.get(vertex as usize).map(|p| p.map(f32::to_bits))
    }

    #[test]
    fn the_used_vertices_give_the_range_and_box() {
        let camera = camera(200.0, 1.0 / 150.0);
        let t = transform(IDENTITY);
        let (row, rows) = (view_z_row(&t, &camera), clip_rows(&t, &camera));
        // Vertex 3 lies far behind the others but isn't used.
        let positions = [[0.0, 0.0, 0.0], [1.0, 1.0, -5.0], [-1.0, 0.5, 2.0], [0.0, 0.0, -500.0], [2.0, -2.0, 1.0]];
        let mut seen = [0u32; 1];
        let extent = used_view_z(&[0, 1, 2, 2, 1, 4], false, (0, 5), &mut seen, (&row, &rows), loader(&positions)).expect("read");
        assert_eq!((extent.low, extent.high, extent.read), (-25.0, -18.0, 4));
        assert!(extent.area > 0.0 && extent.area < 0.1, "{}", extent.area);
        // Runs: [type, count, first]: vertices 1..4 (3 included).
        let mut seen = [0u32; 1];
        let extent = used_view_z(&[3, 3, 1], true, (0, 5), &mut seen, (&row, &rows), loader(&positions)).expect("runs");
        assert_eq!((extent.low, extent.read), (-520.0, 3));
        // An index past the span, an unreadable vertex, a NaN: no answer.
        let mut seen = [0u32; 1];
        assert_eq!(used_view_z(&[0, 5], false, (0, 5), &mut seen, (&row, &rows), loader(&positions)), None);
        let mut seen = [0u32; 1];
        assert_eq!(used_view_z(&[0, 4], false, (0, 6), &mut seen, (&row, &rows), loader(&positions[..4])), None);
        let nan = [[0.0, 0.0, f32::NAN]];
        let mut seen = [0u32; 1];
        assert_eq!(used_view_z(&[0], false, (0, 1), &mut seen, (&row, &rows), loader(&nan)), None);
        // A vertex at the camera plane: left out of the box (only the one in front: no area).
        let at_camera = [[0.0, 0.0, 20.0], [1.0, 1.0, 0.0]];
        let mut seen = [0u32; 1];
        let extent = used_view_z(&[0, 1], false, (0, 2), &mut seen, (&row, &rows), loader(&at_camera)).expect("read");
        assert_eq!((extent.area, extent.read), (0.0, 2));
    }

    #[test]
    fn the_memo_reads_what_paid_off_and_rechecks_the_rest() {
        let mut memo = ReadMemo::new();
        let (big, small) = (draw_key(0x1000, 0x1bb, &[0, 1, 2]), draw_key(0x1000, 0x1bb, &[5, 6, 7, 8]));
        assert_eq!(memo.ask(big, 10), Advice::Unknown);
        memo.tell(big, 10, true);
        memo.tell(small, 10, false);
        assert_eq!(memo.ask(big, 11), Advice::Read);
        assert_eq!(memo.ask(small, 11), Advice::Skip);
        assert_eq!(memo.ask(small, 10 + RECHECK_FRAMES + 1), Advice::Unknown);
        assert!(worth_reading(1.0, 960 * 544, 480, DEFAULT_RATIO));
        assert!(!worth_reading(0.01, 960 * 544, 150, DEFAULT_RATIO));
    }
}
