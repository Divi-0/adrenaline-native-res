//! Triangles next to the camera, as the GE draws them: thrown away with a
//! corner off its screen range, cut at the near plane into its own pieces.
//!
//! The GE's screen positions are 12.4 fixed-point numbers. A triangle with a
//! corner outside their range, 0 .. 4096 pixels with the visible screen in
//! the middle, is thrown away whole; only corners past the near plane are
//! not asked, those it cuts (ppsspp-ref GPU/Software/Clipper.cpp:277-283
//! `ProcessTriangle`, "throw the entire prim away", with TransformUnit.cpp
//! :294-316 `ClipToScreenInternal`, from hardware tests). Nothing is clamped
//! to the range. The same holds for rectangles (:166-170) and lines
//! (:239-249), with depth clip on or off; off, z has a range too.
//!
//! A triangle with a corner past the near plane (clip z < -w) it cuts
//! itself: the new corners, on the edges from the inside corner to the
//! outside one, get their texture coordinates, colour and fog by the cut's
//! place t, and each piece is then a triangle of its own whose colours run
//! linearly over the screen between its own corners. With one corner
//! outside, the quad that is left is split from the corner before the
//! outside one. A piece with a corner off the range is thrown away.
//!
//! The Vita's GPU knows no such range, and cuts raw draws
//! (`draw_flags::RAW_VERTICES`) at the same plane, but our vertex programs
//! send colour and fog times w, so that they run linearly over the screen:
//! over a cut triangle that is the plane through its three uncut corners, the
//! one behind the camera included, where the projection turns over. Need
//! for Speed Underground Rivals' walls and signs next to the car came out in
//! other colours while a triangle crossed the camera's plane, and its car
//! park got guard rails that the PSP doesn't show: the GE throws their
//! triangles away.
//!
//! So such triangles are taken out of a raw draw (`find`, `split`) and the
//! cut ones' pieces drawn from corners made here (`cut`,
//! `raw_vertex::RawCorners`). Draws that can't reach the near plane or the
//! range's edges are known from their position format alone (`reach`).

use crate::color;
use crate::command::primitive::TRIANGLE_STRIP;
use crate::near_boxes::{Box32, Boxes};
use crate::frame::{degenerate, draw_flags, run_indices, run_triangles, strip_triangle, Draw, Frame, RawCamera, RawTransform, MAX_RAW_TRANSFORMS};
use crate::texgen_run::F4;
use crate::transform::{clip_triangle, ClipVertex};
use crate::vertex::VertexFormat;
use core::sync::atomic::{AtomicBool, Ordering};

/// Triangles next to the camera as the GE draws them (default); off: cut
/// ones split from their first corner, nothing thrown away, and on the Vita
/// left to the GPU, as before 2026-12-12. Debug `nearcut`, replay
/// `--no-near-cut`. It covers the triangles and rectangles whose corners the
/// CPU makes and the runs it decodes for the GPU (`ScreenRange`; those the
/// near plane doesn't cut since 2026-12-22).
pub static NEAR_CUT: AtomicBool = AtomicBool::new(true);

/// The same for the draws the Vita's GPU transforms: only in games whose
/// picture needs it (`game_quirks::near_cut`; the replay always). Debug
/// `nearcut 2`: until the next game.
pub static RAW_DRAWS: AtomicBool = AtomicBool::new(false);

/// The same, in every game, for small raw draws with float positions that
/// face the screen (`asks_facing`); off: left to the GPU, as before
/// 2026-12-21. Debug `facingrange`.
pub static FACING_RANGE: AtomicBool = AtomicBool::new(true);

/// The most vertices such a draw's indices may span: each one is read every
/// frame, some from uncached PSP RAM.
pub const MOST_FACING_VERTICES: u32 = 32;

pub fn on() -> bool {
    NEAR_CUT.load(Ordering::Relaxed)
}

/// Whether raw draws are looked through (the Vita's draw loop).
pub fn raw_draws_on() -> bool {
    on() && RAW_DRAWS.load(Ordering::Relaxed)
}

/// Whether a screen position (the screen offset not taken off) lies in the
/// GE's range: 0 .. 4095 + 15.5/16, the 12.4 fixed-point positions' range,
/// rounding included (ppsspp-ref GPU/Software/TransformUnit.cpp
/// `ClipToScreenInternal`, from hardware tests). A NaN is outside.
pub fn in_ge_range(x: f32, y: f32) -> bool {
    x >= 0.0 && x < RANGE_END && y >= 0.0 && y < RANGE_END
}

const RANGE_END: f32 = 4095.0 + 15.5 / 16.0;

/// `in_ge_range` for positions with the screen offset taken off: those from
/// `low` to below `high` (x, y). A NaN is outside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenRange {
    pub low: [f32; 2],
    pub high: [f32; 2],
}

impl ScreenRange {
    /// `offset`: the GE's screen offset. The whole plane with `NEAR_CUT` off.
    pub fn new(offset: (f32, f32)) -> Self {
        if !on() {
            return ScreenRange { low: [f32::NEG_INFINITY; 2], high: [f32::INFINITY; 2] };
        }
        ScreenRange { low: [-offset.0, -offset.1], high: [RANGE_END - offset.0, RANGE_END - offset.1] }
    }

    #[inline(always)]
    pub fn holds(&self, x: f32, y: f32) -> bool {
        x >= self.low[0] && x < self.high[0] && y >= self.low[1] && y < self.high[1]
    }
}

/// Whether all positions of a vertex loop lie in a `ScreenRange`: asked once,
/// at its end. On the Vita each position stays in the NEON registers (a
/// compare's flags come back from there at the cost of a stall).
#[derive(Clone, Copy)]
pub struct RangeMarks {
    #[cfg(target_arch = "arm")]
    low: core::arch::arm::float32x2_t,
    #[cfg(target_arch = "arm")]
    high: core::arch::arm::float32x2_t,
    #[cfg(target_arch = "arm")]
    inside: core::arch::arm::uint32x2_t,
    #[cfg(not(target_arch = "arm"))]
    range: ScreenRange,
    #[cfg(not(target_arch = "arm"))]
    inside: bool,
}

// Safe throughout: the Vita's Cortex-A9 has NEON (the target enables it), and
// the loads read a range's two floats.
#[cfg(target_arch = "arm")]
impl RangeMarks {
    #[inline(always)]
    pub fn new(range: &ScreenRange) -> Self {
        use core::arch::arm::{vdup_n_u32, vld1_f32};
        unsafe { RangeMarks { low: vld1_f32(range.low.as_ptr()), high: vld1_f32(range.high.as_ptr()), inside: vdup_n_u32(u32::MAX) } }
    }

    #[inline(always)]
    pub fn note(&mut self, x: f32, y: f32) {
        use core::arch::arm::{vand_u32, vcge_f32, vclt_f32, vdup_n_f32, vset_lane_f32};
        unsafe {
            let at = vset_lane_f32::<1>(y, vdup_n_f32(x));
            self.inside = vand_u32(self.inside, vand_u32(vcge_f32(at, self.low), vclt_f32(at, self.high)));
        }
    }

    #[inline(always)]
    pub fn all_inside(&self) -> bool {
        use core::arch::arm::{vget_lane_u32, vpmin_u32};
        unsafe { vget_lane_u32::<0>(vpmin_u32(self.inside, self.inside)) != 0 }
    }
}

#[cfg(not(target_arch = "arm"))]
impl RangeMarks {
    #[inline(always)]
    pub fn new(range: &ScreenRange) -> Self {
        RangeMarks { range: *range, inside: true }
    }

    #[inline(always)]
    pub fn note(&mut self, x: f32, y: f32) {
        self.inside &= self.range.holds(x, y);
    }

    #[inline(always)]
    pub fn all_inside(&self) -> bool {
        self.inside
    }
}

/// How clip-space corners come to the GE's screen (the screen offset not
/// taken off): the viewport's centre and scale.
#[derive(Clone, Copy)]
pub struct Viewport {
    pub centre: [f32; 2],
    pub scale: [f32; 2],
}

impl Viewport {
    pub fn of_raw(camera: &RawCamera) -> Self {
        let [x, y, scale_x, scale_y] = camera.viewport;
        Viewport { centre: [x + camera.depth[2], y + camera.depth[3]], scale: [scale_x, scale_y] }
    }

    /// `in_ge_range` for a clip-space corner.
    pub fn in_range(&self, corner: &ClipVertex) -> bool {
        let over_w = 1.0 / corner.w;
        in_ge_range(self.centre[0] + self.scale[0] * corner.x * over_w, self.centre[1] + self.scale[1] * corner.y * over_w)
    }
}

/// The new corner on the edge from `inside` to `outside`, where z = -w.
/// Colour and fog take t rounded to 1/256 and are cut to whole values
/// (ppsspp-ref GPU/Software/TransformUnit.h `ClipVertexData::Lerp`).
fn near_corner(inside: &ClipVertex, outside: &ClipVertex) -> ClipVertex {
    let (d_in, d_out) = (inside.z + inside.w, outside.z + outside.w);
    let t = d_in / (d_in - d_out);
    let steps = (t * 256.0 + 0.5) as u32;
    let mut corner = inside.lerp(outside, t);
    corner.color = color::lerp_rgba_256(inside.color, outside.color, steps);
    let fog = |fog: f32| (fog * 256.0) as u32;
    // (Without fog both are 1 and stay 1.)
    corner.fog = ((fog(inside.fog) * (256 - steps) + fog(outside.fog) * steps) >> 8) as f32 * (1.0 / 256.0);
    corner
}

/// The triangles the GE draws of `triangle`: none if a corner in front of
/// the near plane is off the screen range, its corners as they are if none
/// is past the plane, else the pieces; how many corners (0, 3 or 6). With
/// `NEAR_CUT` off the part in front of the plane, split from its first corner.
// One copy: its callers are compiled once per kind of memory.
#[inline(never)]
pub fn cut(triangle: &[ClipVertex; 3], viewport: &Viewport, out: &mut [ClipVertex; 6]) -> usize {
    if !on() {
        let mut quad = [triangle[0]; 4];
        let count = clip_triangle(triangle, &mut quad);
        let order: &[usize] = if count == 4 { &[0, 1, 2, 0, 2, 3] } else { &[0, 1, 2][..count] };
        order.iter().zip(out.iter_mut()).for_each(|(&corner, slot)| *slot = quad[corner]);
        return order.len();
    }
    let in_range = |corner: &ClipVertex| viewport.in_range(corner);
    let inside = triangle.each_ref().map(ClipVertex::visible);
    let count = inside.iter().filter(|&&inside| inside).count();
    if count == 0 || triangle.iter().zip(inside).any(|(corner, inside)| inside && !in_range(corner)) {
        return 0;
    }
    if count == 3 {
        out[..3].copy_from_slice(triangle);
        return 3;
    }
    let mut corners = 0;
    let mut piece = |a: &ClipVertex, b: &ClipVertex, c: &ClipVertex| {
        if [a, b, c].into_iter().all(&in_range) {
            for corner in [a, b, c] {
                out[corners] = *corner;
                corners += 1;
            }
        }
    };
    if count == 2 {
        // One corner outside: the quad split from the corner before it.
        let outside = inside.iter().position(|&inside| !inside).unwrap_or(0);
        let (before, after) = (&triangle[(outside + 2) % 3], &triangle[(outside + 1) % 3]);
        let a = near_corner(before, &triangle[outside]);
        let b = near_corner(after, &triangle[outside]);
        piece(before, &a, &b);
        piece(before, &b, after);
    } else {
        let only = inside.iter().position(|&inside| inside).unwrap_or(0);
        let a = near_corner(&triangle[only], &triangle[(only + 1) % 3]);
        let b = near_corner(&triangle[only], &triangle[(only + 2) % 3]);
        piece(&triangle[only], &a, &b);
    }
    corners
}

/// Planes over a raw draw's model-space position (x, y, z, 1): the near
/// plane (clip z + w), then the screen range's left, top, right and bottom
/// edges (times w). Below 0: past it.
pub type Planes = [[f32; 4]; 5];

pub fn planes(transform: &RawTransform, camera: &RawCamera) -> Planes {
    planes_of(&view_planes(camera), transform)
}

/// A row over a space taken back through a matrix into it, its last row 0 0 0 1.
#[inline(always)]
fn through(row: [f32; 4], matrix: &[[f32; 4]; 3]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for (column, value) in out.iter_mut().enumerate() {
        *value = row[0] * matrix[0][column] + row[1] * matrix[1][column] + row[2] * matrix[2][column];
    }
    out[3] += row[3];
    out
}

/// `planes` from the camera's (`view_planes`).
pub fn planes_of(view: &Planes, transform: &RawTransform) -> Planes {
    view.map(|row| through(row, &transform.world))
}

/// The camera's planes over world space: the same for every draw it sees.
pub fn view_planes(camera: &RawCamera) -> Planes {
    let mix = |[a, b, c, d]: [f32; 4]| {
        let p = &camera.projection;
        let mut row = [0.0f32; 4];
        for (k, value) in row.iter_mut().enumerate() {
            *value = a * p[0][k] + b * p[1][k] + c * p[2][k] + d * p[3][k];
        }
        through(row, &camera.view)
    };
    // Screen position = centre + scale x clip / w, w > 0 in front.
    let Viewport { centre: [x, y], scale: [scale_x, scale_y] } = Viewport::of_raw(camera);
    [
        mix([0.0, 0.0, 1.0, 1.0]),
        mix([scale_x, 0.0, 0.0, x]),
        mix([0.0, scale_y, 0.0, y]),
        mix([-scale_x, 0.0, 0.0, RANGE_END - x]),
        mix([0.0, -scale_y, 0.0, RANGE_END - y]),
    ]
}

/// The planes the vertices of a raw draw can lie past, over its raw (not
/// scaled) positions (`reach`).
#[derive(Clone, Copy)]
pub struct Reached {
    near: Option<[f32; 4]>,
    edges: [[f32; 4]; 4],
    edge_count: usize,
}

/// The planes of `Reached` side by side, to judge a box of raw positions
/// against all of them at once.
struct Sides {
    /// Per axis: the four edges (lanes), then the near plane, the same turned
    /// around, and two unused ones.
    rows: [[F4; 2]; 3],
    sizes: [[F4; 2]; 3],
    /// Twice the planes' constants, less what rounding can be off.
    rest: [F4; 2],
}

impl Sides {
    fn new(reached: &Reached) -> Self {
        // A plane not asked for: nothing is past it.
        const NONE: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
        let mut planes = [NONE; 8];
        planes[..reached.edge_count].copy_from_slice(&reached.edges[..reached.edge_count]);
        planes[4] = reached.near.unwrap_or(NONE);
        planes[5] = planes[4].map(|part| -part);
        let pair = |part: &dyn Fn(&[f32; 4]) -> f32| [0, 4].map(|from| F4::from_lanes([0, 1, 2, 3].map(|lane| part(&planes[from + lane]))));
        Sides {
            rows: [0, 1, 2].map(|axis| pair(&|row| row[axis])),
            sizes: [0, 1, 2].map(|axis| pair(&|row| row[axis].abs())),
            // The sums `past_planes` makes of a position, and the box's here,
            // are off by a few units in the last place of their largest part.
            rest: pair(&|row| 2.0 * row[3] - ((row[0].abs() + row[1].abs() + row[2].abs()) * 32768.0 + row[3].abs()) * (1.0 / (1 << 17) as f32)),
        }
    }

    /// Of the positions in a box: whether none is past a plane, whether all
    /// are past the near plane; both certain.
    #[inline(always)]
    fn of_box(&self, Box32 { low, high }: &Box32) -> (bool, bool) {
        let sums = [0, 1, 2].map(|axis| (high[axis] as i32 + low[axis] as i32) as f32);
        let differences = [0, 1, 2].map(|axis| (high[axis] as i32 - low[axis] as i32) as f32);
        let side = |half: usize| {
            let middle = self.rest[half].mla_n(self.rows[0][half], sums[0]).mla_n(self.rows[1][half], sums[1]).mla_n(self.rows[2][half], sums[2]);
            let reach = |sum: F4, axis: usize| sum.mla_n(self.sizes[axis][half], -differences[axis]);
            reach(reach(reach(middle, 0), 1), 2)
        };
        let (edges, near) = (side(0).below_zero(), side(1).below_zero());
        (edges | near & 1 == 0, near & 2 == 0)
    }
}

/// What a draw's position format says of its place (`reach`).
pub enum Reach {
    /// No vertex past a plane: the GE draws it as it is.
    Nowhere,
    /// Every vertex past the same one: the GE draws none of its triangles.
    Whole,
    /// Some may be past these.
    Some(Reached),
    /// The format doesn't say (float positions, skinned, morphed, through
    /// mode).
    Unknown,
}

/// Whether a format's positions have a range `reach` knows (1 = 8-bit, 2 =
/// 16-bit ones; 0: not), which with the object is all its answer depends on.
pub fn ranged_positions(format: VertexFormat) -> u8 {
    let position = (format.0 >> 7) & 3;
    if !(position == 1 || position == 2) || format.is_through() || format.morph_count() != 1 || format.has_weights() {
        return 0;
    }
    position as u8
}

/// The objects of a frame whose vertices reach nowhere near the camera
/// (`Reach::Nowhere`), so that the next draw of one needs no planes: most
/// objects have several draws, and Need for Speed draws most of them twice.
pub struct FarObjects {
    frame: u32,
    /// Per `Draw::transform` number - 1: `ranged_positions` known to be far.
    far: [u8; MAX_RAW_TRANSFORMS],
}

impl FarObjects {
    pub const NONE: FarObjects = FarObjects { frame: 0, far: [0; MAX_RAW_TRANSFORMS] };

    /// Forgets the objects of another frame than number `frame`. A frame
    /// still being recorded (drawn early) has no number yet, 0: nothing is
    /// kept of it.
    pub fn of_frame(&mut self, frame: u32) {
        if self.frame != frame {
            *self = FarObjects { frame, ..FarObjects::NONE };
        }
    }

    pub fn is_far(&self, transform: u32, positions: u8) -> bool {
        self.far.get((transform as usize).wrapping_sub(1)).is_some_and(|far| far & positions != 0)
    }

    pub fn note(&mut self, transform: u32, positions: u8) {
        if self.frame == 0 {
            return;
        }
        if let Some(far) = self.far.get_mut((transform as usize).wrapping_sub(1)) {
            *far |= positions;
        }
    }
}

/// Where the vertices of an unskinned draw can lie about `planes`, from its
/// position format alone: 8- and 16-bit positions lie in [-1, 1] after the
/// format's scale.
pub fn reach(format: VertexFormat, planes: &Planes) -> Reach {
    if ranged_positions(format) == 0 {
        return Reach::Unknown;
    }
    let mut reached = Reached { near: None, edges: [[0.0; 4]; 4], edge_count: 0 };
    let scale = format.position_scale(); // a power of two: exact
    for (k, row) in planes.iter().enumerate() {
        let spread = row[0].abs() + row[1].abs() + row[2].abs();
        if row[3] + spread < 0.0 {
            return Reach::Whole;
        }
        if row[3] - spread > 0.0 {
            continue;
        }
        let raw = [row[0] * scale, row[1] * scale, row[2] * scale, row[3]];
        if k == 0 {
            reached.near = Some(raw);
        } else {
            reached.edges[reached.edge_count] = raw;
            reached.edge_count += 1;
        }
    }
    if reached.near.is_none() && reached.edge_count == 0 {
        Reach::Nowhere
    } else {
        Reach::Some(reached)
    }
}

/// Whether `format`'s positions are floats of a draw the GPU can transform
/// as it is (no bones, no morphing, not through mode).
pub fn float_positions(format: VertexFormat) -> bool {
    (format.0 >> 7) & 3 == 3 && !format.is_through() && format.morph_count() == 1 && !format.has_weights()
}

/// Whether raw `draw` is one `FACING_RANGE` looks through: float positions,
/// few corners, facing the screen (`facing::faces_screen`).
///
/// Phantasy Star Portable's first title after a boot: the beam that sweeps
/// over the layers is one quad of floats that grows past the GE's screen
/// range before it has faded. The GE then throws it away (Clipper.cpp
/// :277-283, both triangles share the corner; the glow is gone
/// from one picture to the next); the GPU drew it for ~1.3 s more, 7 levels
/// over most of the screen.
pub fn asks_facing(draw: &Draw, transform: &RawTransform, camera: &RawCamera) -> bool {
    is_small_float(draw) && crate::facing::faces_screen(transform, camera)
}

/// Its part that the draw alone answers.
pub fn is_small_float(draw: &Draw) -> bool {
    draw.flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_SPRITES) == draw_flags::RAW_VERTICES
        && draw.bones == 0
        && draw.index_count <= 3 * MOST_FACING_VERTICES
        && float_positions(VertexFormat(draw.vertex_format))
}

/// Whether `asks_facing` is asked at all.
pub fn facing_on() -> bool {
    on() && FACING_RANGE.load(Ordering::Relaxed)
}

/// The planes of an object whose layers face the screen, for its small draws
/// with float positions, which can lie past any of them (`asks_facing`).
#[derive(Clone, Copy)]
pub struct FacingPlanes {
    pub reached: Reached,
    /// The four edges' x, y, z parts and constants, an edge a lane.
    edges: [F4; 4],
    /// The near plane's z part and constant (it has no x and y: the layers
    /// face the screen).
    near: [F4; 2],
}

impl FacingPlanes {
    pub fn new(planes: &Planes) -> Self {
        let &[near, left, top, right, bottom] = planes;
        let edges = [left, top, right, bottom];
        FacingPlanes {
            reached: Reached { near: Some(near), edges, edge_count: 4 },
            edges: [0, 1, 2, 3].map(|part| F4::from_lanes(edges.map(|row| row[part]))),
            near: [F4::splat(near[2]), F4::splat(near[3])],
        }
    }

    /// Whether one of the float positions at the start of every `stride`
    /// bytes of `bytes` is past a plane.
    #[inline(always)]
    pub fn any_past(&self, bytes: &[u8], stride: usize) -> bool {
        let part = |position: &[u8; 12], k: usize| f32::from_le_bytes([position[4 * k], position[4 * k + 1], position[4 * k + 2], position[4 * k + 3]]);
        let mut least = F4::splat(1.0);
        for position in bytes.chunks(stride.max(1)).filter_map(|vertex| vertex.first_chunk::<12>()) {
            let (x, y, z) = (part(position, 0), part(position, 1), part(position, 2));
            let edges = self.edges[3].mla_n(self.edges[0], x).mla_n(self.edges[1], y).mla_n(self.edges[2], z);
            least = least.min(edges).min(self.near[1].mla_n(self.near[0], z));
        }
        least.below_zero() != 0
    }
}

/// What `find` marks, one bit per vertex of a draw's span: used by the
/// draw, past the near plane, in front of it but off the screen range.
pub struct Marks<'a> {
    pub seen: &'a mut [u32],
    pub behind: &'a mut [u32],
    pub off: &'a mut [u32],
}

/// The bits of word `word` that lie in `from..to`.
fn word_mask(word: u32, from: u32, to: u32) -> u32 {
    let (start, end) = (from.max(32 * word), to.min(32 * word + 32));
    if start >= end {
        return 0;
    }
    (u32::MAX >> (32 - (end - start))) << (start % 32)
}

impl Marks<'_> {
    /// Whether vertices `from..to` (counted from the span's first) are all
    /// in front and on the range, and whether all are past the near plane.
    fn of_range(&self, from: u32, to: u32) -> (bool, bool) {
        let (mut none, mut all) = (true, true);
        for word in from / 32..to.div_ceil(32) {
            let mask = word_mask(word, from, to);
            let (behind, off) = (self.behind[word as usize] & mask, self.off[word as usize] & mask);
            none &= behind | off == 0;
            all &= behind == mask;
        }
        (none, all)
    }

    fn marked(marks: &[u32], vertex: u32) -> bool {
        marks.get((vertex / 32) as usize).is_some_and(|word| word >> (vertex % 32) & 1 != 0)
    }

    /// The marks of 32 vertices from `vertex` on (0 past the end).
    fn from(marks: &[u32], vertex: u32) -> u32 {
        let word = |k: u32| marks.get(k as usize).copied().unwrap_or(0) as u64;
        ((word(vertex / 32) | word(vertex / 32 + 1) << 32) >> (vertex % 32)) as u32
    }
}

/// Where `find` reads a draw's vertices.
pub trait VertexSource {
    /// The most 32s of vertices `stretch` gives at once (at least 1).
    fn most_words(&self) -> usize;

    /// The bytes of `count` whole vertices from `vertex` on, and behind them
    /// room up to the next 32 of them (any bytes: `find` reads but doesn't
    /// use them). At most `most_words` x 32. Uncached memory is read in
    /// bursts, so a stretch at a time.
    fn stretch(&mut self, vertex: u32, count: u32) -> Option<&[u8]>;
}

/// Marks the vertices of `first..end` a raw draw of `format` uses in `marks`
/// (all zero before). `stored`: the draw's index runs (`runs`) or indices.
/// Whether any is past a plane; None if a vertex lies outside `first..end`
/// or can't be read. `boxes` (one per 32 vertices): vertices of known ones are
/// read only if they straddle a plane, unknown ones are filled in (12-byte
/// vertices only).
#[allow(clippy::too_many_arguments)]
pub fn find(
    stored: &[u16],
    runs: bool,
    (first, end): (u32, u32),
    marks: &mut Marks,
    reached: &Reached,
    format: VertexFormat,
    source: &mut impl VertexSource,
    mut boxes: Option<&mut Boxes>,
) -> Option<bool> {
    let vertices = end.checked_sub(first)?;
    let words = vertices.div_ceil(32) as usize;
    let (seen, behind, off) = (marks.seen.get_mut(..words)?, marks.behind.get_mut(..words)?, marks.off.get_mut(..words)?);
    if runs {
        for run in stored.chunks_exact(3) {
            let from = (run[2] as u32).checked_sub(first)?;
            let to = from + run[1] as u32;
            if to > vertices {
                return None;
            }
            for word in from / 32..to.div_ceil(32) {
                seen[word as usize] |= word_mask(word, from, to);
            }
        }
    } else {
        for &index in stored {
            let slot = (index as u32).checked_sub(first).filter(|&slot| slot < vertices)?;
            seen[(slot / 32) as usize] |= 1 << (slot % 32);
        }
    }
    let fields = Fields::of(format);
    if fields.shape().is_none() || boxes.as_ref().is_some_and(|boxes| boxes.of.len() < words) {
        boxes = None;
    }
    let sides = Sides::new(reached);
    let most = source.most_words().max(1);
    let mut any = 0;
    // Whether word `k`'s vertices have to be read: some are used, and their
    // box doesn't say where they all lie.
    let mut asks = |k: usize, behind: &mut [u32], boxes: &Option<&mut Boxes>| {
        let known = boxes.as_ref().map(|boxes| boxes.of[k]).filter(|known| seen[k] != 0 && known.is_known());
        match known.map(|known| sides.of_box(&known)) {
            Some((true, _)) => false,
            Some((_, true)) => {
                behind[k] = seen[k];
                any |= seen[k];
                false
            }
            _ => seen[k] != 0,
        }
    };
    let mut next = 0;
    let mut marked = 0;
    while next < words {
        let word = next;
        next += 1;
        if !asks(word, behind, &boxes) {
            continue;
        }
        // The words after it that are read too, in one go.
        let mut used = 1;
        while next < words && used < most {
            next += 1;
            if !asks(next - 1, behind, &boxes) {
                break;
            }
            used += 1;
        }
        let from = 32 * word as u32;
        let bytes = source.stretch(first + from, (32 * used as u32).min(vertices - from))?;
        if bytes.len() < 32 * used * fields.stride {
            return None;
        }
        for (part, bytes) in (word..word + used).zip(bytes.chunks_exact((32 * fields.stride).max(1))) {
            let known = boxes.as_ref().is_some_and(|boxes| boxes.of[part].is_known());
            let (past_near, past_edge) = past_planes(bytes, &fields, reached, &sides, known);
            behind[part] = past_near & seen[part];
            off[part] = past_edge & seen[part];
            marked |= behind[part] | off[part];
            if let Some(boxes) = boxes.as_mut().filter(|_| !known) {
                // (The span's last ones: only its own, not what lies behind them.)
                let own = (vertices as usize - 32 * part).min(32);
                boxes.of[part] = box_of(bytes, &fields, own);
                boxes.filled = true;
            }
        }
    }
    Some(any | marked != 0)
}

/// The box of the first `count` (at most 32) vertices at `bytes` (32 of them;
/// `Fields::shape`).
fn box_of(bytes: &[u8], fields: &Fields, count: usize) -> Box32 {
    if let Some(shape) = fields.shape().filter(|_| count == 32 && bytes.len() >= 32 * fields.stride) {
        // Safe: 32 whole vertices of that shape.
        return unsafe { box_of_32(bytes.as_ptr(), shape) };
    }
    let value = |vertex: &[u8], axis: usize| i16::from_le_bytes([vertex[fields.at + 2 * axis], vertex[fields.at + 1 + 2 * axis]]);
    bytes.chunks_exact(fields.stride).take(count).fold(Box32::UNKNOWN, |all, vertex| all.with([0, 1, 2].map(|axis| value(vertex, axis))))
}

/// Whether `find` can keep boxes of `format`'s vertices (`Boxes`).
pub fn has_boxes(format: VertexFormat) -> bool {
    Fields::of(format).shape().is_some()
}

/// Vertices with 16-bit positions at their end that are judged by boxes first.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// 12 bytes: Need for Speed's track.
    Twelve,
    /// 16 bytes: its cars, with normals.
    Sixteen,
}

/// Where a vertex's position lies (`past_planes`).
struct Fields {
    stride: usize,
    at: usize,
    /// 16-bit values, else 8-bit ones.
    wide: bool,
    /// Floats (`FacingPlanes`).
    float: bool,
}

impl Fields {
    fn of(format: VertexFormat) -> Fields {
        let layout = format.layout();
        Fields {
            stride: layout.size as usize,
            at: layout.position_offset as usize,
            wide: (format.0 >> 7) & 3 == 2, // 16-bit positions, else 8-bit (`reach`)
            float: (format.0 >> 7) & 3 == 3,
        }
    }

    fn shape(&self) -> Option<Shape> {
        match (self.wide, self.stride, self.at) {
            (true, 12, 6) => Some(Shape::Twelve),
            (true, 16, 10) => Some(Shape::Sixteen),
            _ => None,
        }
    }
}

/// One bit per vertex of the 32 at `bytes`: past the near plane; in front of
/// it and past an edge. `straddle`: their box is known not to say.
#[inline(never)]
fn past_planes(bytes: &[u8], fields: &Fields, reached: &Reached, sides: &Sides, straddle: bool) -> (u32, u32) {
    let &Fields { stride, at, wide, float } = fields;
    if bytes.len() < 32 * stride || stride < at + if float { 12 } else if wide { 6 } else { 3 } {
        return (u32::MAX, 0); // can't happen: whole vertices
    }
    if let Some(shape) = fields.shape() {
        // Most 32s lie on one side of every plane.
        if !straddle {
            // Safe: 32 whole vertices (above).
            match sides.of_box(&unsafe { box_of_32(bytes.as_ptr(), shape) }) {
                (true, _) => return (0, 0),
                (_, true) => return (u32::MAX, 0),
                _ => (),
            }
        }
        #[cfg(target_arch = "arm")]
        // Safe: 32 whole vertices.
        return unsafe {
            match shape {
                Shape::Twelve => neon::past_planes(reached, |k| neon::positions(neon::ends_of_12(bytes.as_ptr().add(k * 12)))),
                Shape::Sixteen => neon::past_planes(reached, |k| neon::positions(neon::ends_of_16(bytes.as_ptr().add(k * 16)))),
            }
        };
    }
    let (mut behind, mut off) = (0, 0);
    for done in (0..32).step_by(4) {
        let places = [0, 1, 2, 3].map(|lane| (done + lane) * stride + at);
        let part = |k: usize| {
            F4::from_lanes(places.map(|place| {
                if float {
                    let at = place + 4 * k;
                    f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
                } else if wide {
                    i16::from_le_bytes([bytes[place + 2 * k], bytes[place + 2 * k + 1]]) as f32
                } else {
                    bytes[place + k] as i8 as f32
                }
            }))
        };
        let (x, y, z) = (part(0), part(1), part(2));
        let past = |row: &[f32; 4]| x.mul_n(row[0]).mla_n(y, row[1]).mla_n(z, row[2]).add(F4::splat(row[3])).below_zero();
        behind |= reached.near.as_ref().map_or(0, past) << done;
        off |= reached.edges[..reached.edge_count].iter().fold(0, |bits, row| bits | past(row)) << done;
    }
    (behind, off & !behind)
}

#[cfg(target_arch = "arm")]
use neon::box_of_32;

/// The box of 32 vertices.
#[cfg(not(target_arch = "arm"))]
unsafe fn box_of_32(at: *const u8, shape: Shape) -> Box32 {
    let stride = if shape == Shape::Twelve { 12 } else { 16 };
    (0..32).fold(Box32::UNKNOWN, |all, k| all.with([0, 1, 2].map(|axis| (at.add(stride * (k + 1) - 6 + 2 * axis) as *const i16).read_unaligned())))
}

/// `past_planes` for vertices of a `Shape`: the same sums in the same order, the
/// answers gathered in NEON registers and moved to the core once for all 32
/// vertices (a move waits for the NEON queue, ~20 cycles: one per plane and
/// four vertices was most of the time).
#[cfg(target_arch = "arm")]
mod neon {
    use super::{Box32, Reached, Shape};
    use core::arch::arm::*;

    /// Four vertices' x, y, z.
    type Positions = [float32x4_t; 3];

    /// Four vertices' x, y, z in every second halfword (the upper ones),
    /// something else of theirs in the others.
    type Ends = [int16x8_t; 3];

    /// Of 12 bytes: the last three of six halfwords, so every second triple.
    #[inline(always)]
    pub unsafe fn ends_of_12(at: *const u8) -> Ends {
        let triples = vld3q_s16(at as *const i16);
        [triples.0, triples.1, triples.2]
    }

    /// Of 16 bytes: the last three of eight halfwords, so the last three of
    /// every second four.
    #[inline(always)]
    pub unsafe fn ends_of_16(at: *const u8) -> Ends {
        let fours = vld4q_s16(at as *const i16);
        [fours.1, fours.2, fours.3]
    }

    #[inline(always)]
    pub unsafe fn positions(ends: Ends) -> Positions {
        ends.map(|halves| vcvtq_f32_s32(vshrq_n_s32::<16>(vreinterpretq_s32_s16(halves))))
    }

    /// `super::box_of_32`.
    #[inline(never)]
    pub unsafe fn box_of_32(at: *const u8, shape: Shape) -> Box32 {
        match shape {
            Shape::Twelve => around(|k| ends_of_12(at.add(48 * k))),
            Shape::Sixteen => around(|k| ends_of_16(at.add(64 * k))),
        }
    }

    /// The box of eight times four vertices, all in NEON registers.
    #[inline(always)]
    unsafe fn around(read: impl Fn(usize) -> Ends) -> Box32 {
        let first = read(0);
        let (mut low, mut high) = (first, first);
        for k in 1..8 {
            let next = read(k);
            low = [vminq_s16(low[0], next[0]), vminq_s16(low[1], next[1]), vminq_s16(low[2], next[2])];
            high = [vmaxq_s16(high[0], next[0]), vmaxq_s16(high[1], next[1]), vmaxq_s16(high[2], next[2])];
        }
        let mut all = Box32::UNKNOWN;
        for axis in 0..3 {
            // (The other halfwords are texture coordinates, colours, normals.)
            let odd = |values: int16x8_t| vmovn_s32(vshrq_n_s32::<16>(vreinterpretq_s32_s16(values)));
            let (low, high) = (odd(low[axis]), odd(high[axis]));
            let (low, high) = (vpmin_s16(low, low), vpmax_s16(high, high));
            let (low, high) = (vpmin_s16(low, low), vpmax_s16(high, high));
            vst1_lane_s16::<0>(&mut all.low[axis], low);
            vst1_lane_s16::<0>(&mut all.high[axis], high);
        }
        all
    }

    /// Per vertex: past the near plane, past an edge and not that. A sum's next
    /// step waits ~9 cycles for the one before, so the five planes' go side
    /// by side, each step for all of them.
    #[inline(always)]
    unsafe fn past([x, y, z]: Positions, planes: &[[f32; 4]; 5]) -> (uint16x4_t, uint16x4_t) {
        let [near, left, top, right, bottom] = planes;
        let (a, b, c, d, e) = (vmulq_n_f32(x, near[0]), vmulq_n_f32(x, left[0]), vmulq_n_f32(x, top[0]), vmulq_n_f32(x, right[0]), vmulq_n_f32(x, bottom[0]));
        let (a, b, c, d, e) =
            (vmlaq_n_f32(a, y, near[1]), vmlaq_n_f32(b, y, left[1]), vmlaq_n_f32(c, y, top[1]), vmlaq_n_f32(d, y, right[1]), vmlaq_n_f32(e, y, bottom[1]));
        let (a, b, c, d, e) =
            (vmlaq_n_f32(a, z, near[2]), vmlaq_n_f32(b, z, left[2]), vmlaq_n_f32(c, z, top[2]), vmlaq_n_f32(d, z, right[2]), vmlaq_n_f32(e, z, bottom[2]));
        let (a, b, c, d, e) = (
            vaddq_f32(a, vdupq_n_f32(near[3])),
            vaddq_f32(b, vdupq_n_f32(left[3])),
            vaddq_f32(c, vdupq_n_f32(top[3])),
            vaddq_f32(d, vdupq_n_f32(right[3])),
            vaddq_f32(e, vdupq_n_f32(bottom[3])),
        );
        let zero = vdupq_n_f32(0.0);
        let (a, b, c, d, e) = (vcltq_f32(a, zero), vcltq_f32(b, zero), vcltq_f32(c, zero), vcltq_f32(d, zero), vcltq_f32(e, zero));
        (vmovn_u32(a), vmovn_u32(vbicq_u32(vorrq_u32(vorrq_u32(b, c), vorrq_u32(d, e)), a)))
    }

    /// The bits of 32 answers of eight a register.
    #[inline(always)]
    unsafe fn bits(answers: [uint8x8_t; 4]) -> u32 {
        let pairs = [vpadd_u8(answers[0], answers[1]), vpadd_u8(answers[2], answers[3])];
        let fours = vpadd_u8(pairs[0], pairs[1]);
        vget_lane_u32::<0>(vreinterpret_u32_u8(vpadd_u8(fours, fours)))
    }

    /// `read(k)`: the positions of vertices k .. k + 4.
    #[inline(always)]
    pub unsafe fn past_planes(reached: &Reached, read: impl Fn(usize) -> Positions) -> (u32, u32) {
        let weights = vcreate_u8(0x8040_2010_0804_0201);
        // (Planes not asked for: 1 everywhere.)
        let mut planes = [[0.0, 0.0, 0.0, 1.0]; 5];
        if let Some(near) = reached.near {
            planes[0] = near;
        }
        for (plane, edge) in planes[1..].iter_mut().zip(&reached.edges[..reached.edge_count.min(4)]) {
            *plane = *edge;
        }
        let (mut behind, mut off) = ([vdup_n_u8(0); 4], [vdup_n_u8(0); 4]);
        for eight in 0..4 {
            let (low, high) = (past(read(8 * eight), &planes), past(read(8 * eight + 4), &planes));
            behind[eight] = vand_u8(vmovn_u16(vcombine_u16(low.0, high.0)), weights);
            off[eight] = vand_u8(vmovn_u16(vcombine_u16(low.1, high.1)), weights);
        }
        (bits(behind), bits(off))
    }
}

/// What becomes of a raw draw's triangles (`split`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part<'a> {
    /// An index run (`[primitive type, count, first vertex]`), one of the
    /// draw's or a stretch of it, the GE draws as it is.
    Run(&'a [u16]),
    /// A triangle it draws as it is.
    Whole([u16; 3]),
    /// One it cuts at the near plane (`cut`).
    Cut([u16; 3]),
    /// This many it doesn't draw: a corner off the screen range, or all past
    /// the plane.
    Gone(u32),
}

/// Gives `part` all of a draw's triangles in order, by `marks` (`find`, from
/// vertex `first` on). `stored`: its words.
// One copy for the count and the lists made after it.
#[inline(never)]
pub fn split(draw: &Draw, stored: &[u16], first: u32, marks: &Marks, part: &mut dyn FnMut(Part)) {
    let of_triangle = |triangle: [u16; 3]| {
        let count = |marks: &[u32]| triangle.iter().filter(|&&vertex| Marks::marked(marks, (vertex as u32).wrapping_sub(first))).count();
        match count(marks.behind) {
            _ if count(marks.off) != 0 => Part::Gone(1),
            0 => Part::Whole(triangle),
            3 => Part::Gone(1),
            _ => Part::Cut(triangle),
        }
    };
    if draw.flags & draw_flags::INDEX_RUNS == 0 {
        let strip = Frame::stored_strip(draw);
        let count = if strip { stored.len().saturating_sub(2) } else { stored.len() / 3 };
        for t in 0..count {
            let triangle = if strip { strip_triangle(t as u32).map(|k| stored[k as usize]) } else { [0, 1, 2].map(|k| stored[3 * t + k]) };
            // (The joins of a strip: they draw nothing.)
            if !strip || !degenerate(triangle) {
                part(of_triangle(triangle));
            }
        }
        return;
    }
    for run in stored.chunks_exact(3) {
        let from = (run[2] as u32).wrapping_sub(first);
        let (none, all) = marks.of_range(from, from + run[1] as u32);
        if none {
            part(Part::Run(run));
        } else if all {
            part(Part::Gone(run_triangles(run[0], run[1])));
        } else if run[0] as u32 == TRIANGLE_STRIP {
            split_strip(run, from, marks, part);
        } else {
            let mut corners = run_indices(run);
            while let (Some(a), Some(b), Some(c)) = (corners.next(), corners.next(), corners.next()) {
                part(of_triangle([a, b, c]));
            }
        }
    }
}

/// The kept triangles of strips (`split`'s `Part::Run` and `Part::Whole`) as
/// one triangle strip: the same triangles in the same order and winding
/// (joined as in `frame::stitched_strip`), a third of a list's indices.
/// Counts them where there is no room yet (`out` empty).
pub struct KeptStrip<'a> {
    out: &'a mut [u16],
    pub length: usize,
    /// The strip's last two indices.
    tail: [u16; 2],
}

impl<'a> KeptStrip<'a> {
    /// The most indices one `run` adds besides its own.
    pub const JOIN: usize = 3;

    pub fn new(out: &'a mut [u16]) -> Self {
        KeptStrip { out, length: 0, tail: [0; 2] }
    }

    #[inline(always)]
    fn push(&mut self, index: u16) {
        if let Some(slot) = self.out.get_mut(self.length) {
            *slot = index;
        }
        self.length += 1;
    }

    /// The strip of `count` vertices from `base` on (nothing for under 3).
    pub fn run(&mut self, base: u16, count: u16) {
        if count < 3 {
            return;
        }
        // It goes on where the strip ends (the stretches `split_strip` judges).
        let goes_on = self.length != 0 && self.length % 2 == 0 && self.tail == [base, base.wrapping_add(1)];
        let from = if goes_on { 2 } else { 0 };
        if !goes_on {
            self.join(base);
        }
        let room = self.out.len().min(self.length)..self.out.len().min(self.length + (count - from) as usize);
        for (slot, k) in self.out[room].iter_mut().zip(from..count) {
            *slot = base.wrapping_add(k);
        }
        self.length += (count - from) as usize;
        self.tail = [base.wrapping_add(count - 2), base.wrapping_add(count - 1)];
    }

    pub fn triangle(&mut self, [a, b, c]: [u16; 3]) {
        self.join(a);
        [a, b, c].into_iter().for_each(|index| self.push(index));
        self.tail = [b, c];
    }

    /// Before a triangle that begins at `next`, at an even place.
    fn join(&mut self, next: u16) {
        if self.length != 0 {
            self.push(self.tail[1]);
            self.push(next);
            if self.length % 2 != 0 {
                self.push(next);
            }
        }
    }
}

/// `split` for one strip run, its first vertex `from` in `marks`: its
/// vertices lie side by side, so 30 triangles are judged at once and those
/// alike go out together (Need for Speed: ~40,000 triangles a frame).
fn split_strip(run: &[u16], from: u32, marks: &Marks, part: &mut dyn FnMut(Part)) {
    let triangles = run_triangles(run[0], run[1]);
    let mut t = 0;
    while t < triangles {
        // Bit k: triangle t + k, corners k, k + 1, k + 2 (30 of them whole).
        let (behind, off) = (Marks::from(marks.behind, from + t), Marks::from(marks.off, from + t));
        let gone = off | off >> 1 | off >> 2 | behind & behind >> 1 & behind >> 2;
        let cut = (behind | behind >> 1 | behind >> 2) & !gone;
        let most = (triangles - t).min(30);
        let corners = || strip_triangle(t).map(|k| run[2].wrapping_add(k as u16));
        let alike = if gone & 1 != 0 {
            let alike = gone.trailing_ones().min(most);
            part(Part::Gone(alike));
            alike
        } else if cut & 1 != 0 {
            part(Part::Cut(corners()));
            1
        } else if t % 2 != 0 {
            // (A strip begins with an even triangle: the winding.)
            part(Part::Whole(corners()));
            1
        } else {
            let alike = (gone | cut).trailing_zeros().min(most);
            part(Part::Run(&[run[0], alike as u16 + 2, run[2].wrapping_add(t as u16)]));
            alike
        };
        t += alike;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A corner whose screen position is (x, y) in a 480 x 272 view.
    fn at(x: f32, y: f32, z: f32, w: f32, color: u32) -> ClipVertex {
        ClipVertex { x: x * w, y: y * w, z, w, u: 0.0, v: 0.0, color, fog: 1.0 }
    }

    const GREY: u32 = 0xFF40_4040;

    /// Clip x, y as they are, in the middle of the range.
    const MIDDLE: Viewport = Viewport { centre: [2048.0; 2], scale: [1.0; 2] };

    /// The quad left by one corner outside is split from the corner before
    /// it, and the new corners take the colour at the cut's place, in whole
    /// steps of 1/256, whatever the outside corner's w is.
    #[test]
    fn the_near_plane_cut_gives_the_ges_pieces_and_colours() {
        for outside in 0..3 {
            let mut triangle = [at(0.0, 0.0, 0.0, 4.0, GREY); 3];
            triangle[(outside + 1) % 3] = at(1.0, 0.0, 2.0, 4.0, GREY);
            // z + w: 4 for the corner before, 6 after, -12 outside.
            triangle[outside] = ClipVertex { x: 1.0, y: 1.0, z: -2.0, w: -10.0, u: 1.0, v: 0.0, color: 0xFFFF_FFFF, fog: 1.0 };
            let mut out = [ClipVertex::default(); 6];
            assert_eq!(cut(&triangle, &MIDDLE, &mut out), 6);
            let (before, after) = (triangle[(outside + 2) % 3], triangle[(outside + 1) % 3]);
            assert_eq!((out[0], out[3], out[5]), (before, before, after));
            assert_eq!(out[2], out[4], "the second new corner is shared");
            // t = 4 / 16 and 6 / 18 = 85 / 256: (64 (256 - s) + 255 s) >> 8.
            assert_eq!((out[1].color & 0xFF, out[2].color & 0xFF), (111, 127));
            assert_eq!((out[1].u, out[1].fog), (0.25, 1.0));
            for new in [out[1], out[2]] {
                assert!((new.z + new.w).abs() < 1.0e-5, "on the near plane");
            }
        }
    }

    #[test]
    fn pieces_with_a_corner_off_the_ges_screen_range_are_thrown_away() {
        // The new corners: at t 6 / 9 from the second to the outside one,
        // x / w = 5 (the first piece's alone), and at t 4 / 7 from the first,
        // x / w = 3.5 (both pieces').
        let inside = [at(0.0, 0.0, 0.0, 4.0, GREY), at(-1.0, 0.0, 2.0, 4.0, GREY)];
        let outside = ClipVertex { x: 7.0, y: 0.0, z: -2.0, w: -1.0, ..inside[0] };
        let triangle = [inside[0], inside[1], outside];
        let mut out = [ClipVertex::default(); 6];
        // The range's left or right edge at the given clip x / w.
        let left = |x: f32| Viewport { centre: [-x, 2048.0], scale: [1.0; 2] };
        let right = |x: f32| Viewport { centre: [RANGE_END - x, 2048.0], scale: [1.0; 2] };
        assert_eq!(cut(&triangle, &left(-100.0), &mut out), 6);
        assert_eq!(cut(&triangle, &right(4.0), &mut out), 3, "the second piece is left");
        assert_eq!((out[0], out[2]), (inside[1], inside[0]));
        assert_eq!(cut(&triangle, &right(3.0), &mut out), 0, "the corner both pieces share");
        // A corner in front of the camera off the range: the whole triangle.
        assert_eq!(cut(&triangle, &left(-0.5), &mut out), 0);
        // Not cut: as it is, or thrown away too.
        let whole = [inside[0], inside[1], inside[0]];
        assert_eq!(cut(&whole, &left(-2.0), &mut out), 3);
        assert_eq!(cut(&whole, &left(-0.5), &mut out), 0);
        assert!(in_ge_range(0.0, 4095.9) && !in_ge_range(-0.1, 0.0) && !in_ge_range(4096.0, 0.0) && !in_ge_range(f32::NAN, 0.0));
    }

    fn camera() -> RawCamera {
        RawCamera {
            view: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            // w = -z, clip z = -z - 2: the near plane one unit in front.
            projection: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, -1.0, -2.0], [0.0, 0.0, -1.0, 0.0]],
            // The screen in the middle of the range: 2048 at the centre.
            viewport: [240.0, 136.0, 240.0, -136.0],
            depth: [0.5, 0.5, 1808.0, 1912.0],
            ..Default::default()
        }
    }

    fn object(z: f32) -> RawTransform {
        RawTransform { world: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, z]], ..Default::default() }
    }

    #[test]
    fn a_16_bit_draw_s_place_is_known_from_its_cube() {
        let format = VertexFormat(0x112); // Need for Speed's track: 16-bit positions
        let of = |format: VertexFormat, transform: &RawTransform| match reach(format, &planes(transform, &camera())) {
            Reach::Nowhere => "nowhere",
            Reach::Whole => "whole",
            Reach::Some(_) => "some",
            Reach::Unknown => "unknown",
        };
        assert_eq!(of(format, &object(-2.5)), "nowhere");
        assert_eq!(of(format, &object(-1.5)), "some");
        assert_eq!(of(format, &object(0.5)), "whole", "all past the near plane");
        assert_eq!(of(VertexFormat(0x19F), &object(-2.5)), "unknown", "float positions");
        assert!(matches!(reach(format, &[[f32::NAN, 0.0, 0.0, 0.0]; 5]), Reach::Some(_)));
        // In front, but far to the side: over the range's edge, or past it.
        let mut aside = object(-2.5);
        aside.world[0][3] = 20.0;
        assert_eq!(of(format, &aside), "some");
        aside.world[0][3] = 60.0;
        assert_eq!(of(format, &aside), "whole");
    }

    /// The planes say of a vertex what the cut's own tests say of its corner.
    #[test]
    fn the_planes_are_the_corners_tests() {
        let (transform, camera) = (object(-3.0), camera());
        let planes = planes(&transform, &camera);
        for k in 0..4000u32 {
            let part = |shift: u32| ((k.wrapping_mul(2_654_435_761) >> shift & 0xFF) as f32 - 127.5) / 8.0;
            let position = [part(0), part(8), part(16)];
            let ([x, y, z, w], _) = crate::raw_blocks::clip_position(&transform, &camera, position);
            let corner = ClipVertex { x, y, z, w, ..Default::default() };
            let past = |row: &[f32; 4]| row[0] * position[0] + row[1] * position[1] + row[2] * position[2] + row[3] < 0.0;
            assert_eq!(past(&planes[0]), !corner.visible(), "{position:?}");
            if corner.visible() {
                assert_eq!(planes[1..].iter().any(past), !Viewport::of_raw(&camera).in_range(&corner), "{position:?}");
            }
        }
    }

    /// 16-bit positions in a row, a few at a time (behind them far off ones).
    struct Rows {
        bytes: [u8; 6 * 128],
        most: usize,
        read: u32,
    }

    impl Rows {
        fn new(positions: &[[i16; 3]], most: usize) -> Self {
            let mut bytes = [0x80; 6 * 128];
            for (out, value) in bytes.chunks_exact_mut(2).zip(positions.iter().flatten()) {
                out.copy_from_slice(&value.to_le_bytes());
            }
            Rows { bytes, most, read: 0 }
        }
    }

    impl VertexSource for Rows {
        fn most_words(&self) -> usize {
            self.most
        }

        fn stretch(&mut self, vertex: u32, count: u32) -> Option<&[u8]> {
            assert!(count as usize <= 32 * self.most);
            self.read += 1;
            (vertex + count <= 64).then(|| &self.bytes[6 * vertex as usize..][..6 * count.next_multiple_of(32) as usize])
        }
    }

    const POSITIONS: VertexFormat = VertexFormat(0x100); // 16-bit positions only

    /// 32 at a time, in stretches of any length, as one by one.
    #[test]
    fn every_vertex_is_marked_as_the_planes_say() {
        let mut positions = [[0i16; 3]; 64];
        for (k, position) in positions.iter_mut().enumerate() {
            let k = k as u32;
            *position = [0, 11, 16].map(|shift| ((k + 1).wrapping_mul(2_654_435_761) >> shift) as i16);
        }
        let mut transform = object(-1.2);
        transform.world[0][0] = 30.0;
        let planes = planes(&transform, &camera());
        let Reach::Some(reached) = reach(POSITIONS, &planes) else { panic!("reaches") };
        for most in [1, 2, 5] {
            let (mut seen, mut behind, mut off) = ([0u32; 2], [0u32; 2], [0u32; 2]);
            let mut marks = Marks { seen: &mut seen, behind: &mut behind, off: &mut off };
            let runs = [crate::command::primitive::TRIANGLE_STRIP as u16, 9, 3, 4, 40, 20];
            assert_eq!(find(&runs, true, (3, 60), &mut marks, &reached, POSITIONS, &mut Rows::new(&positions, most), None), Some(true));
            let (mut past, mut aside) = (0, 0);
            for vertex in 3..60u32 {
                let used = vertex < 12 || vertex >= 20;
                let [x, y, z] = positions[vertex as usize].map(|value| value as f32 / 32768.0);
                let below = |row: &[f32; 4]| row[0] * x + row[1] * y + row[2] * z + row[3] < 0.0;
                let is_behind = used && below(&planes[0]);
                let is_off = used && !is_behind && planes[1..].iter().any(below);
                assert_eq!(Marks::marked(marks.behind, vertex - 3), is_behind, "{vertex} in stretches of {most}");
                assert_eq!(Marks::marked(marks.off, vertex - 3), is_off, "{vertex} in stretches of {most}");
                past += is_behind as u32;
                aside += is_off as u32;
            }
            assert!(past > 5 && aside > 5, "both kinds: {past}, {aside}");
        }
    }

    /// Phantasy Star Portable's beam: a quad of float positions facing the
    /// screen, in every game. As soon as a corner is past the GE's screen
    /// range its triangles are thrown away; before, the draw is left as it is.
    #[test]
    fn a_float_layer_grown_past_the_range_is_thrown_away() {
        const FORMAT: VertexFormat = VertexFormat(0x19F); // 32-bit texture coordinates, 8888 colours
        struct Quad(Vec<u8>, usize);
        impl VertexSource for Quad {
            fn most_words(&self) -> usize {
                1
            }
            fn stretch(&mut self, vertex: u32, _: u32) -> Option<&[u8]> {
                self.0.get(vertex as usize * self.1..)
            }
        }
        let mut camera = camera();
        // The title's camera: 4.157 PSP pixels a unit at z -79.
        camera.projection = [[1.3684082, 0.0, 0.0, 0.0], [0.0, 2.414856, 0.0, 0.0], [0.0, 0.0, -3.3333898e-5, -1.0000305], [0.0, 0.0, -1.0, 0.0]];
        let transform = object(0.0);
        let runs = [TRIANGLE_STRIP as u16, 4, 0];
        let draw = Draw { flags: draw_flags::INDEX_RUNS | draw_flags::RAW_VERTICES, vertex_format: FORMAT.0, index_count: 3, ..Default::default() };
        assert!(float_positions(FORMAT) && asks_facing(&draw, &transform, &camera));
        let (stride, at) = (FORMAT.layout().size as usize, FORMAT.layout().position_offset as usize);
        let facing = FacingPlanes::new(&planes(&transform, &camera));
        let reached = facing.reached;
        let gone = |corners: [[f32; 3]; 4]| {
            let mut bytes = vec![0xFFu8; 32 * stride];
            for (k, position) in corners.iter().enumerate() {
                let place = k * stride + at;
                position.iter().zip(bytes[place..].chunks_exact_mut(4)).for_each(|(value, out)| out.copy_from_slice(&value.to_le_bytes()));
            }
            let past = facing.any_past(&bytes[at..4 * stride], stride);
            let (mut seen, mut behind, mut off) = ([0u32; 1], [0u32; 1], [0u32; 1]);
            let mut marks = Marks { seen: &mut seen, behind: &mut behind, off: &mut off };
            let any = find(&runs, true, (0, 4), &mut marks, &reached, FORMAT, &mut Quad(bytes, stride), None).expect("readable");
            let mut gone = 0;
            split(&draw, &runs, 0, &marks, &mut |part| if let Part::Gone(triangles) = part { gone += triangles });
            assert_eq!(any, gone != 0);
            assert_eq!(past, any);
            gone
        };
        // The beam 17.6 s after a boot (the regression scene sweep-end), its
        // first corner at PSP pixel -2778.6 of the picture, and the same quad
        // smaller about the picture's middle: the range starts at -1808,
        // 2048 left of it, so at 2048 / 3018.6 = 0.6785 of the size.
        let beam = |size: f32| [[-726.109, -549.3427], [-644.8473, -641.8876], [641.4797, 651.5093], [722.7414, 558.9644]].map(|[x, y]: [f32; 2]| [x * size, y * size, -79.0]);
        assert_eq!((gone(beam(0.3)), gone(beam(0.678))), (0, 0), "on the range");
        // (The second triangle's nearest corner to an edge is the last one,
        // 2047.97 right of the middle: at 0.6816.)
        assert_eq!((gone(beam(0.679)), gone(beam(0.682)), gone(beam(1.0))), (1, 2, 2), "each triangle by its own corners");
        // A corner at the right at PSP pixel `x`: the range ends at 4096 - 1808 = 2288.
        let to = |x: f32| [[-100.0, 50.0, -79.0], [-100.0, -50.0, -79.0], [(x - 240.0) / 240.0 * 79.0 / 1.3684082, 50.0, -79.0], [100.0, -50.0, -79.0]];
        assert_eq!((gone(to(2287.9)), gone(to(2288.1))), (0, 2), "both triangles share the corner");
        // Each edge and the near plane alone.
        let one = |position: [f32; 3]| facing.any_past(&position.map(f32::to_le_bytes).concat(), 12);
        assert!(!one([0.0, 0.0, -79.0]) && !one([400.0, -400.0, -79.0]));
        assert!([[-600.0, 0.0, -79.0], [600.0, 0.0, -79.0], [0.0, 600.0, -79.0], [0.0, -600.0, -79.0], [0.0, 0.0, 1.0]].iter().all(|&position| one(position)));
        // Not asked: a wall in perspective, a skinned draw, other positions.
        let mut wall = transform;
        wall.world[2][0] = 0.1;
        assert!(!asks_facing(&draw, &wall, &camera));
        assert!(!asks_facing(&Draw { bones: 1, ..draw }, &transform, &camera));
        assert!(!asks_facing(&Draw { vertex_format: 0x112, ..draw }, &transform, &camera));
    }

    /// Vertices judged 32 at a time by their box first (`Shape`: 12 bytes, Need
    /// for Speed's track; 16, its cars) are marked as the same positions alone are.
    #[test]
    fn vertices_with_boxes_are_marked_the_same() {
        struct Bytes(Vec<u8>, usize, u32);
        impl VertexSource for Bytes {
            fn most_words(&self) -> usize {
                2
            }
            fn stretch(&mut self, vertex: u32, count: u32) -> Option<&[u8]> {
                self.2 += count.div_ceil(32);
                self.0.get(vertex as usize * self.1..(vertex + count).next_multiple_of(32) as usize * self.1)
            }
        }
        // 16-bit coordinates and 565 colours, or coordinates and normals, then positions.
        for (format, stride) in [(VertexFormat(0x112), 12usize), (VertexFormat(0x142), 16)] {
            assert_eq!((format.layout().size as usize, format.layout().position_offset as usize), (stride, stride - 6));
            assert!(has_boxes(format) && !has_boxes(POSITIONS));
            let mut transform = object(-1.2);
            transform.world[0][0] = 30.0;
            let Reach::Some(reached) = reach(format, &planes(&transform, &camera())) else { panic!("reaches") };
            const VERTICES: usize = 1024;
            let (mut all, mut whole) = (Vec::new(), Vec::new());
            for k in 0..VERTICES as u32 {
                // Groups around a place each, so that some lie on one side.
                let place = [3, 13, 16].map(|shift| ((k / 32 + 1).wrapping_mul(2_654_435_761) >> shift) as i16);
                let near = [5, 9, 15].map(|shift| ((k + 1).wrapping_mul(2_246_822_519) >> shift) as i16 / 8);
                let position: Vec<u8> = (0..3).flat_map(|axis| place[axis].saturating_add(near[axis]).to_le_bytes()).collect();
                all.extend(&position);
                whole.extend(k.wrapping_mul(0x9E37_79B1).to_le_bytes().iter().cycle().take(stride - 6).chain(&position));
            }
            let mark = |format: VertexFormat, bytes: &[u8], stride: usize, vertices: usize, mut boxes: Option<&mut Boxes>| {
                let (mut seen, mut behind, mut off) = ([0u32; VERTICES / 32], [0u32; VERTICES / 32], [0u32; VERTICES / 32]);
                let mut marks = Marks { seen: &mut seen, behind: &mut behind, off: &mut off };
                // (Words 4 to 7 in no triangle.)
                let strip = crate::command::primitive::TRIANGLE_STRIP as u16;
                let runs = [strip, 120, 0, strip, vertices as u16 - 270, 270];
                let mut source = Bytes(bytes.to_vec(), stride, 0);
                assert_eq!(find(&runs, true, (0, vertices as u32), &mut marks, &reached, format, &mut source, boxes.as_deref_mut()), Some(true));
                (behind, off, source.2)
            };
            // (The last draw ends inside a 32: what lies behind it is no part of it.)
            for vertices in [VERTICES, VERTICES - 5] {
                let plain = mark(POSITIONS, &all, 6, vertices, None);
                assert_eq!(mark(format, &whole, stride, vertices, None), plain);
                // With boxes: filled in by the first search, for the next one only
                // the straddling 32s are read; the marks stay the same.
                let mut of = [Box32::UNKNOWN; VERTICES / 32];
                let mut boxes = Boxes { of: &mut of, filled: false };
                assert_eq!(mark(format, &whole, stride, vertices, Some(&mut boxes)), plain);
                assert!(core::mem::take(&mut boxes.filled) && boxes.of.iter().enumerate().all(|(word, known)| known.is_known() != (4..8).contains(&word)));
                let again = mark(format, &whole, stride, vertices, Some(&mut boxes));
                assert!((again.0, again.1) == (plain.0, plain.1) && !boxes.filled);
                assert!(again.2 > 2 && again.2 < plain.2 - 5, "{} of {} read", again.2, plain.2);
            }
            let (behind, off, _) = mark(format, &whole, stride, VERTICES, None);
            let groups = |marks: &[u32], want: fn(u32) -> bool| marks.iter().filter(|&&word| want(word)).count();
            let (whole, parts) = (groups(&behind, |word| word == u32::MAX), groups(&behind, |word| word != 0 && word != u32::MAX));
            let clear = (8..VERTICES / 32).filter(|&word| behind[word] | off[word] == 0).count();
            assert!(whole > 0 && parts > 0 && clear > 0, "every kind: {whole} {parts} {clear}");
        }
    }

    /// A box's answer is each of its vertices' own, by the sums made of them.
    #[test]
    fn a_box_on_one_side_says_what_its_vertices_say() {
        let mut seed = 3u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as i16
        };
        let (mut clear, mut all, mut mixed) = (0, 0, 0);
        for round in 0..20_000 {
            let small = [1, 16, 256, 4096][round % 4];
            let middle = [next(), next(), next()];
            let positions: Vec<[f32; 3]> = (0..32).map(|_| middle.map(|middle| middle.saturating_add(next() / small) as f32)).collect();
            let mut plane = |constant: f32| [next() as f32 * 1.1e-7, next() as f32 * 0.7e-6, next() as f32 * 1.3e-7, next() as f32 * constant];
            let reached = Reached {
                near: (round % 5 != 0).then(|| plane(1.0e-6)),
                edges: [0; 4].map(|_| plane(3.0e-6)),
                edge_count: round % 3,
            };
            let past = |row: &[f32; 4]| positions.iter().filter(|[x, y, z]| row[0] * x + row[1] * y + row[2] * z + row[3] < 0.0).count();
            let behind = reached.near.as_ref().map_or(0, past);
            let off: usize = reached.edges[..reached.edge_count].iter().map(past).sum();
            let around = positions.iter().fold(Box32::UNKNOWN, |all, position| all.with(position.map(|value| value as i16)));
            let (none_past, all_behind) = Sides::new(&reached).of_box(&around);
            assert!(!(none_past && all_behind));
            if none_past {
                assert_eq!((behind, off), (0, 0), "round {round}");
                clear += 1;
            } else if all_behind {
                assert_eq!(behind, 32, "round {round}");
                all += 1;
            } else {
                mixed += 1;
            }
        }
        assert!(clear > 2000 && all > 2000 && mixed > 2000, "{clear} {all} {mixed}");
    }

    /// A strip's triangles judged 30 at a time are those of its vertices
    /// judged one triangle at a time, in order, for any marks and place.
    #[test]
    fn a_strip_s_stretches_are_its_triangles() {
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        for round in 0..4000 {
            let (mut behind, mut off) = ([0u32; 6], [0u32; 6]);
            // Marks in stretches, as geometry has them, or all over the place.
            let (mut b, mut o) = (false, false);
            for vertex in 0..192 {
                let rare = [2, 5, 20, 60][round % 4];
                b ^= next() % rare == 0;
                o ^= next() % rare == 0;
                behind[vertex / 32] |= (b as u32) << (vertex % 32);
                off[vertex / 32] |= ((o && !b) as u32) << (vertex % 32);
            }
            let (first, at, count) = (next() % 50, next() % 60, next() % 130);
            let run = [TRIANGLE_STRIP as u16, count as u16, (first + at) as u16];
            let marks = Marks { seen: &mut [], behind: &mut behind, off: &mut off };
            let (mut kept, mut cut, mut gone) = (Vec::new(), Vec::new(), 0);
            split(&Draw { flags: draw_flags::INDEX_RUNS, ..Default::default() }, &run, first, &marks, &mut |part| match part {
                Part::Run(run) => kept.extend(run_indices(run)),
                Part::Whole(triangle) => kept.extend(triangle),
                Part::Cut(triangle) => cut.extend(triangle),
                Part::Gone(triangles) => gone += triangles,
            });
            let (mut kept_once, mut cut_once, mut gone_once) = (Vec::new(), Vec::new(), 0);
            for triangle in run_indices(&run).collect::<Vec<_>>().chunks_exact(3) {
                let count = |marks: &[u32]| triangle.iter().filter(|&&vertex| Marks::marked(marks, vertex as u32 - first)).count();
                match (count(marks.off), count(marks.behind)) {
                    (0, 0) => kept_once.extend(triangle),
                    (0, 1 | 2) => cut_once.extend(triangle),
                    _ => gone_once += 1,
                }
            }
            assert_eq!((kept, cut, gone), (kept_once, cut_once, gone_once), "round {round}");
        }
    }

    /// The kept triangles as one strip are those of the list, in order and
    /// winding; the count is right without room.
    #[test]
    fn kept_strips_are_the_kept_triangles() {
        use crate::frame::strip_list;
        let mut seed = 5u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        for round in 0..2000 {
            let (mut behind, mut off) = ([0u32; 6], [0u32; 6]);
            let rare = [3, 10, 40, 1000][round % 4];
            for vertex in 0..192 {
                behind[vertex / 32] |= ((next() % rare == 0) as u32) << (vertex % 32);
                off[vertex / 32] |= ((next() % rare == 0) as u32) << (vertex % 32);
            }
            let strip = TRIANGLE_STRIP as u16;
            let runs = [strip, (next() % 100) as u16, 1, strip, (next() % 70) as u16, 101, strip, 3, 180];
            let marks = Marks { seen: &mut [], behind: &mut behind, off: &mut off };
            let draw = Draw { flags: draw_flags::INDEX_RUNS, ..Default::default() };
            let mut list = Vec::new();
            split(&draw, &runs, 0, &marks, &mut |part| match part {
                Part::Run(run) => list.extend(run_indices(run)),
                Part::Whole(triangle) => list.extend(triangle),
                _ => (),
            });
            let strip_of = |out: &mut [u16]| {
                let mut strip = KeptStrip::new(out);
                split(&draw, &runs, 0, &marks, &mut |part| match part {
                    Part::Run(run) => strip.run(run[2], run[1]),
                    Part::Whole(triangle) => strip.triangle(triangle),
                    _ => (),
                });
                strip.length
            };
            let length = strip_of(&mut []);
            let mut out = vec![0xFFFF; length + 4];
            assert_eq!(strip_of(&mut out), length);
            assert_eq!(out[length..], [0xFFFF; 4]);
            assert_eq!(strip_list(&out[..length]).collect::<Vec<_>>(), list, "round {round}");
            if rare == 1000 && list.len() > 400 {
                assert!(length < list.len() / 2, "{length} of {}", list.len());
            }
        }
    }

    #[test]
    fn a_range_with_the_offset_taken_off_holds_what_the_ge_takes() {
        // PSP pixels 0 .. 479 at GE positions 1808 .. 2287.
        let range = ScreenRange::new((1808.0, 1912.0));
        for (x, y) in [(0.0, 0.0), (479.9, 271.9), (-1808.0, 0.0), (-1808.1, 0.0), (2287.9, 5.0), (2288.0, 5.0), (3.0, -1912.5), (3.0, 2183.9), (3.0, 2184.0), (f32::NAN, 1.0), (1.0, f32::NAN), (f32::INFINITY, 1.0)] {
            let inside = in_ge_range(x + 1808.0, y + 1912.0);
            assert_eq!(range.holds(x, y), inside, "{x}, {y}");
            let mut marks = RangeMarks::new(&range);
            marks.note(1.0, 2.0);
            assert!(marks.all_inside());
            marks.note(x, y);
            marks.note(3.0, 4.0);
            assert_eq!(marks.all_inside(), inside, "{x}, {y}");
        }
    }

    #[test]
    fn cut_triangles_are_taken_out_of_a_draw() {
        // From vertex 40 on: off the range to the left, in front, then past
        // the camera; a strip wholly in front; one wholly past it.
        let unit = |x: f32, z: f32| [(x * 32767.0) as i16, 0, (z * 32767.0) as i16];
        let mut positions = [unit(0.0, -1.0); 64];
        positions[40] = unit(-1.0, -1.0);
        positions[44..46].fill(unit(0.0, 1.0));
        positions[50..54].fill(unit(0.0, 1.0));
        let mut transform = object(-1.5);
        transform.world[0][0] = 60.0;
        let Reach::Some(reached) = reach(POSITIONS, &planes(&transform, &camera())) else { panic!("reaches") };
        let runs = [TRIANGLE_STRIP as u16, 6, 40, TRIANGLE_STRIP as u16, 4, 46, TRIANGLE_STRIP as u16, 4, 50];
        let (mut seen, mut behind, mut off) = ([0u32; 1], [0u32; 1], [0u32; 1]);
        let mut marks = Marks { seen: &mut seen, behind: &mut behind, off: &mut off };
        let mut rows = Rows::new(&positions, 1);
        assert_eq!(find(&runs, true, (40, 54), &mut marks, &reached, POSITIONS, &mut rows, None), Some(true));
        assert_eq!((marks.behind[0], marks.off[0], rows.read), (0b11_1100_0011_0000, 0b1, 1));
        let expected = [Part::Gone(1), Part::Whole([42, 41, 43]), Part::Cut([42, 43, 44]), Part::Cut([44, 43, 45]), Part::Run(&runs[3..6]), Part::Gone(2)];
        let draw = Draw { flags: draw_flags::INDEX_RUNS, ..Default::default() };
        let mut k = 0;
        split(&draw, &runs, 40, &marks, &mut |part| {
            assert_eq!(part, expected[k]);
            k += 1;
        });
        assert_eq!(k, expected.len());
        // The same from a plain list.
        let list = [40, 41, 42, 42, 43, 44, 46, 47, 48];
        let expected = [Part::Gone(1), Part::Cut([42, 43, 44]), Part::Whole([46, 47, 48])];
        let mut k = 0;
        split(&Draw::default(), &list, 40, &marks, &mut |part| {
            assert_eq!(part, expected[k]);
            k += 1;
        });
        assert_eq!(k, expected.len());
        // A vertex outside the span, or unreadable: nothing is known.
        let mut none = |stored: &[u16], end: u32| {
            let mut marks = Marks { seen: &mut [0; 2], behind: &mut [0; 2], off: &mut [0; 2] };
            find(stored, false, (40, end), &mut marks, &reached, POSITIONS, &mut Rows::new(&positions, 1), None)
        };
        assert_eq!(none(&[39], 54), None);
        assert_eq!(none(&[54], 54), None);
        assert_eq!(none(&[70], 80), None);
        assert_eq!(none(&[41], 54), Some(false));
    }

    #[test]
    fn far_objects_are_known_by_number_and_position_size_for_one_frame() {
        let mut far = FarObjects::NONE;
        far.of_frame(7);
        far.note(3, 2);
        assert!(far.is_far(3, 2) && !far.is_far(3, 1) && !far.is_far(2, 2) && !far.is_far(4, 2));
        // No object, and one past the table: never known.
        for transform in [0, MAX_RAW_TRANSFORMS as u32 + 1] {
            far.note(transform, 2);
            assert!(!far.is_far(transform, 2));
        }
        far.of_frame(7);
        assert!(far.is_far(3, 2));
        far.of_frame(8);
        assert!(!far.is_far(3, 2));
        // A frame still being recorded has no number yet (0): the next one
        // that is drawn early has none either, so nothing is kept for it.
        far.of_frame(0);
        far.note(3, 2);
        far.of_frame(0);
        assert!(!far.is_far(3, 2));
        // Formats `reach` can't judge have no number.
        assert_eq!([0x112, 0x92, 0x192, 0x80_0112].map(|format| ranged_positions(VertexFormat(format))), [2, 1, 0, 0]);
    }
}
