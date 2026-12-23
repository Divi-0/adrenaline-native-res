//! A sky whose depth never decides anything: drawn without depth test,
//! depth write and PSP depth output.
//!
//! In the PSP-depth program set (`game_quirks::PSP_DEPTH_GAMES`) every
//! depth-tested draw's fragment program works out the PSP's whole-unit depth
//! and writes it: a program phase of its own on every fragment, and the GPU
//! can't drop hidden fragments before it shaded them. God of War starts the
//! screen with its sky (an opaque dome in two draws, a blended cloud layer
//! that only tests) and then overwrites the depth of the whole screen. So the
//! sky's depths are read by the sky's own tests only, and if every one of
//! those passes, the sky looks the same without any depth (`find`):
//!
//! 1. The *run*: the first draws on the shown framebuffer, opaque depth
//!    writers and then draws that only test, all "less or equal", up to a draw
//!    that writes every depth of the screen "always" (`run_of`). (Alpha or
//!    stencil tests of theirs come out as before: a dropped fragment only
//!    leaves the depth farther.)
//! 2. Everything of it passes over the scene's starting depth (65535), and
//!    the writers never cover a pixel twice (`disjoint`).
//! 3. The testers lie in front of the writers at every pixel.
//!
//! 2 and 3 for every view at once: a sky's camera sits at the origin of its
//! model space (view and world without translation, bit by bit), whatever way
//! it looks. Seen from there, a triangle of plane n x p = h lies along the
//! unit direction d at the distance h / (n x d): never nearer than h, never
//! farther than its farthest corner. So a tester whose corners are nearer
//! than every writer's plane is in front of all of them, in every direction,
//! and the inverse view depths of the two differ by at least the difference
//! of 1 / distance: the PSP's depth is linear in that (`View::accepts`). God
//! of War's clouds reach out to 4.675, its dome's planes start at 4.702:
//! at least 31 depth units apart, rounding and pixel offsets taken off.
//!
//! So the triangles are looked at once (`prove`, some ms), and each frame only
//! compares the mesh with the proven one (`Memo`: a hash of its corner lists
//! and positions) and the camera with the proof's limits.
//!
//! What the numbers allow for: the GE's corners lie on 1/16 pixels and carry
//! whole depths, the PSP depth is taken at the PSP pixel's centre, up to 0.36
//! pixels from ours and so perhaps outside the triangle (`REACH`, `SNAP`,
//! `APART`, `MARGIN`; triangles thinner than `THIN` are refused).

use crate::frame::{draw_flags, test_flags, Draw, Frame, FrameVertex, RawCamera};
use crate::lighting::inverse_sqrt;
use crate::texture::prefetch_line;
use crate::vertex::VertexFormat;

/// Draws in the run, at most (God of War's three, some in two parts).
pub const MAX_RUN: usize = 6;
/// Writing triangles and their different corners, at most (`prove` keeps
/// them on the stack: ~23 KiB).
const MAX_WRITERS: usize = 640;
const MAX_POINTS: usize = 360;
/// Frames in a row a mesh must have been the same before it is looked at.
const STEADY: u32 = 4;

/// The largest PSP pixel (radians) the proof holds for: God of War's is
/// 0.00425.
const PIXEL: f32 = 0.0045;
/// How far from a triangle its depth may be taken (0.36 pixels to the PSP
/// pixel's centre and the corners' move).
const REACH: f32 = 0.75 * PIXEL;
/// How far a corner moves on the screen (1/16 pixel grid, sample line,
/// the GE's 24-bit floats).
const SNAP: f32 = 0.125 * PIXEL;
/// How far apart two writers' corners must be to never cover a pixel both.
const APART: f32 = 0.3 * PIXEL;
/// The smallest height of a triangle (radians; ~7 pixels).
const THIN: f32 = 0.03;
/// Depth units between two depths whose order is relied on (each is within
/// ~4 units of its plane: the GE's rounding, whole numbers).
pub const MARGIN: f32 = 16.0;
/// How far ahead the vertices are fetched into the cache.
const AHEAD: usize = 512;

/// What `find` decided: draws `first..end` need no depth (`Run::frees`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub first: u32,
    pub end: u32,
}

impl Run {
    pub fn frees(&self, draw_index: usize) -> bool {
        (self.first as usize..self.end as usize).contains(&draw_index)
    }
}

/// What the triangles are known for, whatever the camera's direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facts {
    /// The testers' smallest inverse distance less the writers' largest.
    pub gap: f32,
    /// The smallest inverse distance of all.
    pub deepest: f32,
    /// The testers' and the writers' nearest corner's distance.
    pub nearest: [f32; 2],
    /// The cosine of their longest side as seen from the camera.
    pub side: [f32; 2],
}

/// The mesh of the last frames and what was found of it.
#[derive(Default)]
pub struct Memo {
    key: [u32; 4],
    /// Frames in a row it was this mesh.
    seen: u32,
    looked: bool,
    facts: Option<Facts>,
    /// How often `prove` ran.
    pub proofs: u32,
}

impl Memo {
    pub const fn new() -> Memo {
        Memo { key: [0; 4], seen: 0, looked: false, facts: None, proofs: 0 }
    }

    /// What was found of the last frame's mesh.
    pub fn facts(&self) -> Option<Facts> {
        self.facts
    }
}

type Point = [f32; 3];

fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn minus(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn times(a: Point, k: f32) -> Point {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn sqrt(x: f32) -> f32 {
    if x > 0.0 { x * inverse_sqrt(x) } else { 0.0 }
}

fn same(a: Point, b: Point) -> bool {
    a.map(f32::to_bits) == b.map(f32::to_bits)
}

fn writes_depth(draw: &Draw) -> bool {
    draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0
}

/// The run (module comment, 1); its first draw and the draw that overwrites
/// every depth.
#[cfg_attr(target_arch = "arm", optimize(size))]
pub fn run_of(frame: &Frame) -> Option<Run> {
    let draws = frame.draws();
    let first = draws.iter().position(|draw| draw.framebuffer == frame.shown_framebuffer)?;
    // (Off-screen draws may leave their depths to the screen's scene.)
    if draws[..first].iter().any(|draw| draw.tests & test_flags::DEPTH_TEST != 0 && writes_depth(draw)) {
        return None;
    }
    let mut only_test = false;
    for (index, draw) in draws.iter().enumerate().skip(first).take(MAX_RUN + 1) {
        let function = (draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 7;
        if draw.framebuffer != frame.shown_framebuffer || draw.tests & test_flags::DEPTH_TEST == 0 {
            return None;
        }
        if function == 1 {
            let run = Run { first: first as u32, end: index as u32 };
            return (index > first && overwrites_every_depth(frame, draw)).then_some(run);
        }
        const RAW: u32 = draw_flags::RAW_VERTICES | draw_flags::INDEX_RUNS;
        const NOT: u32 = draw_flags::RAW_PSP_RAM | draw_flags::RAW_SPRITES;
        let layout = VertexFormat(draw.vertex_format);
        if function != 5 || draw.flags & (RAW | NOT) != RAW || draw.bones != 0 || layout.weight_count() != 1 || layout.has_weights() || layout.morph_count() != 1 {
            return None;
        }
        // Writers first: a tester drawn before one would not lie behind it.
        if writes_depth(draw) && only_test {
            return None;
        }
        only_test |= !writes_depth(draw);
    }
    None
}

/// True if `draw` ("always") writes every depth of the screen: God of War's
/// clear is 270 rectangles of 16 x 32 pixels.
fn overwrites_every_depth(frame: &Frame, draw: &Draw) -> bool {
    writes_depth(draw)
        && draw.tests & (test_flags::ALPHA_TEST | test_flags::COLOR_TEST | test_flags::STENCIL_TEST) == 0
        && draw.flags & (draw_flags::CULL | draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES) == 0
        && draw.transform == 0
        && (draw.scissor_left, draw.scissor_top) == (0, 0)
        && draw.scissor_right >= 479
        && draw.scissor_bottom >= 271
        && frame.stored_list(draw).zip(frame.vertices().get(draw.first_vertex as usize..)).is_some_and(|(list, vertices)| rectangles_cover(list, vertices))
}

/// True if the triangles `list` counts in `vertices`, two at a time as
/// rectangles split along a diagonal, cover the screen's 30 x 17 cells of 16
/// pixels, each cell inside one rectangle.
#[cfg_attr(target_arch = "arm", optimize(size))]
fn rectangles_cover(list: &[u16], vertices: &[FrameVertex]) -> bool {
    const ALL: u32 = (1 << 30) - 1;
    let mut rows = [0u32; 17];
    for numbers in list.chunks(6) {
        // (The next rectangles' corners.)
        if let Some(corner) = numbers.first().and_then(|&number| vertices.get(number as usize)) {
            let ahead = (corner as *const FrameVertex as *const u8).wrapping_add(AHEAD);
            (0..4).for_each(|line| prefetch_line(ahead.wrapping_add(32 * line)));
        }
        let mut six = [[0.0f32; 2]; 6];
        let (mut low, mut high) = ([f32::MAX; 2], [f32::MIN; 2]);
        for (k, place) in six.iter_mut().enumerate() {
            let Some(corner) = numbers.get(k).and_then(|&number| vertices.get(number as usize)) else { return false };
            *place = [corner.x, corner.y];
            for axis in 0..2 {
                low[axis] = low[axis].min(place[axis]);
                high[axis] = high[axis].max(place[axis]);
            }
        }
        // Each triangle on three of the four corners, the two without
        // opposite ones.
        let used = |triangle: &[[f32; 2]]| {
            triangle.iter().try_fold(0u8, |used, [x, y]| {
                let on = (*x == low[0] || *x == high[0]) && (*y == low[1] || *y == high[1]);
                on.then_some(used | 1 << ((*x == high[0]) as u8 | ((*y == high[1]) as u8) << 1))
            })
        };
        let (Some(a), Some(b)) = (used(&six[..3]), used(&six[3..])) else { return false };
        if a.count_ones() != 3 || b.count_ones() != 3 || !matches!(!(a & b) & 0xF, 0b1001 | 0b0110) {
            return false;
        }
        // The cells inside (a cast cuts to zero and saturates).
        let cell = |from: f32, to: f32, most: u32| {
            let start = (from.max(0.0) as u32).div_ceil(16) + (from > 0.0 && from as u32 as f32 != from) as u32;
            (start.min(most), (to.max(0.0) as u32 / 16).min(most))
        };
        let ((x0, x1), (y0, y1)) = (cell(low[0], high[0], 30), cell(low[1], high[1], 17));
        if x0 < x1 {
            let columns = (1u32 << x1) - (1u32 << x0);
            rows[(y0 as usize).min(y1 as usize)..y1 as usize].iter_mut().for_each(|row| *row |= columns);
        }
    }
    rows.iter().all(|&row| row == ALL)
}

/// The limits a frame's camera must keep for `Facts` to say something.
struct View {
    /// Projection: depth = `far` + `near` / view distance, in units.
    far: f32,
    near: f32,
    /// The same before the viewport (-1..1).
    clip: [f32; 2],
    /// The cosine and sine of the screen's corners from the middle.
    corner: [f32; 2],
}

impl View {
    /// None if the camera isn't at the origin or not a plain perspective.
    #[cfg_attr(target_arch = "arm", optimize(size))]
    fn of(world: &[[f32; 4]; 3], camera: &RawCamera) -> Option<View> {
        const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let (view, p) = (&camera.view, &camera.projection);
        if *world != IDENTITY || view.iter().any(|row| row[3] != 0.0) {
            return None;
        }
        // The view only turns (or mirrors).
        let row = |i: usize| [view[i][0], view[i][1], view[i][2]];
        let turns = (0..3).all(|i| (0..=i).all(|j| (dot(row(i), row(j)) - (i == j) as u32 as f32).abs() < 1e-3));
        let plain = [p[0][1], p[0][2], p[0][3], p[1][0], p[1][2], p[1][3], p[2][0], p[2][1], p[3][0], p[3][1], p[3][3]].iter().all(|&zero| zero == 0.0);
        if !turns || !plain || p[3][2] != -1.0 {
            return None;
        }
        // Pixels per unit of slope from the middle of the view.
        let scale = [(camera.viewport[2] * p[0][0]).abs(), (camera.viewport[3] * p[1][1]).abs()];
        if !(scale[0] * PIXEL >= 1.0 && scale[1] * PIXEL >= 1.0) {
            return None;
        }
        let slope = |centre: f32, size: f32, scale: f32| (centre.abs().max((size - centre).abs()) + 2.0) / scale;
        let (x, y) = (slope(camera.viewport[0], 480.0, scale[0]), slope(camera.viewport[1], 272.0, scale[1]));
        let slope2 = x * x + y * y;
        let cosine = inverse_sqrt(1.0 + slope2);
        let [centre, depth, ..] = camera.depth;
        let view = View {
            far: 65535.0 * (centre - depth * p[2][2]),
            near: 65535.0 * depth * p[2][3],
            clip: [-p[2][2], p[2][3]],
            corner: [cosine, sqrt(slope2) * cosine],
        };
        (view.near < 0.0 && view.clip[1] < 0.0 && slope2.is_finite()).then_some(view)
    }

    /// True if every depth test of a run with these `facts` passes.
    #[cfg_attr(target_arch = "arm", optimize(size))]
    fn accepts(&self, facts: &Facts) -> bool {
        // A triangle seen at some pixel has its corners at most a side away:
        // all in front of the near plane, their depths not cut off at 0.
        let in_front = facts.nearest.iter().zip(facts.side).all(|(&nearest, side)| {
            let z = nearest * (self.corner[0] * side - self.corner[1] * sqrt(1.0 - side * side));
            z > 0.0 && self.far + self.near / z >= MARGIN && self.clip[0] + self.clip[1] / z >= -0.99
        });
        // Nothing reaches the starting depth or the far plane.
        // (0.99: the view's rows are of length 1 give or take 0.1 %.)
        in_front
            && self.far + self.near * 0.99 * facts.deepest <= 65535.0 - MARGIN
            && self.clip[0] + self.clip[1] * 0.99 * facts.deepest <= 0.999
            && -self.near * 0.99 * facts.gap >= MARGIN
    }
}

/// The run of `frame` that needs no depth, if there is one (module comment).
/// `bytes`: a raw draw's vertices from its vertex 0 on, to be read as cached
/// memory.
pub fn find<'a>(frame: &'a Frame, bytes: &dyn Fn(&Draw) -> Option<&'a [u8]>, memo: &mut Memo) -> Run {
    try_find(frame, bytes, memo).unwrap_or_default()
}

#[inline(never)]
#[cfg_attr(target_arch = "arm", optimize(size))]
fn try_find<'a>(frame: &'a Frame, bytes: &dyn Fn(&Draw) -> Option<&'a [u8]>, memo: &mut Memo) -> Option<Run> {
    let run = run_of(frame)?;
    let draws = &frame.draws()[run.first as usize..run.end as usize];
    let (object, camera) = frame.raw_transform_of(&draws[0])?;
    // (Its lights, fog and texture coordinates may differ.)
    let same_place = |draw: &Draw| {
        frame.raw_transform_of(draw).is_some_and(|(other, eye)| {
            let place = |camera: &RawCamera| (camera.view, camera.projection, camera.viewport, camera.depth);
            other.world == object.world && (other.camera == object.camera || place(eye) == place(camera))
        })
    };
    let view = View::of(&object.world, camera)?;
    if !draws[1..].iter().all(same_place) {
        return None;
    }
    let mut meshes = [None; MAX_RUN];
    for (mesh, draw) in meshes.iter_mut().zip(draws) {
        *mesh = Some(Mesh::of(frame, draw, bytes(draw)?)?);
    }
    let meshes = meshes.iter().flatten();
    let key = key_of(meshes.clone())?;
    if key != memo.key {
        *memo = Memo { key, proofs: memo.proofs, ..Memo::new() };
    }
    memo.seen = memo.seen.saturating_add(1);
    if !memo.looked {
        if memo.seen < STEADY {
            return None;
        }
        memo.looked = true;
        memo.proofs += 1;
        memo.facts = prove(&|see| meshes.clone().all(|mesh| mesh.triangles(see)));
    }
    memo.facts.filter(|facts| view.accepts(facts)).map(|_| run)
}

/// A draw's triangles: index runs over positions of three floats.
#[derive(Clone, Copy)]
struct Mesh<'a> {
    runs: &'a [u16],
    bytes: &'a [u8],
    stride: usize,
    position: usize,
    writes: bool,
}

impl<'a> Mesh<'a> {
    fn of(frame: &'a Frame, draw: &Draw, bytes: &'a [u8]) -> Option<Mesh<'a>> {
        let format = VertexFormat(draw.vertex_format);
        let layout = format.layout();
        let runs = frame.stored_indices(draw)?;
        // (Position format 3: floats.)
        let fits = (draw.vertex_format >> 7) & 3 == 3 && !runs.is_empty() && runs.len() % 3 == 0;
        fits.then_some(Mesh { runs, bytes, stride: layout.size as usize, position: layout.position_offset as usize, writes: writes_depth(draw) })
    }

    fn point(&self, index: u16) -> Option<Point> {
        let at = index as usize * self.stride + self.position;
        let bytes = self.bytes.get(at..at + 12)?;
        let word = |i: usize| f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        Some([word(0), word(4), word(8)])
    }

    /// Every triangle to `see`, until that says no.
    fn triangles(&self, see: &mut dyn FnMut(bool, [Point; 3]) -> bool) -> bool {
        self.runs.chunks_exact(3).all(|run| {
            let mut corners = crate::frame::run_indices(run);
            while let Some(a) = corners.next() {
                let (Some(b), Some(c)) = (corners.next(), corners.next()) else { return false };
                let (Some(a), Some(b), Some(c)) = (self.point(a), self.point(b), self.point(c)) else { return false };
                if !see(self.writes, [a, b, c]) {
                    return false;
                }
            }
            true
        })
    }
}

/// A hash of the meshes' triangles: each index run's kind and length and its
/// vertices' positions in order. Neither where the vertices lie nor which
/// runs share a draw: the recorder's arena puts them elsewhere every frame
/// and ends a draw where its window ends (God of War's clouds are one draw
/// or two). None if a run lies outside its vertices.
fn key_of<'m, 'a: 'm>(meshes: impl Iterator<Item = &'m Mesh<'a>>) -> Option<[u32; 4]> {
    const PRIME: u32 = 0x0100_0193;
    let mut positions = [0x811C_9DC5u32, 0x9E37_79B9, 0x85EB_CA6B];
    let mut shape = 0xC2B2_AE35u32;
    let mix = |hash: u32, word: u32| (hash.rotate_left(5) ^ word).wrapping_mul(PRIME);
    for mesh in meshes {
        for run in mesh.runs.chunks_exact(3) {
            let (count, start) = (run[1] as usize, run[2] as usize);
            shape = mix(shape, run[0] as u32 | (mesh.writes as u32) << 15 | (run[1] as u32) << 16);
            let bytes = mesh.bytes.get(start * mesh.stride..(start + count) * mesh.stride)?;
            for vertex in bytes.chunks_exact(mesh.stride) {
                // (Fresh from the arena: every line a cache miss otherwise.)
                prefetch_line(vertex.as_ptr().wrapping_add(AHEAD));
                let Some(place) = vertex.get(mesh.position..mesh.position + 12) else { return None };
                for (hash, word) in positions.iter_mut().zip(place.chunks_exact(4)) {
                    *hash = mix(*hash, u32::from_le_bytes([word[0], word[1], word[2], word[3]]));
                }
            }
        }
    }
    Some([positions[0], positions[1], positions[2], shape])
}

/// The writers' triangles as `disjoint` compares them.
struct Writers {
    /// Different corners: the point, and its direction from the camera.
    points: [Point; MAX_POINTS],
    directions: [Point; MAX_POINTS],
    point_count: usize,
    corners: [[u16; 3]; MAX_WRITERS],
    count: usize,
}

impl Writers {
    /// The number of `point`: known by its bits.
    fn point(&mut self, point: Point, direction: Point) -> Option<u16> {
        let known = self.points[..self.point_count].iter().rposition(|&other| same(other, point));
        if let Some(known) = known {
            return Some(known as u16);
        }
        let place = self.point_count;
        *self.points.get_mut(place)? = point;
        self.directions[place] = direction;
        self.point_count += 1;
        Some(place as u16)
    }

    #[cfg_attr(target_arch = "arm", optimize(size))]
    fn add(&mut self, points: [Point; 3], directions: [Point; 3]) -> bool {
        let mut corners = [0u16; 3];
        for ((corner, point), direction) in corners.iter_mut().zip(points).zip(directions) {
            let Some(number) = self.point(point, direction) else { return false };
            *corner = number;
        }
        let Some(place) = self.corners.get_mut(self.count) else { return false };
        *place = corners;
        self.count += 1;
        true
    }

    /// A direction in the triangle's middle, and the squared chord from it
    /// to its farthest corner.
    fn cone(&self, corners: [u16; 3]) -> (Point, f32) {
        let [a, b, c] = corners.map(|corner| self.directions[corner as usize]);
        let sum = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
        let middle = times(sum, inverse_sqrt(dot(sum, sum)));
        let chord2 = |point: Point| dot(minus(point, middle), minus(point, middle));
        (middle, chord2(a).max(chord2(b)).max(chord2(c)))
    }

    /// True if a plane through the camera parts `a` (on it or on one side)
    /// from `b` (on the other, `APART` from it but for corners they share):
    /// a side of `a`, or through a shared corner across `a`.
    #[cfg_attr(target_arch = "arm", optimize(size))]
    fn parted(&self, a: [u16; 3], b: [u16; 3]) -> bool {
        let at = |corner: u16| self.directions[corner as usize];
        (0..3).any(|k| {
            let (i, j, third) = (a[(k + 1) % 3], a[(k + 2) % 3], a[k]);
            let normal = cross(at(i), at(j));
            let limit = APART * sqrt(dot(normal, normal));
            let sign = if dot(normal, at(third)) < 0.0 { -1.0 } else { 1.0 };
            if b.iter().all(|&v| v == i || v == j || sign * dot(normal, at(v)) <= -limit) {
                return true;
            }
            if !b.contains(&third) {
                return false;
            }
            let normal = cross(at(third), minus(at(i), at(j)));
            let limit = APART * sqrt(dot(normal, normal));
            let sign = if dot(normal, at(i)) < 0.0 { -1.0 } else { 1.0 };
            sign * dot(normal, at(i)) >= limit
                && sign * dot(normal, at(j)) >= limit
                && b.iter().all(|&v| v == third || sign * dot(normal, at(v)) <= -limit)
        })
    }

    /// True if no two of the triangles can cover a pixel both.
    #[cfg_attr(target_arch = "arm", optimize(size))]
    fn disjoint(&self) -> bool {
        let triangles = &self.corners[..self.count];
        let mut cones = [([0.0f32; 3], 0.0f32); MAX_WRITERS];
        for (cone, &triangle) in cones.iter_mut().zip(triangles) {
            let (middle, chord2) = self.cone(triangle);
            *cone = (middle, sqrt(chord2) + APART);
        }
        (1..triangles.len()).all(|i| {
            let (middle, chord) = cones[i];
            (0..i).all(|j| {
                let apart = minus(cones[j].0, middle);
                let both = chord + cones[j].1;
                dot(apart, apart) > both * both || self.parted(triangles[i], triangles[j]) || self.parted(triangles[j], triangles[i])
            })
        })
    }
}

/// What holds for the triangles `each` shows (writer or tester, corners)
/// from every direction of the camera; None if the writers may cover a pixel
/// twice, a triangle is too thin to say, or there are too many.
#[inline(never)]
#[cfg_attr(target_arch = "arm", optimize(size))]
#[allow(clippy::type_complexity)]
fn prove(each: &dyn Fn(&mut dyn FnMut(bool, [Point; 3]) -> bool) -> bool) -> Option<Facts> {
    let mut writers = Writers { points: [[0.0; 3]; MAX_POINTS], directions: [[0.0; 3]; MAX_POINTS], point_count: 0, corners: [[0; 3]; MAX_WRITERS], count: 0 };
    let mut facts = Facts { gap: 0.0, deepest: f32::MAX, nearest: [f32::MAX; 2], side: [1.0; 2] };
    // The writers' largest inverse distance, the testers' smallest.
    let (mut behind, mut before) = (0.0f32, f32::MAX);
    let all = each(&mut |writes, points| {
        let [a, b, c] = points;
        if same(a, b) || same(b, c) || same(a, c) {
            return true; // a strip's join: nothing of it is drawn
        }
        let lengths2 = points.map(|point| dot(point, point));
        // (NaN and infinite corners fail this.)
        if !lengths2.iter().all(|&length2| length2 > 1e-6 && length2 < 1e12) {
            return false;
        }
        let inverse = lengths2.map(inverse_sqrt);
        let directions = [times(a, inverse[0]), times(b, inverse[1]), times(c, inverse[2])];
        for k in 0..3 {
            let (one, other) = (directions[(k + 1) % 3], directions[(k + 2) % 3]);
            facts.side[writes as usize] = facts.side[writes as usize].min(dot(one, other));
            let normal = cross(one, other);
            let height = dot(normal, directions[k]);
            if !(height * height >= THIN * THIN * dot(normal, normal) && dot(normal, normal) > 0.0) {
                return false;
            }
        }
        let normal = cross(minus(b, a), minus(c, a));
        let distance = dot(normal, a);
        // 1 / distance of the plane, squared, and 1 / that of the farthest corner.
        let plane2 = dot(normal, normal) / (distance * distance);
        let far = inverse[0].min(inverse[1]).min(inverse[2]);
        let near = inverse[0].max(inverse[1]).max(inverse[2]);
        // How fast 1 / distance changes over the triangle, per radian.
        let lean = sqrt(plane2 - far * far);
        if !plane2.is_finite() {
            return false;
        }
        facts.nearest[writes as usize] = facts.nearest[writes as usize].min(1.0 / near);
        let deepest = far - (REACH + SNAP) * lean;
        facts.deepest = facts.deepest.min(deepest);
        if writes {
            behind = behind.max(sqrt(plane2) + SNAP * lean);
            writers.add(points, directions)
        } else {
            before = before.min(deepest);
            before > 0.0
        }
    });
    facts.gap = before.min(1e6) - behind;
    (all && facts.deepest > 0.0 && facts.deepest < f32::MAX && facts.gap > 0.0 && writers.disjoint()).then_some(facts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{new_boxed_frame, RawTransform};

    const SHOWN: u32 = 0x0408_c000;
    const WRITES: u32 = test_flags::DEPTH_TEST | 5 << test_flags::DEPTH_FUNCTION_SHIFT;
    const TESTS: u32 = WRITES | test_flags::DEPTH_WRITE_DISABLED;
    const CLEARS: u32 = test_flags::DEPTH_TEST | 1 << test_flags::DEPTH_FUNCTION_SHIFT;
    /// Position floats only (stride 12).
    const FORMAT: u32 = 3 << 7;
    const RAW: u32 = draw_flags::RAW_VERTICES | draw_flags::INDEX_RUNS;

    /// Bands of a sphere of `radius` around the camera, `turn` around the
    /// upright axis: a strip per band.
    fn bands(radius: f32, turn: f32, from: usize, to: usize) -> Vec<Vec<Point>> {
        let at = |band: usize, step: usize| {
            let (up, around) = ((band as f32 * 15.0 - 30.0).to_radians(), (step as f32 * 15.0 + turn).to_radians());
            // (The last point is the first, bit for bit.)
            let around = if step == 24 { turn.to_radians() } else { around };
            [radius * up.cos() * around.cos(), radius * up.sin(), radius * up.cos() * around.sin()]
        };
        (from..to).map(|band| (0..=24).flat_map(|step| [at(band, step), at(band + 1, step)]).collect()).collect()
    }

    /// A frame of `draws` (tests, strips), then a clear of `clear` rectangles' height.
    fn sky(draws: &[(u32, Vec<Vec<Point>>)], clear: f32) -> (Box<Frame>, Vec<u8>) {
        let mut frame = new_boxed_frame();
        frame.shown_framebuffer = SHOWN;
        let mut bytes = Vec::new();
        let (mut count, mut indices) = (0, 0);
        for (tests, strips) in draws {
            let first_index = indices;
            for strip in strips {
                for word in [crate::command::primitive::TRIANGLE_STRIP as u16, strip.len() as u16, (bytes.len() / 12) as u16] {
                    frame.indices[indices] = word;
                    indices += 1;
                }
                bytes.extend(strip.iter().flatten().flat_map(|value| value.to_le_bytes()));
            }
            frame.draws[count] = Draw {
                framebuffer: SHOWN,
                tests: *tests,
                flags: RAW,
                vertex_format: FORMAT,
                transform: 1,
                first_index: first_index as u32,
                index_count: (indices - first_index) as u32,
                scissor_right: 479,
                scissor_bottom: 271,
                ..Default::default()
            };
            count += 1;
        }
        let first_index = indices;
        for i in 0..30 {
            let (x0, x1) = (16.0 * i as f32, 16.0 * i as f32 + 16.0);
            for [x, y] in [[x0, 0.0], [x1, 0.0], [x0, clear], [x0, clear], [x1, 0.0], [x1, clear]] {
                frame.vertices[indices - first_index] = FrameVertex { x, y, ..Default::default() };
                frame.indices[indices] = (indices - first_index) as u16;
                indices += 1;
            }
        }
        frame.vertex_count = 180;
        frame.draws[count] = Draw {
            framebuffer: SHOWN,
            tests: CLEARS,
            first_index: first_index as u32,
            index_count: 180,
            vertex_count: 180,
            scissor_right: 479,
            scissor_bottom: 271,
            ..Default::default()
        };
        frame.draw_count = count as u32 + 1;
        frame.index_count = indices as u32;
        frame.raw_transforms[0] = RawTransform { world: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], ..Default::default() };
        frame.raw_transform_count = 1;
        frame.raw_cameras[0] = camera(0.3);
        frame.raw_camera_count = 1;
        (frame, bytes)
    }

    /// God of War's projection, turned by `angle` around the upright axis.
    fn camera(angle: f32) -> RawCamera {
        let (sine, cosine) = angle.sin_cos();
        RawCamera {
            view: [[cosine, 0.0, sine, 0.0], [0.0, 1.0, 0.0, 0.0], [-sine, 0.0, cosine, 0.0]],
            projection: [[0.9815, 0.0, 0.0, 0.0], [0.0, 1.732, 0.0, 0.0], [0.0, 0.0, -1.001_983_6, -1.000_976_6], [0.0, 0.0, -1.0, 0.0]],
            viewport: [240.0, 136.0, 240.0, -136.0],
            depth: [0.500_007_6, 0.500_007_6, 0.0, 0.0],
            ..Default::default()
        }
    }

    /// What `find` says once the mesh is steady.
    fn found(frame: &Frame, bytes: &[u8]) -> Run {
        let mut memo = Memo::new();
        // Safe: the test's own bytes outlive the call.
        let bytes: &[u8] = unsafe { core::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
        (0..STEADY).map(|_| find(frame, &|_| Some(bytes), &mut memo)).last().unwrap()
    }

    fn dome() -> (u32, Vec<Vec<Point>>) {
        (WRITES, bands(5.0, 0.0, 0, 6))
    }

    const FREE: Run = Run { first: 0, end: 2 };

    #[test]
    fn a_layer_inside_a_dome_needs_no_depth() {
        let (mut frame, bytes) = sky(&[dome(), (TESTS, bands(4.6, 7.0, 0, 5))], 272.0);
        assert_eq!(found(&frame, &bytes), FREE);
        // The layer's texture moves: a camera entry of its own.
        frame.raw_transforms[1] = RawTransform { camera: 1, ..frame.raw_transforms[0] };
        frame.raw_cameras[1] = RawCamera { texture: [2.0, 10.0, 0.0, -0.9], ..frame.raw_cameras[0] };
        (frame.raw_transform_count, frame.raw_camera_count) = (2, 2);
        frame.draws[1].transform = 2;
        assert_eq!(found(&frame, &bytes), FREE);
        frame.raw_cameras[1].view = camera(0.4).view;
        assert_eq!(found(&frame, &bytes), Run::default());
        frame.draws[1].transform = 1;
        for angle in 0..12 {
            frame.raw_cameras[0] = camera(angle as f32 * 0.5);
            assert_eq!(found(&frame, &bytes), FREE);
        }
        // The dome in two draws.
        let (frame, bytes) = sky(&[(WRITES, bands(5.0, 0.0, 0, 3)), (WRITES, bands(5.0, 0.0, 3, 6)), (TESTS, bands(4.6, 7.0, 0, 5))], 272.0);
        assert_eq!(found(&frame, &bytes), Run { first: 0, end: 3 });
    }

    #[test]
    fn a_layer_too_near_the_dome_keeps_it() {
        // The dome's flat triangles come nearer than its corners.
        let (frame, bytes) = sky(&[dome(), (TESTS, bands(4.97, 7.0, 0, 5))], 272.0);
        assert_eq!(found(&frame, &bytes), Run::default());
        // Behind it.
        let (frame, bytes) = sky(&[dome(), (TESTS, bands(5.5, 7.0, 0, 5))], 272.0);
        assert_eq!(found(&frame, &bytes), Run::default());
    }

    #[test]
    fn a_dome_that_covers_itself_keeps_it() {
        let mut twice = bands(5.0, 0.0, 0, 6);
        twice.extend(bands(5.0, 3.0, 2, 3));
        let (frame, bytes) = sky(&[(WRITES, twice), (TESTS, bands(4.6, 7.0, 0, 5))], 272.0);
        assert_eq!(found(&frame, &bytes), Run::default());
        // The same triangles again.
        let mut twice = bands(5.0, 0.0, 0, 6);
        twice.extend(bands(5.0, 0.0, 2, 3));
        let (frame, bytes) = sky(&[(WRITES, twice)], 272.0);
        assert_eq!(found(&frame, &bytes), Run::default());
    }

    #[test]
    fn other_states_keep_it() {
        let layers = || [dome(), (TESTS, bands(4.6, 7.0, 0, 5))];
        // The clear leaves a row free, or keeps some depths.
        let (frame, bytes) = sky(&layers(), 256.0);
        assert_eq!(found(&frame, &bytes), Run::default());
        let (mut frame, bytes) = sky(&layers(), 272.0);
        frame.draws[2].tests |= test_flags::DEPTH_WRITE_DISABLED;
        assert_eq!(found(&frame, &bytes), Run::default());
        frame.draws[2].tests = CLEARS;
        assert_eq!(found(&frame, &bytes), FREE);
        // A camera off the origin, however little.
        frame.raw_cameras[0].view[1][3] = 1e-6;
        assert_eq!(found(&frame, &bytes), Run::default());
        frame.raw_cameras[0].view[1][3] = 0.0;
        // A near plane that cuts into the sky.
        frame.raw_cameras[0].projection[2][3] = -8.0;
        assert_eq!(found(&frame, &bytes), Run::default());
        frame.raw_cameras[0] = camera(0.0);
        // The writer's stencil test is all the same, the clear's isn't.
        frame.draws[0].tests = WRITES | test_flags::STENCIL_TEST;
        assert_eq!(found(&frame, &bytes), FREE);
        frame.draws[2].tests = CLEARS | test_flags::STENCIL_TEST;
        assert_eq!(found(&frame, &bytes), Run::default());
        frame.draws[2].tests = CLEARS;
        // Other tests, a tester first.
        for tests in [0, test_flags::DEPTH_TEST | 4 << test_flags::DEPTH_FUNCTION_SHIFT, TESTS] {
            frame.draws[0].tests = tests;
            if tests == TESTS {
                frame.draws[1].tests = WRITES;
            }
            assert_eq!(found(&frame, &bytes), Run::default());
        }
    }

    #[test]
    fn a_moved_corner_is_another_mesh() {
        let (frame, mut bytes) = sky(&[dome(), (TESTS, bands(4.6, 7.0, 0, 5))], 272.0);
        let mut memo = Memo::new();
        let mut look = |bytes: &[u8]| {
            // Safe: as `found`.
            let bytes: &[u8] = unsafe { core::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            find(&frame, &|_| Some(bytes), &mut memo)
        };
        let answers: Vec<Run> = (0..STEADY + 2).map(|_| look(&bytes)).collect();
        assert!(answers[..STEADY as usize - 1].iter().all(|&run| run == Run::default()));
        assert!(answers[STEADY as usize - 1..].iter().all(|&run| run == FREE));
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        assert_eq!(look(&bytes), Run::default());
        assert_eq!(memo.proofs, 1);
    }

    /// The arena's window ends at another place every frame: the clouds then
    /// are one draw or two, their vertices elsewhere.
    #[test]
    fn a_layer_in_two_draws_is_the_same_mesh() {
        let (whole, whole_bytes) = sky(&[dome(), (TESTS, bands(4.6, 7.0, 0, 5))], 272.0);
        let mut memo = Memo::new();
        let mut look = |frame: &Frame, bytes: &[u8]| {
            // Safe: as `found`.
            let bytes: &[u8] = unsafe { core::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            find(frame, &|_| Some(bytes), &mut memo)
        };
        (0..STEADY).for_each(|_| _ = look(&whole, &whole_bytes));
        for cut in 1..5 {
            let (parts, bytes) = sky(&[dome(), (TESTS, bands(4.6, 7.0, 0, cut)), (TESTS, bands(4.6, 7.0, cut, 5))], 272.0);
            assert_eq!(look(&parts, &bytes), Run { first: 0, end: 3 });
            assert_eq!(look(&whole, &whole_bytes), FREE);
        }
        assert_eq!(memo.proofs, 1);
    }

    /// The depths themselves, at every PSP pixel in many views: the layer in
    /// front of the dome by more than the proof says, the dome once.
    #[test]
    fn the_layer_is_in_front_at_every_pixel() {
        let (dome, layer) = (bands(5.0, 0.0, 0, 6), bands(4.6, 7.0, 0, 5));
        let triangles = |strips: &[Vec<Point>]| -> Vec<[Point; 3]> { strips.iter().flat_map(|strip| strip.windows(3).map(|w| [w[0], w[1], w[2]]).collect::<Vec<_>>()).collect() };
        let (dome, layer) = (triangles(&dome), triangles(&layer));
        // 1 / view distance along the ray (x, y, -1), if the triangle is there.
        let hit = |triangle: &[Point; 3], view: &RawCamera, x: f32, y: f32| {
            let turn = |p: Point| [0, 1, 2].map(|i| dot([view.view[i][0], view.view[i][1], view.view[i][2]], p));
            let [a, b, c] = triangle.map(turn);
            let ray = [x, y, -1.0];
            let sides = [dot(cross(a, b), ray), dot(cross(b, c), ray), dot(cross(c, a), ray)];
            let normal = cross(minus(b, a), minus(c, a));
            let inside = sides.iter().all(|&side| side > 0.0) || sides.iter().all(|&side| side < 0.0);
            (inside && dot(normal, ray) / dot(normal, a) > 0.0).then(|| dot(normal, ray) / dot(normal, a))
        };
        for angle in [0.0, 1.1, 2.9] {
            let view = camera(angle);
            for (x, y) in (0..480).step_by(7).flat_map(|x| (0..272).step_by(7).map(move |y| (x, y))) {
                let (x, y) = ((x as f32 + 0.5 - 240.0) / (240.0 * 0.9815), (y as f32 + 0.5 - 136.0) / (-136.0 * 1.732));
                let behind: Vec<f32> = dome.iter().filter_map(|triangle| hit(triangle, &view, x, y)).collect();
                assert!(behind.len() <= 1, "covered twice");
                let before = layer.iter().filter_map(|triangle| hit(triangle, &view, x, y));
                for (inverse, &other) in before.flat_map(|inverse| behind.iter().map(move |other| (inverse, other))) {
                    assert!((inverse - other) * 32_800.0 > MARGIN);
                }
            }
        }
    }
}
