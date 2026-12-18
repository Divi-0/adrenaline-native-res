//! Depth ties of flat draws that the GPU's depth planes would lose.
//!
//! The GE keeps depth as 16-bit whole numbers: a vertex's depth is floored
//! (ppsspp-ref GPU/Software/TransformUnit.cpp `Floor4(scaled[2])`,
//! `screenpos.z` a u16) and a draw whose corners all have one depth has it
//! at every pixel, so a later draw at the same depth passes "<=" all over
//! it (GPU/Software/DrawPixel.cpp, GE_COMP_LEQUAL on the two numbers).
//!
//! The Vita's GPU works the depth of a pixel out from a plane through the
//! triangle's corners, in floats. For the halves of an upright rectangle
//! that plane is exactly level; for any other triangle it comes out off
//! by a fraction of one depth bias unit, nearer in one place and farther
//! in the next, by the bits of the depth value and the corners' positions
//! (measured 2026-12-18 on Need for Speed Underground Rivals' race
//! settings: the page's needle, a quad turned by about 20 degrees at depth
//! 0.49999428, kept the panel drawn over it at the same depth off 645
//! pixels; the same quad at a depth of exactly 0.75 or 0.625 off none, at
//! 0.71875 off 26; every draw biased by 7 or 9 units off 538 and 645, by 8
//! off 7). One unit of bias on either side settles it.
//!
//! So flat draws made on the CPU are drawn in levels of GXM's depth bias
//! toward passing (`TieLevels::bias`):
//! - a turned one (`Shape::turned`) goes `STEP` units past what lies under
//!   it, so all of it passes over a flat draw at its depth, as on the GE;
//! - what it wrote is then up to `STEP` units and its own error nearer, so
//!   a flat draw at that depth that reaches into its bounds afterwards goes
//!   `STEP` units past that, and leaves its own level behind for the next.
//! Upright draws with nothing turned under them stay at level 0, the exact
//! depth, as before (the race's minimap box and the line drawn over it by
//! the GPU's own vertex program, `frame::cpu_corner_depth_bias`).
//!
//! Not covered: a draw the GPU transforms (raw vertices) at the very depth
//! of a levelled flat draw over it still fails where the GE passes it.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{cpu_corner_bias, draw_flags, test_flags, Draw, Frame, FrameVertex, UNBIASED_FLAT_WRITES};

/// The levels are used (true, default since 2026-12-18), or every flat
/// draw takes `frame::cpu_corner_bias` alone (false, before). Debug
/// `tielevels`.
pub static TIE_LEVELS: AtomicBool = AtomicBool::new(true);

/// Bias units between two levels: a turned draw's depths were off by less
/// than one unit wherever measured; two leave room.
pub const STEP: i32 = 2;
/// The most units a level takes (GXM's field holds -16..15). Past it draws
/// tie as they did without levels.
pub const MOST: i32 = 15;
/// Levelled areas kept per frame.
const ENTRIES: usize = 8;

/// A flat draw: its depth (the float's bits), the bounds of its corners
/// (left, top, right, bottom in PSP pixels) and whether any of its
/// triangles is not half of an upright rectangle.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Shape {
    pub depth: u32,
    pub bounds: [f32; 4],
    pub turned: bool,
}

/// What a levelled flat draw left behind: draws at `depth` in
/// `framebuffer` that reach into `bounds` (`on_grid`) need `level` units
/// to pass.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Entry {
    framebuffer: u32,
    depth: u32,
    bounds: [i32; 4],
    level: i32,
}

/// The levels of one frame's flat draws, asked draw by draw in the order
/// they are drawn. `clear` before each time a frame is drawn.
pub struct TieLevels {
    entries: [Entry; ENTRIES],
    count: usize,
}

impl Default for TieLevels {
    fn default() -> Self {
        Self::new()
    }
}

impl TieLevels {
    pub const fn new() -> Self {
        Self { entries: [Entry { framebuffer: 0, depth: 0, bounds: [0; 4], level: 0 }; ENTRIES], count: 0 }
    }

    /// A frame's drawing begins (its depth buffers start anew).
    pub fn clear(&mut self) {
        self.count = 0;
    }

    /// GXM's depth bias [factor, units] for `draw`, drawn now: its corners
    /// in `vertices` (the frame's), its index words as stored (None: not
    /// known), `units` and `slope` as `frame::cpu_corner_bias`, whose
    /// answer it is for every draw but a flat one with an "or equal" test
    /// that lies over a levelled one or is turned itself.
    pub fn bias(&mut self, draw: &Draw, vertices: &[FrameVertex], stored: Option<&[u16]>, units: i32, slope: i32) -> [i32; 2] {
        let plain = cpu_corner_bias(draw, vertices, units, slope);
        let on_cpu = draw.transform == 0 && draw.flags & draw_flags::RAW_VERTICES == 0;
        if !TIE_LEVELS.load(Ordering::Relaxed) || !UNBIASED_FLAT_WRITES.load(Ordering::Relaxed) || units <= 0 || !on_cpu || draw.tests & test_flags::DEPTH_TEST == 0 {
            return plain;
        }
        let writes = draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0;
        let toward = match (draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 7 {
            5 => -1,
            7 => 1,
            // A flat "always" writer (a clear): what it covers starts anew.
            1 if writes && self.count != 0 => {
                if let Some(window) = flat_window(draw, vertices) {
                    self.forget_inside(draw.framebuffer, &on_grid(&bounds_of(window)));
                }
                return plain;
            }
            _ => return plain,
        };
        // A writer the plain rule biases is not flat; nothing levelled yet
        // and no writer that could begin it: the plain answer unread.
        if writes && plain != [0, 0] || !writes && self.count == 0 {
            return plain;
        }
        // (A writer the plain rule leaves unbiased is flat: its corners unread.)
        let first = draw.first_vertex as usize;
        let window = if writes { first.checked_add(draw.vertex_count as usize).and_then(|end| vertices.get(first..end)) } else { flat_window(draw, vertices) };
        let Some((window, stored)) = window.filter(|window| !window.is_empty()).zip(stored) else {
            return plain;
        };
        let Some(turned) = turned(draw, window, stored) else {
            return plain;
        };
        // (The usual draw: upright, nothing levelled in the frame.)
        if !turned && self.count == 0 {
            return plain;
        }
        let (depth, bounds) = (window[0].z.to_bits(), on_grid(&bounds_of(window)));
        let under = self.level_under(draw.framebuffer, depth, &bounds);
        let level = (under + if turned { STEP } else { 0 }).min(MOST);
        if !writes {
            // Tested only: its usual units, or what lies under it asks.
            return if level > plain[1].abs() { [plain[0], toward * level] } else { plain };
        }
        let left = (under + if turned { 2 * STEP } else { 0 }).min(MOST);
        if left > 0 {
            self.note(Entry { framebuffer: draw.framebuffer, depth, bounds, level: left });
        }
        if level == 0 {
            return plain;
        }
        [0, toward * level]
    }

    /// The highest level left at `depth` where `bounds` reach.
    fn level_under(&self, framebuffer: u32, depth: u32, bounds: &[i32; 4]) -> i32 {
        self.entries[..self.count]
            .iter()
            .filter(|entry| entry.framebuffer == framebuffer && entry.depth == depth && overlap(&entry.bounds, bounds))
            .map(|entry| entry.level)
            .max()
            .unwrap_or(0)
    }

    fn note(&mut self, new: Entry) {
        let same_place = |entry: &Entry| entry.framebuffer == new.framebuffer && entry.depth == new.depth;
        // One entry per level of a depth; without room, one per depth (the
        // higher level over both areas: more draws levelled than need be,
        // none less).
        let merge = match self.entries[..self.count].iter().position(|entry| same_place(entry) && entry.level == new.level) {
            Some(at) => Some(at),
            None if self.count == ENTRIES => Some(self.entries.iter().position(same_place).unwrap_or(0)),
            None => None,
        };
        match merge {
            Some(at) if same_place(&self.entries[at]) => {
                let entry = &mut self.entries[at];
                entry.bounds = [entry.bounds[0].min(new.bounds[0]), entry.bounds[1].min(new.bounds[1]), entry.bounds[2].max(new.bounds[2]), entry.bounds[3].max(new.bounds[3])];
                entry.level = entry.level.max(new.level);
            }
            Some(at) => self.entries[at] = new,
            None => {
                self.entries[self.count] = new;
                self.count += 1;
            }
        }
    }

    fn forget_inside(&mut self, framebuffer: u32, bounds: &[i32; 4]) {
        let mut kept = 0;
        for at in 0..self.count {
            let entry = self.entries[at];
            let inside = entry.framebuffer == framebuffer
                && entry.bounds[0] >= bounds[0]
                && entry.bounds[1] >= bounds[1]
                && entry.bounds[2] <= bounds[2]
                && entry.bounds[3] <= bounds[3];
            if !inside {
                self.entries[kept] = entry;
                kept += 1;
            }
        }
        self.count = kept;
    }
}

/// Bounds on the GE's grid of 1/16 pixel, where its corners lie: pieces
/// of a window frame laid side by side meet within a hundredth of a pixel
/// and share an edge there, no pixel of the one is drawn over the other.
fn on_grid(bounds: &[f32; 4]) -> [i32; 4] {
    bounds.map(|edge| crate::ge_math::floor(edge.clamp(-65536.0, 65536.0) * 16.0 + 0.5) as i32)
}

/// The two bounds (`on_grid`) share more than an edge.
fn overlap(a: &[i32; 4], b: &[i32; 4]) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// `draw`'s shape if all its corners have one depth: `vertices` the
/// frame's, `stored` the draw's index words (`Frame::stored_indices`). None
/// if they differ or lie outside.
pub fn flat_shape(draw: &Draw, vertices: &[FrameVertex], stored: &[u16]) -> Option<Shape> {
    let window = flat_window(draw, vertices)?;
    Some(Shape { depth: window[0].z.to_bits(), bounds: bounds_of(window), turned: turned(draw, window, stored)? })
}

/// The draw's corners (its range of `vertices`, at least one) if they all
/// have the same depth, as `frame::cpu_corner_depth_bias` reads them.
fn flat_window<'a>(draw: &Draw, vertices: &'a [FrameVertex]) -> Option<&'a [FrameVertex]> {
    let first = draw.first_vertex as usize;
    let window = first.checked_add(draw.vertex_count as usize).and_then(|end| vertices.get(first..end))?;
    let depth = window.first()?.z;
    window.iter().all(|corner| corner.z == depth).then_some(window)
}

fn bounds_of(window: &[FrameVertex]) -> [f32; 4] {
    window.iter().fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |bounds, corner| {
        [bounds[0].min(corner.x), bounds[1].min(corner.y), bounds[2].max(corner.x), bounds[3].max(corner.y)]
    })
}

/// Any of the draw's triangles is not half of an upright rectangle. None:
/// an index outside its corners.
fn turned(draw: &Draw, window: &[FrameVertex], stored: &[u16]) -> Option<bool> {
    // A plain list of triangles (every 2D draw): read where it lies.
    if draw.flags & draw_flags::INDEX_RUNS == 0 && !Frame::stored_strip(draw) {
        for triangle in stored.chunks_exact(3) {
            let [a, b, c] = [window.get(triangle[0] as usize)?, window.get(triangle[1] as usize)?, window.get(triangle[2] as usize)?];
            if !upright_half(a, b, c) {
                return Some(true);
            }
        }
        return Some(false);
    }
    let mut corners = Frame::corners_of_stored(draw, stored);
    while let Some(a) = corners.next() {
        let (b, c) = (corners.next()?, corners.next()?);
        if !upright_half(window.get(a as usize)?, window.get(b as usize)?, window.get(c as usize)?) {
            return Some(true);
        }
    }
    Some(false)
}

/// The triangle is half of an upright rectangle (one corner shares its x
/// with the second and its y with the third), or covers no pixel.
fn upright_half(a: &FrameVertex, b: &FrameVertex, c: &FrameVertex) -> bool {
    let right_angle_at = |p: &FrameVertex, q: &FrameVertex, r: &FrameVertex| (p.x == q.x && p.y == r.y) || (p.y == q.y && p.x == r.x);
    right_angle_at(a, b, c) || right_angle_at(b, c, a) || right_angle_at(c, a, b) || (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y) == 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: u32 = 0x0404_4000;
    /// Tests ff106503 of NFS's menu 2D: alpha test, depth test "<=", depth written.
    const LAYER_TESTS: u32 = 0xff10_6503;
    const DEPTH: f32 = 0.499_994_28;

    /// The frame of a few quads (two triangles each, corners 0 1 2, 2 1 3)
    /// at one depth each, as CPU-made draws with `tests`.
    struct Quads {
        vertices: std::vec::Vec<FrameVertex>,
        indices: std::vec::Vec<u16>,
        draws: std::vec::Vec<Draw>,
    }

    impl Quads {
        fn new() -> Self {
            Self { vertices: std::vec::Vec::new(), indices: std::vec::Vec::new(), draws: std::vec::Vec::new() }
        }

        fn quad(&mut self, corners: [(f32, f32); 4], z: f32, tests: u32) -> usize {
            let draw = Draw {
                first_vertex: self.vertices.len() as u32,
                vertex_count: 4,
                first_index: self.indices.len() as u32,
                index_count: 6,
                framebuffer: SCREEN,
                tests,
                flags: 0x0200_001f,
                ..Draw::default()
            };
            self.vertices.extend(corners.map(|(x, y)| FrameVertex { x, y, z, w: 1.0, ..FrameVertex::default() }));
            self.indices.extend([0, 1, 2, 2, 1, 3]);
            self.draws.push(draw);
            self.draws.len() - 1
        }

        fn upright(&mut self, [left, top, right, bottom]: [f32; 4], z: f32, tests: u32) -> usize {
            self.quad([(left, top), (left, bottom), (right, top), (right, bottom)], z, tests)
        }

        /// Every draw's bias, in order.
        fn biases(&self) -> std::vec::Vec<[i32; 2]> {
            let mut levels = TieLevels::new();
            self.draws
                .iter()
                .map(|draw| {
                    let stored = &self.indices[draw.first_index as usize..(draw.first_index + draw.index_count) as usize];
                    levels.bias(draw, &self.vertices, Some(stored), 8, 1)
                })
                .collect()
        }
    }

    /// The needle of NFS's race settings (tests/dumps/nfs_ULES00025/
    /// race-settings.bin draw 382).
    const NEEDLE: [(f32, f32); 4] = [(-179.596_22, 130.211_09), (-176.129_67, 142.787_83), (18.412_75, 75.457_93), (21.879_303, 88.034_676)];

    /// NFS's race settings: the page's dark layer over the whole screen,
    /// its needle, a button far from the needle, the see-through black over
    /// the whole screen, the panel and a piece of the frame, all at depth
    /// 0.49999428 with "<=", depth written. On the GE each passes over the
    /// one before; on the Vita the panel and the frame failed over the
    /// needle (645 pixels of it shown, Sony's picture: none).
    #[test]
    fn flat_draws_over_a_turned_one_pass_as_on_the_ge() {
        let mut page = Quads::new();
        let layer = page.upright([0.0, 0.0, 481.0, 273.0], DEPTH, LAYER_TESTS);
        let needle = page.quad(NEEDLE, DEPTH, LAYER_TESTS);
        let button = page.upright([187.4, 251.9, 206.0, 271.0], DEPTH, LAYER_TESTS);
        let black = page.upright([0.0, 0.0, 481.0, 273.0], DEPTH, LAYER_TESTS);
        let panel = page.upright([9.03, 10.04, 472.0, 263.0], DEPTH, LAYER_TESTS);
        let frame = page.upright([0.0, 33.1, 24.05, 66.2], DEPTH, LAYER_TESTS);
        let biases = page.biases();
        // Nothing turned under them: the exact depth.
        assert_eq!(biases[layer], [0, 0]);
        // The needle passes over the layer whichever way its plane is off...
        assert_eq!(biases[needle], [0, -STEP]);
        // ...the button beside it has nothing to do with it...
        assert_eq!(biases[button], [0, 0]);
        // ...and what is drawn over the needle passes over what it wrote,
        // and over each other.
        assert_eq!(biases[black], [0, -2 * STEP]);
        assert_eq!(biases[panel], [0, -2 * STEP]);
        assert_eq!(biases[frame], [0, -2 * STEP]);
    }

    /// The race's minimap (frame.rs `flat_draws_that_write_depth_take_no_bias`):
    /// its box stays at the exact depth, for the line the GPU draws over it,
    /// also with a turned needle elsewhere on the screen or at another depth.
    #[test]
    fn an_upright_draw_away_from_the_turned_one_keeps_the_exact_depth() {
        let mut hud = Quads::new();
        hud.quad(NEEDLE.map(|(x, y)| (x + 400.0, y + 100.0)), 0.473_679, 0x502);
        let minimap = hud.upright([13.03, 185.68, 88.18, 260.96], 0.473_679, 0x502);
        hud.quad(NEEDLE.map(|(x, y)| (x + 200.0, y + 100.0)), DEPTH, 0x502);
        let other_depth = hud.upright([13.03, 185.68, 88.18, 260.96], 0.473_679, 0x502);
        let biases = hud.biases();
        assert_eq!(biases[minimap], [0, 0]);
        assert_eq!(biases[other_depth], [0, 0]);
    }

    /// Turned draws over each other each go a level on; the units end at
    /// `MOST`.
    #[test]
    fn each_turned_draw_goes_a_level_past_the_one_under_it() {
        let mut page = Quads::new();
        for _ in 0..5 {
            page.quad(NEEDLE, DEPTH, LAYER_TESTS);
        }
        page.upright([0.0, 0.0, 30.0, 272.0], DEPTH, LAYER_TESTS);
        assert_eq!(page.biases(), [[0, -2], [0, -6], [0, -10], [0, -14], [0, -15], [0, -15]]);
    }

    /// Two turned pieces of the page's frame side by side (race-settings.bin
    /// draws 357, 358: the one ends at y 55.7046, the next begins at
    /// 55.6976): no level for the second from the first.
    #[test]
    fn pieces_that_meet_at_an_edge_are_not_over_each_other() {
        let mut page = Quads::new();
        page.quad([(428.386_1, 39.645_15), (428.39, 55.704_567), (444.419_77, 39.65), (444.41, 55.70)], DEPTH, LAYER_TESTS);
        page.quad([(296.113_16, 55.697_58), (296.12, 170.123_49), (444.419_43, 55.70), (444.41, 170.12)], DEPTH, LAYER_TESTS);
        let over_both = page.upright([300.0, 40.0, 440.0, 160.0], DEPTH, LAYER_TESTS);
        let biases = page.biases();
        assert_eq!(biases, [[0, -STEP], [0, -STEP], [0, -2 * STEP]]);
        assert_eq!(biases[over_both], [0, -2 * STEP]);
    }

    /// A flat draw that only tests keeps its usual units while they reach
    /// past what lies under it; ">=" goes the other way.
    #[test]
    fn tested_only_draws_and_the_other_way() {
        let not_writing = LAYER_TESTS | test_flags::DEPTH_WRITE_DISABLED;
        let mut page = Quads::new();
        page.quad(NEEDLE, DEPTH, LAYER_TESTS);
        let over_one = page.upright([0.0, 0.0, 30.0, 272.0], DEPTH, not_writing);
        page.quad(NEEDLE, DEPTH, LAYER_TESTS);
        page.quad(NEEDLE, DEPTH, LAYER_TESTS);
        let over_three = page.upright([0.0, 0.0, 30.0, 272.0], DEPTH, not_writing);
        let biases = page.biases();
        assert_eq!(biases[over_one], [-1, -8]);
        assert_eq!(biases[over_three], [-1, -12]);

        let greater = (LAYER_TESTS & !(7 << test_flags::DEPTH_FUNCTION_SHIFT)) | 7 << test_flags::DEPTH_FUNCTION_SHIFT;
        let mut page = Quads::new();
        page.quad(NEEDLE, DEPTH, greater);
        page.upright([0.0, 0.0, 30.0, 272.0], DEPTH, greater);
        assert_eq!(page.biases(), [[0, STEP], [0, 2 * STEP]]);
    }

    /// A flat "always" writer over the whole screen (a clear) ends the
    /// levels under it.
    #[test]
    fn a_clear_starts_the_levels_anew() {
        let always = test_flags::DEPTH_TEST | 1 << test_flags::DEPTH_FUNCTION_SHIFT;
        let mut page = Quads::new();
        page.quad(NEEDLE, DEPTH, LAYER_TESTS);
        page.upright([-200.0, 0.0, 481.0, 273.0], 1.0, always);
        let after = page.upright([0.0, 0.0, 30.0, 272.0], DEPTH, LAYER_TESTS);
        assert_eq!(page.biases()[after], [0, 0]);
    }

    /// Without a turned draw nothing changes: every draw's bias is
    /// `frame::cpu_corner_bias`'s, sloped 3D passes and raw draws included.
    #[test]
    fn frames_without_a_turned_flat_draw_are_biased_as_before() {
        let mut page = Quads::new();
        page.upright([0.0, 0.0, 481.0, 273.0], DEPTH, LAYER_TESTS);
        page.upright([9.0, 10.0, 472.0, 263.0], DEPTH, LAYER_TESTS | test_flags::DEPTH_WRITE_DISABLED);
        let sloped = page.upright([9.0, 10.0, 472.0, 263.0], DEPTH, LAYER_TESTS);
        page.vertices[page.draws[sloped].first_vertex as usize].z = 0.51;
        let raw = page.quad(NEEDLE, DEPTH, LAYER_TESTS);
        page.draws[raw].flags |= draw_flags::RAW_VERTICES;
        let plain: std::vec::Vec<[i32; 2]> = page.draws.iter().map(|draw| cpu_corner_bias(draw, &page.vertices, 8, 1)).collect();
        assert_eq!(page.biases(), plain);
        assert_eq!(plain, [[0, 0], [-1, -8], [-1, -8], [0, 0]]);
    }

    /// Triangles: halves of upright rectangles and empty ones are level on
    /// the GPU, anything else is turned.
    #[test]
    fn only_halves_of_upright_rectangles_are_not_turned() {
        let shape = |corners: [(f32, f32); 4]| {
            let mut quads = Quads::new();
            let at = quads.quad(corners, DEPTH, LAYER_TESTS);
            flat_shape(&quads.draws[at], &quads.vertices, &quads.indices).unwrap()
        };
        assert!(!shape([(0.0, 0.0), (0.0, 8.0), (16.0, 0.0), (16.0, 8.0)]).turned);
        // Turned by a quarter: still upright.
        assert!(!shape([(16.0, 0.0), (0.0, 0.0), (16.0, 8.0), (0.0, 8.0)]).turned);
        assert!(shape(NEEDLE).turned);
        // A parallelogram with level edges.
        assert!(shape([(0.0, 0.0), (4.0, 8.0), (16.0, 0.0), (20.0, 8.0)]).turned);
        assert_eq!(shape(NEEDLE).bounds, [-179.596_22, 75.457_93, 21.879_303, 142.787_83]);
        assert_eq!(shape(NEEDLE).depth, DEPTH.to_bits());
    }
}
