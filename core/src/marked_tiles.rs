//! Where a pass tested against a stencil mark can show, by tile.
//!
//! God of War marks the pixels of its flames in the stencil (the target's
//! alpha, `blend::stencil`: 0x10) and then lays a blurred picture of the screen
//! over the whole screen where the mark is ("equal 0x10" under mask 0x10):
//! 960x544 fragments that read the target to drop nearly all of themselves,
//! in a scene of its own that loads and stores every tile. The marks lie in a
//! few of the tiles.
//!
//! `Marks` follows, draw by draw, the tiles of one framebuffer in which a pixel
//! can hold the mark's bit: a draw adds the tiles around its corners if it can
//! write the bit (`Marks::note`), one of unknown place all of its scissor.
//! Nothing takes tiles away: the stencil lasts from frame to frame, and no draw
//! is known to write every pixel of the screen, so a mark of an earlier frame
//! counts until the GPU itself found none (the Vita's marks.rs).
//!
//! Exact because: outside the tiles no stored value has the bit, so no
//! fragment there can pass the test (`wanted_bit`), and the pass changes
//! nothing where it fails. In the tiles it is drawn with its own triangles
//! under GXM's region clip, so nothing is interpolated anew.

use crate::black_texels::{paint_area, InPlace, Rect};
use crate::blend::{StencilState, BLEND_WRITES_ALPHA};
use crate::frame::{draw_flags, test_flags, Draw, Frame};
use crate::lit_tiles::{Tiles, COLUMNS, ROWS};

/// The bit the test of `state` asks for: it passes the stored values that have
/// it and no others ("equal", the bit its mask and reference). None: any other
/// test, or one that also writes the stencil.
pub fn wanted_bit(state: StencilState) -> Option<u8> {
    const EQUAL: u32 = 2;
    match (state.test()?, state.write()) {
        ((EQUAL, reference, mask), None) if reference == mask && mask.is_power_of_two() => Some(mask),
        _ => None,
    }
}

/// The bit a pass of `frame` asks for.
pub fn wanted_in(frame: &Frame) -> Option<u8> {
    frame.stencil_states.iter().take(frame.stencil_state_count as usize).find_map(|state| wanted_bit(*state))
}

/// Whether `draw` is a pass that asks for `bit`.
pub fn asks_for(frame: &Frame, draw: &Draw, bit: u8) -> bool {
    frame.tests_stencil_in(draw) && frame.stencil_state_of(draw).and_then(wanted_bit) == Some(bit)
}

/// The tiles of a framebuffer in which a pixel's stencil can have `bit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Marks {
    pub bit: u8,
    pub tiles: Tiles,
}

impl Marks {
    /// `draw` was drawn into the framebuffer, whose alpha is kept but where a
    /// draw writes it. `in_place`: as `black_texels::paint_area`'s.
    #[inline(always)]
    pub fn note<'a>(&mut self, frame: &'a Frame, draw: &Draw, in_place: impl FnOnce() -> Option<InPlace<'a>>) {
        if draw.blend & BLEND_WRITES_ALPHA != 0 && !frame.stencil_state_of(draw).is_some_and(|state| self.keeps_out(state)) {
            self.add(frame, draw, in_place());
        }
    }

    /// Whether a draw of this state writes one value, without the bit.
    fn keeps_out(&self, state: StencilState) -> bool {
        state.write().is_some_and(|value| value & self.bit == 0)
    }

    #[inline(never)]
    fn add(&mut self, frame: &Frame, draw: &Draw, in_place: Option<InPlace>) {
        let area = paint_area(frame, draw, in_place);
        self.tiles.add_pixels(area.intersect(Rect::new(0, 0, 480, 272)));
    }
}

/// The most parts `parts` makes: the GPU counts the marks in each by itself.
pub const PARTS: usize = 16;

/// `tiles` cut by a grid of squares into at most `PARTS` parts (the rest
/// empty), each tile in one of them; the squares as small as that allows. A
/// mark left over keeps only its own part, which is cut finer the next time:
/// after a few frames it keeps its own tile.
pub fn parts(tiles: &Tiles) -> [Tiles; PARTS] {
    // (6: 5 x 3 squares, always few enough.)
    [1, 2, 3, 6].into_iter().find_map(|side| cut(tiles, side)).unwrap_or_default()
}

/// `parts` with squares of `side` tiles; None: too many.
fn cut(tiles: &Tiles, side: usize) -> Option<[Tiles; PARTS]> {
    let mut parts = [Tiles::NONE; PARTS];
    let mut used = 0;
    for top in (0..ROWS).step_by(side) {
        for left in (0..COLUMNS).step_by(side) {
            let columns = ((1u32 << side) - 1) << left;
            let mut part = Tiles::NONE;
            (top..(top + side).min(ROWS)).for_each(|y| part.set_row(y, tiles.row(y) & columns));
            if part != Tiles::NONE {
                *parts.get_mut(used)? = part;
                used += 1;
            }
        }
    }
    Some(parts)
}

/// The box (PSP pixels) of which a pass draws every pixel, and drops them by the
/// stencil test alone: God of War's is a mesh of 16 x 16 upright rectangles of two
/// triangles, whose edges sway from frame to frame. Each rectangle begins where
/// the one before it ends, each row under the one above, all as wide, so they
/// fill the box; neighbors share their edges, and the GPU leaves no pixel out on
/// one. None: not such a mesh, or one that may be culled.
pub fn covered_box(frame: &Frame, draw: &Draw) -> Option<[f32; 4]> {
    const TESTS: u32 = test_flags::ALPHA_TEST | test_flags::DEPTH_TEST | test_flags::COLOR_TEST | test_flags::LOGIC_OP;
    const NOT: u32 = draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES | draw_flags::INDEX_RUNS | draw_flags::RECTANGLES;
    let scissor = [draw.scissor_left as u32, draw.scissor_top as u32, draw.scissor_right as u32, draw.scissor_bottom as u32];
    if draw.tests & TESTS != 0 || draw.flags & NOT != 0 || draw.transform != 0 || scissor != [0, 0, 479, 271] {
        return None;
    }
    // (Its triangles run the way round that this one keeps.)
    if draw.flags & draw_flags::CULL != 0 && draw.flags & draw_flags::CULL_CCW != 0 {
        return None;
    }
    let vertices = frame.vertices().get(draw.first_vertex as usize..)?;
    let corners = frame.stored_indices(draw)?;
    if corners.is_empty() || corners.len() % 6 != 0 {
        return None;
    }
    let mut mesh: Option<Mesh> = None;
    for cell in corners.chunks_exact(6) {
        let at = |k: usize| vertices.get(cell[k] as usize).filter(|corner| corner.w == 1.0).map(|corner| (corner.x, corner.y));
        let ((left, top), (right, bottom)) = (at(0)?, at(5)?);
        let (below, beside) = ((left, bottom), (right, top));
        if !(left < right && top < bottom) || at(1)? != below || at(2)? != beside || at(3)? != beside || at(4)? != below {
            return None;
        }
        let Some(mesh) = &mut mesh else {
            mesh = Some(Mesh { left, top, right: None, row: (top, bottom), end: right });
            continue;
        };
        if left != mesh.end || (top, bottom) != mesh.row {
            // A new row.
            if left != mesh.left || top != mesh.row.1 || !mesh.row_ends() {
                return None;
            }
            mesh.row = (top, bottom);
        }
        mesh.end = right;
    }
    let mut mesh = mesh?;
    mesh.row_ends().then_some([mesh.left, mesh.top, mesh.end, mesh.row.1])
}

/// The rows of rectangles `covered_box` has seen.
struct Mesh {
    left: f32,
    top: f32,
    /// Where the finished rows end.
    right: Option<f32>,
    /// The last row's top and bottom, and how far it has come.
    row: (f32, f32),
    end: f32,
}

impl Mesh {
    /// The last row is finished: whether it ends where the others do.
    fn row_ends(&mut self) -> bool {
        *self.right.get_or_insert(self.end) == self.end
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::{Blend, BLEND_ALPHA_ONLY, BLEND_STENCIL_SHIFT};
    use crate::frame::{new_boxed_frame, FrameVertex};

    const BIT: u8 = 0x10;

    fn corner([x, y]: [f32; 2]) -> FrameVertex {
        FrameVertex { x, y, w: 1.0, color: 0xFFFF_FFFF, ..Default::default() }
    }

    /// Adds triangles with `state` (None: none) to the frame; the draw's number.
    fn push(frame: &mut Frame, state: Option<StencilState>, draw: Draw, corners: &[[f32; 2]]) -> usize {
        let stencil = state.map_or(0, |state| (frame.split().1.add_stencil_state(state).unwrap() as u32 + 1) << BLEND_STENCIL_SHIFT);
        let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
        for &place in corners {
            frame.add_corner(first_vertex, corner(place)).unwrap();
        }
        // (Kept apart from the draw before it.)
        let fog_color = frame.draws().len() as u32;
        frame.finish_draw(Draw { first_vertex, first_index, scissor_right: 479, scissor_bottom: 271, fog_color, blend: draw.blend | stencil, ..draw });
        frame.draws().len() - 1
    }

    fn writes(value: u8) -> (Option<StencilState>, Draw) {
        (Some(StencilState::new(None, Some(value))), Draw { blend: BLEND_WRITES_ALPHA, ..Default::default() })
    }

    #[test]
    fn a_test_asks_for_a_bit_if_it_is_equal_to_that_one_bit() {
        let test = |function, reference, mask, write| wanted_bit(StencilState::new(Some((function, reference, mask)), write));
        assert_eq!(test(2, 0x10, 0x10, None), Some(0x10)); // God of War's
        assert_eq!(test(2, 0x3F, 0x10, None), Some(0x10));
        assert_eq!(test(2, 0x10, 0x10, Some(0)), None); // writes, too
        assert_eq!(test(2, 0x10, 0x30, None), None); // 0x30 has the bit and fails
        assert_eq!(test(2, 0, 0x10, None), None);
        assert_eq!(test(6, 0x10, 0x10, None), None);
        assert_eq!(wanted_bit(StencilState::new(None, Some(0x10))), None);
        for stored in 0..=255 {
            assert_eq!(StencilState::new(Some((2, 0x3F, 0x10)), None).passes(stored), stored & 0x10 != 0);
        }
    }

    #[test]
    fn a_draw_that_can_write_the_bit_marks_its_box() {
        const SMALL: [[f32; 2]; 3] = [[40.0, 40.0], [60.0, 40.0], [40.0, 60.0]];
        let marked = |state: Option<StencilState>, draw: Draw| {
            let mut frame = new_boxed_frame();
            let index = push(&mut frame, state, draw, &SMALL);
            let mut marks = Marks { bit: BIT, tiles: Tiles::NONE };
            marks.note(&frame, &frame.draws()[index], || None);
            marks.tiles
        };
        let box_tiles = {
            let mut tiles = Tiles::NONE;
            tiles.add_pixels(Rect::new(39, 39, 61, 61));
            tiles
        };
        for value in 0..=255u8 {
            let (state, draw) = writes(value);
            assert_eq!(marked(state, draw), if value & BIT != 0 { box_tiles } else { Tiles::NONE }, "{value}");
        }
        // The alpha kept: no matter what the color does.
        assert_eq!(marked(None, Draw { blend: Blend::ALPHA.pack(), ..Default::default() }), Tiles::NONE);
        // Written with a value nobody knows, a stencil's clear.
        assert_eq!(marked(None, Draw { blend: BLEND_WRITES_ALPHA, ..Default::default() }), box_tiles);
        assert_eq!(marked(None, Draw { blend: BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY, ..Default::default() }), box_tiles);
        // Vertices nobody looks at: all of the scissor.
        let (state, draw) = writes(BIT);
        assert_eq!(marked(state, Draw { transform: 1, ..draw }), Tiles::ALL);
        assert_eq!(marked(state, Draw { flags: draw_flags::RAW_VERTICES, ..draw }), Tiles::ALL);
    }

    #[test]
    fn the_parts_are_the_tiles_and_as_small_as_may_be() {
        let pixel_box = |x: i32, y: i32, tiles: i32| {
            let mut marked = Tiles::NONE;
            marked.add_pixels(Rect::new(16 * x, 16 * y, 16 * (x + tiles), 16 * (y + tiles)));
            marked
        };
        let mut two = pixel_box(3, 2, 1);
        two.add(&pixel_box(29, 16, 1));
        for (tiles, largest) in [(Tiles::NONE, 0), (Tiles::ALL, 36), (pixel_box(7, 5, 4), 1), (pixel_box(7, 5, 5), 4), (two, 1), (two.others(), 36)] {
            let (mut all, mut count) = (Tiles::NONE, 0);
            for part in parts(&tiles) {
                all.add(&part);
                count += part.count();
                assert!(part.count() <= largest);
            }
            assert_eq!((all, count), (tiles, tiles.count())); // each tile in one part
        }
    }

    /// A mark in one tile, the GPU counting none in the others' parts: soon
    /// that tile is the only one left.
    #[test]
    fn a_mark_left_over_keeps_its_own_tile() {
        for (x, y) in [(0, 0), (17, 9), (29, 16)] {
            let mut held = Tiles::ALL;
            for _ in 0..4 {
                for part in parts(&held) {
                    if !part.contains(x, y) {
                        held = held.without(&part);
                    }
                }
            }
            assert!(held.contains(x, y) && held.count() == 1, "{x} {y}: {}", held.count());
        }
    }

    /// Any draws, marks and others: at every place looked at the bit is set
    /// only in marked tiles.
    #[test]
    fn no_pixel_outside_the_tiles_has_the_bit() {
        let mut seed = 7u32;
        let mut random = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % below
        };
        let (mut set, mut clear_tiles) = (0, 0);
        for _ in 0..200 {
            let mut frame = new_boxed_frame();
            for _ in 0..1 + random(8) {
                let (x, y, size) = (random(4800) as f32 / 10.0, random(2720) as f32 / 10.0, 5.0 + random(90) as f32);
                let corners: [[f32; 2]; 3] = core::array::from_fn(|_| [x + random(100) as f32 * size / 100.0, y + random(100) as f32 * size / 100.0]);
                let (state, draw) = writes([0, 0x10, 0x20, 0x30][random(4) as usize]);
                push(&mut frame, state, draw, &corners);
            }
            let mut marks = Marks { bit: BIT, tiles: Tiles::NONE };
            frame.draws().iter().for_each(|draw| marks.note(&frame, draw, || None));
            clear_tiles += marks.tiles.others().count();
            for _ in 0..500 {
                let (x, y) = (random(960), random(544));
                let at = (x as f32 / 2.0 + 0.25, y as f32 / 2.0 + 0.25);
                let mut stored = 0;
                for draw in frame.draws() {
                    if covers(&frame.draw_corners(draw).collect::<Vec<_>>(), at) {
                        stored = frame.stencil_state_of(draw).unwrap().write().unwrap();
                    }
                }
                if stored & BIT != 0 {
                    set += 1;
                    assert!(marks.tiles.contains(x as usize / 32, y as usize / 32), "{at:?}");
                }
            }
        }
        assert!(set > 300 && clear_tiles > 50_000, "{set} {clear_tiles}");
    }

    fn covers(triangle: &[&FrameVertex], (x, y): (f32, f32)) -> bool {
        let side = |a: &FrameVertex, b: &FrameVertex| (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
        let sides = [side(triangle[0], triangle[1]), side(triangle[1], triangle[2]), side(triangle[2], triangle[0])];
        sides.iter().all(|&side| side >= 0.0) || sides.iter().all(|&side| side <= 0.0)
    }

    /// The corners of a mesh of upright rectangles, as God of War's.
    fn mesh(xs: &[f32], ys: &[f32]) -> Vec<[f32; 2]> {
        let cell = |x: &[f32], y: &[f32]| [[x[0], y[0]], [x[0], y[1]], [x[1], y[0]], [x[1], y[0]], [x[0], y[1]], [x[1], y[1]]];
        ys.windows(2).flat_map(|y| xs.windows(2).flat_map(move |x| cell(x, y))).collect()
    }

    #[test]
    fn a_mesh_without_gaps_covers_its_box() {
        let covered = |draw: Draw, corners: &[[f32; 2]]| {
            let mut frame = new_boxed_frame();
            push(&mut frame, None, Draw::default(), &corners[..3]); // (vertices before its own)
            let index = push(&mut frame, None, draw, corners);
            covered_box(&frame, &frame.draws()[index])
        };
        let pass = Draw { tests: test_flags::STENCIL_TEST | test_flags::DEPTH_WRITE_DISABLED, ..Default::default() };
        let whole = mesh(&[-4.0, 33.0, 59.0, 476.0], &[-2.0, 20.0, 270.0]);
        let known = Some([-4.0, -2.0, 476.0, 270.0]);
        assert_eq!(covered(pass, &whole), known);
        assert_eq!(covered(Draw { flags: draw_flags::CULL, ..pass }, &whole), known);
        assert_eq!(covered(Draw { flags: draw_flags::CULL | draw_flags::CULL_CCW, ..pass }, &whole), None); // culled
        assert_eq!(covered(pass, &mesh(&[1.0, 9.0], &[2.0, 5.0])), Some([1.0, 2.0, 9.0, 5.0]));
        assert_eq!(covered(pass, &mesh(&[1.0, 5.0, 9.0], &[2.0, 5.0])), Some([1.0, 2.0, 9.0, 5.0]));
        // Any corner moved, any rectangle missing.
        for corner in 0..whole.len() {
            for axis in 0..2 {
                let mut torn = whole.clone();
                torn[corner][axis] += 0.5;
                assert_eq!(covered(pass, &torn), None, "{corner} {axis}");
            }
        }
        let cells = whole.len() / 6;
        for gone in 0..cells {
            let mut torn = whole.clone();
            torn.drain(gone * 6..gone * 6 + 6);
            assert_eq!(covered(pass, &torn), None, "{gone}");
        }
        for test in [test_flags::ALPHA_TEST, test_flags::DEPTH_TEST, test_flags::COLOR_TEST, test_flags::LOGIC_OP] {
            assert_eq!(covered(Draw { tests: pass.tests | test, ..pass }, &whole), None);
        }
        assert_eq!(covered(Draw { transform: 1, ..pass }, &whole), None);
    }
}
