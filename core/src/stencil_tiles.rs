//! Where a window tested against stencil marks shows, worked out per tile.
//!
//! Final Fantasy clears the stencil (the target's alpha), counts it up in the
//! rectangles of the windows on top, and draws the window below where the
//! count is not 1. That test needs the generic program that reads the target:
//! ~20 ns a fragment, ~4 for one it drops (5.2 of the menu frame's 16.8 ms of
//! GPU time), and the clear covers the whole screen (another 1.2).
//!
//! But every stencil value there comes from upright rectangles of one value,
//! so the display can know it: tile by tile (32 x 32 pixels of the target,
//! GXM's region clip), the part of the window in a tile passes as a whole,
//! fails as a whole, or an edge of a mark cuts it. Passing tiles are drawn by
//! the short program that blends the same way without the test, failing ones
//! not at all, cut ones as before (`Part`). All parts are the draw's own
//! triangles, so nothing is interpolated anew. Clears and marks of the stencil
//! alone are then drawn only in the tiles where a test still reads it
//! (`needed`).
//!
//! Exact because: a rectangle counts only with its edges on whole target
//! pixels and one alpha at its corners, so the GPU covers just the pixels
//! between its edges, once; anything else that writes the alpha makes the
//! stencil unknown until the next clear of the whole screen; unknown means
//! drawn as before. The alpha left unwritten is read by nobody: `needed` takes
//! no frame that blends with the target's alpha, the display none within
//! `blend::KEEP_TARGET_ALPHA_FRAMES` of one that read it in any way.

use core::sync::atomic::AtomicBool;

use crate::blend::{adds_alpha, reads_destination_alpha, StencilState, BLEND_ALPHA_ONLY, BLEND_ENABLED, BLEND_WRITES_ALPHA};
use crate::frame::{draw_flags, target_channel_bits, test_flags, wide_variant, Draw, Frame, FrameVertex, ReadVariant, ReadWay};
use crate::lit_tiles::{Tiles, COLUMNS, ROWS, TILE};

/// Debug `stenciltiles` (1, the default): windows tested against the stencil
/// drawn by tile. 0: whole, every pixel tested.
pub static STENCIL_TILES: AtomicBool = AtomicBool::new(true);

/// The program for the tiles that pass: the GE's normal blend, the target's
/// alpha kept, as the generic program that tests does it.
pub const UNTESTED: ReadVariant =
    ReadVariant::Fast { way: ReadWay::Normal, keep_alpha: true, dither: false, green6: false, fogless: false, wide: true, stencil_test: false };

/// Target pixels per PSP pixel, and a tile's side in them.
const SCALE: i32 = 2;
const SIDE: i32 = TILE as i32 * SCALE;

/// The tiles a draw is drawn in; nowhere else.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Part {
    /// By the draw's own program.
    pub as_is: Tiles,
    /// By `UNTESTED`: the stencil test passes there.
    pub untested: Tiles,
}

/// Left, top, right, bottom in target pixels.
type Pixels = [i32; 4];

#[derive(Clone, Copy, PartialEq)]
enum Change {
    Value(u8),
    Add(u8),
}

/// The stencil writes since it was last unknown or one value everywhere, in
/// order: more than Final Fantasy's frames have between two clears (3).
const MAX_WRITES: usize = 12;

#[derive(Clone, Copy)]
struct Stencil {
    writes: [(Pixels, Change); MAX_WRITES],
    count: usize,
}

impl Stencil {
    const UNKNOWN: Stencil = Stencil { writes: [([0; 4], Change::Value(0)); MAX_WRITES], count: 0 };

    /// The stencil of the shown framebuffer before draw `index`.
    fn before(frame: &Frame, index: usize) -> Stencil {
        let mut stencil = Self::UNKNOWN;
        frame.draws()[..index].iter().filter(|draw| draw.framebuffer == frame.shown_framebuffer).for_each(|draw| stencil.note(frame, draw));
        stencil
    }

    /// `draw` was drawn (with the target's alpha kept but where it is written).
    fn note(&mut self, frame: &Frame, draw: &Draw) {
        if draw.blend & BLEND_WRITES_ALPHA != 0 && self.add(frame, draw).is_none() {
            self.count = 0;
        }
    }

    /// The rectangles of a draw that writes the alpha. None: not known ones.
    fn add(&mut self, frame: &Frame, draw: &Draw) -> Option<()> {
        const TESTS: u32 = test_flags::DEPTH_TEST | test_flags::ALPHA_TEST | test_flags::COLOR_TEST | test_flags::LOGIC_OP;
        const ALWAYS: u32 = test_flags::DEPTH_TEST | 1 << test_flags::DEPTH_FUNCTION_SHIFT;
        let always = draw.tests & (TESTS | 7 << test_flags::DEPTH_FUNCTION_SHIFT) == ALWAYS;
        let as_is = draw.blend & (BLEND_ENABLED | BLEND_ALPHA_ONLY) != BLEND_ENABLED;
        if !plain(draw) || !(draw.tests & TESTS == 0 || always) || !as_is || frame.stencil_state_of(draw).is_some() {
            return None;
        }
        let mut corners = frame.draw_corners(draw);
        while let Some(first) = corners.next() {
            let mut quad = [*first; 6];
            for corner in &mut quad[1..] {
                *corner = *corners.next()?;
            }
            let (place, alpha) = rectangle(&quad, draw.flags)?;
            self.push(place, if adds_alpha(draw.blend) { Change::Add(alpha) } else { Change::Value(alpha) });
        }
        Some(())
    }

    fn push(&mut self, place: Pixels, change: Change) {
        let place = match self.writes[..self.count].last().filter(|last| last.1 == change).and_then(|last| joined(last.0, place)) {
            Some(both) => {
                self.count -= 1;
                both
            }
            None => place,
        };
        let whole = place[0] <= 0 && place[1] <= 0 && place[2] >= COLUMNS as i32 * SIDE && place[3] >= ROWS as i32 * SIDE;
        if self.count == MAX_WRITES || (whole && matches!(change, Change::Value(_))) {
            self.count = 0; // full: unknown before this one
        }
        self.writes[self.count] = (place, change);
        self.count += 1;
    }

    /// The tiles `state`'s test passes in, and those it must be done in, of a
    /// draw inside `bounds`.
    fn split(&self, bounds: Pixels, state: StencilState) -> Part {
        let mut part = Part::default();
        let writes = &self.writes[..self.count];
        // How a span lies to each write's: 0 apart from it, 1 inside, 2 cut.
        let relations = |axis: usize, tile: usize| {
            let (from, to) = (bounds[axis].max(tile as i32 * SIDE), bounds[axis + 2].min((tile as i32 + 1) * SIDE));
            (from < to).then(|| {
                writes.iter().rev().fold(0u32, |all, (place, _)| {
                    let (low, high) = (place[axis], place[axis + 2]);
                    all << 2 | if high <= from || low >= to { 0 } else if low <= from && high >= to { 1 } else { 2 }
                })
            })
        };
        let columns: [Option<u32>; COLUMNS] = core::array::from_fn(|x| relations(0, x));
        let mut above = None;
        for y in 0..ROWS {
            let Some(rows) = relations(1, y) else {
                continue;
            };
            let (as_is, untested) = match above.filter(|&(same, _)| same == rows) {
                Some((_, words)) => words,
                None => columns.iter().enumerate().fold((0, 0), |(as_is, untested), (x, columns)| match columns {
                    None => (as_is, untested),
                    Some(columns) => match value(writes, *columns, rows) {
                        None => (as_is | 1 << x, untested),
                        Some(stored) => (as_is, untested | (state.passes(stored) as u32) << x),
                    },
                }),
            };
            above = Some((rows, (as_is, untested)));
            part.as_is.set_row(y, as_is);
            part.untested.set_row(y, untested);
        }
        part
    }
}

/// The stencil where the writes lie as `columns` and `rows` say (two bits
/// each, `Stencil::split`). None: not one known value.
fn value(writes: &[(Pixels, Change)], columns: u32, rows: u32) -> Option<u8> {
    let mut value = None;
    for (at, (_, change)) in writes.iter().enumerate() {
        match (columns >> (2 * at) & 3, rows >> (2 * at) & 3) {
            (0, _) | (_, 0) => {}
            (1, 1) => {
                value = match *change {
                    Change::Value(value) => Some(value),
                    Change::Add(more) => value.map(|value: u8| value.saturating_add(more)),
                }
            }
            _ => value = None,
        }
    }
    value
}

/// An untextured screen-space draw into the whole 8888 screen.
fn plain(draw: &Draw) -> bool {
    const NOT: u32 = draw_flags::TEXTURED | draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES;
    draw.flags & NOT == 0
        && draw.transform == 0
        && target_channel_bits(draw.flags).is_none()
        && [draw.scissor_left, draw.scissor_top, draw.scissor_right, draw.scissor_bottom] == [0, 0, 479, 271]
}

/// The rectangle two triangles make, its edges on whole target pixels, and
/// its corners' alpha, if they have one and none is culled (`flags`).
fn rectangle(quad: &[FrameVertex; 6], flags: u32) -> Option<(Pixels, u8)> {
    let alpha = quad[0].color >> 24;
    let mut places = [[0i32; 2]; 6];
    let [mut left, mut top, mut right, mut bottom] = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    for (place, corner) in places.iter_mut().zip(quad) {
        let scaled = [corner.x * SCALE as f32, corner.y * SCALE as f32];
        *place = scaled.map(|at| at as i32);
        if place.map(|at| at as f32) != scaled || corner.color >> 24 != alpha {
            return None;
        }
        let [x, y] = *place;
        (left, top, right, bottom) = (left.min(x), top.min(y), right.max(x), bottom.max(y));
    }
    // Each triangle has three of the corners (bit 0: right, bit 1: bottom),
    // the two leave out opposite ones.
    let mut used = [0u8; 2];
    for (at, &[x, y]) in places.iter().enumerate() {
        if (x != left && x != right) || (y != top && y != bottom) {
            return None;
        }
        used[at / 3] |= 1 << ((x == right) as u8 | ((y == bottom) as u8) << 1);
    }
    if flags & draw_flags::CULL != 0 {
        // Which way round: the sign of the triangle's area (`CULL_CCW` keeps
        // those above 0), its factors' signs enough.
        let keeps = flags & draw_flags::CULL_CCW != 0;
        for triangle in places.chunks_exact(3) {
            let [[ax, ay], [bx, by], [cx, cy]] = [triangle[0], triangle[1], triangle[2]];
            let sign = |to: i32, from: i32| to.cmp(&from) as i32;
            if (sign(bx, ax) * sign(cy, ay) > sign(by, ay) * sign(cx, ax)) != keeps {
                return None;
            }
        }
    }
    let halves = matches!(used, [0b1110, 0b0111] | [0b0111, 0b1110] | [0b1101, 0b1011] | [0b1011, 0b1101]);
    halves.then_some(([left, top, right, bottom], alpha as u8))
}

/// Two rectangles that share a whole side, as one (the GPU leaves no gap
/// between them and draws no pixel twice).
fn joined(one: Pixels, other: Pixels) -> Option<Pixels> {
    let beside = one[1] == other[1] && one[3] == other[3] && one[2] == other[0];
    let below = one[0] == other[0] && one[2] == other[2] && one[3] == other[1];
    (beside || below).then_some([one[0], one[1], other[2], other[3]])
}

/// The parts of a draw that tests the stencil, `stencil` before it. None: not
/// one the display draws by tile.
fn parts(frame: &Frame, draw: &Draw, stencil: &Stencil) -> Option<Part> {
    let state = frame.stencil_state_of(draw).filter(|state| state.write().is_none() && !state.asks_for_exact_blends())?;
    if !plain(draw) || wide_variant(draw.flags, draw.blend, true) != Some(UNTESTED) {
        return None;
    }
    let mut bounds = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    for corner in frame.draw_corners(draw) {
        if !(corner.x.is_finite() && corner.y.is_finite()) {
            return None;
        }
        // Out to whole pixels (the casts cut toward 0).
        let (x, y) = ((corner.x * SCALE as f32) as i32, (corner.y * SCALE as f32) as i32);
        let out = |low: i32, at: i32, value: f32| (low.min(at.saturating_sub((value < 0.0) as i32)), at.saturating_add((at as f32 != value * SCALE as f32) as i32));
        let ((left, right), (top, bottom)) = (out(bounds[0], x, corner.x), out(bounds[1], y, corner.y));
        bounds = [left, top, bounds[2].max(right), bounds[3].max(bottom)];
    }
    Some(stencil.split(bounds, state))
}

/// The tiles in which the shown framebuffer's stencil tests read what `frame`
/// wrote there, if its tested draws go by tile (`part`) and nothing else in
/// it reads the target's alpha. For frames with a stencil test.
pub fn needed(frame: &Frame) -> Option<Tiles> {
    let mut stencil = Stencil::UNKNOWN;
    let mut needed = Tiles::NONE;
    for draw in frame.draws() {
        if reads_destination_alpha(draw.blend) {
            return None;
        }
        let tested = frame.tests_stencil_in(draw);
        if draw.framebuffer != frame.shown_framebuffer {
            if tested {
                return None;
            }
        } else if tested {
            needed.add(&parts(frame, draw, &stencil)?.as_is);
        } else {
            stencil.note(frame, draw);
        }
    }
    Some(needed)
}

/// The tiles draw `index` of `frame` is drawn in, with `needed`'s answer for
/// the frame: a window tested against the stencil, or a clear or mark of it.
/// None: any other draw, drawn whole.
pub fn part(frame: &Frame, index: usize, needed: &Tiles) -> Option<Part> {
    const ANY: u32 = test_flags::DEPTH_TEST | test_flags::ALPHA_TEST | test_flags::COLOR_TEST | test_flags::LOGIC_OP;
    let draw = frame.draws().get(index).filter(|draw| draw.framebuffer == frame.shown_framebuffer)?;
    if frame.tests_stencil_in(draw) {
        return parts(frame, draw, &Stencil::before(frame, index));
    }
    let writes_alone = draw.blend & (BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY) == BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY;
    (writes_alone && plain(draw) && draw.tests & ANY == 0 && frame.stencil_state_of(draw).is_none())
        .then_some(Part { as_is: *needed, untested: Tiles::NONE })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::{Blend, Factor, BLEND_COUNTS_UP, BLEND_STENCIL_SHIFT};
    use crate::frame::{ge_blend_term, new_boxed_frame};
    use crate::lit_tiles::TileRect;

    const SHOWN: u32 = 0x0400_0000;
    const CLEAR: u32 = BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY | BLEND_ENABLED | (Factor::One as u32) << 4;

    /// The game culls: a `quad` is the way round that stays.
    const CULLED: u32 = draw_flags::CULL | draw_flags::CULL_CCW;

    /// Final Fantasy's test: the stencil's low four bits are not 1.
    fn not_one() -> StencilState {
        StencilState::new(Some((3, 1, 0x0F)), None).ops_left_out()
    }

    fn quad([left, top, right, bottom]: [f32; 4], alpha: u32) -> [FrameVertex; 6] {
        let at = |x, y| FrameVertex { x, y, w: 1.0, color: alpha << 24, ..Default::default() };
        [at(left, top), at(right, top), at(right, bottom), at(left, top), at(right, bottom), at(left, bottom)]
    }

    fn push(frame: &mut Frame, draw: Draw, corners: &[FrameVertex]) {
        let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
        for corner in corners {
            frame.add_corner(first_vertex, *corner).unwrap();
        }
        // (Kept apart from the draw before it: merged draws have one index.)
        let fog_color = frame.draws().len() as u32;
        frame.finish_draw(Draw { first_vertex, first_index, framebuffer: SHOWN, scissor_right: 479, scissor_bottom: 271, fog_color, ..draw });
    }

    fn window(frame: &mut Frame, state: StencilState, corners: &[FrameVertex]) {
        let index = frame.split().1.add_stencil_state(state).unwrap() as u32;
        push(frame, Draw { blend: Blend::ALPHA.pack() | (index + 1) << BLEND_STENCIL_SHIFT, tests: 0x24, flags: CULLED, ..Default::default() }, corners);
    }

    /// A clear of the stencil alone as Final Fantasy's: strips 32 wide.
    fn clear(frame: &mut Frame, value: u32) {
        let strips: Vec<_> = (0..16).flat_map(|x| quad([32.0 * x as f32, 0.0, 32.0 * (x + 1) as f32, 272.0], value)).collect();
        push(frame, Draw { blend: CLEAR, ..Default::default() }, &strips);
    }

    fn mark(frame: &mut Frame, places: &[[f32; 4]]) {
        let corners: Vec<_> = places.iter().flat_map(|&place| quad(place, 1)).collect();
        push(frame, Draw { blend: BLEND_COUNTS_UP, tests: 0xFFFF_2024, flags: CULLED, ..Default::default() }, &corners);
    }

    fn rects(tiles: Tiles) -> Vec<TileRect> {
        tiles.rects().collect()
    }

    /// The menu: the windows on the right are marked, the one below is drawn
    /// left of them. One column of tiles is cut by the marks' edge (x 306).
    #[test]
    fn the_menu_window_is_tested_in_one_column_of_tiles() {
        let mut frame = new_boxed_frame();
        clear(&mut frame, 0);
        mark(&mut frame, &[[306.0, 22.0, 442.0, 250.0]]);
        window(&mut frame, not_one(), &quad([38.0, 22.0, 442.0, 250.0], 0xCF));
        frame.shown_framebuffer = SHOWN;
        let needed = needed(&frame).unwrap();
        assert_eq!(rects(needed), [TileRect { x: 19, y: 1, width: 1, height: 15 }]);
        let drawn = part(&frame, 2, &needed).unwrap();
        assert_eq!(drawn.as_is, needed);
        assert_eq!(rects(drawn.untested), [TileRect { x: 2, y: 1, width: 17, height: 15 }]);
        for stencil_draw in [0, 1] {
            assert_eq!(part(&frame, stencil_draw, &needed), Some(Part { as_is: needed, untested: Tiles::NONE }));
        }
    }

    /// What the display must not do by tile, and what makes the stencil
    /// unknown: the window is then tested everywhere.
    #[test]
    fn other_draws_are_left_as_they_are() {
        const WINDOW: [f32; 4] = [0.0, 0.0, 480.0, 272.0];
        let frame_of = |state: StencilState, between: &dyn Fn(&mut Frame)| {
            let mut frame = new_boxed_frame();
            frame.shown_framebuffer = SHOWN;
            clear(&mut frame, 0);
            between(&mut frame);
            window(&mut frame, state, &quad(WINDOW, 0xCF));
            frame
        };
        assert_eq!(needed(&frame_of(not_one(), &|_| {})), Some(Tiles::NONE));
        // God of War's and Kenka Bancho's tests ask for exact blends: whole.
        assert_eq!(needed(&frame_of(StencilState::new(Some((3, 1, 0x0F)), None), &|_| {})), None);
        // A blend with the target's alpha reads it everywhere.
        let glow = Blend { destination: Factor::OneMinusDestinationAlpha, ..Blend::ALPHA }.pack();
        assert_eq!(needed(&frame_of(not_one(), &|frame| push(frame, Draw { blend: glow, ..Default::default() }, &quad(WINDOW, 9)))), None);
        // Writes of unknown place or value.
        let unknown: [(Draw, Vec<FrameVertex>); 8] = [
            (Draw { blend: CLEAR, flags: draw_flags::CULL, ..Default::default() }, quad(WINDOW, 0).to_vec()),
            (Draw { blend: CLEAR, ..Default::default() }, quad(WINDOW, 0)[..3].to_vec()),
            (Draw { blend: CLEAR, ..Default::default() }, quad([0.0, 0.0, 9.25, 9.0], 0).to_vec()),
            (Draw { blend: CLEAR, flags: draw_flags::TEXTURED, ..Default::default() }, quad(WINDOW, 0).to_vec()),
            (Draw { blend: CLEAR, transform: 1, ..Default::default() }, quad(WINDOW, 0).to_vec()),
            (Draw { blend: CLEAR, tests: test_flags::ALPHA_TEST, ..Default::default() }, quad(WINDOW, 0).to_vec()),
            (Draw { blend: Blend::ALPHA.pack() | BLEND_WRITES_ALPHA, ..Default::default() }, quad(WINDOW, 0).to_vec()),
            (Draw { blend: CLEAR, ..Default::default() }, [&quad(WINDOW, 0)[..5], &quad(WINDOW, 7)[5..]].concat()),
        ];
        for (draw, corners) in unknown {
            let frame = frame_of(not_one(), &|frame| push(frame, draw, &corners));
            assert_eq!(needed(&frame), Some(Tiles::ALL), "{draw:?}");
        }
        // Text between them keeps the alpha.
        let text = Draw { blend: Blend::ALPHA.pack(), flags: draw_flags::TEXTURED, ..Default::default() };
        assert_eq!(needed(&frame_of(not_one(), &|frame| push(frame, text, &quad([3.3, 4.4, 9.0, 9.0], 9)))), Some(Tiles::NONE));
    }

    /// Any frame of clears, marks, unknown writes and tested windows: at every
    /// pixel looked at the same windows are drawn, by tile or whole.
    #[test]
    fn by_tile_every_pixel_gets_the_same_windows() {
        let mut seed = 1u32;
        let mut random = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % below
        };
        let (mut untested, mut left_out, mut cut) = (0, 0, 0);
        for _ in 0..400 {
            let mut frame = new_boxed_frame();
            frame.shown_framebuffer = SHOWN;
            for _ in 0..3 + random(14) {
                let mut place = [random(960), random(544), random(960), random(544)].map(|at| at as f32 / 2.0);
                if random(3) == 0 {
                    place = place.map(|at| (at / 16.0).round() * 16.0); // on tile edges
                }
                let place = [place[0].min(place[2]), place[1].min(place[3]), place[0].max(place[2]) + 0.5, place[1].max(place[3]) + 0.5];
                match random(12) {
                    0 | 1 => clear(&mut frame, random(3)),
                    2..=5 => mark(&mut frame, &[place]),
                    6 => push(&mut frame, Draw { blend: CLEAR, ..Default::default() }, &quad(place, random(4))),
                    7 => push(&mut frame, Draw { blend: BLEND_WRITES_ALPHA, tests: 0x102, ..Default::default() }, &quad(place, random(4))),
                    8 if random(3) == 0 => push(&mut frame, Draw { blend: CLEAR, ..Default::default() }, &quad(place, random(4))[..3]),
                    _ => {
                        let state = StencilState::new(Some((random(8), random(3) as u8, [0x0F, 0xFF, 1][random(3) as usize])), None);
                        window(&mut frame, state.ops_left_out(), &quad(place, 0xCF));
                    }
                }
            }
            if !frame.tests_stencil() {
                continue;
            }
            let needed = needed(&frame).expect("every window can go by tile");
            let parts: Vec<_> = (0..frame.draws().len()).map(|index| part(&frame, index, &needed)).collect();
            for _ in 0..600 {
                let (x, y) = (random(960), random(544));
                let at = (x as f32 / 2.0 + 0.25, y as f32 / 2.0 + 0.25);
                let marked = |tiles: &Tiles| rects(*tiles).iter().any(|r| (r.x..r.x + r.width).contains(&(x as usize / 32)) && (r.y..r.y + r.height).contains(&(y as usize / 32)));
                // (What was there before the frame: the same for both.)
                let (mut whole, mut tiled) = (2u8, 2u8);
                for (draw, part) in frame.draws().iter().zip(&parts) {
                    let covered = frame.draw_corners(draw).collect::<Vec<_>>().chunks(3).any(|triangle| covers(triangle, at));
                    if !covered {
                        continue;
                    }
                    let alpha = (frame.draw_corners(draw).next().unwrap().color >> 24) as u8;
                    let write = |stored: &mut u8| *stored = if adds_alpha(draw.blend) { stored.saturating_add(alpha) } else { alpha };
                    match (frame.stencil_state_of(draw), part) {
                        (Some(state), Some(part)) => {
                            let (as_is, free) = (marked(&part.as_is), marked(&part.untested));
                            assert!(!(as_is && free));
                            assert_eq!(state.passes(whole), free || (as_is && state.passes(tiled)), "{draw:?} at {at:?}");
                            (untested, left_out, cut) = (untested + free as u32, left_out + !(free || as_is) as u32, cut + as_is as u32);
                        }
                        (None, part) => {
                            write(&mut whole);
                            if part.is_none_or(|part| marked(&part.as_is)) {
                                write(&mut tiled);
                            }
                        }
                        (Some(_), None) => panic!("a window drawn whole"),
                    }
                }
            }
        }
        assert!(untested > 1000 && left_out > 1000 && cut > 1000, "{untested} {left_out} {cut}");
    }

    fn covers(triangle: &[&FrameVertex], (x, y): (f32, f32)) -> bool {
        let side = |a: &FrameVertex, b: &FrameVertex| (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
        let sides = [side(triangle[0], triangle[1]), side(triangle[1], triangle[2]), side(triangle[2], triangle[0])];
        sides.iter().all(|&side| side >= 0.0) || sides.iter().all(|&side| side <= 0.0)
    }

    /// The program for the passing tiles (nativeres_color_read_normalwidekeep_f.cg:
    /// one floor, the last one left to the conversion to bytes) gives what the
    /// generic one does (a floor per term), for every color, alpha and target.
    #[test]
    fn both_programs_blend_alike() {
        for a in 0..256u32 {
            let k = [a as f32 * (-1.0 / 256.0) - 1.0 / 512.0, a as f32 * (-1.0 / 256.0) + 511.0 / 512.0, a as f32 * (-1.0 / 512.0) - 1025.0 / 1024.0, a as f32 * (-1.0 / 512.0) - 1.0 / 1024.0];
            for c in 0..256u32 {
                let source = (c as f32 * k[0] + k[3]).floor();
                for d in 0..256u32 {
                    let value = ((d as f32 * k[1] + k[2]) - source).round_ties_even().clamp(0.0, 255.0) as u32;
                    assert_eq!(value, ge_blend_term(c, a) + ge_blend_term(d, 255 - a), "{c} {a} {d}");
                }
            }
        }
    }
}
