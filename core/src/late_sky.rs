//! What a frame draws before it clears the depth (a sky), after the opaque
//! world: only where that left it to be seen.
//!
//! God of War starts the screen with its sky, an opaque dome and a blended
//! cloud layer, clears every depth and draws the world. The world covers most
//! of the sky, but the GPU's hidden surface removal can't leave the sky out
//! there: the clouds and the shadows between the world's draws blend, and what
//! a blend reads is shaded first.
//!
//! So the draws before the clear (`sky`) go in behind the *stretch*, the draws
//! after it. A mark per pixel (GXM's stencil, which nothing else uses) says
//! whether an opaque draw has painted it since the clear, and the GPU drops
//! the sky's fragments there before it shades them. The order (`steps`):
//!
//! 1. The clear (`Pass::Clear`): takes all marks away.
//! 2. The stretch, in its order. *World* draws (no blending, every channel
//!    written, no test that reads the target; `Pass::World`) mark the pixels
//!    they paint. *Shades* (draws that write no depth, whatever else they do:
//!    shadows, smoke) are drawn only on marked pixels (`Pass::Shade`).
//!    *Coats* (`is_coat_of`) are drawn as ever.
//! 3. On the pixels without a mark (`Pass::Behind`): the sky, the clear once
//!    more, and the shades once more.
//!
//! The same picture, pixel by pixel, and the same depths:
//!
//! - A pixel painted in the end. After its last world fragment the same draws
//!   follow in the same order: that fragment had marked it. What was there
//!   before is gone, and which world fragments pass their depth test depends
//!   on the clear's depth and the world's, not on shades, coats or the sky.
//! - A pixel never painted. No world fragment passed there and no coat (see
//!   below), so step 3 draws everything that touched it, in the old order: the
//!   sky against the clear's depth, which is the one the screen started with
//!   (`find` asks for it), then the clear, then the shades. So nothing is
//!   assumed about the sky: it may test and write depth, blend, or overlap
//!   itself.
//!
//! A coat is the mesh of the world draw right before it once more, with
//! another texture (God of War's shore), tested "less or equal". Where one of its
//! fragments lies, that world draw had one of the same depth: it painted the
//! pixel, or one nearer than it had. So a coat finds painted pixels only and
//! writes the depth that is there. (On the Vita both must come from the same
//! vertex program: the display checks it.)

use core::ops::Range;

use crate::blend::{BLEND_ALPHA_ONLY, BLEND_ENABLED, BLEND_WRITES_ALPHA};
use crate::frame::{draw_flags, test_flags, Draw, Frame, FrameVertex, MAX_DRAWS};
use crate::hidden_draws::{colourless_depth_only, writes_depth, EDGE_SLACK};
use crate::vertex::VertexFormat;

/// World draws a stretch must have to be worth it.
const WORTH: u32 = 8;
/// Draws before the clear, at most.
const MOST_SKY: usize = 16;
/// Shades and coats of a stretch, at most. Each shade is drawn twice, and the
/// draws behind the first some hardly cover more: God of War's fight has 20 to
/// 28 shadows up to the last world draw that hides 0.5 % of its sky.
pub const MOST_APART: usize = 32;

const LESS_OR_EQUAL: u32 = test_flags::DEPTH_TEST | 5 << test_flags::DEPTH_FUNCTION_SHIFT;

/// What `find` found: draws `sky..clear` go in behind draw `place - 1`. `place` 0: they stay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LateSky {
    pub sky: u16,
    pub clear: u16,
    pub place: u16,
    /// The first `apart_count`: the draws of the stretch that aren't world,
    /// in order, a coat with `COAT`.
    apart: [u16; MOST_APART],
    apart_count: u16,
}

/// In `LateSky::apart`: a coat, not a shade.
const COAT: u16 = 1 << 15;
const _: () = assert!(MAX_DRAWS <= COAT as usize);

/// What a draw does with the marks (module comment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Nothing.
    Plain,
    Clear,
    World,
    Shade,
    Behind,
}

/// An opaque draw whose pixels don't depend on the target's. (Its stencil
/// may be written, whatever is there: God of War's world writes 64.)
fn is_world(frame: &Frame, draw: &Draw) -> bool {
    const READS: u32 = test_flags::LOGIC_OP | test_flags::COLOR_TEST;
    let only_writes = || match frame.stencil_state_of(draw) {
        Some(state) => state.test().is_none() && state.write().is_some(),
        None => draw.tests & test_flags::STENCIL_TEST == 0,
    };
    draw.blend & (BLEND_ENABLED | BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY) == BLEND_WRITES_ALPHA
        && draw.tests & READS == 0
        // (Untextured, an alpha test may be done by blending.)
        && (draw.tests & test_flags::ALPHA_TEST == 0 || draw.flags & draw_flags::TEXTURED != 0)
        && draw.flags & draw_flags::TARGET_FORMAT_MASK == 0
        && only_writes()
}

/// Whether `coat` draws the mesh of world draw `under` once more.
fn is_coat_of(frame: &Frame, coat: &Draw, under: &Draw) -> bool {
    // The state that decides which pixels a triangle covers and its depths.
    const FLAGS: u32 = draw_flags::RAW_VERTICES | draw_flags::RAW_SPRITES | draw_flags::RAW_PSP_RAM | draw_flags::INDEX_RUNS | draw_flags::CULL | draw_flags::CULL_CCW;
    const DEPTH: u32 = LESS_OR_EQUAL | 7 << test_flags::DEPTH_FUNCTION_SHIFT | test_flags::DEPTH_WRITE_DISABLED;
    let shape = |draw: &Draw| (draw.vertex_format, draw.index_count, draw.bones, draw.flags & FLAGS);
    let scissor = |draw: &Draw| (draw.scissor_left, draw.scissor_top, draw.scissor_right, draw.scissor_bottom);
    if shape(coat) != shape(under)
        || scissor(coat) != scissor(under)
        || coat.flags & draw_flags::RAW_VERTICES == 0
        || coat.tests & DEPTH != LESS_OR_EQUAL
        || under.tests & DEPTH != LESS_OR_EQUAL
        // Every fragment of the world draw that passes its depth test paints.
        || under.tests & (test_flags::ALPHA_TEST | test_flags::COLOR_TEST) != 0
        || coat.flags & draw_flags::TARGET_FORMAT_MASK != 0
        || !is_world(frame, under)
    {
        return false;
    }
    let (Some((object, camera)), Some((other, other_camera))) = (frame.raw_transform_of(coat), frame.raw_transform_of(under)) else {
        return false;
    };
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    same(object.world.as_flattened(), other.world.as_flattened())
        && (object.camera == other.camera
            || (same(camera.view.as_flattened(), other_camera.view.as_flattened())
                && same(camera.projection.as_flattened(), other_camera.projection.as_flattened())
                && same(&camera.viewport, &other_camera.viewport)
                && same(&camera.depth, &other_camera.depth)))
        && same_vertices(frame, coat, under)
}

/// Whether the corners of two raw draws alike have the same bytes, one by one:
/// read from the same place, or two copies of them in the raw arena.
fn same_vertices(frame: &Frame, a: &Draw, b: &Draw) -> bool {
    let (Some(stored), Some(other)) = (frame.stored_indices(a), frame.stored_indices(b)) else {
        return false;
    };
    if a.first_vertex == b.first_vertex && stored == other {
        return true;
    }
    if stored.len() != other.len() || a.flags & draw_flags::RAW_PSP_RAM != 0 {
        return false;
    }
    // Index runs (kind, count, first vertex) apart by the same distance all
    // along; a list or strip: vertex numbers.
    let runs = a.flags & draw_flags::INDEX_RUNS != 0;
    let is_vertex = |at: usize| !runs || at % 3 == 2;
    let Some(first) = (0..stored.len()).find(|&at| is_vertex(at)) else {
        return false;
    };
    let apart = other[first].wrapping_sub(stored[first]);
    let (mut low, mut end) = (u32::MAX, 0u32);
    for (at, (&number, &its)) in stored.iter().zip(other).enumerate() {
        if its != if is_vertex(at) { number.wrapping_add(apart) } else { number } {
            return false;
        }
        if is_vertex(at) {
            low = low.min(number as u32);
            end = end.max(number as u32 + if runs { stored[at - 1] as u32 } else { 1 });
        }
    }
    let (size, count) = (VertexFormat(a.vertex_format).layout().size as usize, end.saturating_sub(low) as usize);
    let bytes = |first_vertex: u32, low: u32| {
        let from = first_vertex as usize + low as usize * size;
        frame.raw_bytes().get(from..from + count * size)
    };
    low < end && bytes(a.first_vertex, low).is_some_and(|bytes_a| Some(bytes_a) == bytes(b.first_vertex, (low as u16).wrapping_add(apart) as u32))
}

/// The depth `draw` leaves on the whole screen and nothing else, if it is
/// such a clear.
fn clears_all_to(frame: &Frame, draw: &Draw) -> Option<f32> {
    let always = test_flags::DEPTH_TEST | 1 << test_flags::DEPTH_FUNCTION_SHIFT;
    if !colourless_depth_only(draw)
        || draw.tests & (always | 7 << test_flags::DEPTH_FUNCTION_SHIFT | test_flags::ALPHA_TEST) != always
        || draw.flags & draw_flags::CULL != 0
        || (draw.scissor_left, draw.scissor_top) != (0, 0)
        || draw.scissor_right < 479
        || draw.scissor_bottom < 271
    {
        return None;
    }
    rectangles_cover(frame.stored_list(draw)?, frame.vertices().get(draw.first_vertex as usize..)?)
}

/// The one depth of the triangles `list` counts in `vertices`, if they, two at
/// a time as rectangles split along a diagonal, cover the screen's 30 x 17
/// cells of 16 pixels, each cell inside one rectangle. (God of War's clear is
/// 270 rectangles of 16 x 32 pixels.)
fn rectangles_cover(list: &[u16], vertices: &[FrameVertex]) -> Option<f32> {
    const ALL: u32 = (1 << 30) - 1;
    let depth = vertices.get(*list.first()? as usize)?.z;
    let mut rows = [0u32; 17];
    for numbers in list.chunks_exact(6) {
        let mut corners = [[0.0f32; 2]; 6];
        let (mut low, mut high) = ([f32::MAX; 2], [f32::MIN; 2]);
        for (place, &number) in corners.iter_mut().zip(numbers) {
            let corner = vertices.get(number as usize)?;
            if corner.z.to_bits() != depth.to_bits() || corner.w != 1.0 {
                return None;
            }
            *place = [corner.x, corner.y];
            for axis in 0..2 {
                low[axis] = low[axis].min(place[axis]);
                high[axis] = high[axis].max(place[axis]);
            }
        }
        // Which corner of their box each is (x right: 1, y down: 2); each
        // triangle has three of the four, and the two lack opposite ones.
        let mut lacking = [0u32; 2];
        for (k, triangle) in corners.chunks_exact(3).enumerate() {
            let mut used = 0u32;
            for place in triangle {
                if (0..2).any(|axis| place[axis] != low[axis] && place[axis] != high[axis]) {
                    return None;
                }
                used |= 1 << ((place[0] == high[0]) as u32 | ((place[1] == high[1]) as u32) << 1);
            }
            if used.count_ones() != 3 {
                return None;
            }
            lacking[k] = (!used & 15).trailing_zeros();
        }
        if lacking[0] ^ lacking[1] != 3 {
            return None;
        }
        // The cells inside it, the screen's edge with some slack.
        let slack = EDGE_SLACK / 16.0;
        let cells = |low: f32, high: f32, most: usize| {
            let (low, high) = (low / 16.0, high / 16.0);
            let first = if low <= slack { 0 } else { -crate::ge_math::floor(-low) as usize };
            let end = if high >= most as f32 - slack { most } else { high.max(0.0) as usize };
            first..end.max(first)
        };
        let columns = cells(low[0], high[0], 30);
        let mask = if columns.start < 30 { ((1u64 << columns.end) - (1u64 << columns.start)) as u32 } else { 0 };
        for row in cells(low[1], high[1], 17) {
            if let Some(row) = rows.get_mut(row) {
                *row |= mask;
            }
        }
    }
    (list.len() % 6 == 0 && rows.iter().all(|row| *row == ALL)).then_some(depth)
}

impl LateSky {
    pub const NONE: LateSky = LateSky { sky: 0, clear: 0, place: 0, apart: [0; MOST_APART], apart_count: 0 };

    /// Where what `frame` draws into the screen before a clear of every depth
    /// can go: behind the last world draw of the stretch after it. `start`:
    /// the depth the screen's first scene starts with. `hidden`: draws left
    /// out. `coats`: whether the stretch may have some.
    pub fn find(&mut self, frame: &Frame, start: f32, hidden: &dyn Fn(usize) -> bool, coats: bool) {
        self.place = 0;
        let draws = frame.draws();
        let shown = |draw: &Draw| draw.framebuffer == frame.shown_framebuffer;
        let Some(sky) = draws.iter().position(shown) else {
            return;
        };
        let mut head = draws[sky..].iter().take(MOST_SKY + 1).take_while(|draw| shown(draw));
        let Some(clear) = head.position(colourless_depth_only).filter(|&count| count > 0).map(|count| sky + count) else {
            return;
        };
        if hidden(clear) || clears_all_to(frame, &draws[clear]).map(f32::to_bits) != Some(start.to_bits()) {
            return;
        }
        (self.sky, self.clear) = (sky as u16, clear as u16);
        let (mut world, mut apart) = (0, 0);
        for (index, draw) in draws.iter().enumerate().skip(clear + 1) {
            if !shown(draw) {
                break;
            }
            if is_world(frame, draw) {
                world += 1;
                if world >= WORTH {
                    (self.place, self.apart_count) = (index as u16 + 1, apart as u16);
                }
                continue;
            }
            let is_coat = writes_depth(draw);
            if apart == MOST_APART || (is_coat && !(coats && !hidden(index - 1) && is_coat_of(frame, draw, &draws[index - 1]))) {
                break;
            }
            self.apart[apart] = index as u16 | if is_coat { COAT } else { 0 };
            apart += 1;
        }
    }

    /// This, if the draws of `range` hold the sky and the whole stretch.
    pub fn within(&self, range: &Range<usize>) -> Option<&LateSky> {
        (self.place != 0 && range.start <= self.sky as usize && self.place as usize <= range.end).then_some(self)
    }

    /// The stretch's draws that aren't world, in order, and whether each is a
    /// coat.
    pub fn apart(&self) -> impl Iterator<Item = (usize, bool)> + '_ {
        self.apart[..self.apart_count as usize].iter().map(|&index| ((index & !COAT) as usize, index & COAT != 0))
    }
}

/// The draws of `range` in the order they are drawn, each with its pass.
pub fn steps(range: Range<usize>, late: Option<&LateSky>) -> Steps<'_> {
    static NONE: LateSky = LateSky::NONE;
    let (part, end) = match late {
        Some(late) => (Part::Before, late.sky as usize),
        None => (Part::After, range.end),
    };
    Steps { late: late.unwrap_or(&NONE), part, now: range.start..end, apart: 0, end: range.end }
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    /// The draws before the sky.
    Before,
    Stretch,
    /// The sky and the clear, behind it.
    Sky,
    /// Its shades, once more.
    Shades,
    /// All after it.
    After,
}

pub struct Steps<'a> {
    late: &'a LateSky,
    part: Part,
    now: Range<usize>,
    /// The next of `LateSky::apart`.
    apart: usize,
    end: usize,
}

impl Iterator for Steps<'_> {
    type Item = (usize, Pass);

    #[inline]
    fn next(&mut self) -> Option<(usize, Pass)> {
        loop {
            if let Some(index) = self.now.next() {
                return Some((index, if matches!(self.part, Part::Before | Part::After) { Pass::Plain } else { self.pass(index) }));
            }
            if !self.next_part() {
                return None;
            }
        }
    }
}

impl Steps<'_> {
    /// The next draws, if any are left.
    fn next_part(&mut self) -> bool {
        let late = self.late;
        let (clear, place) = (late.clear as usize, late.place as usize);
        (self.part, self.now) = match self.part {
            Part::Before => (Part::Stretch, clear..place),
            Part::Stretch => (Part::Sky, late.sky as usize..clear + 1),
            Part::Sky | Part::Shades => {
                if self.part == Part::Sky {
                    self.apart = 0;
                }
                match late.apart().enumerate().skip(self.apart).find(|(_, (_, coat))| !coat) {
                    Some((at, (shade, _))) => {
                        self.apart = at + 1;
                        (Part::Shades, shade..shade + 1)
                    }
                    None => (Part::After, place..self.end),
                }
            }
            Part::After => return false,
        };
        true
    }

    /// Draw `index`'s pass in the stretch or behind it.
    fn pass(&mut self, index: usize) -> Pass {
        if self.part != Part::Stretch {
            return Pass::Behind;
        }
        if index == self.late.clear as usize {
            return Pass::Clear;
        }
        let next = self.late.apart.get(self.apart).filter(|_| self.apart < self.late.apart_count as usize);
        match next {
            Some(&next) if (next & !COAT) as usize == index => {
                self.apart += 1;
                if next & COAT != 0 { Pass::Plain } else { Pass::Shade }
            }
            _ => Pass::World,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::{Blend, StencilState, BLEND_STENCIL_MASK, BLEND_STENCIL_SHIFT};
    use crate::frame::{new_boxed_frame, RawCamera, RawTransform};

    const SHOWN: u32 = 0x0408_c000;
    const TESTS: u32 = LESS_OR_EQUAL;

    fn world() -> Draw {
        Draw { framebuffer: SHOWN, tests: TESTS | test_flags::STENCIL_TEST, blend: BLEND_WRITES_ALPHA | 1 << BLEND_STENCIL_SHIFT, flags: draw_flags::TEXTURED, scissor_right: 479, scissor_bottom: 271, ..Default::default() }
    }

    fn shade() -> Draw {
        Draw { tests: TESTS | test_flags::DEPTH_WRITE_DISABLED, blend: 0x8000_0030, ..world() }
    }

    fn clear() -> Draw {
        Draw { tests: test_flags::DEPTH_TEST | 1 << test_flags::DEPTH_FUNCTION_SHIFT, blend: Blend::KEEP_COLOR.pack(), flags: 0, vertex_count: 6, index_count: 6, ..world() }
    }

    /// Mesh `number`, drawn with `transform`.
    fn mesh(number: u32, transform: u32) -> Draw {
        Draw { flags: draw_flags::TEXTURED | draw_flags::RAW_VERTICES, first_vertex: 64 * number, first_index: 6, index_count: 3, vertex_format: 0x1be, transform, ..world() }
    }

    fn coat(transform: u32) -> Draw {
        Draw { blend: 0x8000_0014, ..mesh(1, transform) }
    }

    /// Two sky draws, the clear, `rest`; the clear's depth 1.
    fn found_in(rest: &[Draw], start: f32, coats: bool) -> LateSky {
        let mut frame = new_boxed_frame();
        frame.shown_framebuffer = SHOWN;
        let draws = [&[world(), shade(), clear()], rest].concat();
        frame.draws[..draws.len()].copy_from_slice(&draws);
        frame.draw_count = draws.len() as u32;
        // State 1 writes 64, state 2 where 16 is.
        frame.stencil_states[..2].copy_from_slice(&[StencilState::new(None, Some(64)), StencilState::new(Some((2, 16, 255)), Some(64))]);
        frame.stencil_state_count = 2;
        let corner = |x, y| FrameVertex { x, y, z: 1.0, w: 1.0, ..Default::default() };
        frame.vertices[..4].copy_from_slice(&[corner(0.0, 0.0), corner(480.0, 0.0), corner(0.0, 272.0), corner(480.0, 272.0)]);
        frame.vertex_count = 4;
        frame.indices[..9].copy_from_slice(&[0, 1, 2, 2, 1, 3, 0, 1, 2]);
        frame.index_count = 9;
        // Transforms 1 and 2 are the same but for the fog; 3 is another.
        let camera = |x: f32, fog: f32| RawCamera { viewport: [x; 4], fog: [fog; 4], ..Default::default() };
        frame.raw_cameras[..3].copy_from_slice(&[camera(1.0, 0.0), camera(1.0, 1.0), camera(2.0, 0.0)]);
        frame.raw_camera_count = 3;
        for k in 0..3 {
            frame.raw_transforms[k] = RawTransform { camera: k as u16, ..Default::default() };
        }
        frame.raw_transform_count = 3;
        let mut late = LateSky::NONE;
        late.find(&frame, start, &|_| false, coats);
        assert!(late.place == 0 || (late.sky, late.clear) == (0, 2));
        late
    }

    fn found(rest: &[Draw]) -> u16 {
        found_in(rest, 1.0, true).place
    }

    #[test]
    fn it_goes_behind_the_last_world_draw() {
        let worlds = [world(); 8];
        assert_eq!(found(&worlds), 11);
        assert_eq!(found(&worlds[..7]), 0, "not worth it");
        // Shades between them, and behind them.
        let smoke = Draw { blend: 0x8000_0054, tests: 0, ..shade() };
        let mixed = [&worlds[..4], &[shade(); 3], &worlds[..4], &[smoke; 2]].concat();
        assert_eq!(found(&mixed), 14);
        let late = found_in(&mixed, 1.0, true);
        assert_eq!(late.apart().collect::<Vec<_>>(), [(7, false), (8, false), (9, false)]);
        // No more shades than there is room for.
        assert_eq!(found(&[&worlds[..], &[shade(); MOST_APART], &worlds].concat()), 11 + MOST_APART as u16 + 8);
        assert_eq!(found(&[&worlds[..], &[shade(); MOST_APART + 1], &worlds].concat()), 11);
        // The sky was tested against another depth than the clear's.
        assert_eq!(found_in(&worlds, 0.5, true).place, 0);
    }

    #[test]
    fn what_depends_on_the_target_ends_it() {
        let worlds = [world(); 8];
        for other in [
            Draw { blend: world().blend & !BLEND_WRITES_ALPHA, ..world() },
            Draw { blend: BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY, ..world() },
            Draw { blend: BLEND_WRITES_ALPHA | 2 << BLEND_STENCIL_SHIFT, ..world() }, // tests it
            Draw { blend: BLEND_WRITES_ALPHA, ..world() }, // a test not known
            Draw { tests: TESTS | test_flags::LOGIC_OP, ..world() },
            Draw { tests: TESTS | test_flags::ALPHA_TEST, flags: 0, ..world() },
            Draw { tests: TESTS, ..shade() }, // writes depth
            Draw { framebuffer: SHOWN + 0x1000, ..world() },
            clear(),
        ] {
            assert_eq!(found(&[&worlds[..], &[other], &worlds].concat()), 11, "{other:?}");
        }
        let tested = Draw { tests: TESTS | test_flags::ALPHA_TEST, ..world() };
        assert_eq!(found(&[&worlds[..], &[tested]].concat()), 12);
        // Without a stencil state: the alpha as it comes.
        let plain = Draw { tests: TESTS, blend: world().blend & !BLEND_STENCIL_MASK, ..world() };
        assert_eq!(found(&[plain; 9]), 12);
    }

    #[test]
    fn a_coat_draws_the_mesh_of_a_world_draw_again() {
        let worlds = [world(); 8];
        let with = |under: Draw, coat: Draw| [&worlds[..], &[under, coat], &worlds].concat();
        assert_eq!(found(&with(mesh(1, 1), coat(2))), 21);
        assert_eq!(found_in(&with(mesh(1, 1), coat(2)), 1.0, true).apart().collect::<Vec<_>>(), [(12, true)]);
        assert_eq!(found_in(&with(mesh(1, 1), coat(2)), 1.0, false).place, 12);
        for (under, coat) in [
            (mesh(2, 1), coat(2)),                                                            // another mesh
            (mesh(1, 1), coat(3)),                                                            // elsewhere
            (Draw { tests: TESTS | test_flags::ALPHA_TEST, ..mesh(1, 1) }, coat(2)),          // with holes
            (Draw { tests: TESTS | test_flags::DEPTH_WRITE_DISABLED, ..mesh(1, 1) }, coat(2)), // without its depth
            (Draw { scissor_right: 100, ..mesh(1, 1) }, coat(2)),
            (Draw { flags: mesh(1, 1).flags | draw_flags::CULL, ..mesh(1, 1) }, coat(2)),
            (mesh(1, 1), Draw { tests: test_flags::DEPTH_TEST | 1 << test_flags::DEPTH_FUNCTION_SHIFT, ..coat(2) }),
        ] {
            assert_eq!(found(&with(under, coat)), 12, "{under:?} {coat:?}");
        }
    }

    /// `late` with `apart` as given.
    fn made(sky: u16, clear: u16, place: u16, apart: &[u16]) -> LateSky {
        let mut late = LateSky { sky, clear, place, apart_count: apart.len() as u16, ..LateSky::NONE };
        late.apart[..apart.len()].copy_from_slice(apart);
        late
    }

    #[test]
    fn the_order_has_every_draw_once_and_the_shades_again() {
        use Pass::*;
        let late = made(1, 3, 8, &[5, 6 | COAT]);
        let order: Vec<_> = steps(0..9, late.within(&(0..9))).collect();
        assert_eq!(order, [(0, Plain), (3, Clear), (4, World), (5, Shade), (6, Plain), (7, World), (1, Behind), (2, Behind), (3, Behind), (5, Behind), (8, Plain)]);
        // As they come without it, or where a scene holds only a part.
        let plain = |range: Range<usize>| range.map(|index| (index, Plain)).collect::<Vec<_>>();
        assert_eq!(steps(2..9, None).collect::<Vec<_>>(), plain(2..9));
        assert_eq!(late.within(&(2..9)), None);
        assert_eq!(late.within(&(0..7)), None);
        assert_eq!(LateSky::NONE.within(&(0..9)), None);
    }

    /// What a draw is in `pixel`.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Is {
        /// Of the sky: writes depth, blends.
        Sky(bool, bool),
        Clear,
        World,
        Shade,
        Coat,
    }

    /// The clear's depth, and the scene's first.
    const FAR: u32 = 3;

    /// A pixel's colour and depth after the draws `is` in the order of
    /// `steps`. `at`: each draw's depth there (None: not covered). Colours are
    /// made of the draws' numbers.
    fn pixel(is: &[Is], at: &[Option<u32>], late: Option<&LateSky>) -> (u64, u32) {
        let (mut colour, mut depth, mut marked) = (7u64, FAR, true);
        for (index, pass) in steps(0..is.len(), late) {
            let Some(z) = at[index] else { continue };
            let allowed = match pass {
                Pass::Shade => marked,
                Pass::Behind => !marked,
                _ => true,
            };
            if !allowed || (is[index] != Is::Clear && z > depth) {
                continue;
            }
            match pass {
                Pass::Clear => marked = false,
                Pass::World => marked = true,
                _ => {}
            }
            let (writes, blends, paints) = match is[index] {
                Is::Sky(writes, blends) => (writes, blends, true),
                Is::Clear => (true, true, false),
                Is::World => (true, false, true),
                Is::Shade => (false, true, true),
                Is::Coat => (true, true, true),
            };
            if writes {
                depth = z;
            }
            if paints {
                colour = if blends { colour.wrapping_mul(31).wrapping_add(index as u64) } else { index as u64 + 1000 };
            }
        }
        (colour, depth)
    }

    #[test]
    fn every_pixel_comes_out_the_same() {
        use Is::*;
        let is = [Sky(true, false), Sky(false, true), Sky(true, true), Clear, World, Shade, World, Coat, Shade, Shade, World, World, Coat, World, Shade];
        let late = made(0, 3, 14, &[5, 7 | COAT, 8, 9, 12 | COAT]);
        let mut seed = 1u32;
        let mut random = |most: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 16) % most
        };
        let mut unpainted = 0;
        for _ in 0..50_000 {
            // (Few depths: many equal ones, the clear's too.)
            let sparse = 1 + random(6);
            let mut at: Vec<_> = is.iter().map(|_| (random(sparse + 1) == 0).then(|| random(FAR + 1))).collect();
            at[3] = Some(FAR);
            // The coats lie where the world draws 6 and 11 do.
            (at[7], at[12]) = (at[6], at[11]);
            assert_eq!(pixel(&is, &at, Some(&late)), pixel(&is, &at, None), "{at:?}");
            unpainted += [4, 6, 10, 11, 13].iter().all(|&world: &usize| at[world].is_none()) as u32;
        }
        assert!(unpainted > 1000, "{unpainted}");
    }

    #[test]
    fn a_clear_covers_the_screen_at_one_depth() {
        let corner = |x: f32, y: f32| FrameVertex { x, y, z: 0.25, w: 1.0, ..Default::default() };
        let strips = |width: f32, height: f32| {
            let mut vertices = Vec::new();
            for y in 0..(272.0 / height) as u32 {
                for x in 0..(480.0 / width) as u32 {
                    let (left, top) = (x as f32 * width, y as f32 * height);
                    vertices.extend([corner(left, top), corner(left + width, top), corner(left, top + height), corner(left, top + height), corner(left + width, top), corner(left + width, top + height)]);
                }
            }
            vertices
        };
        let list: Vec<u16> = (0..2000).collect();
        for (width, height) in [(16.0, 272.0), (480.0, 272.0), (32.0, 16.0)] {
            let mut vertices = strips(width, height);
            let count = vertices.len();
            assert_eq!(rectangles_cover(&list[..count], &vertices), Some(0.25), "{width}x{height}");
            assert_eq!(rectangles_cover(&list[..count - 6], &vertices), None);
            vertices[1].z = 0.5;
            assert_eq!(rectangles_cover(&list[..count], &vertices), None);
        }
        // Two triangles over the same half.
        let mut half = strips(480.0, 272.0);
        half[5] = half[0];
        assert_eq!(rectangles_cover(&list[..6], &half), None);
        assert_eq!(rectangles_cover(&[], &half), None);
    }
}
