//! The part of the screen a later draw paints over, left out of the draws
//! before it.
//!
//! Need for Speed Underground Rivals draws its race settings as a panel over
//! the whole menu page it was opened from: the garage, the car and the page's
//! blended layers, 388 draws and 22 of the frame's 37 ms of GPU time, of which
//! next to nothing shows. No draw is hidden as a whole (core `hidden_draws`):
//! the panel leaves a border free, and the page's speedometer needle lies
//! nearer than it, so its tip stays in front. But the panel covers most of the
//! screen's tiles.
//!
//! A *cover* is a draw into the shown framebuffer of screen-space rectangles at
//! one depth whose fragments have alpha 255 (so a normal blend gives the
//! source; of a texture with a transparent rim: where the draw samples its
//! opaque box, `texture::opaque_box`), that writes colour, alpha and depth.
//! Where its depth test surely
//! passes, the pixel after it depends on nothing drawn there before: not the
//! colour, not the alpha (the PSP's stencil), not the depth. The draws before
//! it need not be shaded there. The display keeps them out by their own depth
//! tests: over the *hole*, a rectangle of whole tiles (GXM's region clip works
//! by them, but can only draw inside a rectangle, not around it), it writes a
//! depth they fail against (`Cover::barrier`), again after each that writes
//! depth "always", and the reset's depth right before the cover. Nothing
//! changes outside the hole; a draw that gets past the barrier is painted over.
//!
//! Where its depth test surely passes: looking back from the cover to the last
//! draw that wrote one depth over the whole screen whatever was there (the
//! *reset*, drawn whole: the cover is tested against it), it passes over the
//! reset's depth and over every depth written since, or the tiles around the
//! draw that wrote it stay out of the hole. A depth writer of unknown place or
//! depth (3D) since the reset: no hole. An equal depth it passes over ("<=")
//! only if that was written by upright rectangles: across a turned one the
//! GPU's depth is off by a hair (the needle has the panel's depth; on the PSP,
//! with its 16-bit depths, the panel covers it).
//!
//! Draws that another one reads before the cover comes are drawn whole too: all
//! up to the last one that samples the screen, or tests the screen's depth from
//! another framebuffer (`offscreen::shares_screen_depth`).

use core::sync::atomic::AtomicBool;

use crate::frame::{draw_flags, test_flags, Draw, Frame, FrameVertex};
use crate::hidden_draws::{keeps_every_fragment, overwrites_every_depth, replaces_pixels, surely_passes, writes_depth};
use crate::lit_tiles::{TileRect, Tiles, COLUMNS, ROWS};
use crate::offscreen;
use crate::opaque_source::samples_only_rows;
use crate::texture::OpaqueBox;

/// Debug `coveredtiles` (1, the default): draws are kept out of the tiles a
/// later one covers. 0: drawn whole.
pub static COVERED_TILES: AtomicBool = AtomicBool::new(true);

/// A draw that covers part of the screen, and whom it covers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cover {
    /// The covering draw.
    pub draw: usize,
    /// The first draw painted over unread (those before it are read).
    pub first: usize,
    /// The draw whose depth the cover is tested against: drawn whole.
    pub reset: usize,
    /// That depth (0..1).
    pub reset_depth: f32,
    /// The tiles in which nothing before the cover shows.
    pub hole: TileRect,
    /// The depth that keeps draws out of them: the nearest to the cover's test
    /// (theirs is the same way round).
    pub barrier: f32,
}

impl Cover {
    /// True if what draw `index` (into the shown framebuffer) draws in the hole
    /// is painted over, unread.
    pub fn covers(&self, index: usize) -> bool {
        (self.first..self.draw).contains(&index) && index != self.reset
    }
}

/// Holes smaller than a fifth of the screen are not worth it.
const LEAST_TILES: usize = COLUMNS * ROWS / 5;

/// Draws looked at from the last that may be a cover back, at most.
const LOOK_BACK: usize = 64;

/// Corners of a cover, at most: a few rectangles side by side.
pub const MAX_CORNERS: usize = 48;

/// Corners of the depth writers between reset and cover, at most in all.
const MAX_WRITER_CORNERS: usize = 4096;

/// The last cover of `frame`, if one is near `Frame::occluders_end`.
/// `texture_rows`: as for `hidden_draws::find`; `texture_box`: of a texture not
/// opaque throughout, the box that is (`texture::opaque_box`).
pub fn find(frame: &Frame, texture_rows: &dyn Fn(usize) -> u16, texture_box: &dyn Fn(usize) -> OpaqueBox) -> Option<Cover> {
    let end = (frame.occluders_end as usize).min(frame.draws().len());
    (end.saturating_sub(LOOK_BACK)..end).rev().find_map(|index| cover_at(frame, index, texture_rows, texture_box))
}

/// The corners of `draw` (screen-space vertices) in `room`, if it has no more
/// than `MAX_CORNERS`.
fn few_corners<'a>(frame: &Frame, draw: &Draw, room: &'a mut [FrameVertex; MAX_CORNERS]) -> Option<&'a [FrameVertex]> {
    if frame.draw_index_count(draw) as usize > MAX_CORNERS {
        return None;
    }
    let mut count = 0;
    for (to, corner) in room.iter_mut().zip(frame.draw_corners(draw)) {
        *to = *corner;
        count += 1;
    }
    Some(&room[..count])
}

fn cover_at(frame: &Frame, index: usize, texture_rows: &dyn Fn(usize) -> u16, texture_box: &dyn Fn(usize) -> OpaqueBox) -> Option<Cover> {
    let draws = frame.draws();
    let draw = &draws[index];
    if draw.framebuffer != frame.shown_framebuffer || !replaces_pixels(draw) || !writes_depth(draw) || !screen_space(draw) {
        return None;
    }
    let mut room = [FrameVertex::default(); MAX_CORNERS];
    let corners = few_corners(frame, draw, &mut room)?;
    let z = corners.first()?.z;
    if !corners.iter().all(|corner| corner.z.to_bits() == z.to_bits() && corner.color >> 24 == 0xFF) {
        return None;
    }
    let mut covered = rectangle_tiles(corners, opaque_up_to(frame, draw, corners, texture_rows, texture_box)?);
    if (covered.count() as usize) < LEAST_TILES {
        return None;
    }
    let (reset, reset_depth) = last_reset(frame, index, z, &mut covered, texture_rows)?;
    let hole = covered.largest_rect().filter(|hole| hole.width * hole.height >= LEAST_TILES)?;
    let first = draws[..index].iter().rposition(|draw| reads_screen(frame, draw)).map_or(0, |reader| reader + 1);
    // The Vita's stencil is not the target's alpha: a test keeps what it did.
    let stencil = draws[first..index].iter().any(|draw| draw.framebuffer == frame.shown_framebuffer && draw.tests & test_flags::STENCIL_TEST != 0);
    // Greater is nearer: a barrier of 1 stops "greater" tests, 0 "less" ones.
    let barrier = if (draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 7 >= 6 { 1.0 } else { 0.0 };
    (!stencil && first < index).then_some(Cover { draw: index, first, reset, reset_depth, hole, barrier })
}

/// The texture coordinates up to which `draw` samples only texels of alpha 255.
/// None: nowhere known.
fn opaque_up_to(frame: &Frame, draw: &Draw, corners: &[FrameVertex], texture_rows: &dyn Fn(usize) -> u16, texture_box: &dyn Fn(usize) -> OpaqueBox) -> Option<[f32; 2]> {
    const ANY: [f32; 2] = [f32::INFINITY; 2];
    if draw.flags & draw_flags::TEXTURED == 0 {
        return Some(ANY);
    }
    let index = draw.texture as usize;
    let texture = frame.textures().get(index)?;
    if samples_only_rows(corners, draw.flags, texture.height, texture_rows(index)) {
        return Some(ANY);
    }
    let opaque = texture_box(index);
    let clamped = draw.flags & draw_flags::CLAMP_U != 0 && draw.flags & draw_flags::CLAMP_V != 0;
    if opaque == OpaqueBox::NONE || !clamped || draw.flags & draw_flags::MIPS != 0 {
        return None;
    }
    // A bilinear sample reads up to half a texel further; an eighth for the
    // GPU's rounding (`opaque_source::last_sampled_row`: a sixteenth).
    let limit = |texels: u32, size: u16| (texels as f32 - 0.625) / size as f32;
    Some([limit(opaque.columns(), texture.width), limit(opaque.rows(), texture.height)])
}

/// Screen-space vertices the frame holds (not raw, cached or model space).
fn screen_space(draw: &Draw) -> bool {
    draw.flags & (draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES) == 0 && draw.transform == 0
}

/// True if `draw` needs the screen as it is then: it samples its colours, or
/// tests its depths from another framebuffer.
fn reads_screen(frame: &Frame, draw: &Draw) -> bool {
    let shown = frame.shown_framebuffer;
    let depth_function = (draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 7;
    (draw.framebuffer != shown && draw.tests & test_flags::DEPTH_TEST != 0 && depth_function > 1)
        || (draw.flags & draw_flags::TEXTURED != 0
            && frame.textures().get(draw.texture as usize).is_none_or(|texture| offscreen::reads_framebuffer(texture, shown)))
}

/// The last draw before `cover` (at depth `z`) that wrote one depth over the
/// whole screen, and that depth, if the cover passes over it; tiles in which the cover may
/// fail over a depth written since are taken out of `covered`. None: such
/// depths are not known, or in another scene.
fn last_reset(frame: &Frame, cover: usize, z: f32, covered: &mut Tiles, texture_rows: &dyn Fn(usize) -> u16) -> Option<(usize, f32)> {
    let draws = frame.draws();
    let function = (draws[cover].tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 7;
    let mut nearer = Tiles::NONE;
    let mut corners_left = MAX_WRITER_CORNERS;
    for index in (0..cover).rev() {
        let draw = &draws[index];
        if draw.framebuffer != frame.shown_framebuffer {
            return None;
        }
        if !writes_depth(draw) {
            continue;
        }
        if !screen_space(draw) {
            return None;
        }
        corners_left = corners_left.checked_sub(frame.draw_index_count(draw) as usize)?;
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        let mut upright = true;
        let mut triangle = [FrameVertex::default(); 3];
        for (number, corner) in frame.draw_corners(draw).enumerate() {
            triangle[number % 3] = *corner;
            if number % 3 == 2 {
                upright &= is_upright(&triangle);
            }
            if !(corner.x.is_finite() && corner.y.is_finite() && corner.z.is_finite()) {
                return None;
            }
            (low, high) = (low.min(corner.z), high.max(corner.z));
            bounds = [bounds[0].min(corner.x), bounds[1].min(corner.y), bounds[2].max(corner.x), bounds[3].max(corner.y)];
        }
        if low > high {
            continue; // no corners
        }
        // Between two depths it passes over, it passes ("equal" and "not
        // equal": only where there is one).
        let passes = surely_passes(function, z, low)
            && surely_passes(function, z, high)
            && (low == high || function == 1 || function >= 4)
            && (upright || function == 1 || (low != z && high != z));
        if low == high && is_reset(frame, draw, texture_rows) {
            *covered = covered.without(&nearer);
            return passes.then_some((index, low));
        }
        if !passes {
            nearer.add_box(bounds);
        }
    }
    None
}

/// True if `draw` writes its depths over the whole screen whatever was there.
fn is_reset(frame: &Frame, draw: &Draw, texture_rows: &dyn Fn(usize) -> u16) -> bool {
    let mut room = [FrameVertex::default(); MAX_CORNERS];
    let corners = few_corners(frame, draw, &mut room);
    corners.is_some() && overwrites_every_depth(draw, corners, keeps_every_fragment(frame, draw, corners, texture_rows))
}

/// Rectangles a cover's corners are put together to, at most.
const MAX_RECTANGLES: usize = MAX_CORNERS / 6;

/// The tiles wholly inside the rectangles `corners` (three per triangle) draw:
/// each two triangles in a row (but for degenerate ones) that split an upright
/// rectangle along a diagonal. Rectangles that share a whole side count as
/// one (the GPU leaves no gap between them). Of each only the part with texture
/// coordinates up to `limit`. Anything else: no tiles.
fn rectangle_tiles(corners: &[FrameVertex], limit: [f32; 2]) -> Tiles {
    let mut rectangles = [[0.0f32; 4]; MAX_RECTANGLES];
    let mut count = 0;
    let mut half: Option<([f32; 4], u8, &[FrameVertex])> = None;
    for triangle in corners.chunks_exact(3) {
        if is_flat(triangle) {
            continue;
        }
        let Some((bounds, left_out)) = rectangle_half(triangle) else {
            return Tiles::NONE;
        };
        half = match half {
            None => Some((bounds, left_out, triangle)),
            // The other half leaves out the opposite corner.
            Some((other, other_left_out, first)) if other == bounds && other_left_out ^ left_out == 2 => {
                let (Some(place), Some(bounds)) = (rectangles.get_mut(count), part_up_to(bounds, first, triangle, limit)) else {
                    return Tiles::NONE;
                };
                *place = bounds;
                count += 1;
                None
            }
            Some(_) => return Tiles::NONE,
        };
    }
    if half.is_some() {
        return Tiles::NONE;
    }
    while let Some((a, b, joined)) = joined_pair(&rectangles[..count]) {
        rectangles[a] = joined;
        count -= 1;
        rectangles[b] = rectangles[count];
    }
    let mut tiles = Tiles::NONE;
    rectangles[..count].iter().for_each(|&rectangle| tiles.add_inside(rectangle));
    tiles
}

/// True if a triangle's corners lie on the corners of its bounds, but for an
/// eighth of a pixel: NFS's window frames are tiles turned by quarters, with
/// the turn's rounding (0.05 pixel over 100).
fn is_upright(triangle: &[FrameVertex; 3]) -> bool {
    let on_a_side = |place: fn(&FrameVertex) -> f32| {
        let [a, b, c] = [0, 1, 2].map(|corner| place(&triangle[corner]));
        let (low, high) = (a.min(b).min(c), a.max(b).max(c));
        [a, b, c].iter().all(|value| value - low <= 0.125 || high - value <= 0.125)
    };
    on_a_side(|corner| corner.x) && on_a_side(|corner| corner.y)
}

/// True if a triangle has no area.
fn is_flat(triangle: &[FrameVertex]) -> bool {
    (triangle[1].x - triangle[0].x) * (triangle[2].y - triangle[0].y) == (triangle[2].x - triangle[0].x) * (triangle[1].y - triangle[0].y)
}

/// The bounds of a triangle with its corners on three corners of them, and
/// the corner left out (0 to 3, clockwise from the top left).
fn rectangle_half(triangle: &[FrameVertex]) -> Option<([f32; 4], u8)> {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for corner in triangle {
        if !(corner.x.is_finite() && corner.y.is_finite()) {
            return None;
        }
        (x0, y0, x1, y1) = (x0.min(corner.x), y0.min(corner.y), x1.max(corner.x), y1.max(corner.y));
    }
    let mut used = 0u8;
    for corner in triangle {
        let (right, bottom) = (corner.x == x1, corner.y == y1);
        if !(right || corner.x == x0) || !(bottom || corner.y == y0) {
            return None;
        }
        used |= 1 << match (right, bottom) {
            (false, false) => 0,
            (true, false) => 1,
            (true, true) => 2,
            (false, true) => 3,
        };
    }
    (used.count_ones() == 3).then(|| ([x0, y0, x1, y1], (!used & 0xF).trailing_zeros() as u8))
}

/// The part of the rectangle `bounds`, drawn as two triangles, whose texture
/// coordinates are at most `limit`. None: they don't run along its sides, or
/// grow the other way past it.
fn part_up_to(bounds: [f32; 4], first: &[FrameVertex], second: &[FrameVertex], limit: [f32; 2]) -> Option<[f32; 4]> {
    if limit == [f32::INFINITY; 2] {
        return Some(bounds);
    }
    let mut part = bounds;
    let place: [fn(&FrameVertex) -> (f32, f32); 2] = [|corner| (corner.x, corner.u), |corner| (corner.y, corner.v)];
    for (axis, place) in place.iter().enumerate() {
        let (low, high) = (bounds[axis], bounds[axis + 2]);
        let corners = || first.iter().chain(second).map(place);
        // The coordinate at each side: the same at all its corners.
        let at = |side: f32| {
            let (_, value) = corners().find(|&(at, _)| at == side)?;
            corners().all(|(at, other)| at != side || other == value).then_some(value)
        };
        let (from, to) = (at(low)?, at(high)?);
        if from > limit[axis] {
            return None;
        }
        if to > limit[axis] {
            part[axis + 2] = low + (high - low) * ((limit[axis] - from) / (to - from));
        } else if !(to <= limit[axis]) {
            return None; // not a number
        }
    }
    Some(part)
}

/// Two of `rectangles` that share a whole side (the first of them earlier in
/// the list), and both as one.
fn joined_pair(rectangles: &[[f32; 4]]) -> Option<(usize, usize, [f32; 4])> {
    for (a, one) in rectangles.iter().enumerate() {
        for (b, other) in rectangles.iter().enumerate() {
            let beside = one[1] == other[1] && one[3] == other[3] && one[2] == other[0];
            let below = one[0] == other[0] && one[2] == other[2] && one[3] == other[1];
            if a != b && (beside || below) {
                return Some((a.min(b), a.max(b), [one[0], one[1], other[2], other[3]]));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::{BLEND_ENABLED, BLEND_WRITES_ALPHA};
    use crate::frame::{new_boxed_frame, TextureDescriptor};
    use crate::texture::ALL_ROWS_OPAQUE;

    const SHOWN: u32 = 0x0400_0000;
    const GLOW: u32 = 0x040c_c000;
    const ALWAYS: u32 = test_flags::DEPTH_TEST | 1 << test_flags::DEPTH_FUNCTION_SHIFT;
    const LEQUAL: u32 = test_flags::DEPTH_TEST | 5 << test_flags::DEPTH_FUNCTION_SHIFT;
    /// NFS's 2D: alpha > 16, depth "<=", depth written.
    const PAGE: u32 = 0xff10_6503;
    const NORMAL: u32 = BLEND_ENABLED | BLEND_WRITES_ALPHA | 4 | 5 << 4;
    const TEXTURED: u32 = draw_flags::TEXTURED | draw_flags::BLEND | draw_flags::CLAMP_U | draw_flags::CLAMP_V;
    const ANY: [f32; 2] = [f32::INFINITY; 2];
    const WHOLE: [f32; 4] = [0.0, 0.0, 480.0, 272.0];
    const PANEL: [f32; 4] = [9.03, 10.04, 471.97, 262.96];

    fn corner(x: f32, y: f32, z: f32, color: u32) -> FrameVertex {
        FrameVertex { x, y, z, w: 1.0, color, ..Default::default() }
    }

    fn quad([x0, y0, x1, y1]: [f32; 4], z: f32, color: u32) -> Vec<FrameVertex> {
        let c = |x, y| corner(x, y, z, color);
        vec![c(x0, y0), c(x0, y1), c(x1, y0), c(x1, y0), c(x0, y1), c(x1, y1)]
    }

    fn draw(tests: u32, blend: u32, flags: u32, texture: u32, framebuffer: u32) -> Draw {
        Draw { flags, tests, blend, texture, framebuffer, scissor_right: 479, scissor_bottom: 271, ..Default::default() }
    }

    fn push(frame: &mut Frame, draw: Draw, corners: &[FrameVertex]) {
        let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
        for corner in corners {
            frame.add_corner(first_vertex, *corner).unwrap();
        }
        frame.finish_draw(Draw { first_vertex, first_index, ..draw });
    }

    fn texture(frame: &mut Frame, address: u32) -> u32 {
        frame.add_texture(TextureDescriptor { address, width: 16, height: 16, buffer_width: 16, ..Default::default() }).unwrap()
    }

    /// NFS's settings: a clear, the page (a glow draw in the middle of it), the
    /// depth reset (draw 3), `change`, a page layer, the needle at depth
    /// `needle`, the panel, its title. The frame and the panel's index.
    fn settings(needle: f32, change: impl Fn(&mut Frame)) -> (Box<Frame>, usize) {
        let mut frame = new_boxed_frame();
        frame.shown_framebuffer = SHOWN;
        let textures = [0x0900_0000, 0x0900_1000, 0x0900_2000].map(|address| texture(&mut frame, address));
        push(&mut frame, draw(ALWAYS, BLEND_WRITES_ALPHA, 0, 0, SHOWN), &quad(WHOLE, 1.0, 0xFF00_0000));
        push(&mut frame, draw(LEQUAL, NORMAL, draw_flags::BLEND, 0, SHOWN), &quad([50.0, 50.0, 200.0, 200.0], 0.2, 0x80FF_FFFF));
        push(&mut frame, draw(0, NORMAL, draw_flags::BLEND, 0, GLOW), &quad(WHOLE, 0.0, 0x80FF_FFFF));
        push(&mut frame, draw(ALWAYS, BLEND_ENABLED | 1 << 4, draw_flags::BLEND, 0, SHOWN), &quad(WHOLE, 1.0, 0));
        change(&mut frame);
        push(&mut frame, draw(PAGE, NORMAL, TEXTURED, textures[0], SHOWN), &quad(WHOLE, 0.5, 0xFFFF_FFFF));
        push(&mut frame, draw(PAGE, NORMAL, TEXTURED, textures[1], SHOWN), &quad([-180.0, 75.0, 22.0, 143.0], needle, 0xFFFF_FFFF));
        let panel = frame.draws().len();
        push(&mut frame, draw(PAGE, NORMAL, TEXTURED, textures[2], SHOWN), &quad(PANEL, 0.5, 0xFFFF_FFFF));
        push(&mut frame, draw(0, NORMAL, draw_flags::BLEND, 0, SHOWN), &quad([100.0, 20.0, 200.0, 40.0], 0.5, 0x80FF_FFFF));
        (frame, panel)
    }

    fn no_box(_: usize) -> OpaqueBox {
        OpaqueBox::NONE
    }

    /// Only the panel's texture is opaque.
    fn panel_opaque(texture: usize) -> u16 {
        if texture == 2 { ALL_ROWS_OPAQUE } else { 0 }
    }

    #[test]
    fn a_panel_over_a_page() {
        let (frame, panel) = settings(0.5, |_| {});
        let cover = find(&frame, &panel_opaque, &no_box).unwrap();
        // x 16..464, y 16..256.
        assert_eq!(cover, Cover { draw: panel, first: 0, reset: 3, reset_depth: 1.0, hole: TileRect { x: 1, y: 1, width: 28, height: 15 }, barrier: 0.0 });
        // The reset stays whole, the panel and what follows too.
        assert_eq!((0..panel + 2).filter(|&index| cover.covers(index)).collect::<Vec<_>>(), [0, 1, 2, 4, 5]);
        // A panel with see-through texels covers nothing.
        assert_eq!(find(&frame, &|_| 0, &no_box), None);
    }

    #[test]
    fn a_nearer_needle_keeps_its_tiles() {
        let (frame, _) = settings(0.25, |_| {});
        // The needle's box ends at x 22: tile columns 0 and 1.
        assert_eq!(find(&frame, &panel_opaque, &no_box).unwrap().hole, TileRect { x: 2, y: 1, width: 27, height: 15 });
        // Behind the panel it takes nothing.
        let (frame, _) = settings(0.75, |_| {});
        assert_eq!(find(&frame, &panel_opaque, &no_box).unwrap().hole.width, 28);
        // At the panel's depth, but turned: it may show through.
        let (mut frame, panel) = settings(0.5, |_| {});
        let first = frame.draws[panel - 1].first_vertex as usize;
        assert_eq!(find(&frame, &panel_opaque, &no_box).unwrap().hole.width, 28);
        frame.vertices[first].y += 0.05;
        assert_eq!(find(&frame, &panel_opaque, &no_box).unwrap().hole.width, 28);
        frame.vertices[first].y += 12.0;
        assert_eq!(find(&frame, &panel_opaque, &no_box).unwrap().hole, TileRect { x: 2, y: 1, width: 27, height: 15 });
    }

    #[test]
    fn unknown_depths_since_the_reset_leave_no_hole() {
        let model = |tests: u32| Draw { transform: 1, ..draw(tests, NORMAL, draw_flags::BLEND, 0, SHOWN) };
        let (frame, _) = settings(0.5, |frame| push(frame, model(LEQUAL), &quad(WHOLE, 0.5, 0x80FF_FFFF)));
        assert_eq!(find(&frame, &panel_opaque, &no_box), None);
        // Text that writes no depth is no matter.
        let (frame, _) = settings(0.5, |frame| push(frame, model(LEQUAL | test_flags::DEPTH_WRITE_DISABLED), &quad(WHOLE, 0.5, 0x80FF_FFFF)));
        assert!(find(&frame, &panel_opaque, &no_box).is_some());
        // A draw into another framebuffer since: another scene.
        let (frame, _) = settings(0.5, |frame| push(frame, draw(0, NORMAL, draw_flags::BLEND, 0, GLOW), &quad(WHOLE, 0.5, 0x80FF_FFFF)));
        assert_eq!(find(&frame, &panel_opaque, &no_box), None);
    }

    #[test]
    fn readers_of_the_screen_keep_the_draws_before_them() {
        // The screen sampled between reset and panel (draw 4).
        let (frame, panel) = settings(0.5, |frame| {
            let screen = texture(frame, SHOWN);
            push(frame, draw(0, NORMAL, TEXTURED, screen, SHOWN), &quad(WHOLE, 0.5, 0x80FF_FFFF));
        });
        let cover = find(&frame, &panel_opaque, &no_box).unwrap();
        assert_eq!((cover.first, cover.draw), (5, panel));
        // The glow draw (2) tests the screen's depth.
        let (mut frame, _) = settings(0.5, |_| {});
        frame.draws[2].tests = LEQUAL | test_flags::DEPTH_WRITE_DISABLED;
        assert_eq!(find(&frame, &panel_opaque, &no_box).unwrap().first, 3);
        // A stencil test under the panel.
        let (mut frame, _) = settings(0.5, |_| {});
        frame.draws[4].tests |= test_flags::STENCIL_TEST;
        assert_eq!(find(&frame, &panel_opaque, &no_box), None);
    }

    #[test]
    fn a_cover_replaces_colour_alpha_and_depth() {
        let with = |change: fn(&mut Draw)| {
            let (mut frame, panel) = settings(0.5, |_| {});
            change(&mut frame.draws[panel]);
            find(&frame, &panel_opaque, &no_box)
        };
        assert!(with(|_| {}).is_some());
        assert_eq!(with(|draw| draw.blend &= !BLEND_WRITES_ALPHA), None);
        assert_eq!(with(|draw| draw.tests |= test_flags::DEPTH_WRITE_DISABLED), None);
        assert_eq!(with(|draw| draw.blend = BLEND_ENABLED | BLEND_WRITES_ALPHA | 4 | 1 << 4), None);
        assert_eq!(with(|draw| draw.tests |= test_flags::COLOR_TEST), None);
        assert_eq!(with(|draw| draw.scissor_right = 400), None);
        // "Less" fails over the page's own depth.
        assert_eq!(with(|draw| draw.tests = (draw.tests & !(7 << test_flags::DEPTH_FUNCTION_SHIFT)) | 4 << test_flags::DEPTH_FUNCTION_SHIFT), None);
    }

    #[test]
    fn rectangles_side_by_side_are_one() {
        let q = |bounds| quad(bounds, 0.5, 0);
        let whole = rectangle_tiles(&q(PANEL), ANY);
        assert_eq!(whole.count(), 28 * 15);
        // A strip of four, with a degenerate triangle at its start (NFS's).
        let xs = [9.03, 124.76, 240.5, 356.2, 471.97];
        let mut strip = vec![corner(9.03, 10.04, 0.5, 0); 3];
        xs.windows(2).for_each(|x| strip.extend(q([x[0], 10.04, x[1], 262.96])));
        assert_eq!(rectangle_tiles(&strip, ANY), whole);
        // Above each other, the lower one first.
        assert_eq!(rectangle_tiles(&[q([9.03, 100.0, 471.97, 262.96]), q([9.03, 10.04, 471.97, 100.0])].concat(), ANY), whole);
        // With a gap at x 245, its tile column is left out.
        assert_eq!(rectangle_tiles(&[q([9.03, 10.04, 245.0, 262.96]), q([246.0, 10.04, 471.97, 262.96])].concat(), ANY).count(), 27 * 15);
        // Half a rectangle, the same half twice, a slanted triangle: nothing.
        let one = q(PANEL);
        assert_eq!(rectangle_tiles(&one[..3], ANY), Tiles::NONE);
        assert_eq!(rectangle_tiles(&[&one[..3], &one[..3]].concat(), ANY), Tiles::NONE);
        let slanted = [corner(0.0, 0.0, 0.5, 0), corner(480.0, 10.0, 0.5, 0), corner(0.0, 272.0, 0.5, 0)];
        assert_eq!(rectangle_tiles(&[&slanted[..], &one[3..]].concat(), ANY), Tiles::NONE);
    }

    /// NFS's panel: 231 x 126 opaque texels in a 256 x 128 texture, drawn from
    /// a half texel outside to half a texel inside their last.
    #[test]
    fn a_panel_with_a_transparent_rim() {
        let (mut frame, panel) = settings(0.5, |_| {});
        let opaque = |texture: usize| if texture == 2 { OpaqueBox::from_rows(256, [231u32; 126].into_iter()) } else { OpaqueBox::NONE };
        frame.textures[2].width = 256;
        frame.textures[2].height = 128;
        let first = frame.draws[panel].first_vertex as usize;
        let end = first + frame.draws[panel].vertex_count as usize;
        let with_coordinates = |frame: &mut Frame, right: f32, bottom: f32| {
            for vertex in &mut frame.vertices[first..end] {
                vertex.u = if vertex.x < 100.0 { -0.0019 } else { right };
                vertex.v = if vertex.y < 100.0 { -0.0039 } else { bottom };
            }
        };
        with_coordinates(&mut frame, 0.90037, 0.98044);
        let find = |frame: &Frame| super::find(frame, &|_| 0, &opaque).map(|cover| cover.hole);
        // The last texels lie in the border tiles: the whole hole.
        assert_eq!(find(&frame), Some(TileRect { x: 1, y: 1, width: 28, height: 15 }));
        // Stretched to the texture's end: the rim is seen from x 426 on.
        with_coordinates(&mut frame, 1.0, 0.98044);
        assert_eq!(find(&frame), Some(TileRect { x: 1, y: 1, width: 25, height: 15 }));
        // Repeating, it wraps into the rim on the left.
        frame.draws[panel].flags &= !draw_flags::CLAMP_U;
        assert_eq!(find(&frame), None);
    }
}
