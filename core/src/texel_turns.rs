//! `texel_grid`'s `turn` for the quads 2D text is made of, in integers and
//! with the corners read where they lie: Final Fantasy's menu has ~1,080 of
//! them a frame, 12 us each on the Vita's CPU by `turn` (2026-12-20).
//!
//! Only for what is easily the same: a through-mode sprite as the recorder
//! writes it (`PATTERN`), every position and coordinate positive, the texels
//! at its first and last pixel not close to the next one. There `turn` is a
//! function of two positions and two coordinates per axis (`axis`), without
//! the GE's planes. Everything else is asked of `turn` itself, so the answer
//! is its answer, bit for bit.
//!
//! And the question alone for through-mode triangles (`any_turns`):
//! Persona 2 draws its whole picture with them, up to ~2,150 a frame, 3.4 us
//! each by `turn`, and none of them turns: two of three are slanted, the
//! others show whole texels on whole pixels already (2026-12-20).

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::frame::{draw_flags, Draw, Frame, FrameVertex};
use crate::texel_grid::{turn, MAX_CENTRE_CORNERS};
use crate::texture::prefetch_line;

/// Nearest draws of sprites and triangles go this way (debug `quickturns`,
/// default on); off: every corner through `turn`, as before 2026-12-20 (the
/// same corners).
pub static QUICK_TURNS: AtomicBool = AtomicBool::new(true);

/// Sprites placed here, and of them those `turn` was asked about.
pub static PLACED: AtomicU32 = AtomicU32::new(0);
pub static ASKED: AtomicU32 = AtomicU32::new(0);

/// Triangles looked at here, and of them those `turn` was asked about.
pub static TRIANGLES: AtomicU32 = AtomicU32::new(0);
pub static TRIANGLES_ASKED: AtomicU32 = AtomicU32::new(0);

/// Corners of a sprite (the recorder's order: A, top right, bottom left, top
/// right, B, bottom left): (has B's x and u, has B's y and v).
const PATTERN: [(usize, usize); 6] = [(0, 0), (1, 0), (0, 1), (1, 0), (1, 1), (0, 1)];

/// How many corners ahead lines are asked for (a corner is a line).
const AHEAD: usize = 12;

/// A draw's sprites, their corners where they lie.
pub(crate) struct Sprites<'a> {
    vertices: &'a [FrameVertex],
    list: &'a [[u16; 6]],
    /// The texture's size, and 1 / size.
    size: (f32, f32),
    texel: (f32, f32),
}

/// One axis of a sprite, A's edge and B's.
#[derive(Clone, Copy, Default)]
struct Edges {
    position: [f32; 2],
    coordinate: [f32; 2],
    /// Already there (`turn_axis`).
    same: bool,
}

/// What `turn` does with a part.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Found {
    /// It is put on the grid.
    Turned,
    /// It keeps its corners.
    Kept,
    /// Only `turn` can tell.
    Ask,
}

/// The vertices and the index list of a nearest `draw` in through mode, of
/// sprites (`RECTANGLES`) or triangles, with a texture of `size` texels; None:
/// not such a draw, or `QUICK_TURNS` is off.
fn stored<'a>(frame: &'a Frame, draw: &Draw, size: (f32, f32)) -> Option<(&'a [FrameVertex], &'a [u16])> {
    const OTHERS: u32 = draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES | draw_flags::RAW_SPRITES | draw_flags::LINEAR_FILTER;
    if draw.flags & OTHERS != 0
        || draw.transform != 0
        || draw.screen_centre().is_some()
        || !QUICK_TURNS.load(Ordering::Relaxed)
    {
        return None;
    }
    // (1 / size is exact then.)
    let is_power = |size: f32| (size as u32).is_power_of_two() && size <= 1024.0;
    let list = frame.stored_list(draw)?;
    if list.len() > MAX_CENTRE_CORNERS || !is_power(size.0) || !is_power(size.1) {
        return None;
    }
    let first = draw.first_vertex as usize;
    Some((frame.vertices.get(first..first.checked_add(draw.vertex_count as usize)?)?, list))
}

impl<'a> Sprites<'a> {
    /// The sprites of a nearest `draw` in through mode with a texture of
    /// `size` texels; None: not such a draw, or `QUICK_TURNS` is off.
    pub(crate) fn of(frame: &'a Frame, draw: &Draw, size: (f32, f32)) -> Option<Sprites<'a>> {
        let (vertices, list) = stored(frame, draw, size).filter(|_| draw.flags & draw_flags::RECTANGLES != 0)?;
        let (list, rest) = list.as_chunks::<6>();
        if !rest.is_empty() {
            return None;
        }
        // (Checked once for all corners.)
        if list.as_flattened().iter().any(|&index| index as usize >= vertices.len()) {
            return None;
        }
        Some(Sprites { vertices, list, size, texel: (1.0 / size.0, 1.0 / size.1) })
    }

    fn part(&self, list: &[u16; 6]) -> [&'a FrameVertex; 6] {
        list.map(|index| {
            debug_assert!((index as usize) < self.vertices.len());
            // Safe: `of` checked every index of the list.
            unsafe { self.vertices.get_unchecked(index as usize) }
        })
    }

    /// Every sprite's corners after `turn` into `out` (as many; only
    /// written: GPU memory).
    #[inline(never)]
    pub(crate) fn place(&self, out: &mut [FrameVertex]) -> bool {
        let (slots, rest) = out.as_chunks_mut::<6>();
        if slots.len() != self.list.len() || !rest.is_empty() {
            return false;
        }
        let mut asked = 0;
        let mut edges = [Edges::default(); 2];
        for (list, slots) in self.list.iter().zip(slots) {
            // (Their corners follow each other.)
            let line = self.vertices.as_ptr().wrapping_add(list[0] as usize + AHEAD);
            (0..6).for_each(|k| prefetch_line(line.wrapping_add(k) as *const u8));
            let part = self.part(list);
            match self.find(&part, &mut edges) {
                Found::Turned => {
                    let [x, y] = &edges;
                    for ((slot, corner), (at_x, at_y)) in slots.iter_mut().zip(part).zip(PATTERN) {
                        *slot = FrameVertex { x: x.position[at_x], y: y.position[at_y], u: x.coordinate[at_x], v: y.coordinate[at_y], ..*corner };
                    }
                }
                Found::Kept => slots.iter_mut().zip(part).for_each(|(slot, corner)| *slot = *corner),
                Found::Ask => {
                    asked += 1;
                    *slots = by_turn(&part, 6, self.size).1;
                }
            }
        }
        PLACED.fetch_add(self.list.len() as u32, Ordering::Relaxed);
        ASKED.fetch_add(asked, Ordering::Relaxed);
        true
    }

    /// `turn` for one sprite; `Turned`: its edges in x and y into `edges`.
    /// (One copy for both callers: the plugin has no memory to spare.)
    #[inline(never)]
    fn find(&self, [a, right, low, right_again, b, low_again]: &[&FrameVertex; 6], edges: &mut [Edges; 2]) -> Found {
        // Two edges per axis, each with one coordinate, and one w: the
        // corners' bits are A's and B's as `PATTERN` says. (Then each half is
        // half of an upright rectangle, as `axis` finds the edges apart.)
        let across = |of: &FrameVertex, is: &FrameVertex| of.x.to_bits() ^ is.x.to_bits() | of.u.to_bits() ^ is.u.to_bits() | of.w.to_bits() ^ is.w.to_bits();
        let down = |of: &FrameVertex, is: &FrameVertex| of.y.to_bits() ^ is.y.to_bits() | of.v.to_bits() ^ is.v.to_bits();
        let other = across(a, low) | across(a, low_again) | across(b, right) | across(b, right_again)
            | down(a, right) | down(a, right_again) | down(b, low) | down(b, low_again)
            | a.w.to_bits() ^ b.w.to_bits();
        if other != 0 {
            return Found::Ask;
        }
        let [x, y] = edges;
        let found = axis([a.x.to_bits(), b.x.to_bits()], [a.u.to_bits(), b.u.to_bits()], self.size.0, self.texel.0, x);
        if found != Found::Turned {
            return found;
        }
        let found = axis([a.y.to_bits(), b.y.to_bits()], [a.v.to_bits(), b.v.to_bits()], self.size.1, self.texel.1, y);
        if found == Found::Turned && x.same && y.same { Found::Kept } else { found }
    }
}

/// Whether `turn` moves any sprite or triangle of a nearest `draw` in through
/// mode with a texture of `size` texels (`classify_nearest`), and how many
/// triangles it has; None: not such a draw, or `QUICK_TURNS` is off.
#[inline(never)]
pub(crate) fn any_turns(frame: &Frame, draw: &Draw, size: (f32, f32)) -> Option<(bool, usize)> {
    let (vertices, list) = stored(frame, draw, size)?;
    let sprites = draw.flags & draw_flags::RECTANGLES != 0;
    let triangles = list.len() / 3;
    if 3 * triangles != list.len() || sprites && triangles % 2 != 0 {
        return None;
    }
    let (turns, asked) = any_part_turns(vertices, list, sprites, size)?;
    if !sprites {
        TRIANGLES.fetch_add(triangles as u32, Ordering::Relaxed);
        TRIANGLES_ASKED.fetch_add(asked, Ordering::Relaxed);
    }
    Some((turns, triangles))
}

/// `any_turns` for the parts of `list` (6 corners a sprite, 3 a triangle;
/// whole ones only), up to the first that turns, and how many `turn` was
/// asked about. None: an index past the vertices. (One loop for both kinds:
/// the plugin has no memory to spare.)
#[inline(always)]
fn any_part_turns(vertices: &[FrameVertex], list: &[u16], sprites: bool, size: (f32, f32)) -> Option<(bool, u32)> {
    // (What `size` adds to a float's exponent.)
    let exponent = |size: f32| (size as u32).trailing_zeros() << 23;
    let exponents = [exponent(size.0), exponent(size.1)];
    let mut asked = 0;
    let mut rest = list;
    while let Some((&[a, b, c], mut after)) = rest.split_first_chunk::<3>() {
        // (Their corners mostly follow each other.)
        let line = vertices.as_ptr().wrapping_add(a as usize + AHEAD);
        (0..3).for_each(|k| prefetch_line(line.wrapping_add(k) as *const u8));
        let [a, b, c] = corners(vertices, [a, b, c])?;
        let mut part = [a, b, c, c, c, c];
        let kept = if sprites {
            let (&second, behind) = after.split_first_chunk::<3>()?;
            after = behind;
            [part[3], part[4], part[5]] = corners(vertices, second)?;
            let of_size = Sprites { vertices, list: &[], size, texel: (1.0 / size.0, 1.0 / size.1) };
            match of_size.find(&part, &mut [Edges::default(); 2]) {
                Found::Turned => return Some((true, asked)),
                found => found == Found::Kept,
            }
        } else {
            surely_kept(a, b, c, exponents)
        };
        if !kept {
            asked += 1;
            if by_turn(&part, if sprites { 6 } else { 3 }, size).0 {
                return Some((true, asked));
            }
        }
        rest = after;
    }
    Some((false, asked))
}

#[inline(always)]
fn corners(vertices: &[FrameVertex], [a, b, c]: [u16; 3]) -> Option<[&FrameVertex; 3]> {
    Some([vertices.get(a as usize)?, vertices.get(b as usize)?, vertices.get(c as usize)?])
}

/// `turn` for the first `count` corners (3 or 6) of a part: whether it moves
/// them, and the corners after it. (Not inlined: one copy, its corners on the
/// stack only here.)
#[cold]
#[inline(never)]
fn by_turn(part: &[&FrameVertex; 6], count: usize, size: (f32, f32)) -> (bool, [FrameVertex; 6]) {
    let mut part = part.map(|corner| *corner);
    let turned = turn(part.get_mut(..count).unwrap_or_default(), size, None);
    (turned, part)
}

/// True: `turn` surely leaves this triangle as it is. False: only `turn` can
/// tell. In integers from the corners' bits; `exponents`: what the texture's
/// size adds to a coordinate's exponent to make texels of it.
///
/// Surely kept is a triangle that isn't half of an upright rectangle
/// (`is_upright`) by its positions on either axis, or whose two corners on an
/// edge have coordinates more than a sixteenth of a texel apart
/// (`turn_axis`: the texture is turned).
///
/// Or one whose edges are whole pixels with whole texels:
/// - as many texels as pixels on both axes: a pixel's centre is the middle of
///   its texel, so `turn_axis` finds the triangle's own edges;
/// - n texels on p other pixels, from 2 on, on an axis: the first and last
///   pixel's centre lie n / 2p (a quarter to three quarters where n is p + 1
///   or p - 1) inside the edges, so they show the first and last of the n
///   texels, not p ("not one texel after the other"); `turn_axis` refuses any
///   other n by itself.
///
/// "Whole" is up to a sixteenth of a pixel or texel past it: `turn_axis` lets
/// as much pass for the edges' own (1/16 and 1/8), and a centre is further
/// from the next texel.
#[inline(always)]
fn surely_kept(a: &FrameVertex, b: &FrameVertex, c: &FrameVertex, exponents: [u32; 2]) -> bool {
    // (Both axes' positions first: a wall seen from the side has two corners
    // above each other, with coordinates of their own.)
    let corners = [words(a), words(b), words(c)];
    let x = pair(corners, X);
    if matches!(x, Err(true)) {
        return true;
    }
    let y = pair(corners, Y);
    let (x, y) = match (x, y) {
        (_, Err(true)) => return true,
        (Ok(x), Ok(y)) => (x, y),
        _ => return false,
    };
    let x = edges(x, X, exponents[X]);
    if x == Axis::Refused {
        return true;
    }
    let y = edges(y, Y, exponents[Y]);
    y == Axis::Refused || x == Axis::Whole && y == Axis::Whole
}

/// A corner's words: the bits of x, y, z, w, u, v, then color and fog. Read as
/// such: a float would go through the VFP, whose way back stalls.
type Words = [u32; 8];
const X: usize = 0;
const Y: usize = 1;
/// From an axis' position to its coordinate.
const COORDINATE: usize = 4;

#[inline(always)]
fn words(corner: &FrameVertex) -> &Words {
    use core::mem::{align_of, offset_of, size_of};
    const { assert!(size_of::<FrameVertex>() == size_of::<Words>() && align_of::<FrameVertex>() >= align_of::<Words>()) };
    const { assert!(offset_of!(FrameVertex, x) == 4 * X && offset_of!(FrameVertex, y) == 4 * Y) };
    const { assert!(offset_of!(FrameVertex, u) == 4 * (X + COORDINATE) && offset_of!(FrameVertex, v) == 4 * (Y + COORDINATE)) };
    // Safe: eight words of plain numbers (checked above: no room between).
    unsafe { &*(corner as *const FrameVertex as *const Words) }
}

/// A triangle's corners where two have the same position (bits) on `axis`:
/// those two, then the third. None such: whether it is surely no half of an
/// upright rectangle: all three have the same, or all are apart.
#[inline(always)]
fn pair([a, b, c]: [&Words; 3], axis: usize) -> Result<[&Words; 3], bool> {
    let at = [a[axis], b[axis], c[axis]];
    if at[0] == at[1] {
        if at[1] == at[2] { Err(true) } else { Ok([a, b, c]) }
    } else if at[1] == at[2] {
        Ok([b, c, a])
    } else if at[0] == at[2] {
        Ok([a, c, b])
    } else {
        Err(all_apart(at[0], at[1], at[2]))
    }
}

/// What `turn_axis` surely says of an axis of an upright triangle.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis {
    /// Whole pixels and as many whole texels: the triangle's own edges.
    Whole,
    /// Not one texel after the other, or a turned texture.
    Refused,
    Ask,
}

/// An upright triangle on `axis`: `one` and `other` have the same position
/// there, `third` another. (Not inlined: one copy for both axes.)
#[inline(never)]
fn edges([one, other, third]: [&Words; 3], axis: usize, exponent: u32) -> Axis {
    let (t, t_other, t_third) = (one[axis + COORDINATE], other[axis + COORDINATE], third[axis + COORDINATE]);
    // (2 and above, or not a number. The exponents of the others have room.)
    if (t | t_other | t_third) & 0x4000_0000 != 0 {
        return Axis::Ask;
    }
    // The edges' coordinates, or one edge's two where they differ.
    let turned = t != t_other;
    let t_far = if turned { t_other } else { t_third };
    let texels = |t: u32| signed_sixteenths(t.wrapping_add(exponent), &mut 0);
    let mut range = 0;
    let (p, p_third) = (signed_sixteenths(one[axis], &mut range), signed_sixteenths(third[axis], &mut range));
    let (t, t_far) = (texels(t), texels(t_far));
    let (pixels, length) = (p.wrapping_sub(p_third).wrapping_abs(), (t - t_far).abs());
    if turned {
        if length > 2 { Axis::Refused } else { Axis::Ask }
    } else if range < 0 || (p | p_third | t | t_far) & 15 != 0 || pixels == 0 {
        Axis::Ask
    } else if pixels == length {
        Axis::Whole
    } else if pixels > 16 {
        Axis::Refused
    } else {
        Axis::Ask
    }
}

/// Whether three positions (bits) are surely more than 1/16 pixel from each
/// other: their sixteenths are two apart. (Not inlined: one copy.)
#[inline(never)]
fn all_apart(a: u32, b: u32, c: u32) -> bool {
    let mut range = 0;
    let [a, b, c] = [a, b, c].map(|at| signed_sixteenths(at, &mut range));
    let apart = |p: i32, q: i32| (p.wrapping_sub(q).wrapping_add(1)) as u32 > 2;
    range >= 0 && apart(a, b) && apart(b, c) && apart(a, c)
}

/// A value's bits in sixteenths, cut toward 0; `range` gets negative for
/// values that don't fit (2^20 and above, infinity, NaN).
#[inline(always)]
fn signed_sixteenths(bits: u32, range: &mut i32) -> i32 {
    let down = 146 - (bits >> 23 & 0xFF) as i32;
    *range |= down;
    let size = (bits & 0x007F_FFFF | 0x0080_0000).checked_shr(down as u32).unwrap_or(0) as i32;
    let sign = bits as i32 >> 31;
    (size ^ sign) - sign
}

/// floor(`value` x 16) of a value's bits, for 0 <= value < 4096 (`subpixel`
/// in through mode); None: another value, -0.0 and NaN included.
#[inline(always)]
fn sixteenths(bits: u32) -> Option<i32> {
    // (The exponent of 4096 and above, and any sign.)
    if bits >= 0x4580_0000 {
        return None;
    }
    let mantissa = bits & 0x007F_FFFF | 0x0080_0000;
    // (Below 2^-8: 0 either way.)
    Some((mantissa >> (146 - (bits >> 23)).min(31)) as i32)
}

/// `value` in 1 / 65536, cut toward 0: for |value| < 32768.
#[inline(always)]
fn fixed(value: f32) -> i32 {
    (value * 65536.0) as i32
}

/// `turn_axis` for the edges `position` with the coordinates `coordinate`
/// (bits) on a texture of `size` texels (a power of two, `texel` = 1 /
/// `size`), into `out`; `same` as there. `Kept`: the pixels don't show one
/// texel after the other.
///
/// The same floats up to `first` and `last`. Their comparisons are made on
/// `fixed` values: those only lose bits below 1 / 65536, so `<` a bound that
/// is a multiple of it is decided the same way, and the bound itself asks.
#[inline(never)]
fn axis(position: [u32; 2], coordinate: [u32; 2], size: f32, texel: f32, out: &mut Edges) -> Found {
    const ONE: i32 = 65536;
    let (Some(a), Some(b)) = (sixteenths(position[0]), sixteenths(position[1])) else { return Found::Ask };
    // Coordinates from 0 (not -0.0) to 32, so texels below 32768.
    if coordinate[0].max(coordinate[1]) >= 0x4200_0000 {
        return Found::Ask;
    }
    let swapped = a > b;
    let (low, high) = if swapped { (b, a) } else { (a, b) };
    // Closer than 1/16 pixel, `is_upright` has to look at the floats; without
    // a width (a space in a text) neither half is upright.
    if high - low < 2 {
        return if position[0] == position[1] { Found::Kept } else { Found::Ask };
    }
    let (from, to) = ((low + 7) >> 4, (high + 7) >> 4);
    let pixels = to - from;
    if pixels <= 0 || pixels > 1024 {
        return Found::Kept;
    }
    let (t_low, t_high) = if swapped { (coordinate[1], coordinate[0]) } else { (coordinate[0], coordinate[1]) };
    let (t_low, t_high) = (f32::from_bits(t_low) * size, f32::from_bits(t_high) * size);
    let way = t_high - t_low;
    let step = way / (high - low) as f32;
    let first = fixed(t_low + step * ((from << 4) + 8 - low) as f32);
    let last = fixed(t_low + step * ((to << 4) - 8 - low) as f32);
    let way = fixed(way);
    let span = way.wrapping_abs();
    let most = (pixels + (pixels - 1).min(1)) * ONE + ONE / 16;
    if span < (pixels - 1) * ONE - ONE / 16 || span > most {
        return Found::Kept;
    }
    // A texel's middle part, its edges 1/64 off: the plane's cut can't
    // decide. (A negative one: below the texture.)
    let clear = |at: i32| at >= 0 && ((at & (ONE - 1)) - (ONE / 64 + 1)) as u32 <= (ONE - ONE / 32 - 2) as u32;
    if way == 0 || span == most || !clear(first) || !clear(last) {
        return Found::Ask;
    }
    let (first, last) = (first >> 16, last >> 16);
    let forward = way > 0;
    if last - first != if forward { pixels - 1 } else { 1 - pixels } {
        return Found::Kept;
    }
    let edges = if forward { [first, first + pixels] } else { [first + 1, first + 1 - pixels] };
    let mut same = low - (from << 4) <= 1 && (from << 4) - low <= 1 && high - (to << 4) <= 1 && (to << 4) - high <= 1;
    if same {
        for (t, edge) in [(t_low, edges[0]), (t_high, edges[1])] {
            let off = fixed(t) - edge * ONE;
            if off == ONE / 8 {
                return Found::Ask;
            }
            same &= off >= -ONE / 8 && off < ONE / 8;
        }
    }
    let (low_edge, high_edge) = (swapped as usize, !swapped as usize);
    out.position[low_edge] = from as f32;
    out.position[high_edge] = to as f32;
    out.coordinate[low_edge] = edges[0] as f32 * texel;
    out.coordinate[high_edge] = edges[1] as f32 * texel;
    out.same = same;
    Found::Turned
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recorder's six corners of a sprite from A to B.
    fn sprite(a: FrameVertex, b: FrameVertex) -> [FrameVertex; 6] {
        PATTERN.map(|(at_x, at_y)| {
            let (of_x, of_y) = ([a, b][at_x], [a, b][at_y]);
            FrameVertex { x: of_x.x, u: of_x.u, y: of_y.y, v: of_y.v, ..a }
        })
    }

    fn bits(corners: &[FrameVertex]) -> std::vec::Vec<[u32; 8]> {
        corners.iter().map(|c| [c.x.to_bits(), c.y.to_bits(), c.z.to_bits(), c.w.to_bits(), c.u.to_bits(), c.v.to_bits(), c.color, c.fog.to_bits()]).collect()
    }

    /// `sprite`'s corners and whether it turned, here and by `turn`: the
    /// same. Returns whether it turned and whether `turn` was asked.
    fn compare(corners: &[FrameVertex; 6], size: (f32, f32)) -> (bool, bool) {
        let list = [[0u16, 1, 2, 3, 4, 5]];
        let sprites = Sprites { vertices: corners, list: &list, size, texel: (1.0 / size.0, 1.0 / size.1) };
        let mut by_turn = *corners;
        let turned = turn(&mut by_turn, size, None);
        let mut placed = [FrameVertex::default(); 6];
        assert!(sprites.place(&mut placed));
        assert_eq!(bits(&placed), bits(&by_turn), "{corners:?} {size:?}");
        assert_eq!(any_part_turns(corners, &list[0], true, size).map(|(turns, _)| turns), Some(turned), "{corners:?} {size:?}");
        (turned, sprites.find(&corners.each_ref(), &mut [Edges::default(); 2]) == Found::Ask)
    }

    fn random(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    /// Text, tiles and anything near them, at and around every bound of
    /// `turn_axis`, against `turn`.
    #[test]
    fn sprites_are_placed_as_turn_places_them() {
        let mut seed = 0x2545_F491u32;
        let (mut turned, mut kept, mut asked) = (0, 0, 0);
        for round in 0..3_000_000u32 {
            let sizes = [256.0, 128.0, 512.0, 64.0, 32.0, 8.0, 1.0, 1024.0];
            let size = (sizes[random(&mut seed) as usize % 8], sizes[random(&mut seed) as usize % 8]);
            let mut axis = |size: f32| {
                let mut pick = |values: &[f32]| values[random(&mut seed) as usize % values.len()];
                let part = [0.0, 0.0, 0.0, 0.5, 0.5, 1.0 / 16.0, 7.0 / 16.0, 9.0 / 16.0, 15.0 / 16.0, 1.0 / 32.0, 0.47];
                let edge = [0.0, 0.0, 0.5, -0.5, 1.0, 1.0 / 16.0, -1.0 / 16.0, 1.0 / 64.0, -1.0 / 64.0, 0.125, -0.125, 0.126, 0.46875, 0.53125, 1.0625];
                let hair = [0.0, 0.0, 0.0, 1.0e-5, -1.0e-5, 1.0 / 65536.0, -1.0 / 65536.0, 1.0 / 1024.0, -1.0 / 1024.0];
                let from = pick(&[0.0, 1.0, 2.0, 111.0, 187.0, 300.0, 479.0, 2047.0, 4090.0]) + pick(&part);
                let pixels = pick(&[1.0, 1.0, 2.0, 2.0, 3.0, 5.0, 10.0, 15.0, 16.0, 24.0, 33.0, 64.0, 200.0, 1025.0]);
                let to = from + pixels + pick(&[0.0, 0.0, 0.0, 1.0 / 16.0, -1.0 / 16.0, 0.5, -0.5, -0.97, 1.0 / 32.0]) + pick(&hair);
                let texel = pick(&[0.0, 0.0, 1.0, 7.0, 25.0, 97.0, 250.0]) + pick(&edge) + pick(&hair);
                let other = texel + (pixels + pick(&[0.0, 0.0, -1.0, 1.0, 2.0, -2.0]) + pick(&edge) + pick(&hair)) * pick(&[1.0, 1.0, 1.0, -1.0, 0.5]);
                let (mut t, mut p) = ([texel / size, other / size], [from, to]);
                if pick(&[0.0, 0.0, 1.0]) == 1.0 {
                    (t, p) = ([t[1], t[0]], [p[1], p[0]]); // drawn from the far end
                }
                (p, t)
            };
            let ((x, u), (y, v)) = (axis(size.0), axis(size.1));
            let at = |k: usize| FrameVertex { x: x[k], y: y[k], z: 0.25, w: 1.0, u: u[k], v: v[k], color: 0x8040_2010 + round, fog: 0.5 };
            let mut corners = sprite(at(0), at(1));
            if round % 8 == 0 {
                // One value of one corner (or all) is another.
                let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, -3.5, 1.0e-40, 1.0e30, 4096.0, 32.0, 31.999998, 1.0, 1.0 + f32::EPSILON];
                let value = odd[random(&mut seed) as usize % odd.len()];
                let (which, field) = (random(&mut seed) as usize % 9, random(&mut seed) % 5);
                for (k, corner) in corners.iter_mut().enumerate() {
                    if which == k || which == 6 || which == 7 && PATTERN[k].0 == 1 || which == 8 && PATTERN[k].1 == 0 {
                        *[&mut corner.x, &mut corner.y, &mut corner.w, &mut corner.u, &mut corner.v][field as usize] = value;
                    }
                }
            }
            let (is_turned, is_asked) = compare(&corners, size);
            turned += is_turned as u32;
            kept += (!is_turned) as u32;
            asked += is_asked as u32;
        }
        std::println!("{turned} turned, {kept} kept, {asked} asked");
        assert!(turned > 100_000 && kept > 100_000 && asked > 100_000);
    }

    /// Text as games draw it: each glyph from texel middle to texel middle,
    /// at every size and place. `turn` is never asked up to 31 pixels.
    #[test]
    fn glyphs_need_no_planes() {
        let mut glyphs = 0;
        for pixels in 2..32 {
            for texel in 0..(256 - pixels) {
                let (x, y) = ((texel * 7 % 400) as f32, (texel * 3 % 240) as f32);
                let at = |x: f32, y: f32, u: f32, v: f32| FrameVertex { x, y, z: 0.0, w: 1.0, u: u / 256.0, v: v / 256.0, color: 1, fog: 1.0 };
                let (first, last) = (texel as f32 + 0.5, (texel + pixels) as f32 - 0.5);
                let (a, b) = (at(x, y, first, first), at(x + pixels as f32, y + pixels as f32, last, last));
                for corners in [sprite(a, b), sprite(FrameVertex { u: b.u, ..a }, FrameVertex { u: a.u, ..b }), sprite(b, a)] {
                    assert_eq!(compare(&corners, (256.0, 256.0)), (true, false), "{pixels} pixels from texel {texel}");
                    glyphs += 1;
                }
            }
        }
        assert!(glyphs > 10_000);
    }

    /// Final Fantasy's menu draws its spaces as sprites without a width.
    #[test]
    fn a_space_keeps_its_corners_unasked() {
        let a = FrameVertex { x: 437.0, y: 87.0, z: 0.0, w: 1.0, u: 36.5 / 256.0, v: 36.5 / 128.0, color: 1, fog: 1.0 };
        let b = FrameVertex { y: 99.0, u: 35.5 / 256.0, v: 47.5 / 128.0, ..a };
        assert_eq!(compare(&sprite(a, b), (256.0, 128.0)), (false, false));
        // A hair of a width: only `turn` can tell.
        assert_eq!(compare(&sprite(a, FrameVertex { x: 437.0 + 1.0 / 32.0, ..b }), (256.0, 128.0)), (false, true));
    }

    /// `surely_kept`'s answer, after checking it against `turn`: whatever it
    /// says is kept, `turn` keeps. Returns also whether `turn` moves it.
    fn surely(corners: &[FrameVertex; 3], size: (f32, f32)) -> (bool, bool) {
        let exponent = |size: f32| (size as u32).trailing_zeros() << 23;
        let [a, b, c] = corners;
        let kept = surely_kept(a, b, c, [exponent(size.0), exponent(size.1)]);
        let turned = turn(&mut { *corners }, size, None);
        assert!(!(kept && turned), "turn moves {corners:?} {size:?}");
        (kept, turned)
    }

    /// Triangles of 2D pictures and anything near them, at and around every
    /// bound of `surely_kept`: none it keeps is moved by `turn`.
    #[test]
    fn triangles_surely_kept_are_kept_by_turn() {
        let mut seed = 0x9E37_79B9u32;
        let (mut turned, mut kept, mut asked) = (0, 0, 0);
        for round in 0..6_000_000u32 {
            let sizes = [256.0, 128.0, 512.0, 64.0, 32.0, 8.0, 1.0, 1024.0];
            let size = (sizes[random(&mut seed) as usize % 8], sizes[random(&mut seed) as usize % 8]);
            // An axis: the pair's position and coordinate, the third corner's.
            let mut axis = |size: f32| {
                let mut pick = |values: &[f32]| values[random(&mut seed) as usize % values.len()];
                // Every second axis is whole, or up to a hair.
                let off = pick(&[0.0, 1.0]);
                let sixteenth = [0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 2.0, -2.0, 7.0, 8.0, 9.0, 15.0, 3.0].map(|k| off * k / 16.0);
                let hair = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0e-5, -1.0e-5, 1.0 / 32.0, -1.0 / 32.0, 1.0 / 16.1, -1.0 / 16.1, 1.0 / 256.0];
                let from = pick(&[0.0, 1.0, 3.0, 40.0, 111.0, 300.0, 479.0, 4095.0, 4096.0, -29.0, -1.0, -300.0, 100_000.0]) + pick(&sixteenth) + pick(&hair);
                let length = pick(&[0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 10.0, 16.0, 33.0, 64.0, 200.0, 1023.0, 1025.0]);
                let to = from + (length + pick(&sixteenth) + pick(&hair)) * pick(&[1.0, 1.0, -1.0]);
                let texel = pick(&[0.0, 0.0, 1.0, 7.0, 97.0, 250.0, -1.0, -8.0]) + off * pick(&[0.0, 0.0, 0.5, 0.125]) + pick(&sixteenth) + pick(&hair);
                let more = pick(&[0.0, 0.0, 0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0]) + pick(&sixteenth) + pick(&hair);
                let other = texel + (length + more) * pick(&[1.0, 1.0, 1.0, -1.0, 0.5, 2.0]);
                ([from, to], [texel / size, other / size])
            };
            let ((x, u), (y, v)) = (axis(size.0), axis(size.1));
            // Which corner is the third on each axis; on none (slanted) each
            // corner is somewhere between.
            let (alone_x, alone_y) = (random(&mut seed) as usize % 3, random(&mut seed) as usize % 3);
            let slant = random(&mut seed) % 4;
            let mut corners = [0, 1, 2].map(|k| {
                let (at_x, at_y) = ((k == alone_x) as usize, (k == alone_y) as usize);
                FrameVertex { x: x[at_x], y: y[at_y], z: 0.25, w: 1.0, u: u[at_x], v: v[at_y], color: round, fog: 0.5 }
            });
            if slant == 0 {
                let off = [1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0, 9.0, 1.0 / 33.0, -1.0 / 32.0, -0.126, 0.0626][random(&mut seed) as usize % 9];
                let corner = &mut corners[random(&mut seed) as usize % 3];
                *[&mut corner.x, &mut corner.y][random(&mut seed) as usize % 2] += off;
            }
            if round % 8 == 0 {
                // One value of one corner (or all) is another.
                let odd = [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, -29.0, 1.0e-40, 1.0e30, -1.0e38, 4096.0, 1_048_576.0, 1_048_575.9, 2.0, 1.999_999_9, -2.0, 1.0, 1.0 + f32::EPSILON];
                let value = odd[random(&mut seed) as usize % odd.len()];
                let (which, field) = (random(&mut seed) as usize % 5, random(&mut seed) % 5);
                for (k, corner) in corners.iter_mut().enumerate() {
                    if which == k || which == 3 || which == 4 && k != alone_x {
                        *[&mut corner.x, &mut corner.y, &mut corner.w, &mut corner.u, &mut corner.v][field as usize] = value;
                    }
                }
            }
            let (is_kept, is_turned) = surely(&corners, size);
            kept += is_kept as u32;
            turned += is_turned as u32;
            asked += (!is_kept && !is_turned) as u32;
        }
        std::println!("{kept} surely kept, {turned} turned, {asked} asked in vain");
        assert!(turned > 100_000 && kept > 1_000_000 && asked > 100_000);
    }

    /// Persona 2's triangles: a quad in a slanted view, text and panels of
    /// whole texels on whole pixels (left of and above the screen too). `turn`
    /// is asked about none of them; a glyph from texel middle to texel middle
    /// is asked about and turns.
    #[test]
    fn slanted_and_whole_triangles_are_kept_unasked() {
        let size = (64.0, 256.0);
        let at = |x: f32, y: f32, u: f32, v: f32| FrameVertex { x, y, z: 0.0, w: 1.0, u: u / 64.0, v: v / 256.0, color: 1, fog: 1.0 };
        let slanted = [at(209.0, 18.0, 32.0, 64.0), at(232.0, 9.0, 62.0, 64.0), at(209.0, 47.0, 32.0, 94.0)];
        assert_eq!(surely(&slanted, size), (true, false));
        for (x, y) in [(0.0, 0.0), (-16.0, -29.0), (40.0, 200.0), (470.0, 265.0)] {
            for (pixels, u, v) in [(16.0, 0.0, 0.0), (11.0, 33.0, 224.0), (1.0, 5.0, 7.0)] {
                for (mirror_u, mirror_v) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    let corner = |k: usize| {
                        let (across, down) = ((k & 1) as f32 * pixels, (k >> 1) as f32 * pixels);
                        at(x + across, y + down, u + pixels + across * mirror_u, v + pixels + down * mirror_v)
                    };
                    for part in [[0, 1, 2], [2, 1, 3], [1, 2, 0], [3, 2, 1]] {
                        assert_eq!(surely(&part.map(corner), size), (true, false));
                    }
                }
            }
        }
        assert_eq!(surely(&[at(8.0, 8.0, 0.5, 0.5), at(18.0, 8.0, 9.5, 0.5), at(8.0, 18.0, 0.5, 9.5)], size), (false, true));
    }

    /// Whole draws, against `turn` triangle by triangle: which ones are taken
    /// at all, and their answer.
    #[test]
    fn triangle_draws_answer_as_turn_does() {
        let mut frame = crate::frame::new_boxed_frame();
        let at = |x: f32, y: f32, u: f32, v: f32| FrameVertex { x, y, z: 0.0, w: 1.0, u: u / 256.0, v: v / 256.0, color: 1, fog: 1.0 };
        // Two unused, then a slanted triangle, a whole one, a glyph's half.
        let vertices = [
            at(1.0, 1.0, 0.0, 0.0), at(1.0, 1.0, 0.0, 0.0),
            at(0.0, 0.0, 0.0, 0.0), at(20.0, 10.0, 20.0, 0.0), at(-9.0, 20.0, 0.0, 20.0),
            at(0.0, 0.0, 0.0, 0.0), at(16.0, 0.0, 16.0, 0.0), at(0.0, 16.0, 0.0, 16.0),
            at(8.0, 8.0, 0.5, 0.5), at(18.0, 8.0, 9.5, 0.5), at(8.0, 18.0, 0.5, 9.5),
        ];
        frame.vertices[..vertices.len()].copy_from_slice(&vertices);
        frame.vertex_count = vertices.len() as u32;
        let indices = [0u16, 1, 2, 3, 4, 5, 6, 7, 8];
        frame.indices[4..4 + indices.len()].copy_from_slice(&indices);
        frame.index_count = 4 + indices.len() as u32;
        let size = (256.0, 256.0);
        let draw = |first: u32, count: u32, flags: u32| Draw { first_vertex: 2, vertex_count: 9, first_index: 4 + first, index_count: count, flags: draw_flags::TEXTURED | flags, ..Draw::default() };
        let by_turn = |frame: &Frame, draw: &Draw| {
            let corners: std::vec::Vec<FrameVertex> = frame.screen_corners(draw).collect();
            (corners.chunks_exact(3).any(|part| turn(&mut [part[0], part[1], part[2]], size, None)), corners.len() / 3)
        };
        for flags in [0, draw_flags::BLEND | draw_flags::CLAMP_U, draw_flags::CULL, draw_flags::CULL | draw_flags::CULL_CCW] {
            for (first, count, turns) in [(0, 3, false), (0, 6, false), (0, 9, true), (6, 3, true), (3, 6, true), (0, 0, false)] {
                let draw = draw(first, count, flags);
                assert_eq!(any_turns(&frame, &draw, size), Some((turns, count as usize / 3)));
                assert_eq!(by_turn(&frame, &draw), (turns, count as usize / 3));
            }
        }
        // Left to the old way: part of a triangle over, other lists, filters,
        // vertices, sizes, a centre, an index past the vertices.
        assert_eq!(any_turns(&frame, &draw(0, 8, 0), size), None);
        for flags in [draw_flags::INDEX_RUNS, draw_flags::RAW_SPRITES, draw_flags::RAW_VERTICES, draw_flags::CACHED_VERTICES, draw_flags::LINEAR_FILTER] {
            assert_eq!(any_turns(&frame, &draw(0, 9, flags), size), None);
        }
        // (Nine corners are no sprites; these six are none `PATTERN` knows.)
        assert_eq!(any_turns(&frame, &draw(0, 9, draw_flags::RECTANGLES), size), None);
        let six: std::vec::Vec<FrameVertex> = frame.screen_corners(&draw(0, 6, 0)).collect();
        let turned = turn(&mut [six[0], six[1], six[2], six[3], six[4], six[5]], size, None);
        assert_eq!(any_turns(&frame, &draw(0, 6, draw_flags::RECTANGLES), size), Some((turned, 2)));
        assert_eq!(any_turns(&frame, &draw(0, 9, 0), (480.0, 256.0)), None);
        assert_eq!(any_turns(&frame, &draw(0, 9, 0), (256.0, 2048.0)), None);
        assert_eq!(any_turns(&frame, &Draw { transform: 1, ..draw(0, 9, 0) }, size), None);
        let mut centred = draw(0, 9, 0);
        centred.set_screen_centre((240.0, 136.0));
        assert_eq!(any_turns(&frame, &centred, size), None);
        assert_eq!(any_turns(&frame, &Draw { vertex_count: 5, ..draw(0, 6, 0) }, size), None);
    }

    /// Cut toward 0, and out of range from 2^20 on.
    #[test]
    fn signed_sixteenths_cut_toward_zero() {
        for k in 0..65536 {
            for value in [k as f32 / 16.0, (k as f32 / 16.0).next_up(), (k as f32 / 16.0).next_down(), k as f32 / 37.0, k as f32 * 15.99] {
                for value in [value, -value] {
                    let mut range = 0;
                    assert_eq!(signed_sixteenths(value.to_bits(), &mut range), (value * 16.0) as i32, "{value}");
                    assert!(range >= 0);
                }
            }
        }
        for value in [1_048_576.0, -1_048_576.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e38] {
            let mut range = 0;
            signed_sixteenths(value.to_bits(), &mut range);
            assert!(range < 0);
        }
    }

    #[test]
    fn sixteenths_floors() {
        for k in 0..65536 {
            for value in [k as f32 / 16.0, (k as f32 / 16.0).next_up(), (k as f32 / 16.0).next_down(), k as f32 / 37.0] {
                let expected = (0.0..4096.0).contains(&value) && value.to_bits() != 0x8000_0000;
                assert_eq!(sixteenths(value.to_bits()), expected.then(|| (value * 16.0).floor() as i32), "{value}");
            }
        }
        for value in [-0.0, -1.0, f32::NAN, f32::INFINITY, 4096.0] {
            assert_eq!(sixteenths(f32::to_bits(value)), None);
        }
    }
}
