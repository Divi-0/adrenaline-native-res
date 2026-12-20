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

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::frame::{draw_flags, Draw, Frame, FrameVertex};
use crate::texel_grid::{turn, MAX_CENTRE_CORNERS};
use crate::texture::prefetch_line;

/// Nearest draws of sprites go this way (debug `quickturns`, default on);
/// off: every corner through `turn`, as before 2026-12-20 (the same corners).
pub static QUICK_TURNS: AtomicBool = AtomicBool::new(true);

/// Sprites placed here, and of them those `turn` was asked about.
pub static PLACED: AtomicU32 = AtomicU32::new(0);
pub static ASKED: AtomicU32 = AtomicU32::new(0);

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

impl<'a> Sprites<'a> {
    /// The sprites of a nearest `draw` in through mode with a texture of
    /// `size` texels; None: not such a draw, or `QUICK_TURNS` is off.
    pub(crate) fn of(frame: &'a Frame, draw: &Draw, size: (f32, f32)) -> Option<Sprites<'a>> {
        const OTHERS: u32 = draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES | draw_flags::LINEAR_FILTER;
        if draw.flags & (OTHERS | draw_flags::RECTANGLES) != draw_flags::RECTANGLES
            || draw.transform != 0
            || draw.screen_centre().is_some()
            || !QUICK_TURNS.load(Ordering::Relaxed)
        {
            return None;
        }
        // (1 / size is exact then.)
        let is_power = |size: f32| (size as u32).is_power_of_two() && size <= 1024.0;
        let (list, rest) = frame.stored_list(draw)?.as_chunks::<6>();
        if !rest.is_empty() || 6 * list.len() > MAX_CENTRE_CORNERS || !is_power(size.0) || !is_power(size.1) {
            return None;
        }
        let first = draw.first_vertex as usize;
        let vertices = frame.vertices.get(first..first.checked_add(draw.vertex_count as usize)?)?;
        // (Checked once for all corners.)
        if list.as_flattened().iter().any(|&index| index as usize >= vertices.len()) {
            return None;
        }
        Some(Sprites { vertices, list, size, texel: (1.0 / size.0, 1.0 / size.1) })
    }

    pub(crate) fn corner_count(&self) -> usize {
        6 * self.list.len()
    }

    fn part(&self, list: &[u16; 6]) -> [&'a FrameVertex; 6] {
        list.map(|index| {
            debug_assert!((index as usize) < self.vertices.len());
            // Safe: `of` checked every index of the list.
            unsafe { self.vertices.get_unchecked(index as usize) }
        })
    }

    /// Whether `turn` moves any of them (`classify_nearest`).
    #[inline(never)]
    pub(crate) fn any_turns(&self) -> bool {
        self.list.iter().any(|list| {
            let part = self.part(list);
            match self.find(&part, &mut [Edges::default(); 2]) {
                Found::Turned => true,
                Found::Kept => false,
                Found::Ask => turn(&mut part.map(|corner| *corner), self.size, None),
            }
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
                    let mut part = part.map(|corner| *corner);
                    turn(&mut part, self.size, None);
                    *slots = part;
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
        assert_eq!(sprites.any_turns(), turned, "{corners:?} {size:?}");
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
