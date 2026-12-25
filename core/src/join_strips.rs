//! Untextured 2D strips and sprites that only cut a rectangle into pieces:
//! drawn as the rectangle.
//!
//! PSP games clear in pieces 16 to 64 pixels wide, because the GE's caches
//! like them. God of War clears its depth with nine strips of 30 rectangles:
//! 1,620 corners in the frame (52 KB, written once and read four times:
//! whether they lie at one depth, whether they cover the screen, twice for
//! the GPU). Other games' clears are 8 to 30 sprites side by side.
//!
//! `strip` and `sprites` name the vertices of a PRIM that are needed: a strip
//! without some of its columns is a strip again, wound the same way, and two
//! sprites side by side are one from the first's first corner to the second's
//! last. All in the vertices' own integers.
//!
//! The same picture: the pieces lie edge to edge in one direction, upright,
//! on whole pixels, so each pixel is in one piece before and in the one
//! rectangle after; color and depth are one value for all of them, and an
//! untextured draw has nothing else that runs across it.
//!
//! Not for textured ones: joined where every piece has the same step of the
//! texture (8 + 4 + 2 + 1 pieces, both sides powers of two), God of War's
//! blurs came out up to 4 levels off on the Vita (70,000 pixels), though the
//! coordinate's slope is the same number: the GPU's coordinates depend on
//! where a triangle's corners are, too.

use core::sync::atomic::{AtomicBool, AtomicU32};

/// Untextured strips and sprites joined (debug `joinstrips`, replay
/// NATIVERES_JOIN_STRIPS).
pub static JOIN_STRIPS: AtomicBool = AtomicBool::new(true);

/// Vertices left out since the session started.
pub static LEFT_OUT: AtomicU32 = AtomicU32::new(0);

/// A vertex's fields as the PRIM has them. (Depth and color only compared.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Corner {
    /// x and y, in pixels.
    pub place: [i16; 2],
    pub depth: u16,
    pub color: u32,
}

/// The vertices of a PRIM that are kept, by number, in order.
pub struct Kept<const MOST: usize> {
    numbers: [u8; MOST],
    count: usize,
}

impl<const MOST: usize> Kept<MOST> {
    const NONE: Self = Kept { numbers: [0; MOST], count: 0 };

    pub fn as_slice(&self) -> &[u8] {
        self.numbers.get(..self.count).unwrap_or_default()
    }

    /// Two vertices more (never more than the PRIM has, at most `MOST`).
    fn add(&mut self, two: [usize; 2]) {
        if let Some(room) = self.numbers.get_mut(self.count..self.count + 2) {
            room.copy_from_slice(&two.map(|number| number as u8));
            self.count += 2;
        }
    }
}

/// The vertices of an untextured strip of `count` that draw the same picture;
/// None: all of them. `at`: a vertex by its number.
#[inline(always)]
pub fn strip<const MOST: usize>(count: usize, at: impl Fn(usize) -> Corner) -> Option<Kept<MOST>> {
    if count < 6 || count % 2 != 0 || count > MOST {
        return None;
    }
    let (first, below) = (at(0), at(1));
    // The axis the strip runs along: its first two vertices lie across it.
    let along = match (first.place[0] == below.place[0], first.place[1] == below.place[1]) {
        (true, false) => 0,
        (false, true) => 1,
        _ => return None,
    };
    let across = 1 - along;
    // Where column `k` is along the strip; None: it isn't one of the
    // rectangles' edges.
    let column = |k: usize| {
        let (a, b) = (at(2 * k), at(2 * k + 1));
        let fits = |vertex: Corner, edge: Corner| vertex.place[across] == edge.place[across] && (vertex.depth, vertex.color) == (first.depth, first.color);
        (a.place[along] == b.place[along] && fits(a, first) && fits(b, below)).then_some(a.place[along])
    };
    let mut place = column(0)?;
    let forward = column(1)? > place;
    for k in 1..count / 2 {
        let next = column(k)?;
        if next == place || (next > place) != forward {
            return None;
        }
        place = next;
    }
    let mut kept = Kept::NONE;
    kept.add([0, 1]);
    kept.add([count - 2, count - 1]);
    Some(kept)
}

/// The vertices of `count / 2` untextured sprites that draw the same picture;
/// None: all of them. (A sprite has the color and depth of its second vertex.)
#[inline(always)]
pub fn sprites<const MOST: usize>(count: usize, at: impl Fn(usize) -> Corner) -> Option<Kept<MOST>> {
    if count < 4 || count % 2 != 0 || count > MOST {
        return None;
    }
    let (mut start, mut end) = (at(0), at(1));
    let (mut kept, mut from) = (Kept::NONE, 0);
    for k in 1..count / 2 {
        let (a, b) = (at(2 * k), at(2 * k + 1));
        let side_by_side = |along: usize| {
            let across = 1 - along;
            // (Both the same way round: neither empty nor over the other.)
            let forward = end.place[along] > start.place[along];
            a.place[along] == end.place[along]
                && (a.place[across], b.place[across]) == (start.place[across], end.place[across])
                && start.place[along] != end.place[along]
                && b.place[along] != a.place[along]
                && (b.place[along] > a.place[along]) == forward
        };
        if (b.depth, b.color) != (end.depth, end.color) || !(side_by_side(0) || side_by_side(1)) {
            kept.add([from, 2 * k - 1]);
            (start, from) = (a, 2 * k);
        }
        end = b;
    }
    kept.add([from, count - 1]);
    (kept.count < count).then_some(kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    const MOST: usize = 64;

    fn corner(x: i32, y: i32) -> Corner {
        Corner { place: [x as i16, y as i16], depth: 7, color: 0xFF00_0000 }
    }

    /// A strip along x.
    fn along_x(columns: &[i32], rows: [i32; 2]) -> Vec<Corner> {
        columns.iter().flat_map(|&x| rows.map(|y| corner(x, y))).collect()
    }

    fn turned(corners: &[Corner]) -> Vec<Corner> {
        corners.iter().map(|c| Corner { place: [c.place[1], c.place[0]], ..*c }).collect()
    }

    fn kept_of(corners: &[Corner]) -> Option<Vec<u8>> {
        strip::<MOST>(corners.len(), |k| corners[k]).map(|kept| kept.as_slice().to_vec())
    }

    fn sprites_of(corners: &[Corner]) -> Option<Vec<u8>> {
        sprites::<MOST>(corners.len(), |k| corners[k]).map(|kept| kept.as_slice().to_vec())
    }

    /// God of War's depth clear: strips of 30 rectangles of 16 x 32.
    #[test]
    fn a_strip_of_one_color_is_its_rectangle() {
        let columns: Vec<_> = (0..31).map(|k| 16 * k).collect();
        let strip = along_x(&columns, [32, 64]);
        assert_eq!(kept_of(&strip), Some(vec![0, 1, 60, 61]));
        assert_eq!(kept_of(&turned(&strip)), Some(vec![0, 1, 60, 61]));
        let back: Vec<_> = columns.iter().rev().copied().collect();
        assert_eq!(kept_of(&along_x(&back, [32, 64])), Some(vec![0, 1, 60, 61]));
    }

    /// Whatever isn't edge to edge, in one color, at one depth, stays whole.
    #[test]
    fn other_strips_stay_as_they_are() {
        let columns: Vec<_> = (0..8).map(|k| 16 * k).collect();
        let whole = along_x(&columns, [0, 32]);
        assert!(kept_of(&whole).is_some());
        for k in 0..whole.len() {
            let changes: [fn(&mut Corner); 4] = [|c| c.color ^= 1, |c| c.depth += 1, |c| c.place[0] += 1, |c| c.place[1] += 1];
            for change in changes {
                let mut other = whole.clone();
                change(&mut other[k]);
                assert_eq!(kept_of(&other), None, "vertex {k}");
            }
        }
        // One that turns back over itself, one that stands still, an odd one.
        assert_eq!(kept_of(&along_x(&[0, 16, 8, 32], [0, 32])), None);
        assert_eq!(kept_of(&along_x(&[0, 16, 16, 32], [0, 32])), None);
        assert_eq!(kept_of(&whole[..15]), None);
        assert_eq!(kept_of(&whole[..4]), None);
        // A flat one, no rows apart.
        assert_eq!(kept_of(&along_x(&columns, [0, 0])), None);
    }

    /// Clears of 32 pixel wide sprites (Final Fantasy, Kenka Bancho), and a
    /// second row or another color as sprites of their own.
    #[test]
    fn sprites_side_by_side_are_one() {
        let sprite = |x: i32, y: i32, color: u32| [Corner { color: 1, depth: 9, ..corner(x, y) }, Corner { color, ..corner(x + 32, y + 100) }];
        let row = |y: i32, color: u32| (0..15).flat_map(move |k| sprite(32 * k, y, color)).collect::<Vec<_>>();
        assert_eq!(sprites_of(&row(0, 5)), Some(vec![0, 29]));
        assert_eq!(sprites_of(&turned(&row(0, 5))), Some(vec![0, 29]));
        let rows = [row(0, 5), row(100, 5)].concat();
        assert_eq!(sprites_of(&rows), Some(vec![0, 29, 30, 59]));
        let colors = [row(0, 5), row(0, 6)].concat();
        assert_eq!(sprites_of(&colors), Some(vec![0, 29, 30, 59]));
        let apart = [sprite(0, 0, 5), sprite(33, 0, 5), sprite(64, 0, 5)].concat();
        assert_eq!(sprites_of(&apart), None);
        assert_eq!(sprites_of(&row(0, 5)[..2]), None);
    }

    /// Every pixel is drawn as often as before and in the same color, over
    /// random strips and sprites (colors, gaps, steps back).
    #[test]
    fn random_ones_cover_the_same_pixels() {
        let mut state = 1u32;
        let mut next = |most: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) % most
        };
        // The colors on each pixel of a row, one after the other.
        let drawn = |pieces: &mut dyn Iterator<Item = [Corner; 2]>| {
            let mut row = vec![Vec::new(); 512];
            for [a, b] in pieces {
                let (left, right) = (a.place[0].min(b.place[0]) + 64, a.place[0].max(b.place[0]) + 64);
                (left..right).for_each(|x| row[x as usize].push((b.color, b.depth, a.place[1], b.place[1])));
            }
            row
        };
        let (mut strips, mut rows) = (0, 0);
        for _ in 0..20_000 {
            let odd = [40, 400][next(2) as usize];
            let mut columns = vec![0i32];
            for _ in 0..2 + next(8) {
                let step = if next(odd) == 0 { [0, -8][next(2) as usize] } else { [8, 16, 32][next(3) as usize] };
                columns.push(columns[columns.len() - 1] + step);
            }
            let strip = along_x(&columns, [3, 19]);
            if let Some(kept) = kept_of(&strip) {
                strips += 1;
                // (A piece's two opposite corners: the first above, the last below.)
                let pieces = |numbers: Vec<usize>| drawn(&mut numbers.chunks(2).collect::<Vec<_>>().windows(2).map(|two| [strip[two[0][0]], strip[two[1][1]]]));
                assert_eq!(pieces((0..strip.len()).collect()), pieces(kept.iter().map(|&k| k as usize).collect()));
            }
            let mut sprites = Vec::new();
            for pair in columns.windows(2) {
                let color = 5 + (next(odd) == 0) as u32;
                sprites.extend([Corner { color: next(9), ..corner(pair[0] + (next(odd) == 0) as i32, 3) }, Corner { color, ..corner(pair[1], 19) }]);
            }
            if let Some(kept) = sprites_of(&sprites) {
                rows += 1;
                assert_eq!(drawn(&mut sprites.chunks(2).map(|two| [two[0], two[1]])), drawn(&mut kept.chunks(2).map(|two| [sprites[two[0] as usize], sprites[two[1] as usize]])));
            }
        }
        assert!(strips > 3000 && rows > 3000, "{strips} {rows}");
    }
}
