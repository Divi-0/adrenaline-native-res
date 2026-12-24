//! Where a glow buffer that fades (core `feedback`) can hold light.
//!
//! Need for Speed Underground Rivals' race adds its glow buffer onto the
//! whole screen every frame: 34 instructions on each of 960x544 pixels, 5.8
//! of the frame's 39 ms of GPU time, though the buffer is black but for a
//! few lamps and tail lights (11 % of its tiles at the race's start). Where
//! it is black the add still isn't nothing: the GE dithers its result, and
//! dithering the target again changes it. That is what a much shorter
//! program does (`frame::ReadWay::Invisible`: 16 instructions), the same
//! pixels. So the display draws the same quad per rectangle of tiles, those
//! that may hold light with the add's program, the others with that one.
//!
//! Which tiles: each frame's sprites mark theirs (`Tiles`, at the
//! recording), and each fade takes its colour off all of them, so after a
//! few (NFS: four) a tile nothing was added to is black (`Lit`).
//!
//! The fade itself takes a colour off the buffer, at least to 0: where it is
//! black, nothing. It is drawn in the tiles that may hold light only
//! (`Tiles::blocks`).
//!
//! A tile is 16x16 PSP pixels, 32x32 of the 2x target's: GXM's region clip
//! works by such tiles (core `scissor::TILE`), so the parts meet without a
//! gap or a pixel drawn twice, and all are the draw's own triangles:
//! nothing is interpolated anew.

use core::sync::atomic::AtomicBool;

use crate::black_texels::Rect;

/// Debug `glowtiles` (1, the default): the glow buffer's add in two
/// programs, by tile. 0: the whole screen with the add's.
pub static LIT_TILES: AtomicBool = AtomicBool::new(true);

/// A tile's side in PSP pixels.
pub const TILE: usize = 16;
pub const COLUMNS: usize = 480 / TILE;
pub const ROWS: usize = 272 / TILE;

/// How far (in pixels) the buffer may be shifted where it is added onto the
/// screen: Need for Speed stretches it by one pixel, 481 x 273 for its 480 x
/// 272.
pub const SHIFT: f32 = 1.25;

/// How far around a painted pixel's middle the buffer's bilinear samples see
/// it: less than a texel, and the shift.
const MARGIN: f32 = 1.0 + SHIFT + 0.25;

/// Tiles of the PSP's screen: bit x of word y.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tiles([u32; ROWS]);

/// `width` x `height` tiles from tile (`x`, `y`) on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl Tiles {
    const ROW: u32 = (1 << COLUMNS) - 1;
    pub const NONE: Tiles = Tiles([0; ROWS]);
    pub const ALL: Tiles = Tiles([Self::ROW; ROWS]);

    /// Marks the tiles whose samples may see a pixel of the box `left..right`
    /// x `top..bottom` (PSP pixels).
    pub fn add_box(&mut self, [left, top, right, bottom]: [f32; 4]) {
        if ![left, top, right, bottom].iter().all(|edge| edge.is_finite()) {
            *self = Self::ALL;
            return;
        }
        // (The casts cut toward 0, where the screen begins, and saturate.)
        let span = |from: f32, to: f32, count: usize| {
            let (from, to) = (from - MARGIN, to + MARGIN);
            (to >= 0.0).then(|| (from as usize / TILE, (to as usize / TILE).min(count - 1))).filter(|(from, to)| from <= to)
        };
        if let (Some((left, right)), Some((top, bottom))) = (span(left, right, COLUMNS), span(top, bottom, ROWS)) {
            let row = (Self::ROW >> (COLUMNS - 1 - right)) & (Self::ROW << left);
            self.0[top..=bottom].iter_mut().for_each(|word| *word |= row);
        }
    }

    /// Marks the tiles holding pixels of `pixels` (PSP pixels, on the screen).
    pub fn add_pixels(&mut self, pixels: Rect) {
        if pixels.is_empty() {
            return;
        }
        let [left, top, right, bottom] = [pixels.left, pixels.top, pixels.right - 1, pixels.bottom - 1].map(|at| at.max(0) as usize / TILE);
        let (right, bottom) = (right.min(COLUMNS - 1), bottom.min(ROWS - 1));
        if left <= right && top <= bottom {
            let row = (Self::ROW >> (COLUMNS - 1 - right)) & (Self::ROW << left);
            self.0[top..=bottom].iter_mut().for_each(|word| *word |= row);
        }
    }

    /// Whether the tile in column `x` of row `y` is marked.
    pub fn contains(&self, x: usize, y: usize) -> bool {
        self.0.get(y).is_some_and(|word| word >> x & 1 != 0)
    }

    /// The marked tiles of row `y` (bit x: column x).
    pub(crate) fn row(&self, y: usize) -> u32 {
        self.0[y]
    }

    /// Marks the tiles of row `y` whose bits are set in `tiles` (bit x: column x).
    pub(crate) fn set_row(&mut self, y: usize, tiles: u32) {
        self.0[y] |= tiles & Self::ROW;
    }

    pub fn add(&mut self, other: &Tiles) {
        self.0.iter_mut().zip(&other.0).for_each(|(word, other)| *word |= other);
    }

    /// Marks the tiles whose every pixel lies inside the box `left..right` x
    /// `top..bottom` (PSP pixels), a pixel away from its sides; a side on the
    /// screen's edge (as `hidden_draws::covers_screen` takes it) has nothing
    /// beyond it.
    pub fn add_inside(&mut self, [left, top, right, bottom]: [f32; 4]) {
        use crate::hidden_draws::EDGE_SLACK;
        let inside = |tile: usize, count: usize, from: f32, to: f32| {
            let (start, end) = ((tile * TILE) as f32, ((tile + 1) * TILE) as f32);
            (start >= from + 1.0 || (tile == 0 && from <= EDGE_SLACK)) && (end <= to - 1.0 || (tile == count - 1 && to >= end - EDGE_SLACK))
        };
        let row = (0..COLUMNS).filter(|&x| inside(x, COLUMNS, left, right)).fold(0, |row, x| row | 1 << x);
        for (y, word) in self.0.iter_mut().enumerate() {
            if inside(y, ROWS, top, bottom) {
                *word |= row;
            }
        }
    }

    pub fn without(&self, other: &Tiles) -> Tiles {
        Tiles(core::array::from_fn(|y| self.0[y] & !other.0[y]))
    }

    /// The largest rectangle of marked tiles.
    pub fn largest_rect(&self) -> Option<TileRect> {
        let mut best: Option<TileRect> = None;
        for y in 0..ROWS {
            let mut columns = Self::ROW;
            for (height, word) in (1..).zip(&self.0[y..]) {
                columns &= word;
                let mut left = columns;
                while left != 0 {
                    let x = left.trailing_zeros();
                    let width = (left >> x).trailing_ones();
                    if width as usize * height > best.map_or(0, |best| best.width * best.height) {
                        best = Some(TileRect { x: x as usize, y, width: width as usize, height });
                    }
                    left &= !(((1u32 << width) - 1) << x);
                }
            }
        }
        best
    }

    pub fn others(&self) -> Tiles {
        Tiles(self.0.map(|word| !word & Self::ROW))
    }

    pub fn count(&self) -> u32 {
        self.0.iter().map(|word| word.count_ones()).sum()
    }

    /// With the tiles at the opposite edge of marked ones at an edge: a
    /// sample half a texel past the buffer's edge wraps around.
    pub fn wrapped(mut self) -> Tiles {
        let last = COLUMNS - 1;
        for word in &mut self.0 {
            *word |= (*word & 1) << last | *word >> last;
        }
        let ends = self.0[0] | self.0[ROWS - 1];
        (self.0[0], self.0[ROWS - 1]) = (ends, ends);
        self
    }

    /// Whole blocks of 2x2 tiles, for a target of PSP pixels 1:1: there a
    /// tile of GXM's region clip is such a block, and two rectangles in one
    /// would both draw all of it.
    pub fn blocks(mut self) -> Tiles {
        const LEFT: u32 = 0x5555_5555;
        for rows in self.0.chunks_mut(2) {
            let word = rows.iter().fold(0, |all, word| all | word);
            let left = (word | word >> 1) & LEFT;
            rows.fill((left | left << 1) & Self::ROW);
        }
        self
    }

    /// The marked tiles as rectangles, each tile in one of them.
    pub fn rects(mut self) -> impl Iterator<Item = TileRect> {
        let mut y = 0;
        core::iter::from_fn(move || {
            while y < ROWS && self.0[y] == 0 {
                y += 1;
            }
            let word = *self.0.get(y)?;
            let x = word.trailing_zeros();
            let width = (word >> x).trailing_ones();
            let mask = ((1u32 << width) - 1) << x;
            let height = self.0[y..].iter().take_while(|&&word| word & mask == mask).count();
            self.0[y..y + height].iter_mut().for_each(|word| *word &= !mask);
            Some(TileRect { x: x as usize, y, width: width as usize, height })
        })
    }
}

/// The fades kept apart: with a colour so small that light lasts more of
/// them, tiles may stay marked longer than they hold light.
const LAYERS: usize = 8;

/// What a fade's colour takes off a pixel for certain: less than the colour
/// itself, by the 565 target's steps (at most 7 of 255 up) and a dither (at
/// most 7).
const SLACK: u32 = 16;

/// Marked tiles and the brightest a pixel in them can be.
#[derive(Clone, Copy)]
struct Layer {
    brightest: u32,
    tiles: Tiles,
}

/// What the display knows of its glow buffer's light.
#[derive(Clone, Copy)]
pub struct Lit {
    /// By the fades since their sprites were added, the newest first.
    layers: [Layer; LAYERS],
}

impl Default for Lit {
    fn default() -> Self {
        Self::UNKNOWN
    }
}

impl Lit {
    const BLACK: Lit = Lit { layers: [Layer { brightest: 255, tiles: Tiles::NONE }; LAYERS] };

    /// Anything may be lit, until enough fades have passed.
    pub const UNKNOWN: Lit = {
        let mut lit = Self::BLACK;
        lit.layers[0].tiles = Tiles::ALL;
        lit
    };

    /// The buffer was cleared.
    pub fn clear(&mut self) {
        *self = Self::BLACK;
    }

    /// Sprites were added in these tiles.
    pub fn add(&mut self, tiles: &Tiles) {
        self.layers[0].tiles.add(tiles);
    }

    /// `color` was taken off every pixel.
    pub fn fade(&mut self, color: u32) {
        let least = (color & 0xFF).min(color >> 8 & 0xFF).min(color >> 16 & 0xFF);
        for layer in &mut self.layers {
            layer.brightest = layer.brightest.saturating_sub(least.saturating_sub(SLACK));
            if layer.brightest == 0 {
                layer.tiles = Tiles::NONE;
            }
        }
        // The oldest two together, under the younger one's bound, the higher,
        // if that has any tiles.
        let oldest = self.layers[LAYERS - 1];
        let younger = &mut self.layers[LAYERS - 2];
        if younger.tiles == Tiles::NONE {
            *younger = oldest;
        } else {
            younger.tiles.add(&oldest.tiles);
        }
        self.layers.copy_within(..LAYERS - 1, 1);
        self.layers[0] = Self::BLACK.layers[0];
    }

    /// The tiles whose samples may not be black.
    pub fn tiles(&self) -> Tiles {
        let mut tiles = Tiles::NONE;
        self.layers.iter().for_each(|layer| tiles.add(&layer.tiles));
        tiles.wrapped()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FADE: u32 = 0xFF50_7882; // NFS: 130, 120, 80

    fn marked(tiles: &Tiles, x: usize, y: usize) -> bool {
        tiles.0[y / TILE] >> (x / TILE) & 1 != 0
    }

    #[test]
    fn tiles_inside_a_box_and_their_largest_rectangle() {
        let inside = |bounds| {
            let mut tiles = Tiles::NONE;
            tiles.add_inside(bounds);
            tiles
        };
        assert_eq!(inside([0.0, 0.0, 480.0, 272.0]), Tiles::ALL);
        assert_eq!(inside([0.01, 0.01, 480.9, 272.9]), Tiles::ALL);
        // A pixel of room at each side.
        assert_eq!(inside([15.0, 0.0, 480.0, 272.0]).count(), 29 * 17);
        assert_eq!(inside([15.5, 0.0, 480.0, 272.0]).count(), 28 * 17);
        assert_eq!(inside([0.0, 0.0, 480.0, 256.5]).count(), 30 * 15);
        assert_eq!(inside([10.0, 10.0, 20.0, 20.0]), Tiles::NONE);
        assert_eq!(Tiles::NONE.largest_rect(), None);
        let mut hole = Tiles::NONE;
        hole.add_box([104.0, 104.0, 105.0, 105.0]); // tile 6, 6
        assert_eq!(hole.count(), 1);
        // Right of it: 23 x 17 tiles.
        assert_eq!(Tiles::ALL.without(&hole).largest_rect(), Some(TileRect { x: 7, y: 0, width: 23, height: 17 }));
    }

    #[test]
    fn a_box_marks_its_tiles_and_the_samples_around_it() {
        let of = |edges: [f32; 4]| {
            let mut tiles = Tiles::NONE;
            tiles.add_box(edges);
            tiles
        };
        assert_eq!(of([19.0, 20.0, 29.0, 28.0]).rects().collect::<Vec<_>>(), [TileRect { x: 1, y: 1, width: 1, height: 1 }]);
        assert_eq!(of([17.0, 20.0, 31.0, 28.0]).rects().collect::<Vec<_>>(), [TileRect { x: 0, y: 1, width: 3, height: 1 }]);
        assert_eq!(of([-50.0, -50.0, 600.0, 400.0]), Tiles::ALL);
        assert_eq!(of([470.0, 260.0, 1.0e12, 1.0e12]).rects().collect::<Vec<_>>(), [TileRect { x: 29, y: 16, width: 1, height: 1 }]);
        for outside in [[-50.0, 0.0, -10.0, 9.0], [500.0, 0.0, 520.0, 9.0], [0.0, 290.0, 9.0, 300.0]] {
            assert_eq!(of(outside), Tiles::NONE);
        }
        assert_eq!(of([f32::NAN, 0.0, 1.0, 1.0]), Tiles::ALL);
        assert_eq!(of([0.0, 0.0, f32::INFINITY, 1.0]), Tiles::ALL);
    }

    /// Every tile in one rectangle, of the marked ones or of the others.
    #[test]
    fn the_rectangles_are_the_tiles_once() {
        let mut seed = 7u32;
        for density in 0..200 {
            let mut tiles = Tiles::NONE;
            for word in &mut tiles.0 {
                for x in 0..COLUMNS {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *word |= ((seed >> 8) % 200 < density) as u32 * (1 << x);
                }
            }
            let mut drawn = [[0; COLUMNS]; ROWS];
            for (value, part) in [(1, tiles), (2, tiles.others())] {
                for rect in part.rects() {
                    for row in &mut drawn[rect.y..rect.y + rect.height] {
                        row[rect.x..rect.x + rect.width].iter_mut().for_each(|tile| *tile += value);
                    }
                }
            }
            for (y, row) in drawn.iter().enumerate() {
                for (x, &tile) in row.iter().enumerate() {
                    assert_eq!(tile == 1, marked(&tiles, x * TILE, y * TILE));
                    assert!(tile == 1 || tile == 2, "{tile}");
                }
            }
            assert_eq!(tiles.count() + tiles.others().count(), (COLUMNS * ROWS) as u32);
        }
    }

    /// The rectangles of blocks begin and end between blocks: none shares a
    /// 32x32 tile of a 1x target with another.
    #[test]
    fn blocks_of_tiles_share_no_tile_of_a_1x_target() {
        let mut seed = 3u32;
        for _ in 0..200 {
            let mut tiles = Tiles::NONE;
            for word in &mut tiles.0 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *word = (seed >> 4) & (seed >> 9) & (seed << 3) & Tiles::ROW;
            }
            let blocks = tiles.blocks();
            assert!(tiles.0.iter().zip(&blocks.0).all(|(word, block)| word & !block == 0));
            for rect in blocks.rects() {
                assert_eq!((rect.x % 2, rect.width % 2, rect.y % 2), (0, 0, 0), "{rect:?}");
                assert!(rect.height % 2 == 0 || rect.y + rect.height == ROWS, "{rect:?}");
            }
        }
        assert_eq!(Tiles::ALL.blocks(), Tiles::ALL);
        assert_eq!(Tiles::NONE.blocks(), Tiles::NONE);
    }

    /// Lamps moving over a buffer that saturates, is faded and cut to 5 bits
    /// (rounding up where it can): every pixel with light, and those whose
    /// samples reach it, lies in a marked tile; a lamp's tiles are free
    /// again a few fades after it has gone.
    #[test]
    fn light_is_only_in_marked_tiles() {
        let mut buffer = vec![[0i32; 480]; 272];
        let mut lit = Lit::UNKNOWN;
        buffer.iter_mut().for_each(|row| row.fill(255));
        let mut fewest = u32::MAX;
        for frame in 0..60usize {
            let take = 80; // the least of the colour's channels
            buffer.iter_mut().flatten().for_each(|pixel| {
                let left = (*pixel - take).max(0) & !7;
                *pixel = left | left >> 5;
            });
            lit.fade(FADE);
            let (x, y) = (7 * frame + 5, 3 * frame + 9);
            if frame % 20 < 14 {
                let mut tiles = Tiles::NONE;
                tiles.add_box([x as f32, y as f32, x as f32 + 22.0, y as f32 + 9.0]);
                lit.add(&tiles);
                buffer[y..y + 9].iter_mut().for_each(|row| row[x..x + 22].iter_mut().for_each(|pixel| *pixel = (*pixel + 200).min(255)));
            }
            let tiles = lit.tiles();
            for (y, row) in buffer.iter().enumerate() {
                for (x, _) in row.iter().enumerate().filter(|(_, &pixel)| pixel != 0) {
                    for (dx, dy) in [(-1, -1), (1, -1), (-1, 1), (1, 1)] {
                        let wrap = |at: usize, by: isize, size: usize| (at + size).wrapping_add_signed(by) % size;
                        assert!(marked(&tiles, wrap(x, dx, 480), wrap(y, dy, 272)), "frame {frame} at {x}, {y}");
                    }
                }
            }
            fewest = fewest.min(tiles.count());
            assert!(frame < 4 || tiles.count() < 40, "frame {frame}: {}", tiles.count());
        }
        assert_eq!(fewest, 0, "all black in the pauses");
        lit.add(&Tiles::ALL);
        lit.clear();
        assert_eq!(lit.tiles(), Tiles::NONE);
    }

    /// A fade that takes (almost) nothing off never makes a tile black.
    #[test]
    fn a_weak_fade_keeps_the_tiles() {
        let mut lit = Lit::UNKNOWN;
        (0..100).for_each(|_| lit.fade(0xFF10_FFFF));
        assert_eq!(lit.tiles(), Tiles::ALL);
        // 34 - 16 a fade: 15 fades.
        (0..14).for_each(|_| lit.fade(0xFF22_FFFF));
        assert_eq!(lit.tiles(), Tiles::ALL);
        (0..20).for_each(|_| lit.fade(0xFF22_FFFF));
        assert_eq!(lit.tiles(), Tiles::NONE);
    }
}
