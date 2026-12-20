//! The edge lines of a window frame, drawn as plain color.
//!
//! A window frame (Final Fantasy's menu: eight sprites of a 32x32 index
//! texture around the window) is sampled at the PSP pixel's centre as a
//! whole (`GridSampling::centre`), by a program that costs about ten times a
//! plain color. Its edges are lines, one index all along
//! (`TexelMask::line`), stretched over hundreds of pixels.
//!
//! Why a pixel row of such an edge is one color: a sprite has one plane for
//! u and one for v (`UvPlane`), each of one screen axis alone, so every pixel
//! of the row has the same v: the same two texel rows and the same fraction f
//! between them. Along the row the filter mixes texels k and k + 1 of each: as
//! long as both lie on the line they are one value a, and (a (16 - e) + a
//! e) >> 4 = a for every fraction e. So all of the row is (a (16 - f) + b f)
//! >> 4 of the two lines' values, and the texture function makes one color of
//! it and the sprite's. Columns alike. Only towards the tile's ends does the
//! filter reach the next tile's texels.
//!
//! `split_tiles` cuts those pixel rows off as rectangles of one color on whole
//! PSP pixels, left out where their alpha is 0; the tiles' ends, and tiles
//! that aren't lines, keep the program. Every pixel is covered once, as
//! before: the tiles must not overlap, so their order doesn't matter either.

use super::*;
use crate::texture::{self, TexelMask};
use crate::zero_alpha;

/// Window frames with their lines as plain color (debug `linetiles`, default
/// on); off: all of it at the PSP pixel's centre, as before 2026-12-20.
pub static LINE_TILES: AtomicBool = AtomicBool::new(true);

/// The most sprites of a draw looked at (a window frame: 8, or 9 with its
/// middle).
const MOST_TILES: usize = 9;
/// The most corners `Split::centre` gives: a tile's two ends.
pub const MOST_CORNERS: usize = 12 * MOST_TILES;
/// The most lines of a draw (a frame's four edges, 8 pixels deep: 32).
pub const MOST_LINES: usize = 48;

/// The fewest PSP pixels on lines worth a draw of their own (four fragments
/// each, ~35 ns of GPU time saved a fragment; a draw costs the display
/// thread ~10-20 us).
const LEAST_PIXELS: i32 = 512;

/// PSP pixels of one color: left, top, right, bottom.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Line {
    pub area: [i16; 4],
    pub color: u32,
}

/// A window frame in two parts (`split_tiles`).
pub struct Split {
    corners: [FrameVertex; MOST_CORNERS],
    corner_count: usize,
    lines: [Line; MOST_LINES],
    line_count: usize,
    /// The sprites' depth.
    pub z: f32,
}

impl Split {
    /// The corners sampled at the PSP pixel's centre, placed as
    /// `placed_corners` places them (three a triangle).
    pub fn centre(&self) -> &[FrameVertex] {
        &self.corners[..self.corner_count]
    }

    /// The plain colors: the draw's blend, no texture.
    pub fn lines(&self) -> &[Line] {
        &self.lines[..self.line_count]
    }
}

/// `draw` without its texture: the state its lines are drawn in.
pub fn untextured(draw: &Draw) -> Draw {
    let texture = draw_flags::TEXTURED | draw_flags::LINEAR_FILTER | draw_flags::CLAMP_U | draw_flags::CLAMP_V | draw_flags::RECTANGLES;
    Draw { flags: draw.flags & !texture, ..*draw }
}

/// `draw`, sampled at the PSP pixel's centre as `grid` says, with the lines
/// of its texture (`mask`) as plain colors and what is left of it. None: not
/// worth it, or a draw this can't tell of.
///
/// Only sprites of a 4-bit index texture onto an 8-bit target that keep it at
/// alpha 0 (`zero_alpha::keeps_target`), without fog, color doubling or a
/// test: there a color is the textured program's output.
#[inline(never)]
pub fn split_tiles(frame: &Frame, draw: &Draw, grid: &GridSampling, mask: &TexelMask) -> Option<Split> {
    use crate::frame::test_flags::{ALPHA_TEST, COLOR_TEST, DEPTH_TEST, STENCIL_TEST};
    let plain = draw_flags::RECTANGLES | draw_flags::RAW_VERTICES | draw_flags::CULL | draw_flags::FOG | draw_flags::DOUBLE_COLOR;
    if !LINE_TILES.load(Ordering::Relaxed)
        || !PIXEL_EDGES.load(Ordering::Relaxed)
        || !(grid.centre && grid.upright && grid.triangles % 2 == 0 && grid.triangles <= 2 * MOST_TILES)
        || draw.flags & plain != draw_flags::RECTANGLES
        || draw.transform != 0
        || draw.tests & (ALPHA_TEST | DEPTH_TEST | STENCIL_TEST | COLOR_TEST) != 0
        || !mask.has_lines()
        || !zero_alpha::keeps_target(frame, draw)
        || frame.separate_specular(draw)
    {
        return None;
    }
    let texture = frame.textures().get(draw.texture as usize).filter(|texture| texture.format == texture::format::CLUT4)?;
    let words = &frame.palette_words[..(frame.palette_word_count as usize).min(frame.palette_words.len())];
    let start = (texture.palette_offset as usize).min(words.len());
    let end = (start + texture.palette_word_count as usize).min(words.len());
    let mut colors = [0u32; 256];
    texture::palette_rgba(texture, &words[start..end], &mut colors);
    let source = Source {
        mask,
        colors,
        size: [texture.width as i32, texture.height as i32],
        clamp: [draw.flags & draw_flags::CLAMP_U != 0, draw.flags & draw_flags::CLAMP_V != 0],
    };
    split(&mut frame.screen_corners(draw), grid.triangles / 2, &source, viewport_centre(frame, draw))
}

/// The texture.
struct Source<'a> {
    mask: &'a TexelMask,
    /// The colors of its indices (the first 16).
    colors: [u32; 256],
    size: [i32; 2],
    clamp: [bool; 2],
}

/// `split_tiles` for `count` sprites' corners (six each).
fn split(corners: &mut dyn Iterator<Item = FrameVertex>, count: usize, source: &Source, centre: Option<(f32, f32)>) -> Option<Split> {
    let mut split = Split { corners: [FrameVertex::default(); MOST_CORNERS], corner_count: 0, lines: [Line::default(); MOST_LINES], line_count: 0, z: 0.0 };
    let mut tiles = [[0i32; 4]; MOST_TILES];
    let mut pixels = 0;
    for tile in 0..count {
        let mut part = [FrameVertex::default(); 6];
        for slot in part.iter_mut() {
            *slot = corners.next()?;
        }
        let first = part[0];
        split.z = first.z;
        if part.iter().any(|c| c.color != first.color || c.z != first.z || c.w != first.w) || !part.chunks_exact(3).all(is_upright) {
            return None;
        }
        let placing = Placing::new(&part, true, centre, (source.size[0] as f32, source.size[1] as f32));
        let edges = placing.edges;
        let (across, down) = (ends(&edges.map(|edge| edge.0)), ends(&edges.map(|edge| edge.1)));
        let area = [across.0, down.0, across.1, down.1];
        // (Corners as whole numbers of 16 bits; no pixel: nothing to see to.)
        if area.iter().any(|&at| at as i16 as i32 != at) || across.0 >= across.1 || down.0 >= down.1 {
            return None;
        }
        if tiles[..tile].iter().any(|other| area[0] < other[2] && other[0] < area[2] && area[1] < other[3] && other[1] < area[3]) {
            return None;
        }
        tiles[tile] = area;
        let lines = split.line_count;
        let cut = cut(area, &placing.planes, source, first.color, &mut split);
        match cut {
            Some((axis, [from, to])) => {
                // What is left at the two ends, on the same planes.
                for line in &split.lines[lines..split.line_count] {
                    pixels += (line.area[2] - line.area[0]) as i32 * (line.area[3] - line.area[1]) as i32;
                }
                for (from, to) in [(area[axis], from), (to, area[axis + 2])] {
                    if from < to {
                        let mut end = area;
                        (end[axis], end[axis + 2]) = (from, to);
                        let [left, top, right, bottom] = end;
                        let corners = [(left, top), (right, top), (left, bottom), (right, bottom)].map(|edge| placing.corner(&first, edge));
                        split.push_corners(&[0, 1, 2, 1, 3, 2].map(|k: usize| corners[k]));
                    }
                }
            }
            None => {
                for (corner, edge) in part.iter_mut().zip(edges) {
                    *corner = placing.corner(corner, edge);
                }
                split.push_corners(&part);
            }
        }
    }
    (corners.next().is_none() && split.corner_count != 0 && pixels >= LEAST_PIXELS).then_some(split)
}

impl Split {
    fn push_corners(&mut self, corners: &[FrameVertex]) {
        self.corners[self.corner_count..][..corners.len()].copy_from_slice(corners);
        self.corner_count += corners.len();
    }
}

/// The lines of the tile `area`, pushed into `split`: the axis they run
/// along (0: x) and the pixels on it they cover. None, none pushed: there are
/// no lines, or no room for them.
fn cut(area: [i32; 4], planes: &[UvPlane; 2], source: &Source, color: u32, split: &mut Split) -> Option<(usize, [i32; 2])> {
    if planes[0].ky != 0 || planes[1].kx != 0 {
        return None; // turned
    }
    let before = split.line_count;
    'axis: for axis in 0..2 {
        let other = 1 - axis;
        let (low, high) = (area[axis], area[axis + 2]);
        let Some((cell, [from, to])) = inside_a_cell(planes, axis, [low, high], source.size[axis]) else { continue };
        split.line_count = before;
        for pixel in area[other]..area[other + 2] {
            let at = sample(planes, other, pixel, source.size[other]);
            // The line's color in the two texels (the second only if it counts).
            let mut lines = [0u32; 2];
            for (next, line) in lines.iter_mut().enumerate().take(1 + (at & 15 != 0) as usize) {
                let size = source.size[other];
                let texel = (at >> 4) + next as i32;
                let texel = if source.clamp[other] { texel.clamp(0, size - 1) } else { texel & (size - 1) };
                let Some(index) = source.mask.line(axis, cell as usize, texel as usize) else { continue 'axis };
                *line = source.colors[index as usize];
            }
            let mixed = mix(lines[0], lines[1], at as u32 & 15);
            let color = modulate(mixed, color);
            if color >> 24 == 0 {
                continue; // keeps the target
            }
            let mut row = [from as i16, pixel as i16, to as i16, pixel as i16 + 1];
            if axis == 1 {
                row = [row[1], row[0], row[3], row[2]];
            }
            let Some(slot) = split.lines.get_mut(split.line_count) else {
                split.line_count = before;
                return None;
            };
            *slot = Line { area: row, color };
            split.line_count += 1;
        }
        return Some((axis, [from, to]));
    }
    split.line_count = before;
    None
}

/// The GE's sample at the centre of `pixel` on `axis` (0: x, of u; 1: y, of
/// v) in 1/16 texels, half a texel back: its filter mixes the texel of >> 4
/// and the next by & 15. (Not inlined: seven places, in 64 bits.)
#[inline(never)]
fn sample(planes: &[UvPlane; 2], axis: usize, pixel: i32, texels: i32) -> i32 {
    let at = (pixel << 4) + 8;
    let (x, y) = if axis == 0 { (at, 0) } else { (0, at) };
    (planes[axis].at(x, y) * (16 * texels) as f32) as i32 - 8
}

/// The pixels of `low .. high` whose filter reads only texels of one cell of 8
/// (a line's length, `TexelMask::line`), with a sixteenth to spare, and the
/// cell. (The samples only rise or only fall: one run, around the middle.)
fn inside_a_cell(planes: &[UvPlane; 2], axis: usize, [low, high]: [i32; 2], texels: i32) -> Option<(i32, [i32; 2])> {
    let middle = (low + high) >> 1;
    let cell = sample(planes, axis, middle, texels) >> 7;
    if cell < 0 || 8 * (cell + 1) > texels {
        return None;
    }
    let inside = |pixel: i32| (128 * cell + 1..=128 * cell + 16 * 7 - 1).contains(&sample(planes, axis, pixel, texels));
    if !inside(middle) {
        return None;
    }
    // The pixel furthest from the middle towards `end` that is inside.
    let furthest = |end: i32| {
        let (mut is, mut is_not) = (middle, end);
        while (is - is_not).abs() > 1 {
            let between = (is + is_not) >> 1;
            if inside(between) {
                is = between;
            } else {
                is_not = between;
            }
        }
        is
    };
    Some((cell, [furthest(low - 1), furthest(high) + 1]))
}

/// The GE's lerp of two texels by `f` sixteenths, each channel cut to 8 bits.
fn mix(a: u32, b: u32, f: u32) -> u32 {
    // (Two channels at a time: at most 255 x 16 each.)
    let pair = |shift: u32| (((a >> shift & 0xFF_00FF) * (16 - f) + (b >> shift & 0xFF_00FF) * f) >> 4 & 0xFF_00FF) << shift;
    pair(0) | pair(8)
}

/// The GE's "modulate" of a texel with the vertex color (`GeShade`).
fn modulate(texel: u32, color: u32) -> u32 {
    if color == u32::MAX {
        return texel;
    }
    [0, 8, 16, 24].iter().fold(0, |out, &shift| out | (((color >> shift & 0xFF) + 1) * (texel >> shift & 0xFF) >> 8) << shift)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::TextureDescriptor;
    use std::vec::Vec;

    const COLOR: u32 = 0xFFFF_FFFF;

    /// A 32x32 window frame texture's indices: a frame of 24x24 texels, its
    /// lines 8 deep, numbered by their distance from the outside (the
    /// innermost two transparent: index 0), something else below and beside.
    fn texel(x: i32, y: i32) -> u32 {
        if x >= 24 || y >= 24 {
            return ((x * 7 + y * 5) % 16) as u32;
        }
        let edge = x.min(23 - x).min(y).min(23 - y);
        if edge >= 6 { 0 } else { 1 + edge as u32 + 6 * (x > y) as u32 }
    }

    fn descriptor() -> TextureDescriptor {
        TextureDescriptor { address: 0x0890_0000, buffer_width: 32, width: 32, height: 32, format: texture::format::CLUT4, swizzled: 0, flags: 0, clut_format: 0, palette_offset: 0, palette_word_count: 0, palette_hash: 0 }
    }

    fn mask() -> TexelMask {
        let data: Vec<u8> = (0..32 * 16).map(|i| (texel(2 * (i % 16), i / 16) | texel(2 * (i % 16) + 1, i / 16) << 4) as u8).collect();
        texture::texel_mask(&data, &descriptor()).unwrap()
    }

    fn source(mask: &TexelMask) -> Source<'_> {
        let mut colors = [0u32; 256];
        for (index, color) in colors.iter_mut().enumerate().take(16).skip(1) {
            *color = 0xFF00_0000 | 0x0012_3456u32.wrapping_mul(index as u32 * 3 + 1) & 0x00FF_FFFF;
        }
        Source { mask, colors, size: [32; 2], clamp: [true; 2] }
    }

    /// A sprite as `Frame::screen_corners` gives it, texels `t`.
    fn tile([left, top, right, bottom]: [f32; 4], [t_left, t_top, t_right, t_bottom]: [f32; 4]) -> Vec<FrameVertex> {
        let corner = |x: f32, y: f32, u: f32, v: f32| FrameVertex { x, y, w: 1.0, u: u / 32.0, v: v / 32.0, color: COLOR, ..FrameVertex::default() };
        let (tr, bl) = (corner(right, top, t_right, t_top), corner(left, bottom, t_left, t_bottom));
        [corner(left, top, t_left, t_top), tr, bl, tr, corner(right, bottom, t_right, t_bottom), bl].to_vec()
    }

    /// Final Fantasy's frame around (left, top, right, bottom).
    fn window([left, top, right, bottom]: [f32; 4]) -> Vec<FrameVertex> {
        let (x, y) = ([left, left + 8.0, right - 8.0, right], [top, top + 8.0, bottom - 8.0, bottom]);
        let t = [0.0, 8.0, 16.0, 24.0];
        [(0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (1, 2), (2, 1), (0, 1)]
            .iter()
            .flat_map(|&(i, j)| tile([x[i], y[j], x[i + 1], y[j + 1]], [t[i], t[j], t[i + 1], t[j + 1]]))
            .collect()
    }

    fn split_of(corners: &[FrameVertex], source: &Source) -> Option<Split> {
        split(&mut corners.iter().copied(), corners.len() / 6, source, None)
    }

    /// The GE's color at a pixel of a sprite (ppsspp-ref Rasterizer.cpp
    /// `GetTextureCoordinatesGE`, Sampler.cpp `SampleLinearLevelT`).
    fn ge_color(tile: &[FrameVertex], source: &Source, px: i32, py: i32) -> u32 {
        let (x, y) = ([0, 1, 2].map(|k: usize| subpixel(tile[k].x, None)), [0, 1, 2].map(|k: usize| subpixel(tile[k].y, None)));
        let at = |t: [f32; 3]| (UvPlane::new(x, y, t.map(|t| t as f64)).at((px << 4) + 8, (py << 4) + 8) * 512.0) as i32 - 8;
        let (u, v) = (at([0, 1, 2].map(|k| tile[k].u)), at([0, 1, 2].map(|k| tile[k].v)));
        let color = |x: i32, y: i32| source.colors[texel(x.clamp(0, 31), y.clamp(0, 31)) as usize];
        let row = |y: i32| mix(color(u >> 4, y), color((u >> 4) + 1, y), u as u32 & 15);
        mix(row(v >> 4), row((v >> 4) + 1), v as u32 & 15)
    }

    /// Every pixel of `corners` as the GE has it: on a line of its color, in
    /// the part left over at the GE's sample, or transparent and in none.
    /// How many lie on lines, and how many are left over.
    fn check(corners: &[FrameVertex], source: &Source) -> (i32, i32) {
        let split = split_of(corners, source).expect("no split");
        let (mut on_lines, mut left) = (0, 0);
        for tile in corners.chunks_exact(6) {
            for py in tile[0].y as i32..tile[4].y as i32 {
                for px in tile[0].x as i32..tile[4].x as i32 {
                    let wanted = ge_color(tile, source, px, py);
                    let lines: Vec<_> = split.lines().iter().filter(|line| {
                        let [left, top, right, bottom] = line.area.map(i32::from);
                        px >= left && px < right && py >= top && py < bottom
                    }).collect();
                    let rest: Vec<_> = split.centre().chunks_exact(6).filter(|c| px >= c[0].x as i32 && px < c[4].x as i32 && py >= c[0].y as i32 && py < c[4].y as i32).collect();
                    match (&lines[..], &rest[..]) {
                        ([line], []) => {
                            assert_eq!(line.color, wanted, "pixel {px},{py}");
                            on_lines += 1;
                        }
                        ([], []) => assert_eq!(wanted >> 24, 0, "pixel {px},{py} in no part"),
                        ([], [_]) => left += 1,
                        _ => panic!("pixel {px},{py} covered twice"),
                    }
                }
            }
        }
        (on_lines, left)
    }

    /// Final Fantasy's menu and load-screen windows: the edges are colors but
    /// for a sixteenth at each end, each as the GE mixes it.
    #[test]
    fn a_window_frames_edges_are_lines_of_the_ges_colors() {
        let mask = mask();
        let source = source(&mask);
        for area in [[32.0, 16.0, 448.0, 256.0], [336.0, 16.0, 448.0, 52.0], [32.0, 16.0, 336.0, 52.0], [32.0, 224.0, 448.0, 256.0]] {
            let (on_lines, left) = check(&window(area), &source);
            assert!(on_lines > 2 * left, "{area:?}: {on_lines} on lines, {left} left");
        }
    }

    /// Edges of every length, forward and mirrored, through mode or halfway
    /// between pixels.
    #[test]
    fn lines_of_every_length_have_the_ges_colors() {
        let mask = mask();
        let source = source(&mask);
        let mut lengths = 0;
        for length in 100..=440 {
            for (left, top, flipped) in [(0.0, 0.0, false), (33.0, 17.0, false), (36.5, 24.5, true)] {
                let (near, far) = if flipped { (16.0, 8.0) } else { (8.0, 16.0) };
                let length = length as f32;
                let both = [tile([left, top, left + length, top + 8.0], [near, 0.0, far, 8.0]), tile([left, top + 8.0, left + 8.0, top + 8.0 + length], [16.0, near, 24.0, far])].concat();
                if left == 36.5 {
                    // (`check` takes the corners for pixel edges.)
                    assert!(split_of(&both, &source).is_some());
                } else {
                    check(&both, &source);
                }
                lengths += 1;
            }
        }
        assert_eq!(lengths, 3 * 341);
    }

    #[test]
    fn frames_that_overlap_or_differ_in_color_stay_whole() {
        let mask = mask();
        let source = source(&mask);
        let frame = window([32.0, 16.0, 448.0, 256.0]);
        assert!(split_of(&frame, &source).is_some());
        let mut over = frame.clone();
        over.truncate(42);
        over.extend(tile([100.0, 20.0, 108.0, 28.0], [0.0, 0.0, 8.0, 8.0]));
        assert!(split_of(&over, &source).is_none());
        let mut shaded = frame.clone();
        shaded[4].color = 0xFF00_00FF;
        assert!(split_of(&shaded, &source).is_none());
        // Too small to be worth a draw.
        assert!(split_of(&window([32.0, 16.0, 64.0, 48.0]), &source).is_none());
    }

    #[test]
    fn mixed_and_modulated_colors_are_the_ges_per_channel() {
        let channels = |channel: &dyn Fn(u32) -> u32| [0, 8, 16, 24].iter().fold(0, |color, &shift| color | channel(shift) << shift);
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed ^ seed >> 15
        };
        for _ in 0..2000 {
            let (a, b, f) = (next(), next(), next() & 15);
            assert_eq!(mix(a, b, f), channels(&|shift| ((a >> shift & 0xFF) * (16 - f) + (b >> shift & 0xFF) * f) >> 4));
            for b in [b, u32::MAX] {
                assert_eq!(modulate(a, b), channels(&|shift| ((b >> shift & 0xFF) + 1) * (a >> shift & 0xFF) >> 8));
            }
        }
    }

    /// The corners' 1/64 of a unit to the side where the GE's floor stays the
    /// same: a tile beside a 400-pixel side samples a sixteenth of the row
    /// above, as Sony's picture shows it (2026-12-20).
    #[test]
    fn placed_corners_sample_where_the_planes_lie_just_below_a_unit() {
        for length in [400.0, 288.0, 96.0, 224.0] {
            let mut part: [FrameVertex; 6] = tile([40.0, 16.0, 40.0 + length, 24.0], [8.0, 0.0, 16.0, 8.0]).try_into().unwrap();
            let (x, y) = ([0, 1, 2].map(|k: usize| subpixel(part[k].x, None)), [0, 1, 2].map(|k: usize| subpixel(part[k].y, None)));
            let plane = UvPlane::new(x, y, [0, 1, 2].map(|k: usize| part[k].v as f64));
            place(&mut part, true, None, (32.0, 32.0));
            for row in 0..8 {
                let wanted = (plane.at(640 + 8, ((16 + row) << 4) + 8) * 512.0) as i32;
                let ours = (part[0].v + (part[4].v - part[0].v) * (row as f32 + 0.5) / 8.0) * 512.0;
                assert_eq!(ge_math::floor(ours) as i32, wanted, "side {length}, row {row}");
            }
        }
    }
}
