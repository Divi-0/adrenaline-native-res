//! What the cull of invisible triangles (`zero_alpha`) asks of a draw's
//! corners, worked out once a vertex into four bytes, four vertices at a time
//! in NEON: whether its alpha is 0 and which cells of the texture's mask
//! (`TexelMask`) the filter reaches from it.
//!
//! The same answers as corner by corner and triangle by triangle
//! (`TexelTest::gone`): the first cell a triangle's texels lie in is that of
//! its corner with the lowest coordinate, the last that of the highest,
//! since both grow with the coordinate; and the filter reaches three texels
//! at most, a cell has eight, so a vertex's last cell is its first or the next one.
//! A triangle is then six bytes compared and a few rows of cells looked at.
//!
//! God of War's shore: ~4,700 triangles of ~31 draws a frame, 4.7 ms of the
//! display thread before.

use core::mem::MaybeUninit;

use crate::frame::FrameVertex;
use crate::int_lanes::I4;
use crate::plane_depth::{Burst, Reader};
use crate::texgen_run::F4;
use crate::texture::MASK_CELLS;
use crate::zero_alpha::{RawAlphas, RawUv, TexelTest, FIXED_LIMIT};

/// The most vertices of a draw codes are made of (8 KiB).
pub const MOST_VERTICES: usize = 2048;

/// Room for a draw's codes.
pub type Room = [MaybeUninit<Code>; MOST_VERTICES];

/// A vertex as `AlphaCodes::gone` reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Code {
    /// 4 x the first cell across that the filter reaches, + 2 if it reaches
    /// the next one too, + 1 if the vertex's alpha is 0. `UNKNOWN` for the
    /// cell: no coordinates known.
    column: i16,
    /// The same down, without the 1.
    row: i16,
}

impl Code {
    const UNKNOWN: i16 = i16::MIN;
    /// Nothing known: its triangles stay.
    pub const NOTHING: Code = Code { column: Self::UNKNOWN, row: Self::UNKNOWN };
}

/// Why a triangle goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gone {
    No,
    /// Its three corners have alpha 0.
    Alphas,
    /// It samples texels of alpha 0 alone.
    Texels,
}

/// One axis of the texture: from a coordinate (0..1 across it) to cells.
#[derive(Clone, Copy, Default)]
struct Axis {
    /// 16 x the texture's size: coordinates are cut to 1/16 texels.
    scale: f32,
    /// Added to such a one for the first and last texel the filter reads
    /// (one more on each side).
    reach: [i32; 2],
    /// The 1/16 texels a clamped axis stops at.
    stops: [i32; 2],
    /// From 1/16 texels to cells.
    shift: i32,
}

/// Where a draw's vertices lie, how they become codes and how its triangles
/// are judged by them.
pub struct AlphaCodes {
    stride: usize,
    /// The bytes of a vertex up to the last one read.
    size: usize,
    /// The byte with the alpha's bits, and those.
    alpha: Option<(usize, u8)>,
    uv: Option<(RawUv, [Axis; 2])>,
    /// Per row of cells: the columns that are not transparent, repeated over
    /// all 32 bits.
    visible: [u32; MASK_CELLS],
    /// The rows (a power of two) - 1.
    last_row: i32,
}

impl AlphaCodes {
    /// For vertices with `alphas` and `uvs` (None: not known), the
    /// coordinates in the texture of `test`. None where neither is known, or
    /// for a mask of cells too small for a code.
    pub fn new(alphas: Option<&RawAlphas>, uvs: Option<(RawUv, &TexelTest)>) -> Option<Self> {
        let mut codes = AlphaCodes { stride: 0, size: 0, alpha: None, uv: None, visible: [0; MASK_CELLS], last_row: 0 };
        if let Some(alphas) = alphas {
            let (at, mask) = alphas.place();
            codes.alpha = Some((at, mask));
            (codes.stride, codes.size) = (alphas.stride(), at + 1);
        }
        if let Some((uv, test)) = uvs {
            let mask = test.mask;
            // (An axis of one cell: any will do.)
            let shift = |axis: usize| if mask.grid_shift[axis] == 0 { mask.cell_shift[axis].max(3) } else { mask.cell_shift[axis] };
            if shift(0) < 3 || shift(1) < 3 {
                return None;
            }
            // Linear reads the two texels around x - 0.5 (8/16), nearest the
            // one at x; one texel more on each side.
            let reach = if test.linear { [-8 - 16, -8 + 32] } else { [-16, 16] };
            let axis = |axis: usize| {
                let texels = 16i32 << test.size_shift[axis];
                let stops = if test.clamp[axis] { [0, texels - 1] } else { [i32::MIN, i32::MAX] };
                Axis { scale: texels as f32, reach, stops, shift: 4 + shift(axis) as i32 }
            };
            codes.uv = Some((uv, [axis(0), axis(1)]));
            (codes.stride, codes.size) = (uv.stride(), codes.size.max(uv.end()));
            let rows = 1usize << mask.grid_shift[1];
            codes.last_row = rows as i32 - 1;
            // (32 columns at most, a power of two.)
            let repeat = (u32::MAX as u64 / ((1u64 << (1 << mask.grid_shift[0])) - 1)) as u32;
            for (repeated, row) in codes.visible.iter_mut().zip(&test.visible[..rows]) {
                *repeated = row * repeat;
            }
        }
        (codes.stride != 0).then_some(codes)
    }

    /// For a frame's own vertices (`corner_bytes`), in the texture of `test`
    /// if there is one.
    pub fn of_corners(test: Option<&TexelTest>) -> Self {
        let alphas = RawAlphas::of_corners();
        let codes = Self::new(Some(&alphas), test.map(|test| (RawUv::of_corners(), test)));
        codes.or_else(|| Self::new(Some(&alphas), None)).unwrap_or(AlphaCodes { stride: 0, size: 0, alpha: None, uv: None, visible: [0; MASK_CELLS], last_row: 0 })
    }

    /// The codes of vertices `first..end` of `bytes` (vertex 0 at the start),
    /// put into `room`; `burst`: how to read them where single loads are
    /// slow. None: more than the room, or not all of them in `bytes`.
    #[inline(never)]
    pub fn of_vertices<'r>(&self, bytes: &[u8], burst: Option<Burst>, (first, end): (u32, u32), room: &'r mut Room) -> Option<&'r [Code]> {
        let count = end.checked_sub(first)? as usize;
        if count == 0 || count > MOST_VERTICES {
            return None;
        }
        let stride = self.stride;
        let stop = (end as usize - 1) * stride + self.size;
        if stop > bytes.len() {
            return None;
        }
        let mut reader = Reader::new(bytes, burst, stop);
        for (group, out) in room[..count.next_multiple_of(4)].chunks_exact_mut(4).enumerate() {
            // (Fewer than four left: the last one again.)
            let last = (count - 1 - 4 * group).min(3);
            let vertices = reader.get((first as usize + 4 * group) * stride, last * stride + self.size)?.as_ptr();
            // Safe: vertices 0..=last lie in there up to `size`, which
            // `alpha`'s byte and `uv`'s field end by; four codes fit `out`.
            unsafe {
                let at = [0, 1.min(last), 2.min(last), last].map(|k| vertices.add(k * stride));
                let zero = self.alpha.map_or(I4::splat(0), |(byte, mask)| I4::one_where_no_bit(at.map(|at| at.add(byte)), mask));
                let [column, row] = match &self.uv {
                    Some((uv, axes)) => {
                        let [u, v] = uv.four(at);
                        let ((column, u_known), (row, v_known)) = (axes[0].cells(u), axes[1].cells(v));
                        let known = u_known.and(v_known);
                        [column, row].map(|cells| known.select(cells, I4::splat(Code::UNKNOWN as i32)))
                    }
                    None => [I4::splat(Code::UNKNOWN as i32); 2],
                };
                I4::store_pairs(column.add(zero), row, out.as_mut_ptr() as *mut [i16; 2]);
            }
        }
        // Safe: written above.
        Some(unsafe { core::slice::from_raw_parts(room.as_ptr() as *const Code, count) })
    }

    /// Whether a triangle with these corners draws nothing.
    #[inline(always)]
    pub fn gone(&self, a: Code, b: Code, c: Code) -> Gone {
        if a.column & b.column & c.column & 1 != 0 {
            return Gone::Alphas;
        }
        // (Lowest of three with their lowest bits: 4 x the first cell + ...)
        let ends = |a: i16, b: i16, c: i16| {
            let (a, b, c) = (a as i32, b as i32, c as i32);
            (a.min(b).min(c), a.max(b).max(c))
        };
        let (left, right) = ends(a.column, b.column, c.column);
        if left <= Code::UNKNOWN as i32 + 1 {
            return Gone::No;
        }
        let (top, bottom) = ends(a.row, b.row, c.row);
        let (first, last) = (left >> 2, (right + 2) >> 2);
        let columns = (u32::MAX >> (31 - (last - first).min(31))).rotate_left(first as u32 & 31);
        let (first, last) = (top >> 2, (bottom + 2) >> 2);
        for row in first..=last.min(first + self.last_row) {
            // Safe: `last_row` is below the rows' number, at most `visible`'s.
            if unsafe { self.visible.get_unchecked((row & self.last_row) as usize) } & columns != 0 {
                return Gone::No;
            }
        }
        Gone::Texels
    }
}

/// A frame's own vertices as `AlphaCodes::of_corners` reads them.
pub fn corner_bytes(corners: &[FrameVertex]) -> &[u8] {
    // Safe: plain numbers without a gap between them.
    unsafe { core::slice::from_raw_parts(corners.as_ptr() as *const u8, core::mem::size_of_val(corners)) }
}

impl Axis {
    /// The cells (`Code`: 4 x the first, + 2 with a second one) the filter
    /// reaches from `at` (0..1 across the texture), and where that is known
    /// (`zero_alpha::to_fixed`: finite and not far outside).
    #[inline(always)]
    fn cells(&self, at: F4) -> (I4, I4) {
        let texels = at.mul_n(self.scale);
        let fixed = I4::cut(texels);
        let known = I4::numbers(texels).and(fixed.above(I4::splat(-FIXED_LIMIT))).and(I4::splat(FIXED_LIMIT).above(fixed));
        let [low, high] = self.stops.map(I4::splat);
        let [first, last] = self.reach.map(|reach| fixed.add(I4::splat(reach)).max(low).min(high).shift_right(self.shift));
        let both = first.add(last);
        (both.add(both), known)
    }
}

impl RawUv {
    /// `uv` of the four vertices starting at `at`.
    ///
    /// # Safety
    /// Each has its coordinates' field there (`RawUv::end`).
    #[inline(always)]
    unsafe fn four(&self, at: [*const u8; 4]) -> [F4; 2] {
        let (at, kind, [scale_u, scale_v, offset_u, offset_v]) = (at.map(|vertex| vertex.add(self.at)), self.kind, self.uv);
        let raw = match kind {
            1 => [0, 1].map(|k| F4::from_lanes(at.map(|at| *at.add(k) as f32))),
            2 => [0, 1].map(|k| F4::gather_u16(at.map(|at| (at as *const u16).add(k)))),
            _ => [0, 1].map(|k| F4::gather(at.map(|at| (at as *const f32).add(k)))),
        };
        [raw[0].mul_n(scale_u).add(F4::splat(offset_u)), raw[1].mul_n(scale_v).add(F4::splat(offset_v))]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{RawCamera, RawColors};
    use crate::texture::TexelMask;
    use crate::vertex::VertexFormat;
    use crate::zero_alpha::Corner;

    struct Random(u32);
    impl Random {
        fn below(&mut self, end: u32) -> u32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) % end
        }
    }

    /// A mask of a `width` x `height` texture (log2) whose cells are
    /// transparent (0) but for one in `one_in`.
    fn mask(random: &mut Random, size: [u32; 2], one_in: u32) -> TexelMask {
        // As `texture::texel_mask` cuts it.
        let cell_x = size[0].min(3).max(size[0].saturating_sub(5));
        let cell_y = size[1].min(3).max(size[1].saturating_sub(8 - (size[0] - cell_x)));
        let mut mask = TexelMask { cell_shift: [cell_x as u8, cell_y as u8], grid_shift: [(size[0] - cell_x) as u8, (size[1] - cell_y) as u8], ..TexelMask::EMPTY };
        let cells = mask.cells().len();
        mask.used[..cells].iter_mut().for_each(|cell| *cell = (random.below(one_in) == 0) as u16);
        mask
    }

    unsafe fn copy(target: *mut u8, source: *const u8, size: u32) {
        assert_eq!(source as usize % 4, 0);
        core::ptr::copy_nonoverlapping(source, target, size as usize);
    }

    /// Every way a draw's triangles were judged before (`RawAlphas::is_zero`,
    /// `RawUv::uv`, `TexelTest::gone`), of random vertices in every format.
    #[test]
    fn triangles_go_by_their_codes_as_by_their_corners() {
        let mut random = Random(11);
        let mut seen = [0u32; 3];
        for round in 0..1500 {
            let size = [random.below(9), random.below(9)];
            let one_in = 1 + random.below(40);
            let mask = mask(&mut random, size, one_in);
            let test = TexelTest::new(&mask, TexelMask::DIRECT_TRANSPARENT, size.map(|size| size as u8), round % 2 == 0, [round % 4 < 2, round % 8 < 4]);
            // Coordinates 8-bit, 16-bit, float; colors 5551, 4444, 8888.
            let (texcoord, color) = (1 + random.below(3), 5 + random.below(3));
            let format = VertexFormat(texcoord | color << 2 | 3 << 7);
            let layout = format.layout();
            let stride = layout.size as usize;
            let spread = [0.05f32, 1.0, 3.0][random.below(3) as usize];
            let camera = RawCamera { texture: [spread, 1.0, random.below(100) as f32 / 40.0 - 1.0, -0.3], ..Default::default() };
            let count = 1 + random.below(23);
            let first = random.below(5);
            let mut bytes: Vec<u8> = (0..(first + count) as usize * stride).map(|_| random.below(256) as u8).collect();
            for vertex in bytes.chunks_exact_mut(stride) {
                if texcoord == 3 {
                    let at = layout.texcoord_offset.unwrap() as usize;
                    for k in 0..2 {
                        let value = match random.below(40) {
                            0 => f32::NAN,
                            1 => f32::INFINITY,
                            2 => f32::NEG_INFINITY,
                            3 => -1e9,
                            4 => 63.9,
                            _ => random.below(1 << 16) as f32 / 65536.0 * 1.5 - 0.25,
                        };
                        vertex[at + 4 * k..at + 4 * k + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
                if random.below(3) != 0 {
                    let at = layout.color_offset.unwrap() as usize;
                    vertex[at + if color == 7 { 3 } else { 1 }] = 0;
                }
            }
            let (known_alpha, known_uv) = [(true, true), (true, false), (false, true)][random.below(3) as usize];
            let alphas = RawAlphas::new(format, &bytes).filter(|_| known_alpha);
            let uvs = RawUv::new(format, &camera, &RawColors::default()).filter(|_| known_uv);
            let codes = AlphaCodes::new(alphas.as_ref(), uvs.map(|uvs| (uvs, &test))).expect("known");
            let mut room = [const { MaybeUninit::uninit() }; MOST_VERTICES];
            // (Copied, the words must lie as in memory: a buffer on a word.)
            let words: Vec<u32> = bytes.chunks(4).map(|word| u32::from_le_bytes(core::array::from_fn(|k| word.get(k).copied().unwrap_or(0)))).collect();
            let aligned = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, bytes.len()) };
            let burst = if round % 3 == 0 { None } else { Some(copy as Burst) };
            let made = codes.of_vertices(aligned, burst, (first, first + count), &mut room).expect("all in the bytes");
            assert_eq!(made.len(), count as usize);
            let corner = |k: u32| {
                let vertex = (first + k) as u16;
                let zero = alphas.is_some_and(|alphas| alphas.is_zero(vertex));
                uvs.map_or(Corner::alpha_only(zero), |uvs| test.corner(zero, uvs.uv(&bytes, vertex)))
            };
            for _ in 0..60 {
                let near = random.below(count);
                let triangle = [near, (near + random.below(3)) % count, random.below(count)];
                let [a, b, c] = triangle.map(corner);
                let expected = if a.zero && b.zero && c.zero {
                    Gone::Alphas
                } else if test.gone(&a, &b, &c) {
                    Gone::Texels
                } else {
                    Gone::No
                };
                let [ca, cb, cc] = triangle.map(|k| made[k as usize]);
                assert_eq!(codes.gone(ca, cb, cc), expected, "round {round}: {a:?} {b:?} {c:?}, {size:?}");
                seen[expected as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&seen| seen > 5000), "{seen:?}");
    }

    #[test]
    fn vertices_outside_the_bytes_or_the_room_have_no_codes() {
        let format = VertexFormat(7 << 2 | 3 << 7);
        let bytes = vec![0u8; 10 * format.layout().size as usize];
        let alphas = RawAlphas::new(format, &bytes).unwrap();
        let codes = AlphaCodes::new(Some(&alphas), None).unwrap();
        let mut room = [const { MaybeUninit::uninit() }; MOST_VERTICES];
        assert_eq!(codes.of_vertices(&bytes, None, (3, 10), &mut room).map(<[Code]>::len), Some(7));
        assert!([(3, 11), (4, 4), (0, MOST_VERTICES as u32 + 1)].iter().all(|&span| codes.of_vertices(&bytes, None, span, &mut room).is_none()));
        assert!(AlphaCodes::new(None, None).is_none());
        assert_eq!(codes.gone(Code::NOTHING, Code::NOTHING, Code::NOTHING), Gone::No);
    }
}
