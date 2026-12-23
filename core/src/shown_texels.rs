//! Which texels of a texture a bilinear sample can show anything of: a small
//! picture beside the texture, one byte a texel, for the SKIP_CLEAR fragment
//! programs (nativeres_textured_read_f.cg; vita draw.rs `SKIP_CLEAR`). They
//! end a fragment there at once, before the GE's filter, the fog and the
//! blend, if everything it could sample is transparent.
//!
//! God of War's debris and smoke sprites need it: big soft quads over each
//! other whose texture is 84 % transparent, in specks all over it, so no
//! triangle and no screen tile of them is free of visible texels, yet
//! two thirds of their fragments change nothing.
//!
//! Exact: a byte is 0 only if the texel and its eight neighbors all have
//! alpha 0. The program reads the byte of the texel its coordinate lies in.
//! The four texels of the GE's filter there start half a texel before the
//! coordinate, so they are among that texel and its neighbors, and stay so
//! while the program moves the coordinate by less than half a texel. It
//! moves it by at most 1/16 (the GE's sample steps, ge_math `texel_fixed`)
//! and 1/32 (the centre texels, `LINEAR_CENTRE_LIMIT` over a quarter of a
//! PSP pixel along both axes). So the filtered alpha is 0 too, and the draws
//! that take these programs leave the target as it is then
//! (zero_alpha `keeps_target`).
//!
//! The neighbors are taken across the texture's edges, as a repeated texture
//! has them; a clamped one only needs fewer.

use crate::frame::{texture_flags, texture_level_count, TextureDescriptor};
use crate::texture::{self, format};

/// The largest texture (texels) that gets such a picture: sprites. Making
/// one walks every texel once, when the texture is decoded.
pub const MOST_TEXELS: u32 = 8192;

/// The longest row, in words of 64 texels.
const ROW_WORDS: usize = 8;

/// A row's texels that are not transparent, a bit each.
type Row = [u64; ROW_WORDS];

/// Whether `texture` is of a kind that can have the picture: its alpha comes
/// from its texels, power-of-two sizes (as the programs' filter needs) of at
/// least 8 texels a row and `MOST_TEXELS` in all, no mip levels.
pub fn suits(texture: &TextureDescriptor) -> bool {
    let (width, height) = (texture.width as u32, texture.height as u32);
    texture.flags & texture_flags::IGNORE_ALPHA == 0
        && matches!(texture.format, format::CLUT4 | format::CLUT8 | format::ABGR4444 | format::ABGR5551 | format::ABGR8888)
        && width.is_power_of_two()
        && height.is_power_of_two()
        && (8..=64 * ROW_WORDS as u32).contains(&width)
        && width * height <= MOST_TEXELS
        && texture_level_count(texture) == 1
}

/// Writes the picture of `texture` (one that `suits`), decoded from `data`
/// with its own `palette` words, to `out`: 0 where a sample shows nothing,
/// 255 elsewhere, rows without a gap. Returns how many texels are 0, or None
/// if `data` can't be read as such a texture or `out` is too small.
pub fn write(data: &[u8], texture: &TextureDescriptor, palette: &[u32], out: &mut [u8]) -> Option<u32> {
    let (width, height) = (texture.width as usize, texture.height as usize);
    let out = out.get_mut(..width * height)?;
    let mut table = [0u32; 256];
    if texture::is_palette_format(texture.format) {
        texture::palette_rgba(texture, palette, &mut table);
    }
    let rows = texture::AlphaRows::new(data, texture)?;
    let row = |y: usize| -> Row {
        let mut bits = [0; ROW_WORDS];
        rows.visible(y as u32, &table, &mut bits);
        spread(bits, width)
    };
    // The row before, the row itself and the one after, each spread sideways.
    let first = row(0);
    let (mut above, mut here) = (row(height - 1), first);
    let mut clear = 0;
    for (y, line) in out.chunks_exact_mut(width).enumerate() {
        let below = if y + 1 < height { row(y + 1) } else { first };
        for (x, byte) in line.iter_mut().enumerate() {
            let shows = (above[x / 64] | here[x / 64] | below[x / 64]) >> (x % 64) & 1 != 0;
            *byte = if shows { 255 } else { 0 };
            clear += !shows as u32;
        }
        (above, here) = (here, below);
    }
    Some(clear)
}

/// `row` with the texels on both sides of each set one set too, around the
/// ends of the `width` texels.
fn spread(row: Row, width: usize) -> Row {
    let bit = |x: usize| row[x / 64] >> (x % 64) & 1;
    let last = width - 1;
    let mut out = row;
    for (at, word) in out.iter_mut().enumerate().take(width.div_ceil(64)) {
        let before = if at > 0 { row[at - 1] >> 63 } else { bit(last) };
        let after = row.get(at + 1).map_or(0, |next| next << 63);
        *word |= row[at] << 1 | before | row[at] >> 1 | after;
    }
    out[last / 64] |= bit(0) << (last % 64);
    out
}

/// Whether a picture with `clear` texels of 0 is worth a second texture read
/// in every fragment: a quarter of the texture or more.
pub fn pays(clear: u32, texture: &TextureDescriptor) -> bool {
    clear * 4 >= texture.width as u32 * texture.height as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::{vec, vec::Vec};

    fn descriptor(width: u16, height: u16, format: u8) -> TextureDescriptor {
        TextureDescriptor {
            address: 0x0900_0000,
            buffer_width: width as u32,
            width,
            height,
            format,
            swizzled: 0,
            flags: 0,
            clut_format: 0x0000_FF03, // 8888 entries, all index bits
            palette_offset: 0,
            palette_word_count: 256,
            palette_hash: 0,
        }
    }

    /// 8-bit indices with one in `one_in` not 0, and a palette whose entry 0 alone is transparent.
    fn specks(width: usize, height: usize, one_in: u32, seed: u32) -> (Vec<u8>, Vec<u32>) {
        let mut state = seed;
        let data = (0..width * height)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                if (state >> 16) % one_in == 0 { (state >> 24) as u8 | 1 } else { 0 }
            })
            .collect();
        (data, (0..256u32).map(|k| if k == 0 { 0x00FF_FFFF } else { k << 24 | 0x20_4060 }).collect())
    }

    #[test]
    fn a_texel_is_clear_if_it_and_its_neighbors_are_transparent() {
        for (width, height) in [(8, 4), (64, 64), (128, 64), (512, 16), (16, 1), (32, 2)] {
            let (data, palette) = specks(width, height, 12, 7 + width as u32);
            let texture = descriptor(width as u16, height as u16, format::CLUT8);
            assert!(suits(&texture));
            let mut out = vec![1; width * height];
            let clear = write(&data, &texture, &palette, &mut out).unwrap();
            assert_eq!(clear as usize, out.iter().filter(|&&byte| byte == 0).count());
            for y in 0..height {
                for x in 0..width {
                    let near = (0..9).any(|k| data[(y + height + k / 3 - 1) % height * width + (x + width + k % 3 - 1) % width] != 0);
                    assert_eq!(out[y * width + x], if near { 255 } else { 0 }, "{width}x{height} at {x} {y}");
                }
            }
        }
    }

    /// The claim the programs rest on: where the picture is 0, every texel of
    /// the GE's bilinear filter has alpha 0, wherever in the texel the sample
    /// lies, however far it is moved short of half a texel, repeated or clamped.
    #[test]
    fn the_filter_reads_only_transparent_texels_where_the_picture_is_clear() {
        const SIZE: i32 = 16;
        let (data, palette) = specks(SIZE as usize, SIZE as usize, 20, 3);
        let mut out = [0; (SIZE * SIZE) as usize];
        write(&data, &descriptor(SIZE as u16, SIZE as u16, format::CLUT8), &palette, &mut out).unwrap();
        let mut skipped = 0;
        for clamp in [false, true] {
            let place = |texel: i32| if clamp { texel.clamp(0, SIZE - 1) } else { texel.rem_euclid(SIZE) };
            // Coordinates in 1/32 texels, on both sides of the texture too.
            for v in (-3 * 32..(SIZE + 3) * 32).step_by(5) {
                for u in (-3 * 32..(SIZE + 3) * 32).step_by(3) {
                    if out[(place(v >> 5) * SIZE + place(u >> 5)) as usize] != 0 {
                        continue;
                    }
                    skipped += 1;
                    for moved in [-15, -3, 0, 3, 15] {
                        // The first texel of four: half a texel before the sample.
                        let (first_u, first_v) = ((u + moved - 16) >> 5, (v - moved - 16) >> 5);
                        for tap in 0..4 {
                            let (x, y) = (place(first_u + tap % 2), place(first_v + tap / 2));
                            assert_eq!(data[(y * SIZE + x) as usize], 0, "u {u} v {v} moved {moved} clamp {clamp}");
                        }
                    }
                }
            }
        }
        assert!(skipped > 1000);
    }

    #[test]
    fn every_format_gives_the_same_picture() {
        let (indices, _) = specks(32, 32, 9, 5);
        let visible = |byte: &u8| *byte != 0;
        let mut palette = [0u32; 256];
        palette[1] = 0x0100_0000;
        let eight: Vec<u8> = indices.iter().map(|byte| visible(byte) as u8).collect();
        let four: Vec<u8> = eight.chunks(2).map(|pair| pair[0] | pair[1] << 4).collect();
        let short = |shown: u16, hidden: u16| eight.iter().flat_map(|&bit| (if bit != 0 { shown } else { hidden }).to_le_bytes()).collect::<Vec<u8>>();
        let word: Vec<u8> = eight.iter().flat_map(|&bit| [0x33, 0x55, 0x77, bit]).collect();
        let mut wanted = [0; 1024];
        let clear = write(&eight, &descriptor(32, 32, format::CLUT8), &palette, &mut wanted);
        assert!(clear.unwrap() > 0);
        for (data, format) in [
            (four, format::CLUT4),
            (short(0x1000, 0x0FFF), format::ABGR4444),
            (short(0x8000, 0x7FFF), format::ABGR5551),
            (word, format::ABGR8888),
        ] {
            let mut out = [1; 1024];
            assert_eq!(write(&data, &descriptor(32, 32, format), &palette, &mut out), clear, "format {format}");
            assert!(out == wanted, "format {format}");
        }
    }

    #[test]
    fn swizzled_textures_are_read_in_blocks() {
        let (data, palette) = specks(32, 16, 9, 11);
        let texture = descriptor(32, 16, format::CLUT8);
        let mut swizzled = vec![0; data.len()];
        for (at, &byte) in data.iter().enumerate() {
            let (x, y) = (at % 32, at / 32);
            swizzled[(y / 8 * 2 + x / 16) * 128 + y % 8 * 16 + x % 16] = byte;
        }
        let (mut plain, mut out) = ([0; 512], [1; 512]);
        write(&data, &texture, &palette, &mut plain).unwrap();
        write(&swizzled, &TextureDescriptor { swizzled: 1, ..texture }, &palette, &mut out).unwrap();
        assert!(out == plain);
    }

    #[test]
    fn textures_the_programs_do_not_draw_get_none() {
        let sprite = descriptor(64, 64, format::CLUT8);
        assert!(suits(&sprite));
        assert!(!suits(&TextureDescriptor { flags: texture_flags::IGNORE_ALPHA, ..sprite }));
        assert!(!suits(&descriptor(4, 64, format::CLUT8)));
        assert!(!suits(&descriptor(64, 48, format::CLUT8)));
        assert!(!suits(&descriptor(128, 128, format::CLUT8)));
        assert!(!suits(&descriptor(64, 64, format::BGR5650)));
        assert!(!pays(1023, &sprite) && pays(1024, &sprite));
        assert_eq!(write(&[0; 100], &sprite, &[0; 256], &mut [0; 4096]), None);
        assert_eq!(write(&[0; 4096], &sprite, &[0; 256], &mut [0; 4095]), None);
    }
}
