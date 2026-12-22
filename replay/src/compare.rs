//! Comparing our picture with the original from Sony's PSP emulator.

use crate::dump_file::OriginalPicture;

/// The original picture scaled to `width` x `height` by repeating pixels
/// (nearest neighbour), so every PSP pixel becomes a 2x2 block.
pub fn enlarge(original: &OriginalPicture, width: usize, height: usize) -> Vec<u32> {
    let mut out = vec![0xFF00_0000u32; width * height];
    for y in 0..height {
        for x in 0..width {
            let source_x = x * original.width / width;
            let source_y = y * original.height / height;
            out[y * width + x] = original.pixels[source_y * original.width + source_x] | 0xFF00_0000;
        }
    }
    out
}

fn channels(pixel: u32) -> [i32; 3] {
    [(pixel & 0xFF) as i32, ((pixel >> 8) & 0xFF) as i32, ((pixel >> 16) & 0xFF) as i32]
}

/// Black where both pictures agree; the brighter, the bigger the difference
/// (amplified 4x so small differences are visible).
pub fn difference_image(ours: &[u32], original: &[u32]) -> Vec<u32> {
    ours.iter()
        .zip(original)
        .map(|(&a, &b)| {
            let (a, b) = (channels(a), channels(b));
            let d = |i: usize| (((a[i] - b[i]).abs() * 4).min(255)) as u32;
            0xFF00_0000 | d(0) | (d(1) << 8) | (d(2) << 16)
        })
        .collect()
}

/// A box `x,y,w,h` in PSP pixels (480x272), as `--box=` takes it.
pub fn parse_box(text: &str) -> Option<[usize; 4]> {
    let values: Vec<usize> = text.split(',').map(|value| value.trim().parse().ok()).collect::<Option<_>>()?;
    let [x, y, w, h] = values[..] else { return None };
    (w > 0 && h > 0).then_some([x, y, w, h])
}

/// `--box=x,y,w,h`: the difference to the original picture in one box at
/// PSP resolution, our picture box-averaged 2x2: the mean absolute
/// difference over the three channels (0..255) and the signed bias per
/// channel (ours - original), as one line
/// `box x,y,w,h: abs A bias R G B pixels N`.
pub fn print_box_difference(ours: &[u32], width: usize, original: &OriginalPicture, area: [usize; 4]) {
    let [x0, y0, w, h] = area;
    let (x1, y1) = ((x0 + w).min(original.width), (y0 + h).min(original.height));
    let (mut abs, mut signed, mut count) = (0i64, [0i64; 3], 0i64);
    for y in y0..y1 {
        for x in x0..x1 {
            let mut sum = [0i32; 3];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let pixel = channels(ours[(2 * y + dy) * width + 2 * x + dx]);
                (0..3).for_each(|i| sum[i] += pixel[i]);
            }
            let reference = channels(original.pixels[y * original.width + x]);
            for i in 0..3 {
                // Ours averaged over its 2x2 block, in quarter levels.
                let difference = (sum[i] - 4 * reference[i]) as i64;
                abs += difference.abs();
                signed[i] += difference;
            }
            count += 1;
        }
    }
    let count = count.max(1) as f64 * 4.0;
    println!(
        "box {x0},{y0},{w},{h}: abs {:.3} bias {:+.3} {:+.3} {:+.3} pixels {}",
        abs as f64 / (3.0 * count),
        signed[0] as f64 / count,
        signed[1] as f64 / count,
        signed[2] as f64 / count,
        (count / 4.0) as usize
    );
}

/// Average difference (0..255) per region of a 6 x 4 grid, and over the whole
/// picture as the line `difference over all pixels: D`. Every one of our
/// pixels counts against its PSP pixel (all four of a 2x2 block: one of them
/// alone can get farther where the block gets closer).
pub fn print_region_differences(ours: &[u32], original: &[u32], width: usize, height: usize) {
    let (columns, rows) = (6, 4);
    let (mut all, mut all_count) = (0i64, 0i64);
    println!("average difference per region (0..255):");
    for row in 0..rows {
        let mut line = String::new();
        for column in 0..columns {
            let (mut total, mut count) = (0i64, 0i64);
            for y in row * height / rows..(row + 1) * height / rows {
                for x in column * width / columns..(column + 1) * width / columns {
                    let (a, b) = (channels(ours[y * width + x]), channels(original[y * width + x]));
                    total += (0..3).map(|i| (a[i] - b[i]).abs() as i64).sum::<i64>();
                    count += 3;
                }
            }
            line.push_str(&format!("{:6.1}", total as f64 / count as f64));
            (all, all_count) = (all + total, all_count + count);
        }
        println!("{line}");
    }
    println!("difference over all pixels: {:.4}", all as f64 / all_count as f64);
}

/// `--grain`: how much neighbouring PSP pixels of our picture differ (our
/// picture box-averaged 2x2 to 480x272, the mean absolute difference of
/// horizontal neighbours over the three channels, 0..255), as one line
/// `grain G`. Kenka Bancho's afterimage frames with the RAM copy of the
/// trail as Sony's emulator leaves it (old 8888 bytes read as 565): ~32;
/// the plain scene ~6 (core copy_back).
pub fn print_grain(ours: &[u32], width: usize, height: usize) {
    let (psp_width, psp_height) = (width / 2, height / 2);
    let psp = |x: usize, y: usize, channel: usize| -> i32 {
        [(0, 0), (1, 0), (0, 1), (1, 1)].iter().map(|&(dx, dy)| channels(ours[(2 * y + dy) * width + 2 * x + dx])[channel]).sum()
    };
    let (mut total, mut count) = (0i64, 0i64);
    for y in 0..psp_height {
        for x in 1..psp_width {
            for channel in 0..3 {
                total += (psp(x, y, channel) - psp(x - 1, y, channel)).abs() as i64;
                count += 4;
            }
        }
    }
    println!("grain {:.2}", total as f64 / count.max(1) as f64);
}
