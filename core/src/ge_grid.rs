//! The GE's texel rules in the Vita's textured fragment programs (`GeGridUv`
//! in nativeres_textured_f.cg and its sibling sources): what the replay
//! models with `--ge-positions` (replay raster.rs `TEXEL_CUT`, `NEAREST_TIE`,
//! `CENTRE_TEXELS`; the rules in core ge_math), per draw as the programs'
//! fragment uniform buffer 0, `uGeGrid` (vita draw.rs `bind_ge_grid`):
//!
//! - texel cut (`TEXEL_CUT`): the texture coordinates in 1/16 texels,
//!   truncated toward zero, before the filter (ge_math `texel_fixed`,
//!   `texel_cut`; ppsspp-ref GPU/Software/Sampler.cpp TexelFixed);
//! - nearest tie (`NEAREST_TIE`): a nearest sample of a transformed draw
//!   exactly on a texel edge takes the texel before it (ge_math
//!   `nearest_texel`; through-mode draws take the one after);
//! - centre texels (`CENTRE_TEXELS`): along a screen axis where the texture
//!   is magnified past the GE's sample steps, the sample at the PSP pixel's
//!   centre (ge_math `psp_centre_axes`).
//!
//! Each rule off is the program's old sample: the same coordinates, the
//! same pixels. Not for draws on the texel grid (texel_grid
//! `grid_sampling`: their programs sample as the GE already), textures from
//! our targets (their texels are 2x ones) or with mip levels (the texture
//! unit takes the level from the coordinates' change across the 2x2 quad,
//! which the cut quantizes): `applies`.
//!
//! The uniform, two float4 (`uniform`):
//! - [0..4] = (width x 16, height x 16, tie, nearest): 16ths of a texel per
//!   unit of the coordinate; the tie in 16ths (-1/256: ge_math
//!   `NEAREST_TIE` x 16) or 0; 1 for the nearest filter (the texel's centre
//!   is sampled), 0 for the bilinear one;
//! - [4..8] = (1 / width, 1 / height, centre limit, cut): the coordinates'
//!   largest change across our pixel in 16ths of a texel at which the
//!   centre is taken (ge_math `NEAREST_CENTRE_LIMIT` or
//!   `LINEAR_CENTRE_LIMIT` per PSP pixel: x 16 / 2), -1: never; 1 to cut,
//!   0 not.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{Draw, Frame};
use crate::ge_math::{LINEAR_CENTRE_LIMIT, NEAREST_CENTRE_LIMIT, NEAREST_TIE};

/// The texel cut (`TEXEL_CUT` above). Debug `texelcut`. Off: measured on
/// the Vita against Sony's pictures with the GE's positions (2026-12-21) it
/// moves Final Fantasy's field (0.602 -> 0.627), Monster Hunter's fly-over
/// (3.355 -> 3.376), Mototrax's title (1.972 -> 1.979) and God of War's
/// title (1.990 -> 1.992) farther, Phantasy Star's creator (1.794 -> 1.770)
/// and Need for Speed's race (5.318 -> 5.317) closer, and costs 25-40 % of
/// a frozen frame's GPU time; Kenka Bancho's pins need it (replay).
pub static TEXEL_CUT: AtomicBool = AtomicBool::new(false);
/// The nearest tie, with the cut (`NEAREST_TIE` above). Debug `nearesttie`.
pub static NEAREST_TIE_RULE: AtomicBool = AtomicBool::new(false);
/// The texel cut also for the bilinear filter (true) or for the nearest
/// one only (false; `cut_for`). Debug `texelcutlinear`.
pub static CUT_LINEAR: AtomicBool = AtomicBool::new(true);

/// Whether the texel cut applies to a draw with the bilinear filter
/// (`linear`) or the nearest one, as switched (`TEXEL_CUT`, `CUT_LINEAR`).
pub fn cut_for(rules: Rules, linear: bool) -> bool {
    rules.cut && (!linear || CUT_LINEAR.load(Ordering::Relaxed))
}

/// Centre texels (`CENTRE_TEXELS` above). Debug `centretexels`. On since
/// 2026-12-21 (no GPU time measured; Persona 2's Velvet Room 1.781 -> 1.263
/// against Sony's picture); per game with the positions (game_quirks
/// `ge_positions`).
pub static CENTRE_TEXELS: AtomicBool = AtomicBool::new(true);

/// The texel shift: what the texel cut does to the picture, as one constant
/// offset of a draw's texture coordinates (`shift`). Added where the vertices
/// or their uniforms are made, it costs the fragment programs nothing. Debug
/// `texelshift`, replay `--texel-shift`; off, per game (game_quirks
/// `texel_shift`).
///
/// - Bilinear: the GE cuts a coordinate to 1/16 texel downward (`texel_fixed`,
///   positive ones), which leaves it 0 to 1/16 texel too low, 1/32 on average
///   over any run of samples that doesn't step in whole sixteenths:
///   `LINEAR_SHIFT`. What stays is at most 1/32 texel either way.
/// - Nearest, transformed: the texel before an edge for a sample on it
///   (`NEAREST_TIE`). floor(x) is the same with and without the cut, so the
///   shift is the whole rule there.
pub static TEXEL_SHIFT: AtomicBool = AtomicBool::new(false);
/// The mean of the GE's cut to 1/16 texel, in texels.
pub const LINEAR_SHIFT: f32 = 1.0 / 32.0;

/// The offset (u, v; 0..1 across the texture) of a draw that `applies`, its
/// texture `width` x `height` texels: `TEXEL_SHIFT`. `linear`: its filter;
/// `ge_filter`: its program filters as the GE, the cut included, so only the
/// nearest tie is left to do. None with the per-pixel cut on.
pub fn shift(width: u32, height: u32, linear: bool, ge_filter: bool, transformed: bool) -> [f32; 2] {
    if !TEXEL_SHIFT.load(Ordering::Relaxed) || cut_for(rules(), linear) {
        return [0.0; 2];
    }
    shift_of(width, height, linear, ge_filter, transformed)
}

/// `shift` with the rule on.
pub fn shift_of(width: u32, height: u32, linear: bool, ge_filter: bool, transformed: bool) -> [f32; 2] {
    let texels = match (linear, ge_filter, transformed) {
        (true, false, _) => LINEAR_SHIFT,
        (false, _, true) => NEAREST_TIE,
        _ => return [0.0; 2],
    };
    [-texels / width.max(1) as f32, -texels / height.max(1) as f32]
}

/// A raw draw's texture coordinate uniforms (`raw_blocks::raw_uv_of`, and
/// `RawColors::texgen_v`, which only the programs with texture coordinates
/// from the normal read) moved by `shift`.
pub fn shifted_raw_uv(raw_uv: [f32; 4], texgen_v: [f32; 4], from_normal: bool, shift: [f32; 2]) -> ([f32; 4], [f32; 4]) {
    let (mut u, mut v) = (raw_uv, texgen_v);
    if from_normal {
        // u and v each a row . (normal, 1).
        u[3] += shift[0];
        v[3] += shift[1];
    } else {
        // Scale u, v, offset u, v.
        u[2] += shift[0];
        u[3] += shift[1];
    }
    (u, v)
}

/// The fragment uniform buffer the programs read `uGeGrid` from
/// (`BUFFER[0]`).
pub const BUFFER: u32 = 0;

/// Which rules a draw takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rules {
    pub cut: bool,
    pub tie: bool,
    pub centre: bool,
}

impl Rules {
    pub const NONE: Rules = Rules { cut: false, tie: false, centre: false };
    pub const ALL: Rules = Rules { cut: true, tie: true, centre: true };
}

/// The rules as switched (`TEXEL_CUT`, `NEAREST_TIE_RULE`, `CENTRE_TEXELS`).
pub fn rules() -> Rules {
    Rules {
        cut: TEXEL_CUT.load(Ordering::Relaxed),
        tie: NEAREST_TIE_RULE.load(Ordering::Relaxed),
        centre: CENTRE_TEXELS.load(Ordering::Relaxed),
    }
}

/// `uGeGrid` with every rule off: the coordinates as they come.
pub const OFF: [f32; 8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0];

/// Whether the rules apply to a draw (the module's text): not on the texel
/// grid (`on_grid`: texel_grid `grid_sampling` found one, also where its
/// program was missing), not a texture of our targets, no mip levels
/// (`levels`: the GPU texture's, 0 or 1 without).
pub fn applies(on_grid: bool, from_target: bool, levels: u32) -> bool {
    !on_grid && !from_target && levels <= 1
}

/// A transformed draw (the nearest tie's draws): the GE rounded its
/// corners toward the viewport's centre (the replay's `ge_centre`): a raw
/// draw with its camera, a draw the CPU transformed (a transform, or the
/// centre it noted).
pub fn transformed(frame: &Frame, draw: &Draw) -> bool {
    frame.raw_transform_of(draw).is_some() || frame.transform_of(draw).is_some() || draw.screen_centre().is_some()
}

/// `uGeGrid` for a draw that `applies`, its texture `width` x `height`
/// texels (the GPU texture's), its filter bilinear (`linear`: the draw's,
/// or every draw's by the smooth setting) or nearest, `transformed`.
pub fn uniform(width: u32, height: u32, linear: bool, transformed: bool, rules: Rules) -> [f32; 8] {
    let rules = Rules { cut: cut_for(rules, linear), ..rules };
    if !rules.cut && !rules.centre {
        return OFF;
    }
    let (width, height) = (width.max(1) as f32, height.max(1) as f32);
    let tie = if rules.cut && rules.tie && !linear && transformed { -NEAREST_TIE * 16.0 } else { 0.0 };
    // Per PSP pixel (two of ours) in texels -> per our pixel in 16ths.
    let limit = match (rules.centre, linear) {
        (false, _) => -1.0,
        (true, true) => LINEAR_CENTRE_LIMIT * 8.0,
        (true, false) => NEAREST_CENTRE_LIMIT * 8.0,
    };
    let nearest = if linear { 0.0 } else { 1.0 };
    let cut = if rules.cut { 1.0 } else { 0.0 };
    [width * 16.0, height * 16.0, tie, nearest, 1.0 / width, 1.0 / height, limit, cut]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ge_math::{nearest_texel, psp_centre_axes, texel_cut, texel_fixed};

    /// Cg's frac: x - floor(x) (exact in fp32).
    fn frac(x: f32) -> f32 {
        x - x.floor()
    }

    /// Cg's sign: -1, 0, 1.
    fn sign(x: f32) -> f32 {
        if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        }
    }

    /// a x b + c as the program's MAD: rounded once (`fused`) or twice.
    fn mad(a: f32, b: f32, c: f32, fused: bool) -> f32 {
        if fused {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    }

    /// `GeGridUv` (nativeres_textured_f.cg) step by step in fp32, one
    /// component pair: the coordinate `uv`, its ddx and ddy (`dx`, `dy`),
    /// WPOS, the uniform `g`. `ge_filter`: the GE_FILTER programs' half
    /// sixteenth. `fused`: the multiply-adds rounded once.
    fn program_uv(uv: [f32; 2], dx: [f32; 2], dy: [f32; 2], position: [f32; 2], g: &[f32; 8], ge_filter: bool, fused: bool) -> [f32; 2] {
        program_uv_in(uv, dx, dy, position, g, ge_filter, fused, false)
    }

    /// `program_uv`, the centre's two offsets summed first (`grouped`: as
    /// fast maths may reassociate it).
    #[allow(clippy::too_many_arguments)]
    fn program_uv_in(uv: [f32; 2], dx: [f32; 2], dy: [f32; 2], position: [f32; 2], g: &[f32; 8], ge_filter: bool, fused: bool, grouped: bool) -> [f32; 2] {
        let to_centre = position.map(|p| 1.0 - 2.0 * frac(p * 0.5));
        let across = [(dx[0].abs() * g[0]).max(dx[1].abs() * g[1]), (dy[0].abs() * g[0]).max(dy[1].abs() * g[1])];
        let gate = [0, 1].map(|axis| if across[axis] <= g[6] { to_centre[axis] } else { 0.0 });
        let centre = [0, 1].map(|c| {
            if grouped {
                uv[c] + mad(dy[c], gate[1], dx[c] * gate[0], fused)
            } else {
                mad(dy[c], gate[1], mad(dx[c], gate[0], uv[c], fused), fused)
            }
        });
        let cut = [0, 1].map(|c| {
            let y = mad(centre[c], g[c], g[2], fused);
            let t = y - frac(y.abs()) * sign(y);
            let mut q = if ge_filter { (t + 0.5) * (1.0 / 16.0) } else { t * (1.0 / 16.0) };
            q = mad(0.5 - frac(q), g[3], q, fused);
            q * g[4 + c]
        });
        if g[7] > 0.0 {
            cut
        } else {
            centre
        }
    }

    /// The texel a point sample at `uv` takes in a texture of `size` (the
    /// texture unit: floor(uv x size)).
    fn point(uv: f32, size: f32) -> i64 {
        (uv * size).floor() as i64
    }

    /// GeTexel's position (nativeres_textured_f.cg, the GE_FILTER
    /// programs) in 16ths, half a texel back for the bilinear filter
    /// (`back` 8) or not (0): FLOOR(uv x size x 16) - back.
    fn ge_texel(uv: f32, size: f32, back: f32) -> i64 {
        ((uv * size * 16.0).floor() - back) as i64
    }

    /// A small generator (the tests' own, no crate).
    fn generator(seed: u32) -> impl FnMut() -> u32 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        }
    }

    /// Coordinates that matter: random ones, and ones on and an ulp around
    /// texel edges and sixteenths, negative ones, -0.
    fn coordinates(size: f32, next: &mut impl FnMut() -> u32) -> Vec<f32> {
        let mut values = vec![0.0, -0.0];
        for _ in 0..4000 {
            let r = (next() >> 8) as f32 / 16_777_216.0;
            values.push((r - 0.5) * 8.0);
            // On a sixteenth of a texel, and a float step either side.
            let sixteenths = (next() % 8192) as i32 - 4096;
            let on = sixteenths as f32 / (16.0 * size);
            values.extend([on, f32::from_bits(on.to_bits() + 1), f32::from_bits(on.to_bits().saturating_sub(1))]);
            // On a texel edge, and around it.
            let edge = ((next() % 512) as i32 - 256) as f32 / size;
            values.extend([edge, f32::from_bits(edge.to_bits() + 1), f32::from_bits(edge.to_bits().saturating_sub(1))]);
        }
        values.retain(|v| v.is_finite());
        values
    }

    const SIZES: [u32; 11] = [1, 2, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];

    /// The cut for the bilinear filter: the texture unit is handed the
    /// model's position (texel_cut) exactly; the GE_FILTER programs' GeTexel
    /// takes the model's TexelFixed - 8. Every power-of-two size, both
    /// roundings of the multiply-adds.
    #[test]
    fn the_programs_cut_is_the_models() {
        let mut next = generator(0x5EED_0001);
        let mut checked = 0u64;
        for &size in &SIZES {
            let g = uniform(size, size, true, true, Rules::ALL);
            let s = size as f32;
            for uv in coordinates(s, &mut next) {
                let x = uv * s;
                if texel_fixed(x) == i32::MIN {
                    continue;
                }
                for fused in [false, true] {
                    let gpu = program_uv([uv, uv], [0.0; 2], [0.0; 2], [0.5, 0.5], &g, false, fused)[0];
                    assert_eq!(gpu * s, texel_cut(x), "size {size} uv {uv:e} fused {fused}");
                    let ge = program_uv([uv, uv], [0.0; 2], [0.0; 2], [0.5, 0.5], &g, true, fused)[0];
                    assert_eq!(ge_texel(ge, s, 8.0), texel_fixed(x) as i64 - 8, "size {size} uv {uv:e} fused {fused}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 500_000, "{checked}");
    }

    /// The nearest filter: the texel the model's nearest sample takes
    /// (`nearest_texel` for transformed draws, TexelFixed >> 4 for through
    /// mode), point-sampled at its centre (any size, also not a power of
    /// two) and by GeTexel without the half texel.
    #[test]
    fn the_programs_nearest_texel_is_the_models() {
        let mut next = generator(0x5EED_0002);
        let mut fused_differs = 0u64;
        let mut checked = 0u64;
        for size in SIZES.iter().copied().chain([3, 48, 480, 272, 1000]) {
            let s = size as f32;
            for transformed in [true, false] {
                let g = uniform(size, size, false, transformed, Rules::ALL);
                for uv in coordinates(s, &mut next) {
                    let x = uv * s;
                    if texel_fixed(x) == i32::MIN {
                        continue;
                    }
                    let model = if transformed { nearest_texel(x) } else { texel_fixed(x) >> 4 } as i64;
                    let unfused = program_uv([uv, uv], [0.0; 2], [0.0; 2], [0.5, 0.5], &g, false, false)[0];
                    assert_eq!(point(unfused, s), model, "size {size} uv {uv:e} transformed {transformed}");
                    let ge = program_uv([uv, uv], [0.0; 2], [0.0; 2], [0.5, 0.5], &g, true, false)[0];
                    assert_eq!(ge_texel(ge, s, 0.0) >> 4, model, "GeTexel size {size} uv {uv:e}");
                    let fused = program_uv([uv, uv], [0.0; 2], [0.0; 2], [0.5, 0.5], &g, false, true)[0];
                    fused_differs += (point(fused, s) != model) as u64;
                    checked += 1;
                }
            }
        }
        // One rounding for uv x 16 size - 1/256 instead of two: the same
        // texel for these coordinates too.
        assert_eq!(fused_differs, 0, "of {checked}");
    }

    /// The centre: the same axes as the model's `psp_centre_axes` (its
    /// changes per PSP pixel are ours x 2: the limit x 8 in 16ths), and the
    /// replay's coordinate there, here + ddx dx + ddy dy, in its order.
    #[test]
    fn the_programs_centre_is_the_models() {
        let mut next = generator(0x5EED_0003);
        let mut random = move || (next() >> 8) as f32 / 16_777_216.0 - 0.5;
        let cut_off = Rules { cut: false, tie: false, centre: true };
        let mut checked = 0;
        for &size in &SIZES {
            let (w, h) = (size as f32, (size / 2).max(1) as f32);
            for linear in [false, true] {
                let g = uniform(size, (size / 2).max(1), linear, true, cut_off);
                let limit = if linear { LINEAR_CENTRE_LIMIT } else { NEAREST_CENTRE_LIMIT };
                for i in 0..20_000 {
                    // Changes around the limit, some exactly on it.
                    let scale = limit / (2.0 * w) * (1.0 + random() * 0.5);
                    let mut dx = [random() * 4.0 * scale, random() * 4.0 * scale * w / h];
                    let dy = [random() * 4.0 * scale, random() * 4.0 * scale * w / h];
                    if i % 7 == 0 {
                        dx[0] = limit / (2.0 * w);
                    }
                    let uv = [random() * 3.0, random() * 3.0];
                    let position = [(next_pixel(i) as f32) + 0.5, (next_pixel(i / 3) as f32) + 0.5];
                    let axes = psp_centre_axes([dx[0] * 2.0 * w, dx[1] * 2.0 * h], [dy[0] * 2.0 * w, dy[1] * 2.0 * h], linear);
                    let to_centre = position.map(|p| ((p - 0.5) as i32 & !1) as f32 + 1.0 - p);
                    let (ox, oy) = (if axes[0] { to_centre[0] } else { 0.0 }, if axes[1] { to_centre[1] } else { 0.0 });
                    let model = [uv[0] + dx[0] * ox + dy[0] * oy, uv[1] + dx[1] * ox + dy[1] * oy];
                    assert_eq!(program_uv(uv, dx, dy, position, &g, false, false), model, "size {size} linear {linear} dx {dx:?} dy {dy:?}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 400_000);
    }

    /// Centre and cut together, the multiply-adds rounded once (a GPU's
    /// fused MAD) or the centre's offsets summed first (fast maths), against
    /// the replay's order: how often the 16th taken differs (a coordinate
    /// within a float step of a 16th's edge).
    #[test]
    fn fused_centre_and_cut_rarely_differ() {
        let mut next = generator(0x5EED_0005);
        let mut random = move || (next() >> 8) as f32 / 16_777_216.0 - 0.5;
        let (mut differ, mut checked) = (0u32, 0u32);
        for &size in &SIZES[3..] {
            let w = size as f32;
            let g = uniform(size, size, true, true, Rules::ALL);
            for i in 0..20_000 {
                let d = LINEAR_CENTRE_LIMIT / (2.0 * w) * random();
                let (dx, dy) = ([d, d * 0.3], [d * 0.2, d]);
                let uv = [random() * 3.0, random() * 3.0];
                let position = [(next_pixel(i) as f32) + 0.5, (next_pixel(i / 3) as f32) + 0.5];
                let a = program_uv(uv, dx, dy, position, &g, false, false);
                for (fused, grouped) in [(true, false), (false, true), (true, true)] {
                    differ += (program_uv_in(uv, dx, dy, position, &g, false, fused, grouped) != a) as u32;
                    checked += 1;
                }
            }
        }
        std::println!("centre + cut in other orders: {differ} of {checked} differ");
        assert!(differ * 1000 < checked, "{differ} of {checked}");
    }

    /// The shift is the cut's mean: over samples at any step but whole
    /// sixteenths the cut leaves the coordinate 1/32 texel low, and the
    /// shifted one never more than 1/32 from the cut one.
    #[test]
    fn the_shift_is_the_mean_of_the_cut() {
        let shift = shift_of(1, 1, true, false, true)[0];
        for step in [0.013f32, 0.11, 0.371, 0.93, 1.7, 3.33] {
            let (mut plain, mut shifted, mut count) = (0.0f64, 0.0f64, 0);
            for i in 0..4096 {
                let x = 0.007 + i as f32 * step;
                plain += (x - texel_cut(x)) as f64;
                let off = x + shift - texel_cut(x);
                assert!(off.abs() <= 1.0 / 32.0 + 0.001, "{x} {off}");
                shifted += off as f64;
                count += 1;
            }
            let (plain, shifted) = (plain / count as f64, shifted / count as f64);
            assert!((plain - 1.0 / 32.0).abs() < 0.002, "step {step}: {plain}");
            assert!(shifted.abs() < 0.002, "step {step}: {shifted}");
        }
    }

    /// The nearest filter: the point sample at the shifted coordinate is the
    /// GE's texel, edges included.
    #[test]
    fn the_nearest_shift_is_the_whole_rule() {
        for size in [16u32, 64, 512] {
            let shift = shift_of(size, size, false, false, true)[0];
            for i in 16..size * 16 {
                let uv = i as f32 / (16 * size) as f32;
                assert_eq!(point(uv + shift, size as f32), nearest_texel(uv * size as f32) as i64, "{i} of {size}");
            }
        }
    }

    #[test]
    fn who_takes_which_shift() {
        assert_eq!(shift_of(32, 64, true, false, false), [-1.0 / 1024.0, -1.0 / 2048.0]);
        // The GE's filter cuts itself; the tie stays.
        assert_eq!(shift_of(32, 64, true, true, true), [0.0; 2]);
        assert_eq!(shift_of(32, 64, false, true, true), [-NEAREST_TIE / 32.0, -NEAREST_TIE / 64.0]);
        // Through mode takes the texel after an edge.
        assert_eq!(shift_of(32, 64, false, false, false), [0.0; 2]);
    }

    #[test]
    fn the_shift_goes_into_the_offsets() {
        let (row_u, row_v) = ([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]);
        assert_eq!(shifted_raw_uv(row_u, row_v, false, [0.5, 0.25]), ([1.0, 2.0, 3.5, 4.25], row_v));
        assert_eq!(shifted_raw_uv(row_u, row_v, true, [0.5, 0.25]), ([1.0, 2.0, 3.0, 4.5], [5.0, 6.0, 7.0, 8.25]));
    }

    fn next_pixel(i: usize) -> usize {
        (i * 7919) % 960
    }

    /// Every rule off: the coordinates as they came, whatever the
    /// derivatives (the old programs' sample; -0 may come back as 0, the
    /// same texel).
    #[test]
    fn off_is_the_coordinate_itself() {
        let mut next = generator(0x5EED_0004);
        for uv in coordinates(256.0, &mut next) {
            for g in [OFF, uniform(256, 64, true, true, Rules::NONE)] {
                for fused in [false, true] {
                    let out = program_uv([uv, -uv], [uv * 0.01, 0.003], [0.0, uv], [3.5, 8.5], &g, false, fused);
                    assert_eq!(out, [uv, -uv]);
                }
            }
        }
    }

    #[test]
    fn the_uniform_follows_the_draw() {
        assert_eq!(uniform(256, 64, false, true, Rules::ALL), [4096.0, 1024.0, -1.0 / 256.0, 1.0, 1.0 / 256.0, 1.0 / 64.0, 8.0, 1.0]);
        // Through mode: no tie; bilinear: no tie, the centre at 1/16 texel per PSP pixel.
        assert_eq!(uniform(256, 64, false, false, Rules::ALL)[2], 0.0);
        assert_eq!(uniform(256, 64, true, true, Rules::ALL)[2..4], [0.0, 0.0]);
        assert_eq!(uniform(256, 64, true, true, Rules::ALL)[6], 0.5);
        // The tie only with the cut; the centre alone keeps the sizes.
        assert_eq!(uniform(256, 64, false, true, Rules { cut: false, tie: true, centre: true })[2..8], [0.0, 1.0, 1.0 / 256.0, 1.0 / 64.0, 8.0, 0.0]);
        assert_eq!(uniform(256, 64, false, true, Rules { cut: true, tie: false, centre: false })[2..8], [0.0, 1.0, 1.0 / 256.0, 1.0 / 64.0, -1.0, 1.0]);
        assert_eq!(uniform(256, 64, false, true, Rules::NONE), OFF);
        assert!(applies(false, false, 1) && applies(false, false, 0));
        assert!(!applies(true, false, 0) && !applies(false, true, 0) && !applies(false, false, 4));
    }
}
