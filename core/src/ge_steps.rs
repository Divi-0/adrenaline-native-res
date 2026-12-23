//! The arithmetic of the PSP-depth set's GE_GATHER and GE_WIDE programs
//! (GE_STEPS in nativeres_textured_f.cg and its sibling sources): `GeTexel`
//! and `GeShade` with negated floors, weights x 255 and the fog's / 256 in
//! its own terms, against the forms they replace (the programs with four
//! point samples still have those) and the GE's whole numbers. Tests only.
//!
//! The Vita's GPU adds mostly toward zero and multiplies mostly to the
//! nearest, two roundings for a multiply-add. So every value here is the
//! `Range` of all results that any rounding of any of its steps can give: a
//! floor both ends agree on holds however the GPU rounds, and a range of one
//! value says that nothing was rounded at all.

extern crate std;

/// All values a step can have, both ends included.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Range {
    low: f32,
    high: f32,
}

/// The largest f32 not above `x`.
fn below(x: f64) -> f32 {
    let near = x as f32;
    if near as f64 > x { near.next_down() } else { near }
}

/// The smallest f32 not below `x`.
fn above(x: f64) -> f32 {
    let near = x as f32;
    if (near as f64) < x { near.next_up() } else { near }
}

fn is(value: f32) -> Range {
    Range { low: value, high: value }
}

/// `value` as a sample or an interpolated value brings it, a few ulp off.
fn about(value: f32) -> Range {
    Range { low: value * (1.0 - 3.0e-7), high: value * (1.0 + 3.0e-7) }
}

// (Sums and products of two f32 of these sizes are exact in f64.)
impl core::ops::Add for Range {
    type Output = Range;
    fn add(self, other: Range) -> Range {
        Range { low: below(self.low as f64 + other.low as f64), high: above(self.high as f64 + other.high as f64) }
    }
}

impl core::ops::Neg for Range {
    type Output = Range;
    fn neg(self) -> Range {
        Range { low: -self.high, high: -self.low }
    }
}

impl core::ops::Sub for Range {
    type Output = Range;
    fn sub(self, other: Range) -> Range {
        self + -other
    }
}

impl core::ops::Mul for Range {
    type Output = Range;
    fn mul(self, other: Range) -> Range {
        let (a, b) = (self.low as f64 * other.low as f64, self.high as f64 * other.high as f64);
        let (c, d) = (self.low as f64 * other.high as f64, self.high as f64 * other.low as f64);
        Range { low: below(a.min(b).min(c.min(d))), high: above(a.max(b).max(c.max(d))) }
    }
}

impl Range {
    /// The program's FLOOR, the same for every value of the range.
    fn floor(self) -> Range {
        assert_eq!(self.low.floor(), self.high.floor(), "the floor of {self:?} is the rounding's");
        is(self.low.floor())
    }

    fn min(self, most: f32) -> Range {
        Range { low: self.low.min(most), high: self.high.min(most) }
    }

    /// The value, which no step rounded.
    fn exact(self) -> f32 {
        assert_eq!(self.low, self.high, "rounded");
        self.low
    }

    /// GXM's conversion to a byte (to the nearest, ties to even, saturating).
    fn byte(self) -> u32 {
        let byte = |value: f32| value.round_ties_even().clamp(0.0, 255.0) as u32;
        assert_eq!(byte(self.low), byte(self.high), "the byte of {self:?} is the rounding's");
        byte(self.low)
    }
}

const THIRTY_SECOND: Range = Range { low: 1.0 / 32.0, high: 1.0 / 32.0 };

/// The first lerps of a texel row, as the four point samples' program has them.
fn row_before(a: Range, b: Range, fraction: f32) -> Range {
    ((a + (b - a) * is(fraction)) * is(255.0) + THIRTY_SECOND).floor()
}

/// GE_GATHER's: weights x 255.
fn row(a: Range, b: Range, fraction: f32) -> Range {
    let weights = [is(fraction) * is(-255.0) + is(255.0), is(fraction) * is(255.0)];
    (b * weights[1] + (a * weights[0] + THIRTY_SECOND)).floor()
}

/// Every pair of texels of a row, at every sixteenth.
#[test]
fn rows_mix_as_the_ges() {
    for a in 0..=255u32 {
        for b in 0..=255u32 {
            let (left, right) = (about(a as f32 / 255.0), about(b as f32 / 255.0));
            for sixteenths in 0..16u32 {
                let fraction = sixteenths as f32 / 16.0;
                let mixed = ((a * (16 - sixteenths) + b * sixteenths) >> 4) as f32;
                assert_eq!(row(left, right, fraction).exact(), mixed, "{a} {b} at {sixteenths}");
                assert_eq!(row_before(left, right, fraction).exact(), mixed, "before: {a} {b} at {sixteenths}");
            }
        }
    }
}

/// Every pair of rows, at every sixteenth: exact but for the one floor. The
/// new form's is negated.
#[test]
fn columns_mix_as_the_ges() {
    for top in 0..=255u32 {
        for bottom in 0..=255u32 {
            for sixteenths in 0..16u32 {
                let (above, below) = (is(top as f32), is(bottom as f32));
                let mix = is((above + (below - above) * is(sixteenths as f32 / 16.0)).exact());
                let mixed = ((top * (16 - sixteenths) + bottom * sixteenths) >> 4) as f32;
                assert_eq!(mix.floor().exact(), mixed);
                assert_eq!((is(0.0) - mix.floor()).exact(), -mixed);
            }
        }
    }
}

/// a + b as the GPU's adder may round it: to the nearest or toward zero.
fn sum(a: f32, b: f32, nearest: bool) -> f32 {
    let exact = a as f64 + b as f64;
    match (nearest, exact < 0.0) {
        (true, _) => exact as f32,
        (false, true) => above(exact),
        (false, false) => below(exact),
    }
}

fn frac(x: f32, nearest: bool) -> f32 {
    sum(x, -x.floor(), nearest)
}

/// The program's FLOOR, x - frac(x).
fn floor(x: f32, nearest: bool) -> f32 {
    sum(x, -frac(x, nearest), nearest)
}

/// GE_GATHER's coordinates: scaled to sixteenths first they are the same
/// numbers; the fraction is the GE's, exactly, and the gather lies inside the
/// footprint whose first texel is the GE's, 1/32 texel from its edge at
/// least. Bilinear and nearest (uTexSize.zw = 8, 1 and 0, 0).
#[test]
fn the_steps_give_the_ges_texel_and_fraction() {
    for size in [1u32, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        let texels = size as f32;
        let to_texture = 1.0 / (texels * 16.0);
        for place in -4 * 16 * size.min(512) as i32..=4 * 16 * size.min(512) as i32 {
            for within in [0.0f32, 1.0e-6, 0.3, 0.999] {
                let uv = (place as f32 + within) * to_texture;
                let steps = uv * (texels * 16.0);
                assert_eq!(steps, uv * texels * 16.0);
                let sixteenth = steps.floor() as i32;
                for nearest in [false, true] {
                    // (Between -1 and 0 it can be an ulp off -1.)
                    let whole = floor(steps, nearest);
                    assert!((whole - sixteenth as f32).abs() < 1.0e-6);
                    for [back, bilinear] in [[8.0f32, 1.0f32], [0.0, 0.0]] {
                        let at = sum(whole * (bilinear * (1.0 / 16.0)), back * (1.0 / 16.0), nearest);
                        let ge = sixteenth - back as i32;
                        let wanted = if bilinear == 1.0 { (ge & 15) as f32 / 16.0 } else { 0.0 };
                        assert_eq!(frac(at, nearest), wanted, "{steps} of {size}");
                        // In texels, less the half the unit takes off.
                        let gather = (is(whole) * is(to_texture) + is((8.5 - back) * to_texture)) * is(texels) - is(0.5);
                        let texel = (ge >> 4) as f32;
                        let edge = 1.0 / 32.0 - 1.0e-4;
                        assert!(gather.low >= texel + edge && gather.high <= texel + 1.0 - edge, "{steps} of {size}: {gather:?}, not in {texel}");
                    }
                }
            }
        }
    }
}

/// Every vertex colour, texel and colour scale: the modulated colour, whole
/// for GeShade and as the byte the flat and constant-colour programs write.
/// The texel comes negated, -(p + 1) with it, so the product is positive.
#[test]
fn the_modulated_colour_is_the_same() {
    for color in 0..=255u32 {
        let p1 = (about(color as f32 / 255.0) * is(255.0) + is(1.01)).floor();
        assert_eq!(p1.exact(), color as f32 + 1.0);
        for texel in 0..=255u32 {
            for scale in [1u32, 2] {
                let share = is(scale as f32) * is(1.0 / 256.0);
                let whole = (((color + 1) * texel * scale) >> 8) as f32;
                let product = is(((is(0.0) - p1) * is(-(texel as f32)) * share).exact());
                let before = is((p1 * is(texel as f32) * share).exact());
                assert_eq!(product, before);
                assert_eq!((is(0.0) - product.floor()).exact(), -whole);
                let half_down = is(127.5 / 256.0);
                assert_eq!((product - half_down).byte(), (whole as u32).min(255));
                // The constant colour's: uTint = (p + 1) x scale / 256.
                let tint = is((p1 * share).exact());
                assert_eq!(((is(0.0) - is(-(texel as f32))) * tint - half_down).exact(), (before - half_down).exact());
            }
        }
    }
}

/// The specular added to the negated colour, and the clamp.
#[test]
fn the_specular_is_added_as_before() {
    for scale in [1.0f32, 2.0] {
        for specular in 0..=255u32 {
            let whole = (about(specular as f32 / 255.0) * is(255.0) + is(0.01)).floor();
            assert_eq!(whole.exact(), specular as f32);
            for color in 0..=510u32 {
                let negated = is(-(color as f32)) + (is(0.0) - whole) * is(scale);
                let before = (is(color as f32) + whole * is(scale)).min(255.0);
                assert_eq!((-negated).min(255.0).exact(), before.exact());
            }
        }
    }
}

/// The GE's fog on a colour 0..255.
fn ge_fog(color: u32, fog: u32, factor: u32) -> u32 {
    (color * factor + fog * (255 - factor) + 255) >> 8
}

/// Every colour, fog colour and fog factor, in the three forms GeShade gives
/// it back: no step of either form rounds.
#[test]
fn the_fog_is_the_same() {
    let part = is(1.0 / 256.0);
    for fog in 0..=255u32 {
        let f = is(fog as f32);
        let offset = is((f * is(255.0) + is(255.0)).exact());
        let (fog_part, offset_part) = (is((f * part).exact()), is((offset * part).exact()));
        let bytes_offset = is((offset_part - is(127.5 / 256.0)).exact());
        for color in 0..=255u32 {
            let c = is(color as f32);
            let apart = is((c * part - fog_part).exact());
            for factor in 0..=255u32 {
                // The program has the factor negated and negates it back.
                let k = is(factor as f32);
                let wanted = ge_fog(color, fog, factor);
                let blended = apart * k;
                let unfloored = (blended + offset_part).exact();
                let before = ((k * (c - f) + offset) * part).exact();
                assert_eq!(unfloored, before, "{color} fog {fog} x {factor}");
                assert_eq!(unfloored.floor(), wanted as f32, "{color} fog {fog} x {factor}");
                let bytes = is((blended + bytes_offset).exact());
                assert_eq!(bytes.exact(), (is(before) - is(127.5 / 256.0)).exact());
                assert_eq!(bytes.byte(), wanted, "{color} fog {fog} x {factor}");
            }
        }
    }
}

/// The fog factor's clamp behind the scale and the 0.01, not before them.
#[test]
fn the_fog_factor_is_the_same() {
    for step in -(1i32 << 18)..=5 << 18 {
        let fog = step as f32 / 1048576.0 * 1.000_1;
        for nearest in [false, true] {
            let before = sum(fog.clamp(0.0, 1.0) * 256.0, 0.01, nearest).floor().min(255.0);
            assert_eq!(sum(fog * 256.0, 0.01, nearest).clamp(0.0, 255.5).floor(), before, "{fog}");
        }
    }
}
