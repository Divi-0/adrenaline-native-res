//! The GE's own arithmetic for vertex positions, as measured on a PSP
//! (ppsspp-ref GPU/Software/GEMath.h, the gpu/probe experiments): float24
//! values (floats with the low 8 mantissa bits clear), products truncated
//! at a fixed bit weight, matrix rows summed exactly then truncated, its
//! own reciprocal (a table), an adder without guard bits.
//!
//! Used to find out how exact our depth can get (2026-11-23, God of War's
//! title fence: near-coplanar draws tie in the PSP's 16-bit depth): with
//! `GE_EXACT_DEPTH` set (the replay's `REPLAY_DEPTH_MODE` 8), raw corners
//! take their screen depth from `screen_z`, compared with Sony's own depth
//! buffer.

use core::sync::atomic::{AtomicU8, Ordering};

/// Raw corners take their screen depth from `screen_z` (debugging, the
/// replay): 0 off, 1 all of the GE's arithmetic, 2 float clip coordinates
/// with the GE's viewport steps, 3 the GE's clip coordinates with a float
/// viewport.
pub static GE_EXACT_DEPTH: AtomicU8 = AtomicU8::new(0);

/// `f` with the low 8 mantissa bits cleared.
pub fn truncate24(f: f32) -> f32 {
    f32::from_bits(f.to_bits() & 0xFFFF_FF00)
}

/// 2^e as a double (e from -1022 to 1023).
pub fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// floorf for |x| < 2^31.
pub fn floor(x: f32) -> f32 {
    let t = x as i32 as f32;
    if t > x {
        t - 1.0
    } else {
        t
    }
}

/// One term of a matrix row: `mantissa x 2^lsb`.
#[derive(Clone, Copy)]
struct Term {
    mantissa: i32,
    lsb: i32,
}

/// The exact product of two float24s truncated to 15 fraction bits below
/// the inputs' exponents combined (ppsspp-ref `GEProduct`); zero and
/// denormals give no term.
fn product(a: f32, b: f32) -> Option<Term> {
    let (ba, bb) = (a.to_bits(), b.to_bits());
    let (ea, eb) = (((ba >> 23) & 0xFF) as i32, ((bb >> 23) & 0xFF) as i32);
    if ea == 0 || eb == 0 {
        return None;
    }
    let ma = ((ba & 0x007F_FFFF) | 0x0080_0000) as u64;
    let mb = ((bb & 0x007F_FFFF) | 0x0080_0000) as u64;
    let m = ((ma * mb) >> 31) as i32;
    Some(Term { mantissa: if (ba ^ bb) & 0x8000_0000 != 0 { -m } else { m }, lsb: (ea - 127) + (eb - 127) - 15 })
}

/// A matrix row as the GE sums it (`GERowSum`): every term truncated to the
/// bit weight of the largest, added exactly, the sum a float24.
fn row_sum(terms: &[Option<Term>]) -> f32 {
    let Some(top) = terms.iter().flatten().map(|term| term.lsb).max() else {
        return 0.0;
    };
    // (Mantissas stay below 2^18, so a few of them below 2^31.)
    let mut sum: i32 = 0;
    for term in terms.iter().flatten() {
        let shift = top - term.lsb;
        if shift < 32 {
            let m = term.mantissa;
            sum += if m < 0 { -((-m) >> shift) } else { m >> shift };
        }
    }
    if sum == 0 {
        return 0.0;
    }
    truncate24(((sum as f32) as f64 * pow2(top)) as f32)
}

/// `a x b + c x d` as the GE's matrix unit sums two terms (`GERowSum` of
/// two `GEProduct`s): a curve normal's cross product (`patch`).
pub fn product_sum(a: f32, b: f32, c: f32, d: f32) -> f32 {
    row_sum(&[product(a, b), product(c, d)])
}

/// `a x b` of two 4x4 matrices in the GE's row-vector layout (entry r, c at
/// r x 4 + c), each entry summed like a row (`GECombineMatrices`).
pub fn combine(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            let terms: [Option<Term>; 4] = core::array::from_fn(|k| product(a[r * 4 + k], b[k * 4 + c]));
            out[r * 4 + c] = row_sum(&terms);
        }
    }
    out
}

/// Clip coordinate `c` of position `v` through the combined matrix `m`
/// (`GEClipComponent`): the position truncated to float24s, the
/// translation a term of its own.
pub fn clip_component(v: [f32; 3], m: &[f32; 16], c: usize) -> f32 {
    row_sum(&[
        product(truncate24(v[0]), m[c]),
        product(truncate24(v[1]), m[4 + c]),
        product(truncate24(v[2]), m[8 + c]),
        product(1.0, m[12 + c]),
    ])
}

/// The GE's reciprocal segments (`geRecipSegments`): start in units of
/// 2^-17 and slope in units of 2^-23 per step of the low 8 mantissa bits.
pub const RECIP: [(i32, i32); 128] = [
    (131072, -254), (130055, -250), (129054, -246), (128071, -243),
    (127099, -239), (126143, -235), (125203, -232), (124274, -228),
    (123361, -225), (122461, -222), (121574, -219), (120700, -216),
    (119836, -212), (118986, -209), (118150, -207), (117323, -204),
    (116508, -201), (115704, -198), (114913, -196), (114130, -193),
    (113358, -190), (112599, -188), (111847, -185), (111107, -183),
    (110375, -180), (109654, -178), (108943, -176), (108239, -173),
    (107545, -171), (106861, -169), (106184, -167), (105517, -165),
    (104858, -163), (104206, -161), (103563, -159), (102927, -157),
    (102300, -155), (101680, -153), (101067, -151), (100463, -150),
    (99865, -148), (99273, -146), (98689, -144), (98113, -143),
    (97542, -141), (96977, -139), (96421, -138), (95869, -136),
    (95326, -135), (94786, -133), (94255, -132), (93727, -130),
    (93207, -129), (92691, -127), (92182, -126), (91680, -125),
    (91180, -123), (90688, -122), (90201, -121), (89717, -119),
    (89240, -118), (88769, -117), (88302, -116), (87838, -114),
    (87381, -113), (86928, -112), (86481, -111), (86037, -110),
    (85599, -109), (85164, -108), (84732, -106), (84307, -105),
    (83885, -104), (83468, -103), (83055, -102), (82646, -101),
    (82241, -100), (81839, -99), (81442, -98), (81049, -97),
    (80659, -96), (80275, -96), (79892, -95), (79513, -94),
    (79138, -93), (78766, -92), (78398, -91), (78033, -90),
    (77673, -90), (77315, -89), (76960, -88), (76608, -87),
    (76260, -86), (75914, -85), (75574, -85), (75234, -84),
    (74898, -83), (74564, -82), (74236, -82), (73908, -81),
    (73584, -80), (73264, -80), (72944, -79), (72628, -78),
    (72316, -78), (72005, -77), (71697, -76), (71393, -76),
    (71090, -75), (70789, -74), (70493, -74), (70197, -73),
    (69906, -73), (69615, -72), (69327, -71), (69042, -71),
    (68759, -70), (68479, -70), (68200, -69), (67925, -69),
    (67650, -68), (67378, -67), (67109, -67), (66841, -66),
    (66577, -66), (66313, -65), (66052, -65), (65793, -64),
];

/// The GE's reciprocal of a normal float24 (`GERecip`; w's exponent below 126).
pub fn recip(w: f32) -> f32 {
    let bits = w.to_bits();
    let i = (bits >> 8) & 0x7FFF;
    let e = ((bits >> 23) & 0xFF) as i32 - 127;
    let (b, m) = RECIP[(i >> 8) as usize];
    let q = (64 * b + 63 + m * (i & 255) as i32) >> 7;
    let r = (q as f64 * pow2(-16 - e)) as f32;
    if bits & 0x8000_0000 != 0 {
        -r
    } else {
        r
    }
}

/// A product formed exactly, then truncated to a float24 (`ProductToFloat24`).
pub fn product_to_f24(d: f64) -> f32 {
    let mut bits = d.to_bits();
    if (bits >> 52) & 0x7FF != 0x7FF {
        bits &= !((1u64 << (52 - 15)) - 1);
    }
    f64::from_bits(bits) as f32
}

/// The product of a texture coordinate and 1/q kept to a float's 23
/// mantissa bits, truncated (`GEUVProduct`).
pub fn uv_product(d: f64) -> f32 {
    let mut bits = d.to_bits();
    if (bits >> 52) & 0x7FF != 0x7FF {
        bits &= !((1u64 << (52 - 23)) - 1);
    }
    f64::from_bits(bits) as f32
}

/// The segments of the reciprocal the GE's triangle setup takes of twice a
/// triangle's area (`geSetupRecip`): start and slope, per step of the eight
/// bits below the top one (ppsspp-ref GPU/Software/GEMath.cpp, measured on
/// a PSP).
pub const SETUP_RECIP: [(i32, i32); 256] = [
    (8388735, -257), (8355952, -254), (8323568, -252), (8291440, -250),
    (8259552, -248), (8227904, -246), (8196496, -244), (8165328, -242),
    (8134400, -240), (8103696, -238), (8073232, -237), (8043008, -235),
    (8012992, -233), (7983200, -231), (7953632, -230), (7924288, -228),
    (7895152, -226), (7866240, -225), (7837520, -223), (7809024, -221),
    (7780736, -220), (7752640, -218), (7724752, -217), (7697072, -215),
    (7669584, -213), (7642288, -212), (7615184, -210), (7588272, -209),
    (7561552, -208), (7535024, -206), (7508672, -205), (7482512, -203),
    (7456528, -202), (7430736, -200), (7405104, -199), (7379664, -198),
    (7354384, -196), (7329280, -195), (7304352, -194), (7279600, -192),
    (7255008, -191), (7230576, -190), (7206320, -188), (7182208, -187),
    (7158272, -186), (7134496, -185), (7110864, -183), (7087392, -182),
    (7064080, -181), (7040928, -180), (7017920, -179), (6995056, -178),
    (6972336, -176), (6949776, -175), (6927360, -174), (6905088, -173),
    (6882960, -172), (6860960, -171), (6839104, -170), (6817408, -169),
    (6795824, -168), (6774384, -166), (6753088, -165), (6731920, -164),
    (6710880, -163), (6689968, -162), (6669200, -161), (6648544, -160),
    (6628032, -159), (6607632, -158), (6587360, -157), (6567216, -156),
    (6547200, -155), (6527296, -154), (6507520, -154), (6487856, -153),
    (6468320, -152), (6448896, -151), (6429584, -150), (6410384, -149),
    (6391312, -148), (6372352, -147), (6353488, -146), (6334752, -145),
    (6316128, -145), (6297600, -144), (6279184, -143), (6260880, -142),
    (6242672, -141), (6224576, -140), (6206592, -140), (6188704, -139),
    (6170928, -138), (6153248, -137), (6135664, -136), (6118176, -136),
    (6100800, -135), (6083520, -134), (6066336, -133), (6049248, -133),
    (6032256, -132), (6015360, -131), (5998544, -130), (5981840, -130),
    (5965232, -129), (5948704, -128), (5932272, -128), (5915920, -127),
    (5899680, -126), (5883504, -125), (5867440, -125), (5851440, -124),
    (5835552, -123), (5819728, -123), (5804000, -122), (5788352, -121),
    (5772800, -121), (5757328, -120), (5741920, -119), (5726608, -119),
    (5711392, -118), (5696240, -118), (5681168, -117), (5666176, -116),
    (5651264, -116), (5636432, -115), (5621680, -114), (5606992, -114),
    (5592400, -113), (5577872, -113), (5563424, -112), (5549040, -112),
    (5534736, -111), (5520512, -110), (5506368, -110), (5492272, -109),
    (5478272, -109), (5464320, -108), (5450464, -108), (5436656, -107),
    (5422928, -106), (5409264, -106), (5395680, -105), (5382160, -105),
    (5368704, -104), (5355312, -104), (5341984, -103), (5328736, -103),
    (5315552, -102), (5302416, -102), (5289360, -101), (5276368, -101),
    (5263440, -100), (5250560, -100), (5237760, -99), (5225008, -99),
    (5212336, -98), (5199712, -98), (5187152, -97), (5174656, -97),
    (5162208, -96), (5149840, -96), (5137520, -96), (5125248, -95),
    (5113056, -95), (5100896, -94), (5088816, -94), (5076784, -93),
    (5064816, -93), (5052896, -92), (5041040, -92), (5029232, -92),
    (5017472, -91), (5005776, -91), (4994144, -90), (4982560, -90),
    (4971024, -89), (4959536, -89), (4948112, -89), (4936736, -88),
    (4925408, -88), (4914144, -87), (4902928, -87), (4891760, -87),
    (4880640, -86), (4869568, -86), (4858560, -85), (4847584, -85),
    (4836672, -85), (4825792, -84), (4814976, -84), (4804208, -83),
    (4793488, -83), (4782800, -83), (4772176, -82), (4761600, -82),
    (4751056, -82), (4740576, -81), (4730128, -81), (4719744, -81),
    (4709392, -80), (4699088, -80), (4688816, -79), (4678608, -79),
    (4668432, -79), (4658304, -78), (4648224, -78), (4638192, -78),
    (4628192, -77), (4618240, -77), (4608320, -77), (4598464, -76),
    (4588640, -76), (4578848, -76), (4569104, -75), (4559408, -75),
    (4549744, -75), (4540128, -74), (4530544, -74), (4521008, -74),
    (4511520, -74), (4502048, -73), (4492640, -73), (4483264, -73),
    (4473920, -72), (4464608, -72), (4455360, -72), (4446128, -71),
    (4436944, -71), (4427792, -71), (4418688, -71), (4409616, -70),
    (4400576, -70), (4391568, -70), (4382608, -69), (4373680, -69),
    (4364800, -69), (4355936, -69), (4347120, -68), (4338336, -68),
    (4329600, -68), (4320880, -67), (4312208, -67), (4303568, -67),
    (4294960, -67), (4286384, -66), (4277840, -66), (4269344, -66),
    (4260880, -66), (4252432, -65), (4244032, -65), (4235664, -65),
    (4227328, -65), (4219024, -64), (4210752, -64), (4202512, -64),
];

/// The setup reciprocal of `abs_det` (> 0) and its exponent e (the top bit):
/// n / det x 2^14 comes out as (n q) >> (e + 2) (`GESetupRecip`).
pub fn setup_recip(abs_det: u64) -> (i64, i32) {
    let e = 63 - abs_det.leading_zeros() as i32;
    // The 16 bits below the top one.
    let index = (if e >= 16 { abs_det >> (e - 16) } else { abs_det << (16 - e) }) as i32 - 65536;
    let (k, m) = SETUP_RECIP[(index >> 8) as usize & 255];
    (((2 * k + m * (index & 255)) >> 8) as i64, e)
}

/// The GE's adder (`GEAdd`): the smaller term truncated to the larger's precision.
pub fn add(a: f32, b: f32) -> f32 {
    let (mut ba, mut bb) = (a.to_bits(), b.to_bits());
    let (ea, eb) = (((ba >> 23) & 0xFF) as i32, ((bb >> 23) & 0xFF) as i32);
    if ea == 0 || eb == 0 {
        return match (ea, eb) {
            (0, 0) => 0.0,
            (0, _) => truncate24(b),
            _ => truncate24(a),
        };
    }
    let emax = ea.max(eb);
    let (na, nb) = (8 + emax - ea, 8 + emax - eb);
    ba = if na >= 24 { ba & 0x8000_0000 } else { ba & !((1u32 << na) - 1) };
    bb = if nb >= 24 { bb & 0x8000_0000 } else { bb & !((1u32 << nb) - 1) };
    f32::from_bits(ba) + f32::from_bits(bb)
}

/// A screen coordinate in 1/16 pixels as the GE has it, from our float
/// position `value` (PSP pixels, screen offset taken off). A transformed
/// vertex (`centre`: its viewport's centre, screen offset taken off): the GE
/// adds the scaled coordinate to the centre register with its adder (`add`;
/// the register lies in 2048 .. 4096, where a float24 steps by 1/16), which
/// truncates the smaller term to 1/16 toward zero; the rasterizer then floors
/// the exact sum to 1/16 (ppsspp-ref GEMath.h `GEAdd`, `GEViewport`;
/// TransformUnit.cpp `ClipToScreenInternal`). So left of and above the centre
/// a position rounds up, right of and below it down. Through mode (`None`):
/// floor(x x 16). (In 32 bits: the GE's screen coordinates end at 4096, and
/// the A9 converts to 64 only in software.)
pub fn screen_subpixel(value: f32, centre: Option<f32>) -> i32 {
    match centre {
        Some(centre) => ((centre * 16.0) as i32).wrapping_add(((value - centre) * 16.0) as i32),
        None => floor(value * 16.0) as i32,
    }
}

/// `screen_subpixel` of a transformed vertex, back in pixels: the position
/// the GE rasterizes and interpolates from.
pub fn screen_position(value: f32, centre: f32) -> f32 {
    screen_subpixel(value, Some(centre)) as f32 * (1.0 / 16.0)
}

/// Where the Vita and the replay put a draw's corners (debug `gepositions`,
/// replay `--ge-positions`; the bits of `positions`). 0: our float
/// positions, as before 2026-12-21; both since then, per game (game_quirks
/// `ge_positions`). Measured on the Vita against Sony's pictures of the
/// same frames: Phantasy Star's creator 2.062 -> 2.005, Monster Hunter's
/// fly-over 3.580 -> 3.542, Mototrax's title 1.693 -> 1.638, Need for
/// Speed's race 5.332 -> 5.285, God of War's title 2.026 -> 1.941; no GPU
/// time measured.
pub static GE_POSITIONS: AtomicU8 = AtomicU8::new(positions::GRID | positions::SAMPLE_LINES);

/// The bits of `GE_POSITIONS`.
pub mod positions {
    /// Transformed corners on the GE's 1/16 pixel grid toward the viewport
    /// centre (`screen_position`): the vertex programs of transformed draws
    /// (uniform z of uFormat / uDepth), the CPU's screen-space corners.
    /// Not for draws on the texel grid (`texel_grid`, which places their
    /// pixels itself).
    pub const GRID: u8 = 1;
    /// Corners on a 2x sample line right of or below a PSP pixel's centre
    /// moved 1/32 pixel on (`sample_line`; uniform w), every draw's.
    pub const SAMPLE_LINES: u8 = 2;
}

/// What a draw takes of `GE_POSITIONS`: (corners on the 1/16 grid,
/// sample lines moved off), `transformed` (a viewport centre) and not on
/// the texel grid for the first.
pub fn draw_positions(transformed: bool, on_texel_grid: bool) -> (bool, bool) {
    let bits = GE_POSITIONS.load(Ordering::Relaxed);
    (bits & positions::GRID != 0 && transformed && !on_texel_grid, bits & positions::SAMPLE_LINES != 0)
}

/// The Vita's fill rule (probed 2026-12-21, debug/lab/gegrid/rastlab.py:
/// every one of ~4,000 pixel centres lying exactly on an edge of random
/// triangles, through w 0.31..200 and clip spreads 1..4): top-left, the
/// GE's own (ppsspp-ref Rasterizer.cpp `IsRightSideOrFlatBottomLine`).
/// But our 2x samples sit a quarter pixel either side of the PSP pixel's
/// centre, the only point the GE samples: a sample on an edge should take
/// its centre's side. For a sample left of or above the centre (x.25) the
/// top-left rule gives that already (a left edge through it keeps the
/// centre inside, a right one leaves it out); for one right of or below it
/// (x.75) it gives the opposite. So a corner on such a line moves 1/32
/// pixel on, away from the centre: an upright edge through it then leaves
/// the sample on the centre's side. 1/32: the GPU places corners on a 1/16
/// Vita pixel grid (rounded; finer offsets are lost), so this is the
/// smallest move it keeps, and it lands on that grid exactly. Need for
/// Speed's billboard lower edge at y 126.25 (left out, as the GE: row
/// 126.5 lies below it) and a HUD bar ending at 208.75 (covered: 208.5
/// lies above it) in `sample_on_edge_inside`. `value`: a screen
/// coordinate in PSP pixels, on the GE's 1/16 grid.
pub fn sample_line(value: f32) -> f32 {
    if value - floor(value) == 0.75 {
        value + 1.0 / 32.0
    } else {
        value
    }
}

/// A corner's screen x, y where the Vita draws it (`draw_positions`):
/// on the GE's grid toward `centre` (`screen_position`) with `grid`, then
/// off its sample line (`sample_line`) with `lines`.
pub fn corner_position(x: f32, y: f32, centre: Option<(f32, f32)>, (grid, lines): (bool, bool)) -> (f32, f32) {
    let (mut x, mut y) = (x, y);
    if let Some((cx, cy)) = centre.filter(|_| grid) {
        (x, y) = (screen_position(x, cx), screen_position(y, cy));
    }
    if lines {
        (x, y) = (sample_line(x), sample_line(y));
    }
    (x, y)
}

/// Whether a 2x sample lying exactly on a triangle's edge is inside it.
/// Our 2x samples sit a quarter pixel either side of a PSP pixel's centre,
/// and with positions on the GE's 1/16 grid (`screen_position`) edges often
/// run exactly through a row or column of them; a fill rule would then give
/// the whole row to one side, where the GE, which samples only the centre,
/// covers the pixel or not (Need for Speed's billboard: its lower edge at y
/// 126.25 took 2x row 252, half of PSP row 126, which the GE leaves out; a
/// HUD bar ending at 208.75 left out 2x row 417, which the GE covers in PSP
/// row 208). Such a sample takes the side of its PSP pixel's centre:
/// `at_centre` is the edge function there (positive inside); where that is
/// on the edge too, the GE's own rule decides (`top_left`: the edge is a
/// top or left one; ppsspp-ref Rasterizer.cpp `IsRightSideOrFlatBottomLine`
/// leaves out flat bottom and right edges).
pub fn sample_on_edge_inside(at_centre: f32, top_left: bool) -> bool {
    if at_centre != 0.0 { at_centre > 0.0 } else { top_left }
}

/// A texture coordinate in texels as the GE's sampler takes it, in 1/16
/// texels truncated toward zero (ppsspp-ref GPU/Software/Sampler.cpp
/// `TexelFixed`, probed: gpu/probe exp57); the nearest filter takes the
/// texel `>> 4`, the bilinear one moves it half a texel back (- 8) and
/// mixes by the last four bits. Out of i32 range (and NaN) `i32::MIN`, as
/// the GE (exp5: s >= 2^18 on a 512 wide repeating texture reads texel 0).
pub fn texel_fixed(texels: f32) -> i32 {
    let fixed = texels * 16.0;
    if fixed >= -2147483648.0 && fixed < 2147483648.0 { fixed as i32 } else { i32::MIN }
}

/// `texel_fixed` back in texels: where the GE samples (Kenka Bancho's word
/// game: a steep band of one texel column whose rows Sony's picture shows
/// 1/32 of a texel above ours, the mean of the cut).
pub fn texel_cut(texels: f32) -> f32 {
    texel_fixed(texels) as f32 * (1.0 / 16.0)
}

/// How far below an exact texel edge the GE's nearest sample lands: its
/// texture planes have floored gradients from an approximate reciprocal and
/// floored values (ppsspp-ref Rasterizer.cpp `ComputePlane`, `PlaneSpan`),
/// so a sample our float arithmetic puts on an edge the GE has a hair
/// before it. Seen in transformed draws; Persona 2's through-mode sprites
/// take the texel after (the replay's `NEAREST_TIE` leaves them out; the
/// exact side is the GE's plane arithmetic, texel_grid `UvPlane`).
pub const NEAREST_TIE: f32 = 1.0 / 4096.0;

/// The texel the GE's nearest filter takes at `texels` (`texel_fixed >> 4`),
/// a sample on an exact texel edge the texel before it (`NEAREST_TIE`).
/// Kenka Bancho's move list: a glyph quad at one texel per pixel from x
/// 19.5 (the GE's position of 19.4834), u from texel 35: every PSP centre
/// lies on a texel edge (u 36.0 at x 20.5), and Sony's picture shows the
/// texel before it in each.
pub fn nearest_texel(texels: f32) -> i32 {
    texel_fixed(texels - NEAREST_TIE) >> 4
}

/// The most texels per PSP pixel at which a nearest-filtered texture is
/// magnified: each of its texels is on the PSP's whole pixels.
pub const NEAREST_CENTRE_LIMIT: f32 = 1.0;

/// The same for the bilinear filter: the GE's 1/16 texel steps
/// (`texel_fixed`) each a pixel or more.
pub const LINEAR_CENTRE_LIMIT: f32 = 1.0 / 16.0;

/// Along which screen axes (x, y) a texture is sampled at the PSP pixel's
/// centre rather than at our 2x pixel's: where it is magnified so far that
/// the GE's sample positions (whole texels for the nearest filter,
/// `NEAREST_CENTRE_LIMIT`; sixteenths for the bilinear one,
/// `LINEAR_CENTRE_LIMIT`) are a pixel apart or more, the PSP's picture
/// shows them on its pixel grid: each 2x2 block of ours takes what the GE
/// takes at its centre. Where they are closer (minified textures, the
/// bilinear filter's smooth range) our 2x samples keep their own
/// position, the detail of 2x. `along_x` and `along_y`: the texture
/// coordinates' change in texels per PSP pixel along the screen's x and y
/// (u and v). Final Fantasy's world map: 32-texel tiles with the nearest
/// filter on 22 pixels near the horizon keep 2x; on 40 pixels at the
/// bottom they show the PSP's texel edges (airship scene 1.96 -> 1.15).
pub fn psp_centre_axes(along_x: [f32; 2], along_y: [f32; 2], linear: bool) -> [bool; 2] {
    let limit = if linear { LINEAR_CENTRE_LIMIT } else { NEAREST_CENTRE_LIMIT };
    let within = |d: [f32; 2]| d[0].abs().max(d[1].abs()) <= limit;
    [within(along_x), within(along_y)]
}

/// A screen coordinate (`GEViewport`): component / w as component x the
/// reciprocal, truncated, then scaled and offset; `None` where the GE's
/// arithmetic isn't modelled (w zero, denormal, huge or not finite).
pub fn viewport(clip_c: f32, clip_w: f32, scale: f32, center: f32) -> Option<f32> {
    let w = truncate24(clip_w);
    if !w.is_finite() || !clip_c.is_finite() || w.abs() < f32::MIN_POSITIVE || ((w.to_bits() >> 23) & 0xFF) >= 253 {
        return None;
    }
    let ndc = product_to_f24(truncate24(clip_c) as f64 * recip(w) as f64);
    Some(add(product_to_f24(ndc as f64 * scale as f64), center))
}

/// The GE's screen depth (0..65535, floored and clamped as with depth clamp)
/// of model position `model` under world, view (4x3 in our layout: row r =
/// the coefficients of x, y, z and the translation of output r) and
/// projection (4x4, row r = clip coordinate r), with the viewport's depth
/// scale and centre (float24 values). `None` where `viewport` gives none.
pub fn screen_z(model: [f32; 3], world: &[[f32; 4]; 3], view: &[[f32; 4]; 3], projection: &[[f32; 4]; 4], scale: f32, center: f32) -> Option<f32> {
    let mode = GE_EXACT_DEPTH.load(Ordering::Relaxed);
    let (z, w) = if mode == 2 {
        // Float clip coordinates as our programs compute them (world, view, projection in turn).
        let row = |m: &[f32; 4], v: [f32; 3]| m[0] * v[0] + m[1] * v[1] + m[2] * v[2] + m[3];
        let world_position = world.map(|r| row(&r, model));
        let view_position = view.map(|r| row(&r, world_position));
        (row(&projection[2], view_position), row(&projection[3], view_position))
    } else {
        let matrix = combined(world, view, projection);
        (clip_component(model, &matrix, 2), clip_component(model, &matrix, 3))
    };
    let value = if mode == 3 { Some(center + scale * z / w) } else { viewport(z, w, scale, center) };
    value.map(|value| floor(value).clamp(0.0, 65535.0))
}

/// World x view x projection as the GE combines them (`GECombineMatrices`),
/// in the GE's row-vector layout (entry k, c = coefficient of input k in
/// clip coordinate c); layouts as `screen_z`'s.
pub fn combined(world: &[[f32; 4]; 3], view: &[[f32; 4]; 3], projection: &[[f32; 4]; 4]) -> [f32; 16] {
    // To the GE's row-vector layout: entry (k, c) = coefficient of input k in output c.
    let affine = |m: &[[f32; 4]; 3]| -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for c in 0..3 {
            for k in 0..4 {
                out[k * 4 + c] = m[c][k];
            }
        }
        out[15] = 1.0;
        out
    };
    let mut proj = [0.0f32; 16];
    for c in 0..4 {
        for k in 0..4 {
            proj[k * 4 + c] = projection[c][k];
        }
    }
    combine(&combine(&affine(world), &affine(view)), &proj)
}

/// The clip z and w columns of `combined` (entries k, 2 and k, 3; rows x, y,
/// z, translation), without the sums that no depth needs: 20 of its 32.
pub fn combined_depth(world: &[[f32; 4]; 3], view: &[[f32; 4]; 3], projection: &[[f32; 4]; 4]) -> [[f32; 4]; 2] {
    // World x view: row k of the product, its last column (0, 0, 0, 1) as it is.
    let world_view: [[f32; 3]; 4] = core::array::from_fn(|k| {
        core::array::from_fn(|c| {
            let by = &view[c];
            let translation = if k == 3 { product(1.0, by[3]) } else { None };
            row_sum(&[product(world[0][k], by[0]), product(world[1][k], by[1]), product(world[2][k], by[2]), translation])
        })
    });
    [2, 3].map(|c| {
        let by = &projection[c];
        core::array::from_fn(|k| {
            let [x, y, z] = world_view[k];
            let translation = if k == 3 { product(1.0, by[3]) } else { None };
            row_sum(&[product(x, by[0]), product(y, by[1]), product(z, by[2]), translation])
        })
    })
}

/// The GE's screen depth in 32-bit integer steps only, as a vertex program
/// can do it (nativeres_raw_v.cg GE_DEPTH does it step for step):
/// `column_z` / `column_w` are the combined matrix's (`combined`) clip z
/// and w columns (rows x, y, z, translation). Same results as `screen_z`
/// (test `the_integer_way_is_the_ges_way`). Every product stays below 2^31:
/// float24 mantissas have 16 significant bits, so the GE's truncated
/// product of two is 2^15 + fa + fb + (fa fb >> 15); a full 16 x 17-bit
/// product is formed as two partial products without its low 8 bits (it
/// has at least 31, only its top 16 are kept).
pub mod integer {
    use super::RECIP;

    fn bits(f: f32) -> i32 {
        f.to_bits() as i32
    }
    fn float(b: i32) -> f32 {
        f32::from_bits(b as u32)
    }
    /// 2^e for e in -126..=127.
    fn pow2(e: i32) -> f32 {
        float((e + 127) << 23)
    }
    fn truncate24(f: f32) -> f32 {
        float(bits(f) & -256)
    }
    /// No term: its weight far below any other's.
    const NONE: (i32, i32) = (0, -100_000);

    /// (mantissa, bit weight) of the GE's truncated product of two float24s.
    fn product(a: f32, b: f32) -> (i32, i32) {
        let (ba, bb) = (bits(a), bits(b));
        let (ea, eb) = ((ba >> 23) & 255, (bb >> 23) & 255);
        if ea == 0 || eb == 0 {
            return NONE;
        }
        let (fa, fb) = ((ba >> 8) & 32767, (bb >> 8) & 32767);
        let m = 32768 + fa + fb + ((fa * fb) >> 15);
        (if (ba ^ bb) < 0 { -m } else { m }, ea + eb - 269)
    }

    fn shifted(term: (i32, i32), top: i32) -> i32 {
        let shift = top - term.1;
        if term.0 == 0 || shift >= 32 {
            return 0;
        }
        let a = term.0.abs() >> shift;
        if term.0 < 0 {
            -a
        } else {
            a
        }
    }

    fn row_sum(t: [(i32, i32); 4]) -> f32 {
        let top = t[0].1.max(t[1].1).max(t[2].1.max(t[3].1));
        if top == NONE.1 {
            return 0.0;
        }
        let sum = shifted(t[0], top) + shifted(t[1], top) + shifted(t[2], top) + shifted(t[3], top);
        if sum == 0 {
            return 0.0;
        }
        float24_of(sum, top)
    }

    /// The float24 `sum` x 2^`weight` truncated to 16 significant bits, made
    /// from bits: the Vita's GPU converts ints of 17+ bits to floats one
    /// low now and then (a device test of the program, 2026-11-24).
    fn float24_of(sum: i32, weight: i32) -> f32 {
        let a = sum.abs();
        // The leading bit's place + 1 (1 for 0 and 1, at most 24), as the
        // program's 23 comparisons (`GdFloat24Of`) find it.
        let length = (32 - a.leading_zeros() as i32).clamp(1, 24);
        let m16 = if length > 16 { a >> (length - 16) } else { a << (16 - length) };
        let sign = if sum < 0 { i32::MIN } else { 0 };
        float(sign | ((weight + length - 1 + 127) << 23) | ((m16 & 32767) << 8))
    }

    /// `Prepared::screen_z` is `screen_z`, bit for bit: random columns and
    /// models over wide exponent ranges, with zeros, denormals and huge values.
    #[test]
    fn prepared_is_screen_z() {
        let mut state = 0x2468_ACE1u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut value = |next: &mut dyn FnMut() -> u32| -> f32 {
            match next() % 16 {
                0 => 0.0,
                1 => f32::from_bits(next() & 0x807F_FFFF), // denormal or zero
                2 => f32::from_bits((next() & 0x80FF_FFFF) | 0x7E00_0000), // huge
                _ => {
                    let exponent = 127 + (next() % 40) as i32 - 20;
                    f32::from_bits((next() & 0x807F_FFFF) | ((exponent as u32) << 23))
                }
            }
        };
        let mut with_depth = 0;
        for round in 0..200_000 {
            let column_z = [value(&mut next), value(&mut next), value(&mut next), value(&mut next)];
            let column_w = [value(&mut next), value(&mut next), value(&mut next), value(&mut next)];
            let scale = truncate24(value(&mut next));
            let center = truncate24(f32::from_bits(next() % 0x4780_0000));
            let prepared = Prepared::new(column_z, column_w, scale, center);
            for _ in 0..4 {
                let model = [value(&mut next), value(&mut next), value(&mut next)];
                let expected = screen_z(model, column_z, column_w, scale, center);
                let got = prepared.screen_z(model);
                assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits), "round {round}: {model:?} {column_z:?} {column_w:?} {scale} {center}");
                with_depth += expected.is_some() as u32;
            }
        }
        assert!(with_depth > 100_000, "{with_depth}");
    }

    /// `float24_of`'s leading-bit length equals the program's 23
    /// comparisons for every magnitude up to 2^25 (and some beyond).
    #[test]
    fn length_is_the_programs() {
        let by_comparisons = |a: i32| {
            let mut length = 1;
            for b in 1..24 {
                if a >= 1 << b {
                    length = b + 1;
                }
            }
            length
        };
        let samples = (0..1 << 25).step_by(7).chain([0, 1, 2, 3, 1 << 23, (1 << 24) - 1, 1 << 24, 1 << 30, i32::MAX]);
        for a in samples {
            assert_eq!((32 - a.leading_zeros() as i32).clamp(1, 24), by_comparisons(a), "{a}");
        }
    }

    /// The four terms of a clip row (for device tests of the programs).
    pub fn lab_terms(model: [f32; 3], column: [f32; 4]) -> [(i32, i32); 4] {
        [
            product(truncate24(model[0]), column[0]),
            product(truncate24(model[1]), column[1]),
            product(truncate24(model[2]), column[2]),
            product(1.0, column[3]),
        ]
    }

    fn clip(model: [f32; 3], column: [f32; 4]) -> f32 {
        row_sum([
            product(truncate24(model[0]), column[0]),
            product(truncate24(model[1]), column[1]),
            product(truncate24(model[2]), column[2]),
            product(1.0, column[3]),
        ])
    }

    /// a x b truncated to 16 significant bits, for a, b in 2^15..2^17 with
    /// a b >= 2^30: (mantissa, its bit weight).
    fn product16(a: i32, b: i32) -> (i32, i32) {
        let p8 = a * (b >> 8) + ((a * (b & 255)) >> 8);
        let length = if p8 >= 1 << 25 {
            26
        } else if p8 >= 1 << 24 {
            25
        } else if p8 >= 1 << 23 {
            24
        } else {
            23
        };
        (p8 >> (length - 16), length - 8)
    }

    /// The 16-bit mantissa (hidden bit included) of a normal float24 and its bit weight.
    fn mantissa(f: f32) -> (i32, i32) {
        let b = bits(f);
        (32768 + ((b >> 8) & 32767), ((b >> 23) & 255) - 142)
    }

    fn add(a: f32, b: f32) -> f32 {
        let (mut ba, mut bb) = (bits(a), bits(b));
        let (ea, eb) = ((ba >> 23) & 255, (bb >> 23) & 255);
        if ea == 0 {
            return if eb == 0 { 0.0 } else { truncate24(b) };
        }
        if eb == 0 {
            return truncate24(a);
        }
        let emax = ea.max(eb);
        let (na, nb) = (8 + emax - ea, 8 + emax - eb);
        ba = if na >= 24 { ba & i32::MIN } else { ba & -(1 << na) };
        bb = if nb >= 24 { bb & i32::MIN } else { bb & -(1 << nb) };
        float(ba) + float(bb)
    }

    /// `screen_z` for many vertices of one transform: what the columns give to
    /// each product worked out once, and each model coordinate's bits taken
    /// apart once for both rows. The same arithmetic as `screen_z` step by
    /// step (test `prepared_is_screen_z`).
    #[derive(Clone, Copy, Debug)]
    pub struct Prepared {
        z: PreparedRow,
        w: PreparedRow,
        scale: f32,
        center: f32,
    }

    /// A clip row's columns as `product` takes them apart: per model
    /// coordinate (fraction bits, exponent, sign bit) with exponent 0 for
    /// "no term", and the translation's term (`product(1.0, column[3])`).
    #[derive(Clone, Copy, Debug)]
    struct PreparedRow {
        factors: [(i32, i32, i32); 3],
        translation: (i32, i32),
    }

    impl PreparedRow {
        fn new(column: [f32; 4]) -> Self {
            let factor = |value: f32| {
                let b = bits(value);
                ((b >> 8) & 32767, (b >> 23) & 255, b & i32::MIN)
            };
            PreparedRow { factors: [factor(column[0]), factor(column[1]), factor(column[2])], translation: product(1.0, column[3]) }
        }

        /// `clip(model, column)` from the model's parts (`model_parts`).
        fn clip(&self, parts: &[(i32, i32, i32); 3]) -> f32 {
            let term = |k: usize| {
                let (fa, ea, sa) = parts[k];
                let (fb, eb, sb) = self.factors[k];
                if ea == 0 || eb == 0 {
                    return NONE;
                }
                let m = 32768 + fa + fb + ((fa * fb) >> 15);
                (if (sa ^ sb) != 0 { -m } else { m }, ea + eb - 269)
            };
            row_sum([term(0), term(1), term(2), self.translation])
        }
    }

    impl Prepared {
        pub fn new(column_z: [f32; 4], column_w: [f32; 4], scale: f32, center: f32) -> Self {
            Prepared { z: PreparedRow::new(column_z), w: PreparedRow::new(column_w), scale, center }
        }

        /// `screen_z(model, column_z, column_w, scale, center)`.
        #[inline]
        pub fn screen_z(&self, model: [f32; 3]) -> Option<f32> {
            // Each coordinate truncated to a float24, taken apart as `product` does.
            let parts = model.map(|value| {
                let b = bits(truncate24(value));
                ((b >> 8) & 32767, (b >> 23) & 255, b & i32::MIN)
            });
            depth_of(truncate24(self.z.clip(&parts)), truncate24(self.w.clip(&parts)), self.scale, self.center).0
        }
    }

    /// `super::screen_z` in integer steps; `None` where it gives none.
    pub fn screen_z(model: [f32; 3], column_z: [f32; 4], column_w: [f32; 4], scale: f32, center: f32) -> Option<f32> {
        screen_z_steps(model, column_z, column_w, scale, center).0
    }

    /// `screen_z` and its intermediates (for device tests of the programs):
    /// clip z bits, clip w bits, q, scaled bits, sum bits.
    pub fn screen_z_steps(model: [f32; 3], column_z: [f32; 4], column_w: [f32; 4], scale: f32, center: f32) -> (Option<f32>, [i32; 5]) {
        let z = truncate24(clip(model, column_z));
        let w = truncate24(clip(model, column_w));
        depth_of(z, w, scale, center)
    }

    /// The screen depth from clip z and w (float24s): `screen_z_steps`
    /// from the clip rows on.
    fn depth_of(z: f32, w: f32, scale: f32, center: f32) -> (Option<f32>, [i32; 5]) {
        let mut steps = [0i32; 5];
        steps[0] = bits(z);
        steps[1] = bits(w);
        let ew = (bits(w) >> 23) & 255;
        if ew == 0 || ew >= 253 {
            return (None, steps);
        }
        // The reciprocal: q x 2^(-16 - e).
        let i = (bits(w) >> 8) & 32767;
        let (start, slope) = RECIP[(i >> 8) as usize];
        let q = (64 * start + 63 + slope * (i & 255)) >> 7;
        steps[2] = q;
        let negative = (bits(z) ^ bits(w)) < 0;
        let ez = (bits(z) >> 23) & 255;
        let es = (bits(scale) >> 23) & 255;
        let scaled = if ez == 0 || es == 0 {
            0.0
        } else {
            // ndc = z x reciprocal, truncated; then x scale, truncated.
            let (mz, wz) = mantissa(z);
            let (n, wn) = product16(mz, q);
            let ndc_weight = wz + (-16 - (ew - 127)) + wn;
            let (ms, ws) = mantissa(scale);
            let (p, wp) = product16(n, ms);
            let weight = ndc_weight + ws + wp;
            let half = weight / 2;
            let value = p as f32 * pow2(half) * pow2(weight - half);
            if negative != (bits(scale) < 0) {
                -value
            } else {
                value
            }
        };
        let value = add(scaled, center);
        steps[3] = bits(scaled);
        steps[4] = bits(value);
        (Some(super::floor(value).clamp(0.0, 65535.0)), steps)
    }
}

/// The GE's screen depth from float32 steps: plain adds and multiplies
/// rounded to nearest (ties to even, IEEE 754), a few bit masks, no
/// mantissa or exponent bookkeeping and no loops. Same results as
/// `integer::screen_z` (tests `float_steps_are_the_integer_way`,
/// `a_float_row_is_the_ges_row`) for inputs that are zero or normal floats
/// (no denormals: the integer way takes them as zero, here they would
/// stay tiny numbers) and wherever no product leaves the float range.
/// Written as the vertex program does it (nativeres_raw_v.cg GE_DEPTH):
/// no special cases, most steps four values wide.
///
/// The tools, from numerical analysis (error-free transformations: Dekker,
/// Veltkamp, Rump, Ogita, Oishi):
/// - A float24 has 16 significant bits. Split one factor into its top 8
///   bits and the rest: both partial products have at most 24 bits, so
///   float32 forms them exactly.
/// - `(x + c) - c` rounds x to the spacing of floats near c (a power of
///   two we choose through c); `x - rounded` is exact and tells which way
///   it went, so one step back turns "nearest" into "toward zero" (`cut`).
/// - Cutting each term at its own bit weight and then at the row's is the
///   same as cutting it once at the row's (both toward zero), so a row
///   needs one grid: the largest term's.
/// - A sum's rounding error is exact too (`low - (sum - high)`), which
///   says whether the nearest float lies beyond the true value.
pub mod float_steps {
    use super::RECIP;

    /// `f` with the low 8 mantissa bits cleared.
    fn truncate24(f: f32) -> f32 {
        f32::from_bits(f.to_bits() & 0xFFFF_FF00)
    }

    /// A float's sign and power of two: its bits without the mantissa.
    /// Zero for zero and denormals, which give the GE no term.
    fn unit(f: f32) -> f32 {
        f32::from_bits(f.to_bits() & 0xFF80_0000)
    }

    /// The top 8 of a float24's 16 significant bits, and the rest (exact).
    fn halves(f: f32) -> (f32, f32) {
        let high = f32::from_bits(f.to_bits() & 0xFFFF_0000);
        (high, f - high)
    }

    fn sign_of(f: f32) -> f32 {
        if f < 0.0 {
            -1.0
        } else {
            1.0
        }
    }

    /// `x` cut toward zero to a multiple of `step`'s size. `c` is
    /// 3 x 2^22 steps (floats of its size are one step apart, and x + c
    /// stays in that range for |x| below 2^22 steps); `c`, `step` and
    /// `sign` (+-1) carry x's sign.
    #[inline]
    fn cut(x: f32, c: f32, step: f32, sign: f32) -> f32 {
        let rounded = (x + c) - c;
        // Exact: at most half a step, on x's own grid.
        let error = x - rounded;
        if error * sign < 0.0 {
            rounded - step
        } else {
            rounded
        }
    }

    /// One clip row's column, per coordinate: the entry's two halves and
    /// its unit (a vertex program works these out once per draw).
    #[derive(Clone, Copy, Debug)]
    struct Row {
        high: [f32; 4],
        low: [f32; 4],
        unit: [f32; 4],
    }

    impl Row {
        fn new(column: [f32; 4]) -> Row {
            let mut row = Row { high: [0.0; 4], low: [0.0; 4], unit: [0.0; 4] };
            for (k, &entry) in column.iter().enumerate() {
                (row.high[k], row.low[k]) = halves(entry);
                row.unit[k] = unit(entry);
            }
            row
        }

        /// The GE's clip coordinate (`integer`'s `clip`): `v` = the model
        /// position as float24s and 1, `v_unit` their units.
        fn clip(&self, v: [f32; 4], v_unit: [f32; 4]) -> f32 {
            let mut terms = [0.0f32; 4];
            let mut weights = [0.0f32; 4];
            let mut top = 0.0f32;
            for k in 0..4 {
                // sign x 2^(both exponents): the term lies in [1, 4) of it.
                let weight = v_unit[k] * self.unit[k];
                // The product in two exact parts; the small one cut to the
                // large one's grid (2^-22 of the weight), so their sum is exact.
                let low = cut(v[k] * self.low[k], 3.0 * weight, weight * (1.0 / 4_194_304.0), sign_of(weight));
                terms[k] = v[k] * self.high[k] + low;
                weights[k] = weight;
                top = top.max(weight.abs());
            }
            // Every term cut at the largest term's 15th fraction bit, summed exactly.
            let grid = top * (1.0 / 32_768.0);
            let mut sum = 0.0f32;
            for k in 0..4 {
                let sign = sign_of(weights[k]);
                sum += cut(terms[k], sign * grid * 12_582_912.0, sign * grid, sign);
            }
            truncate24(sum)
        }
    }

    /// `a x b` cut to 16 significant bits toward zero, for float24s a and
    /// b = `b_high` + `b_low` (`halves`), none zero (`ProductToFloat24`).
    fn product24(a: f32, b_high: f32, b_low: f32) -> f32 {
        let (high, low) = (a * b_high, a * b_low);
        let sum = high + low;
        // Exact (|high| >= |low|): what the sum's rounding left out.
        let error = low - (sum - high);
        // Opposite signs: rounded away from zero, the true product lies
        // before `sum`. One float step back (a step of the sum's own size:
        // at a power of two that is two floats, still inside the 16-bit cell
        // before it) gives the right top 16 bits. A product so small that
        // `error * sum` underflows would miss the step: far below any depth.
        let back = if error * sum < 0.0 { unit(sum) * (1.0 / 8_388_608.0) } else { 0.0 };
        truncate24(sum - back)
    }

    /// The GE's adder (`GEAdd`) for float24s: both terms cut at the larger
    /// one's 15th fraction bit, then added (exact). A zero term leaves the
    /// other as it is.
    fn add(a: f32, b: f32) -> f32 {
        let grid = unit(a).abs().max(unit(b).abs()) * (1.0 / 32_768.0);
        let part = |x: f32| {
            let sign = sign_of(x);
            cut(x, sign * grid * 12_582_912.0, sign * grid, sign)
        };
        part(a) + part(b)
    }

    /// `integer::Prepared` in float steps: what the columns, the scale and
    /// the centre give, worked out once per transform.
    #[derive(Clone, Copy, Debug)]
    pub struct Prepared {
        z: Row,
        w: Row,
        scale_high: f32,
        scale_low: f32,
        scale_is_zero: bool,
        center: f32,
    }

    impl Prepared {
        pub fn new(column_z: [f32; 4], column_w: [f32; 4], scale: f32, center: f32) -> Self {
            let (scale_high, scale_low) = halves(scale);
            Prepared { z: Row::new(column_z), w: Row::new(column_w), scale_high, scale_low, scale_is_zero: unit(scale) == 0.0, center }
        }

        /// `integer::screen_z(model, column_z, column_w, scale, center)`.
        pub fn screen_z(&self, model: [f32; 3]) -> Option<f32> {
            let v = [truncate24(model[0]), truncate24(model[1]), truncate24(model[2]), 1.0];
            let v_unit = v.map(unit);
            self.depth_of(self.z.clip(v, v_unit), self.w.clip(v, v_unit))
        }

        /// The screen depth from clip z and w (float24s).
        fn depth_of(&self, z: f32, w: f32) -> Option<f32> {
            let w_bits = w.to_bits();
            let exponent = (w_bits >> 23) & 0xFF;
            if exponent == 0 || exponent >= 253 {
                return None;
            }
            // sign x 2^-e of w: its exponent mirrored.
            let inverse_unit = f32::from_bits((w_bits & 0x8000_0000) | (0x7F00_0000 - (w_bits & 0x7F80_0000)));
            // The reciprocal's table step, in whole numbers below 2^24:
            // i = w's 15 fraction bits, q = (64 start + 63 + slope (i & 255)) >> 7.
            let i = (w * inverse_unit - 1.0) * 32_768.0;
            let segment = super::floor(i * (1.0 / 256.0));
            let (start, slope) = RECIP[segment as usize];
            let q = super::floor((64.0 * start as f32 + 63.0 + slope as f32 * (i - 256.0 * segment)) * (1.0 / 128.0));
            // q x 2^(-16 - e), with w's sign.
            let reciprocal = q * (inverse_unit * (1.0 / 65_536.0));
            let scaled = if unit(z) == 0.0 || self.scale_is_zero {
                0.0
            } else {
                // ndc = z x reciprocal, cut; then x scale, cut.
                let (reciprocal_high, reciprocal_low) = halves(reciprocal);
                product24(product24(z, reciprocal_high, reciprocal_low), self.scale_high, self.scale_low)
            };
            Some(super::floor(add(scaled, self.center)).clamp(0.0, 65535.0))
        }
    }

    /// `integer::screen_z` in float steps; `None` where it gives none.
    pub fn screen_z(model: [f32; 3], column_z: [f32; 4], column_w: [f32; 4], scale: f32, center: f32) -> Option<f32> {
        Prepared::new(column_z, column_w, scale, center).screen_z(model)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn generator(seed: u32) -> impl FnMut() -> u32 {
            let mut state = seed;
            move || {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state
            }
        }

        /// Zero (either sign) or a float24 within `range` powers of two of 1;
        /// now and then a mantissa of all zeros, all ones or a clear low
        /// byte. No denormals: the float steps take none (see the module).
        fn float24(next: &mut impl FnMut() -> u32, range: u32) -> f32 {
            match next() % 16 {
                0 => 0.0,
                1 => -0.0,
                kind => {
                    let exponent = 127 + (next() % (2 * range + 1)) as i32 - range as i32;
                    let mantissa = match kind {
                        2 => 0,
                        3 => 0x007F_FF00,
                        4 => next() & 0x007F_0000,
                        _ => next() & 0x007F_FF00,
                    };
                    f32::from_bits((next() & 0x8000_0000) | ((exponent as u32) << 23) | mantissa)
                }
            }
        }

        /// A clip row from float steps is the GE's row, bit for bit: random
        /// float24 columns and positions up to 30 powers of two from 1.
        #[test]
        fn a_float_row_is_the_ges_row() {
            let mut next = generator(0x1357_9BDF);
            for range in [3, 8, 20, 30] {
                for round in 0..400_000 {
                    let column = [float24(&mut next, range), float24(&mut next, range), float24(&mut next, range), float24(&mut next, range)];
                    // Positions with all 24 bits: the row truncates them itself.
                    let model = [0, 1, 2].map(|_| f32::from_bits(float24(&mut next, range).to_bits() | (next() & 0xFF)));
                    let mut matrix = [0.0f32; 16];
                    for k in 0..4 {
                        matrix[4 * k + 2] = column[k];
                    }
                    let expected = crate::ge_math::clip_component(model, &matrix, 2);
                    let v = [truncate24(model[0]), truncate24(model[1]), truncate24(model[2]), 1.0];
                    let got = Row::new(column).clip(v, v.map(unit));
                    assert!(got == expected, "range {range} round {round}: {model:?} {column:?}: {got} ({:08x}), the GE's {expected} ({:08x})", got.to_bits(), expected.to_bits());
                }
            }
        }

        /// The whole depth from float steps is `integer::screen_z`: random
        /// columns, positions, scales and centres, with zeros and denormals.
        #[test]
        fn float_steps_are_the_integer_way() {
            let mut next = generator(0x2468_ACE1);
            let mut with_depth = 0;
            for round in 0..300_000 {
                let range = [4, 10, 20][round % 3];
                let column_z = [float24(&mut next, range), float24(&mut next, range), float24(&mut next, range), float24(&mut next, range)];
                let column_w = [float24(&mut next, range), float24(&mut next, range), float24(&mut next, range), float24(&mut next, range)];
                let scale = float24(&mut next, 16);
                let center = truncate24(f32::from_bits(next() % 0x4780_0000));
                let prepared = Prepared::new(column_z, column_w, scale, center);
                for _ in 0..4 {
                    let model = [0, 1, 2].map(|_| f32::from_bits(float24(&mut next, range).to_bits() | (next() & 0xFF)));
                    let expected = crate::ge_math::integer::screen_z(model, column_z, column_w, scale, center);
                    let got = prepared.screen_z(model);
                    assert!(got == expected, "round {round}: {model:?} z {column_z:?} w {column_w:?} scale {scale} center {center}: {got:?}, the integer way {expected:?}");
                    with_depth += expected.is_some() as u32;
                }
            }
            assert!(with_depth > 600_000, "{with_depth}");
        }

        /// God of War's title camera, as `the_integer_way_is_the_ges_way`.
        #[test]
        fn float_steps_are_the_ges_way_for_a_game_camera() {
            let view = [[-0.9155426, 0.0, 0.40221405, 0.0], [0.0, 1.0, 0.0, 0.0], [-0.40221405, 0.0, -0.9155426, 0.0]];
            let projection = [[3.569519, 0.0, 0.0, 0.0], [0.0, 6.2991943, 0.0, 0.0], [0.0, 0.0, -1.0039978, -0.40079498], [0.0, 0.0, -1.0, 0.0]];
            let float24 = |value: f32| f32::from_bits((value.to_bits() + 0x80) & 0xFFFF_FF00);
            let (scale, center) = (float24(32767.5), float24(32767.5));
            let mut seed = 0x1234_5678u32;
            let mut random = move |range: f32| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0 * range
            };
            for set in 0..256 {
                let s = 1.0 + random(0.5);
                let world = [[s, random(0.2), 0.0, random(20.0)], [0.0, s, random(0.2), random(10.0)], [random(0.2), 0.0, s, 40.0 + random(60.0) + 5.0 * set as f32]];
                let matrix = crate::ge_math::combined(&world, &view, &projection);
                let column = |c: usize| [matrix[c], matrix[4 + c], matrix[8 + c], matrix[12 + c]];
                let prepared = Prepared::new(column(2), column(3), scale, center);
                for _ in 0..4000 {
                    let model = [random(60.0), random(60.0), random(60.0)];
                    let exact = crate::ge_math::screen_z(model, &world, &view, &projection, scale, center);
                    assert_eq!(prepared.screen_z(model), exact, "model {model:?} set {set}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bit for bit, over matrices with full mantissas, zeros and terms far apart.
    #[test]
    fn the_depth_columns_are_the_combined_matrixs() {
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for round in 0..20_000 {
            let range = [2, 8, 20][round % 3];
            let mut value = |_| match next() % 5 {
                0 => 0.0,
                1 => [1.0, -1.0][(next() & 1) as usize],
                _ => f32::from_bits((next() & 0x807F_FFFF) | (127 - range + next() % (2 * range)) << 23),
            };
            let mut row = |_| [0, 1, 2, 3].map(&mut value);
            let (world, view, projection) = ([0, 1, 2].map(&mut row), [0, 1, 2].map(&mut row), [0, 1, 2, 3].map(&mut row));
            let whole = combined(&world, &view, &projection);
            let depth = combined_depth(&world, &view, &projection);
            for k in 0..4 {
                assert_eq!([depth[0][k].to_bits(), depth[1][k].to_bits()], [whole[4 * k + 2].to_bits(), whole[4 * k + 3].to_bits()], "round {round}, row {k}");
            }
        }
    }

    #[test]
    fn the_reciprocal_of_powers_of_two_is_exact() {
        assert_eq!(recip(1.0), 1.0);
        assert_eq!(recip(4.0), 0.25);
        assert_eq!(recip(-2.0), -0.5);
    }

    /// Phantasy Star Portable's character creator: the bottom bar's dark
    /// border strip (texels 44, 45 opaque of a 1.52 texels per pixel column,
    /// v 44 .. 76 over y 239.99947 .. 260.99936, viewport centre (240, 136)).
    /// The GE has its top at 239.9375 and its left at 0.0625, not at 240 and
    /// 0: at the centre of PSP row 241 it samples t = 44 + 1.5625 x 32 / 21 =
    /// 46.381 texels, 1/16 texel cut: 45 + 14/16, so 2/16 of the opaque
    /// texel 45; Sony's picture 123 = 132 - 2/16 x (132 - 62). From 240 it
    /// would be 46.286, 45 + 12/16: 4/16 of it, 115 (the replay without
    /// `--ge-positions`).
    #[test]
    fn the_ge_puts_transformed_positions_on_sixteenths_toward_the_viewport_centre() {
        assert_eq!(screen_position(239.99947, 136.0), 239.9375);
        assert_eq!(screen_position(260.99936, 136.0), 260.9375);
        assert_eq!(screen_position(0.0027770996, 240.0), 0.0625);
        assert_eq!(screen_position(479.99677, 240.0), 479.9375);
        // Above the centre up, below it down; on a sixteenth unchanged.
        assert_eq!(screen_position(11.981895, 136.0), 12.0);
        assert_eq!(screen_position(215.97878, 136.0), 215.9375);
        assert_eq!(screen_position(100.25, 136.0), 100.25);
        // Through mode floors.
        assert_eq!(screen_subpixel(11.981895, None), 191);
        let t = |top: f32| 44.0 + (241.5 - top) * 32.0 / 21.0;
        let cut = |t: f32| floor(t * 16.0) as i32 - 8;
        assert_eq!(cut(t(screen_position(239.99947, 136.0))) & 15, 14);
        assert_eq!(cut(t(240.0)) & 15, 12);
    }

    /// The Vita fills a sample on an edge by the top-left rule. Need for
    /// Speed's billboard: its lower edge at 126.25 runs through the top
    /// sample of PSP row 126 (top-left: a bottom edge leaves it out, as the
    /// GE, whose centre 126.5 lies below it): stays. A HUD bar ending at
    /// 208.75 runs through row 208's lower sample, which the GE covers
    /// (208.5 lies above it) and top-left would leave out: the corner moves
    /// to 208.78125, below the sample. Off the lines nothing moves.
    #[test]
    fn corners_on_a_sample_line_past_the_centre_move_off_it() {
        assert_eq!(sample_line(126.25), 126.25);
        assert_eq!(sample_line(208.75), 208.78125);
        assert_eq!(sample_line(-0.25), -0.21875);
        assert_eq!(sample_line(100.5), 100.5);
        assert_eq!(sample_line(100.0), 100.0);
        assert_eq!(sample_line(100.8125), 100.8125);
        // On the grid first (left of the centre x up, below it y down), then off the line.
        assert_eq!(corner_position(239.99947, 208.79, Some((240.0, 136.0)), (true, true)), (240.0, 208.78125));
        assert_eq!(corner_position(239.99947, 208.79, Some((240.0, 136.0)), (true, false)), (240.0, 208.75));
        // Through mode: off the line only.
        assert_eq!(corner_position(239.99947, 208.75, None, (true, true)), (239.99947, 208.78125));
        assert_eq!(corner_position(239.99947, 208.79, Some((240.0, 136.0)), (false, false)), (239.99947, 208.79));
    }

    /// ppsspp-ref Sampler.cpp `TexelFixed`: x 16, truncated toward zero.
    /// The bottom bar's row 241 above: t 46.381 is 742 sixteenths (45 +
    /// 14/16 after the bilinear filter's half texel). Toward zero, not down:
    /// a sample a hair left of texel 0 takes texel 0 (floor: -1).
    #[test]
    fn the_ge_cuts_texture_coordinates_to_sixteenths_toward_zero() {
        assert_eq!(texel_fixed(46.381), 742);
        assert_eq!(texel_fixed(46.381) - 8, 45 * 16 + 14);
        assert_eq!(texel_cut(5.99), 5.9375);
        assert_eq!(texel_cut(5.9375), 5.9375);
        assert_eq!(texel_fixed(-0.03), 0);
        assert_eq!(texel_fixed(-1.03), -16);
        assert_eq!(nearest_texel(-0.03), 0);
        assert_eq!(texel_fixed(f32::NAN), i32::MIN);
    }

    /// Kenka Bancho's move list: a glyph at one texel per pixel from the
    /// GE's x 19.5, u from texel 35. At PSP centre 20.5 our float plane
    /// gives u = 36.0 (or a float step either side); the GE's floored planes
    /// a hair below: texel 35, as Sony's picture shows (the replay without
    /// the tie: the glyphs one texel off, move list text 1.88 -> 8.21).
    #[test]
    fn a_nearest_sample_on_a_texel_edge_takes_the_texel_before() {
        assert_eq!(nearest_texel(36.0), 35);
        assert_eq!(nearest_texel(36.0 + 1.0 / 16384.0), 35);
        assert_eq!(nearest_texel(35.999996), 35);
        assert_eq!(nearest_texel(36.001), 36);
        assert_eq!(nearest_texel(35.5), 35);
    }

    /// Need for Speed's billboard: its lower edge at the GE's y 126.25 runs
    /// through 2x row 252's samples (y 126.25); PSP row 126's centre (126.5)
    /// lies a quarter pixel outside it: the sample is outside too. A bar
    /// ending at 208.75: 2x row 417's samples on it, PSP row 208's centre a
    /// quarter inside: inside. An edge through the centre itself: the GE's
    /// top-left rule.
    #[test]
    fn a_2x_sample_on_an_edge_takes_its_psp_centres_side() {
        // Edge functions of a horizontal edge at y = e, inside above it.
        let at = |e: f32, y: f32| e - y;
        assert!(!sample_on_edge_inside(at(126.25, 126.5), true));
        assert!(!sample_on_edge_inside(at(126.25, 126.5), false));
        assert!(sample_on_edge_inside(at(208.75, 208.5), false));
        assert!(sample_on_edge_inside(0.0, true));
        assert!(!sample_on_edge_inside(0.0, false));
    }

    /// Final Fantasy's world map (airship scene): 32-texel tiles, nearest
    /// filter, 22.2 pixels wide near the horizon (1.44 texels per pixel:
    /// minified, 2x keeps its detail) and 40 at the bottom (0.8: the PSP
    /// shows its texel edges on whole pixels). Need for Speed's billboard
    /// behind the street lamp, bilinear: 0.99 texels on 276 pixels, the
    /// GE's sixteenths 4.4 pixels apart. Per axis: a tile 0.8 wide but 2.3
    /// tall (rows squeezed by the tilt) takes the centre's x only.
    #[test]
    fn magnified_texels_are_sampled_at_the_psp_pixel_centre() {
        assert_eq!(psp_centre_axes([1.44, 0.0], [0.0, 2.3], false), [false, false]);
        assert_eq!(psp_centre_axes([0.8, 0.0], [0.0, 0.8], false), [true, true]);
        assert_eq!(psp_centre_axes([0.8, 0.0], [0.0, 2.3], false), [true, false]);
        assert_eq!(psp_centre_axes([-0.8, 0.3], [0.1, -1.0], false), [true, true]);
        assert_eq!(psp_centre_axes([0.0036, 0.0], [0.0, 0.002], true), [true, true]);
        assert_eq!(psp_centre_axes([0.5, 0.0], [0.0, 0.5], true), [false, false]);
    }

    #[test]
    fn the_adder_drops_the_smaller_terms_low_bits() {
        // 2048 + 1/256: below the larger term's 16 significant bits.
        assert_eq!(add(2048.0, 1.0 / 256.0), 2048.0);
        assert_eq!(add(2048.0, 1.0), 2049.0);
    }

    #[test]
    fn an_identity_transform_keeps_the_depth() {
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let projection = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        // z 0.5, w 1: 32768 + 32767 x 0.5 = 49151.5 -> 49151.
        assert_eq!(screen_z([0.0, 0.0, 0.5], &identity, &identity, &projection, 32767.0, 32768.0), Some(49151.0));
    }

    #[test]
    fn the_integer_way_is_the_ges_way() {
        // God of War's title camera (trace prim 198), worlds moved around
        // and random model positions.
        let view = [[-0.9155426, 0.0, 0.40221405, 0.0], [0.0, 1.0, 0.0, 0.0], [-0.40221405, 0.0, -0.9155426, 0.0]];
        let projection = [[3.569519, 0.0, 0.0, 0.0], [0.0, 6.2991943, 0.0, 0.0], [0.0, 0.0, -1.0039978, -0.40079498], [0.0, 0.0, -1.0, 0.0]];
        let float24 = |value: f32| f32::from_bits((value.to_bits() + 0x80) & 0xFFFF_FF00);
        let (scale, center) = (float24(32767.5), float24(32767.5));
        let mut seed = 0x1234_5678u32;
        let mut random = move |range: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0 * range
        };
        let (mut tested, mut none) = (0u32, 0u32);
        for set in 0..64 {
            let s = 1.0 + random(0.5);
            let world = [[s, random(0.2), 0.0, random(20.0)], [0.0, s, random(0.2), random(10.0)], [random(0.2), 0.0, s, 40.0 + random(60.0) + set as f32]];
            let matrix = combined(&world, &view, &projection);
            let column = |c: usize| [matrix[c], matrix[4 + c], matrix[8 + c], matrix[12 + c]];
            for _ in 0..2000 {
                let model = [random(60.0), random(60.0), random(60.0)];
                let exact = screen_z(model, &world, &view, &projection, scale, center);
                let integer = integer::screen_z(model, column(2), column(3), scale, center);
                assert_eq!(exact, integer, "model {model:?} set {set}");
                tested += 1;
                none += exact.is_none() as u32;
            }
        }
        assert!(none < tested / 10, "{none} of {tested} without a depth");
    }
}
