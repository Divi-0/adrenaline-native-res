//! GE lines and points: which pixels the GE lights, in runs of pixels on one
//! row (x-major lines) or column (y-major lines), so the recorder can draw
//! each run as one quad covering exactly those pixels (at 2x: two by two
//! pixels each).
//!
//! The GE's rule is the diamond exit (ppsspp-ref GPU/Software/Rasterizer.cpp
//! `LinePixels`, `InLineDiamond`, `LineCrossesDiamond`, from hardware probes):
//! a pixel is lit when the line passes through the inside of its diamond
//! |x - cx| + |y - cy| < 1/2 around the pixel's centre and doesn't end inside
//! it, so a strip's shared end is lit once. Points exactly on a diamond's edge
//! count on the top corner and the edges either side of it for x-major lines,
//! the left corner for y-major ones. Positions are the GE's screen
//! coordinates in 1/16 pixels (`subpixel`: floored, as the GE converts the
//! viewport's float output). A point lights the pixel it is in
//! (Rasterizer.cpp `DrawPoint`).

use core::sync::atomic::{AtomicBool, Ordering};

/// Lines and points drawn (debug `lines 1`, the default); off: left out as
/// before 2026-12-05 (counted in `skipped_point_line_draws`).
pub static LINES: AtomicBool = AtomicBool::new(true);

pub fn enabled() -> bool {
    LINES.load(Ordering::Relaxed)
}

/// 3D lines and points with a vertex off the GE's screen range left out, as
/// the GE does (`Transform::in_screen_range`; debug `linerange 1`, the
/// default; replay `--no-line-range`); off: drawn as far as the scissor
/// shows them, as before 2026-12-07.
pub static SCREEN_RANGE: AtomicBool = AtomicBool::new(true);

/// 1/16 pixel units per pixel (the GE's screen coordinates).
const SUB: i64 = 16;
/// Pixels from the origin that `subpixel` keeps a position within.
const LIMIT: f32 = (1 << 20) as f32;

/// A screen coordinate in pixels as the GE's 1/16 pixel units: floored
/// (PPSSPP TransformUnit.cpp ClipToScreen: `floorf(x * 16.0f)`).
pub fn subpixel(pixels: f32) -> i64 {
    // Far beyond any screen (a through-mode float can be anything): kept
    // where the line arithmetic's products stay inside i64.
    let scaled = pixels.clamp(-LIMIT, LIMIT) * SUB as f32;
    let truncated = scaled as i64;
    if (truncated as f32) > scaled { truncated - 1 } else { truncated }
}

/// The pixel a point lights (its 1/16 position floored to a pixel).
pub fn point_pixel(x: i64, y: i64) -> (i32, i32) {
    (x.div_euclid(SUB) as i32, y.div_euclid(SUB) as i32)
}

/// Pixels in a row (x-major line) or a column (y-major) that a line lights
/// one after the other: `minor` the row (column), the pixels from `first` to
/// `last` along the major axis (either order), and where their centres fall
/// along the line, `t_first` and `t_last` (0 at the start, 1 at the end;
/// clamped, as PPSSPP's `LinePixel::t`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub x_major: bool,
    pub minor: i32,
    pub first: i32,
    pub last: i32,
    pub t_first: f32,
    pub t_last: f32,
}

impl Run {
    /// The run's pixels as a rectangle in pixels: (left, top, right, bottom),
    /// right and bottom exclusive.
    pub fn rect(&self) -> (i32, i32, i32, i32) {
        let (low, high) = (self.first.min(self.last), self.first.max(self.last));
        if self.x_major {
            (low, self.minor, high + 1, self.minor + 1)
        } else {
            (self.minor, low, self.minor + 1, high + 1)
        }
    }

    /// Where along the line (0..1, not clamped) the run's rectangle edge at
    /// major coordinate `edge` (in pixels) falls, for a line from `a0` to `a1`
    /// along the major axis (1/16 pixels).
    pub fn t_at(edge: i32, a0: i64, a1: i64) -> f32 {
        if a0 == a1 {
            return 0.0;
        }
        ((edge as i64 * SUB - a0) as f32) / ((a1 - a0) as f32)
    }
}

/// `InLineDiamond`'s edge rule (gpu/probe exp149).
fn diamond_edge_inside(dx: i64, dy: i64, y_major: bool) -> bool {
    let (_, dy) = if y_major { (dy, dx) } else { (dx, dy) };
    dy < 0
}

/// Whether (x, y) is inside the diamond around (cx, cy).
fn in_diamond(cx: i64, cy: i64, x: i64, y: i64, y_major: bool) -> bool {
    let (dx, dy) = (x - cx, y - cy);
    let d = dx.abs() + dy.abs();
    if d != SUB / 2 {
        return d < SUB / 2;
    }
    diamond_edge_inside(dx, dy, y_major)
}

/// Whether the line reaches the diamond's inside, or touches its edge where
/// `in_diamond` counts it (`LineCrossesDiamond`).
fn crosses_diamond(cx: i64, cy: i64, (x0, y0, x1, y1): (i64, i64, i64, i64), y_major: bool) -> bool {
    let (mut lo_n, mut lo_d, mut hi_n, mut hi_d) = (0i64, 1i64, 1i64, 1i64);
    for (sx, sy) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let a = sx * (x1 - x0) + sy * (y1 - y0);
        let b = SUB / 2 - (sx * (x0 - cx) + sy * (y0 - cy));
        if a == 0 {
            if b < 0 {
                return false;
            }
        } else if a > 0 {
            if b * hi_d < hi_n * a {
                hi_n = b;
                hi_d = a;
            }
        } else if (-b) * lo_d > lo_n * (-a) {
            lo_n = -b;
            lo_d = -a;
        }
    }
    if lo_n * hi_d > hi_n * lo_d {
        return false;
    }
    let tn = lo_n * hi_d + hi_n * lo_d;
    let td = 2 * lo_d * hi_d;
    let dx = (x0 - cx) * td + (x1 - x0) * tn;
    let dy = (y0 - cy) * td + (y1 - y0) * tn;
    if dx.abs() + dy.abs() < (SUB / 2) * td {
        return true;
    }
    diamond_edge_inside(dx, dy, y_major)
}

/// A line's steps along its major axis inside a scissor (`line_pixels`).
struct Steps {
    ends: (i64, i64, i64, i64),
    x_major: bool,
    /// The line from `a0` to `a1` along the major, `b0` to `b1` along the
    /// minor axis (1/16 pixels).
    a0: i64,
    a1: i64,
    b0: i64,
    b1: i64,
    /// The scissor along the minor axis (pixels, inclusive).
    minor: (i64, i64),
    /// The first and last step (columns of an x-major line), `dir` apart.
    first: i64,
    last: i64,
    dir: i64,
}

impl Steps {
    /// None if the line lights nothing inside `scissor`.
    fn new(x0: i64, y0: i64, x1: i64, y1: i64, scissor: (i32, i32, i32, i32)) -> Option<Steps> {
        if x0 == x1 && y0 == y1 {
            return None;
        }
        let x_major = (x1 - x0).abs() > (y1 - y0).abs();
        let (a0, a1, b0, b1) = if x_major { (x0, x1, y0, y1) } else { (y0, y1, x0, x1) };
        let (major_lo, major_hi, minor_lo, minor_hi) =
            if x_major { (scissor.0, scissor.2, scissor.1, scissor.3) } else { (scissor.1, scissor.3, scissor.0, scissor.2) };
        let dir: i64 = if a1 >= a0 { 1 } else { -1 };
        // PPSSPP divides with C's truncation here.
        let (first, last) = (a0 / SUB - dir, a1 / SUB + dir);
        // The steps inside the scissor's major range, in the line's direction.
        let (lo, hi) = (i64::from(major_lo), i64::from(major_hi));
        let (first, last) = if dir > 0 { (first.max(lo), last.min(hi)) } else { (first.min(hi), last.max(lo)) };
        if (last - first) * dir < 0 {
            return None;
        }
        Some(Steps { ends: (x0, y0, x1, y1), x_major, a0, a1, b0, b1, minor: (i64::from(minor_lo), i64::from(minor_hi)), first, last, dir })
    }

    /// Where step `c`'s centre falls along the line.
    fn t(&self, c: i64) -> f32 {
        ((c * SUB + SUB / 2 - self.a0) as f32 / (self.a1 - self.a0) as f32).clamp(0.0, 1.0)
    }

    /// The pixels lit at step `c`, in order.
    fn at(&self, c: i64, pixel: &mut dyn FnMut(i32, i32, f32)) {
        let Steps { ends: (x0, y0, x1, y1), x_major, a0, a1, b0, b1, .. } = *self;
        let bdir: i64 = if b1 >= b0 { 1 } else { -1 };
        let ac = c * SUB + SUB / 2;
        // The minor coordinate at this column's centre, floored to a pixel.
        let num = b0 * (a1 - a0) + (ac - a0) * (b1 - b0);
        let den = a1 - a0;
        let r = floor_div(num, den).div_euclid(SUB);
        for k in -1..=1i64 {
            let rr = r + k * bdir;
            if rr < self.minor.0 || rr > self.minor.1 {
                continue;
            }
            let (px, py) = if x_major { (c, rr) } else { (rr, c) };
            let (cx, cy) = (px * SUB + SUB / 2, py * SUB + SUB / 2);
            if in_diamond(cx, cy, x1, y1, !x_major) {
                continue;
            }
            if in_diamond(cx, cy, x0, y0, !x_major) || crosses_diamond(cx, cy, (x0, y0, x1, y1), !x_major) {
                pixel(px as i32, py as i32, self.t(c));
            }
        }
    }

    /// From step `c`, the last one that lights the same rows as `c` does:
    /// for a level line (horizontal or vertical) all whose diamonds lie
    /// between the line's ends, a whole pixel from either; they see the same
    /// line. `c` itself where that isn't known.
    fn same_until(&self, c: i64) -> i64 {
        let inside = |c: i64| {
            let ac = c * SUB + SUB / 2;
            (ac - self.a0) * self.dir >= SUB && (self.a1 - ac) * self.dir >= SUB
        };
        if self.b0 != self.b1 || !inside(c) {
            return c;
        }
        // The steps before the line's end that are inside: its end's pixel
        // less two is, whatever the end's place in its pixel.
        let end = self.a1.div_euclid(SUB) - 2 * self.dir;
        let end = if self.dir > 0 { end.min(self.last) } else { end.max(self.last) };
        if (end - c) * self.dir > 0 && inside(end) { end } else { c }
    }
}

/// Calls `pixel(x, y, t)` for every pixel the GE lights for a line from
/// (x0, y0) to (x1, y1) (1/16 pixels), in order along the line (PPSSPP
/// `LinePixels`; a diagonal line, |dx| == |dy|, is y-major: gpu/probe exp137),
/// inside `scissor` (left, top, right, bottom in pixels, inclusive): the GE
/// lights no pixel outside it. Each column (row) along the line is decided
/// on its own, so the pixels inside are those of the whole line; the steps
/// are only the scissor's, however far off the line's ends lie.
pub fn line_pixels(x0: i64, y0: i64, x1: i64, y1: i64, scissor: (i32, i32, i32, i32), pixel: &mut dyn FnMut(i32, i32, f32)) {
    let Some(steps) = Steps::new(x0, y0, x1, y1, scissor) else { return };
    let mut c = steps.first;
    while c != steps.last + steps.dir {
        steps.at(c, pixel);
        c += steps.dir;
    }
}

/// Floored division (towards minus infinity).
fn floor_div(num: i64, den: i64) -> i64 {
    let q = num / den;
    if num % den != 0 && ((num < 0) != (den < 0)) { q - 1 } else { q }
}

/// `line_pixels` merged into runs: consecutive pixels on the same row
/// (x-major) or column (y-major) next to each other along the major axis.
///
/// A level line's middle is one step (`Steps::same_until`): Persona 2's
/// dialogs are 76 pairs of screen-wide lines, and deciding each of their
/// ~73,000 pixels (64-bit divisions, which the Vita does in software) took
/// the recorder 105 ms a frame.
pub fn line_runs(x0: i64, y0: i64, x1: i64, y1: i64, scissor: (i32, i32, i32, i32), run: &mut dyn FnMut(Run)) {
    let Some(steps) = Steps::new(x0, y0, x1, y1, scissor) else { return };
    let x_major = steps.x_major;
    let mut current: Option<Run> = None;
    let mut c = steps.first;
    while c != steps.last + steps.dir {
        let mut lit = 0;
        steps.at(c, &mut |px, py, t| {
            lit += 1;
            let (major, minor) = if x_major { (px, py) } else { (py, px) };
            if let Some(open) = current.as_mut() {
                let step = if open.last == open.first { (major - open.last).abs() == 1 } else { major - open.last == (open.last - open.first).signum() };
                if open.minor == minor && step {
                    open.last = major;
                    open.t_last = t;
                    return;
                }
                run(*open);
            }
            current = Some(Run { x_major, minor, first: major, last: major, t_first: t, t_last: t });
        });
        // The steps after it that light the same: nothing, or one pixel more
        // of the open run each. (Two rows at a step would be runs of one.)
        let same = if lit < 2 { steps.same_until(c) } else { c };
        if same != c {
            if let Some(open) = current.as_mut().filter(|_| lit == 1) {
                open.last = same as i32;
                open.t_last = steps.t(same);
            }
            c = same;
        }
        c += steps.dir;
    }
    if let Some(open) = current {
        run(open);
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    /// A scissor wider than any line in these tests.
    const WIDE: (i32, i32, i32, i32) = (-4096, -4096, 8191, 8191);

    fn pixels_in(x0: f32, y0: f32, x1: f32, y1: f32, scissor: (i32, i32, i32, i32)) -> Vec<(i32, i32, u32)> {
        let mut out = Vec::new();
        line_pixels(subpixel(x0), subpixel(y0), subpixel(x1), subpixel(y1), scissor, &mut |x, y, t| out.push((x, y, t.to_bits())));
        out
    }

    fn pixels(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<(i32, i32)> {
        pixels_in(x0, y0, x1, y1, WIDE).into_iter().map(|(x, y, _)| (x, y)).collect()
    }

    fn runs(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<(i32, i32, i32, i32)> {
        let mut out = Vec::new();
        line_runs(subpixel(x0), subpixel(y0), subpixel(x1), subpixel(y1), WIDE, &mut |run| out.push(run.rect()));
        out
    }

    /// The scissor only leaves out the pixels outside it: those inside, and
    /// their positions along the line, are the whole line's.
    #[test]
    fn a_scissor_keeps_exactly_the_lines_pixels_inside_it() {
        let lines = [(3.3, 7.9, 41.2, 19.4), (41.2, 19.4, 3.3, 7.9), (10.5, 2.25, 13.0, 30.7), (13.0, 30.7, 10.5, 2.25), (0.5, 0.5, 20.5, 20.5)];
        let scissors = [(0, 0, 479, 271), (5, 8, 30, 15), (12, 0, 12, 40), (0, 20, 50, 20), (20, 20, 10, 10)];
        for &(x0, y0, x1, y1) in &lines {
            let whole = pixels_in(x0, y0, x1, y1, WIDE);
            for &(l, t, r, b) in &scissors {
                let inside: Vec<_> = whole.iter().copied().filter(|&(x, y, _)| (l..=r).contains(&x) && (t..=b).contains(&y)).collect();
                assert_eq!(pixels_in(x0, y0, x1, y1, (l, t, r, b)), inside, "line {:?} scissor {:?}", (x0, y0, x1, y1), (l, t, r, b));
            }
        }
    }

    /// A line far off the screen (an end just in front of the camera, or a
    /// wild through-mode float) takes only the scissor's steps.
    #[test]
    fn a_line_far_off_takes_only_the_scissors_steps() {
        let mut steps = 0;
        line_pixels(subpixel(240.0), subpixel(136.0), subpixel(9.0e8), subpixel(4.0e8), (0, 0, 479, 271), &mut |x, y, _| {
            assert!((0..=479).contains(&x) && (0..=271).contains(&y));
            steps += 1;
        });
        assert!(steps > 0 && steps <= 3 * 480, "{steps}");
        let mut none = 0;
        line_pixels(subpixel(-1.0e30), subpixel(f32::INFINITY), subpixel(1.0e30), subpixel(f32::NEG_INFINITY), (0, 0, 479, 271), &mut |_, _, _| none += 1);
        assert!(none <= 3 * 272, "{none}");
    }

    #[test]
    fn subpixels_of_far_positions_stay_in_range() {
        assert_eq!(subpixel(f32::INFINITY), (LIMIT as i64) * SUB);
        assert_eq!(subpixel(-1.0e30), -(LIMIT as i64) * SUB);
        assert_eq!(subpixel(f32::NAN), 0);
    }

    #[test]
    fn subpixels_are_floored() {
        assert_eq!(subpixel(196.6), 3145); // 3145.6
        assert_eq!(subpixel(-0.01), -1);
        assert_eq!(subpixel(12.0), 192);
    }

    /// Kenka Bancho's enemy health bar frame (a fight, 2026-12-05): a
    /// line strip around the red fill from (196.6, 88.8) to (250.6, 95.8).
    /// Sony's picture lights row 88, row 95 and column 196 (the fill shows
    /// on rows 89..94 between them).
    #[test]
    fn health_bar_frame_lights_the_rows_and_columns_sony_shows() {
        // In 1/16 pixels 196.6 -> 196.5625, 250.6 -> 250.5625, 88.8 -> 88.75,
        // 95.8 -> 95.75: each corner 1/16 right of and 4/16 below a pixel
        // centre, inside that pixel's diamond. A segment lights its start's
        // pixel and leaves out its end's.
        let row = |y, xs: std::ops::RangeInclusive<i32>| xs.map(|x| (x, y)).collect::<Vec<_>>();
        let column = |x, ys: Vec<i32>| ys.into_iter().map(|y| (x, y)).collect::<Vec<_>>();
        assert_eq!(pixels(196.6, 88.8, 250.6, 88.8), row(88, 196..=249)); // top
        assert_eq!(pixels(250.6, 88.8, 250.6, 95.8), column(250, (88..=94).collect())); // right
        assert_eq!(pixels(250.6, 95.8, 196.6, 95.8), row(95, 197..=250).into_iter().rev().collect::<Vec<_>>()); // bottom
        assert_eq!(pixels(196.6, 95.8, 196.6, 88.8), column(196, (89..=95).rev().collect())); // left
        assert_eq!(runs(196.6, 88.8, 250.6, 88.8), [(196, 88, 250, 89)]);
        assert_eq!(runs(196.6, 95.8, 196.6, 88.8), [(196, 89, 197, 96)]);
    }

    /// A strip's shared vertex is lit once: the first segment leaves out the
    /// pixel its end is in (when the end is inside that pixel's diamond).
    #[test]
    fn end_pixel_left_out_start_pixel_lit() {
        assert_eq!(pixels(0.5, 0.5, 4.5, 0.5), [(0, 0), (1, 0), (2, 0), (3, 0)]);
        assert_eq!(pixels(4.5, 0.5, 0.5, 0.5), [(4, 0), (3, 0), (2, 0), (1, 0)]);
    }

    /// Sloped lines light one pixel per column (x-major), the row the line
    /// is in at the column's centre; runs break where the row changes.
    #[test]
    fn sloped_line_steps_rows() {
        let lit = pixels(0.5, 0.5, 8.5, 2.5);
        assert_eq!(lit.len(), 8, "{lit:?}");
        for (i, &(x, y)) in lit.iter().enumerate() {
            assert_eq!(x, i as i32);
            // y at the column centre: 0.5 + x / 4, floored.
            assert_eq!(y, ((0.5 + x as f32 / 4.0) as i32), "{lit:?}");
        }
        let r = runs(0.5, 0.5, 8.5, 2.5);
        assert_eq!(r.len(), 3, "{r:?}");
        assert_eq!(r[0], (0, 0, 2, 1));
    }

    /// A diagonal (|dx| == |dy|) is y-major.
    #[test]
    fn diagonal_is_y_major() {
        let mut x_major = None;
        line_runs(subpixel(0.5), subpixel(0.5), subpixel(4.5), subpixel(4.5), WIDE, &mut |run| x_major = Some(run.x_major));
        assert_eq!(x_major, Some(false));
    }

    #[test]
    fn point_lights_its_pixel() {
        assert_eq!(point_pixel(subpixel(12.9), subpixel(3.0)), (12, 3));
        assert_eq!(point_pixel(subpixel(-0.5), subpixel(0.0)), (-1, 0));
    }

    /// The runs as they come from every pixel decided on its own.
    fn runs_pixel_by_pixel(x0: i64, y0: i64, x1: i64, y1: i64, scissor: (i32, i32, i32, i32)) -> Vec<Run> {
        let x_major = (x1 - x0).abs() > (y1 - y0).abs();
        let mut runs: Vec<Run> = Vec::new();
        line_pixels(x0, y0, x1, y1, scissor, &mut |px, py, t| {
            let (major, minor) = if x_major { (px, py) } else { (py, px) };
            if let Some(open) = runs.last_mut() {
                let step = if open.last == open.first { (major - open.last).abs() == 1 } else { major - open.last == (open.last - open.first).signum() };
                if open.minor == minor && step {
                    (open.last, open.t_last) = (major, t);
                    return;
                }
            }
            runs.push(Run { x_major, minor, first: major, last: major, t_first: t, t_last: t });
        });
        runs
    }

    /// Level lines in both directions, every place of both ends and of the
    /// line in its pixel, whole and cut by the scissor, short and long; and
    /// sloped ones: the same runs, bit for bit, as pixel by pixel.
    #[test]
    fn a_level_lines_middle_taken_in_one_step_lights_the_same_pixels() {
        let scissors = [(0, 0, 479, 271), (3, 0, 7, 271), (0, 2, 479, 4), (9, 9, 9, 9)];
        let mut check = |x0: i64, y0: i64, x1: i64, y1: i64| {
            for scissor in scissors {
                let mut runs = Vec::new();
                line_runs(x0, y0, x1, y1, scissor, &mut |run| runs.push(run));
                assert_eq!(runs, runs_pixel_by_pixel(x0, y0, x1, y1, scissor), "{x0},{y0} - {x1},{y1} in {scissor:?}");
            }
        };
        for length in [0, 1, 2, 3, 4, 5, 9, 40, 480] {
            for (from, to) in (0..16).flat_map(|from| (0..16).map(move |to| (from, to))) {
                for across in 0..16 {
                    let (start, end, level) = (-16 + from, -16 + 16 * length + to, 48 + across);
                    check(start, level, end, level);
                    check(end, level, start, level);
                    check(level, start, level, end);
                    check(level, end, level, start);
                }
            }
        }
        for slope in [-300, -17, -1, 1, 7, 160, 4000] {
            check(5, 1600, 7675, 1600 + slope);
            check(1600 + slope, 3, 1600, 4345);
        }
    }

    /// A screen-wide level line is decided in a handful of steps.
    #[test]
    fn a_level_line_takes_a_few_steps() {
        let steps = Steps::new(0, 1608, 7680, 1608, (0, 0, 479, 271)).unwrap();
        let mut c = steps.first;
        let mut decided = 0;
        while c != steps.last + steps.dir {
            decided += 1;
            c = steps.same_until(c) + steps.dir;
        }
        assert!(decided <= 6, "{decided} of 480 columns decided one by one");
    }
}
