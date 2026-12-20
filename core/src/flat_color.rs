//! Untextured draws whose triangles each have one color.
//!
//! The GE blends a source of color s and alpha a over the target d with two
//! terms, each cut to its whole part (`frame::ge_blend_term`): ((2s + 1)(2a +
//! 1)) >> 10 plus ((2d + 1)(2(255 - a) + 1)) >> 10. The frame-read program for
//! untextured draws works out both for every fragment, and first the whole
//! part of the interpolated color. In a triangle of one color the source's
//! term is one number: worked out here per vertex (`source_term`) and handed
//! to the program as the vertex color, it leaves one multiply-add to the
//! fragment (nativeres_color_read_normalflatwidekeep_f.cg, `ReadWay::NormalFlat`).
//! Persona 2 darkens the whole screen with such a panel behind its menus.
//!
//! A joined draw can hold panels of one color and gradients: it is drawn in
//! runs of triangles of either kind, in its order (`flat_runs`).
//!
//! Where no frame read is needed (blending off, or a normal blend of alpha
//! 255 everywhere), triangles of one color need no whole part either: the
//! color arrives within a fraction of a level of its byte and the conversion
//! to bytes rounds it back (`PLAIN_COLORS`, nativeres_color_plain_f.cg). The
//! clear of the whole screen is such a draw.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::blend::BLEND_ENABLED;
use crate::frame::{ge_blend_term, test_flags, Draw, FrameVertex};

/// Normal blends into 8-bit targets take the program of one-color triangles
/// for those that are (`flat_runs`): on by default; off: the one for any
/// color, the same pixels. Debug `flatsources`, replay `--no-flat-sources`.
pub static FLAT_SOURCES: AtomicBool = AtomicBool::new(true);

/// Untextured draws that need no frame read for their blend go without
/// (every alpha 255: GXM's normal blend is the source, as the GE's; every
/// alpha 0: the target, nothing drawn), and opaque ones of one color per
/// triangle through the program that hands the color on: on by default; off:
/// as before, the same pixels. Debug `plaincolors`, replay `--no-plain-colors`.
pub static PLAIN_COLORS: AtomicBool = AtomicBool::new(true);

/// The most runs a draw is split into.
pub const MOST_RUNS: usize = 8;

/// The PSP pixels of one color a split draw has to cover per run: 4 fragments
/// each, ~3 ns less a fragment, against a draw call's ~8 us.
const LEAST_RUN_PIXELS: u32 = 1024;

/// How an untextured draw is drawn (`plan`).
#[derive(Clone, Copy, Debug)]
pub enum Plan {
    AsBefore,
    /// Not at all: a normal blend of alpha 0 everywhere leaves the target.
    Nothing,
    /// With GXM's blend, or none; `flat`: the color handed on.
    NoRead { flat: bool },
    /// By the program of one-color triangles where a run is `flat` (its
    /// vertices' colors through `source_term`), by the one for any color elsewhere.
    Runs(Runs),
}

/// How untextured `draw` into an 8-bit target without a stencil state is
/// drawn: its `vertices` in screen space, its triangle list `indices` (empty if
/// it isn't stored as one). `wide_normal`: its normal blend goes through the
/// frame-read program (`ReadVariant::for_flat_source`); else no frame read was
/// chosen for it.
pub fn plan(draw: &Draw, vertices: &[FrameVertex], indices: &[u16], wide_normal: bool) -> Plan {
    let plain = PLAIN_COLORS.load(Ordering::Relaxed);
    if !wide_normal {
        let unblended = draw.blend & BLEND_ENABLED == 0;
        return if plain && unblended && every_triangle_flat(vertices, indices) { Plan::NoRead { flat: true } } else { Plan::AsBefore };
    }
    if plain {
        let (all, any) = vertices.iter().fold((u32::MAX, 0), |(all, any), vertex| (all & vertex.color, any | vertex.color));
        if any >> 24 == 0 && draw.tests & test_flags::DEPTH_TEST == 0 {
            return Plan::Nothing;
        }
        if all >> 24 == 0xFF {
            return Plan::NoRead { flat: every_triangle_flat(vertices, indices) };
        }
    }
    if FLAT_SOURCES.load(Ordering::Relaxed) {
        if let Some(runs) = flat_runs(vertices, indices) {
            return Plan::Runs(runs);
        }
    }
    Plan::AsBefore
}

/// `color` (0xAABBGGRR) with its red, green and blue as the GE's source term
/// for its alpha; the alpha stays.
pub fn source_term(color: u32) -> u32 {
    let alpha = color >> 24;
    let term = |shift: u32| ge_blend_term((color >> shift) & 0xFF, alpha) << shift;
    (color & 0xFF00_0000) | term(0) | term(8) | term(16)
}

/// One run of neighboring triangles of a draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Run {
    /// Where it ends in the draw's list (corners).
    pub end: u32,
    /// Where its vertices end: each vertex of the run lies below this, and
    /// none below the end of the run before.
    pub vertex_end: u32,
    /// Each of its triangles has one color.
    pub flat: bool,
}

/// A draw's runs, in its order.
#[derive(Clone, Copy, Debug)]
pub struct Runs {
    runs: [Run; MOST_RUNS],
    count: usize,
}

impl Runs {
    pub fn as_slice(&self) -> &[Run] {
        &self.runs[..self.count]
    }
}

fn corners<'a>(vertices: &'a [FrameVertex], triangle: &[u16]) -> Option<[&'a FrameVertex; 3]> {
    Some([vertices.get(triangle[0] as usize)?, vertices.get(triangle[1] as usize)?, vertices.get(triangle[2] as usize)?])
}

/// Whether each triangle of the list `indices` over `vertices` has one color.
pub fn every_triangle_flat(vertices: &[FrameVertex], indices: &[u16]) -> bool {
    !indices.is_empty()
        && indices.len() % 3 == 0
        && indices.chunks_exact(3).all(|triangle| {
            corners(vertices, triangle).is_some_and(|[a, b, c]| ((a.color ^ b.color) | (a.color ^ c.color)) == 0)
        })
}

/// The runs of triangles of one color and of gradients of a draw's triangle
/// list `indices` over its `vertices`. None if no triangle has one color, if
/// there are more than `MOST_RUNS`, if two runs share a vertex (its color
/// can't be both the color and the source's term), or if the triangles of one
/// color of a draw with several runs are too small to pay for them.
pub fn flat_runs(vertices: &[FrameVertex], indices: &[u16]) -> Option<Runs> {
    if indices.is_empty() || indices.len() % 3 != 0 {
        return None;
    }
    let mut found = Runs { runs: [Run::default(); MOST_RUNS], count: 0 };
    let (mut any_flat, mut before) = (false, 0u32);
    for (number, triangle) in indices.chunks_exact(3).enumerate() {
        let [a, b, c] = corners(vertices, triangle)?;
        let flat = ((a.color ^ b.color) | (a.color ^ c.color)) == 0;
        any_flat |= flat;
        let low = triangle[0].min(triangle[1]).min(triangle[2]) as u32;
        let past = triangle[0].max(triangle[1]).max(triangle[2]) as u32 + 1;
        let end = 3 * (number as u32 + 1);
        match found.runs[..found.count].last_mut() {
            Some(run) if run.flat == flat => {
                run.end = end;
                run.vertex_end = run.vertex_end.max(past);
            }
            last => {
                before = last.map_or(0, |run| run.vertex_end);
                *found.runs.get_mut(found.count)? = Run { end, vertex_end: past, flat };
                found.count += 1;
            }
        }
        if low < before {
            return None;
        }
    }
    if !any_flat || (found.count > 1 && !covers(vertices, indices, &found)) {
        return None;
    }
    Some(found)
}

/// Whether the one-color triangles of `runs` cover `LEAST_RUN_PIXELS` per run.
/// (In whole pixels, without a float compare; parts off the screen count.)
fn covers(vertices: &[FrameVertex], indices: &[u16], runs: &Runs) -> bool {
    let wanted = 2 * LEAST_RUN_PIXELS * runs.count as u32;
    let (mut start, mut doubled) = (0usize, 0u32);
    for run in runs.as_slice() {
        let end = run.end as usize;
        if run.flat {
            for triangle in indices[start..end].chunks_exact(3) {
                let Some([a, b, c]) = corners(vertices, triangle) else {
                    return false;
                };
                let at = |vertex: &FrameVertex| (vertex.x as i32, vertex.y as i32);
                let ((ax, ay), (bx, by), (cx, cy)) = (at(a), at(b), at(c));
                // (The GE's screen is 4096 wide: below 2^26. Anything wilder wraps, harmless.)
                let area = (bx.wrapping_sub(ax)).wrapping_mul(cy.wrapping_sub(ay)).wrapping_sub((by.wrapping_sub(ay)).wrapping_mul(cx.wrapping_sub(ax)));
                doubled = doubled.saturating_add(area.unsigned_abs());
                if doubled >= wanted {
                    return true;
                }
            }
        }
        start = end;
    }
    false
}

/// What nativeres_color_read_normalflatwidekeep_f.cg makes of one channel:
/// `term` and `alpha` as the interpolated vertex color's shares of 1
/// (`source_term`), `target` as the target's; for the tests and the replay.
/// The target's term (d + 1/2) K, K = (511 - 2a) / 512, is an odd number over
/// 1024: never whole, at least 1/1024 from it. Half a level down, the
/// conversion to bytes (nearest, saturating) is its floor, with the whole
/// source term added as without. The Vita interpolates a color that is the
/// same at all corners less exactly than that 1/1024: its whole levels first.
pub fn flat_blend(term: f32, alpha: f32, target: f32) -> f32 {
    let whole = |share: f32| crate::ge_math::floor(share * 255.0 + 0.5);
    let (term, alpha) = (whole(term), whole(alpha));
    let slope = alpha * (-255.0 / 256.0) + 255.0 * 511.0 / 512.0;
    let offset = alpha * (-1.0 / 512.0) + (511.0 / 1024.0 - 0.5);
    target * slope + offset + term
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex(x: f32, y: f32, color: u32) -> FrameVertex {
        FrameVertex { x, y, w: 1.0, color, ..Default::default() }
    }

    /// Two triangles over the rectangle, six vertices of their own.
    fn panel(vertices: &mut Vec<FrameVertex>, indices: &mut Vec<u16>, [left, top, right, bottom]: [f32; 4], colors: [u32; 4]) {
        let first = vertices.len() as u16;
        let [a, b, c, d] = [vertex(left, top, colors[0]), vertex(right, top, colors[1]), vertex(left, bottom, colors[2]), vertex(right, bottom, colors[3])];
        vertices.extend([a, b, c, b, d, c]);
        indices.extend(first..first + 6);
    }

    fn to_byte(value: f32) -> u32 {
        value.round_ties_even().clamp(0.0, 255.0) as u32
    }

    #[test]
    fn the_flat_program_blends_as_the_ge() {
        // Every source color, alpha and target. The interpolated color's shares
        // are up to 1/100 of a level off either way (a one-color panel on the
        // Vita showed single pixels a level low along its diagonals), the
        // target's a few ulp.
        for alpha in 0..=255u32 {
            for color in 0..=255u32 {
                let term = source_term(alpha << 24 | color) & 0xFF;
                assert_eq!(term, ge_blend_term(color, alpha));
                for target in 0..=255u32 {
                    let wanted = (term + ge_blend_term(target, 255 - alpha)).min(255);
                    for (off_term, off_alpha, read) in [(0.0f32, 0.0f32, 1.0f32), (-0.01, -0.01, 1.0 - 2.0e-7), (0.01, 0.01, 1.0 + 2.0e-7), (-0.01, 0.01, 1.0 - 2.0e-7), (0.01, -0.01, 1.0 + 2.0e-7)] {
                        let value = flat_blend((term as f32 + off_term) / 255.0, (alpha as f32 + off_alpha) / 255.0, target as f32 / 255.0 * read);
                        assert_eq!(to_byte(value), wanted, "{color} alpha {alpha} over {target}: {value}");
                        // As every frame-read program: nothing below -1/2 into the conversion.
                        assert!(value > -0.5, "{color} alpha {alpha} over {target}: {value}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_color_handed_on_rounds_back_to_its_byte() {
        // nativeres_color_plain_f.cg gets its color as fp16: 11 bits, cut or rounded.
        for byte in 0..=255u32 {
            let share = byte as f32 / 255.0;
            for error in [1.0 - 1.0 / 1024.0, 1.0, 1.0 + 1.0 / 1024.0] {
                assert_eq!(to_byte(share * error * 255.0), byte);
            }
        }
    }

    #[test]
    fn alphas_0_and_255_need_no_frame_read() {
        // Why `PLAIN_COLORS` leaves such draws to GXM, or out.
        for color in 0..=255 {
            for target in 0..=255 {
                assert_eq!(ge_blend_term(color, 255) + ge_blend_term(target, 0), color);
                assert_eq!(ge_blend_term(color, 0) + ge_blend_term(target, 255), target);
            }
        }
    }

    #[test]
    fn source_terms_keep_the_alpha() {
        assert_eq!(source_term(0xFF12_3456), 0xFF12_3456);
        assert_eq!(source_term(0x0012_3456), 0);
        assert_eq!(source_term(0x7F00_0000), 0x7F00_0000);
        assert_eq!(source_term(0x80FF_00FF), 0x8080_0080);
    }

    #[test]
    fn panels_and_gradients_are_drawn_in_runs() {
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        let dark = [0x7F00_0000u32; 4];
        let gradient = [0xCC10_1010, 0xCC20_2020, 0xCC10_1010, 0xCC20_2020];
        panel(&mut vertices, &mut indices, [0.0, 0.0, 480.0, 272.0], dark);
        assert!(every_triangle_flat(&vertices, &indices));
        let runs = flat_runs(&vertices, &indices).unwrap();
        assert_eq!(runs.as_slice(), [Run { end: 6, vertex_end: 6, flat: true }]);
        // Persona 2's menu: the screen darkened, then a title bar.
        panel(&mut vertices, &mut indices, [0.0, 0.0, 480.0, 24.0], gradient);
        assert!(!every_triangle_flat(&vertices, &indices));
        let runs = flat_runs(&vertices, &indices).unwrap();
        assert_eq!(runs.as_slice(), [Run { end: 6, vertex_end: 6, flat: true }, Run { end: 12, vertex_end: 12, flat: false }]);
        // Another color, still flat: the same run.
        panel(&mut vertices, &mut indices, [0.0, 30.0, 480.0, 60.0], [0xCA11_2233; 4]);
        panel(&mut vertices, &mut indices, [0.0, 60.0, 480.0, 90.0], [0x2011_2233; 4]);
        let runs = flat_runs(&vertices, &indices).unwrap();
        assert_eq!(runs.as_slice()[2], Run { end: 24, vertex_end: 24, flat: true });
        // Nothing flat.
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        panel(&mut vertices, &mut indices, [0.0, 0.0, 480.0, 272.0], gradient);
        assert!(flat_runs(&vertices, &indices).is_none());
        assert!(flat_runs(&vertices, &[]).is_none() && !every_triangle_flat(&vertices, &[]));
    }

    #[test]
    fn the_plan_of_a_draw() {
        let gradient = [0xFF10_1010, 0xFF20_2020, 0xFF10_1010, 0xFF20_2020];
        let one = |colors: [u32; 4]| {
            let (mut vertices, mut indices) = (Vec::new(), Vec::new());
            panel(&mut vertices, &mut indices, [0.0, 0.0, 480.0, 272.0], colors);
            (vertices, indices)
        };
        let blended = Draw { blend: BLEND_ENABLED | 4 | 5 << 4, ..Default::default() };
        let (dark, list) = one([0x7F00_0000; 4]);
        assert!(matches!(plan(&blended, &dark, &list, true), Plan::Runs(_)));
        assert!(matches!(plan(&blended, &dark, &[], true), Plan::AsBefore), "not a triangle list");
        // Alpha 255: no frame read; of one color, handed on.
        let (window, list) = one([0xFF11_2233; 4]);
        assert!(matches!(plan(&blended, &window, &list, true), Plan::NoRead { flat: true }));
        let (title, list) = one(gradient);
        assert!(matches!(plan(&blended, &title, &list, true), Plan::NoRead { flat: false }));
        // One corner of another alpha: as it was.
        let (faded, list) = one([0xFF10_1010, 0xFF20_2020, 0xFF10_1010, 0xFE20_2020]);
        assert!(matches!(plan(&blended, &faded, &list, true), Plan::AsBefore));
        // Alpha 0: nothing, unless the draw writes depth.
        let (clear, list) = one([0x0012_3456; 4]);
        assert!(matches!(plan(&blended, &clear, &list, true), Plan::Nothing));
        assert!(!matches!(plan(&Draw { tests: test_flags::DEPTH_TEST, ..blended }, &clear, &list, true), Plan::Nothing));
        // The clear of the screen; a blend that isn't the wide normal one.
        assert!(matches!(plan(&Draw::default(), &clear, &list, false), Plan::NoRead { flat: true }));
        assert!(matches!(plan(&Draw::default(), &title, &list, false), Plan::AsBefore), "a gradient keeps its whole part");
        assert!(matches!(plan(&blended, &window, &list, false), Plan::AsBefore));
    }

    #[test]
    fn small_or_many_or_tangled_runs_stay_one_draw() {
        let gradient = [0xCC10_1010, 0xCC20_2020, 0xCC10_1010, 0xCC20_2020];
        // A small panel beside a gradient doesn't pay for a second draw.
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        panel(&mut vertices, &mut indices, [0.0, 0.0, 30.0, 30.0], [0x7F00_0000; 4]);
        assert!(flat_runs(&vertices, &indices).is_some(), "alone it costs nothing more");
        panel(&mut vertices, &mut indices, [0.0, 0.0, 480.0, 24.0], gradient);
        assert!(flat_runs(&vertices, &indices).is_none());
        // Too many runs.
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for _ in 0..MOST_RUNS / 2 {
            panel(&mut vertices, &mut indices, [0.0, 0.0, 480.0, 272.0], [0x7F00_0000; 4]);
            panel(&mut vertices, &mut indices, [0.0, 0.0, 480.0, 272.0], gradient);
        }
        assert_eq!(flat_runs(&vertices, &indices).unwrap().as_slice().len(), MOST_RUNS);
        panel(&mut vertices, &mut indices, [0.0, 0.0, 480.0, 272.0], [0x7F00_0000; 4]);
        assert!(flat_runs(&vertices, &indices).is_none());
        // A vertex of both a flat triangle and a gradient.
        let corner = |x, y, color| vertex(x, y, color);
        let vertices = [corner(0.0, 0.0, 1), corner(480.0, 0.0, 1), corner(0.0, 272.0, 1), corner(480.0, 272.0, 2)];
        assert!(flat_runs(&vertices, &[0, 1, 2, 1, 3, 2]).is_none());
        // Two flat triangles may share one: the same color, the same term.
        assert!(flat_runs(&vertices, &[0, 1, 2, 2, 1, 0]).is_some());
        // An index past the vertices.
        assert!(flat_runs(&vertices, &[0, 1, 9]).is_none() && !every_triangle_flat(&vertices, &[0, 1, 9]));
    }
}
