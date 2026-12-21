//! Draws at one depth: the GE's floored screen z, stored exactly.
//!
//! The GE floors a transformed vertex's screen depth to a whole 16-bit
//! unit (ppsspp-ref GPU/Software/TransformUnit.cpp: `Floor4(scaled[2])` in
//! `PreparePositions4`, the screen position's `u16 z` in `ClipToScreenInternal`),
//! so a draw whose corners lie within one unit has that whole number at
//! every pixel, and so does a through-mode draw at that integer depth: the
//! two tie, and the later one passes an "or equal" test. Phantasy Star
//! Portable draws its dialog boxes as perspective layers at screen depth
//! 38023.15..38023.32 and the names and text over them as through-mode
//! sprites at depth 38023, ">=", depth written: on the GE the text ties
//! with the box (38023 = 38023) and is drawn; with the fraction kept the
//! text lies under the box and fails, every dialog showed its box without
//! a name or a line of text (PPSSPP lists the game under
//! `[VertexDepthRounding]` "to make text show up").
//!
//! The Vita's GPU makes a vertex's depth as offset + scale x (clip z / w)
//! (the viewport's z), in floats: a floored depth sent through clip z and
//! w lands up to a float step off the same depth sent by a through-mode
//! draw (w 1), the division by w rounds. A draw whose corners all floor to
//! one depth (`plane`) therefore takes its depth from the viewport alone:
//! offset `window(depth)`, scale 0 (vita draw.rs `use_draw_viewport`,
//! `use_raw_viewport`), the same float for every such draw at that depth
//! whatever route drew it (CPU corners, GPU-transformed, raw, through mode),
//! and for every pixel, also of triangles the GPU clips. Draws whose
//! corners lie at several depths keep their depth planes as before.
//!
//! God of War's PSP-depth set floors every vertex and pixel in its own
//! programs (`game_quirks`): its draws keep that way.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{draw_flags, test_flags, Draw, Frame};

/// Draws at one floored depth take it from the viewport (true, default
/// since 2026-12-21), or their corners' float depths as before (false).
/// Debug `zfloor`.
pub static PLANE_DEPTH: AtomicBool = AtomicBool::new(true);

/// Corners a draw whose corners are decoded or transformed for the check
/// (raw draws, a transform's) is checked by, at most: one with more keeps
/// its planes (each corner costs its whole vertex arithmetic). CPU-made
/// corners are compared as they are, all of them: Phantasy Star Portable's
/// dialog text is 60 sprites, 180 corners, at one depth.
pub const MOST_CORNERS: usize = 96;

/// A corner's depth (`FrameVertex::z`, the PSP depth / 65535) floored to a
/// whole 16-bit unit as the GE does, clamped to 0..65535. `F / 65535.0`
/// gives `F` back for every whole `F` (tested). None for a NaN.
#[inline]
pub fn floored(z: f32) -> Option<u16> {
    let depth = z * 65535.0;
    if depth.is_nan() {
        return None;
    }
    Some(libm_floor(depth.clamp(0.0, 65535.0)) as u16)
}

/// `f32::floor` for values 0..65535 (no_std).
#[inline]
fn libm_floor(value: f32) -> f32 {
    value as u32 as f32
}

/// The window depth the Vita's depth buffer holds for PSP depth `depth`:
/// 0.5 + 0.5 x depth / 65535, what the default viewport (z offset 0.5,
/// scale 0.5) makes of a through-mode corner at that depth.
#[inline]
pub fn window(depth: u16) -> f32 {
    0.5 + 0.5 * (depth as f32 / 65535.0)
}

/// The one floored depth of `corners` (their `FrameVertex::z`), or None if
/// they have several, none, a NaN or more than `most`. Stops at the first
/// that differs.
pub fn of_corners(corners: impl Iterator<Item = f32>, most: usize) -> Option<u16> {
    let mut one = None;
    for (count, z) in corners.enumerate() {
        let depth = floored(z)?;
        if count >= most || one.is_some_and(|one| one != depth) {
            return None;
        }
        one = Some(depth);
    }
    one
}

/// The one floored depth of `draw`'s corners on the screen, if it has one
/// and tests depth (`PLANE_DEPTH` on): CPU-made corners as they are, a
/// transform's corners transformed, raw draws facing the screen
/// (`facing::faces_screen`, no bones) decoded from the frame's copy or, read
/// in place (`draw_flags::RAW_PSP_RAM`), from `psp_ram` (the bytes the GPU
/// reads, vertex 0 at the start; None: no plane). Other raw draws never lie
/// at one depth but by chance: not checked.
pub fn plane(frame: &Frame, draw: &Draw, psp_ram: Option<&[u8]>) -> Option<u16> {
    if !PLANE_DEPTH.load(Ordering::Relaxed) || draw.tests & test_flags::DEPTH_TEST == 0 {
        return None;
    }
    if draw.flags & draw_flags::RAW_VERTICES != 0 {
        let (transform, camera) = frame.raw_transform_of(draw)?;
        if draw.bones != 0 || !crate::facing::faces_screen(transform, camera) {
            return None;
        }
        // The vertices: the frame's copy, or those the GPU reads in PSP RAM
        // (`psp_ram`, vertex 0 at its start).
        let (bytes, window) = match draw.flags & draw_flags::RAW_PSP_RAM {
            0 => (frame.raw_bytes(), draw.first_vertex as usize),
            _ => (psp_ram?, 0),
        };
        let corners = crate::raw_vertex::RawCorners::new(
            frame,
            draw.first_vertex,
            draw.vertex_format,
            (*transform, *camera),
            crate::frame::RawColors::default(),
            &[],
            Frame::corners_of_stored(draw, frame.stored_indices(draw)?),
            draw.flags & draw_flags::RAW_SPRITES != 0,
        )
        .over(&bytes[window.min(bytes.len())..]);
        // Facing the screen, every vertex at one model z: one depth, worked
        // out from one triangle, however many there are.
        if one_model_z(frame, draw, bytes, window) {
            return of_corners(corners.take(3).map(|corner| corner.z), 3);
        }
        return of_corners(corners.map(|corner| corner.z), MOST_CORNERS);
    } else if draw.transform == 0 {
        return of_corners(frame.draw_corners(draw).map(|corner| corner.z), usize::MAX);
    }
    of_corners(frame.screen_corners(draw).map(|corner| corner.z), MOST_CORNERS)
}

/// Vertices `one_model_z` reads, at most.
pub const MOST_VERTICES: usize = 4096;

/// Whether every vertex of raw `draw` (its indices; read from `bytes`, its
/// vertex 0 at `window`) has one model z, bit for bit (at most
/// `MOST_VERTICES` read). For a draw facing the
/// screen that is one depth for all of them, also past `MOST_CORNERS`:
/// Phantasy Star Portable's title backdrop, 1218 corners at model z -79, is
/// one draw with the beam and the layers over it at its depth; left with its
/// float depth it lay over their floored one and they failed ">=".
fn one_model_z(frame: &Frame, draw: &Draw, bytes: &[u8], window: usize) -> bool {
    let Some(stored) = frame.stored_indices(draw) else {
        return false;
    };
    let layout = crate::vertex::VertexFormat(draw.vertex_format).layout();
    let stride = layout.size as usize;
    // Sprites: corner index i is the pair of vertices 2i (A) and 2i + 1 (B).
    let (step, per_index) = if draw.flags & draw_flags::RAW_SPRITES != 0 { (2 * stride, 2) } else { (stride, 1) };
    // The position's z field as it lies in memory (s8, s16 or float: 1, 2 or
    // 4 bytes after x and y): equal bytes, equal model z. Only those bytes
    // are read (the vertices may be uncached PSP RAM).
    let size = [0usize, 1, 2, 4][(draw.vertex_format >> 7 & 3) as usize];
    let at = layout.position_offset as usize + 2 * size;
    if size == 0 {
        return false;
    }
    let mut first: Option<u32> = None;
    for (count, index) in Frame::corners_of_stored(draw, stored).enumerate() {
        if count >= MOST_VERTICES {
            return false;
        }
        for vertex in 0..per_index {
            let offset = window + index as usize * step + vertex * stride + at;
            let Some(field) = bytes.get(offset..offset + size) else {
                return false;
            };
            let z = field.iter().rev().fold(0u32, |z, &byte| z << 8 | byte as u32);
            if *first.get_or_insert(z) != z {
                return false;
            }
        }
    }
    first.is_some()
}

/// Triangles a draw is checked by for `layers`, at most.
pub const MOST_TRIANGLES: usize = 128;
/// Runs of one depth a layered draw is drawn in, at most.
pub const MOST_RUNS: usize = 16;

/// A raw draw facing the screen whose layers lie at several depths, each
/// triangle at one (floored): the runs of its triangles (`indices`, the
/// triangle list the GPU draws, relative to the draw's first vertex) at one
/// depth, as (first triangle, depth) in `runs`; returns how many (0: not
/// such a draw, a triangle at several depths, behind the near plane, more
/// than `MOST_TRIANGLES` or `MOST_RUNS`, or one depth only: `plane`). Each
/// run is drawn with its depth from the viewport. The recorder joins the
/// GE's prims into one draw: Phantasy Star Portable's dialog box is 18
/// strips of layers at 38017.75..38023.31, one draw of 92 triangles; the
/// text over it ties with the layers at 38023.
pub fn layers(frame: &Frame, draw: &Draw, indices: &[u16], runs: &mut [(u32, u16); MOST_RUNS]) -> usize {
    if !PLANE_DEPTH.load(Ordering::Relaxed)
        || draw.tests & test_flags::DEPTH_TEST == 0
        || draw.flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM | draw_flags::RAW_SPRITES) != draw_flags::RAW_VERTICES
        || draw.bones != 0
        || indices.len() % 3 != 0
        || indices.len() / 3 > MOST_TRIANGLES
    {
        return 0;
    }
    let Some((transform, camera)) = frame.raw_transform_of(draw) else {
        return 0;
    };
    if !crate::facing::faces_screen(transform, camera) {
        return 0;
    }
    // Depth only: no colour rules (no lighting worked out).
    let mut corners = crate::raw_vertex::RawCorners::new(
        frame,
        draw.first_vertex,
        draw.vertex_format,
        (*transform, *camera),
        crate::frame::RawColors::default(),
        &[],
        indices.iter().copied(),
        false,
    );
    let mut count = 0;
    let mut triangle = 0u32;
    while let Some(a) = corners.next() {
        let (Some(b), Some(c)) = (corners.next(), corners.next()) else {
            return 0;
        };
        let depth = match of_corners([a.z, b.z, c.z].into_iter(), 3) {
            Some(depth) => depth,
            None => return 0,
        };
        if count == 0 || runs[count - 1].1 != depth {
            if count == MOST_RUNS {
                return 0;
            }
            runs[count] = (triangle, depth);
            count += 1;
        }
        triangle += 1;
    }
    // A triangle left out or cut (near plane): the runs would not match the
    // GPU's triangles.
    if corners.left_out || triangle as usize != indices.len() / 3 || count < 2 {
        return 0;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{RawCamera, RawColors, RawTransform};

    #[test]
    fn whole_depths_come_back_whole() {
        for depth in 0..=65535u32 {
            assert_eq!(floored(depth as f32 / 65535.0), Some(depth as u16), "{depth}");
        }
        assert_eq!(floored(-0.25), Some(0));
        assert_eq!(floored(1.5), Some(65535));
        assert_eq!(floored(f32::NAN), None);
    }

    /// Phantasy Star Portable's dialog box (a dump of Laia's first line,
    /// 2026-12-21): a layer at model z -71.03, identity world and view, the
    /// game's perspective projection and viewport z (scale -27635, centre
    /// 37635), screen depth 38023.15; the name and text over it: through-mode
    /// sprites at depth 38023, ">=". On the GE both are 38023 and the text
    /// passes; with the box's fraction kept it lies over the text's depth.
    #[test]
    fn the_dialog_box_and_its_text_tie_at_one_depth() {
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let camera = RawCamera {
            view: identity,
            projection: [[1.3684082, 0.0, 0.0, 0.0], [0.0, 2.414856, 0.0, 0.0], [0.0, 0.0, -3.3333898e-5, -1.0000305], [0.0, 0.0, -1.0, 0.0]],
            viewport: [240.0, 136.0, 240.0, -136.0],
            depth: [37635.0 / 65535.0, -27635.0 / 65535.0, 0.0, 0.0],
            ..RawCamera::default()
        };
        let transform = RawTransform { world: identity, ..RawTransform::default() };
        assert!(crate::facing::faces_screen(&transform, &camera));
        let corner = |x: f32, y: f32| {
            let clip = crate::raw_blocks::clip_vertex(&transform, &camera, &RawColors::default(), &[0.0; 4], [x, y, -71.03], [0.0; 2], None);
            crate::raw_blocks::clip_to_screen(&camera, &clip)
        };
        let box_corners = [corner(-41.892773, -12.54404), corner(41.892773, -12.54404), corner(-44.48809, -25.953186), corner(44.48809, -25.953186)];
        let box_depth = box_corners[0].z * 65535.0;
        assert!(box_depth > 38023.0 && box_depth < 38024.0, "{box_depth}");
        let text_z = 38023.0 / 65535.0;
        // Before: the box's own depth over the text's, ">=" fails.
        assert!(0.5 + 0.5 * box_corners[0].z > 0.5 + 0.5 * text_z);
        // The GE's floor: one depth, one window value, bit for bit.
        assert_eq!(of_corners(box_corners.iter().map(|corner| corner.z), MOST_CORNERS), Some(38023));
        assert_eq!(of_corners([text_z; 4].into_iter(), MOST_CORNERS), Some(38023));
        assert_eq!(window(38023).to_bits(), (0.5f32 + 0.5 * text_z).to_bits());
    }

    #[test]
    fn corners_at_several_depths_have_no_plane() {
        assert_eq!(of_corners([0.25, 0.25, 0.5].into_iter(), MOST_CORNERS), None);
        assert_eq!(of_corners(core::iter::empty(), MOST_CORNERS), None);
        assert_eq!(of_corners([0.25; MOST_CORNERS].into_iter(), MOST_CORNERS), Some(16383));
        assert_eq!(of_corners([0.25; MOST_CORNERS + 1].into_iter(), MOST_CORNERS), None);
        assert_eq!(of_corners([0.25; 180].into_iter(), usize::MAX), Some(16383));
        // Within one unit: one depth, as on the GE.
        assert_eq!(of_corners([38023.15 / 65535.0, 38023.9 / 65535.0].into_iter(), MOST_CORNERS), Some(38023));
    }
}
