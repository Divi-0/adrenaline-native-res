//! Draws whose texture lies on the PSP's pixel grid one texel to one pixel
//! (HUDs, menus, text): on the PSP each pixel samples its texel's centre,
//! so the GE's bilinear filter returns the texel itself and the picture is
//! crisp. At 2x our pixels sample a quarter texel off the centres and the
//! filter mixes in the neighbours: smooth, but one-texel details (Kenka
//! Bancho's dark flame outlines in its HUD) come out paler than the PSP's
//! (2026-11-28: the fireball strip 5.8/7.5/4.6 abs against the PSP's picture
//! at 2x, 3.0/3.0/2.4 sampled at the PSP's own pixel centres). Such draws are
//! drawn with the nearest texel instead, which at 2x gives the PSP's
//! picture, each texel a 2x2 block.
//!
//! The test (`samples_texel_centres`): every triangle maps screen to texels
//! by a unit scale per axis (mirrored allowed, no rotation, no perspective),
//! with the PSP's pixel centres at most `CENTRE_TOLERANCE` from texel
//! centres. Used by the Vita's draw (debug `texelgrid`) and the replay.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{draw_flags, Draw, Frame, FrameVertex};

/// Draws on the texel grid take the nearest texel (debug `texelgrid`,
/// default on); off: their own filter, as before 2026-11-28.
pub static TEXEL_GRID: AtomicBool = AtomicBool::new(true);

/// The most triangle corners looked at; bigger draws keep their filter (the
/// test runs for every draw drawn, on the display thread).
pub const MAX_CORNERS: usize = 96;

/// How far a PSP pixel centre may lie from a texel centre, in texels: the
/// GE places vertices on a 1/16 pixel grid.
pub const CENTRE_TOLERANCE: f32 = 1.0 / 16.0;

/// Slack of the unit scale (texels per pixel) and of w's constancy.
const SCALE_TOLERANCE: f32 = 1.0 / 1024.0;

/// Whether `draw` (textured, linear filter, no mip levels) samples its
/// texture one texel per PSP pixel at the texel centres in every triangle,
/// and has at most `MAX_CORNERS` corners (`screen_corners`). False with the
/// switch off.
pub fn samples_texel_centres(frame: &Frame, draw: &Draw) -> bool {
    let wanted = draw_flags::TEXTURED | draw_flags::LINEAR_FILTER;
    if !TEXEL_GRID.load(Ordering::Relaxed) || draw.flags & wanted != wanted || draw.flags & draw_flags::MIPS != 0 {
        return false;
    }
    // Perspective draws (most 3D draws) fail without a vertex decoded: the
    // test runs on the display thread for every textured draw drawn.
    if !affine(frame, draw) {
        return false;
    }
    let Some(texture) = frame.textures().get(draw.texture as usize) else {
        return false;
    };
    let size = (texture.width as f32, texture.height as f32);
    let mut corners = frame.screen_corners(draw);
    let mut seen = 0;
    let mut any = false;
    while let (Some(a), Some(b), Some(c)) = (corners.next(), corners.next(), corners.next()) {
        seen += 3;
        if seen > MAX_CORNERS {
            return false;
        }
        match on_texel_grid([&a, &b, &c], size) {
            Some(true) => any = true,
            Some(false) => return false,
            None => {} // no area: draws nothing
        }
    }
    any
}

/// Whether the draw's w is the same for every vertex: through mode, or a
/// projection (raw draws) or whole transform (GPU-transformed ones) whose w
/// doesn't depend on x, y, z, in either matrix layout (orthographic: HUDs).
fn affine(frame: &Frame, draw: &Draw) -> bool {
    let constant_w = |m: &[[f32; 4]; 4]| (m[0][3] == 0.0 && m[1][3] == 0.0 && m[2][3] == 0.0) || (m[3][0] == 0.0 && m[3][1] == 0.0 && m[3][2] == 0.0);
    if draw.flags & draw_flags::RAW_VERTICES != 0 {
        return frame.raw_transform_of(draw).is_some_and(|(_, camera)| constant_w(&camera.projection));
    }
    frame.transform_of(draw).is_none_or(|transform| constant_w(&transform.rows))
}

/// One triangle: `Some(true)` if it lies on the texel grid, `None` if it
/// has (almost) no area.
pub fn on_texel_grid(corners: [&FrameVertex; 3], (width, height): (f32, f32)) -> Option<bool> {
    let [a, b, c] = corners;
    let w = a.w;
    if (b.w - w).abs() > SCALE_TOLERANCE * w.abs() || (c.w - w).abs() > SCALE_TOLERANCE * w.abs() {
        return Some(false);
    }
    let (e1, e2) = ((b.x - a.x, b.y - a.y), (c.x - a.x, c.y - a.y));
    let det = e1.0 * e2.1 - e1.1 * e2.0;
    if det.abs() < 0.25 {
        return None;
    }
    let texel = |v: &FrameVertex| (v.u * width, v.v * height);
    let (ta, tb, tc) = (texel(a), texel(b), texel(c));
    let (t1, t2) = ((tb.0 - ta.0, tb.1 - ta.1), (tc.0 - ta.0, tc.1 - ta.1));
    // texels = M x pixels: M = [t1 t2] x inverse([e1 e2]).
    let m00 = (t1.0 * e2.1 - t2.0 * e1.1) / det;
    let m01 = (t2.0 * e1.0 - t1.0 * e2.0) / det;
    let m10 = (t1.1 * e2.1 - t2.1 * e1.1) / det;
    let m11 = (t2.1 * e1.0 - t1.1 * e2.0) / det;
    let unit = |m: f32| (m.abs() - 1.0).abs() <= SCALE_TOLERANCE;
    if !unit(m00) || !unit(m11) || m01.abs() > SCALE_TOLERANCE || m10.abs() > SCALE_TOLERANCE {
        return Some(false);
    }
    // Pixel centre x + 0.5 lands on texel m00 (x + 0.5) + offset: a texel
    // centre (k + 0.5) when the offset (with m00 = +-1) is a whole number.
    let centred = |offset: f32| (offset - crate::ge_math::floor(offset + 0.5)).abs() <= CENTRE_TOLERANCE;
    let offset_u = ta.0 - m00.signum() * a.x;
    let offset_v = ta.1 - m11.signum() * a.y;
    Some(centred(offset_u) && centred(offset_v))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corner(x: f32, y: f32, u: f32, v: f32) -> FrameVertex {
        FrameVertex { x, y, z: 0.5, w: 1.0, u, v, color: 0xFFFF_FFFF, fog: 1.0 }
    }

    #[test]
    fn a_sprite_one_texel_per_pixel_lies_on_the_grid() {
        // Kenka Bancho's fireball: x 133.98 (the GE's 1/16 grid) .. 165.98,
        // u 96 .. 128 texels of a 128-wide texture.
        let (a, b, c) = (corner(133.98163, 30.9816, 0.75, 0.0), corner(165.98114, 30.9816, 1.0, 0.0), corner(133.98163, 74.98093, 0.75, 0.6875));
        assert_eq!(on_texel_grid([&a, &b, &c], (128.0, 64.0)), Some(true));
        // Mirrored along u is still one texel per pixel.
        let b = corner(165.98114, 30.9816, 0.5, 0.0);
        assert_eq!(on_texel_grid([&a, &b, &c], (128.0, 64.0)), Some(true));
    }

    #[test]
    fn scaled_offset_or_perspective_triangles_keep_their_filter() {
        let a = corner(10.0, 10.0, 0.0, 0.0);
        // Two texels per pixel.
        assert_eq!(on_texel_grid([&a, &corner(42.0, 10.0, 0.5, 0.0), &corner(10.0, 42.0, 0.0, 1.0)], (32.0, 64.0)), Some(false));
        // Half a texel off the centres: the PSP mixes two texels there.
        let half = corner(10.5, 10.0, 0.0, 0.0);
        assert_eq!(on_texel_grid([&half, &corner(42.5, 10.0, 0.5, 0.0), &corner(10.5, 42.0, 0.0, 0.5)], (64.0, 64.0)), Some(false));
        // Different w: perspective.
        let mut far = corner(42.0, 10.0, 0.5, 0.0);
        far.w = 2.0;
        assert_eq!(on_texel_grid([&a, &far, &corner(10.0, 42.0, 0.0, 0.5)], (64.0, 64.0)), Some(false));
        // Rotated by 90 degrees.
        assert_eq!(on_texel_grid([&a, &corner(42.0, 10.0, 0.0, 0.5), &corner(10.0, 42.0, 0.5, 0.0)], (64.0, 64.0)), Some(false));
        // No area.
        assert_eq!(on_texel_grid([&a, &a, &corner(10.0, 42.0, 0.0, 0.5)], (64.0, 64.0)), None);
    }
}
