//! The GE's scissor, exact on the Vita.
//!
//! The GE draws only the pixels inside its scissor rectangle (SCISSOR1 /
//! SCISSOR2, inclusive PSP pixels). GXM's only per-draw scissor, the region
//! clip (`sceGxmSetRegionClip`), works per tile of 32 x 32 target pixels: a
//! rectangle whose edge lies inside a tile opens the whole tile, so a draw
//! spills up to 31 pixels past the PSP's scissor (Kenka Bancho's MOVES
//! screen: a floor glow under a scissor from x 280, PSP pixels, drew from
//! 272: target pixels 544..559 of the tile 544..575).
//!
//! Where an edge is off a tile, the vertex programs clip the geometry
//! itself: four user clip distances (Cg CLP0..CLP3), one per edge, which the
//! GPU clips at exactly (a device probe, 2026-12-06: every pixel whose
//! centre lies inside drawn, none outside, with perspective corners too).
//! They are formed from the vertex's PSP pixel position times w (X, Y, W),
//! linear in clip space as the clipper needs:
//!
//! `d = (X, Y, -X, -Y) + W * k`
//!
//! with `k` = (-left, -top, right + 1, bottom + 1) for an exact rectangle,
//! and `k` = 2^24 on every edge where the region clip is exact already
//! (nothing in front of the camera that far off the screen: nothing
//! clipped). Only some vertex programs have them (memory: the textured, 3D,
//! raw sprite, generic raw and point-light raw ones); draw.rs gives a draw
//! under such a scissor one of those.

use core::sync::atomic::{AtomicBool, Ordering};

/// The scissor clipped exactly where the region clip isn't (debug
/// `exactscissor 1`, the default); off: the region clip alone, as before
/// 2026-12-06.
pub static EXACT: AtomicBool = AtomicBool::new(true);

/// GXM's region clip granularity in target pixels.
pub const TILE: u32 = 32;

/// A clip slot's `k`, as the vertex programs read it (uniform buffer 1).
pub type ClipPlanes = [f32; 4];

/// Nothing clipped: every edge 2^24 pixels out.
pub const NO_CLIP: ClipPlanes = [16_777_216.0; 4];

/// Whether the region clip over target pixels `left..=right` x
/// `top..=bottom` (surface `width` x `height`) clips at exactly those
/// edges: each edge on a tile boundary or at the surface's own edge, where
/// nothing lies beyond.
pub fn region_clip_exact(left: u32, top: u32, right: u32, bottom: u32, width: u32, height: u32) -> bool {
    left % TILE == 0 && top % TILE == 0 && ((right + 1) % TILE == 0 || right + 1 >= width) && ((bottom + 1) % TILE == 0 || bottom + 1 >= height)
}

/// The clip distances' vectors for a PSP scissor (`psp`: left, top, right,
/// bottom, inclusive PSP pixels) whose region clip over target pixels
/// `left..=right` x `top..=bottom` (surface `width` x `height`, the same
/// rectangle at the target's scale and origin) isn't exact; None where it is
/// (or with `EXACT` off).
pub fn clip_planes(psp: [u32; 4], target: [u32; 4], width: u32, height: u32) -> Option<ClipPlanes> {
    if !EXACT.load(Ordering::Relaxed) || region_clip_exact(target[0], target[1], target[2], target[3], width, height) {
        return None;
    }
    let [left, top, right, bottom] = psp.map(|edge| edge as f32);
    Some([-left, -top, right + 1.0, bottom + 1.0])
}

/// The four distances of a vertex at PSP pixels (x, y) with w, as the
/// vertex programs form them.
#[cfg(test)]
fn distances(planes: &ClipPlanes, x: f32, y: f32, w: f32) -> [f32; 4] {
    let (big_x, big_y) = (x * w, y * w);
    let signed = [big_x, big_y, -big_x, -big_y];
    core::array::from_fn(|i| signed[i] + w * planes[i])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The target rectangle of a PSP scissor at 2x (display targets).
    fn at_2x(psp: [u32; 4]) -> [u32; 4] {
        [psp[0] * 2, psp[1] * 2, psp[2] * 2 + 1, psp[3] * 2 + 1]
    }

    #[test]
    fn full_screen_and_tile_edges_need_no_planes() {
        assert_eq!(clip_planes([0, 0, 479, 271], at_2x([0, 0, 479, 271]), 960, 544), None);
        // 16 PSP pixels = 32 target pixels: on tile boundaries.
        assert_eq!(clip_planes([16, 32, 463, 255], at_2x([16, 32, 463, 255]), 960, 544), None);
        // Past the surface's edge nothing is drawn anyway.
        assert_eq!(clip_planes([0, 0, 1023, 1023], [0, 0, 959, 543], 960, 544), None);
    }

    /// Kenka Bancho's MOVES screen: the floor glow's scissor 280,144-479,271.
    /// The region clip opens 544..575 for an edge at 560 (left).
    #[test]
    fn moves_screen_scissor_gets_exact_planes() {
        let psp = [280, 144, 479, 271];
        assert!(!region_clip_exact(560, 288, 959, 543, 960, 544));
        let planes = clip_planes(psp, at_2x(psp), 960, 544).expect("planes");
        // Inside at the edge pixel's centre, outside one pixel left of it.
        assert!(distances(&planes, 280.25, 200.0, 1.0)[0] > 0.0);
        assert!(distances(&planes, 279.75, 200.0, 1.0)[0] < 0.0);
        // The right and bottom edges are exclusive at right + 1, bottom + 1.
        assert!(distances(&planes, 479.75, 271.75, 1.0).iter().all(|&d| d > 0.0));
        assert!(distances(&planes, 300.0, 272.25, 1.0)[3] < 0.0);
        // Times w: the same signs with perspective (w 7.5).
        assert!(distances(&planes, 279.75, 200.0, 7.5)[0] < 0.0);
        assert!(distances(&planes, 280.25, 200.0, 7.5)[0] > 0.0);
    }

    #[test]
    fn off_screen_targets_have_their_own_tiles() {
        // 1:1 off-screen target 256 x 256: x 280 PSP is 280 target pixels, off a tile.
        let psp = [8, 0, 255, 255];
        assert!(clip_planes(psp, [8, 0, 255, 255], 256, 256).is_some());
        assert_eq!(clip_planes([32, 64, 255, 255], [32, 64, 255, 255], 256, 256), None);
    }

    #[test]
    fn no_clip_keeps_every_distance_positive_in_front_of_the_camera() {
        // w <= 0 is behind the camera: the GPU clips that away anyway.
        for (x, y, w) in [(0.0, 0.0, 1.0), (-5000.0, 9000.0, 0.01), (-1.0e6, 1.0e6, 30.0), (480.0, 272.0, 1.0e-4)] {
            assert!(distances(&NO_CLIP, x, y, w).iter().all(|&d| d > 0.0), "{x} {y} {w}");
        }
    }
}
