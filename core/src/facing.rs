//! Raw draws whose layers face the screen.
//!
//! The Vita's GPU clips a triangle that reaches past a band around the
//! screen (in clip space), and a clipped triangle's depth can come out one
//! float step off its corners' common depth. A game that stacks layers at
//! one depth with "or equal" tests and depth writes then loses a later
//! layer wherever an earlier clipped one stored the other float: tile-shaped
//! holes (the PSP compares 16-bit depths, where the two tie, and its GE does
//! not clip at such a band). The renderer widens the band by scaling clip
//! x and y down and the viewport up by the same power of two (vita draw.rs
//! `RAW_CLIP_SPREAD`): the same pixels, fewer clips.
//!
//! How far that may go differs by draw. A layer that faces the screen has
//! one w at every corner, so drawing it whole instead of clipped changes no
//! colour or texture coordinate, only which float its depth lands on.
//! A triangle seen in perspective (w varies) is interpolated anew when it
//! is no longer clipped, and its texels move by a level here and there
//! (Mototrax's title, the dirt wall at the left: ~12,000 PSP pixels, 0.05
//! to 0.08 levels farther from Sony's picture at spreads 8 and 16 than at
//! 4, 2026-12-21). So draws that face the screen (`faces_screen`) take a
//! spread of their own. A band too wide doesn't help either: what the GPU
//! no longer clips it has to rasterize, and corners ~2,000 Vita pixels or
//! more out came out wrong (Phantasy Star Portable's beam, not drawn at
//! all with 8 or 16).

use crate::frame::{RawCamera, RawTransform};

/// True if the clip z and w of a raw draw's vertices (projection x view x
/// world) don't depend on their model x and y: every model plane z = c is
/// one depth at one w on the screen, a layer facing the screen. Turns about
/// the screen's axis keep it; a world or camera turned any other way, or a
/// NaN, doesn't. Exact zeros only: a matrix that is nearly but not quite
/// facing keeps the other raw draws' spread.
///
/// Phantasy Star Portable's title draws every layer (the backdrop, the
/// ring, the beam that sweeps over it after the logo's flash) at model z
/// -79 with identity world and view matrices and a perspective projection.
pub fn faces_screen(transform: &RawTransform, camera: &RawCamera) -> bool {
    // view x world, rows x, y, z over the model's (x, y, z, 1); only the
    // x and y columns matter.
    let mut view_world = [[0.0f32; 2]; 3];
    for (out, view) in view_world.iter_mut().zip(&camera.view) {
        for (column, value) in out.iter_mut().enumerate() {
            *value = view[0] * transform.world[0][column] + view[1] * transform.world[1][column] + view[2] * transform.world[2][column];
        }
    }
    // Projection rows z and w over the view position.
    [camera.projection[2], camera.projection[3]].iter().all(|projection| {
        (0..2).all(|column| {
            projection[0] * view_world[0][column] + projection[1] * view_world[1][column] + projection[2] * view_world[2][column] == 0.0
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

    /// Phantasy Star Portable's title camera (a dump of the logo's beam,
    /// 2026-12-21): identity view, its perspective projection by rows.
    fn title_camera() -> RawCamera {
        RawCamera {
            view: IDENTITY,
            projection: [
                [1.3684082, 0.0, 0.0, 0.0],
                [0.0, 2.414856, 0.0, 0.0],
                [0.0, 0.0, -3.3333898e-5, -1.0000305],
                [0.0, 0.0, -1.0, 0.0],
            ],
            ..RawCamera::default()
        }
    }

    fn world(world: [[f32; 4]; 3]) -> RawTransform {
        RawTransform { world, ..RawTransform::default() }
    }

    #[test]
    fn the_title_layers_face_the_screen() {
        assert!(faces_screen(&world(IDENTITY), &title_camera()));
        // Moved and scaled: still facing.
        assert!(faces_screen(&world([[2.0, 0.0, 0.0, 30.0], [0.0, 0.5, 0.0, -4.0], [0.0, 0.0, 1.0, -79.0]]), &title_camera()));
    }

    #[test]
    fn a_layer_turned_about_the_screens_axis_still_faces_it() {
        let (s, c) = (0.6f32, 0.8f32);
        assert!(faces_screen(&world([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]), &title_camera()));
        // The camera turned the same way.
        let camera = RawCamera { view: [[c, s, 0.0, 0.0], [-s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], ..title_camera() };
        assert!(faces_screen(&world(IDENTITY), &camera));
    }

    #[test]
    fn a_wall_seen_in_perspective_does_not() {
        let (s, c) = (0.6f32, 0.8f32);
        // Turned about y: its depth and w vary along model x.
        assert!(!faces_screen(&world([[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0]]), &title_camera()));
        // Tilted about x: along model y.
        assert!(!faces_screen(&world([[1.0, 0.0, 0.0, 0.0], [0.0, c, -s, 0.0], [0.0, s, c, 0.0]]), &title_camera()));
        // The camera tilted instead.
        let camera = RawCamera { view: [[1.0, 0.0, 0.0, 0.0], [0.0, c, s, 0.0], [0.0, -s, c, 0.0]], ..title_camera() };
        assert!(!faces_screen(&world(IDENTITY), &camera));
    }

    #[test]
    fn a_projection_that_mixes_x_into_depth_does_not() {
        let mut camera = title_camera();
        camera.projection[2][0] = 0.001;
        assert!(!faces_screen(&world(IDENTITY), &camera));
        let mut camera = title_camera();
        camera.projection[3][1] = 0.001;
        assert!(!faces_screen(&world(IDENTITY), &camera));
    }

    #[test]
    fn nan_does_not_face() {
        let mut nan = IDENTITY;
        nan[2][0] = f32::NAN;
        assert!(!faces_screen(&world(nan), &title_camera()));
    }
}
