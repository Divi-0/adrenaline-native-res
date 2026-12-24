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

/// What a raw draw's matrices alone say of how it lies on the screen: asked
/// two or three times a draw, and the same for every draw of an object (a
/// 3D scene has ~6 draws an object), so the display keeps the last one's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Look {
    /// `faces_screen`.
    pub faces: bool,
    /// `constant_w` of the camera's projection.
    pub constant_w: bool,
}

impl Look {
    pub fn of(transform: &RawTransform, camera: &RawCamera) -> Look {
        Look { faces: faces_screen(transform, camera), constant_w: constant_w(&camera.projection) }
    }
}

/// True if clip w is one number whatever the position: an orthographic
/// projection, by rows or by columns.
pub fn constant_w(m: &[[f32; 4]; 4]) -> bool {
    (m[0][3] == 0.0 && m[1][3] == 0.0 && m[2][3] == 0.0) || (m[3][0] == 0.0 && m[3][1] == 0.0 && m[3][2] == 0.0)
}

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
    // Most draws don't, and w along model x or y says so: with a projection
    // whose w row takes view z alone, view z along them (a term of 0 x a
    // finite number is 0, of a NaN or an infinity a NaN: not facing either).
    let w = &camera.projection[3];
    if w[0] == 0.0 && w[1] == 0.0 {
        let (view, world) = (&camera.view[2], &transform.world);
        if (0..2).any(|column| w[2] * (view[0] * world[0][column] + view[1] * world[1][column] + view[2] * world[2][column]) != 0.0) {
            return false;
        }
    }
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

/// Whether a layer that faces the screen (`faces_screen`) is turned on it, or
/// skewed: clip x depends on its model y, or y on x. (Not its z: a projection
/// may shift the layers sideways by their depth, as Phantasy Star Portable's
/// does; each is upright all the same.) Products of exact zeros only.
pub fn turned(transform: &RawTransform, camera: &RawCamera) -> bool {
    let depends = |row: usize, column: usize| {
        let through = |k: usize| (0..3).map(|r| (camera.view[k][r] * transform.world[r][column]).abs()).sum::<f32>();
        (0..3).any(|k| camera.projection[row][k] != 0.0 && through(k) != 0.0)
    };
    depends(0, 1) || depends(1, 0)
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

    /// The early "no" says no only where the whole product does: matrices of
    /// zeros, ones, small and huge numbers, infinities and NaNs.
    #[test]
    fn the_early_no_agrees_with_the_whole_product() {
        let whole = |transform: &RawTransform, camera: &RawCamera| {
            (0..2).all(|column| {
                let view: [f32; 3] = core::array::from_fn(|r| (0..3).map(|k| camera.view[r][k] * transform.world[k][column]).fold(-0.0, |a, b| a + b));
                [2, 3].iter().all(|&row| (0..3).map(|k| camera.projection[row][k] * view[k]).fold(-0.0, |a, b| a + b) == 0.0)
            })
        };
        let values = [0.0, 0.0, 0.0, 0.0, -0.0, 1.0, -1.0, 0.6, -0.8, 1e-30, 1e30, f32::INFINITY, f32::NAN];
        let mut seed = 0x9E37_79B9u32;
        let mut value = |most: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            values[(seed >> 5) as usize % most]
        };
        let mut facing = 0;
        for round in 0..200_000 {
            let most = if round % 4 == 0 { values.len() } else { 7 };
            let mut camera = RawCamera::default();
            camera.view.iter_mut().chain(&mut camera.projection).flatten().for_each(|number| *number = value(most));
            let transform = world(core::array::from_fn(|_| core::array::from_fn(|_| value(most))));
            assert_eq!(faces_screen(&transform, &camera), whole(&transform, &camera), "{:?} {:?} {:?}", transform.world, camera.view, camera.projection);
            facing += faces_screen(&transform, &camera) as u32;
        }
        assert!(facing > 1_000, "{facing}");
    }
}
