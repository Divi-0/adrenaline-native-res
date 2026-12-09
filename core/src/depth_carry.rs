//! The PSP's depth buffer is memory: what a frame's last clear left there
//! is still there when the next frame draws.
//!
//! Kenka Bancho's special moves: the frame's flip walks on into the next
//! list (GE PAUSE), so the frame clears the depth of the buffer it shows
//! next at its end, and the next frame's scene draws with "greater or equal"
//! against that clear without a clear of its own. Our scenes started from
//! GXM's background depth 1: every depth-tested draw of the scene failed, and
//! the special move showed the trail and the HUD on black (hidden under the
//! grain of the trail's RAM copy, core copy_back, until 2026-12-09).
//!
//! So the capture works out the depth each frame leaves (`end_depth`): one
//! value everywhere after a full-screen clear, unless a later draw writes
//! other depths that no later clear to that value covers; the frame after
//! starts with it (`Frame::start_depth`), and the
//! display's first scene of the shown framebuffer starts there. One depth
//! buffer for all framebuffers, as the game's: the depth buffer address
//! (ZBP) isn't followed.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{draw_flags, test_flags, Draw, FrameVertex};

/// Debug switch `depthcarry` (1, the default): each frame starts with the
/// depth the frame before left (`Frame::start_depth`). 0: unknown (NaN), the
/// display's scenes start at depth 1, as before 2026-12-09.
pub static DEPTH_CARRY: AtomicBool = AtomicBool::new(true);

/// `DEPTH_CARRY`'s value.
pub fn enabled() -> bool {
    DEPTH_CARRY.load(Ordering::Relaxed)
}

/// A box in PSP pixels, inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Box {
    left: u16,
    top: u16,
    right: u16,
    bottom: u16,
}

impl Box {
    fn of(draw: &Draw) -> Box {
        Box { left: draw.scissor_left, top: draw.scissor_top, right: draw.scissor_right, bottom: draw.scissor_bottom }
    }

    fn contains(self, other: Box) -> bool {
        self.left <= other.left && self.top <= other.top && self.right >= other.right && self.bottom >= other.bottom
    }
}

/// The whole PSP screen.
const SCREEN: Box = Box { left: 0, top: 0, right: 479, bottom: 271 };

/// The one depth `draw` writes everywhere it draws, if it is a clear: the
/// test "always" with depth writes, screen-space corners all at one depth.
fn clear_depth(draw: &Draw, vertices: &[FrameVertex]) -> Option<f32> {
    if (draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 0xF != 1 || draw.transform != 0 || draw.flags & draw_flags::RAW_VERTICES != 0 {
        return None;
    }
    let corners = vertices.get(draw.first_vertex as usize..(draw.first_vertex + draw.vertex_count) as usize)?;
    let first = corners.first()?.z;
    corners.iter().all(|vertex| vertex.z == first).then_some(first)
}

/// The depth the depth buffer holds everywhere after `draws` (NaN: not one
/// value, or unknown), from `start` (the same before them). Read from the
/// end, so a frame that ends with depth-writing geometry stops at its last
/// such draw (the HUD after it writes no depth): a pass over every draw
/// costs the capture thread a cache miss per draw. Partial clears after the
/// last full-screen one must clear to its depth, and every other depth
/// write after it must lie inside one of them.
pub fn end_depth(draws: &[Draw], vertices: &[FrameVertex], start: f32) -> f32 {
    /// Partial clears followed; more: unknown.
    const MAX_CLEARS: usize = 4;
    let mut clears = [(0.0f32, SCREEN); MAX_CLEARS];
    let mut clear_count = 0;
    // The depth every partial clear seen so far wrote, if one.
    let mut cleared: Option<f32> = None;
    for draw in draws.iter().rev() {
        if draw.tests & test_flags::DEPTH_TEST == 0 || draw.tests & test_flags::DEPTH_WRITE_DISABLED != 0 {
            continue;
        }
        let area = Box::of(draw);
        match clear_depth(draw, vertices) {
            Some(depth) if area.contains(SCREEN) => {
                return if cleared.map_or(true, |value| value == depth) { depth } else { f32::NAN };
            }
            Some(depth) => {
                if cleared.is_some_and(|value| value != depth) || clear_count == MAX_CLEARS {
                    return f32::NAN;
                }
                cleared = Some(depth);
                clears[clear_count] = (depth, area);
                clear_count += 1;
            }
            None => {
                // Other depths, unless a later clear wrote over them.
                if !clears[..clear_count].iter().any(|&(_, over)| over.contains(area)) {
                    return f32::NAN;
                }
            }
        }
    }
    if cleared.map_or(true, |value| value == start) {
        start
    } else {
        f32::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALWAYS_WRITE: u32 = test_flags::DEPTH_TEST | (1 << test_flags::DEPTH_FUNCTION_SHIFT);
    const GEQUAL_WRITE: u32 = test_flags::DEPTH_TEST | (7 << test_flags::DEPTH_FUNCTION_SHIFT);

    fn draw(tests: u32, first_vertex: u32, right: u16, bottom: u16) -> Draw {
        Draw { tests, first_vertex, vertex_count: 2, scissor_right: right, scissor_bottom: bottom, ..Default::default() }
    }

    fn corners(depths: &[f32]) -> Vec<FrameVertex> {
        depths.iter().map(|&z| FrameVertex { z, ..Default::default() }).collect()
    }

    /// Kenka Bancho's special-move frame (logs/kb/red3.bin): the scene, a
    /// full-screen clear of the next buffer to 0, the trail's characters
    /// (256x256) and the trail's depth clear to 0 over them.
    #[test]
    fn a_clear_that_covers_what_was_drawn_since_leaves_one_depth() {
        let vertices = corners(&[0.0, 0.0, 0.3, 0.2, 0.0, 0.0, 0.5, 0.5]);
        let draws = [
            draw(GEQUAL_WRITE, 2, 479, 271), // the scene
            draw(ALWAYS_WRITE, 0, 479, 271), // the next buffer's clear
            draw(GEQUAL_WRITE, 2, 255, 255), // the trail's characters
            draw(ALWAYS_WRITE, 4, 255, 255), // the trail's depth clear
        ];
        assert_eq!(end_depth(&draws, &vertices, f32::NAN), 0.0);
        assert!(end_depth(&draws[..3], &vertices, f32::NAN).is_nan(), "the characters' depths left");
        assert!(end_depth(&draws[..1], &vertices, 0.0).is_nan(), "the scene's depths");
        // Without writes the depth stays as it was.
        let no_write = Draw { tests: GEQUAL_WRITE | test_flags::DEPTH_WRITE_DISABLED, ..draws[0] };
        assert_eq!(end_depth(&[no_write], &vertices, 0.25), 0.25);
        // A smaller clear to another depth, or one not covering them, leaves no one depth.
        let other = draw(ALWAYS_WRITE, 6, 255, 255);
        assert!(end_depth(&[draws[1], other], &vertices, f32::NAN).is_nan());
        let small = draw(ALWAYS_WRITE, 4, 127, 127);
        assert!(end_depth(&[draws[1], draws[2], small], &vertices, f32::NAN).is_nan());
        // An "always" draw whose corners differ is no clear.
        let sloped = draw(ALWAYS_WRITE, 2, 479, 271);
        assert!(end_depth(&[sloped], &vertices, 0.0).is_nan());
    }
}
