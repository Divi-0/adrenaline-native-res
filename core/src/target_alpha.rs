//! A frame's target alpha (the PSP's stencil) that is one constant.
//!
//! A blend with a destination alpha factor makes the display keep every
//! draw's target alpha exact and blend as the GE does, in frame-read programs
//! (`blend::keep_target_alpha`, `frame::wide_variant`). Persona 2 uses such
//! factors for its glow (1 - destination alpha), but the only draws that
//! write that alpha are the full-screen clears at the frame's start, which
//! make it 0: the factor is 1 everywhere. The ritual hall took ~50 ms of GPU a
//! frame for it (2026-12-19).
//!
//! Only for frames with draws of the source factor 2 x source alpha
//! (`blend::doubles_source_alpha`), whose exact blend is the dear generic
//! program: the others' are cheap, and exact blends are closer to the PSP than
//! GXM's, which round (Persona 2's title: 0.0 levels against up to 0.9).
//!
//! The factor replaced by the constant is the GE's blend exactly: its term
//! ((2c + 1)(2f + 1)) >> 10 is c for f = 255 and 0 for f = 0 (other constants
//! have no GXM factor and are left as they are).

use crate::blend::{doubles_source_alpha, reads_destination_alpha, Factor, BLEND_ALPHA_ONLY, BLEND_ENABLED, BLEND_WRITES_ALPHA};
use crate::frame::{draw_flags, Draw, Frame, FrameVertex};
use crate::hidden_draws::{covers_screen, replaces_pixels};

/// Corners of the first clear looked at (games clear twice in a row: merged).
const MAX_CORNERS: usize = 24;

/// The target alpha every draw of `frame` sees, 0 or 255, if one of them
/// blends with it and it is the same everywhere: the frame draws into the
/// shown framebuffer only, starts with a clear of the whole screen to it, and
/// nothing after writes another or tests it (stencil). None without a draw
/// that gains by it (see above).
pub fn constant(frame: &Frame) -> Option<u8> {
    let draws = frame.draws();
    if !draws.iter().any(|draw| reads_destination_alpha(draw.blend)) || !draws.iter().any(|draw| doubles_source_alpha(draw.blend)) {
        return None;
    }
    let alpha = clears_to(frame, draws.first()?)?;
    let mut corners = [FrameVertex::default(); MAX_CORNERS];
    let mut count = 0;
    for corner in frame.draw_corners(&draws[0]) {
        *corners.get_mut(count)? = *corner;
        count += 1;
    }
    let kept = |draw: &Draw| {
        draw.framebuffer == frame.shown_framebuffer
            && frame.stencil_state_of(draw).is_none()
            && (draw.blend & BLEND_WRITES_ALPHA == 0 || clears_to(frame, draw) == Some(alpha))
    };
    (matches!(alpha, 0 | 255) && replaces_pixels(&draws[0]) && covers_screen(&corners[..count]) && draws.iter().all(kept)).then_some(alpha)
}

/// The alpha an unblended, untextured screen-space draw writes, if all its
/// vertices have one (a clear).
fn clears_to(frame: &Frame, draw: &Draw) -> Option<u8> {
    const NOT: u32 = draw_flags::TEXTURED | draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES;
    let format = (draw.flags & draw_flags::TARGET_FORMAT_MASK) >> draw_flags::TARGET_FORMAT_SHIFT;
    if draw.flags & NOT != 0
        || draw.transform != 0
        || format == draw_flags::TARGET_565 // no stencil
        || draw.blend & (BLEND_ENABLED | BLEND_ALPHA_ONLY | BLEND_WRITES_ALPHA) != BLEND_WRITES_ALPHA
    {
        return None;
    }
    let mut corners = frame.draw_corners(draw);
    let alpha = (corners.next()?.color >> 24) as u8;
    corners.all(|corner| (corner.color >> 24) as u8 == alpha).then_some(alpha)
}

/// `draw` with its destination alpha factors as the constant `alpha`
/// (`constant`) makes them; None if it has none.
pub fn resolved(draw: &Draw, alpha: Option<u8>) -> Option<Draw> {
    let alpha = alpha.filter(|_| reads_destination_alpha(draw.blend))?;
    let (zero, one) = (Factor::Zero as u32, Factor::One as u32);
    let (plain, inverse) = if alpha == 0 { (zero, one) } else { (one, zero) };
    let factor = |code: u32| match code {
        code if code == Factor::DestinationAlpha as u32 => plain,
        code if code == Factor::OneMinusDestinationAlpha as u32 => inverse,
        code => code,
    };
    let blend = draw.blend & !0xFF | factor(draw.blend & 0xF) | factor((draw.blend >> 4) & 0xF) << 4;
    Some(Draw { blend, ..*draw })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::{Blend, FixB, Premultiply, StencilState, BLEND_STENCIL_SHIFT};
    use crate::frame::new_boxed_frame;

    const SHOWN: u32 = 0x0400_0000;

    fn push(frame: &mut Frame, blend: u32, right: f32, color: u32) {
        let corner = |x: f32, y: f32| FrameVertex { x, y, w: 1.0, color, ..Default::default() };
        let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
        for at in [corner(0.0, 0.0), corner(right, 0.0), corner(0.0, 272.0), corner(0.0, 272.0), corner(right, 0.0), corner(right, 272.0)] {
            frame.add_corner(first_vertex, at).unwrap();
        }
        frame.finish_draw(Draw { first_vertex, first_index, blend, framebuffer: SHOWN, scissor_right: 479, scissor_bottom: 271, ..Default::default() });
    }

    fn glow() -> u32 {
        Blend { source: Factor::One, destination: Factor::OneMinusDestinationAlpha, ..Blend::ALPHA }.pack()
    }

    fn doubled() -> u32 {
        Blend { source: Factor::One, fix_b: Some(FixB { grey: 0, premultiply: Premultiply::DoubleSourceAlpha }), ..Blend::ALPHA }.pack()
    }

    /// A frame of a clear to `clear` (up to x = `right`), then `blends`.
    fn frame_of(clear: u32, right: f32, blends: &[u32]) -> Box<Frame> {
        let mut frame = new_boxed_frame();
        frame.shown_framebuffer = SHOWN;
        push(&mut frame, BLEND_WRITES_ALPHA, right, clear);
        blends.iter().for_each(|&blend| push(&mut frame, blend, 480.0, 0xFF80_8080));
        frame
    }

    #[test]
    fn a_cleared_alpha_nobody_writes_is_a_constant() {
        let normal = Blend::ALPHA.pack();
        assert_eq!(constant(&frame_of(0, 480.0, &[doubled(), normal, glow(), normal])), Some(0));
        assert_eq!(constant(&frame_of(0xFF00_0000, 480.0, &[glow(), doubled()])), Some(255));
        assert_eq!(constant(&frame_of(0, 480.0, &[normal, doubled()])), None, "nobody asks");
        assert_eq!(constant(&frame_of(0, 480.0, &[normal, glow()])), None, "cheap exact as it is");
        assert_eq!(constant(&frame_of(0x8000_0000, 480.0, &[glow(), doubled()])), None, "no factor for 128");
        assert_eq!(constant(&frame_of(0, 400.0, &[glow(), doubled()])), None, "a part not cleared");
        assert_eq!(constant(&frame_of(0, 480.0, &[normal | BLEND_WRITES_ALPHA, glow(), doubled()])), None, "written after");
        let mut other = frame_of(0, 480.0, &[glow(), doubled()]);
        other.shown_framebuffer = 0x0408_8000;
        assert_eq!(constant(&other), None, "another framebuffer's");
        let mut stencil = frame_of(0, 480.0, &[glow() | 1 << BLEND_STENCIL_SHIFT, doubled()]);
        (stencil.stencil_states[0], stencil.stencil_state_count) = (StencilState(0), 1);
        assert_eq!(constant(&stencil), None, "a stencil state");
    }

    #[test]
    fn the_constant_takes_the_place_of_the_destination_alpha_factors() {
        let draw = Draw { blend: glow(), ..Default::default() };
        let factors = |alpha| resolved(&draw, Some(alpha)).map(|draw| (draw.blend & 0xF, (draw.blend >> 4) & 0xF, draw.blend & !0xFF));
        assert_eq!(factors(0), Some((1, 1, draw.blend & !0xFF)));
        assert_eq!(factors(255), Some((1, 0, draw.blend & !0xFF)));
        assert!(resolved(&draw, None).is_none());
        assert!(resolved(&Draw { blend: Blend::ALPHA.pack(), ..Default::default() }, Some(0)).is_none());
        for c in 0..=255 {
            assert_eq!((crate::frame::ge_blend_term(c, 255), crate::frame::ge_blend_term(c, 0)), (c, 0), "the GE's terms");
        }
    }
}
