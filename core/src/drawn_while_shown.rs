//! Which framebuffer holds a frame's picture when the game draws into the
//! buffer that is already on the screen.
//!
//! A frame of ours is the GE work between two flips, and normally its picture
//! is the buffer its closing flip shows: the game draws into the back buffer,
//! then flips to it. Phantasy Star Portable (2026-12-20) does it the other way
//! round: it flips first (sceDisplaySetFrameBuf, IMMEDIATE) and then draws
//! into the buffer it just put on the screen, done ~6-9 ms into its 33 ms
//! frame; then it flips to the other buffer, which the next frame draws into.
//! The PSP scans the buffer on the screen at every vblank with whatever it
//! holds then (PPSSPP sceDisplay.cpp `__DisplaySetFramebuf`: IMMEDIATE sets
//! the displayed buffer at once, and each vblank shows it as rendered), so
//! for most of the frame it shows the frame's own drawing. The closing flip's
//! buffer still holds the picture of the frame before, and the next frame
//! draws over it right after that flip.
//!
//! Shown as the closing flip's buffer, every picture came one frame late
//! (two flips behind the PSP), and the CPU-picture check (vita frame_loop
//! `shows_cpu_written_picture`) saw no draw in the shown buffer: it compared
//! Sony's picture with what the frame before had drawn. After the attract
//! movie that buffer held nothing of ours, the frame counted as a CPU-written
//! picture and wasn't drawn, so the next frame's comparison failed the same
//! way: the title menu stayed Sony's picture for good.

use core::sync::atomic::{AtomicBool, Ordering};

/// Debug `drawnshown` (1, the default): a frame that draws into the buffer
/// on the screen, and not into the one its flip shows next, shows its own
/// drawing (`picture_framebuffer`). 0: the closing flip's buffer, always.
pub static DRAWN_WHILE_SHOWN: AtomicBool = AtomicBool::new(true);

/// The framebuffer that holds the frame's picture. `flip`: the buffer the
/// flip that ends the frame shows; `flip_before`: the one the flip before it
/// showed, which was on the screen while the frame was drawn (0: unknown, a
/// dump of a frame from before the field was saved); `drawn`: the
/// framebuffers the frame's draws went into. All physical addresses.
pub fn picture_framebuffer(flip: u32, flip_before: u32, drawn: &[u32]) -> u32 {
    let draws_on_screen = flip_before != 0 && flip_before != flip && drawn.contains(&flip_before) && !drawn.contains(&flip);
    if draws_on_screen && DRAWN_WHILE_SHOWN.load(Ordering::Relaxed) {
        flip_before
    } else {
        flip
    }
}

#[cfg(test)]
mod tests {
    use super::picture_framebuffer;

    const A: u32 = 0x0400_0000;
    const B: u32 = 0x0404_4000;
    const OFFSCREEN: u32 = 0x0415_4000;

    /// Phantasy Star Portable's title (2026-12-20): flip A, draw into A,
    /// flip B; flip B, draw into B, flip A.
    #[test]
    fn a_frame_drawn_into_the_buffer_on_the_screen_shows_its_own_drawing() {
        assert_eq!(picture_framebuffer(B, A, &[A]), A);
        assert_eq!(picture_framebuffer(A, B, &[B]), B);
        assert_eq!(picture_framebuffer(B, A, &[OFFSCREEN, A]), A, "a render-to-texture target besides");
    }

    #[test]
    fn a_frame_drawn_into_the_back_buffer_shows_the_flips_buffer() {
        assert_eq!(picture_framebuffer(B, A, &[B]), B, "double buffering");
        assert_eq!(picture_framebuffer(B, A, &[A, B]), B, "draws into both: the flip's buffer as before");
        assert_eq!(picture_framebuffer(A, A, &[A]), A, "one buffer");
        assert_eq!(picture_framebuffer(B, A, &[]), B, "no draws (a movie)");
        assert_eq!(picture_framebuffer(B, A, &[OFFSCREEN]), B, "only off the screen");
    }

    #[test]
    fn without_the_flip_before_the_flips_buffer() {
        assert_eq!(picture_framebuffer(B, 0, &[A]), B, "an older dump, or the session's first frame");
    }
}
