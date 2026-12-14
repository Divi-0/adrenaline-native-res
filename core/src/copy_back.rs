//! A framebuffer the game copies to RAM with its own CPU, then draws with as
//! a texture.
//!
//! Kenka Bancho's fight afterimage (special moves, big knock-downs): each
//! frame the GE draws a 256x256 trail picture as 565 into VRAM 0x04000000
//! (FRAMEBUFFER_WIDTH 256), its first draws reading the RAM copy of the last
//! frame's trail at alpha 0xEF; the list then pauses (SIGNAL PAUSE), the
//! game's CPU copies the 128 KiB to RAM (0x0942xxxx, varies per boot) and
//! continues the list, whose later draws stretch that copy over the screen.
//! On the PSP the copy holds the trail. Sony's emulator writes the GE's
//! picture back to VRAM lazily, so its copy holds older 8888 bytes read as
//! 565: red and yellow grain all over the screen (Sony's picture has it,
//! PPSSPP's hasn't: PPSSPP turns the copy into a framebuffer of its own,
//! FramebufferManagerCommon::NotifyFramebufferCopy). We sampled the same RAM
//! and drew the same grain.
//!
//! So the trail's run of draws is drawn into a framebuffer at the copy's
//! address (`apply`): the display gives it an off-screen target (core
//! offscreen.rs) and the draws reading the copy read our picture. Draws
//! that read it before the run ends (the run's own feedback draw, and
//! draws earlier in the frame) read the copy of the frame before: they get
//! a second texture, marked `texture_flags::PREVIOUS`, which the display
//! reads from the target's picture of the last frame. On the PSP the run's
//! bytes also stay in the framebuffer, under the scene drawn there next as
//! 8888; that scene blends at alpha 254 over them (+-1 level, rows 0-63 at
//! FRAMEBUFFER_WIDTH 512): left out with the run, the framebuffer keeps its
//! clear colour there, as it does in the rows below on the PSP.

use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{draw_flags, test_flags, texture_flags, Draw, Frame, FrameVertex, TextureDescriptor, MAX_TEXTURES};
use crate::memory::{fold_vram_mirror, physical};

/// Debug switch `copyback` (1, the default): `apply` runs at each frame's
/// end. 0: the run is drawn into its framebuffer and the copy's RAM bytes
/// are the texture, as before 2026-12-09.
pub static COPY_BACK: AtomicBool = AtomicBool::new(true);

/// What `find` found: the run of draws the game copies, and the frame's
/// texture of the copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub run: Range<usize>,
    pub texture: usize,
}

fn in_vram(address: u32) -> bool {
    (0x0400_0000..0x0480_0000).contains(&fold_vram_mirror(physical(address)))
}

fn in_ram(address: u32) -> bool {
    (0x0800_0000..0x0C00_0000).contains(&physical(address))
}

/// The draw's 16-bit target format as a texture format (0 = 565, 1 = 5551,
/// 2 = 4444); None for 8888.
fn target_texture_format(draw: &Draw) -> Option<u8> {
    match (draw.flags & draw_flags::TARGET_FORMAT_MASK) >> draw_flags::TARGET_FORMAT_SHIFT {
        0 => None,
        target => Some(target as u8 - 1),
    }
}

/// A texture that can be the CPU copy of a 16-bit framebuffer: linear rows
/// as wide as its buffer, 16-bit colours, in RAM.
fn copy_like(texture: &TextureDescriptor) -> bool {
    texture.swizzled == 0 && texture.format <= 2 && texture.buffer_width == texture.width as u32 && in_ram(texture.address)
}

fn samples(draw: &Draw, textures: &[TextureDescriptor], address: u32) -> bool {
    draw.flags & draw_flags::TEXTURED != 0 && textures.get(draw.texture as usize).is_some_and(|texture| texture.address == address)
}

/// The frame's run of 16-bit draws into a VRAM framebuffer that the game
/// copies to RAM, and the texture of that copy: a RAM texture in the run's
/// format, as wide as its buffer (the framebuffer's rows), covering every
/// draw of the run (scissor), read by a draw of the run (the feedback of
/// the frame before) and by a draw before or after it (the picture: after
/// the run it reads this frame's copy, before it the last frame's, when the
/// frame's flip walked on into the next list's run). The run: consecutive
/// draws into one framebuffer in that format, the first such run only.
/// None if the frame has none.
pub fn find(draws: &[Draw], textures: &[TextureDescriptor]) -> Option<Found> {
    // Cheap first: most frames have no such texture at all.
    if !textures.iter().any(copy_like) {
        return None;
    }
    let mut start = 0;
    while start < draws.len() {
        let first = &draws[start];
        let format = target_texture_format(first);
        let mut end = start + 1;
        while draws.get(end).is_some_and(|draw| draw.framebuffer == first.framebuffer && target_texture_format(draw) == format) {
            end += 1;
        }
        if let Some(format) = format.filter(|_| in_vram(first.framebuffer)) {
            let run = &draws[start..end];
            let found = run.iter().filter(|draw| draw.flags & draw_flags::TEXTURED != 0).find_map(|draw| {
                let index = draw.texture as usize;
                let texture = textures.get(index)?;
                // The texture's own words before any look at other draws: this
                // is asked for every draw of every 16-bit run, and each look
                // goes over the frame's draws. With those first, Need for
                // Speed's 760 draws cost the capture 6.5 ms a frame.
                if !copy_like(texture) || texture.format != format {
                    return None;
                }
                let covers = run.iter().all(|draw| {
                    (draw.scissor_right as u32) < texture.width as u32 && (draw.scissor_bottom as u32) < texture.height as u32
                });
                let read_outside = |draws: &[Draw]| draws.iter().any(|draw| samples(draw, textures, texture.address));
                (covers && (read_outside(&draws[..start]) || read_outside(&draws[end..]))).then_some(index)
            });
            if let Some(texture) = found {
                return Some(Found { run: start..end, texture });
            }
        }
        start = end;
    }
    None
}

/// The depth the PSP's depth buffer holds where the run of `found` begins:
/// the last clear before it (a depth-writing draw with the test "always",
/// into any framebuffer: the depth buffer is one), its depth. None if no
/// draw before the run clears depth. The display's off-screen scene starts
/// with it: on the PSP the run tests against what that clear left.
pub fn start_depth(draws: &[Draw], vertices: &[FrameVertex], run_start: usize) -> Option<f32> {
    let clears = |draw: &&Draw| {
        draw.tests & test_flags::DEPTH_TEST != 0
            && draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0
            && (draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 0xF == 1
            && draw.transform == 0
            && draw.flags & draw_flags::RAW_VERTICES == 0
    };
    let clear = draws[..run_start.min(draws.len())].iter().rev().find(clears)?;
    vertices.get(clear.first_vertex as usize).map(|vertex| vertex.z)
}

/// Draws `find`'s run into a framebuffer at the copy's address and gives
/// the draws reading the copy before the run's end a texture of their own,
/// marked `texture_flags::PREVIOUS` (module docs). Notes the copy's address
/// and the run's start depth in `frame.copy_back`. False (nothing changed)
/// if the frame has no such run, `on` is false or the frame has no room
/// for one more texture.
pub fn apply(frame: &mut Frame, on: bool) -> bool {
    frame.copy_back = CopyBack::NONE;
    if !on {
        return false;
    }
    let Some(Found { run, texture }) = find(frame.draws(), frame.textures()) else {
        return false;
    };
    let count = frame.texture_count as usize;
    if count >= MAX_TEXTURES {
        return false;
    }
    let copy = frame.textures[texture];
    let previous = count;
    frame.textures[previous] = TextureDescriptor { flags: copy.flags | texture_flags::PREVIOUS, ..copy };
    frame.texture_levels[previous] = frame.texture_levels[texture];
    frame.texture_samples[previous] = frame.texture_samples[texture];
    frame.texture_samples[MAX_TEXTURES + previous] = frame.texture_samples[MAX_TEXTURES + texture];
    frame.texture_count += 1;
    let depth = start_depth(frame.draws(), &frame.vertices[..frame.vertex_count as usize], run.start);
    let draw_count = frame.draw_count as usize;
    let (draws, textures) = (&mut frame.draws[..draw_count], &frame.textures[..count]);
    for (index, draw) in draws.iter_mut().enumerate() {
        if index < run.end && samples(draw, textures, copy.address) {
            draw.texture = previous as u32;
        }
        if run.contains(&index) {
            draw.framebuffer = copy.address;
        }
    }
    frame.copy_back = CopyBack { address: copy.address, start_depth: depth.unwrap_or(f32::NAN), run_start: run.start as u32, run_end: run.end as u32 };
    true
}

/// `apply`'s result in the frame (`Frame::copy_back`): the copy's address
/// (0: none), the depth the run starts with (NaN: unknown), its draws.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopyBack {
    pub address: u32,
    pub start_depth: f32,
    pub run_start: u32,
    pub run_end: u32,
}

impl CopyBack {
    pub const NONE: CopyBack = CopyBack { address: 0, start_depth: f32::NAN, run_start: 0, run_end: 0 };
}

impl Default for CopyBack {
    fn default() -> Self {
        CopyBack::NONE
    }
}

/// The display's key for the target holding the copy at `address` as the
/// frame before drew it (`texture_flags::PREVIOUS`): the copy's address in
/// the PSP's uncached mirror, never a framebuffer the GE draws into.
pub fn previous_key(address: u32) -> u32 {
    physical(address) | 0x4000_0000
}

/// `COPY_BACK`'s value.
pub fn enabled() -> bool {
    COPY_BACK.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::new_boxed_frame;
    use crate::texture::format;

    const SCREEN: u32 = 0x0400_0000;
    const COPY: u32 = 0x0943_A080;
    const TRAIL_565: u32 = draw_flags::TARGET_565 << draw_flags::TARGET_FORMAT_SHIFT;

    fn copy_texture() -> TextureDescriptor {
        TextureDescriptor { address: COPY, buffer_width: 256, width: 256, height: 256, format: format::BGR5650, swizzled: 0, ..Default::default() }
    }

    fn other_texture() -> TextureDescriptor {
        TextureDescriptor { address: 0x092B_0D80, buffer_width: 128, width: 128, height: 128, format: format::CLUT8, swizzled: 1, ..Default::default() }
    }

    fn draw(flags: u32, texture: u32, scissor: (u16, u16)) -> Draw {
        Draw {
            framebuffer: SCREEN,
            flags,
            texture,
            scissor_right: scissor.0,
            scissor_bottom: scissor.1,
            ..Default::default()
        }
    }

    const FULL: (u16, u16) = (479, 271);
    const TRAIL: (u16, u16) = (255, 255);
    const CLEAR_TESTS: u32 = test_flags::DEPTH_TEST | (1 << test_flags::DEPTH_FUNCTION_SHIFT);

    /// Kenka Bancho's afterimage frame (tests/dumps/kb_ULUS10442/afterimage.bin):
    /// an 8888 clear of the screen, the 565 trail pass (black quad, the
    /// copy at alpha 0xEF, the characters, a depth clear), then the scene
    /// into the same framebuffer as 8888 with the copy stretched over it.
    fn afterimage() -> (Vec<Draw>, Vec<TextureDescriptor>) {
        let textured = draw_flags::TEXTURED;
        let draws = vec![
            Draw { tests: CLEAR_TESTS, ..draw(draw_flags::RECTANGLES, 0, FULL) },
            draw(TRAIL_565 | draw_flags::RECTANGLES, 0, TRAIL),
            draw(TRAIL_565 | textured, 0, TRAIL),
            draw(TRAIL_565 | textured, 1, TRAIL),
            draw(TRAIL_565 | draw_flags::RECTANGLES, 0, TRAIL),
            draw(textured, 1, FULL),
            draw(textured, 0, FULL),
            draw(textured, 1, FULL),
        ];
        (draws, vec![copy_texture(), other_texture()])
    }

    #[test]
    fn the_trail_run_and_its_copy_are_found() {
        let (draws, textures) = afterimage();
        assert_eq!(find(&draws, &textures), Some(Found { run: 1..5, texture: 0 }));
    }

    #[test]
    fn not_without_the_signs_of_a_copy() {
        let (draws, textures) = afterimage();
        // Read only by the run: the copy isn't this frame's picture.
        assert_eq!(find(&draws[..6], &textures), None);
        // The texture swizzled, in VRAM, of another format or narrower rows.
        for changed in [
            TextureDescriptor { swizzled: 1, ..copy_texture() },
            TextureDescriptor { address: 0x0410_0000, ..copy_texture() },
            TextureDescriptor { format: format::ABGR8888, ..copy_texture() },
            TextureDescriptor { buffer_width: 512, ..copy_texture() },
        ] {
            assert_eq!(find(&draws, &[changed, other_texture()]), None, "{changed:?}");
        }
        // A run draw outside the copy's 256x256.
        let mut wide = draws.clone();
        wide[3].scissor_right = 479;
        assert_eq!(find(&wide, &textures), None);
        // An 8888 run reading it (the scene's own draws) is no copied run.
        let mut plain = draws.clone();
        plain[1..5].iter_mut().for_each(|draw| draw.flags &= !draw_flags::TARGET_FORMAT_MASK);
        assert_eq!(find(&plain, &textures), None);
    }

    fn frame_of(draws: &[Draw], textures: &[TextureDescriptor]) -> Box<Frame> {
        let mut frame = new_boxed_frame();
        frame.draws[..draws.len()].copy_from_slice(draws);
        frame.draw_count = draws.len() as u32;
        frame.textures[..textures.len()].copy_from_slice(textures);
        frame.texture_count = textures.len() as u32;
        frame.texture_samples[0] = 0x1234_5678;
        frame.vertex_count = 1;
        frame.vertices[0].z = 0.25;
        frame
    }

    /// The run draws into a framebuffer at the copy (an off-screen target
    /// on the display), the reads before its end (the feedback) take the
    /// copy of the frame before, the scene's read this frame's; nothing else
    /// changes.
    #[test]
    fn the_run_draws_into_the_copy_and_earlier_reads_take_the_previous_one() {
        let (draws, textures) = afterimage();
        let mut frame = frame_of(&draws, &textures);
        assert!(apply(&mut frame, true));
        let framebuffers: Vec<u32> = frame.draws().iter().map(|draw| draw.framebuffer).collect();
        assert_eq!(framebuffers, [SCREEN, COPY, COPY, COPY, COPY, SCREEN, SCREEN, SCREEN]);
        let texture_of: Vec<u32> = frame.draws().iter().map(|draw| draw.texture).collect();
        assert_eq!(texture_of, [0, 0, 2, 1, 0, 1, 0, 1], "draw 2 reads the previous copy; draw 1 and 4 are untextured");
        assert_eq!(frame.textures().len(), 3);
        assert_eq!(frame.textures()[2], TextureDescriptor { flags: texture_flags::PREVIOUS, ..copy_texture() });
        assert_eq!(frame.textures()[0], copy_texture());
        assert_eq!(frame.texture_samples[2], 0x1234_5678);
        assert_eq!(frame.copy_back, CopyBack { address: COPY, start_depth: 0.25, run_start: 1, run_end: 5 });
    }

    /// The special move's frames (logs/kb/red3.bin): the flip walked on into
    /// the next list, so the scene comes first (its overlay reads the copy
    /// of the trail the frame before drew) and the next trail last.
    #[test]
    fn a_read_before_the_run_takes_the_previous_copy() {
        let (mut draws, textures) = afterimage();
        let scene: Vec<Draw> = draws.drain(5..).map(|draw| Draw { framebuffer: 0x0408_8000, ..draw }).collect();
        let draws: Vec<Draw> = scene.into_iter().chain(draws).collect();
        assert_eq!(find(&draws, &textures), Some(Found { run: 4..8, texture: 0 }));
        let mut frame = frame_of(&draws, &textures);
        assert!(apply(&mut frame, true));
        let texture_of: Vec<u32> = frame.draws().iter().map(|draw| draw.texture).collect();
        assert_eq!(texture_of, [1, 2, 1, 0, 0, 2, 1, 0], "the overlay and the feedback read the previous copy");
        assert_eq!(frame.copy_back.run_start, 4);
        assert_eq!(frame.copy_back.start_depth, 0.25, "the clear at draw 3");
        let mut no_clear = frame_of(&draws, &textures);
        no_clear.draws[3].tests = 0;
        assert!(apply(&mut no_clear, true));
        assert!(no_clear.copy_back.start_depth.is_nan(), "no clear before the run");
    }

    #[test]
    fn switched_off_or_full_nothing_changes() {
        let (draws, textures) = afterimage();
        let mut frame = frame_of(&draws, &textures);
        assert!(!apply(&mut frame, false));
        assert_eq!(frame.draws(), &draws[..]);
        assert_eq!(frame.textures(), &textures[..]);
        let mut full = frame_of(&draws, &textures);
        full.texture_count = MAX_TEXTURES as u32;
        assert!(!apply(&mut full, true));
        assert_eq!(full.draws(), &draws[..]);
    }

    /// `find` as it was before its conditions were put in order of their
    /// cost (2026-12-14): the reference for what it finds.
    fn find_all_conditions(draws: &[Draw], textures: &[TextureDescriptor]) -> Option<Found> {
        let mut start = 0;
        while start < draws.len() {
            let first = &draws[start];
            let format = target_texture_format(first);
            let mut end = start + 1;
            while draws.get(end).is_some_and(|draw| draw.framebuffer == first.framebuffer && target_texture_format(draw) == format) {
                end += 1;
            }
            if let Some(format) = format.filter(|_| in_vram(first.framebuffer)) {
                let run = &draws[start..end];
                let found = run.iter().filter(|draw| draw.flags & draw_flags::TEXTURED != 0).find_map(|draw| {
                    let index = draw.texture as usize;
                    let texture = textures.get(index)?;
                    let covers = run.iter().all(|draw| {
                        (draw.scissor_right as u32) < texture.width as u32 && (draw.scissor_bottom as u32) < texture.height as u32
                    });
                    let read_outside = |draws: &[Draw]| draws.iter().any(|draw| samples(draw, textures, texture.address));
                    let read_elsewhere = read_outside(&draws[..start]) || read_outside(&draws[end..]);
                    (copy_like(texture) && texture.format == format && covers && read_elsewhere).then_some(index)
                });
                if let Some(texture) = found {
                    return Some(Found { run: start..end, texture });
                }
            }
            start = end;
        }
        None
    }

    /// Small random frames, every condition met and missed often.
    #[test]
    fn the_order_of_the_conditions_changes_nothing_found() {
        let mut seed = 5u32;
        let mut next = |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 12) % below
        };
        let (mut found, mut none) = (0, 0);
        for _ in 0..20_000 {
            let textures: Vec<TextureDescriptor> = (0..3)
                .map(|_| TextureDescriptor {
                    address: [COPY, COPY + 0x2_0000, SCREEN][next(3) as usize],
                    format: next(3) as u8,
                    width: 256,
                    height: 256,
                    buffer_width: if next(4) == 0 { 512 } else { 256 },
                    swizzled: (next(4) == 0) as _,
                    ..Default::default()
                })
                .collect();
            let draws: Vec<Draw> = (0..1 + next(7))
                .map(|_| Draw {
                    framebuffer: [SCREEN, SCREEN, 0x0404_4000, COPY][next(4) as usize],
                    flags: if next(4) == 0 { 0 } else { draw_flags::TEXTURED } | next(3) << draw_flags::TARGET_FORMAT_SHIFT,
                    // (One more than there are: a texture the frame had no room for.)
                    texture: next(4),
                    scissor_right: if next(6) == 0 { 479 } else { 255 },
                    scissor_bottom: 255,
                    ..Default::default()
                })
                .collect();
            let result = find(&draws, &textures);
            assert_eq!(result, find_all_conditions(&draws, &textures));
            if result.is_some() { found += 1 } else { none += 1 }
        }
        assert!(found > 500 && none > 500, "found {found}, none {none}");
    }
}
