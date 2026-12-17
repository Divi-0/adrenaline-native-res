//! A glow buffer that carries its picture from frame to frame, when the
//! display draws only some of the game's frames.
//!
//! Need for Speed Underground Rivals' race keeps its lamps' and tail lights'
//! glow in an off-screen framebuffer (0x040cc000) it never clears: every
//! frame it takes a constant (130, 120, 80) off it, then adds this frame's
//! light sprites, then adds the buffer onto the screen. So on the PSP a lamp
//! pulls a short streak behind it: where it was one frame ago there is
//! 220 - 130 left, two frames ago nothing. Our display draws the newest
//! recorded frame, ~11 of the race's 30 a second (it is GPU-bound), and the
//! frames in between never ran their pass: the buffer was faded once where
//! the PSP fades it three times, and the sprites in between were missing. The
//! lamp had a detached ghost where it was three frames ago instead of a
//! streak (Vita against Sony's same frame, 2026-12-12).
//!
//! Every frame is recorded, so each takes the sprites of the `PASSES` frames
//! before it along (`History::frame_done`): their corners worked out when
//! their own recording ended (the game rewrites the raw vertices), stored
//! after the frame's own draws, corners and indices, where only
//! `Frame::missed_draws` reaches them. Before the frame's own sprites the
//! display draws what it missed (`Feedback::plan`): per frame the sprites,
//! then the fade, oldest first, the GE's order (the frame's own fade, at
//! its start, is the first of them).
//!
//! The buffer's own picture is kept: where a lamp hardly moves, its core
//! gains 150 - 130 a frame and takes a dozen frames to fill up. So a frame
//! drawn again (paused, held) doesn't run its pass a second time.
//!
//! With the sprites goes where they are (`Feedback::lit`): the buffer is
//! black but for their tiles, where its add onto the screen takes a shorter
//! program (core `lit_tiles`).

use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::blend::{Equation, Factor, BLEND_ENABLED};
use crate::frame::{draw_flags, test_flags, Draw, Frame, FrameVertex, TextureDescriptor, MAX_DRAWS, MAX_INDICES, MAX_VERTICES, NO_RING_INDICES};
use crate::lit_tiles::{Tiles, SHIFT};
use crate::memory::fold_vram_mirror;
use crate::offscreen::reads_framebuffer;

/// Debug `missedpasses` (1, the default): the passes of frames the display
/// didn't draw are drawn with the next. 0: left out, as before 2026-12-12.
/// Only what is drawn (`Feedback::plan`): the frames hold them either way.
pub static MISSED_PASSES: AtomicBool = AtomicBool::new(true);

/// Frames before this one whose sprites it takes along.
pub const PASSES: usize = 3;
/// Missed passes drawn at most.
const MOST_PASSES: usize = 8;

/// What is kept of one frame's pass: sprite draws, the triangle corners that
/// show something and their vertices, each once (NFS: 2 draws, a few lamps of
/// 6 corners, 4 vertices). A pass with more isn't kept. 3 x 2.7 KiB: the
/// Vita's main memory is short (MTX's race).
const KEPT_DRAWS: usize = 4;
const KEPT_CORNERS: usize = 102;
const KEPT_VERTICES: usize = 68;

/// A frame's feedback buffer (`Frame::feedback`); `framebuffer` 0: none.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Feedback {
    pub framebuffer: u32,
    /// The draw that fades the whole buffer.
    pub fade: u32,
    /// The frame's own sprites, draws `sprites..sprites_end` (may be none:
    /// then `fade + 1`, where they would come).
    pub sprites: u32,
    pub sprites_end: u32,
    /// The sprites of the frames before (oldest first), draws
    /// `missed[i]..missed[i + 1]`, after the frame's own draws
    /// (`Frame::missed_draws`).
    pub missed: [u32; PASSES + 1],
    /// The colour the fade takes off.
    pub fade_color: u32,
    /// The first draw that adds the buffer onto the screen, each pixel where it
    /// is in the buffer (`adds_one_to_one`); 0: none.
    pub onto: u32,
    /// The tiles whose samples may see the sprites of each of `missed`,
    /// then of the frame's own.
    pub lit: [Tiles; PASSES + 1],
}

/// What the display does with a frame's glow buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// Draws the frame's pass, before its sprites those of this many frames
    /// before it (`Feedback::passes`).
    Draw { missed: usize },
    /// The same into an emptied buffer: nothing to go on from.
    Anew,
    /// Leaves the buffer as it is: it holds this frame's pass already.
    Keep,
}

impl Plan {
    /// `Plan::Draw`'s number.
    pub fn missed(self) -> usize {
        match self {
            Plan::Draw { missed } => missed,
            Plan::Anew => PASSES,
            Plan::Keep => 0,
        }
    }
}

impl Feedback {
    pub const NONE: Feedback = Feedback { framebuffer: 0, fade: 0, sprites: 0, sprites_end: 0, missed: [0; PASSES + 1], fade_color: 0, onto: 0, lit: [Tiles::NONE; PASSES + 1] };

    /// What to do for frame `number` when the buffer holds the picture
    /// frame `held` left in it (None: none, or an outdated one).
    pub fn plan(&self, held: Option<u32>, number: u32) -> Plan {
        if self.framebuffer == 0 || !MISSED_PASSES.load(Ordering::Relaxed) {
            return Plan::Draw { missed: 0 };
        }
        match held {
            Some(held) if held == number => Plan::Keep,
            Some(held) if held < number => Plan::Draw { missed: ((number - held - 1) as usize).min(MOST_PASSES) },
            _ => Plan::Anew,
        }
    }

    /// The draws of the last `missed` frames' passes, oldest first: indices
    /// into `Frame::with_missed_draws`, and their tiles. Those older than the
    /// `PASSES` kept take the oldest one's sprites, the nearest known.
    pub fn passes(&self, missed: usize) -> impl Iterator<Item = (Range<usize>, &Tiles)> + '_ {
        (1..=missed).rev().map(|age| PASSES - age.min(PASSES)).map(|i| (self.missed[i] as usize..self.missed[i + 1] as usize, &self.lit[i]))
    }

    /// The tiles of the frame's own sprites.
    pub fn own_lit(&self) -> &Tiles {
        &self.lit[PASSES]
    }

    /// Where in a run of draws `range` the missed passes belong, if there.
    pub fn place_in(&self, range: &Range<usize>) -> Option<usize> {
        let at = self.sprites as usize;
        let inside = if self.sprites < self.sprites_end { range.contains(&at) } else { range.contains(&(self.fade as usize)) };
        (self.framebuffer != 0 && inside).then_some(at)
    }

    /// Where a scene of the buffer drawing the run `range` of `draws` (and
    /// the passes of `missed` frames before, drawn with the frame's own
    /// sprites) may test depth: the tiles of those sprites, if they are the
    /// only draws of the run that test it (`offscreen::reads_depth`); else
    /// all. Such a scene starts with the screen's depth filled in (shared
    /// depth: NFS's lamps hidden behind the car); elsewhere no draw of it
    /// reads that depth, and the scene keeps none (`depthtiles`).
    pub fn depth_tiles(&self, draws: &[Draw], range: Range<usize>, missed: usize) -> Tiles {
        let sprites = self.sprites as usize..self.sprites_end as usize;
        let Some(run) = draws.get(range.clone()) else {
            return Tiles::ALL;
        };
        let others_test = run.iter().zip(range).any(|(draw, at)| !sprites.contains(&at) && crate::offscreen::reads_depth(core::slice::from_ref(draw)));
        if self.framebuffer == 0 || others_test || !DEPTH_TILES.load(Ordering::Relaxed) {
            return Tiles::ALL;
        }
        let mut tiles = *self.own_lit();
        for (_, lit) in self.passes(missed) {
            tiles.add(lit);
        }
        tiles
    }
}

/// Debug `depthtiles` (1, the default): a scene of the glow buffer gets the
/// screen's depth only in the tiles its sprites may reach
/// (`Feedback::depth_tiles`); 0: in the whole buffer.
pub static DEPTH_TILES: AtomicBool = AtomicBool::new(true);

/// A blend without scales or fixed factors.
fn is_blend(packed: u32, equation: Equation, source: Option<Factor>, destination: Factor) -> bool {
    packed & BLEND_ENABLED != 0
        && (packed >> 8) & 7 == equation as u32
        && source.is_none_or(|source| packed & 0xF == source as u32)
        && (packed >> 4) & 0xF == destination as u32
        && packed & crate::blend::BLEND_FIX_B_ALPHA == 0
}

fn writes_depth(draw: &Draw) -> bool {
    draw.tests & test_flags::DEPTH_TEST != 0 && draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0
}

/// Whether `draw` takes one colour off every pixel of the screen's size.
fn fades_all(frame: &Frame, draw: &Draw) -> bool {
    let screen_space = draw_flags::TEXTURED | draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES;
    let always = draw.tests & test_flags::DEPTH_TEST == 0 || (draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 0xF == 1;
    let other_tests = test_flags::STENCIL_TEST | test_flags::LOGIC_OP | test_flags::COLOR_TEST;
    if draw.flags & screen_space != 0
        || draw.transform != 0
        || !is_blend(draw.blend, Equation::ReverseSubtract, Some(Factor::One), Factor::One)
        || !always
        || writes_depth(draw)
        || draw.tests & other_tests != 0
        || (draw.scissor_left, draw.scissor_top) != (0, 0)
        || draw.scissor_right < 479
        || draw.scissor_bottom < 271
    {
        return false;
    }
    let first = draw.first_vertex as usize;
    let Some(corners) = frame.vertices().get(first..first + draw.vertex_count as usize).filter(|corners| !corners.is_empty()) else {
        return false;
    };
    let (mut left, mut top, mut right, mut bottom) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for corner in corners {
        (left, top) = (left.min(corner.x), top.min(corner.y));
        (right, bottom) = (right.max(corner.x), bottom.max(corner.y));
    }
    corners.iter().all(|corner| corner.color == corners[0].color) && left <= 0.0 && top <= 0.0 && right >= 480.0 && bottom >= 272.0
}

/// A textured draw that only adds to the buffer.
fn is_sprite(draw: &Draw, textures: &[TextureDescriptor], framebuffer: u32, shown: u32) -> bool {
    draw.flags & draw_flags::TEXTURED != 0
        && is_blend(draw.blend, Equation::Add, None, Factor::One)
        && !writes_depth(draw)
        && textures.get(draw.texture as usize).is_some_and(|texture| !reads_framebuffer(texture, framebuffer) && !reads_framebuffer(texture, shown))
}

/// The frame's feedback buffer (`missed` still empty): an off-screen
/// framebuffer it samples, whose first draw fades it whole and whose others,
/// one run of them, add sprites.
pub fn find(frame: &Frame) -> Option<Feedback> {
    let (draws, textures, shown) = (frame.draws(), frame.textures(), frame.shown_framebuffer);
    // Cheap first: most frames sample no other framebuffer's memory. The
    // draws are looked through only for textures that can be one.
    let candidates = textures.iter().filter(|texture| {
        let address = fold_vram_mirror(texture.address);
        texture.swizzled == 0 && texture.format <= 3 && (0x0400_0000..0x0480_0000).contains(&address) && texture.buffer_width >= 480 && !reads_framebuffer(texture, shown)
    });
    for texture in candidates {
        let Some(fade) = draws.iter().position(|draw| draw.framebuffer != shown && reads_framebuffer(texture, draw.framebuffer)) else {
            continue;
        };
        let framebuffer = draws[fade].framebuffer;
        if !fades_all(frame, &draws[fade]) {
            continue;
        }
        let rest = || draws.iter().enumerate().skip(fade + 1).filter(|(_, draw)| draw.framebuffer == framebuffer);
        let sprites = rest().next().map_or(fade + 1, |(index, _)| index);
        let sprites_end = rest().last().map_or(sprites, |(index, _)| index + 1);
        let one_run = rest().count() == sprites_end - sprites;
        // Read before the sprites are in: those reads would see the missed passes late.
        let read_early = draws[..sprites].iter().any(|draw| {
            draw.flags & draw_flags::TEXTURED != 0 && textures.get(draw.texture as usize).is_some_and(|texture| reads_framebuffer(texture, framebuffer))
        });
        if one_run && !read_early && rest().all(|(_, draw)| is_sprite(draw, textures, framebuffer, shown)) {
            let onto = draws.iter().enumerate().skip(sprites_end).find(|(_, draw)| {
                draw.framebuffer == shown
                    && draw.flags & draw_flags::TEXTURED != 0
                    && textures.get(draw.texture as usize).is_some_and(|texture| reads_framebuffer(texture, framebuffer))
            });
            return Some(Feedback {
                framebuffer,
                fade: fade as u32,
                sprites: sprites as u32,
                sprites_end: sprites_end as u32,
                fade_color: frame.vertices()[draws[fade].first_vertex as usize].color,
                onto: onto.filter(|(_, draw)| fold_vram_mirror(textures[draw.texture as usize].address) == framebuffer && adds_one_to_one(frame, draw)).map_or(0, |(index, _)| index as u32),
                ..Feedback::NONE
            });
        }
    }
    None
}

/// Whether `draw` only adds its texture's texels to the target, each corner
/// within `lit_tiles::SHIFT` of its place in the texture, without perspective: a
/// black texel adds 0.
fn adds_one_to_one(frame: &Frame, draw: &Draw) -> bool {
    let tests = test_flags::ALPHA_TEST | test_flags::STENCIL_TEST | test_flags::LOGIC_OP | test_flags::COLOR_TEST;
    if !is_blend(draw.blend, Equation::Add, None, Factor::One) || draw.tests & tests != 0 || draw.flags & draw_flags::FOG != 0 || writes_depth(draw) {
        return false;
    }
    let texture = &frame.textures()[draw.texture as usize];
    let (width, height) = (texture.width as f32, texture.height as f32);
    let mut first_w = None;
    triangles_of(frame, draw, &mut |triangle| {
        let in_place = |corner: &FrameVertex| {
            let w = *first_w.get_or_insert(corner.w);
            (corner.u * width - corner.x).abs() <= SHIFT && (corner.v * height - corner.y).abs() <= SHIFT && (corner.w - w).abs() <= w.abs() / 1024.0
        };
        triangle.iter().all(in_place).then_some(())
    }) == Some(None)
}

/// The sprites one frame added, in screen space.
struct Pass {
    frame_number: u32,
    /// 0: nothing kept here.
    framebuffer: u32,
    draw_count: usize,
    corner_count: usize,
    vertex_count: usize,
    /// Screen-space draws: their corners from `first_index` of `corners`,
    /// which number the vertices from `first_vertex`.
    draws: [Draw; KEPT_DRAWS],
    textures: [TextureDescriptor; KEPT_DRAWS],
    corners: [u8; KEPT_CORNERS],
    vertices: [FrameVertex; KEPT_VERTICES],
    /// The tiles whose samples may see them.
    lit: Tiles,
}

impl Pass {
    const EMPTY: Pass = Pass {
        frame_number: 0,
        framebuffer: 0,
        draw_count: 0,
        corner_count: 0,
        vertex_count: 0,
        // Safe: plain integers and floats.
        draws: unsafe { core::mem::zeroed() },
        textures: unsafe { core::mem::zeroed() },
        corners: [0; KEPT_CORNERS],
        vertices: unsafe { core::mem::zeroed() },
        lit: Tiles::NONE,
    };

    /// Adds a triangle to the draw whose vertices start at `first`, unless
    /// it shows nothing: outside the screen, or black (it adds 0). None: no room.
    fn add_triangle(&mut self, first: usize, triangle: &[FrameVertex; 3]) -> Option<()> {
        let outside = |past: &dyn Fn(&FrameVertex) -> bool| triangle.iter().all(past);
        if outside(&|v| v.x < 0.0)
            || outside(&|v| v.y < 0.0)
            || outside(&|v| v.x > 480.0)
            || outside(&|v| v.y > 272.0)
            || outside(&|v| v.color & 0x00FF_FFFF == 0)
        {
            return Some(());
        }
        let edge = |of: fn(&FrameVertex) -> f32, most: fn(f32, f32) -> f32| most(most(of(&triangle[0]), of(&triangle[1])), of(&triangle[2]));
        self.lit.add_box([edge(|v| v.x, f32::min), edge(|v| v.y, f32::min), edge(|v| v.x, f32::max), edge(|v| v.y, f32::max)]);
        for corner in triangle {
            let known = self.vertices[first..self.vertex_count].iter().position(|vertex| vertex == corner);
            let number = match known {
                Some(number) => number,
                None => {
                    *self.vertices.get_mut(self.vertex_count)? = *corner;
                    self.vertex_count += 1;
                    self.vertex_count - 1 - first
                }
            };
            *self.corners.get_mut(self.corner_count)? = number as u8;
            self.corner_count += 1;
        }
        Some(())
    }

    /// Keeps `frame`'s sprites; `framebuffer` stays 0 where one can't be
    /// kept (too many, vertices not readable), all tiles marked.
    fn keep(&mut self, frame: &Frame, feedback: &Feedback) {
        self.frame_number = frame.frame_number;
        (self.framebuffer, self.draw_count, self.corner_count, self.vertex_count) = (0, 0, 0, 0);
        self.lit = Tiles::NONE;
        let sprites = &frame.draws()[feedback.sprites as usize..feedback.sprites_end as usize];
        if sprites.len() > KEPT_DRAWS {
            self.lit = Tiles::ALL;
            return;
        }
        for draw in sprites {
            let (first_vertex, first_index) = (self.vertex_count, self.corner_count);
            match triangles_of(frame, draw, &mut |triangle| self.add_triangle(first_vertex, triangle)) {
                Some(None) => {}
                // The GPU, which draws this frame's own, may show more of
                // them: those next to the camera that the GE throws away, as
                // far as its own cut at the near plane reaches (a lamp the
                // camera passes; all tiles until 2026-12-17).
                Some(Some(more)) => self.lit.add_box(more),
                None => {
                    self.lit = Tiles::ALL;
                    return;
                }
            }
            if self.corner_count == first_index {
                continue;
            }
            let raw = draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM | draw_flags::RAW_SPRITES | draw_flags::INDEX_RUNS | draw_flags::CACHED_VERTICES;
            self.draws[self.draw_count] = Draw {
                first_vertex: first_vertex as u32,
                vertex_count: (self.vertex_count - first_vertex) as u32,
                first_index: first_index as u32,
                index_count: (self.corner_count - first_index) as u32,
                flags: draw.flags & !raw,
                transform: 0,
                vertex_format: 0,
                raw_colors: 0,
                bones: 0,
                ..*draw
            };
            self.textures[self.draw_count] = frame.textures()[draw.texture as usize];
            self.draw_count += 1;
        }
        self.framebuffer = feedback.framebuffer;
    }

    /// Writes the sprites after everything `frame` holds, if there is room;
    /// `draws`: how many draws lie there by now.
    fn write(&self, frame: &mut Frame, draws: &mut usize) {
        let (vertices, indices) = (frame.vertex_count as usize, frame.index_count as usize);
        if vertices + self.vertex_count > MAX_VERTICES || indices + self.corner_count > MAX_INDICES || *draws + self.draw_count > MAX_DRAWS {
            return;
        }
        frame.vertices[vertices..vertices + self.vertex_count].copy_from_slice(&self.vertices[..self.vertex_count]);
        for (index, &corner) in frame.indices[indices..].iter_mut().zip(&self.corners[..self.corner_count]) {
            *index = corner as u16;
        }
        for (draw, texture) in self.draws[..self.draw_count].iter().zip(&self.textures) {
            // The same picture in this frame's table (its palette may have
            // another place there). Gone with its last sprite: left out.
            let same = |other: &TextureDescriptor| {
                (other.address, other.width, other.height, other.format, other.flags) == (texture.address, texture.width, texture.height, texture.format, texture.flags)
            };
            let Some(texture) = frame.textures().iter().position(same) else {
                continue;
            };
            frame.draws[*draws] = Draw {
                first_vertex: draw.first_vertex + vertices as u32,
                first_index: draw.first_index + indices as u32,
                texture: texture as u32,
                ..*draw
            };
            frame.draw_ring_index[*draws] = NO_RING_INDICES;
            *draws += 1;
        }
        frame.vertex_count += self.vertex_count as u32;
        frame.index_count += self.corner_count as u32;
    }
}

/// Hands `take` the triangles of `draw` in screen space, raw or so already;
/// and whether those are all the GPU may show: Some(None), or else the box
/// (left, top, right, bottom; PSP pixels) of what more it may show
/// (`RawCorners::left_out`, `left_out_box`). None: another kind, raw vertices
/// left in PSP RAM (big static ones: no sprites, `raw_arena::ListData`), or
/// `take` gave None.
#[inline(never)]
fn triangles_of(frame: &Frame, draw: &Draw, take: &mut dyn FnMut(&[FrameVertex; 3]) -> Option<()>) -> Option<Option<[f32; 4]>> {
    if draw.flags & (draw_flags::CACHED_VERTICES | draw_flags::RAW_SPRITES | draw_flags::RAW_PSP_RAM) != 0 {
        return None;
    }
    let mut indices = Frame::corners_of_stored(draw, frame.stored_indices(draw)?);
    if draw.flags & draw_flags::RAW_VERTICES == 0 {
        let vertices = frame.vertices().get(draw.first_vertex as usize..).filter(|_| draw.transform == 0)?;
        while let (Some(a), Some(b), Some(c)) = (indices.next(), indices.next(), indices.next()) {
            take(&[*vertices.get(a as usize)?, *vertices.get(b as usize)?, *vertices.get(c as usize)?])?;
        }
        return Some(None);
    }
    let (transform, camera) = frame.raw_transform_of(draw)?;
    let colors = frame.raw_colors_of(draw).copied().unwrap_or_default();
    let mut corners = crate::raw_vertex::RawCorners::new(frame, draw.first_vertex, draw.vertex_format, (*transform, *camera), colors, frame.bones_of(draw), indices, false);
    while let Some(a) = corners.next() {
        take(&[a, corners.next()?, corners.next()?])?;
    }
    Some(corners.left_out.then_some(corners.left_out_box))
}

/// The last `PASSES` frames' sprites (in `Capture`).
pub struct History {
    passes: [Pass; PASSES],
    /// Where the next goes.
    next: usize,
}

impl Default for History {
    fn default() -> Self {
        Self::new()
    }
}

impl History {
    pub const fn new() -> History {
        History { passes: [Pass::EMPTY; PASSES], next: 0 }
    }

    /// The frames before are no longer this game's past (the game was started anew).
    pub fn forget(&mut self) {
        self.passes.iter_mut().for_each(|pass| pass.framebuffer = 0);
    }

    /// `frame` is recorded: notes its feedback buffer with the sprites of
    /// the frames before in it, and keeps its own for the next ones.
    #[inline(never)]
    pub fn frame_done(&mut self, frame: &mut Frame) {
        frame.feedback = Feedback::NONE;
        let Some(mut feedback) = find(frame) else {
            return;
        };
        let mut draws = frame.draw_count as usize;
        for i in 0..PASSES {
            feedback.missed[i] = draws as u32;
            let number = frame.frame_number.wrapping_sub((PASSES - i) as u32);
            // Not kept, or no room: its fade alone.
            if let Some(pass) = self.passes.iter().find(|pass| pass.framebuffer == feedback.framebuffer && pass.frame_number == number) {
                pass.write(frame, &mut draws);
                feedback.lit[i] = pass.lit;
            }
        }
        feedback.missed[PASSES] = draws as u32;
        self.passes[self.next].keep(frame, &feedback);
        feedback.lit[PASSES] = self.passes[self.next].lit;
        self.next = (self.next + 1) % PASSES;
        frame.feedback = feedback;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::new_boxed_frame;

    const SCREEN: u32 = 0x0400_0000;
    const GLOW: u32 = 0x040C_C000;
    const FADE: u32 = 0xFF50_7882; // 130, 120, 80
    const SUBTRACT: u32 = BLEND_ENABLED | 1 | 1 << 4 | 2 << 8;
    const ADD: u32 = BLEND_ENABLED | 4 | 1 << 4;

    fn quad(frame: &mut Frame, draw: Draw, (x, y, w, h): (f32, f32, f32, f32), color: u32) {
        let (first_vertex, first_index) = (frame.vertex_count, frame.index_count);
        for (i, (dx, dy)) in [(0.0, 0.0), (0.0, h), (w, 0.0), (w, 0.0), (0.0, h), (w, h)].into_iter().enumerate() {
            frame.vertices[first_vertex as usize + i] = FrameVertex { x: x + dx, y: y + dy, z: 0.5, w: 1.0, color, fog: 1.0, ..Default::default() };
            frame.indices[first_index as usize + i] = i as u16;
        }
        frame.vertex_count += 6;
        frame.index_count += 6;
        frame.draws[frame.draw_count as usize] =
            Draw { first_vertex, first_index, vertex_count: 6, index_count: 6, scissor_right: 479, scissor_bottom: 271, ..draw };
        frame.draw_count += 1;
    }

    /// A race frame: the fade, the road on the screen, a lamp at `x` in the
    /// glow buffer, the buffer added onto the screen.
    fn race_frame(number: u32, x: f32) -> Box<Frame> {
        let mut frame = new_boxed_frame();
        (frame.frame_number, frame.shown_framebuffer) = (number, SCREEN);
        frame.textures[0] = TextureDescriptor { address: GLOW, buffer_width: 512, width: 512, height: 512, format: 0, ..Default::default() };
        frame.textures[1] = TextureDescriptor { address: 0x0415_6000, buffer_width: 64, width: 64, height: 64, format: 5, swizzled: 1, ..Default::default() };
        frame.texture_count = 2;
        quad(&mut frame, Draw { framebuffer: GLOW, blend: SUBTRACT, ..Default::default() }, (0.0, 0.0, 513.0, 273.0), FADE);
        quad(&mut frame, Draw { framebuffer: SCREEN, ..Default::default() }, (0.0, 100.0, 480.0, 172.0), 0xFF40_4040);
        quad(&mut frame, Draw { framebuffer: GLOW, flags: draw_flags::TEXTURED, texture: 1, blend: ADD, ..Default::default() }, (x, 50.0, 16.0, 16.0), 0xFF96_C8DC);
        quad(&mut frame, Draw { framebuffer: SCREEN, flags: draw_flags::TEXTURED, texture: 0, blend: ADD, ..Default::default() }, (0.0, 0.0, 480.0, 272.0), !0);
        frame
    }

    /// The glow buffer's red on the lamp's row after `passes`, as the GE adds
    /// up: the sprite's 220 each frame, 130 off before it.
    fn row(buffer: &mut [i32; 480], frame: &Frame, draw: &Draw) {
        let corners = &frame.vertices[draw.first_vertex as usize..][..draw.vertex_count as usize];
        let (left, right) = corners.iter().fold((f32::MAX, f32::MIN), |(l, r), c| (l.min(c.x), r.max(c.x)));
        let red = (corners[0].color & 0xFF) as i32;
        let sign = if (draw.blend >> 8) & 7 == 2 { -1 } else { 1 };
        for pixel in &mut buffer[(left as usize).min(480)..(right as usize).min(480)] {
            *pixel = (*pixel + sign * red).clamp(0, 255);
        }
    }

    /// The buffer after the display drew `frame`, `held`: the last it drew.
    fn display(buffer: &mut [i32; 480], frame: &Frame, held: Option<u32>) {
        let feedback = &frame.feedback;
        let plan = feedback.plan(held, frame.frame_number);
        match plan {
            Plan::Keep => return,
            Plan::Anew => *buffer = [0; 480],
            Plan::Draw { .. } => (),
        }
        let draws = frame.with_missed_draws();
        let fade = draws[0];
        row(buffer, frame, &fade);
        for (pass, _) in feedback.passes(plan.missed()) {
            draws[pass].iter().for_each(|draw| row(buffer, frame, draw));
            row(buffer, frame, &fade);
        }
        row(buffer, frame, &draws[2]);
    }

    /// NFS's race, the lamp `step` pixels on each frame, all frames recorded.
    fn race(step: f32) -> Vec<Box<Frame>> {
        let mut history = History::new();
        (1..=12)
            .map(|number| {
                let mut frame = race_frame(number, step * number as f32);
                history.frame_done(&mut frame);
                frame
            })
            .collect()
    }

    /// The screen's depth in a scene of the glow buffer is read only by the
    /// sprites (test "less or equal": the car hides lamps behind it), so it
    /// is needed only in their tiles and those of the passes drawn with
    /// them; any other draw of the run that tests depth needs all.
    #[test]
    fn the_screens_depth_is_needed_only_where_the_sprites_reach() {
        use crate::frame::test_flags::{DEPTH_FUNCTION_SHIFT, DEPTH_TEST, DEPTH_WRITE_DISABLED};
        let frames = race(8.0);
        let frame = &frames[5];
        let feedback = &frame.feedback;
        assert_eq!((feedback.framebuffer, feedback.sprites, feedback.sprites_end), (GLOW, 2, 3));
        let tested = DEPTH_TEST | DEPTH_WRITE_DISABLED | 5 << DEPTH_FUNCTION_SHIFT;
        let mut draws = frame.draws().to_vec();
        draws[2].tests = tested;
        let own = *feedback.own_lit();
        assert!(own != Tiles::ALL && own.count() > 0);
        assert_eq!(feedback.depth_tiles(&draws, 2..3, 0), own);
        // With the passes of two frames not drawn: their tiles too.
        let mut with_passes = own;
        feedback.passes(2).for_each(|(_, lit)| with_passes.add(lit));
        assert!(with_passes != own);
        assert_eq!(feedback.depth_tiles(&draws, 2..3, 2), with_passes);
        // The fade before them tests nothing: still the sprites' tiles.
        draws[0].tests = DEPTH_TEST | DEPTH_WRITE_DISABLED | 1 << DEPTH_FUNCTION_SHIFT;
        assert_eq!(feedback.depth_tiles(&draws, 0..3, 0), own);
        // Another draw that tests depth: everywhere.
        draws[0].tests = tested;
        assert_eq!(feedback.depth_tiles(&draws, 0..3, 0), Tiles::ALL);
        // Off.
        DEPTH_TILES.store(false, Ordering::Relaxed);
        let off = feedback.depth_tiles(&draws, 2..3, 0);
        DEPTH_TILES.store(true, Ordering::Relaxed);
        assert_eq!(off, Tiles::ALL);
    }

    /// Our display draws every third frame of the race: the glow buffer must
    /// hold what the GE has there, which ran every frame's pass (a lamp's
    /// streak was a detached ghost three frames back, 2026-12-12). Passing
    /// lamps, and ones that hardly move, whose glow grows over many frames.
    #[test]
    fn a_glow_buffer_gets_the_passes_of_frames_not_drawn() {
        for step in [20.0, 1.0, 0.0] {
            let frames = race(step);
            let (mut ge, mut ours, mut held) = ([0; 480], [0; 480], Some(0));
            for frame in &frames {
                row(&mut ge, frame, &frame.draws()[0]);
                row(&mut ge, frame, &frame.draws()[2]);
                if frame.frame_number % 3 == 0 {
                    // Drawn again and again (held, paused): the same.
                    for _ in 0..3 {
                        display(&mut ours, frame, held);
                        held = Some(frame.frame_number);
                        assert_eq!(ours, ge, "step {step} frame {}", frame.frame_number);
                    }
                }
            }
            if step == 20.0 {
                assert_eq!((ge[225], ge[245], ge[205]), (90, 220, 0), "the streak: one frame back 220 - 130, then nothing");
            }
        }
    }

    /// The tiles said to be black are: the light of the race above, drawn
    /// every third frame, lies in `Lit`'s tiles and their samples.
    #[test]
    fn the_buffer_is_black_outside_its_lit_tiles() {
        use crate::lit_tiles::{Lit, TILE};
        for step in [20.0, 1.0] {
            let (mut buffer, mut lit, mut held) = ([0; 480], Lit::UNKNOWN, Some(0));
            for frame in race(step).iter().filter(|frame| frame.frame_number % 3 == 0) {
                let feedback = &frame.feedback;
                let missed = feedback.plan(held, frame.frame_number).missed();
                display(&mut buffer, frame, held);
                held = Some(frame.frame_number);
                lit.fade(feedback.fade_color);
                for (_, tiles) in feedback.passes(missed) {
                    lit.add(tiles);
                    lit.fade(feedback.fade_color);
                }
                lit.add(feedback.own_lit());
                let mut row = [false; 480 / TILE];
                // (The lamps lie on rows 50 .. 66.)
                lit.tiles().rects().filter(|rect| (rect.y..rect.y + rect.height).contains(&(56 / TILE))).for_each(|rect| row[rect.x..rect.x + rect.width].fill(true));
                for x in (0..480).filter(|&x| buffer[x] != 0) {
                    assert!(row[(x - 1) / TILE] && row[(x + 1) / TILE], "step {step} frame {} at {x}", frame.frame_number);
                }
                // (A row of lamps 3 tiles high, 4 frames long, at most 20 pixels apart.)
                assert!(frame.frame_number < 6 || lit.tiles().count() <= 27, "{}", lit.tiles().count());
            }
        }
    }

    /// The draw that adds the buffer onto the screen is known where it shows
    /// the buffer 1:1, whatever its vertices' order.
    #[test]
    fn the_add_of_the_buffer_is_found_where_it_is_one_to_one() {
        let onto = |with: &dyn Fn(&mut Frame)| {
            let mut frame = race_frame(5, 100.0);
            let draw = frame.draws[3];
            for vertex in &mut frame.vertices[draw.first_vertex as usize..][..6] {
                (vertex.u, vertex.v) = (vertex.x / 512.0, vertex.y / 512.0);
            }
            with(&mut frame);
            let mut history = History::new();
            history.frame_done(&mut frame);
            (frame.feedback.framebuffer, frame.feedback.onto)
        };
        assert_eq!(onto(&|_| ()), (GLOW, 3));
        // Need for Speed's: a pixel wider and higher than what it shows.
        assert_eq!(onto(&|frame| frame.vertices[18..24].iter_mut().for_each(|vertex| (vertex.x, vertex.y) = (vertex.x * 481.0 / 480.0, vertex.y * 273.0 / 272.0))), (GLOW, 3));
        let not = |with: &dyn Fn(&mut Frame)| assert_eq!(onto(with), (GLOW, 0));
        not(&|frame| frame.vertices[18].u += 1.5 / 512.0);
        not(&|frame| frame.vertices[23].v *= 0.5);
        not(&|frame| frame.vertices[20].w = 2.0);
        not(&|frame| frame.draws[3].blend = BLEND_ENABLED | 4 | 5 << 4);
        not(&|frame| frame.draws[3].tests = test_flags::ALPHA_TEST);
        not(&|frame| frame.draws[3].flags |= draw_flags::FOG);
    }

    /// Frames drawn one after the other draw nothing more than before; a
    /// buffer without a picture (new, outdated, from before a restart) starts
    /// empty with the passes known; after a long gap the oldest stands in.
    #[test]
    fn the_plan_follows_what_the_buffer_holds() {
        let frames = race(20.0);
        let feedback = &frames[11].feedback;
        assert_eq!(feedback.plan(Some(11), 12), Plan::Draw { missed: 0 });
        assert_eq!(feedback.plan(Some(10), 12), Plan::Draw { missed: 1 });
        assert_eq!(feedback.plan(Some(12), 12), Plan::Keep);
        assert_eq!(feedback.plan(None, 12), Plan::Anew);
        assert_eq!(feedback.plan(Some(900), 12), Plan::Anew);
        assert_eq!(Feedback::NONE.plan(Some(12), 12), Plan::Draw { missed: 0 });
        assert_eq!(frames[11].draws().len(), 4, "the missed ones lie after the frame's own");
        assert_eq!(frames[11].missed_draws().len(), 3);
        let passes = |missed| feedback.passes(missed).map(|(draws, _)| draws).collect::<Vec<_>>();
        assert_eq!(passes(2), [5..6, 6..7]);
        assert_eq!(passes(5), [4..5, 4..5, 4..5, 5..6, 6..7]);
        // The first frames have no past.
        assert!(frames[0].missed_draws().is_empty());
    }

    /// Frame 1 of the race with `lamps` as its sprites, as the race sends
    /// them: raw vertices (u, v, colour, x, y, z as floats; 24 bytes) in the
    /// raw arena, strips of four. Clip space = model space (w 1): x -0.5 ..
    /// 0.5 is the middle of the screen, z < -1 behind the near plane. Then
    /// frame 2: the corners kept of frame 1's sprites, and their tiles.
    fn kept_raw_lamps(lamps: &[[[f32; 6]; 4]]) -> (Vec<FrameVertex>, Tiles) {
        use crate::frame::{RawCamera, RawColors, RawTransform};
        let bytes: Vec<u8> = [0u8; 2].into_iter().chain(lamps.iter().flatten().flatten().flat_map(|word| word.to_bits().to_le_bytes())).chain([0; 2]).collect();
        let mut history = History::new();
        let mut frame = race_frame(1, 0.0);
        let camera = RawCamera {
            view: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            projection: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            viewport: [240.0, 136.0, 240.0, -136.0],
            depth: [0.5, 0.5, 0.0, 0.0],
            texture: [1.0, 1.0, 0.0, 0.0],
            fog: [0.0, 1.0, 1.0, 0.0],
        };
        frame.raw_cameras[0] = camera;
        frame.raw_transforms[0] = RawTransform { world: camera.view, ..Default::default() };
        frame.raw_colors[0] = RawColors::default();
        (frame.raw_camera_count, frame.raw_transform_count, frame.raw_colors_count) = (1, 1, 1);
        (frame.raw_vertices, frame.raw_vertices_len) = (bytes.as_ptr(), bytes.len() as u32);
        // Strips of four.
        let first_index = frame.index_count;
        for lamp in 0..lamps.len() {
            frame.indices[first_index as usize + 3 * lamp..][..3].copy_from_slice(&[4, 4, 4 * lamp as u16]);
        }
        let index_count = 3 * lamps.len() as u32;
        frame.index_count += index_count;
        let raw = draw_flags::RAW_VERTICES | draw_flags::INDEX_RUNS;
        let draw = &mut frame.draws[2];
        *draw = Draw { flags: draw.flags | raw, first_vertex: 2, vertex_count: 0, first_index, index_count, transform: 1, raw_colors: 1, vertex_format: 0x19F, ..*draw };
        history.frame_done(&mut frame);
        let mut next = race_frame(2, 0.0);
        history.frame_done(&mut next);
        let missed = next.missed_draws().to_vec();
        assert!(missed.len() <= 1 && missed.iter().all(|draw| draw.flags & raw == 0));
        (missed.iter().flat_map(|draw| next.draw_corners(draw).copied()).collect(), next.feedback.lit[PASSES - 1])
    }

    /// Lamps off the screen or black take no room.
    #[test]
    fn raw_sprites_are_kept_as_they_were_drawn() {
        let quad = |x: f32, color: u32| [(x, -0.1), (x, 0.1), (x + 0.1, -0.1), (x + 0.1, 0.1)].map(|(x, y)| [x - 0.2, y + 0.3, f32::from_bits(color), x, y, 0.25]);
        let (kept, lit) = kept_raw_lamps(&[quad(0.5, 0xFF96_C8DC), quad(7.0, 0xFF96_C8DC), quad(0.1, 0xFF00_0000), quad(-0.5, 0xFF10_2030)]);
        assert_eq!(kept.len(), 12, "two lamps of the four show something");
        assert!((kept[0].x - 360.0).abs() < 0.01 && kept[0].color == 0xFF96_C8DC, "{:?}", kept[0]);
        assert_eq!(kept[6].color, 0xFF10_2030);
        // Lamps at x 360 .. 384 and 120 .. 144, y 122 .. 150.
        assert_eq!(lit.rects().map(|rect| (rect.x, rect.width)).collect::<Vec<_>>(), [(7, 3), (22, 3)]);
    }

    /// A lamp the camera passes: a corner behind the near plane, the others
    /// in front, one of them far past the GE's screen range, so the GE draws
    /// none of it. The Vita's GPU cuts such a triangle at the same plane but
    /// knows no such range: the lamp lights the tiles of what is left in
    /// front of the plane (x 240 .. 7440 on the screen, y 108.8 .. 136), not
    /// all of them.
    #[test]
    fn a_lamp_through_the_near_plane_lights_the_tiles_it_may_reach() {
        let corner = |x: f32, y: f32, z: f32| [0.0, 0.0, f32::from_bits(0xFF96_C8DC), x, y, z];
        let lamp = [corner(0.0, 0.0, 0.25), corner(0.2, 0.0, -3.0), corner(30.0, 0.2, 0.25), corner(0.1, 0.2, 0.25)];
        let (kept, lit) = kept_raw_lamps(&[lamp]);
        assert!(kept.is_empty(), "the GE draws none of it: {kept:?}");
        // Tiles 14 .. 29 across, 6 .. 8 down (the box and the samples' margin).
        assert_eq!(lit.rects().collect::<Vec<_>>(), [crate::lit_tiles::TileRect { x: 14, y: 6, width: 16, height: 3 }]);
    }

    /// Buffers that are cleared, drawn with other blends, read before their
    /// sprites or sampled by them aren't such ones.
    #[test]
    fn only_a_faded_buffer_with_added_sprites_is_one() {
        let change = |with: &dyn Fn(&mut Frame)| {
            let mut frame = race_frame(5, 100.0);
            with(&mut frame);
            find(&frame).is_some()
        };
        assert!(change(&|_| ()));
        assert!(!change(&|frame| frame.draws[0].blend = 0), "cleared");
        assert!(!change(&|frame| frame.vertices[0].color = 0xFF00_0000), "not one colour");
        assert!(!change(&|frame| (0..6).for_each(|i| frame.vertices[i].x *= 0.5)), "not the whole buffer");
        assert!(!change(&|frame| frame.draws[2].blend = BLEND_ENABLED | 4 | 5 << 4), "a normal blend");
        assert!(!change(&|frame| frame.draws[2].texture = 0), "reads the buffer itself");
        assert!(!change(&|frame| frame.draws.swap(1, 3)), "read before the sprites");
        assert!(change(&|frame| frame.draws[2].framebuffer = SCREEN), "no sprite this frame: the fades still run");
    }
}
