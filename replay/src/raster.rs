//! A small software renderer that draws a frame description the way the
//! Vita side does (Adrenaline/user/nativeres_render.c):
//! - PSP coordinates doubled onto a 960x544 screen cleared to black,
//! - textured draws (our GPU program): texture colour x vertex colour (x2
//!   with colour doubling, then clamped), then fog, both in the GE's integer
//!   arithmetic (`ge_shade`); texture coordinates
//!   interpolated with perspective (by the vertices' w), colours and fog
//!   linearly on the screen as the PSP shades (core `transform.rs`),
//! - untextured draws (vita2d's colour program): vertex colours interpolated
//!   linearly in screen space,
//! - the blend mode recorded per draw (`Draw::blend`, see core `blend.rs`),
//! - scissor rectangle, nearest or bilinear filtering, clamp or repeat,
//! - the depth test and depth writes (`Draw::tests`, the PSP's rules: a draw
//!   writes depth only with the depth test on) and the alpha test, which
//!   comes before them (a discarded pixel writes no depth).
//!
//! Pixels are sampled at their centres with a top-left fill rule, like GPUs
//! do, so triangles sharing an edge don't draw its pixels twice.

use nativeres_core::blend::{channel_mask, reads_destination_alpha, samples_target_alpha, StencilState, BLEND_ENABLED, BLEND_FIX_B_ALPHA, BLEND_FIX_B_SHIFT, BLEND_PREMULTIPLY_SHIFT};
use nativeres_core::frame::{draw_flags, ge_blend_term, test_flags, texture_flags, wide_variant, Draw, Frame, FrameVertex, TextureDescriptor};
use nativeres_core::black_texels;
use nativeres_core::late_sky::{self, LateSky, Pass};
use nativeres_core::zero_alpha;
use nativeres_core::covered_tiles;
use nativeres_core::hidden_draws::{self, HiddenDraws};
use nativeres_core::offscreen;
use nativeres_core::{marked_tiles, stencil_tiles};
use nativeres_core::texture::{data_size, decode_texture, format, ALL_ROWS_OPAQUE};

use crate::dump_file::{DumpMemory, OriginalPicture};
use crate::frag_stats;

pub const WIDTH: usize = 960;
pub const HEIGHT: usize = 544;
const SCALE: f32 = 2.0;

thread_local! {
    /// The current draw's pass, and the pixels with a mark (core `late_sky`).
    static PASS: std::cell::Cell<Pass> = const { std::cell::Cell::new(Pass::Plain) };
    static MARKS: std::cell::RefCell<Vec<bool>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Fragments drawn behind the marks, and left out there.
    static BEHIND: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

thread_local! {
    // Debugging: REPLAY_DEPTH_MODE=n draws with another depth model (`psp_depth`).
    static DEPTH_MODE: u8 = std::env::var("REPLAY_DEPTH_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    // Debugging: REPLAY_TIE_STATS (`draw_triangle`).
    static TIE_STATS: bool = std::env::var_os("REPLAY_TIE_STATS").is_some();
    static DEPTH_CENTER: bool = std::env::var_os("REPLAY_DEPTH_CENTER").is_some();
    // Debugging: REPLAY_LAYER_DEPTH=1 (with REPLAY_DEPTH_CENTER): draws that
    // test depth without writing it take the GPU's own test instead of the
    // PSP depth program's: the plane of the floored vertex depths at each
    // 2x pixel's centre (not the PSP pixel's), "floor(plane + 0.01) <=
    // stored" (a "<" with one unit of bias): how far that picture lies
    // from Sony's (God of War: farther).
    // 2: plus a slope bias toward passing of the plane's largest step per 2x
    // pixel (GXM's depth bias factor 1); 3: of half its two steps (the most
    // the PSP centre lies away), so every fragment the PSP centre passes
    // passes too.
    static LAYER_DEPTH: u8 = std::env::var("REPLAY_LAYER_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    static LAYER_DRAWS: std::cell::RefCell<std::collections::BTreeMap<usize, [u32; 2]>> = std::cell::RefCell::new(std::collections::BTreeMap::new());
    // [fragments that took the layer test, those it decided otherwise than the PSP centre's]
    static LAYER_COUNTS: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
    static TIE_COUNTS: std::cell::RefCell<std::collections::BTreeMap<usize, u32>> = std::cell::RefCell::new(std::collections::BTreeMap::new());
    static CURRENT_DRAW: std::cell::Cell<usize> = std::cell::Cell::new(0);
    static TESTED: std::cell::Cell<u64> = std::cell::Cell::new(0);
    static FLOAT_DEPTH: std::cell::RefCell<std::collections::HashMap<usize, Vec<f32>>> = std::cell::RefCell::new(std::collections::HashMap::new());
    // REPLAY_ZERO_ALPHA=1: triangles whose three corners have alpha 0, in draws
    // that keep the target there, are left out (core zero_alpha, as the Vita's
    // draw loop does); the picture must be the same. `ZERO_ALPHA_COUNTS`: the
    // triangles of those draws kept and left out.
    static ZERO_ALPHA: bool = std::env::var("REPLAY_ZERO_ALPHA").is_ok_and(|value| value == "1");
    static ZERO_ALPHA_COUNTS: std::cell::Cell<(u32, u32)> = std::cell::Cell::new((0, 0));
    // REPLAY_ZERO_TEXELS=1 (with REPLAY_ZERO_ALPHA=1): also the triangles that
    // sample only texels of alpha 0 (core zero_alpha::TexelTest, the texture's
    // TexelMask), as draw.rs `texel_test`; counted in `ZERO_TEXEL_COUNT`.
    static ZERO_TEXELS: bool = std::env::var("REPLAY_ZERO_TEXELS").is_ok_and(|value| value == "1");
    static ZERO_TEXEL_COUNT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    // `HOLE`: the 2x pixels [left, right) x [top, bottom) the draw leaves out (core
    // covered_tiles: a later draw covers them), as their depth test does on the Vita.
    static HOLE: std::cell::Cell<Option<[i32; 4]>> = const { std::cell::Cell::new(None) };
    // `PART`: the tiles a draw that tests or writes the stencil is drawn in, with
    // and without the test (core stencil_tiles, as the Vita's draw loop).
    static PART: std::cell::Cell<Option<stencil_tiles::Part>> = const { std::cell::Cell::new(None) };
    // Debugging: REPLAY_REGION_CLIP=<pixels>: the scissor rounded out to tiles
    // of that many 2x pixels, as GXM's region clip applies it (the Vita: 32);
    // the pixels this changes are drawn past the PSP's scissor on the Vita.
    static REGION_CLIP_TILE: i32 = std::env::var("REPLAY_REGION_CLIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
}

/// A decoded texture, RGBA (0xAABBGGRR) row by row.
struct Texture {
    width: usize,
    height: usize,
    pixels: Vec<u32>,
    /// Where its texels show (core `texture::texel_mask`, as the Vita's
    /// texture cache makes it at decode); None for targets.
    mask: Option<nativeres_core::texture::TexelMask>,
    /// Its mip levels 1.. (draws with `draw_flags::MIPS`), each as a texture.
    levels: Vec<Texture>,
}

/// RGBA as floats 0..1 (may go above 1 with colour doubling).
#[derive(Clone, Copy, Debug)]
struct Color {
    r: f32,
    g: f32,
    b: f32,
    a: f32,
}

impl Color {
    fn from_rgba(rgba: u32) -> Color {
        let channel = |shift: u32| ((rgba >> shift) & 0xFF) as f32 / 255.0;
        Color { r: channel(0), g: channel(8), b: channel(16), a: channel(24) }
    }

    fn to_rgba(self) -> u32 {
        let channel = |value: f32, shift: u32| ((value.clamp(0.0, 1.0) * 255.0 + 0.5) as u32) << shift;
        channel(self.r, 0) | channel(self.g, 8) | channel(self.b, 16) | channel(self.a, 24)
    }

    fn times(self, other: Color) -> Color {
        Color { r: self.r * other.r, g: self.g * other.g, b: self.b * other.b, a: self.a * other.a }
    }

    /// `b0 * c0 + b1 * c1 + b2 * c2`.
    fn weighted(colors: [Color; 3], weights: [f32; 3]) -> Color {
        let sum = |channel: fn(&Color) -> f32| (0..3).map(|i| weights[i] * channel(&colors[i])).sum();
        Color { r: sum(|c| c.r), g: sum(|c| c.g), b: sum(|c| c.b), a: sum(|c| c.a) }
    }

    fn mix(a: Color, b: Color, t: f32) -> Color {
        Color {
            r: a.r + (b.r - a.r) * t,
            g: a.g + (b.g - a.g) * t,
            b: a.b + (b.b - a.b) * t,
            a: a.a + (b.a - a.a) * t,
        }
    }
}

thread_local! {
    /// Debugging: REPLAY_FEEDBACK=<n> (main.rs) renders the frame n times;
    /// each repeat's off-screen pictures start with what the one before left,
    /// as a feedback buffer the game fades and adds to every frame builds up
    /// over the game's frames (NFS UR's glow buffer 040cc000).
    static FEEDBACK_CARRY: std::cell::RefCell<Vec<(u32, Vec<u32>)>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// The frame textures the last `render_frame` drew with from the dump's
    /// memory (not from a picture of ours).
    static FROM_MEMORY: std::cell::RefCell<std::collections::BTreeSet<usize>> = const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
}

/// `FROM_MEMORY`, as indices into `Frame::textures`.
pub fn textures_from_memory() -> Vec<usize> {
    FROM_MEMORY.with(|textures| textures.borrow().iter().copied().collect())
}

/// `--poison-left-out`: what the Vita doesn't ask the PSP plugin to copy, as
/// its display has a render target for it (core `texture_cache::is_render_target`),
/// is noise here: no draw may show it.
pub static POISON_LEFT_OUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The textures of `frame` left out so, with the targets the Vita makes for it.
fn left_out(frame: &Frame) -> Vec<usize> {
    let (draws, textures, shown) = (frame.draws(), frame.textures(), frame.shown_framebuffer);
    let mut targets = offscreen::sampled(draws, textures, shown).to_vec();
    if offscreen::screen_read_only_by_other_runs(draws, textures, shown) {
        targets.push(shown);
    }
    (0..textures.len()).filter(|&index| nativeres_core::texture_cache::is_render_target(&targets, textures, &textures[index])).collect()
}

fn noise(texture: &TextureDescriptor) -> Texture {
    let (width, height) = (texture.width as usize, texture.height as usize);
    let pixels = (0..(width * height) as u32).map(|i| i.wrapping_mul(0x9E37_79B1) | 0x8000_0000).collect();
    Texture { width, height, pixels, mask: None, levels: Vec::new() }
}

/// Renders `frame` and returns 960x544 RGBA pixels. `previous`: the
/// picture of the other framebuffer, if the dump has one (its original
/// picture, see `other_framebuffer`).
pub fn render_frame(frame: &Frame, memory: &mut DumpMemory, previous: Option<&OriginalPicture>) -> Vec<u32> {
    // `--ge-depth`: raw vertices' depth from the GE's own arithmetic (as
    // REPLAY_DEPTH_MODE 8), as God of War's raw vertex programs on the Vita
    // (nativeres_raw_v.cg GE_DEPTH).
    let ge_depth = std::env::args().any(|arg| arg == "--ge-depth");
    nativeres_core::ge_math::GE_EXACT_DEPTH.store(
        match DEPTH_MODE.with(|mode| *mode) {
            8 => 1,
            9 => 2,
            10 => 3,
            3 if ge_depth => 1,
            _ => 0,
        },
        std::sync::atomic::Ordering::Relaxed,
    );
    let poisoned = if POISON_LEFT_OUT.load(std::sync::atomic::Ordering::Relaxed) { left_out(frame) } else { Vec::new() };
    if !poisoned.is_empty() {
        println!("left out: {} textures are noise", poisoned.len());
    }
    let textures: Vec<Option<Texture>> = frame
        .textures()
        .iter()
        .enumerate()
        .map(|(index, texture)| match previous {
            _ if poisoned.contains(&index) => Some(noise(texture)),
            Some(picture) if other_framebuffer(texture, frame) => Some(framebuffer_texture(texture, picture)),
            _ => decode(texture, frame, memory).map(|mut decoded| {
                decoded.levels = decode_levels(texture, index, frame, memory);
                decoded
            }),
        })
        .collect();
    for (index, texture) in textures.iter().enumerate() {
        if texture.is_none() {
            let t = &frame.textures()[index];
            println!(
                "texture {index}: could not be decoded from the dump (addr={:08x} fmt={} {}x{} bufw={} swz={} bytes={:?} in dump={})",
                t.address,
                t.format,
                t.width,
                t.height,
                t.buffer_width,
                t.swizzled,
                data_size(t),
                data_size(t).is_some_and(|size| memory.bytes(t.address, size).is_some())
            );
        }
    }
    // Debugging: REPLAY_SHOW_TEXTURE=n describes texture n and some of its texels.
    if let Some(index) = std::env::var("REPLAY_SHOW_TEXTURE").ok().and_then(|value| value.parse::<usize>().ok()) {
        println!("texture {index}: {:?}", frame.textures().get(index));
        if let Some(Some(texture)) = textures.get(index) {
            let texels: Vec<String> = texture.pixels.iter().step_by(texture.pixels.len() / 8).map(|texel| format!("{texel:08x}")).collect();
            println!("  {}x{} texels {}", texture.width, texture.height, texels.join(" "));
            // REPLAY_TEXTURE_PNG=<path>: the whole decoded texture as a picture.
            if let Ok(path) = std::env::var("REPLAY_TEXTURE_PNG") {
                match crate::png::write_rgba(&path, texture.width, texture.height, &texture.pixels) {
                    Ok(()) => println!("  wrote {path}"),
                    Err(error) => println!("  {path}: {error}"),
                }
                // Its mip levels past level 0 (when the frame describes them) as <path>-L<n>.png.
                let levels = decode_levels(&frame.textures()[index], index, frame, memory);
                let count = nativeres_core::frame::texture_level_count(&frame.textures()[index]) as usize;
                if levels.len() + 1 < count {
                    println!("  levels {}..{} could not be decoded from the dump", levels.len() + 1, count - 1);
                }
                for (level, texture) in levels.iter().enumerate().map(|(index, texture)| (index + 1, texture)) {
                    let path = format!("{}-L{level}.png", path.trim_end_matches(".png"));
                    let mean: [u64; 4] = core::array::from_fn(|c| {
                        texture.pixels.iter().map(|p| ((p >> (8 * c)) & 0xFF) as u64).sum::<u64>() / texture.pixels.len().max(1) as u64
                    });
                    match crate::png::write_rgba(&path, texture.width, texture.height, &texture.pixels) {
                        Ok(()) => println!("  wrote {path} ({}x{}, mean rgba {mean:?})", texture.width, texture.height),
                        Err(error) => println!("  {path}: {error}"),
                    }
                }
            }
        }
    }

    // Debugging: REPLAY_SHOW_DRAW=n prints draw n and its first corners.
    if let Some(index) = std::env::var("REPLAY_SHOW_DRAW").ok().and_then(|value| value.parse::<usize>().ok()) {
        if let Some(draw) = frame.draws().get(index) {
            println!("draw {index}: {draw:x?}");
            println!("  texture: {:x?}", frame.textures().get(draw.texture as usize));
            // REPLAY_SHOW_CORNERS=n: the first n corners (12 by default).
            if let Some((transform, camera)) = frame.raw_transform_of(draw) {
                println!("  world {:?} view {:?} projection {:?}", transform.world, camera.view, camera.projection);
            }
            let corners = std::env::var("REPLAY_SHOW_CORNERS").ok().and_then(|value| value.parse().ok()).unwrap_or(12);
            for vertex in frame.screen_corners(draw).take(corners) {
                println!("  {vertex:?}");
            }
        }
    }

    // Debugging: REPLAY_TIE_LEVELS=1 prints the draws whose depth bias on
    // the Vita is a level's (core `tie_levels`) and not the plain rule's.
    if std::env::var_os("REPLAY_TIE_LEVELS").is_some() {
        let mut levels = nativeres_core::tie_levels::TieLevels::new();
        let (mut levelled, mut turned) = (0, 0);
        for (index, draw) in frame.draws().iter().enumerate() {
            let stored = frame.stored_indices(draw);
            let bias = levels.bias(draw, frame.vertices(), stored, 8, 1);
            let plain = nativeres_core::frame::cpu_corner_bias(draw, frame.vertices(), 8, 1);
            if bias != plain {
                let shape = stored.and_then(|stored| nativeres_core::tie_levels::flat_shape(draw, frame.vertices(), stored));
                levelled += 1;
                turned += shape.is_some_and(|shape| shape.turned) as u32;
                println!("tie level: draw {index} bias {bias:?} plain {plain:?} tests {:x} {shape:?}", draw.tests);
            }
        }
        println!("tie levels: {levelled} draws, {turned} of them turned");
    }

    // Debugging: REPLAY_WINDING=1 prints per draw its triangles' screen
    // windings (signed area > 0 / < 0 / 0) and their x, y extent.
    if std::env::var_os("REPLAY_WINDING").is_some() {
        for (index, draw) in frame.draws().iter().enumerate() {
            let corners: Vec<FrameVertex> = frame.screen_corners(draw).collect();
            let (mut positive, mut negative, mut flat) = (0, 0, 0);
            for t in corners.chunks_exact(3) {
                let area = (t[1].x - t[0].x) * (t[2].y - t[0].y) - (t[2].x - t[0].x) * (t[1].y - t[0].y);
                if area > 0.0 { positive += 1 } else if area < 0.0 { negative += 1 } else { flat += 1 }
            }
            let x = corners.iter().fold((f32::MAX, f32::MIN), |(l, h), c| (l.min(c.x), h.max(c.x)));
            let y = corners.iter().fold((f32::MAX, f32::MIN), |(l, h), c| (l.min(c.y), h.max(c.y)));
            println!(
                "winding draw {index}: tex {} {:08x} flags {:x} +{positive} -{negative} 0:{flat} x {:.0}..{:.0} y {:.0}..{:.0}",
                draw.texture, frame.textures().get(draw.texture as usize).map_or(0, |t| t.address), draw.flags, x.0, x.1, y.0, y.1
            );
        }
    }

    FROM_MEMORY.with(|textures| textures.borrow_mut().clear());
    // The Vita screen is cleared to opaque black before drawing.
    let mut screen = vec![0xFF00_0000u32; WIDTH * HEIGHT];
    // Depth per pixel (0..1), far (1) at first as every GXM scene on the
    // Vita starts (the depth surface's background depth): God of War draws
    // its sky before it resets the depth, against the PSP's depth of the
    // frame before; at 0 the sky failed its "<=" test here (2026-11-22).
    // Where the frame before left one depth everywhere (core depth_carry,
    // dumps since snapshot version 9), that depth, as the Vita's first scene.
    let mut depth = vec![if frame.start_depth.is_nan() { 1.0f32 } else { frame.start_depth }; WIDTH * HEIGHT];
    // Debugging: REPLAY_MAX_DRAWS=n draws only the first n draws.
    let max_draws = std::env::var("REPLAY_MAX_DRAWS").ok().and_then(|value| value.parse().ok()).unwrap_or(usize::MAX);
    // Debugging: REPLAY_PIXEL=x,y (960x544 picture) prints every draw that
    // changes that pixel, with the colour it leaves.
    let watched = std::env::var("REPLAY_PIXEL").ok().and_then(|value| {
        let (x, y) = value.split_once(',')?;
        let (x, y) = (x.trim().parse::<usize>().ok()?, y.trim().parse::<usize>().ok()?);
        (x < WIDTH && y < HEIGHT).then_some(y * WIDTH + x)
    });
    // Off-screen framebuffers the frame samples (core offscreen.rs): a
    // picture of their own, cleared to opaque black like a new target on the
    // Vita; their draws go there in the frame's order.
    let offscreen_framebuffers = offscreen::sampled(frame.draws(), frame.textures(), frame.shown_framebuffer);
    let mut offscreen: Vec<(u32, Vec<u32>, Vec<f32>)> = offscreen_framebuffers
        .iter()
        .filter(|&&framebuffer| framebuffer != 0)
        .map(|&framebuffer| {
            // The run the game copies to RAM (core copy_back) starts with
            // the depth the clear before it left, as the Vita's scene.
            let copy = &frame.copy_back;
            let start = if copy.address != 0 && copy.address == framebuffer && !copy.start_depth.is_nan() { copy.start_depth } else { 1.0 };
            // REPLAY_FEEDBACK: the picture the previous repeat left.
            let picture = FEEDBACK_CARRY
                .with(|carry| carry.borrow().iter().find(|(address, _)| *address == framebuffer).map(|(_, picture)| picture.clone()))
                .unwrap_or_else(|| vec![0xFF00_0000u32; WIDTH * HEIGHT]);
            (framebuffer, picture, vec![start; WIDTH * HEIGHT])
        })
        .collect();
    let shared_depth: Vec<u32> = offscreen
        .iter()
        .map(|(framebuffer, _, _)| *framebuffer)
        .filter(|&framebuffer| offscreen::shares_screen_depth(frame, framebuffer))
        .collect();
    // Normal and additive blends into 8-bit targets blend as the GE does
    // while the game reads its targets' alpha, as the Vita's default
    // (draw.rs `BLEND_8888` 1; its display notes the reads, frame_loop
    // `target_alpha_read`: a target sampled with its alpha, a blend with
    // the destination alpha, a stencil test). REPLAY_BLEND8888=0: never,
    // 2 (`--exact-blends`): in every frame (the Vita's `blend8888 0|2`).
    // (A constant one is no read: the factors become ZERO / ONE, core target_alpha.)
    let constant_alpha = nativeres_core::target_alpha::constant(frame);
    let asks_for_exact_blends = frame.draws().iter().any(|draw| {
        (constant_alpha.is_none() && draw.blend & BLEND_ENABLED != 0 && reads_destination_alpha(draw.blend))
            || frame.stencil_state_of(draw).is_some_and(|state| state.asks_for_exact_blends())
    }) || frame.textures().iter().any(|texture| {
        samples_target_alpha(texture.flags)
            && texture.format != format::BGR5650
            && (texture.address == frame.shown_framebuffer
                || other_framebuffer(texture, frame)
                || offscreen_framebuffers.iter().any(|&framebuffer| framebuffer != 0 && offscreen::reads_framebuffer(texture, framebuffer)))
    });
    // A test alone keeps the alpha too, the blends left to GXM.
    let reads_target_alpha = asks_for_exact_blends || frame.tests_stencil();
    let blend_mode = std::env::var("REPLAY_BLEND8888").ok().and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(if EXACT_BLENDS.load(std::sync::atomic::Ordering::Relaxed) { 2 } else { 1 });
    GE_BLEND_FRAME.store(blend_mode == 2 || (blend_mode == 1 && asks_for_exact_blends), std::sync::atomic::Ordering::Relaxed);
    // The screen read only by draws into other framebuffers (God of War's
    // bloom chain): they sample the screen as drawn so far, as the Vita
    // samples its target of it (frame_loop `screen_from_target`).
    let screen_from_target = offscreen::screen_read_only_by_other_runs(frame.draws(), frame.textures(), frame.shown_framebuffer);
    // Draws a later draw paints over completely (core hidden_draws) are
    // left out, as on the Vita; the texels' opacity from our own decoding
    // (textures reading a framebuffer: unknown). Depth-only draws (and
    // those that change no colour) leave the colour. REPLAY_NO_HIDE=1 draws
    // them all in full, for comparing.
    let mut hidden = Box::new(HiddenDraws::new());
    let hiding = std::env::var_os("REPLAY_NO_HIDE").is_none();
    // The tiles a later draw covers (core covered_tiles) are left out of the
    // draws before it, as on the Vita. REPLAY_COVERED=0: not; 2: painted
    // magenta right before that draw, which must not change the picture.
    let covered_mode = std::env::var("REPLAY_COVERED").ok().and_then(|value| value.parse::<u8>().ok()).unwrap_or(1);
    let mut cover = None;
    if hiding {
        let rows = |index: usize| -> u16 {
            let descriptor = &frame.textures()[index];
            let reads_framebuffer = other_framebuffer(descriptor, frame)
                || frame.draws().iter().any(|draw| offscreen::reads_framebuffer(descriptor, draw.framebuffer));
            match textures.get(index) {
                Some(Some(texture)) if !reads_framebuffer => opaque_rows(texture),
                _ => 0,
            }
        };
        // (REPLAY_BACKDROPS=0: debug `backdrops 0`.)
        if std::env::var("REPLAY_BACKDROPS").is_ok_and(|value| value == "0") {
            hidden_draws::BACKDROPS.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        hidden_draws::find(frame, &rows, &mut hidden);
        let boxes = |index: usize| match textures.get(index) {
            Some(Some(texture)) if rows(index) != ALL_ROWS_OPAQUE && matches!(frame.textures()[index].format, format::DXT1 | format::DXT5) => {
                let opaque = texture.pixels.chunks(texture.width.max(1)).map(|row| row.iter().take_while(|&&texel| texel >> 24 == 0xFF).count() as u32);
                nativeres_core::texture::OpaqueBox::from_rows(texture.width as u32, opaque)
            }
            _ => Default::default(),
        };
        cover = covered_tiles::find(frame, &rows, &boxes).filter(|_| covered_mode != 0);
        if let Some(cover) = &cover {
            println!("covered tiles: {cover:?}");
        }
        if hidden.count() > 0 {
            let list: Vec<usize> = (0..frame.draws().len()).filter(|&index| hidden.is_hidden(index)).collect();
            println!("hidden draws: {} (painted over by a later draw): {list:?}", hidden.count());
        }
        if hidden.depth_only_count() > 0 {
            let list: Vec<usize> = (0..frame.draws().len()).filter(|&index| hidden.is_depth_only(index)).collect();
            println!("depth-only draws: {}: {list:?}", hidden.depth_only_count());
        }
    }
    // REPLAY_BLACK_TEXELS=1: triangles reading only black texels of an
    // off-screen picture with a blend that keeps the target there are left
    // out (core black_texels, as the Vita's draw loop does); the picture must
    // not change. A draw from
    // one off-screen picture into another paints only where the source's
    // non-black texels land (core `black_texels::Source`). As on the Vita,
    // nothing is known of a picture before the frame has filled it.
    let black_texels = std::env::var("REPLAY_BLACK_TEXELS").is_ok_and(|value| value == "1");
    // REPLAY_BLACK_PARTS=0: the black parts followed as before 2026-12-23
    // (core `black_texels::CLOSE_PARTS`, the Vita's `blackparts 0`).
    let close = std::env::var("REPLAY_BLACK_PARTS").map_or(true, |value| value != "0");
    black_texels::CLOSE_PARTS.store(close, std::sync::atomic::Ordering::Relaxed);
    let mut contents: Vec<(u32, black_texels::TargetContents)> =
        offscreen.iter().map(|(framebuffer, _, _)| (*framebuffer, black_texels::TargetContents::UNKNOWN)).collect();
    // Where a framebuffer lies: the off-screen picture it is a tile of and its x
    // there (core `offscreen::placement`; God of War's seven shadow tiles
    // are drawn, blurred as one strip and read one by one), or itself.
    let place = |framebuffer: u32| offscreen::placement(frame.textures(), framebuffer);
    // REPLAY_STENCIL_TILES=0: windows tested against the stencil, its clears and
    // marks drawn whole, not by tile (core stencil_tiles): the same picture.
    let by_tile = frame.tests_stencil() && !asks_for_exact_blends && std::env::var("REPLAY_STENCIL_TILES").map_or(true, |value| value != "0");
    let stencil_needed = by_tile.then(|| stencil_tiles::needed(frame)).flatten();
    // REPLAY_MARK_TILES=1: a pass tested against a stencil mark drawn only in the
    // tiles that can hold the mark (core marked_tiles): the same picture as
    // whole, with 0; with 2 in none (another picture). All without the marks of before the frame, whose tiles
    // only the Vita knows.
    let by_mark = std::env::var("REPLAY_MARK_TILES").ok();
    let mut marks = marked_tiles::wanted_in(frame).filter(|_| by_mark.is_some()).map(|bit| {
        screen.iter_mut().for_each(|pixel| *pixel &= !((bit as u32) << 24));
        marked_tiles::Marks { bit, tiles: nativeres_core::lit_tiles::Tiles::NONE }
    });
    let (mut black_kept, mut black_culled) = (0u32, 0u32);
    let mut blend_ways = [0u32; 6];
    // What the frame draws before its depth clear, behind the opaque world, on
    // the pixels that left alone (core late_sky), as on the Vita.
    // REPLAY_LATE_SKY=0: at its place; the same picture.
    let mut late = LateSky::NONE;
    if cover.is_none() && max_draws >= frame.draws().len() && std::env::var("REPLAY_LATE_SKY").map_or(true, |value| value != "0") {
        let start = if frame.start_depth.is_nan() { 1.0 } else { frame.start_depth };
        late.find(frame, start, &|index| hidden.is_hidden(index), true);
        MARKS.with(|marks| marks.borrow_mut().resize(WIDTH * HEIGHT, false));
        BEHIND.with(|cell| cell.set([0; 2]));
    }
    let whole = 0..max_draws.min(frame.draws().len());
    for (index, pass) in late_sky::steps(whole.clone(), late.within(&whole)) {
        let draw = &frame.draws()[index];
        PASS.with(|cell| cell.set(pass));
        let resolved = nativeres_core::target_alpha::resolved(draw, constant_alpha);
        let draw = resolved.as_ref().unwrap_or(draw);
        // Debugging: REPLAY_STENCIL_LIST=1 lists the draws with an exact
        // stencil state and the way the Vita does it (core `stencil_way`).
        if std::env::var_os("REPLAY_STENCIL_LIST").is_some() {
            if let Some(state) = frame.stencil_state_of(draw) {
                let textured = draw.flags & draw_flags::TEXTURED != 0;
                println!(
                    "stencil draw {index}: fb {:08x} blend {:08x} textured {textured} hidden {} write {:?} test {:?} way {:?} verts {}",
                    draw.framebuffer, draw.blend, hidden.is_hidden(index), state.write(), state.test(),
                    nativeres_core::blend::stencil_way(Some(state), draw.blend, textured), draw.vertex_count
                );
            }
        }
        CURRENT_DRAW.with(|d| d.set(index));
        // Lab: REPLAY_RAW_VARIANTS=1 tallies the raw vertex programs the
        // Vita would take for the lit draws (vita draw.rs's choice).
        if std::env::var_os("REPLAY_RAW_VARIANTS").is_some() && draw.flags & draw_flags::RAW_VERTICES != 0 && draw.flags & draw_flags::RAW_SPRITES != 0 {
            println!("rawvariant sprite");
        }
        if std::env::var_os("REPLAY_RAW_VARIANTS").is_some() && draw.flags & draw_flags::RAW_VERTICES != 0 && draw.flags & draw_flags::RAW_SPRITES == 0 {
            let colors = match draw.raw_colors {
                0 => None,
                n if n <= frame.raw_colors_count => frame.raw_colors.get(n as usize - 1),
                _ => None,
            };
            let lit = !colors.is_some_and(|colors| colors.rules[0] < 2.5);
            // Unlit draws too (the plain programs, vita draw.rs `raw_variant` with plain and variants on).
            if !lit {
                let weights = if (draw.vertex_format >> 9) & 3 != 0 { ((draw.vertex_format >> 14) & 7) + 1 } else { 0 };
                let bones = match weights { 0..=1 => "plain", 2..=4 => "plain4", _ => "full" };
                let color = if bones == "full" { "any" } else {
                    match (draw.vertex_format >> 2) & 7 { 4 => "5650", 5 => "5551", 6 => "4444", 7 => "8888", _ => "none" }
                };
                println!("rawvariant {bones} {color}");
            }
            if lit {
                let weights = if (draw.vertex_format >> 9) & 3 != 0 { ((draw.vertex_format >> 14) & 7) + 1 } else { 0 };
                let lights = frame.raw_transform_of(draw).and_then(|(transform, _)| {
                    let set = transform.light_set as u32;
                    (set != 0 && set <= frame.light_set_count).then(|| frame.light_sets[set as usize - 1])
                });
                let point = lights.is_some_and(|l| l.to_light.iter().any(|light| light[3] > 0.5));
                let flat = lights.is_some_and(|l| {
                    let zeros = |values: &[f32; 4]| values.iter().all(|value| value.to_bits() == 0);
                    l.emissive[3] <= 0.0 && zeros(&l.to_light[3]) && zeros(&l.diffuse[3]) && zeros(&l.specular[3])
                });
                let bones = match weights { 0..=1 => "lit1", 2..=4 => "lit4", _ => "full" };
                let kind = if point { "point" } else if flat { "flat" } else { "" };
                let color = if point || bones == "full" { "any".to_string() } else {
                    match (draw.vertex_format >> 2) & 7 { 4 => "5650", 5 => "5551", 6 => "4444", 7 => "8888", _ => "none" }.to_string()
                };
                println!("rawvariant {bones}{kind} {color}");
            }
        }
        // Debugging: REPLAY_SKIP=a,b,... leaves those draws out.
        if std::env::var("REPLAY_SKIP").is_ok_and(|v| v.split(',').any(|d| d.trim().parse::<usize>() == Ok(index))) {
            continue;
        }
        if hidden.is_hidden(index) {
            continue;
        }
        // Blends that need no frame read, and panels of one color per triangle
        // (core opaque_source `cutout_draw`, flat_color `plan`), as the Vita
        // draws them: the same picture. (`--no-cutout-sources`,
        // `--no-flat-sources`, `--no-plain-colors`: all as before.)
        let way = blend_way(frame, draw, reads_target_alpha);
        BLEND_WAY.with(|cell| cell.set(way));
        blend_ways[way as usize] += 1;
        if way == BlendWay::Nothing {
            continue;
        }
        let before = watched.map(|at| screen[at]);
        let depth_before = watched.map(|at| depth[at]);
        // A texture reading an off-screen picture: that picture as drawn so far.
        let from_target = (draw.flags & draw_flags::TEXTURED != 0)
            .then(|| frame.textures().get(draw.texture as usize))
            .flatten()
            .and_then(|texture| {
                // The copy of the frame before (core copy_back): a dump has
                // no frame before; opaque black, as the Vita's new target.
                if texture.flags & texture_flags::PREVIOUS != 0 {
                    return Some(target_texture(texture, &vec![0xFF00_0000u32; WIDTH * HEIGHT]));
                }
                if screen_from_target && texture.address == frame.shown_framebuffer {
                    return Some(target_texture(texture, &screen));
                }
                if let Some((_, picture, _)) = offscreen.iter().find(|(framebuffer, _, _)| offscreen::reads_framebuffer(texture, *framebuffer)) {
                    return Some(target_texture(texture, picture));
                }
                let (base, x) = place(texture.address);
                let (_, picture, _) = offscreen.iter().find(|(framebuffer, _, _)| x > 0 && offscreen::reads_framebuffer(texture, texture.address) && *framebuffer == base)?;
                Some(target_texture(texture, &from_column(picture, 2 * x as usize, 0)))
            });
        if from_target.is_none() && draw.flags & draw_flags::TEXTURED != 0 {
            let read = |texture: &&TextureDescriptor| previous.is_none() || !other_framebuffer(texture, frame);
            if frame.textures().get(draw.texture as usize).filter(read).is_some() {
                FROM_MEMORY.with(|textures| textures.borrow_mut().insert(draw.texture as usize));
            }
        }
        // Measuring: REPLAY_NATIVE=1 shades every draw at the PSP's own
        // resolution (each pixel at the centre of its PSP pixel: a 1x
        // picture shown doubled), 2 only the draws into off-screen targets
        // (the Vita's off-screen targets are 1:1, targets.rs), 3 only those
        // of them that read a target (God of War's bloom chain). Against
        // the game's picture this separates resolution from arithmetic
        // (2026-11-23: GoW's bloom at 2x blurred too little).
        // Draws reading our targets filter as the GE does (the Vita's
        // GE_FILTER programs, core `ge_filter_read`); the rest as the Vita's
        // texture unit. Measuring: REPLAY_PSP_FILTER=1 the GE's filter for
        // every draw (2026-11-23: other games' pictures moved further from
        // the PSP's), 0 the GPU's for every draw (before 2026-11-23).
        let stencil = if reads_target_alpha {
            nativeres_core::blend::stencil_way(frame.stencil_state_of(draw), draw.blend, draw.flags & draw_flags::TEXTURED != 0)
        } else {
            nativeres_core::blend::StencilWay::None
        };
        // Measuring: REPLAY_GE_FILTER_PLAIN=1 the GE's filter also for every
        // unblended draw without alpha test (the Vita's plain textured
        // programs; blended draws go through the frame-read programs in GoW).
        let plain_ge = std::env::var_os("REPLAY_GE_FILTER_PLAIN").is_some()
            && draw.flags & draw_flags::TEXTURED != 0
            && draw.flags & draw_flags::LINEAR_FILTER != 0
            && draw.blend & BLEND_ENABLED == 0
            && draw.tests & test_flags::ALPHA_TEST == 0;
        let ge_filter = plain_ge || match psp_filter_mode() {
            Some(all) => all,
            None => nativeres_core::frame::ge_filter_read(
                draw.flags,
                draw.tests,
                draw.blend,
                stencil,
                reads_target_alpha,
                from_target.is_some(),
                // Measuring: REPLAY_GE_FILTER_SCREEN=1 also for draws onto
                // the screen (the Vita's `gefilter 2`).
                draw.framebuffer != frame.shown_framebuffer || std::env::var_os("REPLAY_GE_FILTER_SCREEN").is_some(),
            ),
        };
        GE_FILTER_DRAW.store(ge_filter, std::sync::atomic::Ordering::Relaxed);
        // The Vita's program for added sprites takes the GE filter's loss off
        // their alpha (core `SPRITE_FILTER_LOSS`; not where the GE's filter
        // itself is modelled).
        let sprite = SPRITE_LOSS.load(std::sync::atomic::Ordering::Relaxed)
            && !ge_filter
            && draw.tests & test_flags::ALPHA_TEST != 0
            && nativeres_core::frame::sprite_program(draw.flags, nativeres_core::frame::read_variant(draw.flags, draw.blend, reads_target_alpha, true)).is_some();
        ALPHA_LOSS.store(if sprite { nativeres_core::frame::SPRITE_FILTER_LOSS } else { 0 }, std::sync::atomic::Ordering::Relaxed);
        // On the PSP's pixel grid one texel per pixel: the nearest texel, as
        // the Vita draws it (core texel_grid; replay --no-texel-grid: off).
        // Per triangle the GE's offset from the texel's centre (core
        // texel_grid::grid_sampling: the GE's filter there).
        let grid = nativeres_core::texel_grid::grid_sampling(frame, draw);
        // Debugging: REPLAY_SHOW_GRID=1 lists the draws on the grid with
        // their triangles' offsets and first corner.
        if let Some(grid) = grid.filter(|_| std::env::var_os("REPLAY_SHOW_GRID").is_some()) {
            let first = frame.screen_corners(draw).next();
            let (mut lo, mut hi) = ((f32::MAX, f32::MAX), (f32::MIN, f32::MIN));
            for v in frame.screen_corners(draw) {
                (lo, hi) = ((lo.0.min(v.x), lo.1.min(v.y)), (hi.0.max(v.x), hi.1.max(v.y)));
            }
            println!(
                "grid draw {index}: {} {:?} from_target {} blend {:08x} tests {:08x} tex {} flags {:x} offsets {:?} box {:.2},{:.2}-{:.2},{:.2} first {:?}",
                if grid.is_centre() { "centre" } else if grid.turns { "turns" } else { "grid" },
                nativeres_core::frame::read_variant(draw.flags, draw.blend, reads_target_alpha, true),
                from_target.is_some(),
                draw.blend,
                draw.tests,
                draw.texture,
                draw.flags,
                (0..grid.triangles.min(32)).map(|i| grid.offset(i)).collect::<Vec<_>>(),
                lo.0,
                lo.1,
                hi.0,
                hi.1,
                first.map(|v| (v.x, v.y, v.u, v.v))
            );
        }
        POINT_DRAW.store(grid.is_some(), std::sync::atomic::Ordering::Relaxed);
        // The games whose bilinear textures filter as the GE (core ge_grid
        // `GE_TEXTURES`, `--ge-textures`): the draws the Vita has it for
        // (draw.rs `use_ge_grid`; a view of our targets, mip levels: not).
        let filtered = frame.textures().get(draw.texture as usize).filter(|_| draw.flags & draw_flags::TEXTURED != 0).is_some_and(|texture| {
            let gathers = nativeres_core::texture_cache::gpu::gather_texture(texture.width as u32, texture.height as u32, 1, false, from_target.is_some());
            nativeres_core::ge_grid::filters(draw.flags & draw_flags::LINEAR_FILTER != 0, grid.is_some(), gathers && draw.flags & draw_flags::MIPS == 0)
        });
        if filtered {
            GE_FILTER_DRAW.store(true, std::sync::atomic::Ordering::Relaxed);
            ALPHA_LOSS.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        // The texel rules as the Vita takes them (core ge_grid `applies`;
        // the mip levels in `draw_one_black`).
        RULES_APPLY.store(nativeres_core::ge_grid::applies(grid.is_some(), from_target.is_some(), 1), std::sync::atomic::Ordering::Relaxed);
        GRID_SAMPLING.with(|cell| cell.set(grid));
        // Debugging: REPLAY_LIST_TARGET_READS=1 lists the draws sampling one
        // of our targets (the GE-filtered ones).
        if from_target.is_some() && std::env::var_os("REPLAY_LIST_TARGET_READS").is_some() {
            let texture = &frame.textures()[draw.texture as usize];
            println!(
                "target read {index}: fb {:08x} tex {:08x} {}x{} fmt {} texflags {:08x} flags {:08x} blend {:08x} tests {:08x} verts {} linear {}",
                draw.framebuffer, texture.address, texture.width, texture.height, texture.format, texture.flags,
                draw.flags, draw.blend, draw.tests, draw.vertex_count, draw.flags & draw_flags::LINEAR_FILTER != 0
            );
        }
        let hole_pixels = |cover: &covered_tiles::Cover| {
            let tile = nativeres_core::scissor::TILE as usize;
            let hole = cover.hole;
            [hole.x * tile, hole.y * tile, (hole.x + hole.width) * tile, (hole.y + hole.height) * tile].map(|edge| edge as i32)
        };
        let part = stencil_needed.as_ref().and_then(|needed| stencil_tiles::part(frame, index, needed));
        if let Some(part) = &part {
            println!("stencil tiles: draw {index} as it is in {}, untested in {}", part.as_is.count(), part.untested.count());
        }
        let mut part = part;
        if let Some(marks) = marks.as_mut().filter(|_| draw.framebuffer == frame.shown_framebuffer) {
            if marked_tiles::asks_for(frame, draw, marks.bit) {
                let shown = (0..WIDTH * HEIGHT).filter(|at| (screen[*at] >> 24) as u8 & marks.bit != 0).count();
                println!("mark tiles: draw {index} in {}, {shown} marked, covers {:?}", marks.tiles.count(), marked_tiles::covered_box(frame, draw));
                let as_is = match by_mark.as_deref() {
                    Some("0") => None,
                    Some("2") => Some(nativeres_core::lit_tiles::Tiles::NONE),
                    _ => Some(marks.tiles),
                };
                part = as_is.map(|as_is| stencil_tiles::Part { as_is, ..Default::default() });
            }
            marks.note(frame, draw, || None);
        }
        PART.with(|cell| cell.set(part));
        HOLE.with(|cell| cell.set(cover.filter(|cover| draw.framebuffer == frame.shown_framebuffer && cover.covers(index)).map(|cover| hole_pixels(&cover))));
        if let Some(cover) = cover.filter(|cover| covered_mode == 2 && cover.draw == index) {
            let [left, top, right, bottom] = hole_pixels(&cover);
            for y in top..bottom {
                screen[y as usize * WIDTH + left as usize..y as usize * WIDTH + right as usize].fill(0x00FF_00FF);
            }
        }
        NATIVE_DRAW.store(
            match native_mode() {
                1 => true,
                2 => draw.framebuffer != frame.shown_framebuffer,
                3 => draw.framebuffer != frame.shown_framebuffer && from_target.is_some(),
                _ => false,
            },
            std::sync::atomic::Ordering::Relaxed,
        );
        let mut drawn_textures;
        let draw_textures: &[Option<Texture>] = match from_target {
            Some(texture) => {
                drawn_textures = Vec::with_capacity(textures.len());
                drawn_textures.extend(textures.iter().map(|_| None));
                drawn_textures[draw.texture as usize] = Some(texture);
                &drawn_textures
            }
            None => &textures,
        };
        let colourless = hiding && draw.framebuffer == frame.shown_framebuffer && hidden_draws::colourless_depth_only(draw);
        if frag_stats::on() && (draw.framebuffer == frame.shown_framebuffer || offscreen.iter().any(|(framebuffer, _, _)| *framebuffer == place(draw.framebuffer).0)) {
            let native = NATIVE_DRAW.load(std::sync::atomic::Ordering::Relaxed);
            frag_stats::begin_draw(index, frame, draw, native, hidden.is_depth_only(index) || colourless);
            if draw.flags & draw_flags::TEXTURED != 0 {
                let texels = draw_textures.get(draw.texture as usize).and_then(|texture| texture.as_ref());
                let all = |fits: fn(u32) -> bool| texels.is_some_and(|texture| texture.pixels.iter().all(|&texel| fits(texel >> 24)));
                let descriptor = &frame.textures()[draw.texture as usize];
                let grid_name = match &grid {
                    None => "none",
                    Some(grid) if grid.is_centre() => "centre",
                    Some(grid) if grid.turns => "turns",
                    Some(grid) if grid.is_nearest() => "nearest",
                    Some(_) => "snap",
                };
                let linear = draw.flags & draw_flags::LINEAR_FILTER != 0 && grid_name != "nearest" && grid_name != "turns";
                let (opaque, cutout) = (all(|alpha| alpha == 255) as u8, all(|alpha| alpha == 0 || alpha == 255) as u8);
                let (width, height) = (descriptor.width, descriptor.height);
                let start = descriptor.palette_offset as usize;
                let palette = frame.palette_words.get(start..start + descriptor.palette_word_count as usize);
                let by_table = palette.filter(|_| matches!(descriptor.format, 4..=7)).is_some_and(|words| {
                    let mut table = [0u32; 256];
                    nativeres_core::texture::palette_rgba(descriptor, words, &mut table);
                    nativeres_core::opaque_source::palette_texture_cutout(descriptor.format, nativeres_core::opaque_source::opaque_table_entries(&table))
                }) as u8;
                frag_stats::note_sampling(
                    index,
                    format!("tex {} fmt {} {width}x{height} opaque {opaque} cutout {cutout} table {by_table} linear {} grid {grid_name}", draw.texture, descriptor.format, linear as u8),
                );
            }
        }
        if hidden.is_depth_only(index) || colourless {
            // Its depths alone, like the Vita's draw without a fragment
            // program (core hidden_draws: it keeps every fragment).
            let colour = screen.clone();
            draw_one(&mut screen, &mut depth, frame, draw_textures, draw);
            screen.copy_from_slice(&colour);
        } else if draw.framebuffer == frame.shown_framebuffer {
            let black = (black_texels && draw.flags & draw_flags::TEXTURED != 0)
                .then(|| frame.textures().get(draw.texture as usize))
                .flatten()
                .filter(|_| black_texels::zero_source_keeps_target(frame, draw))
                .and_then(|texture| {
                    if !offscreen::reads_framebuffer(texture, texture.address) {
                        return None;
                    }
                    let (base, x) = place(texture.address);
                    let (_, known) = contents.iter().find(|(framebuffer, _)| *framebuffer == base)?;
                    let lit = known.lit_box(black_texels::Rect::new(x as i32, 0, x as i32 + texture.width as i32, texture.height as i32))?;
                    Some(black_texels::BlackOutside {
                        lit,
                        width: texture.width as u32,
                        height: texture.height as u32,
                        clamp_u: draw.flags & draw_flags::CLAMP_U != 0,
                        clamp_v: draw.flags & draw_flags::CLAMP_V != 0,
                    })
                });
            let (kept, culled) = draw_one_black(&mut screen, &mut depth, frame, draw_textures, draw, black);
            if black.is_some() {
                println!("black texels: draw {index} kept {kept} culled {culled} triangles");
                black_kept += kept;
                black_culled += culled;
            }
        } else if let Some((_, picture, picture_depth)) = offscreen.iter_mut().find(|(framebuffer, _, _)| *framebuffer == place(draw.framebuffer).0) {
            let x = place(draw.framebuffer).1;
            // An off-screen framebuffer with the screen's depth buffer
            // tests the depths the screen's draws left (core
            // `offscreen::shares_screen_depth`; it writes none).
            if x > 0 {
                // A tile: the picture from its first column on, put back after.
                let column = 2 * x as usize;
                let (mut tile, mut tile_depth) = (from_column(picture, column, 0), from_column(picture_depth, column, 1.0));
                draw_one(&mut tile, &mut tile_depth, frame, draw_textures, draw);
                put_back(picture, &tile, column);
                put_back(picture_depth, &tile_depth, column);
            } else if shared_depth.contains(&draw.framebuffer) {
                // REPLAY_DEPTH_TILES=<depth>: the glow buffer's draws see
                // that depth outside the tiles the Vita fills the screen's
                // into (core `Feedback::depth_tiles`, region-clip blocks):
                // the same picture with 0 and 1 = no draw tests depth there.
                let poison = std::env::var("REPLAY_DEPTH_TILES").ok().and_then(|value| value.parse::<f32>().ok());
                match poison.filter(|_| draw.framebuffer == frame.feedback.framebuffer) {
                    Some(value) => {
                        let run = offscreen::runs(frame.draws()).map(|(_, range)| range).find(|range| range.contains(&index)).unwrap_or(index..index + 1);
                        let tiles = frame.feedback.depth_tiles(frame.draws(), run, 0);
                        let mut inside = vec![false; WIDTH * HEIGHT];
                        let side = nativeres_core::lit_tiles::TILE * 2;
                        for rect in tiles.blocks().rects() {
                            for y in rect.y * side..((rect.y + rect.height) * side).min(HEIGHT) {
                                inside[y * WIDTH + rect.x * side..y * WIDTH + ((rect.x + rect.width) * side).min(WIDTH)].fill(true);
                            }
                        }
                        let mut seen: Vec<f32> = depth.iter().zip(&inside).map(|(&depth, &inside)| if inside { depth } else { value }).collect();
                        draw_one(picture, &mut seen, frame, draw_textures, draw);
                        for ((depth, seen), inside) in depth.iter_mut().zip(seen).zip(inside) {
                            if inside {
                                *depth = seen;
                            }
                        }
                    }
                    None => draw_one(picture, &mut depth, frame, draw_textures, draw),
                }
            } else {
                draw_one(picture, picture_depth, frame, draw_textures, draw);
            }
            // Its texture, if that reads another off-screen picture (as big as
            // the Vita's target of it: `sampled_size`), as the Vita's frame loop.
            let into = place(draw.framebuffer).0;
            let read = (draw.flags & draw_flags::TEXTURED != 0)
                .then(|| frame.textures().get(draw.texture as usize))
                .flatten()
                .filter(|texture| offscreen::reads_framebuffer(texture, texture.address))
                .map(|texture| place(texture.address))
                .filter(|&(base, _)| base != into)
                .and_then(|(base, x)| contents.iter().find(|(framebuffer, _)| *framebuffer == base).map(|(_, known)| (base, x, *known)));
            let source = read.as_ref().map(|(base, x, contents)| {
                let (width, height) = offscreen::sampled_size(frame.textures(), *base);
                black_texels::Source { contents, x: *x as i32, width: width as i32, height: height as i32 }
            });
            if let Some((_, known)) = contents.iter_mut().find(|(framebuffer, _)| *framebuffer == into) {
                known.note_draw(frame, draw, x as i32, source, None);
            }
        }
        if let (Some(at), Some(before)) = (watched, before) {
            if screen[at] != before || Some(depth[at]) != depth_before {
                println!("pixel: draw {index} {before:08x} -> {:08x} depth {:?} -> {} tests {:x} texture {} {:x?}", screen[at], depth_before, depth[at], draw.tests, draw.texture, frame.textures().get(draw.texture as usize));
            }
        }
    }
    if blend_ways[1..].iter().any(|&draws| draws > 0) {
        let [_, cutout, nothing, gxm, plain, flat] = blend_ways;
        println!("blends without a frame read: {cutout} cutout draws, {gxm} of alpha 255, {plain} plain, {nothing} left out; {flat} draws with one-color panels");
    }
    if black_texels {
        println!("black texels: {black_kept} triangles kept, {black_culled} culled");
    }
    print_centre_counts();
    if ZERO_ALPHA.with(|on| *on) {
        let (kept, culled) = ZERO_ALPHA_COUNTS.with(|counts| counts.replace((0, 0)));
        println!("zero alpha: {kept} triangles kept, {culled} culled ({} by their texels)", ZERO_TEXEL_COUNT.with(|count| count.replace(0)));
    }
    // Debugging: REPLAY_RUN_STATS=1: index runs per primitive type (raw draws):
    // runs, vertices, triangles.
    if std::env::var_os("REPLAY_RUN_STATS").is_some() {
        let mut stats = std::collections::BTreeMap::<u16, (u32, u32, u32)>::new();
        let mut plain = (0u32, 0u32);
        let per_draw = std::env::var("REPLAY_RUN_STATS").as_deref() == Ok("2");
        for (index, draw) in frame.draws().iter().enumerate() {
            if draw.flags & draw_flags::INDEX_RUNS == 0 {
                plain.0 += 1;
                plain.1 += draw.index_count;
                if per_draw {
                    println!("run draw {index} flags {:x} runs 0 corners {} stitched 0", draw.flags, draw.index_count);
                }
                continue;
            }
            let runs = &frame.indices()[draw.first_index as usize..(draw.first_index + draw.index_count) as usize];
            if per_draw {
                let corners: u32 = runs.chunks_exact(3).map(|run| 3 * nativeres_core::frame::run_triangles(run[0], run[1])).sum();
                let stitched = nativeres_core::frame::stitched_strip_count(runs).unwrap_or(0);
                println!(
                    "run draw {index} flags {:x} runs {} corners {corners} stitched {stitched} key tex={} fb={:x} blend={:x} tests={:x} sc={},{},{},{} fog={:x} fmt={:x} colors={} transform={} bones={} first={:x}",
                    draw.flags, runs.len() / 3, draw.texture, draw.framebuffer, draw.blend, draw.tests,
                    draw.scissor_left, draw.scissor_top, draw.scissor_right, draw.scissor_bottom,
                    draw.fog_color, draw.vertex_format, draw.raw_colors, draw.transform, draw.bones, draw.first_vertex
                );
            }
            for run in runs.chunks_exact(3) {
                let entry = stats.entry(run[0]).or_default();
                entry.0 += 1;
                entry.1 += run[1] as u32;
                entry.2 += nativeres_core::frame::run_triangles(run[0], run[1]);
            }
        }
        for (primitive, (runs, vertices, triangles)) in &stats {
            println!("run stats: primitive {primitive} runs {runs} vertices {vertices} triangles {triangles} corners {}", 3 * triangles);
        }
        println!("run stats: draws without runs {} corners {}", plain.0, plain.1);
        // Raw draws of strips only, stitched as the Vita's `stripdraws`.
        let (mut draws, mut stitched, mut corners, mut unique, mut slots) = (0u32, 0u32, 0u32, 0u32, 0u32);
        for draw in frame.draws() {
            if draw.flags & draw_flags::INDEX_RUNS == 0 || draw.flags & draw_flags::RAW_VERTICES == 0 {
                continue;
            }
            let runs = &frame.indices()[draw.first_index as usize..(draw.first_index + draw.index_count) as usize];
            if runs.chunks_exact(3).any(|run| run[0] != 4) || runs.is_empty() {
                continue;
            }
            draws += 1;
            corners += runs.chunks_exact(3).map(|run| 3 * nativeres_core::frame::run_triangles(run[0], run[1])).sum::<u32>();
            stitched += nativeres_core::frame::stitched_strip_count(runs).unwrap_or(0);
            // Vertices the draw's runs use, each once (runs are ranges of vertices).
            let mut used: Vec<(u32, u32)> = runs.chunks_exact(3).map(|run| (run[2] as u32, run[2] as u32 + run[1] as u32)).collect();
            used.sort_unstable();
            let mut end = 0u32;
            for (first, last) in used {
                unique += last.saturating_sub(first.max(end));
                end = end.max(last);
            }
            slots += draw.vertex_count;
        }
        println!("run stats: strip-only raw draws {draws} stitched indices {stitched} corners {corners} unique vertices {unique} vertex slots {slots}");
    }
    // Debugging: REPLAY_FRAG_STATS=1, the fragments of every draw by what
    // becomes of them (frag_stats.rs).
    if late.within(&whole).is_some() {
        let coats: Vec<usize> = late.apart().filter(|(_, coat)| *coat).map(|(index, _)| index).collect();
        let [drawn, left_out] = BEHIND.with(|cell| cell.get());
        println!("late sky: draws {}..{} before draw {}, {} others between, coats {coats:?}; of its fragments {drawn} drawn, {left_out} left out", late.sky, late.clear, late.place, late.apart().count());
    }
    PASS.with(|cell| cell.set(Pass::Plain));
    if frag_stats::on() {
        frag_stats::print(frame);
    }
    if LAYER_DEPTH.with(|on| *on) > 0 {
        let [n, d] = LAYER_COUNTS.with(|c| c.get());
        println!("layer depth: {n} fragments of draws that only test depth, {d} decided otherwise than at the PSP pixel's centre");
        LAYER_DRAWS.with(|draws| {
            for (index, [fragments, differ]) in draws.borrow().iter().filter(|(_, [_, d])| *d > 0) {
                let draw = &frame.draws()[*index];
                println!("layer draw {index}: {differ} of {fragments} fb {:08x} blend {:08x} tests {:x} flags {:x}", draw.framebuffer, draw.blend, draw.tests, draw.flags);
            }
        });
    }
    if TIE_STATS.with(|on| *on) {
        TIE_COUNTS.with(|counts| {
            let counts = counts.borrow();
            let total: u32 = counts.values().sum();
            println!("tie stats: {} of {} draws, {total} fragments decided by whole units, {} depth-tested fragments (960x544)", counts.len(), frame.draws().len(), TESTED.with(|t| t.get()));
            for (draw, count) in counts.iter() {
                println!("  tie draw {draw}: {count}");
            }
        });
    }
    // Debugging: REPLAY_SAVE_DEPTH=<path> saves the screen's depth (960x544
    // little-endian f32, 0..1 = PSP depth / 65535; logs/lab/gow-depth-cmp.py
    // compares it with Sony's depth buffer read from the Vita).
    if let Ok(path) = std::env::var("REPLAY_SAVE_DEPTH") {
        let bytes: Vec<u8> = depth.iter().flat_map(|value| value.to_le_bytes()).collect();
        let _ = std::fs::write(path, bytes);
    }
    // Debugging: REPLAY_SAVE_OFFSCREEN=<hex address>:<png> saves that
    // off-screen picture (as the Vita's debug `showtarget` shows its target).
    if let Some((address, path)) = std::env::var("REPLAY_SAVE_OFFSCREEN").ok().and_then(|value| {
        let (address, path) = value.split_once(':')?;
        Some((u32::from_str_radix(address, 16).ok()?, path.to_string()))
    }) {
        if let Some((_, picture, _)) = offscreen.iter().find(|(framebuffer, _, _)| *framebuffer == address) {
            let opaque: Vec<u32> = picture.iter().map(|pixel| pixel | 0xFF00_0000).collect();
            let _ = crate::png::write_rgba(&path, WIDTH, HEIGHT, &opaque);
        }
    }
    FEEDBACK_CARRY.with(|carry| *carry.borrow_mut() = offscreen.iter().map(|(framebuffer, picture, _)| (*framebuffer, picture.clone())).collect());
    // Shown opaque, as NativeResPresentFrame does: the alpha is the game's
    // stencil, not meant for the screen. Debugging: REPLAY_KEEP_ALPHA=1
    // keeps it (the stencil in the PNG's alpha).
    if std::env::var_os("REPLAY_KEEP_ALPHA").is_none() {
        for pixel in &mut screen {
            *pixel |= 0xFF00_0000;
        }
    }
    screen
}

/// How many rows from the top of `texture` have only texels of alpha 255
/// (`ALL_ROWS_OPAQUE`: all), as core `texture::opaque_rows` says from the
/// source.
fn opaque_rows(texture: &Texture) -> u16 {
    match texture.pixels.chunks(texture.width.max(1)).position(|row| row.iter().any(|texel| texel >> 24 != 0xFF)) {
        Some(row) => row.min(u16::MAX as usize - 1) as u16,
        None => ALL_ROWS_OPAQUE,
    }
}

/// `picture` (960x544) from column `column` on, `beyond` right of its end: a
/// tile of an off-screen picture as a picture of its own.
fn from_column<T: Copy>(picture: &[T], column: usize, beyond: T) -> Vec<T> {
    let mut tile = vec![beyond; WIDTH * HEIGHT];
    for (to, from) in tile.chunks_exact_mut(WIDTH).zip(picture.chunks_exact(WIDTH)) {
        to[..WIDTH - column].copy_from_slice(&from[column..]);
    }
    tile
}

/// `from_column` undone: `tile` written to `picture` from column `column` on.
fn put_back<T: Copy>(picture: &mut [T], tile: &[T], column: usize) {
    for (to, from) in picture.chunks_exact_mut(WIDTH).zip(tile.chunks_exact(WIDTH)) {
        to[column..].copy_from_slice(&from[..WIDTH - column]);
    }
}

/// `texture` read from an off-screen picture (960x544, PSP pixels doubled):
/// its texel (x, y) is the picture's pixel (2x, 2y); outside the PSP's
/// 480x272 black. A 16-bit 565 framebuffer has no alpha: read opaque, as
/// with the texture's alpha ignored.
fn target_texture(texture: &TextureDescriptor, picture: &[u32]) -> Texture {
    let (width, height) = (texture.width as usize, texture.height as usize);
    let opaque = texture.format == format::BGR5650 || texture.flags & texture_flags::IGNORE_ALPHA != 0;
    let mut pixels = vec![0u32; width * height];
    for y in 0..height.min(HEIGHT / 2) {
        for x in 0..width.min(WIDTH / 2) {
            let pixel = picture[2 * y * WIDTH + 2 * x];
            pixels[y * width + x] = if opaque { pixel | 0xFF00_0000 } else { pixel };
        }
    }
    Texture { width, height, pixels, mask: None, levels: Vec::new() }
}

/// `--moved=<draw[-draw][:triangle-triangle]=dx,dy[,alpha[,scale]];...>`: those
/// draws' triangles moved by PSP pixels, their corners' alpha raised by `alpha`,
/// scaled about the screen's centre. For scenes whose stored picture is another
/// frame than the dumped list: a layer that scrolls (clouds, fog, the camera) is
/// put where that frame has it, and the rest of the error is ours.
#[derive(Clone, Debug, PartialEq)]
struct Move {
    draws: std::ops::RangeInclusive<usize>,
    triangles: std::ops::RangeInclusive<usize>,
    by: [f32; 4],
}

impl Move {
    fn apply(&self, corner: &mut FrameVertex) {
        let [dx, dy, alpha, scale] = self.by;
        let (centre_x, centre_y) = ((WIDTH / 4) as f32, (HEIGHT / 4) as f32);
        corner.x = (corner.x - centre_x) * scale + centre_x + dx;
        corner.y = (corner.y - centre_y) * scale + centre_y + dy;
        let moved = ((corner.color >> 24) as f32 + alpha).clamp(0.0, 255.0) as u32;
        corner.color = (corner.color & 0x00FF_FFFF) | (moved << 24);
    }
}

thread_local!(static MOVES: std::cell::RefCell<Vec<Move>> = const { std::cell::RefCell::new(Vec::new()) });

fn parse_moves(text: &str) -> Option<Vec<Move>> {
    let range = |text: &str| {
        let (first, last) = text.split_once('-').unwrap_or((text, text));
        Some(first.parse::<usize>().ok()?..=last.parse::<usize>().ok()?)
    };
    let one = |part: &str| {
        let (place, by) = part.split_once('=')?;
        let (draws, triangles) = match place.split_once(':') {
            Some((draws, triangles)) => (range(draws)?, range(triangles)?),
            None => (range(place)?, 0..=usize::MAX),
        };
        let given: Vec<f32> = by.split(',').map(|value| value.parse().ok()).collect::<Option<_>>()?;
        if !(2..=4).contains(&given.len()) {
            return None;
        }
        let mut by = [0.0, 0.0, 0.0, 1.0];
        by[..given.len()].copy_from_slice(&given);
        Some(Move { draws, triangles, by })
    };
    text.split(';').map(one).collect()
}

/// Takes `--moved=`'s text for the frames rendered from here on; false if it is malformed.
pub fn set_moves(text: &str) -> bool {
    parse_moves(text).map(|moves| MOVES.with(|cell| *cell.borrow_mut() = moves)).is_some()
}

/// Draws one of the frame's draws into `screen` (the shown framebuffer's
/// picture or an off-screen one).
fn draw_one(screen: &mut [u32], depth: &mut [f32], frame: &Frame, textures: &[Option<Texture>], draw: &Draw) {
    draw_one_black(screen, depth, frame, textures, draw, None);
}

/// `draw_one`, leaving out the triangles `black` says sample only black
/// texels (core black_texels); returns how many triangles were drawn and
/// how many left out.
fn draw_one_black(
    screen: &mut [u32],
    depth: &mut [f32],
    frame: &Frame,
    textures: &[Option<Texture>],
    draw: &Draw,
    black: Option<black_texels::BlackOutside>,
) -> (u32, u32) {
    let (mut kept, mut culled) = (0, 0);
    let texture = if draw.flags & draw_flags::TEXTURED != 0 {
        match textures.get(draw.texture as usize) {
            Some(Some(texture)) => Some(texture),
            _ => return (0, 0), // the Vita skips draws whose texture failed
        }
    } else {
        None
    };
    let index = (draw as *const Draw as usize - frame.draws().as_ptr() as usize) / core::mem::size_of::<Draw>();
    let zero_alpha = ZERO_ALPHA.with(|on| *on) && culls_zero_alpha(frame, draw);
    let texels = if ZERO_ALPHA.with(|on| *on) && ZERO_TEXELS.with(|on| *on) { texel_test(frame, draw, texture) } else { None };
    // A separate specular colour: the corners' primary colour, and the
    // specular as a second corner stream (the same corners, cut alike).
    let separate = SEPARATE_SPECULAR.load(std::sync::atomic::Ordering::Relaxed) && frame.separate_specular(draw);
    let part = if separate { nativeres_core::lighting::LitPart::Primary } else { nativeres_core::lighting::LitPart::Whole };
    let mut corners = frame.screen_corners_part(draw, part);
    let mut speculars = separate.then(|| frame.screen_corners_part(draw, nativeres_core::lighting::LitPart::Specular));
    let grid = GRID_SAMPLING.with(|cell| cell.get());
    // Sampled at the PSP pixel's centre: the PSP's pixels covered, on the GE's
    // planes (core texel_grid `placed_corners`; `--no-pixel-edges`: as before).
    let mut placed = Vec::new();
    if let Some(grid) = grid.filter(|grid| grid.is_placed()) {
        placed = vec![FrameVertex::default(); 3 * grid.triangles];
        if !nativeres_core::texel_grid::placed_corners(frame, draw, &grid, None, None, &mut placed) {
            placed.clear();
        }
    }
    let moves = MOVES.with(|moves| moves.borrow().iter().filter(|m| m.draws.contains(&index)).cloned().collect::<Vec<_>>());
    // A window frame's lines as plain color, what is left at the PSP pixel's
    // centre, as the Vita draws it (core texel_grid `line_tiles`;
    // `--no-line-tiles`: all of it at the centre).
    let mask = texture.and_then(|texture| texture.mask.as_ref()).filter(|_| black.is_none() && moves.is_empty() && !placed.is_empty());
    let split = grid.zip(mask).and_then(|(grid, mask)| nativeres_core::texel_grid::line_tiles::split_tiles(frame, draw, &grid, mask));
    if let Some(split) = &split {
        let lines = nativeres_core::texel_grid::line_tiles::untextured(draw);
        let mut pixels = 0;
        for line in split.lines() {
            let [left, top, right, bottom] = line.area.map(f32::from);
            pixels += (right - left) as u32 * (bottom - top) as u32;
            let corner = |x: f32, y: f32| FrameVertex { x, y, z: split.z, w: 1.0, color: line.color, fog: 1.0, ..FrameVertex::default() };
            let (top_right, bottom_left) = (corner(right, top), corner(left, bottom));
            for corners in [[corner(left, top), top_right, bottom_left], [top_right, corner(right, bottom), bottom_left]] {
                draw_triangle(screen, depth, &lines, None, corners, frame.dither_matrix_of(&lines), None);
            }
        }
        // Debugging: REPLAY_SHOW_GRID=1.
        if std::env::var_os("REPLAY_SHOW_GRID").is_some() {
            let left = split.centre().chunks_exact(6).map(|c| (c[4].x - c[0].x) * (c[4].y - c[0].y)).sum::<f32>();
            println!("line tiles: draw {index}: {pixels} PSP pixels in {} lines, {left} at the centre in {} triangles", split.lines().len(), split.centre().len() / 3);
        }
        placed = split.centre().to_vec();
    }
    let parts = split.is_some();
    let mut placed = placed.into_iter();
    let mut corners = std::iter::from_fn(move || {
        if parts {
            return placed.next();
        }
        let corner = corners.next()?;
        Some(placed.next().map_or(corner, |placed| FrameVertex { color: corner.color, ..placed }))
    });
    // The triangles that stay, in the tiles alone in which they can sample
    // non-black texels (core `BlackOutside::lit_tiles`, the Vita's
    // `blacktiles`; REPLAY_BLACK_TILES=0: everywhere).
    if let Some(black) = black.filter(|_| moves.is_empty() && std::env::var("REPLAY_BLACK_TILES").map_or(true, |value| value != "0")) {
        let stay: Vec<FrameVertex> =
            frame.screen_corners(draw).collect::<Vec<_>>().chunks_exact(3).filter(|t| black.keeps_triangle([&t[0], &t[1], &t[2]])).flatten().copied().collect();
        let indices: Vec<u16> = (0..stay.len() as u16).collect();
        if let Some(tiles) = black.lit_tiles(&stay, &indices).filter(|_| PART.with(|part| part.get().is_none())) {
            println!("black tiles: draw {index} in {} tiles, {} rectangles", tiles.count(), tiles.rects().count());
            PART.with(|part| part.set(Some(stencil_tiles::Part { as_is: tiles, ..Default::default() })));
        }
    }
    let mut triangle = 0;
    // The corners where the Vita draws them (core ge_math `GE_POSITIONS`,
    // `draw_positions`, `corner_position`, as vita draw.rs and its vertex
    // programs): transformed ones on the GE's 1/16 pixel grid toward the
    // viewport's centre, not for draws on the texel grid (core texel_grid),
    // whose sampling models the GE's positions already (`ge_offset`,
    // `placed_corners`); corners on a 2x sample line past the PSP pixel's
    // centre moved off it. (`REPLAY_EXACT_SAMPLE_LINES=1`: not moved, the
    // samples on an edge decided by the GE's rule instead, `SAMPLE_LINES`.)
    let centre = nativeres_core::texel_grid::viewport_centre(frame, draw);
    let (on_grid, on_lines) = nativeres_core::ge_math::draw_positions(centre.is_some(), grid.is_some());
    let positions = (on_grid, on_lines && !exact_sample_lines());
    // The texel rules this draw takes, as the Vita's programs (core ge_grid
    // `rules`, `applies`: not on the texel grid, not of our targets, no mip
    // levels; the nearest tie for transformed draws only, `transformed`).
    let levels = texture.map_or(1, |texture| 1 + texture.levels.len() as u32);
    let applies = RULES_APPLY.load(std::sync::atomic::Ordering::Relaxed) && grid.is_none() && nativeres_core::ge_grid::applies(false, false, levels);
    let mut rules = if applies { nativeres_core::ge_grid::rules() } else { nativeres_core::ge_grid::Rules::NONE };
    rules.cut = nativeres_core::ge_grid::cut_for(rules, draw.flags & draw_flags::LINEAR_FILTER != 0);
    rules.centre = applies && nativeres_core::ge_grid::centre_for(draw.flags & draw_flags::LINEAR_FILTER != 0);
    let transformed = nativeres_core::ge_grid::transformed(frame, draw);
    rules.tie &= rules.cut && transformed;
    // The texel shift, as the Vita adds it to the vertices' coordinates.
    let shift = match texture.filter(|_| applies) {
        Some(texture) => nativeres_core::ge_grid::shift(
            texture.width as u32,
            texture.height as u32,
            draw.flags & draw_flags::LINEAR_FILTER != 0,
            GE_FILTER_DRAW.load(std::sync::atomic::Ordering::Relaxed),
            transformed,
        ),
        None => [0.0; 2],
    };
    DRAW_SHIFT.with(|cell| cell.set(shift));
    DRAW_RULES.with(|cell| cell.set(rules));
    // The program the Vita takes for it (`PLAIN_PROGRAMS`).
    let plain = rules.centre
        && plain_programs()
        && texture.is_some_and(|texture| {
            let mut read = |offset: usize, bytes: usize, room: &mut [u32; nativeres_core::ge_grid::READ_WORDS]| {
                let from = draw.first_vertex as usize + offset;
                for (word, bytes) in room.iter_mut().zip(frame.raw_bytes().get(from..from + bytes)?.chunks(4)) {
                    let mut whole = [0; 4];
                    whole[..bytes.len()].copy_from_slice(bytes);
                    *word = u32::from_le_bytes(whole);
                }
                Some(0)
            };
            let linear = draw.flags & draw_flags::LINEAR_FILTER != 0;
            !nativeres_core::ge_grid::magnified(frame, draw, (texture.width as u32, texture.height as u32), linear, &mut read)
        });
    PLAIN_PROGRAM.with(|cell| cell.set(plain));
    if rules.centre {
        CENTRE_COUNTS.with(|cell| cell.borrow_mut().draws[plain as usize] += 1);
    }
    CENTRE_COUNTS.with(|cell| cell.borrow_mut().furthest = 0.0);
    let centre_counts = CENTRE_COUNTS.with(|cell| *cell.borrow());
    let on_ge_grid = |corner: &mut FrameVertex| {
        (corner.x, corner.y) = nativeres_core::ge_math::corner_position(corner.x, corner.y, centre, positions);
    };
    while let (Some(mut a), Some(mut b), Some(mut c)) = (corners.next(), corners.next(), corners.next()) {
        on_ge_grid(&mut a);
        on_ge_grid(&mut b);
        on_ge_grid(&mut c);
        for m in moves.iter().filter(|m| m.triangles.contains(&triangle)) {
            m.apply(&mut a);
            m.apply(&mut b);
            m.apply(&mut c);
        }
        let specular = speculars.as_mut().and_then(|s| Some([s.next()?.color, s.next()?.color, s.next()?.color]));
        TRIANGLE_SPECULAR.with(|cell| cell.set(specular));
        SNAP_OFFSET.with(|cell| cell.set(grid.map_or([0, 0], |grid| grid.offset(triangle))));
        triangle += 1;
        if black.is_some_and(|black| !black.keeps_triangle([&a, &b, &c])) {
            culled += 1;
            continue;
        }
        if zero_alpha || texels.is_some() {
            let corner = |vertex: &FrameVertex| {
                let zero = zero_alpha && vertex.color >> 24 == 0;
                texels.as_ref().map_or(zero_alpha::Corner::alpha_only(zero), |texels| texels.corner(zero, Some([vertex.u, vertex.v])))
            };
            let (ca, cb, cc) = (corner(&a), corner(&b), corner(&c));
            let by_texels = !(ca.zero && cb.zero && cc.zero) && texels.as_ref().is_some_and(|texels| texels.gone(&ca, &cb, &cc));
            ZERO_TEXEL_COUNT.with(|count| count.set(count.get() + by_texels as u32));
            let gone = ca.zero && cb.zero && cc.zero || by_texels;
            ZERO_ALPHA_COUNTS.with(|counts| {
                let (kept, culled) = counts.get();
                counts.set(if gone { (kept, culled + 1) } else { (kept + 1, culled) });
            });
            if gone {
                continue;
            }
        }
        kept += 1;
        // Debugging: REPLAY_COVER=x,y (960x544) prints every triangle covering
        // that pixel with its depth there, whether it passes or not.
        if let Some((px, py)) = std::env::var("REPLAY_COVER").ok().and_then(|value| {
            let (x, y) = value.split_once(',')?;
            Some((x.trim().parse::<f32>().ok()? + 0.5, y.trim().parse::<f32>().ok()? + 0.5))
        }) {
            let p = |v: &FrameVertex| (v.x * SCALE, v.y * SCALE);
            let (p0, p1, p2) = (p(&a), p(&b), p(&c));
            let area = edge(p0, p1, p2);
            if area != 0.0 {
                let w0 = edge(p1, p2, (px, py)) / area;
                let w1 = edge(p2, p0, (px, py)) / area;
                let w2 = edge(p0, p1, (px, py)) / area;
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let z = w0 * a.z + w1 * b.z + w2 * c.z;
                    println!("cover: draw {index} z {z:.6} ({:.1}) tests {:x} flags {:x} blend {:x} texture {} area {area:.0}", z * 65535.0, draw.tests, draw.flags, draw.blend, draw.texture);
                }
            }
        }
        let before = CENTRE_COUNTS.with(|cell| *cell.borrow());
        draw_triangle(screen, depth, draw, texture, [a, b, c], frame.dither_matrix_of(draw), frame.stencil_state_of(draw).filter(|_| {
            // Debugging: REPLAY_NO_STENCIL=<first>-<last> draws those draws
            // without their stencil state (which marks or tests matter).
            let range = std::env::var("REPLAY_NO_STENCIL").ok().and_then(|value| {
                let (a, b) = value.split_once('-')?;
                Some(a.parse::<usize>().ok()?..=b.parse::<usize>().ok()?)
            });
            !range.is_some_and(|range| range.contains(&index))
        }));
        if let (true, false, true, Some(texture)) = (rules.centre, plain, plain_programs(), texture) {
            let linear = draw.flags & draw_flags::LINEAR_FILTER != 0;
            let size = [texture.width as f32, texture.height as f32];
            let magnified = nativeres_core::ge_grid::triangle_magnified(&[a, b, c], size, nativeres_core::ge_grid::limit(linear), draw.transform == 0);
            CENTRE_COUNTS.with(|cell| cell.borrow_mut().note_triangle(&before, magnified, linear));
        }
    }
    if rules.centre && std::env::var("REPLAY_PLAIN_PROGRAMS").is_ok_and(|value| value == "2") {
        print_centre_draw(frame, draw, index, &centre_counts);
    }
    (kept, culled)
}

/// True where the Vita's draw loop leaves `draw`'s triangles with three
/// corners of alpha 0 out (draw.rs `cull_zero_alpha`): the draw keeps the
/// target there (core `zero_alpha::keeps_target`, or fails its alpha test,
/// `zero_alpha::rejects_zero`), and its vertices' final
/// alphas are known: raw vertices with a colour of their own that the colour
/// rules leave at 0, or screen-space vertices of the frame.
fn culls_zero_alpha(frame: &Frame, draw: &Draw) -> bool {
    use nativeres_core::zero_alpha;
    // (Faded layers: draw.rs `FADED_LAYERS`.)
    let one_depth = || {
        use nativeres_core::plane_depth::{depths, Vertices};
        let stored = frame.stored_indices(draw)?;
        depths(frame, draw, stored, Vertices::of(frame, draw, None)?).one()
    };
    let faded = || draw.flags & draw_flags::RAW_VERTICES != 0 && zero_alpha::rejects_zero(draw) && one_depth().is_some();
    if !zero_alpha::keeps_target(frame, draw) && !faded() {
        return false;
    }
    if draw.flags & draw_flags::RAW_VERTICES != 0 {
        draw.flags & draw_flags::RAW_SPRITES == 0
            && frame.raw_colors_of(draw).is_some_and(zero_alpha::raw_zero_stays_zero)
            && zero_alpha::RawAlphas::new(nativeres_core::vertex::VertexFormat(draw.vertex_format), &[]).is_some()
    } else {
        draw.transform == 0 && draw.flags & draw_flags::CACHED_VERTICES == 0
    }
}

/// The Vita's texel test for `draw` (draw.rs `texel_test`): a draw that keeps
/// the target at alpha 0 or whose alpha test fails it,
/// textured without mip levels, its texture with a mask, vertices whose texture coordinates the CPU knows (raw ones with
/// their own: `zero_alpha::RawUv`; the frame's screen-space ones), at most
/// the Vita's 4,096 indices; 4-bit indices transparent by the frame's palette.
fn texel_test<'a>(frame: &Frame, draw: &Draw, texture: Option<&'a Texture>) -> Option<zero_alpha::TexelTest<'a>> {
    use nativeres_core::texture::{format, palette_rgba, TexelMask};
    let mask = texture?.mask.as_ref()?;
    if draw.flags & draw_flags::MIPS != 0 || !(zero_alpha::keeps_target(frame, draw) || zero_alpha::rejects_zero(draw)) || draw.index_count > 4096 {
        return None;
    }
    if draw.flags & draw_flags::RAW_VERTICES != 0 {
        let (_, camera) = frame.raw_transform_of(draw)?;
        let colors = frame.raw_colors_of(draw)?;
        if draw.flags & draw_flags::RAW_SPRITES != 0 || zero_alpha::RawUv::new(nativeres_core::vertex::VertexFormat(draw.vertex_format), camera, colors).is_none() {
            return None;
        }
    } else if draw.transform != 0 || draw.flags & draw_flags::CACHED_VERTICES != 0 {
        return None;
    }
    let descriptor = frame.textures().get(draw.texture as usize)?;
    let transparent = if descriptor.format == format::CLUT4 {
        let words = &frame.palette_words[..(frame.palette_word_count as usize).min(frame.palette_words.len())];
        let start = (descriptor.palette_offset as usize).min(words.len());
        let end = (start + descriptor.palette_word_count as usize).min(words.len());
        let mut table = [0u32; 256];
        palette_rgba(descriptor, &words[start..end], &mut table);
        (0..16).filter(|&k| table[k] >> 24 == 0).fold(0u16, |bits, k| bits | 1 << k)
    } else {
        TexelMask::DIRECT_TRANSPARENT
    };
    Some(zero_alpha::TexelTest::new(
        mask,
        transparent,
        [descriptor.width.trailing_zeros() as u8, descriptor.height.trailing_zeros() as u8],
        draw.flags & draw_flags::LINEAR_FILTER != 0,
        [draw.flags & draw_flags::CLAMP_U != 0, draw.flags & draw_flags::CLAMP_V != 0],
    ))
}

/// A texture that is the PSP framebuffer the frame doesn't draw into: a
/// 32-bit VRAM texture at least the screen's size (MTX's motion blur samples
/// the previous frame this way). The Vita samples its own render target
/// for it, not VRAM; the dump's VRAM copy of it is empty (the plugin isn't
/// asked to copy our targets). The replay uses the dump's original picture
/// instead, Sony's last shown frame, as the Vita seeds a target that holds
/// nothing (SeedTargetFromSony).
fn other_framebuffer(texture: &TextureDescriptor, frame: &Frame) -> bool {
    let address = nativeres_core::memory::fold_vram_mirror(texture.address & 0x0FFF_FFFF);
    (nativeres_core::memory::VRAM_START..nativeres_core::memory::VRAM_END).contains(&address)
        && texture.format == 3
        && texture.width >= 480
        && texture.height >= 272
        && address != frame.shown_framebuffer
}

/// `picture` as `texture` (its size; outside the picture black). Its alpha
/// is the PSP's stencil, not Sony's picture's (always 255): 0, as MTX's
/// clear leaves it; 255 where the draw switches the texture alpha off
/// (`IGNORE_ALPHA`). So a blur that took its weight from the alpha (the
/// slot-8 bug) comes out without blur here and fails the regression.
fn framebuffer_texture(texture: &TextureDescriptor, picture: &OriginalPicture) -> Texture {
    let (width, height) = (texture.width as usize, texture.height as usize);
    let forced_alpha = if texture.flags & texture_flags::IGNORE_ALPHA != 0 { 0xFF00_0000 } else { 0 };
    let mut pixels = vec![0u32; width * height];
    for y in 0..picture.height.min(height) {
        for x in 0..picture.width.min(width) {
            pixels[y * width + x] = (picture.pixels[y * picture.width + x] & 0x00FF_FFFF) | forced_alpha;
        }
    }
    Texture { width, height, pixels, mask: None, levels: Vec::new() }
}

fn decode(texture: &TextureDescriptor, frame: &Frame, memory: &DumpMemory) -> Option<Texture> {
    let data = memory.bytes(texture.address, data_size(texture)?)?;
    let start = texture.palette_offset as usize;
    let palette = frame.palette_words.get(start..start + texture.palette_word_count as usize)?;
    let (width, height) = (texture.width as usize, texture.height as usize);
    let mut pixels = vec![0u32; width * height];
    decode_texture(&data, texture, palette, &mut pixels, width).ok()?;
    let mask = nativeres_core::texture::texel_mask(&data, texture);
    Some(Texture { width, height, pixels, mask, levels: Vec::new() })
}

/// The mip levels 1.. of frame texture `index` (`Frame::texture_levels`),
/// as far as they decode; none for a texture without levels.
fn decode_levels(texture: &TextureDescriptor, index: usize, frame: &Frame, memory: &DumpMemory) -> Vec<Texture> {
    let count = nativeres_core::frame::texture_level_count(texture) as usize;
    let levels = frame.texture_levels(index);
    (1..count).map_while(|level| decode(&nativeres_core::texture::level_descriptor(texture, levels, level), frame, memory)).collect()
}

/// Setting `slopemip` (`--slope-mip`): a draw in the GE's slope level mode
/// samples the level the GE picks for the pixel's 1/w `q` (core
/// `texture::slope_level`), the next one mixed in by the fraction as the GE
/// does on 8-bit values: (next f + this (16 - f)) >> 4 (ppsspp-ref
/// GPU/Software/Sampler.cpp). None for other draws.
fn slope_sample(texture: &Texture, draw: &Draw, u: f32, v: f32, q: f32, filter: Filter) -> Option<Color> {
    if draw.flags & draw_flags::MIP_SLOPE == 0 || draw.flags & draw_flags::MIPS == 0 || texture.levels.is_empty() {
        return None;
    }
    let linear = draw.flags & draw_flags::MIP_LINEAR != 0;
    let (level, fraction) =
        nativeres_core::texture::slope_level(draw_flags::slope_base(draw.flags), q, texture.levels.len() as u32, linear);
    let at = |level: u32| if level == 0 { texture } else { &texture.levels[level as usize - 1] };
    let this = sample(at(level), draw, u, v, filter);
    if fraction == 0 {
        return Some(this);
    }
    let (a, b) = (this.to_rgba(), sample(at(level + 1), draw, u, v, filter).to_rgba());
    let mixed = (0..4).fold(0u32, |out, c| {
        out | (((((a >> (8 * c)) & 0xFF) * (16 - fraction) + ((b >> (8 * c)) & 0xFF) * fraction) >> 4) << (8 * c))
    });
    Some(Color::from_rgba(mixed))
}

/// How a draw into an 8-bit target blends where not simply as its state says
/// (`blend_way`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlendWay {
    AsBefore,
    /// A sprite cut out by its palette: GXM's blend (core `cutout_draw`).
    Cutout,
    /// Core flat_color `Plan`: nothing to draw; GXM's blend; that or no blend
    /// with the color handed on; the program of one-color triangles.
    Nothing,
    Gxm,
    Plain,
    Flat,
}

/// What the Vita's draw.rs decides for `draw` (`draw_textured`, `draw_colored`).
fn blend_way(frame: &Frame, draw: &Draw, keep_target_alpha: bool) -> BlendWay {
    use nativeres_core::flat_color::Plan;
    use nativeres_core::frame::{ReadVariant, ReadWay};
    let exact = GE_BLEND_FRAME.load(std::sync::atomic::Ordering::Relaxed) && frame.stencil_state_of(draw).is_none();
    let variant = wide_variant(draw.flags, draw.blend, keep_target_alpha).filter(|_| exact);
    let range = draw.first_vertex as usize..(draw.first_vertex + draw.vertex_count) as usize;
    let vertices = || frame.vertices.get(range.clone()).unwrap_or(&[]);
    if draw.flags & draw_flags::TEXTURED != 0 {
        let wide = matches!(variant, Some(ReadVariant::Fast { way: ReadWay::Normal | ReadWay::Add, wide: true, keep_alpha: true, .. }));
        let grid = nativeres_core::texel_grid::grid_sampling(frame, draw);
        if !wide || draw.tests & test_flags::ALPHA_TEST != 0 || grid.is_some_and(|grid| !grid.is_nearest()) {
            return BlendWay::AsBefore;
        }
        let nearest = Draw { flags: if grid.is_some() { draw.flags & !draw_flags::LINEAR_FILTER } else { draw.flags }, ..*draw };
        let Some(texture) = frame.textures().get(draw.texture as usize).filter(|texture| matches!(texture.format, 4..=7)) else {
            return BlendWay::AsBefore;
        };
        let start = texture.palette_offset as usize;
        let Some(words) = frame.palette_words.get(start..start + texture.palette_word_count as usize) else {
            return BlendWay::AsBefore;
        };
        let mut table = [0u32; 256];
        nativeres_core::texture::palette_rgba(texture, words, &mut table);
        let entries = nativeres_core::opaque_source::opaque_table_entries(&table);
        let cutout = nativeres_core::opaque_source::palette_texture_cutout(texture.format, entries)
            && nativeres_core::opaque_source::cutout_draw(&nearest)
            && vertices().iter().all(|vertex| vertex.color >> 24 == 0xFF);
        return if cutout { BlendWay::Cutout } else { BlendWay::AsBefore };
    }
    let wide_normal = variant.is_some_and(|variant| variant.for_flat_source().is_some());
    let whole = nativeres_core::frame::target_channel_bits(draw.flags).is_none() && frame.stencil_state_of(draw).is_none();
    if draw.flags & (draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES) != 0 || draw.transform != 0 || !(wide_normal || (whole && variant.is_none())) {
        return BlendWay::AsBefore;
    }
    match nativeres_core::flat_color::plan(draw, vertices(), frame.stored_list(draw).unwrap_or(&[]), wide_normal) {
        Plan::AsBefore => BlendWay::AsBefore,
        Plan::Nothing => BlendWay::Nothing,
        Plan::NoRead { flat: false } => BlendWay::Gxm,
        Plan::NoRead { flat: true } => BlendWay::Plain,
        Plan::Runs(_) => BlendWay::Flat,
    }
}

/// Scissor rectangle in screen pixels: [left, right) x [top, bottom).
fn scissor(draw: &Draw) -> (i32, i32, i32, i32) {
    let left = draw.scissor_left as i32 * 2;
    let top = draw.scissor_top as i32 * 2;
    let right = ((draw.scissor_right as i32 + 1) * 2).min(WIDTH as i32);
    let bottom = ((draw.scissor_bottom as i32 + 1) * 2).min(HEIGHT as i32);
    let tile = REGION_CLIP_TILE.with(|tile| *tile);
    if tile > 1 {
        let up = |edge: i32, limit: usize| ((edge + tile - 1) / tile * tile).min(limit as i32);
        return (left / tile * tile, top / tile * tile, up(right, WIDTH), up(bottom, HEIGHT));
    }
    (left, top, right, bottom)
}

/// The GE's compare functions (depth and alpha test): NEVER, ALWAYS, EQUAL,
/// NOTEQUAL, LESS, LEQUAL, GREATER, GEQUAL. True if `value` passes against
/// `reference`.
fn passes<T: PartialOrd>(function: u32, value: T, reference: T) -> bool {
    match function & 7 {
        0 => false,
        1 => true,
        2 => value == reference,
        3 => value != reference,
        4 => value < reference,
        5 => value <= reference,
        6 => value > reference,
        _ => value >= reference,
    }
}

/// `stencil`: the draw's exact stencil state (core `blend::stencil`): its
/// test reads the target's alpha (the PSP's stencil) before anything is
/// written, its value replaces the alpha where the draw writes.
fn draw_triangle(
    screen: &mut [u32],
    depth: &mut [f32],
    draw: &Draw,
    texture: Option<&Texture>,
    corners: [FrameVertex; 3],
    dither_matrix: u64,
    stencil: Option<StencilState>,
) {
    let target_bits = nativeres_core::frame::target_channel_bits(draw.flags);
    let position = |vertex: &FrameVertex| (vertex.x * SCALE, vertex.y * SCALE);
    let [p0, p1, p2] = [position(&corners[0]), position(&corners[1]), position(&corners[2])];

    let area = edge(p0, p1, p2);
    if area == 0.0 {
        return;
    }
    // Back-face culling (`draw_flags::CULL`): CULL_CCW keeps area > 0.
    if draw.flags & draw_flags::CULL != 0 && (area > 0.0) != (draw.flags & draw_flags::CULL_CCW != 0) {
        return;
    }
    // The corners' separate specular colours (`TRIANGLE_SPECULAR`).
    let specular = TRIANGLE_SPECULAR.with(|cell| cell.get());
    // Make the triangle counter-clockwise so all edge values are positive inside.
    let (corners, specular, p1, p2, area) = if area < 0.0 {
        ([corners[0], corners[2], corners[1]], specular.map(|s| [s[0], s[2], s[1]]), p2, p1, -area)
    } else {
        (corners, specular, p1, p2, area)
    };
    let speculars = specular.map(|s| s.map(Color::from_rgba));
    if frag_stats::on() {
        frag_stats::corners_fog(corners.map(|corner| corner.fog));
    }

    let (scissor_left, scissor_top, scissor_right, scissor_bottom) = scissor(draw);
    let min_x = (p0.0.min(p1.0).min(p2.0).floor() as i32).max(scissor_left).max(0);
    let max_x = (p0.0.max(p1.0).max(p2.0).ceil() as i32).min(scissor_right);
    let min_y = (p0.1.min(p1.1).min(p2.1).floor() as i32).max(scissor_top).max(0);
    let max_y = (p0.1.max(p1.1).max(p2.1).ceil() as i32).min(scissor_bottom);

    let colors = corners.map(|corner| Color::from_rgba(corner.color));
    let color_scale = if draw.flags & draw_flags::DOUBLE_COLOR != 0 { 2.0 } else { 1.0 };
    let depth_test = draw.tests & test_flags::DEPTH_TEST != 0;
    let depth_function = draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT;
    let depth_write = depth_test && draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0;
    let alpha_test = draw.tests & test_flags::ALPHA_TEST != 0;
    let alpha_function = draw.tests >> test_flags::ALPHA_FUNCTION_SHIFT;
    let alpha_reference = (draw.tests >> test_flags::ALPHA_REFERENCE_SHIFT) & 0xFF;
    let alpha_mask = draw.tests >> test_flags::ALPHA_MASK_SHIFT;
    // Normal and additive blends into 8-bit targets blend as the GE does,
    // as the Vita's frame-read programs for them (core `wide_variant`; the
    // Vita leaves other draws with a stencil state to GXM, but those that
    // write a value without a test go to its generic program, core
    // `wide_stencil_write`), in frames that read their targets' alpha
    // (`GE_BLEND_FRAME`).
    // 2 x source alpha: by the Vita's flat sibling (`blend_channels`), and
    // by its generic frame-read program where that one can't.
    let doubles = nativeres_core::blend::doubles_source_alpha(draw.blend) && (draw.flags & draw_flags::FOG != 0 || alpha_test);
    let way = BLEND_WAY.with(|way| way.get());
    // A triangle of one color of a draw of such panels: the source's term as
    // the program gets it (core flat_color).
    let term = (way == BlendWay::Flat && corners[0].color == corners[1].color && corners[0].color == corners[2].color)
        .then(|| Color::from_rgba(nativeres_core::flat_color::source_term(corners[0].color)));
    let ge_exact = !matches!(way, BlendWay::Cutout | BlendWay::Gxm | BlendWay::Plain) && (GE_BLEND_FRAME.load(std::sync::atomic::Ordering::Relaxed) || doubles)
        && target_bits.is_none()
        && match stencil {
            None => wide_variant(draw.flags, draw.blend, true).is_some(),
            Some(_) => nativeres_core::frame::wide_stencil_write(draw.flags, draw.blend, stencil),
        };
    // Blends into 16-bit targets: the Vita's frame-read programs blend the
    // colour with the GE's terms too (`SIXTEEN_BIT_GE_BLEND`); a draw whose
    // colour mask keeps the target's colour keeps it.
    let ge_16_bit = target_bits.is_some()
        && draw.blend & BLEND_ENABLED != 0
        && channel_mask(draw.blend).rgb
        && SIXTEEN_BIT_GE_BLEND.load(std::sync::atomic::Ordering::Relaxed);
    let native = NATIVE_DRAW.load(std::sync::atomic::Ordering::Relaxed);
    // Off the texel grid (core texel_grid, which samples its draws itself).
    let centre_texels = DRAW_RULES.with(|cell| cell.get()).centre;
    let sample_lines = exact_sample_lines();
    let hole = HOLE.with(|hole| hole.get());
    let pass = PASS.with(|cell| cell.get());
    let part = PART.with(|part| part.get());
    let state = stencil;
    for y in min_y..max_y {
        for x in min_x..max_x {
            if hole.is_some_and(|[left, top, right, bottom]| x >= left && x < right && y >= top && y < bottom) {
                continue;
            }
            let mut stencil = state;
            if let Some(part) = &part {
                let tile = nativeres_core::scissor::TILE as i32;
                let (column, row) = ((x / tile) as usize, (y / tile) as usize);
                if part.untested.contains(column, row) {
                    stencil = None;
                } else if !part.as_is.contains(column, row) {
                    continue;
                }
            }
            let (psp_x, psp_y) = ((x & !1) as f32 + 1.0, (y & !1) as f32 + 1.0);
            let center = if native {
                ((x & !1) as f32 + 1.0, (y & !1) as f32 + 1.0) // REPLAY_NATIVE: the PSP pixel's centre
            } else {
                (x as f32 + 0.5, y as f32 + 0.5)
            };
            let w0 = edge(p1, p2, center);
            let w1 = edge(p2, p0, center);
            let w2 = edge(p0, p1, center);
            // `SAMPLE_LINES`: a 2x sample on an edge takes its PSP pixel
            // centre's side (core ge_math `sample_on_edge_inside`).
            let covers = |w: f32, a: (f32, f32), b: (f32, f32)| {
                if w == 0.0 && sample_lines {
                    return nativeres_core::ge_math::sample_on_edge_inside(edge(a, b, (psp_x, psp_y)), inside(0.0, a, b));
                }
                inside(w, a, b)
            };
            if !(covers(w0, p1, p2) && covers(w1, p2, p0) && covers(w2, p0, p1)) {
                continue;
            }
            // Screen-space weights of the three corners.
            let linear = [w0 / area, w1 / area, w2 / area];
            // Depth is z / w, which is linear on the screen.
            let index = y as usize * WIDTH + x as usize;
            // Debugging: REPLAY_DEPTH_CENTER=1 takes the depth at the PSP pixel's
            // centre (the fragment program's plane from derivatives), coverage at 2x.
            let layer_mode = LAYER_DEPTH.with(|mode| *mode);
            let layer = depth_test && !depth_write && layer_mode > 0;
            let z = if DEPTH_CENTER.with(|on| *on) && !layer {
                let psp_center = ((x & !1) as f32 + 1.0, (y & !1) as f32 + 1.0);
                let weights = [edge(p1, p2, psp_center) / area, edge(p2, p0, psp_center) / area, edge(p0, p1, psp_center) / area];
                psp_depth(weights, &corners)
            } else if layer && layer_mode >= 2 {
                // The plane's steps per 2x pixel, then the bias toward passing.
                let at = |point: (f32, f32)| psp_depth_plane([edge(p1, p2, point) / area, edge(p2, p0, point) / area, edge(p0, p1, point) / area], &corners);
                let here = at(center);
                let step_x = (at((center.0 + 1.0, center.1)) - here).abs();
                let step_y = (at((center.0, center.1 + 1.0)) - here).abs();
                let bias = if layer_mode == 2 { step_x.max(step_y) } else { 0.5 * (step_x + step_y) };
                let toward = if depth_function & 7 >= 6 { bias } else { -bias };
                (here + toward + 0.01).floor() / 65535.0
            } else {
                psp_depth(linear, &corners)
            };
            if layer && DEPTH_CENTER.with(|on| *on) {
                let psp_center = ((x & !1) as f32 + 1.0, (y & !1) as f32 + 1.0);
                let weights = [edge(p1, p2, psp_center) / area, edge(p2, p0, psp_center) / area, edge(p0, p1, psp_center) / area];
                let centre_z = psp_depth(weights, &corners);
                let differs = passes(depth_function, z, depth[index]) != passes(depth_function, centre_z, depth[index]);
                LAYER_COUNTS.with(|c| {
                    let [n, d] = c.get();
                    c.set([n + 1, d + differs as u64]);
                });
                LAYER_DRAWS.with(|draws| {
                    let mut draws = draws.borrow_mut();
                    let entry = draws.entry(CURRENT_DRAW.with(|d| d.get())).or_insert([0; 2]);
                    entry[0] += 1;
                    entry[1] += differs as u32;
                });
            }
            // Debugging: REPLAY_TIE_STATS=1 counts the fragments whose depth test
            // the PSP's whole units decide differently from the GPU's own float
            // depth (`TIE_COUNTS`, printed per draw at the frame's end).
            // The float model keeps a depth buffer of its own (per target).
            if depth_test && TIE_STATS.with(|on| *on) {
                TESTED.with(|t| t.set(t.get() + 1));
                let float_z = linear[0] * corners[0].z + linear[1] * corners[1].z + linear[2] * corners[2].z;
                FLOAT_DEPTH.with(|buffers| {
                    let mut buffers = buffers.borrow_mut();
                    let buffer = buffers.entry(depth.as_ptr() as usize).or_insert_with(|| vec![1.0f32; WIDTH * HEIGHT]);
                    let float_passes = passes(depth_function, float_z, buffer[index]);
                    if passes(depth_function, z, depth[index]) != float_passes {
                        TIE_COUNTS.with(|counts| *counts.borrow_mut().entry(CURRENT_DRAW.with(|d| d.get())).or_insert(0) += 1);
                    }
                    if float_passes && depth_write {
                        buffer[index] = float_z;
                    }
                });
            }
            let counting = frag_stats::on();
            if counting {
                let depth_fails = depth_test && !passes(depth_function, z, depth[index]);
                let stencil_fails = !depth_fails && stencil.is_some_and(|state| !state.passes((screen[index] >> 24) as u8));
                frag_stats::covered(x as usize, y as usize, depth_test && depth[index] == 1.0, depth_fails, stencil_fails);
            }
            if pass != Pass::Plain && pass != Pass::World {
                let marked = MARKS.with(|marks| marks.borrow()[index]);
                if pass == Pass::Behind {
                    BEHIND.with(|cell| cell.set([cell.get()[0] + !marked as u64, cell.get()[1] + marked as u64]));
                }
                if (pass == Pass::Shade && !marked) || (pass == Pass::Behind && marked) {
                    continue;
                }
            }
            if depth_test && !passes(depth_function, z, depth[index]) {
                continue;
            }
            if stencil.is_some_and(|state| !state.passes((screen[index] >> 24) as u8)) {
                continue;
            }

            // Whether all its texels are transparent, all four fail the alpha test (`frag_stats::texels_seen`).
            let mut seen = (false, false);
            let source = match texture {
                Some(texture) => {
                    // Perspective: weights in proportion to 1 / w.
                    // A draw sampled at the PSP pixel's centre (core
                    // texel_grid `CENTRE_OFFSET`): its texture coordinates
                    // there, as the TEXEL_SNAP programs take them (uv +
                    // ddx(uv) dx + ddy(uv) dy).
                    let at_centre = !native && SNAP_OFFSET.with(|cell| cell.get()) == [nativeres_core::texel_grid::CENTRE_OFFSET; 2];
                    let psp_center = ((x & !1) as f32 + 1.0, (y & !1) as f32 + 1.0);
                    let uv_at = |point: (f32, f32)| {
                        let weights = [edge(p1, p2, point) / area, edge(p2, p0, point) / area, edge(p0, p1, point) / area];
                        let over_w = [0, 1, 2].map(|i| weights[i] / corners[i].w);
                        let total: f32 = over_w.iter().sum();
                        let b = over_w.map(|weight| weight / total);
                        (b[0] * corners[0].u + b[1] * corners[1].u + b[2] * corners[2].u, b[0] * corners[0].v + b[1] * corners[1].v + b[2] * corners[2].v, total)
                    };
                    let (u, v, total) = if at_centre {
                        uv_at(psp_center)
                    } else if !native && centre_texels {
                        // `CENTRE_TEXELS`: along each screen axis where the
                        // texture is magnified past the GE's sample steps,
                        // the PSP centre's coordinate, as a fragment program
                        // has it: uv + ddx(uv) dx + ddy(uv) dy (one 2x pixel
                        // on, in its 2x2 block; dx, dy = +-1/2).
                        let here = uv_at(center);
                        let right = uv_at((center.0 + 1.0, center.1));
                        let below = uv_at((center.0, center.1 + 1.0));
                        let (dx, dy) = ((right.0 - here.0, right.1 - here.1), (below.0 - here.0, below.1 - here.1));
                        // Texels per PSP pixel (two 2x pixels).
                        let (w, h) = (2.0 * texture.width as f32, 2.0 * texture.height as f32);
                        let [cx, cy] = nativeres_core::ge_math::psp_centre_axes(
                            [dx.0 * w, dx.1 * h],
                            [dy.0 * w, dy.1 * h],
                            draw.flags & draw_flags::LINEAR_FILTER != 0,
                        );
                        let plain = PLAIN_PROGRAM.with(|cell| cell.get());
                        let moved = cx && (dx.0 != 0.0 || dx.1 != 0.0) || cy && (dy.0 != 0.0 || dy.1 != 0.0);
                        CENTRE_COUNTS.with(|cell| {
                            let counts = &mut cell.borrow_mut();
                            counts.pixels[plain as usize] += 1;
                            counts.moved[plain as usize] += moved as u64;
                            counts.whole += (cx && cy) as u64;
                            if moved {
                                // How far the sample moves (texels), at most.
                                let far = |on: bool, d: (f32, f32)| if on { (d.0 * w).abs().max((d.1 * h).abs()) / 4.0 } else { 0.0 };
                                counts.furthest = counts.furthest.max(far(cx, dx) + far(cy, dy));
                            }
                        });
                        let ox = if cx && !plain { psp_center.0 - center.0 } else { 0.0 };
                        let oy = if cy && !plain { psp_center.1 - center.1 } else { 0.0 };
                        (here.0 + dx.0 * ox + dy.0 * oy, here.1 + dx.1 * ox + dy.1 * oy, here.2)
                    } else {
                        uv_at(center)
                    };
                    let shift = DRAW_SHIFT.with(|cell| cell.get());
                    let (u, v) = (u + shift[0], v + shift[1]);
                    if counting && !texture.pixels.is_empty() {
                        // (The filter's four texels: from half a texel before.)
                        let (x, y) = (u * texture.width as f32 - 0.5, v * texture.height as f32 - 0.5);
                        let texel = |x: f32, y: f32| {
                            let wrap = |at: f32, size: usize, clamp: u32| if draw.flags & clamp != 0 { (at as i64).clamp(0, size as i64 - 1) } else { (at as i64).rem_euclid(size as i64) } as usize;
                            texture.pixels[wrap(y, texture.height, draw_flags::CLAMP_V) * texture.width + wrap(x, texture.width, draw_flags::CLAMP_U)]
                        };
                        let every = |fits: &dyn Fn(u32) -> bool| {
                            [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].iter().all(|(dx, dy)| fits(texel(x.floor() + dx, y.floor() + dy) >> 24))
                        };
                        let fails = |alpha: u32| !passes(alpha_function, alpha & alpha_mask, alpha_reference & alpha_mask);
                        seen = (every(&|alpha| alpha == 0), alpha_test && every(&fails));
                    }
                    // `total` is the pixel's 1/w, linear on the screen (the GE's q).
                    let texel = slope_sample(texture, draw, u, v, total, draw_filter())
                        .unwrap_or_else(|| sample(texture, draw, u, v, draw_filter()));
                    // Colour and fog: linear on the screen, as the PSP shades.
                    let specular = speculars.map(|s| Color::weighted(s, linear));
                    ge_shade(texel, Color::weighted(colors, linear), specular, fog_at(linear, &corners), draw, color_scale)
                }
                None => {
                    let color = Color::weighted(colors, linear);
                    let color = if way == BlendWay::Plain { color } else { plain_color(color) };
                    // Untextured: the specular's whole part added, undoubled
                    // (ppsspp-ref Rasterizer.cpp DoubleSecondaryColor needs
                    // textures).
                    match speculars.map(|s| Color::weighted(s, linear)) {
                        Some(s) => {
                            let add = |c: f32, s: f32| (c + (s.clamp(0.0, 1.0) * 255.0 + 0.01).floor() / 255.0).min(1.0);
                            Color { r: add(color.r, s.r), g: add(color.g, s.g), b: add(color.b, s.b), a: color.a }
                        }
                        None => color,
                    }
                }
            };

            if alpha_test {
                let alpha = (source.a.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                if !passes(alpha_function, alpha & alpha_mask, alpha_reference & alpha_mask) {
                    if lab_zero_test() {
                        note_zero_test(draw, alpha, target_bits, dither_matrix, index, screen[index]);
                    }
                    if counting {
                        frag_stats::alpha_killed();
                        frag_stats::texels_seen((x as usize, y as usize), seen.0, seen.1, false);
                    }
                    continue;
                }
            }
            if counting {
                frag_stats::texels_seen((x as usize, y as usize), seen.0, seen.1, true);
                frag_stats::written(x as usize, y as usize);
                frag_stats::source([source.r, source.g, source.b, source.a].map(|value| (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8));
            }
            if matches!(pass, Pass::World | Pass::Clear) {
                MARKS.with(|marks| marks.borrow_mut()[index] = pass == Pass::World);
            }
            if depth_write {
                depth[index] = z;
            }
            let pixel = &mut screen[index];
            let destination = Color::from_rgba(*pixel);
            *pixel = if let Some(term) = term {
                let channel = |term: f32, target: f32| nativeres_core::flat_color::flat_blend(term, source.a, target).clamp(0.0, 255.0) / 255.0;
                Color { r: channel(term.r, destination.r), g: channel(term.g, destination.g), b: channel(term.b, destination.b), a: destination.a }
            } else if ge_exact {
                ge_blend(draw.blend, source, destination)
            } else if ge_16_bit {
                // The colour from the GE's terms, the alpha as before.
                let blended = blend(draw.blend, source, destination);
                Color { a: blended.a, ..ge_blend(draw.blend, source, destination) }
            } else {
                blend(draw.blend, source, destination)
            }
            .to_rgba();
            if lab_blend_stats() && target_bits.is_none() && draw.blend & BLEND_ENABLED != 0 && !ge_exact {
                let key = format!(
                    "src{} dst{} eq{} fixb{} stencil{} writesA{} wide{}",
                    draw.blend & 0xF,
                    (draw.blend >> 4) & 0xF,
                    (draw.blend >> 8) & 7,
                    (draw.blend & BLEND_FIX_B_ALPHA != 0) as u8,
                    stencil.is_some() as u8,
                    (draw.blend & nativeres_core::blend::BLEND_WRITES_ALPHA != 0) as u8,
                    wide_variant(draw.flags, draw.blend, true).is_some() as u8
                );
                BLEND_STATS.with(|stats| {
                    let mut stats = stats.borrow_mut();
                    let entry = stats.entry(key).or_insert((0u64, std::collections::BTreeSet::new()));
                    entry.0 += 1;
                    entry.1.insert(CURRENT_DRAW.with(|d| d.get()));
                });
            }
            if let Some(value) = stencil.and_then(|state| state.write()) {
                *pixel = (*pixel & 0x00FF_FFFF) | (value as u32) << 24;
            }
            if let Some(bits) = target_bits {
                // A 16-bit PSP target: cut as the GE does, after blending
                // (the Vita's fragment programs do the same).
                let dither = if draw.flags & draw_flags::DITHER != 0 {
                    nativeres_core::frame::dither_value(dither_matrix, (index % WIDTH) / 2, (index / WIDTH) / 2)
                } else {
                    0
                };
                let p = *pixel;
                let channel = |shift: u32, bits: u32, dither: i32| {
                    nativeres_core::frame::quantize_like_the_ge(((p >> shift) & 0xFF) as i32, dither, bits) << shift
                };
                let alpha = if bits[3] == 0 { p & 0xFF00_0000 } else { channel(24, bits[3], 0) };
                *pixel = alpha | channel(16, bits[2], dither) | channel(8, bits[1], dither) | channel(0, bits[0], dither);
            }
            if counting {
                frag_stats::left(destination.to_rgba(), *pixel);
            }
        }
    }
}

/// Twice the signed area of (a, b, c); positive if c is left of a->b.
/// The fog factor at a pixel (1 without fog): linear on the screen.
/// A pixel's depth (0..1) as the PSP's depth buffer holds it, from the
/// screen weights `linear` of the triangle's corners. The GE (ppsspp-ref
/// TransformUnit `GEScreenZ`, Rasterizer `ComputePlane`) floors each
/// vertex's depth to a whole 16-bit unit, then floors the plane through
/// them at the pixel; draws less than a unit apart tie and the later one
/// passes "<=" (God of War's title fence, NFS UR's title cars over their
/// black quad). The exact GE uses float24 vertex maths and a fixed-point
/// plane: this model matches Sony's own depth buffer on 74 % of GoW's title
/// pixels, the rest within 1 (2026-11-23; rounding the pixel instead: 38 %).
/// Debugging: REPLAY_DEPTH_MODE 0 pixel rounded (the model before), 1 pixel
/// floored (PPSSPP PixelDepthRounding), 2 vertex floored to even and the
/// pixel unquantized (PPSSPP VertexDepthRounding), 4 vertex floored to even
/// and the pixel rounded, 5 unquantized, 6 vertex floored and the pixel
/// rounded, 7 vertex floored and the pixel unquantized (the GPU's own depth);
/// 8 as 3 with raw vertices' depth from the GE's own arithmetic
/// (`ge_math::GE_EXACT_DEPTH`), 9 the same with float clip coordinates and
/// the GE's viewport steps, 10 the GE's clip coordinates and a float
/// viewport; 3 (default) as above.
/// A triangle with one depth at its corners has it at every pixel (true),
/// or its plane's (false: `--plane-flat-depth`, before 2026-12-18).
pub static FLAT_DEPTH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn psp_depth(linear: [f32; 3], corners: &[FrameVertex; 3]) -> f32 {
    let mode = DEPTH_MODE.with(|mode| *mode);
    let vertex = |corner: &FrameVertex| {
        let z = corner.z * 65535.0;
        match mode {
            2 | 4 => (z * 0.5).floor() * 2.0,
            3 | 6 | 7 | 8..=10 => z.floor(),
            _ => z,
        }
    };
    // Corners at one depth: that depth at every pixel, as on the GE (whole
    // numbers) and, by its bias levels, on the Vita (core `tie_levels`).
    // The plane's float weights don't add up to 1 everywhere: far from
    // off-screen corners it came out a whole unit nearer, and the next
    // draw at that depth failed there (NFS UR's race settings: five pixels
    // of the needle under the panel).
    let [a, b, c] = [vertex(&corners[0]), vertex(&corners[1]), vertex(&corners[2])];
    if a == b && b == c && FLAT_DEPTH.load(std::sync::atomic::Ordering::Relaxed) {
        return match mode {
            2 | 5 | 7 => a,
            1 | 3 | 8..=10 => a.floor(),
            _ => a.round(),
        } / 65535.0;
    }
    let plane = linear[0] * a + linear[1] * b + linear[2] * c;
    // + 0.01: a flat draw's plane lands on its whole value, give or take the
    // float weights' rounding (PPSSPP's fragment rounding does the same).
    (match mode {
        1 | 3 | 8..=10 => (plane + 0.01).floor(),
        2 | 5 | 7 => plane,
        _ => plane.round(),
    }) / 65535.0
}

/// The plane of the floored vertex depths (mode 3), in whole units, unfloored.
fn psp_depth_plane(linear: [f32; 3], corners: &[FrameVertex; 3]) -> f32 {
    (0..3).map(|i| linear[i] * (corners[i].z * 65535.0).floor()).sum()
}

fn fog_at(linear: [f32; 3], corners: &[FrameVertex; 3]) -> f32 {
    linear[0] * corners[0].fog + linear[1] * corners[1].fog + linear[2] * corners[2].fog
}

/// The GE's texture function and fog in its integer arithmetic, as the
/// Vita's fragment programs do it (`GeShade` in nativeres_textured_f.cg;
/// ppsspp-ref GPU/Software/Sampler.cpp GetTextureFunctionOutput, DrawPixel.cpp
/// fog): texel and vertex colour truncated to 8 bits, (p + 1) t >> 8 (x 2
/// with colour doubling), fog factor floor(f x 256), (c f + fog (255 - f) +
/// 255) >> 8. Rounding in float instead left MHF about one level brighter.
/// Rounding only the interpolated vertex colour moved every dumped scene
/// further from Sony's frame (2026-11-23: GoW title 6.07 -> 6.40, MHF village
/// 4.99 -> 5.07): the GE truncates gradients too.
fn ge_shade(texel: Color, vertex: Color, specular: Option<Color>, fog: f32, draw: &Draw, color_scale: f32) -> Color {
    let to8 = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.01) as i32;
    let scale = color_scale as i32;
    // The separate specular's whole part after texturing, doubled with the
    // colour (GeShade: min(c + floor(255 s + 0.01) x scale, 255)).
    let specular = specular.map_or([0; 3], |s| [to8(s.r), to8(s.g), to8(s.b)]);
    let modulate = |p: f32, t: f32, s: i32, add: i32| ((((to8(p) + 1) * to8(t) * s) >> 8) + add * s).min(255);
    let mut c = [
        modulate(vertex.r, texel.r, scale, specular[0]),
        modulate(vertex.g, texel.g, scale, specular[1]),
        modulate(vertex.b, texel.b, scale, specular[2]),
        (modulate(vertex.a, texel.a, 1, 0) - ALPHA_LOSS.load(std::sync::atomic::Ordering::Relaxed) as i32).max(0),
    ];
    if draw.flags & draw_flags::FOG != 0 {
        let f8 = ((fog.clamp(0.0, 1.0) * 256.0 + 0.01).floor() as i32).min(255);
        for (i, channel) in c.iter_mut().take(3).enumerate() {
            let fog_color = ((draw.fog_color >> (8 * i)) & 0xFF) as i32;
            *channel = (*channel * f8 + fog_color * (255 - f8) + 255) >> 8;
        }
    }
    Color { r: c[0] as f32 / 255.0, g: c[1] as f32 / 255.0, b: c[2] as f32 / 255.0, a: c[3] as f32 / 255.0 }
}

fn edge(a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> f32 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

/// The top-left rule: a sample exactly on an edge belongs to the triangle
/// only for top edges (horizontal, the triangle below) and left edges (the
/// triangle right of it), in this loop's winding. The Vita's GPU fills so
/// (probed 2026-12-21: debug/lab/gegrid/rastlab.py, every one of ~4,000
/// centres on edges of random triangles), and the GE too (ppsspp-ref
/// Rasterizer.cpp `IsRightSideOrFlatBottomLine`: flat bottom and right edges
/// left out). (Before 2026-12-21: bottom and right edges.)
fn inside(w: f32, a: (f32, f32), b: (f32, f32)) -> bool {
    if w != 0.0 {
        return w > 0.0;
    }
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    (dy == 0.0 && dx > 0.0) || dy < 0.0
}

/// GPU blending as the Vita does it: `equation(source * source_factor,
/// destination * destination_factor)`, or the source as is when off; then
/// the colour mask (core `blend::channel_mask`: the alpha, the PSP's
/// stencil, is kept unless the draw writes it).
fn blend(packed: u32, source: Color, destination: Color) -> Color {
    let clamp = |value: f32| value.clamp(0.0, 1.0);
    let source = Color { r: clamp(source.r), g: clamp(source.g), b: clamp(source.b), a: clamp(source.a) };
    let mask = channel_mask(packed);
    if !mask.rgb {
        // The stencil alone: as is, or added (a mark that counts up).
        let kept = if nativeres_core::blend::adds_alpha(packed) { destination.a } else { 0.0 };
        return Color { a: clamp(source.a + kept), ..destination };
    }
    let blended = blend_channels(packed, source, destination);
    if mask.alpha {
        blended
    } else {
        Color { a: destination.a, ..blended }
    }
}

thread_local! {
    /// Lab: REPLAY_BLEND_STATS=1 counts the pixels of blends the Vita leaves to GXM, per kind.
    static BLEND_STATS: std::cell::RefCell<std::collections::BTreeMap<String, (u64, std::collections::BTreeSet<usize>)>> = Default::default();
}

thread_local! {
    /// Lab: REPLAY_ZERO_TEST=1, per draw: alpha-test rejects of alpha 0 and
    /// the ones that would change the pixel if drawn (`note_zero_test`).
    static ZERO_TEST: std::cell::RefCell<std::collections::BTreeMap<usize, (u64, u64)>> = Default::default();
}

fn lab_zero_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("REPLAY_ZERO_TEST").is_some())
}

/// A fragment of alpha 0 that `draw`'s alpha test rejected, where the test
/// rejects only alpha 0 and the Vita may draw without it
/// (`zero_alpha::rejecting_zero_changes_nothing`, 16-bit dithered targets):
/// would the dither and cut change the pixel?
fn note_zero_test(draw: &Draw, alpha: u32, target_bits: Option<[u32; 4]>, dither_matrix: u64, index: usize, pixel: u32) {
    let function = draw.tests >> test_flags::ALPHA_FUNCTION_SHIFT & 7;
    let reference = draw.tests >> test_flags::ALPHA_REFERENCE_SHIFT & 0xFF;
    let mask = draw.tests >> test_flags::ALPHA_MASK_SHIFT & 0xFF;
    let only_zero = mask == 0xFF && matches!((function, reference), (3, 0) | (6, 0) | (7, 1));
    let undithered = Draw { flags: draw.flags & !draw_flags::DITHER, ..*draw };
    if alpha != 0 || !only_zero || draw.flags & draw_flags::DITHER == 0 || !zero_alpha::rejecting_zero_changes_nothing(&undithered) {
        return;
    }
    let Some(bits) = target_bits else { return };
    let dither = nativeres_core::frame::dither_value(dither_matrix, (index % WIDTH) / 2, (index / WIDTH) / 2);
    let changed = [0, 8, 16].iter().zip(bits).any(|(&shift, bits)| {
        let value = (pixel >> shift) & 0xFF;
        nativeres_core::frame::quantize_like_the_ge(value as i32, dither, bits) as u32 != value
    });
    ZERO_TEST.with(|stats| {
        let mut stats = stats.borrow_mut();
        let entry = stats.entry(CURRENT_DRAW.with(|d| d.get())).or_default();
        entry.0 += 1;
        entry.1 += changed as u64;
    });
}

/// Prints `ZERO_TEST` (REPLAY_ZERO_TEST).
pub fn print_zero_test() {
    ZERO_TEST.with(|stats| {
        for (draw, (rejected, changed)) in stats.borrow().iter() {
            println!("zerotest draw {draw}: rejected {rejected} changed {changed}");
        }
    });
}

fn lab_blend_stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("REPLAY_BLEND_STATS").is_some())
}

/// Prints `BLEND_STATS` (REPLAY_BLEND_STATS).
pub fn print_blend_stats() {
    BLEND_STATS.with(|stats| {
        for (key, (pixels, draws)) in stats.borrow().iter() {
            let list: Vec<String> = draws.iter().take(30).map(|d| d.to_string()).collect();
            println!("blendstat {key}: pixels {pixels} draws {} [{}]", draws.len(), list.join(","));
        }
    });
}

/// The GE's blend of 8-bit values (`wide_variant`'s draws), as the Vita's
/// frame-read programs (nativeres_textured_read_f.cg READ_WIDE: normal and
/// additive; the generic one: FIX B) and ppsspp-ref DrawPixel.cpp
/// AlphaBlendingResult: each term ((2c + 1)(2f + 1)) >> 10 (`ge_blend_term`;
/// a factor of 255 is the colour itself), min / max on the plain colours,
/// clamped; FIX B through the alpha as `blend_channels` reads it; the
/// target's alpha kept. GXM's blending rounds the whole blend once instead:
/// ~0.5 levels brighter per normal blend.
fn ge_blend(packed: u32, source: Color, destination: Color) -> Color {
    let to8 = |value: f32| (value.clamp(0.0, 1.0) * 255.0 + 0.5) as i32;
    let (sa, da) = (to8(source.a), to8(destination.a));
    let doubles = nativeres_core::blend::doubles_source_alpha(packed);
    let fix_b = (packed & BLEND_FIX_B_ALPHA != 0 && !doubles).then(|| ((packed >> BLEND_FIX_B_SHIFT) & 0xFF) as i32);
    let factor8 = |code: u32, s: i32, d: i32| -> i32 {
        match code {
            0 => 0,
            1 => 255,
            2 => s,
            3 => 255 - s,
            4 => sa,
            5 => 255 - sa,
            6 => d,
            7 => 255 - d,
            8 => da,
            _ => 255 - da,
        }
    };
    let channel = |s: f32, d: f32| -> f32 {
        let (s, d) = (to8(s), to8(d));
        let (sf, df) = match fix_b {
            Some(grey) => (
                match (packed >> BLEND_PREMULTIPLY_SHIFT) & 3 {
                    1 => sa,
                    2 => 255 - sa,
                    _ => 255,
                },
                grey,
            ),
            None if doubles => (2 * sa, factor8((packed >> 4) & 0xF, s, d)),
            None => (factor8(packed & 0xF, s, d), factor8((packed >> 4) & 0xF, s, d)),
        };
        let term = |c: i32, f: i32| ge_blend_term(c as u32, f as u32) as i32;
        let out = match (packed >> 8) & 7 {
            1 => term(s, sf) - term(d, df),
            2 => term(d, df) - term(s, sf),
            3 => s.min(d),
            4 => s.max(d),
            _ => term(s, sf) + term(d, df),
        };
        out.clamp(0, 255) as f32 / 255.0
    };
    Color { r: channel(source.r, destination.r), g: channel(source.g, destination.g), b: channel(source.b, destination.b), a: destination.a }
}

/// Whether this frame's normal and additive blends into 8-bit targets blend
/// as the GE does (`render_frame`, as the Vita's `blend8888`).
static GE_BLEND_FRAME: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Untextured pixels keep the whole part of their interpolated colour
/// (`plain_color`); off (`--round-plain`): rounded, as before 2026-12-19.
pub static WHOLE_PLAIN_COLORS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// 8-bit targets blend as the GE in every frame (`--exact-blends`): the games
/// of core `game_quirks::exact_blends`.
pub static EXACT_BLENDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// An untextured pixel's interpolated colour: its whole part, as the GE takes
/// it from the colour's plane (ppsspp-ref Rasterizer.cpp `(int)color0Walk`)
/// and as textured pixels do (`ge_shade`); the Vita's nativeres_color_f.cg and
/// the untextured frame-read programs.
fn plain_color(color: Color) -> Color {
    if !WHOLE_PLAIN_COLORS.load(std::sync::atomic::Ordering::Relaxed) {
        return color;
    }
    let whole = |value: f32| (value.clamp(0.0, 1.0) * 255.0 + 0.01).floor() / 255.0;
    Color { r: whole(color.r), g: whole(color.g), b: whole(color.b), a: whole(color.a) }
}

/// `REPLAY_NATIVE` (see the draw loop), read once.
fn native_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("REPLAY_NATIVE").ok().and_then(|value| value.parse().ok()).unwrap_or(0))
}

/// Added sprites with the Vita program's alpha (`--no-sprite-loss`: off).
pub static SPRITE_LOSS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// What the draw being drawn loses of its alpha after the texture function.
static ALPHA_LOSS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Whether the draw being drawn filters as the GE does (`Filter::Ge`).
static GE_FILTER_DRAW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The draw being drawn takes the nearest texel whatever its filter (core
/// `texel_grid::samples_texel_centres`).
static POINT_DRAW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A GPU-lit draw's separate specular colour (LIGHTMODE 1) added after
/// texturing, as the Vita's programs (vSpecular, GeShade) and the GE
/// (ppsspp-ref Rasterizer.cpp: texel x primary + secondary, the secondary
/// doubled with colour doubling) do; off (`--fold-specular`): folded into the
/// vertex colour before texturing (core `LitPart::Whole`).
pub static SEPARATE_SPECULAR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Blends into 16-bit targets (565, 5551, 4444) take the GE's terms
/// (`ge_blend`) for the colour, as the Vita's frame-read programs for them
/// (vita draw.rs `TARGET_CUT` 1, core `read_variant`); off
/// (`--float-blend16`): blended in floats as GXM would, as before 2026-12-11.
pub static SIXTEEN_BIT_GE_BLEND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Model (`REPLAY_EXACT_SAMPLE_LINES=1`, with the core's sample lines on,
/// ge_math `positions::SAMPLE_LINES`): a 2x sample exactly on an edge takes
/// the side of its PSP pixel's centre, the GE's top-left rule where that is
/// on it too (core ge_math `sample_on_edge_inside`), in place of the Vita's
/// way (corners moved off the sample lines, `sample_line`).
pub static SAMPLE_LINES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `SAMPLE_LINES` and the core's sample lines both on.
fn exact_sample_lines() -> bool {
    SAMPLE_LINES.load(std::sync::atomic::Ordering::Relaxed)
        && nativeres_core::ge_math::GE_POSITIONS.load(std::sync::atomic::Ordering::Relaxed) & nativeres_core::ge_math::positions::SAMPLE_LINES != 0
}

/// The texel rules (core ge_grid `TEXEL_CUT`, `NEAREST_TIE_RULE`,
/// `CENTRE_TEXELS`, as the Vita's debug `texelcut`, `nearesttie`,
/// `centretexels`; on with `--ge-positions`, `--no-texel-cut`,
/// `--no-nearest-tie`, `--no-centre-texels` leave one out) as the draw being
/// drawn takes them (`draw_one_black`): the texture coordinates cut to the
/// GE's 1/16 texel toward zero before the filter (ge_math `texel_fixed`), a
/// nearest sample of a transformed draw on an exact texel edge the texel
/// before it (`nearest_texel`; Persona 2's through-mode sprites take the one
/// after), textures magnified past the GE's sample steps sampled at the PSP
/// pixel's centre along that axis (`psp_centre_axes`).
static RULES_APPLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// The texture coordinate offset of the draw being drawn (core ge_grid `shift`).
    static DRAW_SHIFT: std::cell::Cell<[f32; 2]> = const { std::cell::Cell::new([0.0; 2]) };
    /// The texel rules of the draw being drawn (`RULES_APPLY`).
    static DRAW_RULES: std::cell::Cell<nativeres_core::ge_grid::Rules> = const { std::cell::Cell::new(nativeres_core::ge_grid::Rules::NONE) };
    /// The separate specular colours of the triangle being drawn's corners
    /// (`SEPARATE_SPECULAR`), in its corner order; None: none.
    static TRIANGLE_SPECULAR: std::cell::Cell<Option<[u32; 3]>> = const { std::cell::Cell::new(None) };
    /// How the draw being drawn blends (`blend_way`).
    static BLEND_WAY: std::cell::Cell<BlendWay> = const { std::cell::Cell::new(BlendWay::AsBefore) };
    /// The draw being drawn's GE offsets per triangle on the texel grid
    /// (core `texel_grid::grid_sampling`), and the offset of the triangle
    /// being drawn (in 1/16 texels; [0, 0]: the nearest texel).
    static GRID_SAMPLING: std::cell::Cell<Option<nativeres_core::texel_grid::GridSampling>> = const { std::cell::Cell::new(None) };
    static SNAP_OFFSET: std::cell::Cell<[i8; 2]> = const { std::cell::Cell::new([0, 0]) };
}

/// REPLAY_PLAIN_PROGRAMS=2: the draw's line (`CentreCounts` since `before`).
fn print_centre_draw(frame: &Frame, draw: &Draw, index: usize, before: &CentreCounts) {
    let now = CENTRE_COUNTS.with(|cell| *cell.borrow());
    let plain = PLAIN_PROGRAM.with(|cell| cell.get());
    let (pixels, moved) = (now.pixels[plain as usize] - before.pixels[plain as usize], now.moved[plain as usize] - before.moved[plain as usize]);
    if pixels != 0 {
        // The first triangle that may be magnified.
        if let (false, Some(texture)) = (plain, frame.textures().get(draw.texture as usize)) {
            let size = [texture.width as f32, texture.height as f32];
            let corners: Vec<_> = frame.screen_corners(draw).collect();
            let limit = nativeres_core::ge_grid::limit(draw.flags & draw_flags::LINEAR_FILTER != 0);
            let found = corners.chunks_exact(3).position(|c| nativeres_core::ge_grid::triangle_magnified(&[c[0], c[1], c[2]], size, limit, draw.transform == 0));
            if let Some(k) = found {
                println!("  first at triangle {k} of {}, texture {size:?}: {:?}", corners.len() / 3, corners[3 * k..3 * k + 3].iter().map(|c| (c.x, c.y, c.w, c.u, c.v)).collect::<Vec<_>>());
            }
        }
        let facing = frame.raw_transform_of(draw).is_some_and(|(transform, camera)| nativeres_core::facing::faces_screen(transform, camera));
        println!(
            "centre draw {index}: {} linear {} raw {} facing {facing} corners {} pixels {pixels} moved {moved} by at most {:.2e} texels",
            if plain { "plain" } else { "with" },
            draw.flags & draw_flags::LINEAR_FILTER != 0,
            draw.flags & draw_flags::RAW_VERTICES != 0,
            frame.draw_index_count(draw),
            now.furthest
        );
    }
}

/// The centre texels' draws and pixels: [with them, by the plain programs]
/// (`PLAIN_PROGRAMS`), and the pixels they move ([1]: missed by the plain ones).
#[derive(Default, Clone, Copy)]
pub struct CentreCounts {
    pub draws: [u64; 2],
    pub pixels: [u64; 2],
    pub moved: [u64; 2],
    /// The furthest a sample moved, in texels.
    pub furthest: f32,
    /// Pixels at the PSP pixel's centre along both axes.
    pub whole: u64,
    /// The pixels of the draws with them by their triangle, bilinear draws
    /// and nearest ones: [no pixel moved, every pixel moved along both axes,
    /// the rest, called not magnified by `ge_grid::triangle_magnified`].
    pub by_triangle: [[u64; 4]; 2],
}

impl CentreCounts {
    /// A triangle's pixels (`self` since `before`).
    fn note_triangle(&mut self, before: &CentreCounts, magnified: bool, linear: bool) {
        let pixels = self.pixels[0] - before.pixels[0];
        let kind = if self.moved[0] == before.moved[0] {
            0
        } else if self.whole - before.whole == pixels {
            1
        } else {
            2
        };
        let row = &mut self.by_triangle[!linear as usize];
        row[kind] += pixels;
        if !magnified {
            row[3] += pixels;
        }
    }
}

thread_local! {
    static CENTRE_COUNTS: std::cell::RefCell<CentreCounts> = std::cell::RefCell::new(CentreCounts::default());
    /// The draw being drawn takes the program without the centre texels.
    static PLAIN_PROGRAM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// REPLAY_PLAIN_PROGRAMS=1, read once: draws without a magnified pixel (core
/// `ge_grid::magnified`) are drawn without the centre texels, as the Vita's
/// programs for them; the picture must be the same (tests/magnified.rs).
fn plain_programs() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var_os("REPLAY_PLAIN_PROGRAMS").is_some())
}

/// Prints and forgets `CentreCounts` (REPLAY_PLAIN_PROGRAMS=1).
fn print_centre_counts() {
    if plain_programs() {
        let counts = CENTRE_COUNTS.with(|cell| cell.take());
        println!(
            "centre texels: {} draws with them, {} pixels, {} moved; {} plain, {} pixels, {} missed",
            counts.draws[0], counts.pixels[0], counts.moved[0], counts.draws[1], counts.pixels[1], counts.moved[1]
        );
        for (filter, [none, whole, mixed, called]) in ["bilinear", "nearest"].iter().zip(counts.by_triangle) {
            println!("centre triangles, {filter}: pixels in ones with none moved {none}, all moved {whole}, some {mixed}; called not magnified {called}");
        }
    }
}

/// The filter of the draw being drawn (`GE_FILTER_DRAW`).
fn draw_filter() -> Filter {
    if GE_FILTER_DRAW.load(std::sync::atomic::Ordering::Relaxed) { Filter::Ge } else { Filter::Gpu }
}

/// `REPLAY_PSP_FILTER`, read once: Some(true) the GE's filter for every
/// draw, Some(false) the GPU's for every draw, None as the Vita. `--ge-filter`
/// likewise: Some(true).
fn psp_filter_mode() -> Option<bool> {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("REPLAY_PSP_FILTER") {
        Ok(value) => Some(value != "0"),
        Err(_) => std::env::args().any(|arg| arg == "--ge-filter").then_some(true),
    })
}

/// `REPLAY_ONE_READ`, read once: draws that filter as the GE take the
/// one-read model instead (`sample`).
fn one_read_filter() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var_os("REPLAY_ONE_READ").is_some())
}

/// Whether the draw being drawn is shaded at 1x (`native_mode`).
static NATIVE_DRAW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn blend_channels(packed: u32, source: Color, destination: Color) -> Color {
    let clamp = |value: f32| value.clamp(0.0, 1.0);
    if packed & BLEND_ENABLED == 0 {
        return source;
    }
    // FIX B through the alpha (core blend::Blend::fix_b), as the fragment
    // program does it: the source factor applied, FIX B as the alpha.
    let source = if packed & BLEND_FIX_B_ALPHA != 0 {
        let multiplier = match (packed >> BLEND_PREMULTIPLY_SHIFT) & 3 {
            1 => source.a,
            2 => 1.0 - source.a,
            _ => 1.0,
        };
        let doubles = nativeres_core::blend::doubles_source_alpha(packed);
        let fix_b = ((packed >> BLEND_FIX_B_SHIFT) & 0xFF) as f32 / 255.0;
        if doubles {
            // The GE's term, from the program's whole values (nativeres_textured_double_f.cg).
            let to8 = |value: f32| (clamp(value) * 255.0 + 0.5) as u32;
            let term = |c: f32| ge_blend_term(to8(c), 2 * to8(source.a)).min(255) as f32 / 255.0;
            Color { r: term(source.r), g: term(source.g), b: term(source.b), a: source.a }
        } else {
            Color { r: source.r * multiplier, g: source.g * multiplier, b: source.b * multiplier, a: fix_b }
        }
    } else {
        source
    };
    let source_factor = factor(packed & 0xF, source, destination);
    let destination_factor = factor((packed >> 4) & 0xF, source, destination);
    let (s, d) = (source.times(source_factor), destination.times(destination_factor));
    let combine = |s: f32, d: f32| match (packed >> 8) & 7 {
        1 => s - d,     // subtract
        2 => d - s,     // reverse subtract
        3 => s.min(d),  // min
        4 => s.max(d),  // max
        _ => s + d,     // add
    };
    Color {
        r: clamp(combine(s.r, d.r)),
        g: clamp(combine(s.g, d.g)),
        b: clamp(combine(s.b, d.b)),
        a: clamp(combine(s.a, d.a)),
    }
}

/// A blend factor (core `blend::Factor` numbering) as per-channel multipliers.
fn factor(code: u32, source: Color, destination: Color) -> Color {
    let all = |value: f32| Color { r: value, g: value, b: value, a: value };
    let inverse = |c: Color| Color { r: 1.0 - c.r, g: 1.0 - c.g, b: 1.0 - c.b, a: 1.0 - c.a };
    match code {
        0 => all(0.0),
        1 => all(1.0),
        2 => source,
        3 => inverse(source),
        4 => all(source.a),
        5 => all(1.0 - source.a),
        6 => destination,
        7 => inverse(destination),
        8 => all(destination.a),
        _ => all(1.0 - destination.a),
    }
}

/// How a draw's bilinear filter works (`sample`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Filter {
    /// The Vita's texture unit: the mix of the four texels, rounded to 8 bits.
    Gpu,
    /// The GE's (the Vita's GE_FILTER programs, core `ge_filter_read`):
    /// positions in 1/16 texels, each lerp truncated to 8 bits, the
    /// horizontal ones first (ppsspp-ref GPU/Software/Sampler.cpp
    /// SampleLinearLevelT).
    Ge,
}

fn sample(texture: &Texture, draw: &Draw, u: f32, v: f32, filter: Filter) -> Color {
    let clamp_u = draw.flags & draw_flags::CLAMP_U != 0;
    let clamp_v = draw.flags & draw_flags::CLAMP_V != 0;
    let texel = |x: i64, y: i64| -> Color {
        let x = wrap(x, texture.width, clamp_u);
        let y = wrap(y, texture.height, clamp_v);
        Color::from_rgba(texture.pixels[y * texture.width + x])
    };

    let x = u * texture.width as f32;
    let y = v * texture.height as f32;
    // Off the texel grid: where the GE's sampler takes the coordinate, in
    // 1/16 texels toward zero (`TEXEL_CUT`); the nearest texel with a sample
    // on a texel edge the one before (`NEAREST_TIE`); core ge_math.
    let rules = DRAW_RULES.with(|cell| cell.get());
    if draw.flags & draw_flags::LINEAR_FILTER == 0 && rules.cut {
        let fixed = |value: f32| {
            if rules.tie {
                nativeres_core::ge_math::nearest_texel(value) as i64
            } else {
                (nativeres_core::ge_math::texel_fixed(value) >> 4) as i64
            }
        };
        return texel(fixed(x), fixed(y));
    }
    let (x, y) = if rules.cut {
        (nativeres_core::ge_math::texel_cut(x), nativeres_core::ge_math::texel_cut(y))
    } else {
        (x, y)
    };
    if draw.flags & draw_flags::LINEAR_FILTER == 0 || POINT_DRAW.load(std::sync::atomic::Ordering::Relaxed) {
        let offset = SNAP_OFFSET.with(|cell| cell.get());
        if draw.flags & draw_flags::LINEAR_FILTER == 0 || offset == [0, 0] {
            return texel(x.floor() as i64, y.floor() as i64);
        }
        if offset == [nativeres_core::texel_grid::CENTRE_OFFSET; 2] {
            // At the PSP pixel's centre (draw_triangle): the GE's 1/16
            // texel position (TexelFixed - 8) and filter.
            let fixed = |value: f32| ge_math_floor(value * 16.0) - 8;
            return ge_lerp(texture, draw, fixed(x), fixed(y));
        }
        // On the texel grid where the GE samples off the texel's centre
        // (core texel_grid::GridSampling): the GE's filter at the PSP
        // pixel's position, the texel ours takes + the offset in 1/16
        // texels (the Vita's TEXEL_SNAP programs).
        let (bx, by) = (x.floor() as i64 * 16 + offset[0] as i64, y.floor() as i64 * 16 + offset[1] as i64);
        return ge_lerp(texture, draw, bx, by);
    }
    if filter == Filter::Ge && one_read_filter() {
        // Measuring (REPLAY_ONE_READ=1): the GE's truncation without its 1/16
        // steps, as one LINEAR read of a 16-bit copy of the texture would
        // give it (the texture unit's lerp is exact there; its fractions
        // taken as 8 bits), cut to 8 bits once at the end.
        let (x, y) = (x - 0.5, y - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (((x - x0) * 256.0) as u32, ((y - y0) * 256.0) as u32);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let raw = |x: i64, y: i64| texture.pixels[wrap(y, texture.height, clamp_v) * texture.width + wrap(x, texture.width, clamp_u)];
        let texels = [raw(x0, y0), raw(x0 + 1, y0), raw(x0, y0 + 1), raw(x0 + 1, y0 + 1)];
        let channel = |c: u32| {
            let [a, b, lower_a, lower_b] = texels.map(|texel| (texel >> (8 * c)) & 0xFF);
            let (top, bottom) = (a * (256 - fx) + b * fx, lower_a * (256 - fx) + lower_b * fx);
            (top * (256 - fy) + bottom * fy) >> 16 << (8 * c)
        };
        return Color::from_rgba(channel(0) | channel(1) | channel(2) | channel(3));
    }
    if filter == Filter::Ge {
        let fixed = |value: f32| (value * 16.0) as i64 - 8;
        return ge_lerp(texture, draw, fixed(x), fixed(y));
    }
    // Bilinear: blend the four texels around the sample point.
    let (x, y) = (x - 0.5, y - 0.5);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let top = Color::mix(texel(x0, y0), texel(x0 + 1, y0), fx);
    let bottom = Color::mix(texel(x0, y0 + 1), texel(x0 + 1, y0 + 1), fx);
    // The Vita's texture unit returns an 8-bit texture's filtered value
    // rounded to 8 bits (2026-11-23: God of War's bloom on the Vita = this
    // model within 0.4 levels; the plain mix, which the programs truncate,
    // was ~1.6 darker).
    Color::from_rgba(Color::mix(top, bottom, fy).to_rgba())
}

/// The GE's bilinear filter at (bx, by) in 1/16 texels, half a texel back
/// already (TexelFixed - 8): the texel bx >> 4 and the next by the fraction
/// bx & 15, each lerp truncated, the horizontal ones first (ppsspp-ref
/// GPU/Software/Sampler.cpp SampleLinearLevelT).
fn ge_lerp(texture: &Texture, draw: &Draw, bx: i64, by: i64) -> Color {
    let clamp_u = draw.flags & draw_flags::CLAMP_U != 0;
    let clamp_v = draw.flags & draw_flags::CLAMP_V != 0;
    let (fx, fy) = ((bx & 15) as u32, (by & 15) as u32);
    let (x0, y0) = (bx >> 4, by >> 4);
    let raw = |x: i64, y: i64| texture.pixels[wrap(y, texture.height, clamp_v) * texture.width + wrap(x, texture.width, clamp_u)];
    let lerp = |a: u32, b: u32, f: u32| -> u32 {
        (0..4).fold(0, |out, c| out | (((a >> (8 * c)) & 0xFF) * (16 - f) + ((b >> (8 * c)) & 0xFF) * f) >> 4 << (8 * c))
    };
    let top = lerp(raw(x0, y0), raw(x0 + 1, y0), fx);
    let bottom = lerp(raw(x0, y0 + 1), raw(x0 + 1, y0 + 1), fx);
    Color::from_rgba(lerp(top, bottom, fy))
}

/// floor as a whole number (the shader's FLOOR).
fn ge_math_floor(value: f32) -> i64 {
    value.floor() as i64
}

fn wrap(coordinate: i64, size: usize, clamp: bool) -> usize {
    let size = size as i64;
    if clamp {
        coordinate.clamp(0, size - 1) as usize
    } else {
        coordinate.rem_euclid(size) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativeres_core::blend::{Blend, BLEND_ALPHA_ONLY, BLEND_WRITES_ALPHA};

    const SOURCE: Color = Color { r: 1.0, g: 0.0, b: 0.0, a: 0.5 };

    /// A 2x1 texture, black then white, bilinear, clamped: half way
    /// between the texel centres the exact mix is 127.5.
    fn black_white() -> (Texture, Draw) {
        let texture = Texture { width: 2, height: 1, pixels: vec![0xFF00_0000, 0xFFFF_FFFF], mask: None, levels: Vec::new() };
        let flags = draw_flags::TEXTURED | draw_flags::LINEAR_FILTER | draw_flags::CLAMP_U | draw_flags::CLAMP_V;
        (texture, Draw { flags, ..Draw::default() })
    }

    /// God of War's bloom (2026-11-23): the Vita's texture unit returns the
    /// bilinear result of an 8-bit texture rounded to 8 bits (the programs
    /// then take it as it is); modelled as the float mix truncated, the
    /// replay's bloom was ~1.6 levels darker than the Vita's. 127.5 -> 128,
    /// which the program's texture function (white vertices) keeps.
    #[test]
    fn the_vitas_bilinear_filter_rounds_to_8_bits() {
        let (texture, draw) = black_white();
        let white = Color::from_rgba(0xFFFF_FFFF);
        let shade = |filter| ge_shade(sample(&texture, &draw, 0.5, 0.5, filter), white, None, 1.0, &draw, 1.0).to_rgba() & 0xFF;
        assert_eq!(shade(Filter::Gpu), 128);
        assert_eq!(shade(Filter::Ge), 127);
    }

    /// Draws that read one of our targets filter as the GE does
    /// (`Filter::Ge`, the Vita's GE_FILTER programs; ppsspp-ref
    /// Sampler.cpp SampleLinearLevelT): positions in 1/16 texels, half a
    /// texel back, each lerp truncated. u 0.5 of 2 texels: 16 - 8 = 8 ->
    /// texel 0, fraction 8/16 -> (255 x 8) >> 4 = 127. u 0.65625: 21 - 8 =
    /// 13 -> (255 x 13) >> 4 = 207 (207.2; the GPU: 0.8125 x 255 = 207.2,
    /// 207). u 0.53125: 17 - 8 = 9 -> 143 (143.4).
    #[test]
    fn draws_reading_our_targets_filter_as_the_ge() {
        let (texture, draw) = black_white();
        let red = |u: f32| sample(&texture, &draw, u, 0.5, Filter::Ge).to_rgba() & 0xFF;
        assert_eq!(red(0.5), 127);
        assert_eq!(red(0.65625), 207);
        assert_eq!(red(0.53125), 143);
        // 16.96 truncated to 16: fraction 8, where the exact mix is 142.8.
        assert_eq!(red(0.53), 127);
    }

    /// FF1's prologue (2026-12-19): its cloud layers scroll at their own speeds,
    /// so each layer's triangles of the one draw are moved on their own.
    #[test]
    fn moved_layers_are_parsed_and_moved() {
        let moves = parse_moves("1:0-3=-1,0;10-14=8,0.5,-4").unwrap();
        assert_eq!(moves[0], Move { draws: 1..=1, triangles: 0..=3, by: [-1.0, 0.0, 0.0, 1.0] });
        assert_eq!(moves[1], Move { draws: 10..=14, triangles: 0..=usize::MAX, by: [8.0, 0.5, -4.0, 1.0] });
        for bad in ["", "1", "1=2", "a=1,2", "1:0=x,2", "1=1,2,3,4,5"] {
            assert_eq!(parse_moves(bad), None, "{bad}");
        }
        let mut corner = FrameVertex { x: 340.0, y: 136.0, color: 0x0312_3456, ..FrameVertex::default() };
        Move { draws: 0..=0, triangles: 0..=0, by: [2.0, -1.0, -4.0, 1.5] }.apply(&mut corner);
        assert_eq!((corner.x, corner.y, corner.color), (392.0, 135.0, 0x0012_3456));
    }

    /// MHF (2026-11-18): rounding the texture function and fog in float left
    /// the pictures about one level brighter than the PSP's. The GE
    /// truncates: (150 + 1) x 200 >> 8 = 117 (150 x 200 / 255 = 117.6 would
    /// round to 118); fog factor 0.5 -> 128, (117 x 128 + 0 x 127 + 255) >> 8
    /// = 59; without fog the colour stays.
    #[test]
    fn the_texture_function_and_fog_truncate_like_the_ge() {
        let byte = |value: u32| Color::from_rgba(value * 0x0101_0101);
        let draw = Draw { flags: draw_flags::TEXTURED, ..Draw::default() };
        let plain = ge_shade(byte(200), byte(150), None, 1.0, &draw, 1.0).to_rgba();
        assert_eq!(plain & 0xFF, 117);
        let fogged = Draw { flags: draw_flags::TEXTURED | draw_flags::FOG, fog_color: 0, ..Draw::default() };
        assert_eq!(ge_shade(byte(200), byte(150), None, 0.5, &fogged, 1.0).to_rgba() & 0xFF, 59);
        assert_eq!(ge_shade(byte(200), byte(150), None, 1.0, &fogged, 1.0).to_rgba() & 0xFF, 117);
        let doubled = ge_shade(byte(200), byte(100), None, 1.0, &draw, 2.0).to_rgba();
        assert_eq!(doubled & 0xFF, 157); // (101 x 200 x 2) >> 8
    }

    /// The separate specular colour is added after texturing, doubled with
    /// the colour (ppsspp-ref Rasterizer.cpp: texel x primary + secondary,
    /// DoubleSecondaryColor): a texel with a 0 blue channel keeps the
    /// specular's blue. NFS UR's yellow car (255, 211, 16 on the PSP): a
    /// specular of 7 folded into the vertex colour came out 0 there.
    #[test]
    fn the_separate_specular_is_added_after_texturing() {
        let draw = Draw { flags: draw_flags::TEXTURED, ..Draw::default() };
        let yellow = Color::from_rgba(0xFF00_D3FF); // texel 255, 211, 0
        let vertex = Color::from_rgba(0xFF80_8080); // primary 128
        let specular = Some(Color::from_rgba(0x0007_0707));
        let shaded = ge_shade(yellow, vertex, specular, 1.0, &draw, 2.0).to_rgba();
        // Blue: (129 x 0 x 2) >> 8 + 7 x 2 = 14; red clamped; green (129 x 211 x 2) >> 8 + 14 = 226.
        assert_eq!([shaded & 0xFF, (shaded >> 8) & 0xFF, (shaded >> 16) & 0xFF], [255, 226, 14]);
        // Without it the blue stays 0.
        assert_eq!((ge_shade(yellow, vertex, None, 1.0, &draw, 2.0).to_rgba() >> 16) & 0xFF, 0);
    }

    /// Monster Hunter Freedom's village ground (2026-11-18, dump
    /// logs/mhf-outside/out.bin): light and shadow edges are vertex colours of
    /// large triangles seen at an angle. The PSP shades linearly on the
    /// screen; interpolated with perspective (by 1 / w) they came out up to 4
    /// levels brighter. A triangle with a near (w 1) black and two far (w 8)
    /// white corners, fogged the same way: half way across the screen the
    /// colour and fog are half way too, not pulled towards the near corner.
    #[test]
    fn colours_and_fog_are_linear_on_the_screen_with_perspective() {
        let corner = |x: f32, y: f32, w: f32, color: u32, fog: f32| FrameVertex { x, y, z: 0.5, w, color, fog, ..FrameVertex::default() };
        let corners = [
            corner(0.0, 0.0, 1.0, 0xFF00_0000, 0.0),
            corner(100.0, 0.0, 8.0, 0xFFFF_FFFF, 1.0),
            corner(0.0, 100.0, 8.0, 0xFFFF_FFFF, 1.0),
        ];
        let white = Texture { width: 1, height: 1, pixels: vec![0xFFFF_FFFF], mask: None, levels: Vec::new() };
        let mut screen = vec![0u32; WIDTH * HEIGHT];
        let mut depth = vec![1.0f32; WIDTH * HEIGHT];
        // Unfogged: the screen-linear colour, 0.505 white (with perspective: 0.11).
        let whole = Draw { scissor_right: 479, scissor_bottom: 271, ..Draw::default() };
        let draw = Draw { flags: draw_flags::TEXTURED, ..whole };
        draw_triangle(&mut screen, &mut depth, &draw, Some(&white), corners, 0, None);
        let pixel = |screen: &[u32]| screen[50 * WIDTH + 50] & 0xFF; // PSP (25, 25), weights 1/2, 1/4, 1/4
        assert!((pixel(&screen) as i32 - 129).abs() <= 1, "colour {}", pixel(&screen));
        // Black geometry, white fog: the fog factor alone gives the colour.
        let fogged = corners.map(|corner| FrameVertex { color: 0xFF00_0000, ..corner });
        let draw = Draw { flags: draw_flags::TEXTURED | draw_flags::FOG, fog_color: 0x00FF_FFFF, ..whole };
        screen.fill(0);
        draw_triangle(&mut screen, &mut depth, &draw, Some(&white), fogged, 0, None);
        // Fog factor about 1/2 half way: about half the fog colour (with
        // perspective: 0.89, near white).
        assert!((pixel(&screen) as i32 - 126).abs() <= 1, "fogged {}", pixel(&screen));
    }
    const TARGET: Color = Color { r: 0.0, g: 0.0, b: 1.0, a: 0.0 };

    /// An untextured gradient keeps its whole part, as the GE's colour plane:
    /// Persona 2's title bar (a black to purple gradient over the world) was
    /// one level too bright in half of its pixels while it was rounded.
    #[test]
    fn an_untextured_gradient_keeps_its_whole_part() {
        let corner = |x: f32, y: f32, color: u32| FrameVertex { x, y, z: 0.5, w: 1.0, color, ..FrameVertex::default() };
        // Red 100 and 103: 100.76 at PSP (25.25, 25.25), a quarter of the way.
        let corners = [corner(0.0, 0.0, 0xFF00_0064), corner(100.0, 0.0, 0xFF00_0067), corner(0.0, 100.0, 0xFF00_0064)];
        let draw = Draw { scissor_right: 479, scissor_bottom: 271, ..Draw::default() };
        let mut screen = vec![0u32; WIDTH * HEIGHT];
        let mut depth = vec![1.0f32; WIDTH * HEIGHT];
        draw_triangle(&mut screen, &mut depth, &draw, None, corners, 0, None);
        assert_eq!(screen[50 * WIDTH + 50] & 0xFF, 100);
        // A flat colour stays what it is, every value of it.
        for value in 0..=255u32 {
            let flat = corners.map(|corner| FrameVertex { color: 0xFF00_0000 | value, ..corner });
            draw_triangle(&mut screen, &mut depth, &draw, None, flat, 0, None);
            assert_eq!(screen[50 * WIDTH + 50] & 0xFF, value);
        }
    }

    /// The target's alpha is the PSP's stencil: blended or not, a draw
    /// without BLEND_WRITES_ALPHA leaves it (MTX's blur weights the sampled
    /// framebuffer by it); stencil clears write only it.
    #[test]
    fn the_alpha_is_kept_unless_the_draw_writes_the_stencil() {
        let unblended = blend(0, SOURCE, TARGET);
        assert_eq!((unblended.r, unblended.b, unblended.a), (1.0, 0.0, 0.0));
        let blended = blend(Blend::ALPHA.pack(), SOURCE, TARGET);
        assert_eq!((blended.r, blended.b, blended.a), (0.5, 0.5, 0.0));
        let written = blend(BLEND_WRITES_ALPHA, SOURCE, TARGET);
        assert_eq!((written.r, written.a), (1.0, 0.5));
        let stencil_only = blend(Blend::KEEP_COLOR.pack() | BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY, SOURCE, TARGET);
        assert_eq!((stencil_only.r, stencil_only.b, stencil_only.a), (0.0, 1.0, 0.5));
        // A mark that counts up (core `blend::adds_alpha`): + 1, 255 stays.
        let count = nativeres_core::blend::BLEND_COUNTS_UP;
        for (stored, counted) in [(0, 1), (1, 2), (0xFE, 0xFF), (0xFF, 0xFF)] {
            let pixel = blend(count, Color::from_rgba(0x0100_0000), Color::from_rgba(stored << 24 | 0x12_3456)).to_rgba();
            assert_eq!(pixel, counted << 24 | 0x12_3456);
        }
    }

    /// Normal alpha blends into 8-bit targets as the GE does (core
    /// `wide_variant`, the Vita's READ_WIDE programs): each term truncated
    /// on its own, where GXM's blend rounds once (15.69 + 168.63 -> 184);
    /// the target's alpha kept.
    #[test]
    fn eight_bit_targets_blend_as_the_ge() {
        let mut screen = vec![0x3000_00C8u32; WIDTH * HEIGHT]; // red 200, alpha (stencil) 0x30
        let mut depth = vec![1.0f32; WIDTH * HEIGHT];
        let corner = |x: f32, y: f32| FrameVertex { x, y, z: 0.5, w: 1.0, color: 0x2800_0064, ..FrameVertex::default() };
        let triangle = [corner(0.0, 0.0), corner(100.0, 0.0), corner(0.0, 100.0)];
        let draw = Draw { blend: Blend::ALPHA.pack(), scissor_right: 479, scissor_bottom: 271, ..Draw::default() };
        assert!(wide_variant(draw.flags, draw.blend, true).is_some());
        GE_BLEND_FRAME.store(true, std::sync::atomic::Ordering::Relaxed); // a frame that reads its alpha
        draw_triangle(&mut screen, &mut depth, &draw, None, triangle, 0, None);
        GE_BLEND_FRAME.store(false, std::sync::atomic::Ordering::Relaxed);
        // Red 100 at alpha 40 over 200: ((201 x 81) >> 10) + ((401 x 431) >> 10) = 15 + 168.
        assert_eq!(screen[20 * WIDTH + 20], 0x3000_00B7);
        assert_eq!(blend(draw.blend, Color::from_rgba(0x2800_0064), Color::from_rgba(0x3000_00C8)).to_rgba() & 0xFF, 184, "GXM's way");
    }

    /// Blends into 16-bit targets as the GE does, then the cut: the Vita's
    /// 565 / 5551 frame-read programs (vita draw.rs `TARGET_CUT` 1, core
    /// `read_variant`: the normal blend's one-floor terms, the generic
    /// program's) truncate each term; blended in floats the replay came out
    /// a 5-bit step over them (and Sony) wherever the sum crossed a step
    /// (Need for Speed Underground Rivals' main menu: +0.25 levels a channel).
    #[test]
    fn sixteen_bit_targets_blend_as_the_ge() {
        let mut screen = vec![0x3000_00C8u32; WIDTH * HEIGHT]; // red 200
        let mut depth = vec![1.0f32; WIDTH * HEIGHT];
        let corner = |x: f32, y: f32| FrameVertex { x, y, z: 0.5, w: 1.0, color: 0x2800_0064, ..FrameVertex::default() };
        let triangle = [corner(0.0, 0.0), corner(100.0, 0.0), corner(0.0, 100.0)];
        let flags = draw_flags::TARGET_565 << draw_flags::TARGET_FORMAT_SHIFT;
        let draw = Draw { blend: Blend::ALPHA.pack(), flags, scissor_right: 479, scissor_bottom: 271, ..Draw::default() };
        draw_triangle(&mut screen, &mut depth, &draw, None, triangle, 0, None);
        // Red 100 at alpha 40 over 200: 15 + 168 = 183, cut to 5 bits 22,
        // widened 181 (GXM's 184 would give 23: 189); the alpha kept.
        assert_eq!(screen[20 * WIDTH + 20], 0x3000_00B5);
        SIXTEEN_BIT_GE_BLEND.store(false, std::sync::atomic::Ordering::Relaxed);
        let mut screen = vec![0x3000_00C8u32; WIDTH * HEIGHT];
        draw_triangle(&mut screen, &mut depth.iter().map(|_| 1.0).collect::<Vec<_>>(), &draw, None, triangle, 0, None);
        SIXTEEN_BIT_GE_BLEND.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(screen[20 * WIDTH + 20], 0x3000_00BD, "the float blend (--float-blend16)");
    }

    /// FIX B into an 8-bit target (God of War's bloom downsampling: the
    /// target x 0x55 plus the texel): the destination term truncated as
    /// the GE's, as the Vita's generic frame-read program (`wide_variant`).
    #[test]
    fn eight_bit_targets_blend_fix_b_as_the_ge() {
        let mut screen = vec![0x3000_00C8u32; WIDTH * HEIGHT]; // red 200, alpha (stencil) 0x30
        let mut depth = vec![1.0f32; WIDTH * HEIGHT];
        let corner = |x: f32, y: f32| FrameVertex { x, y, z: 0.5, w: 1.0, color: 0xFF00_0064, ..FrameVertex::default() };
        let triangle = [corner(0.0, 0.0), corner(100.0, 0.0), corner(0.0, 100.0)];
        let packed = BLEND_ENABLED | BLEND_FIX_B_ALPHA | 1 | 4 << 4 | 0x55 << BLEND_FIX_B_SHIFT;
        let draw = Draw { blend: packed, flags: draw_flags::TEXTURED, scissor_right: 479, scissor_bottom: 271, ..Draw::default() };
        assert!(wide_variant(draw.flags, draw.blend, true).is_some());
        // A white texel: the source is the vertex colour (modulate).
        let texture = Texture { width: 1, height: 1, pixels: vec![0xFFFF_FFFF], mask: None, levels: Vec::new() };
        GE_BLEND_FRAME.store(true, std::sync::atomic::Ordering::Relaxed);
        draw_triangle(&mut screen, &mut depth, &draw, Some(&texture), triangle, 0, None);
        GE_BLEND_FRAME.store(false, std::sync::atomic::Ordering::Relaxed);
        // 100 + ((401 x 171) >> 10) = 100 + 66; the target's alpha kept.
        assert_eq!(screen[20 * WIDTH + 20], 0x3000_00A6);
        assert_eq!(blend(draw.blend, Color::from_rgba(0xFF00_0064), Color::from_rgba(0x3000_00C8)).to_rgba() & 0xFF, 167, "GXM's way");
    }

    /// God of War's title fence (2026-11-23): rail boxes and planks less
    /// than a depth unit apart. The GE floors the plane at the pixel to 16
    /// bits, so they tie and the later draw wins "<=" (Sony's depth buffer:
    /// 64700 at the post); in floats the earlier box won everywhere.
    #[test]
    fn depth_ties_at_whole_psp_units() {
        let mut screen = vec![0xFF00_0000u32; WIDTH * HEIGHT];
        let mut depth = vec![1.0f32; WIDTH * HEIGHT];
        let flat = |z: f32, color: u32| {
            let corner = |x: f32, y: f32| FrameVertex { x, y, z: z / 65535.0, w: 1.0, color, ..FrameVertex::default() };
            [corner(0.0, 0.0), corner(100.0, 0.0), corner(0.0, 100.0)]
        };
        let draw = Draw { tests: test_flags::DEPTH_TEST | 5 << test_flags::DEPTH_FUNCTION_SHIFT, scissor_right: 479, scissor_bottom: 271, ..Draw::default() };
        draw_triangle(&mut screen, &mut depth, &draw, None, flat(64700.3, 0xFF00_00FF), 0, None);
        draw_triangle(&mut screen, &mut depth, &draw, None, flat(64700.7, 0xFF00_FF00), 0, None);
        assert_eq!(screen[20 * WIDTH + 20], 0xFF00_FF00, "the later draw wins the tie");
    }

    /// The GE floors each vertex's depth before the plane (ppsspp-ref
    /// TransformUnit `GEScreenZ`): a triangle from 64700.9 to 64699.9 is
    /// 64699.5 half way, not 64700.4, so a flat 64700 behind it fails "<=".
    #[test]
    fn vertex_depth_is_floored_before_the_plane() {
        let mut screen = vec![0xFF00_0000u32; WIDTH * HEIGHT];
        let mut depth = vec![1.0f32; WIDTH * HEIGHT];
        let corner = |x: f32, y: f32, z: f32, color: u32| FrameVertex { x, y, z: z / 65535.0, w: 1.0, color, ..FrameVertex::default() };
        let draw = Draw { tests: test_flags::DEPTH_TEST | 5 << test_flags::DEPTH_FUNCTION_SHIFT, scissor_right: 479, scissor_bottom: 271, ..Draw::default() };
        let red = 0xFF00_00FF;
        let sloped = [corner(0.0, 0.0, 64700.9, red), corner(100.0, 0.0, 64699.9, red), corner(0.0, 100.0, 64700.9, red)];
        draw_triangle(&mut screen, &mut depth, &draw, None, sloped, 0, None);
        let green = 0xFF00_FF00;
        let behind = [corner(0.0, 0.0, 64700.0, green), corner(100.0, 0.0, 64700.0, green), corner(0.0, 100.0, 64700.0, green)];
        draw_triangle(&mut screen, &mut depth, &draw, None, behind, 0, None);
        // PSP x 50.25: 64700 - 0.5025 floored = 64699 < 64700.
        assert_eq!(screen[10 * WIDTH + 100], red);
    }

    /// God of War's marks and its blur's test (core `blend::stencil`): a
    /// draw writes its stencil value as the alpha, a tested draw changes
    /// only the pixels whose alpha passes.
    #[test]
    fn stencil_values_are_written_and_tested_on_the_alpha() {
        let mut screen = vec![0x0000_0000u32; WIDTH * HEIGHT];
        let mut depth = vec![1.0f32; WIDTH * HEIGHT];
        let corner = |x: f32, y: f32| FrameVertex { x, y, z: 0.5, w: 1.0, color: 0xFF00_00FF, ..FrameVertex::default() };
        let left = [corner(0.0, 0.0), corner(100.0, 0.0), corner(0.0, 100.0)];
        let whole = [corner(0.0, 0.0), corner(479.0, 0.0), corner(0.0, 271.0)];
        let draw = Draw { blend: BLEND_WRITES_ALPHA, scissor_right: 479, scissor_bottom: 271, ..Draw::default() };
        let mark = StencilState::new(None, Some(0x10));
        draw_triangle(&mut screen, &mut depth, &draw, None, left, 0, Some(mark));
        assert_eq!(screen[20 * WIDTH + 20], 0x1000_00FF, "red, stencil 0x10");
        // Green where (stencil & 0x10) == 0x10, the alpha kept.
        let green = whole.map(|vertex| FrameVertex { color: 0xFF00_FF00, ..vertex });
        let tested = Draw { blend: 0, ..draw };
        draw_triangle(&mut screen, &mut depth, &tested, None, green, 0, Some(StencilState::new(Some((2, 0x10, 0x10)), None)));
        assert_eq!(screen[20 * WIDTH + 20], 0x1000_FF00);
        assert_eq!(screen[20 * WIDTH + 400], 0, "failed the test: untouched");
    }
}
