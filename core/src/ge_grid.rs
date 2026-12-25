//! The GE's texel rules for textured draws off the texel grid: what the
//! replay models with `--ge-positions` (replay raster.rs `DRAW_RULES`; the
//! rules in core ge_math).
//!
//! - centre texels (`CENTRE_TEXELS`): along a screen axis where the texture
//!   is magnified past the GE's sample steps, the sample at the PSP pixel's
//!   centre (ge_math `psp_centre_axes`). The Vita's textured fragment
//!   programs have it as `MagnifiedUv` (nativeres_textured_f.cg and its
//!   sibling sources, GE_MAGNIFIED), per draw from fragment uniform buffer
//!   0, `uGeGrid` (`uniform`; vita draw.rs `use_ge_grid`);
//! - texel cut (`TEXEL_CUT`) and nearest tie (`NEAREST_TIE_RULE`): the
//!   replay's model only. The texture coordinates in 1/16 texels, truncated
//!   toward zero, before the filter (ge_math `texel_fixed`, `texel_cut`;
//!   ppsspp-ref GPU/Software/Sampler.cpp TexelFixed); a nearest sample of a
//!   transformed draw exactly on a texel edge takes the texel before it
//!   (ge_math `nearest_texel`). The Vita's programs had both behind a
//!   switch (renderer c3bb2b3): the ~20 instructions ran for every textured
//!   pixel of every game, switched off too.
//!
//! Not for draws on the texel grid (texel_grid `grid_sampling`: their
//! programs sample as the GE already), textures from our targets (their
//! texels are 2x ones) or with mip levels: `applies`.
//!
//! The centre costs a fragment program ~14 instructions though hardly any
//! pixel is magnified that far (Phantasy Star Portable's title drew at half
//! speed with the rules in every program). So the normal set has two
//! programs of each kind: the plain one, for draws the CPU can tell to have
//! no such pixel (`magnified` false: the same pixels), and its GE_MAGNIFIED
//! twin for the others.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{draw_flags, Draw, Frame, FrameVertex, RawCamera, RawColors, RawTransform};
use crate::ge_math::{LINEAR_CENTRE_LIMIT, NEAREST_CENTRE_LIMIT, NEAREST_TIE};

/// The texel cut, in the replay (`TEXEL_CUT` above; `REPLAY_TEXEL_CUT=1`).
/// Off: measured on the Vita against Sony's pictures with the GE's
/// positions (2026-12-21) it moves Final Fantasy's field (0.602 -> 0.627),
/// Monster Hunter's fly-over (3.355 -> 3.376), Mototrax's title (1.972 ->
/// 1.979) and God of War's title (1.990 -> 1.992) farther, Phantasy Star's
/// creator (1.794 -> 1.770) and Need for Speed's race (5.318 -> 5.317)
/// closer; Kenka Bancho's pins need it.
pub static TEXEL_CUT: AtomicBool = AtomicBool::new(false);
/// The nearest tie, with the cut, in the replay.
pub static NEAREST_TIE_RULE: AtomicBool = AtomicBool::new(false);
/// The texel cut also for the bilinear filter (true) or for the nearest
/// one only (false; `cut_for`), in the replay.
pub static CUT_LINEAR: AtomicBool = AtomicBool::new(true);

/// Whether the texel cut applies to a draw with the bilinear filter
/// (`linear`) or the nearest one, as switched (`TEXEL_CUT`, `CUT_LINEAR`).
pub fn cut_for(rules: Rules, linear: bool) -> bool {
    rules.cut && (!linear || CUT_LINEAR.load(Ordering::Relaxed))
}

/// Centre texels (`CENTRE_TEXELS` above). Debug `centretexels`. Off: on from
/// 2026-12-21 to 2026-12-24 in every game, closer to Sony's pictures (Persona
/// 2's Velvet Room 1.781 -> 1.263), but the longer programs cost 7 to 10 ms of
/// GPU time a frame in 3D scenes (Need for Speed's race 15.9 -> 25.9,
/// Monster Hunter's fly-over 10.4 -> 19.8, Mototrax's race 13.2 -> 20.3).
/// Off, every draw takes its plain program, and none is looked through for
/// magnified pixels.
pub static CENTRE_TEXELS: AtomicBool = AtomicBool::new(false);

/// The centre texels for draws with the bilinear filter too (true, the
/// default), or for nearest ones only (false). Debug `centrelinear`.
pub static CENTRE_LINEAR: AtomicBool = AtomicBool::new(true);

/// Whether a draw with the bilinear filter (`linear`) or the nearest one
/// takes the centre texels, as switched.
pub fn centre_for(linear: bool) -> bool {
    CENTRE_TEXELS.load(Ordering::Relaxed) && (!linear || CENTRE_LINEAR.load(Ordering::Relaxed))
}

/// Draws without a magnified pixel (`magnified`) take the programs without
/// the centre texels (true), or every draw the rule applies to its twin with
/// them (false; the same pixels). Debug `plainprograms`.
pub static PLAIN_PROGRAMS: AtomicBool = AtomicBool::new(true);

/// The texel shift: what the texel cut does to the picture, as one constant
/// offset of a draw's texture coordinates (`shift`). Added where the vertices
/// or their uniforms are made, it costs the fragment programs nothing. Debug
/// `texelshift`, replay `--texel-shift`; per game (game_quirks
/// `texel_shift`).
///
/// - Bilinear: the GE cuts a coordinate to 1/16 texel downward (`texel_fixed`,
///   positive ones), which leaves it 0 to 1/16 texel too low, 1/32 on average
///   over any run of samples that doesn't step in whole sixteenths:
///   `LINEAR_SHIFT`. What stays is at most 1/32 texel either way.
/// - Nearest, transformed: the texel before an edge for a sample on it
///   (`NEAREST_TIE`). floor(x) is the same with and without the cut, so the
///   shift is the whole rule there.
/// - The GE's own filter (`GE_TEXTURES`): its program cuts; through mode, a
///   sample on a whole sixteenth is the one before (`FILTER_TIE`).
pub static TEXEL_SHIFT: AtomicBool = AtomicBool::new(false);
/// The mean of the GE's cut to 1/16 texel, in texels.
pub const LINEAR_SHIFT: f32 = 1.0 / 32.0;
/// How far below a whole sixteenth of a texel the GE's bilinear sample lands
/// (its floored texture planes: `NEAREST_TIE`), in texels: more than what the
/// GPU's interpolation is off at a 512 texel texture's end, less than any
/// other sample's way to its sixteenth. Phantasy Star Portable's letters, 1.25
/// texels per pixel, lie on whole sixteenths: with it 97 % of their pixels are
/// Sony's, without 74 % (the hub, 2026-12-23). Transformed layers go without:
/// at the PSP's pixels they take the one before too, but of a layer at one
/// texel per pixel our samples lie a quarter texel beside those, all on whole
/// sixteenths, and a frame's one pixel lines came out further from the PSP's.
/// They move up by as much: the Vita's interpolation left such samples a hair
/// below their sixteenth by itself (the hub's bottom panel).
pub const FILTER_TIE: f32 = 1.0 / 1024.0;

/// The offset (u, v; 0..1 across the texture) of a draw that `applies`, its
/// texture `width` x `height` texels: `TEXEL_SHIFT`. `linear`: its filter;
/// `ge_filter`: its program filters as the GE, the cut included, so only the
/// ties are left to do. None with the per-pixel cut on.
pub fn shift(width: u32, height: u32, linear: bool, ge_filter: bool, transformed: bool) -> [f32; 2] {
    if !TEXEL_SHIFT.load(Ordering::Relaxed) || cut_for(rules(), linear) {
        return [0.0; 2];
    }
    shift_of(width, height, linear, ge_filter, transformed)
}

/// `shift` with the rule on.
pub fn shift_of(width: u32, height: u32, linear: bool, ge_filter: bool, transformed: bool) -> [f32; 2] {
    let texels = match (linear, ge_filter, transformed) {
        (true, false, _) => LINEAR_SHIFT,
        (true, true, false) => FILTER_TIE,
        (true, true, true) => -FILTER_TIE,
        (false, _, true) => NEAREST_TIE,
        _ => return [0.0; 2],
    };
    [-texels / width.max(1) as f32, -texels / height.max(1) as f32]
}

/// A raw draw's texture coordinate uniforms (`raw_blocks::raw_uv_of`, and
/// `RawColors::texgen_v`, which only the programs with texture coordinates
/// from the normal read) moved by `shift`.
pub fn shifted_raw_uv(raw_uv: [f32; 4], texgen_v: [f32; 4], from_normal: bool, shift: [f32; 2]) -> ([f32; 4], [f32; 4]) {
    let (mut u, mut v) = (raw_uv, texgen_v);
    if from_normal {
        // u and v each a row . (normal, 1).
        u[3] += shift[0];
        v[3] += shift[1];
    } else {
        // Scale u, v, offset u, v.
        u[2] += shift[0];
        u[3] += shift[1];
    }
    (u, v)
}

/// Bilinear textured draws filter as the GE (`filters`; the GE_SHORT programs,
/// nativeres_textured_f.cg `ShortTexel`). Per game (game_quirks
/// `ge_textures`); debug `getextures`, replay `--ge-textures`.
pub static GE_TEXTURES: AtomicBool = AtomicBool::new(false);

/// Whether a draw takes the GE's filter (`GE_TEXTURES`): a bilinear one
/// (`linear`), not on the texel grid (`on_grid`: those have their own exact
/// programs), whose texture one gather can read (`gathers`: texture_cache
/// `gather_texture`; not the views of our targets).
pub fn filters(linear: bool, on_grid: bool, gathers: bool) -> bool {
    GE_TEXTURES.load(Ordering::Relaxed) && linear && !on_grid && gathers
}

/// Whether any of the settings a draw's texture is asked for is on: else it
/// has no filter of the GE's (`filters`), no shift (`TEXEL_SHIFT`) and no
/// centre (`centre_for`), whatever the texture.
pub fn asks_textures() -> bool {
    GE_TEXTURES.load(Ordering::Relaxed) || TEXEL_SHIFT.load(Ordering::Relaxed) || CENTRE_TEXELS.load(Ordering::Relaxed)
}

/// Whether draws may take a twin of their program for how they read their
/// texture (the GE's filter, the centre texels).
pub fn takes_twins() -> bool {
    GE_TEXTURES.load(Ordering::Relaxed) || CENTRE_TEXELS.load(Ordering::Relaxed)
}

/// The fragment uniform buffer the programs read `uGeGrid` from
/// (`BUFFER[0]`).
pub const BUFFER: u32 = 0;

/// Which rules a draw takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rules {
    pub cut: bool,
    pub tie: bool,
    pub centre: bool,
}

impl Rules {
    pub const NONE: Rules = Rules { cut: false, tie: false, centre: false };
}

/// The rules as switched (`TEXEL_CUT`, `NEAREST_TIE_RULE`, `CENTRE_TEXELS`).
pub fn rules() -> Rules {
    Rules {
        cut: TEXEL_CUT.load(Ordering::Relaxed),
        tie: NEAREST_TIE_RULE.load(Ordering::Relaxed),
        centre: CENTRE_TEXELS.load(Ordering::Relaxed),
    }
}

/// `uGeGrid` without the centre: the coordinates as they come.
pub const OFF: [f32; 4] = [0.0, 0.0, -1.0, 0.0];

/// Whether the rules apply to a draw (the module's text): not on the texel
/// grid (`on_grid`: texel_grid `grid_sampling` found one, also where its
/// program was missing), not a texture of our targets, no mip levels
/// (`levels`: the GPU texture's, 0 or 1 without).
pub fn applies(on_grid: bool, from_target: bool, levels: u32) -> bool {
    !on_grid && !from_target && levels <= 1
}

/// A transformed draw (the nearest tie's draws): the GE rounded its
/// corners toward the viewport's centre (the replay's `ge_centre`): a raw
/// draw with its camera, a draw the CPU transformed (a transform, or the
/// centre it noted).
pub fn transformed(frame: &Frame, draw: &Draw) -> bool {
    frame.raw_transform_of(draw).is_some() || frame.transform_of(draw).is_some() || draw.screen_centre().is_some()
}

/// `uGeGrid` for a draw that `applies`, its texture `width` x `height`
/// texels (the GPU texture's), its filter bilinear (`linear`: the draw's,
/// or every draw's by the smooth setting) or nearest: (width x 16, height x
/// 16, limit, 0): 16ths of a texel per unit of the coordinate, and the
/// coordinates' largest change across our pixel in 16ths at which the
/// centre is taken (per PSP pixel, two of ours, in texels: x 16 / 2). Behind
/// it 1 / (width x 16), 1 / (height x 16) for the GE's filter (`uGeTexel`).
pub fn uniform(width: u32, height: u32, linear: bool) -> [f32; 8] {
    let (width, height) = (width.max(1) as f32 * 16.0, height.max(1) as f32 * 16.0);
    [width, height, limit(linear) * 8.0, 0.0, 1.0 / width, 1.0 / height, 0.0, 0.0]
}

/// The change in texels per PSP pixel up to which the centre is taken.
pub fn limit(linear: bool) -> f32 {
    if linear {
        LINEAR_CENTRE_LIMIT
    } else {
        NEAREST_CENTRE_LIMIT
    }
}

/// Triangle corners `magnified` looks at, at most: a raw draw's or a GPU
/// transform's (each corner costs its vertex arithmetic) ...
pub const MOST_CORNERS: usize = 36;
/// ... of a raw draw facing the screen (`facing::faces_screen`: a layer,
/// often the whole screen; Phantasy Star Portable's title backdrop has
/// 1218) ...
pub const MOST_FACING_CORNERS: usize = 1536;
/// ... and corners the CPU placed.
/// (Phantasy Star Portable's hub writes 1590 corners of text in one draw).
pub const MOST_PLACED_CORNERS: usize = 2048;

/// How far (PSP pixels) a corner may lie from where `magnified` has it: the
/// GE's 1/16 grid and the sample lines (ge_math `corner_position`), the
/// GPU's 1/16 Vita pixel grid.
const CORNER_ERROR: f32 = 1.0 / 16.0 + 1.0 / 32.0 + 1.0 / 32.0;

/// Whether textured `draw` may have a pixel the centre texels move: one
/// where its texture (`size` texels, bilinear or not: `linear`) changes
/// along a screen axis, but by no more than the limit (`psp_centre_axes`).
/// False only where no pixel can: the plain program then draws the same
/// picture. True where it isn't known: too many corners (`MOST_CORNERS`),
/// triangles left out at the near plane, vertices that can't be read.
/// `read` copies a raw draw's vertices (`ReadVertices`), as many as are asked
/// for: the first triangle's, then `CHUNK_CORNERS` corners' at a time.
pub fn magnified(frame: &Frame, draw: &Draw, size: (u32, u32), linear: bool, read: ReadVertices) -> bool {
    // Nearest draws nearly always have one: 0 to 0.8 % of the pixels of the
    // dumps' games lie in one without (Persona 2 looks at ~70 a frame for it).
    if !linear {
        return true;
    }
    let Some(stored) = frame.stored_indices(draw) else {
        return true;
    };
    let size = [size.0.max(1) as f32, size.1.max(1) as f32];
    if draw.flags & draw_flags::RAW_VERTICES == 0 {
        let most = if draw.transform == 0 { MOST_PLACED_CORNERS } else { MOST_CORNERS };
        // (The vertex cache's place is known at the frame's end only.)
        return stored.len() > most || draw.flags & draw_flags::CACHED_VERTICES != 0 || any_magnified(&mut frame.screen_corners(draw), size, linear, most, draw.transform == 0);
    }
    let Some((transform, camera)) = frame.raw_transform_of(draw) else {
        return true;
    };
    let facing = draw.bones == 0 && crate::facing::faces_screen(transform, camera);
    let most = if facing { MOST_FACING_CORNERS } else { MOST_CORNERS };
    if stored.len() > most {
        return true;
    }
    // The coordinates' rules only, no lighting worked out.
    let mut colors = frame.raw_colors_of(draw).copied().unwrap_or_default();
    colors.rules = RawColors::default().rules;
    let upright = facing && upright(transform, camera);
    let sprites = draw.flags & draw_flags::RAW_SPRITES != 0;
    let stride = crate::vertex::VertexFormat(draw.vertex_format).layout().size as usize * if sprites { 2 } else { 1 };
    let places = if draw.bones == 0 && !sprites { RawPlaces::new(draw, transform, camera, &colors) } else { None };
    let mut list = Frame::corners_of_stored(draw, stored);
    let mut room = [0u32; READ_WORDS];
    let mut chunk = [0u16; CHUNK_CORNERS];
    let (mut wanted, mut looked_at) = (3, 0);
    loop {
        let mut count = 0;
        for (slot, index) in chunk[..wanted].iter_mut().zip(&mut list) {
            *slot = index;
            count += 1;
        }
        if count == 0 {
            return false;
        }
        looked_at += count;
        let indices = &chunk[..count];
        // (By fours: a sprite's corner is its index modulo 4.)
        let first = indices.iter().copied().min().unwrap_or(0) & !3;
        let last = indices.iter().copied().max().unwrap_or(0);
        let bytes = (last - first) as usize * stride + stride;
        if looked_at > most || count % 3 != 0 || bytes + 3 > 4 * READ_WORDS {
            return true;
        }
        let Some(skip) = read(first as usize * stride, bytes, &mut room) else {
            return true;
        };
        // Safe: words as bytes.
        let copy = unsafe { core::slice::from_raw_parts(room.as_ptr() as *const u8, 4 * READ_WORDS) };
        let Some(copy) = copy.get(skip..skip + bytes) else {
            return true;
        };
        if let Some(places) = &places {
            if places.any_magnified(indices, first, copy, size, linear, upright) {
                return true;
            }
            wanted = CHUNK_CORNERS;
            continue;
        }
        let mut corners = crate::raw_vertex::RawCorners::new(
            frame,
            draw.first_vertex,
            draw.vertex_format,
            (*transform, *camera),
            colors,
            frame.bones_of(draw),
            indices.iter().map(|&index| index - first),
            sprites,
        )
        .over(copy);
        // (Cut at the near plane, a triangle can give two.)
        if any_magnified(&mut corners, size, linear, 2 * CHUNK_CORNERS, upright) || corners.left_out {
            return true;
        }
        wanted = CHUNK_CORNERS;
    }
}

/// Where a raw draw's vertices lie on the screen and their texture
/// coordinates, nothing else: `RawCorners` (colours, fog, cutting) took 5 ms
/// a frame for Phantasy Star Portable's title.
pub(crate) struct RawPlaces {
    uv: crate::zero_alpha::RawUv,
    stride: usize,
    /// The position's place in a vertex, its type (1: s8, 2: s16, 3: float).
    at: usize,
    kind: u32,
    /// Clip x, y, z and w from the raw position: projection x view x world.
    clip: [[f32; 4]; 4],
    viewport: [f32; 4],
}

impl RawPlaces {
    pub(crate) fn new(draw: &Draw, transform: &RawTransform, camera: &RawCamera, colors: &RawColors) -> Option<Self> {
        let format = crate::vertex::VertexFormat(draw.vertex_format);
        let uv = crate::zero_alpha::RawUv::new(format, camera, colors)?;
        let layout = format.layout();
        let kind = draw.vertex_format >> 7 & 3;
        let (stride, at) = (layout.size as usize, layout.position_offset as usize);
        if kind == 0 || at + [0, 3, 6, 12][kind as usize] > stride {
            return None;
        }
        // a x b, b's last row (0, 0, 0, 1) for a 3x4 one.
        let times = |a: &[f32; 4], b: &[[f32; 4]; 3]| -> [f32; 4] {
            core::array::from_fn(|column| a[0] * b[0][column] + a[1] * b[1][column] + a[2] * b[2][column] + if column == 3 { a[3] } else { 0.0 })
        };
        let scale = format.position_scale();
        let clip = camera.projection.map(|row| {
            let [x, y, z, one] = times(&times(&row, &camera.view), &transform.world);
            [x * scale, y * scale, z * scale, one]
        });
        Some(Self { uv, stride, at, kind, clip, viewport: camera.viewport })
    }

    /// Vertex `vertex` of `bytes`; None behind the near plane or outside.
    #[inline]
    pub(crate) fn corner(&self, bytes: &[u8], vertex: usize) -> Option<FrameVertex> {
        let from = vertex * self.stride + self.at;
        let [x, y, z] = match self.kind {
            1 => bytes.get(from..from + 3).map(|b| [b[0] as i8 as f32, b[1] as i8 as f32, b[2] as i8 as f32])?,
            2 => bytes.get(from..from + 6).map(|b| [0, 2, 4].map(|k| i16::from_le_bytes([b[k], b[k + 1]]) as f32))?,
            _ => bytes.get(from..from + 12).map(|b| [0, 4, 8].map(|k| f32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]])))?,
        };
        let [u, v] = self.uv.uv(bytes, vertex as u16)?;
        let [cx, cy, cz, w] = [0, 1, 2, 3].map(|k: usize| {
            let row = &self.clip[k];
            row[0] * x + row[1] * y + row[2] * z + row[3]
        });
        let over_w = 1.0 / w;
        (w > 0.0 && cz >= -w).then(|| FrameVertex {
            x: self.viewport[0] + self.viewport[2] * cx * over_w,
            y: self.viewport[1] + self.viewport[3] * cy * over_w,
            w,
            u,
            v,
            ..Default::default()
        })
    }

    /// `any_magnified` for the triangles of `indices`, their vertices in
    /// `bytes` from number `first` on. True for one that reaches behind the
    /// near plane.
    fn any_magnified(&self, indices: &[u16], first: u16, bytes: &[u8], size: [f32; 2], linear: bool, upright: bool) -> bool {
        let limit = limit(linear);
        // Strips and quads share their vertices: each worked out once.
        let mut known = [(u32::MAX, FrameVertex::default()); 4];
        let mut next = 0;
        let mut corner = |index: u16| -> Option<FrameVertex> {
            if let Some((_, corner)) = known.iter().find(|(number, _)| *number == index as u32) {
                return Some(*corner);
            }
            let corner = self.corner(bytes, (index - first) as usize)?;
            known[next] = (index as u32, corner);
            next = (next + 1) & 3;
            Some(corner)
        };
        indices.chunks_exact(3).any(|triangle| {
            // (A joined strip's empty triangles.)
            if triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[0] == triangle[2] {
                return false;
            }
            match (corner(triangle[0]), corner(triangle[1]), corner(triangle[2])) {
                (Some(a), Some(b), Some(c)) => triangle_magnified(&[a, b, c], size, limit, upright),
                _ => true,
            }
        })
    }
}

/// Copies a draw's vertices from byte `.0` after its vertex 0, `.1` bytes of
/// them, into `.2`: where in it (bytes, at most 3) they begin, None if they
/// can't be read. The vertices lie in PSP RAM, which is not cached: read
/// where they are, a load at a time, the test cost NFS's race 32 ms a frame.
pub type ReadVertices<'a> = &'a mut dyn FnMut(usize, usize, &mut [u32; READ_WORDS]) -> Option<usize>;

/// The corners `magnified` reads at once after the first triangle's, and the
/// room for their vertices.
const CHUNK_CORNERS: usize = 48;
pub const READ_WORDS: usize = 512;

/// The draws found magnified not long ago: they are taken for magnified
/// without a look. Always the right picture, as the programs with the centre
/// texels draw every pixel right; a draw that is no longer magnified gets its
/// plain program some frames late. So the entries needn't be exact either
/// (two draws taken for one).
pub struct MagnifiedMemo {
    /// Per set of two: the key's upper bits << 5 | the frame number (its low
    /// 5 bits) in which the draw is looked at again.
    slots: [[u16; 2]; 1 << Self::SET_BITS],
}

impl MagnifiedMemo {
    const SET_BITS: u32 = 10;
    /// Frames without a look: `WAIT` and up to 15 more by the key, so that a
    /// scene's draws aren't all looked at in the same one.
    const WAIT: u32 = 16;

    pub const fn new() -> Self {
        Self { slots: [[0; 2]; 1 << Self::SET_BITS] }
    }

    /// The set of `key`, and its tag (never 0: a free entry).
    fn place(key: u32) -> (usize, u16) {
        let hash = key.wrapping_mul(0x9E37_79B1);
        ((hash >> (32 - Self::SET_BITS)) as usize, (hash >> 6) as u16 & 0xFFE0 | 0x20)
    }

    /// Whether the draw with `key` counts as magnified in frame `frame`.
    #[inline]
    pub fn known(&self, key: u32, frame: u32) -> bool {
        let (set, tag) = Self::place(key);
        self.slots[set].iter().any(|&slot| slot & 0xFFE0 == tag && slot & 31 != frame as u16 & 31)
    }

    /// The draw with `key` was looked at in frame `frame`: `magnified` or not
    /// (then it is looked at every frame).
    pub fn note(&mut self, key: u32, frame: u32, magnified: bool) {
        let (set, tag) = Self::place(key);
        let set = &mut self.slots[set];
        let own = set.iter().position(|&slot| slot & 0xFFE0 == tag);
        if !magnified {
            if let Some(own) = own {
                set[own] = 0;
            }
            return;
        }
        // Its own entry, a free one, or by turns.
        let place = own.or_else(|| set.iter().position(|&slot| slot == 0)).unwrap_or(frame as usize & 1);
        let wait = Self::WAIT + (key.wrapping_mul(0x9E37_79B1) >> 2 & 15);
        set[place] = tag | (frame.wrapping_add(wait) & 31) as u16;
    }
}

/// Whether a raw draw's screen x depends on its model x alone (y on y, w on
/// z): corners of one model x are then on one screen x whatever is rounded,
/// also once moved to a grid. Products of exact zeros only.
fn upright(transform: &RawTransform, camera: &RawCamera) -> bool {
    // The sizes of every product from model column to clip row.
    let reaches = |row: usize, column: usize| {
        let through = |k: usize| (0..3).map(|r| (camera.view[k][r] * transform.world[r][column]).abs()).sum::<f32>();
        (0..3).any(|k| camera.projection[row][k] != 0.0 && through(k) != 0.0)
    };
    !reaches(0, 1) && !reaches(0, 2) && !reaches(1, 0) && !reaches(1, 2) && !reaches(3, 0) && !reaches(3, 1)
}

/// `magnified` for triangle `corners`, `most` of them; `upright`: as for
/// `triangle_magnified`.
fn any_magnified(corners: &mut impl Iterator<Item = FrameVertex>, size: [f32; 2], linear: bool, most: usize, upright: bool) -> bool {
    let limit = limit(linear);
    let mut count = 0;
    while let Some(a) = corners.next() {
        let (Some(b), Some(c)) = (corners.next(), corners.next()) else {
            return true;
        };
        count += 3;
        if count > most || triangle_magnified(&[a, b, c], size, limit, upright) {
            return true;
        }
    }
    false
}

/// Whether a triangle may have a pixel with a change of the texture
/// coordinates along x or y that is not zero, but at most `limit` texels per
/// PSP pixel: from its plane equations, the corners up to `CORNER_ERROR`
/// off. In perspective u = P / Q with P = u / w and Q = 1 / w linear on the
/// screen: du/dx = (Px Q - P Qx) / Q^2, whose numerator is linear on the
/// triangle (it depends on y alone), so its least size is at a corner unless
/// its sign changes; Q is greatest at a corner. A fifth more than the limit
/// covers the program's differences between two pixels, one of them maybe
/// outside the triangle, for the derivative.
/// `upright`: corners of equal x (or y) are drawn at equal x (y): the change
/// along x then comes from an edge along x alone, however thin the triangle.
/// (A change of 0 counts as magnified: rounding leaves one of a few
/// millionths, and the centre moves a nearest sample on a texel's edge.)
#[inline]
pub fn triangle_magnified(corners: &[FrameVertex; 3], size: [f32; 2], limit: f32, upright: bool) -> bool {
    if upright {
        if let Some(magnified) = edges_magnified(corners, size, limit) {
            return magnified;
        }
    }
    any_triangle_magnified(corners, size, limit, upright)
}

/// `triangle_magnified` for an upright triangle with an edge along x and one
/// along y, at one w (half of a sprite, a letter, a layer's strip): those two
/// tell the changes, the same answer as the plane equations' path gives them
/// (~40 of the hub's draws, ~1000 letters: a third of the look's time).
/// None: another triangle. (Compared as bits: a float compare moves its flags
/// to the core, ~20 cycles on the Cortex-A9.)
#[inline]
fn edges_magnified(corners: &[FrameVertex; 3], size: [f32; 2], limit: f32) -> Option<bool> {
    let bits = |of: fn(&FrameVertex) -> f32| [0, 1, 2].map(|k: usize| of(&corners[k]).to_bits());
    let (w, x, y) = (bits(|c| c.w), bits(|c| c.x), bits(|c| c.y));
    // (w > 0 and a number: 1 to infinity's bits - 1.)
    if w[0] != w[1] || w[0] != w[2] || w[0].wrapping_sub(1) >= 0x7F7F_FFFF {
        return None;
    }
    // The first pair with one `same` and two `other`s.
    let edge = |same: &[u32; 3], other: &[u32; 3]| [(0, 1), (0, 2), (1, 2)].into_iter().find(|&(i, k)| same[i] == same[k] && other[i] != other[k]);
    let (along_x, along_y) = (edge(&y, &x)?, edge(&x, &y)?);
    let limit = limit * 1.2;
    let changes_enough = |(i, k): (usize, usize), length: f32| {
        let (p, q) = (&corners[i], &corners[k]);
        let change = (q.u * size[0] - p.u * size[0]).abs().max((q.v * size[1] - p.v * size[1]).abs());
        change > limit * (length.abs() + 2.0 * CORNER_ERROR)
    };
    Some(!(changes_enough(along_x, corners[along_x.1].x - corners[along_x.0].x) && changes_enough(along_y, corners[along_y.1].y - corners[along_y.0].y)))
}

/// `triangle_magnified` from the plane equations.
fn any_triangle_magnified(corners: &[FrameVertex; 3], size: [f32; 2], limit: f32, upright: bool) -> bool {
    const D: f32 = 2.0 * CORNER_ERROR;
    let [a, b, c] = corners;
    let (x1, y1, x2, y2) = (b.x - a.x, b.y - a.y, c.x - a.x, c.y - a.y);
    let area = x1 * y2 - x2 * y1;
    if (x1 == 0.0 && y1 == 0.0) || (x2 == 0.0 && y2 == 0.0) || (b.x == c.x && b.y == c.y) {
        return false; // nothing to draw, on any grid
    }
    let area_error = D * (x1.abs() + y1.abs() + x2.abs() + y2.abs()) + 2.0 * D * D;
    let one_w = a.w == b.w && a.w == c.w;
    // (NaN: true.)
    if !(a.w > 0.0 && b.w > 0.0 && c.w > 0.0 && area.abs() < f32::INFINITY && area_error < f32::INFINITY) || (!one_w && area.abs() <= area_error) {
        return true;
    }
    let limit = limit * 1.2;
    let texels = [[a.u * size[0], a.v * size[1]], [b.u * size[0], b.v * size[1]], [c.u * size[0], c.v * size[1]]];
    // The change of a value linear on the screen along x (0) or y (1), x
    // `area`, from its corner differences, and its error with the corners off.
    let along = |axis: usize, d1: f32, d2: f32| {
        let change = if axis == 0 { d1 * y2 - d2 * y1 } else { d2 * x1 - d1 * x2 };
        (change, D * (d1.abs() + d2.abs()))
    };
    if one_w {
        let most_area = area.abs() + area_error;
        return (0..2).any(|axis| {
            if upright {
                for (i, k) in [(0, 1), (0, 2), (1, 2)] {
                    let (p, q) = (&corners[i], &corners[k]);
                    let (across, along) = if axis == 0 { (q.y - p.y, q.x - p.x) } else { (q.x - p.x, q.y - p.y) };
                    if across == 0.0 && along != 0.0 {
                        let change = (texels[k][0] - texels[i][0]).abs().max((texels[k][1] - texels[i][1]).abs());
                        return !(change > limit * (along.abs() + D));
                    }
                }
            }
            let mut least = 0.0f32;
            for t in 0..2 {
                let (change, error) = along(axis, texels[1][t] - texels[0][t], texels[2][t] - texels[0][t]);
                least = least.max(change.abs() - error);
            }
            !(least > limit * most_area)
        });
    }
    let q = [1.0 / a.w, 1.0 / b.w, 1.0 / c.w];
    let greatest = q[0].max(q[1]).max(q[2]);
    let least_area = area.abs() - area_error;
    (0..2).any(|axis| {
        let (q_change, q_error) = along(axis, q[1] - q[0], q[2] - q[0]);
        let q_error = (q_error + q_change.abs() / area.abs() * area_error) / least_area;
        let q_change = q_change / area;
        let mut least = 0.0f32;
        for t in 0..2 {
            let p = [texels[0][t] * q[0], texels[1][t] * q[1], texels[2][t] * q[2]];
            let (p_change, p_error) = along(axis, p[1] - p[0], p[2] - p[0]);
            let p_error = (p_error + p_change.abs() / area.abs() * area_error) / least_area;
            let p_change = p_change / area;
            let at = [0, 1, 2].map(|i| p_change * q[i] - p[i] * q_change);
            let (low, high) = (at[0].min(at[1]).min(at[2]), at[0].max(at[1]).max(at[2]));
            let nearest = if low > 0.0 { low } else if high < 0.0 { -high } else { 0.0 };
            let most_p = p[0].abs().max(p[1].abs()).max(p[2].abs());
            least = least.max(nearest - p_error * greatest - most_p * q_error);
        }
        !(least > limit * greatest * greatest)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ge_math::{nearest_texel, texel_cut};

    /// The shortcut for upright halves gives the plane equations' answer
    /// (random halves of rectangles around the limit, sheared and turned
    /// textures, triangles of other shapes left to them).
    #[test]
    fn two_edges_tell_an_upright_triangle() {
        let mut seed = 99u32;
        let mut next = |most: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 12) % most
        };
        let mut seen = [0; 3];
        for _ in 0..200_000 {
            let (x, y) = (next(400) as f32 * 1.25, next(200) as f32 + 0.5);
            let (width, height) = (next(900) as f32 / 16.0 - 20.0, next(900) as f32 / 16.0 - 20.0);
            let w = [1.0, 80.0][next(2) as usize];
            let (u, v) = (next(64) as f32 / 64.0, next(64) as f32 / 64.0);
            let gradient: [f32; 4] = core::array::from_fn(|k| if k % 3 != 0 && next(3) != 0 { 0.0 } else { (next(400) as f32 - 200.0) / 100.0 / 64.0 });
            let corner = |right: bool, down: bool| {
                let (dx, dy) = (if right { width } else { 0.0 }, if down { height } else { 0.0 });
                FrameVertex { x: x + dx, y: y + dy, w, u: u + gradient[0] * dx + gradient[1] * dy, v: v + gradient[2] * dx + gradient[3] * dy, ..Default::default() }
            };
            let mut corners = match next(4) {
                0 => [corner(false, false), corner(true, false), corner(false, true)],
                1 => [corner(true, false), corner(false, true), corner(true, true)],
                2 => [corner(true, true), corner(false, false), corner(true, false)],
                _ => [corner(false, false), corner(true, true), corner(false, false)],
            };
            if next(10) == 0 {
                corners[2].x += 0.75;
            }
            for limit in [limit(true), limit(false)] {
                let expected = any_triangle_magnified(&corners, [64.0, 64.0], limit, true);
                match edges_magnified(&corners, [64.0, 64.0], limit) {
                    Some(magnified) => {
                        assert_eq!(magnified, expected, "{corners:?}");
                        seen[magnified as usize] += 1;
                    }
                    None => seen[2] += 1,
                }
            }
        }
        assert!(seen.iter().all(|&count| count > 20_000), "{seen:?}");
    }

    /// A magnified draw waits 16 to 31 frames, however many draws of a frame
    /// share its key; one found plain is looked at every frame from then on.
    #[test]
    fn magnified_draws_wait() {
        let mut memo = MagnifiedMemo::new();
        assert!((0..64).all(|frame| !memo.known(0, frame) && !memo.known(0x0890_1234, frame)));
        for (key, now) in [(0u32, 5u32), (0x0890_1234, 1000), (0x0890_1240, 31), (u32::MAX, u32::MAX - 3)] {
            memo.note(key, now, true);
            assert!(!memo.known(key ^ 0x10_0000, now + 1));
            let frames = (0..100).take_while(|k| (0..3).all(|_| memo.known(key, now.wrapping_add(*k)))).count();
            assert!((16..32).contains(&frames), "{frames}");
            memo.note(key, now.wrapping_add(frames as u32), false);
            assert!((0..64).all(|frame| !memo.known(key, frame)));
        }
        // Three draws of one set: the third takes a place, one of the others is looked at.
        let keys: Vec<u32> = (0..100_000).filter(|&key| MagnifiedMemo::place(key).0 == 7).take(3).collect();
        for &key in &keys {
            memo.note(key, 0, true);
        }
        assert_eq!(keys.iter().filter(|&&key| memo.known(key, 1)).count(), 2);
    }
    use crate::ge_math::psp_centre_axes;

    /// Cg's frac: x - floor(x) (exact in fp32).
    fn frac(x: f32) -> f32 {
        x - x.floor()
    }

    /// a x b + c as the program's MAD: rounded once (`fused`) or twice.
    fn mad(a: f32, b: f32, c: f32, fused: bool) -> f32 {
        if fused {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    }

    /// `MagnifiedUv` (nativeres_textured_f.cg) step by step in fp32: the
    /// coordinate `uv`, its ddx and ddy (`dx`, `dy`), WPOS, the uniform `g`.
    /// `fused`: the multiply-adds rounded once.
    fn program_uv(uv: [f32; 2], dx: [f32; 2], dy: [f32; 2], position: [f32; 2], g: &[f32], fused: bool) -> [f32; 2] {
        let across = [(dx[0].abs() * g[0]).max(dx[1].abs() * g[1]), (dy[0].abs() * g[0]).max(dy[1].abs() * g[1])];
        let to_centre = position.map(|p| 1.0 - 2.0 * frac(p * 0.5));
        let gate = [0, 1].map(|axis| if across[axis] <= g[2] { to_centre[axis] } else { 0.0 });
        [0, 1].map(|c| mad(dy[c], gate[1], mad(dx[c], gate[0], uv[c], fused), fused))
    }

    /// A small generator (the tests' own, no crate).
    fn generator(seed: u32) -> impl FnMut() -> u32 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        }
    }

    const SIZES: [u32; 11] = [1, 2, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];

    /// The centre: the same axes as the model's `psp_centre_axes` (its
    /// changes per PSP pixel are ours x 2: the limit x 8 in 16ths), and the
    /// replay's coordinate there, here + ddx dx + ddy dy, in its order.
    #[test]
    fn the_programs_centre_is_the_models() {
        let mut next = generator(0x5EED_0003);
        let mut random = move || (next() >> 8) as f32 / 16_777_216.0 - 0.5;
        let mut checked = 0;
        for &size in &SIZES {
            let (w, h) = (size as f32, (size / 2).max(1) as f32);
            for linear in [false, true] {
                let g = uniform(size, (size / 2).max(1), linear);
                let limit = if linear { LINEAR_CENTRE_LIMIT } else { NEAREST_CENTRE_LIMIT };
                for i in 0..20_000 {
                    // Changes around the limit, some exactly on it.
                    let scale = limit / (2.0 * w) * (1.0 + random() * 0.5);
                    let mut dx = [random() * 4.0 * scale, random() * 4.0 * scale * w / h];
                    let dy = [random() * 4.0 * scale, random() * 4.0 * scale * w / h];
                    if i % 7 == 0 {
                        dx[0] = limit / (2.0 * w);
                    }
                    let uv = [random() * 3.0, random() * 3.0];
                    let position = [(next_pixel(i) as f32) + 0.5, (next_pixel(i / 3) as f32) + 0.5];
                    let axes = psp_centre_axes([dx[0] * 2.0 * w, dx[1] * 2.0 * h], [dy[0] * 2.0 * w, dy[1] * 2.0 * h], linear);
                    let to_centre = position.map(|p| ((p - 0.5) as i32 & !1) as f32 + 1.0 - p);
                    let (ox, oy) = (if axes[0] { to_centre[0] } else { 0.0 }, if axes[1] { to_centre[1] } else { 0.0 });
                    let model = [uv[0] + dx[0] * ox + dy[0] * oy, uv[1] + dx[1] * ox + dy[1] * oy];
                    assert_eq!(program_uv(uv, dx, dy, position, &g, false), model, "size {size} linear {linear} dx {dx:?} dy {dy:?}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 400_000);
    }

    /// The shift is the cut's mean: over samples at any step but whole
    /// sixteenths the cut leaves the coordinate 1/32 texel low, and the
    /// shifted one never more than 1/32 from the cut one.
    #[test]
    fn the_shift_is_the_mean_of_the_cut() {
        let shift = shift_of(1, 1, true, false, true)[0];
        for step in [0.013f32, 0.11, 0.371, 0.93, 1.7, 3.33] {
            let (mut plain, mut shifted, mut count) = (0.0f64, 0.0f64, 0);
            for i in 0..4096 {
                let x = 0.007 + i as f32 * step;
                plain += (x - texel_cut(x)) as f64;
                let off = x + shift - texel_cut(x);
                assert!(off.abs() <= 1.0 / 32.0 + 0.001, "{x} {off}");
                shifted += off as f64;
                count += 1;
            }
            let (plain, shifted) = (plain / count as f64, shifted / count as f64);
            assert!((plain - 1.0 / 32.0).abs() < 0.002, "step {step}: {plain}");
            assert!(shifted.abs() < 0.002, "step {step}: {shifted}");
        }
    }

    /// The texel the GPU's point filter takes.
    fn point(uv: f32, size: f32) -> i64 {
        (uv * size).floor() as i64
    }

    /// The nearest filter: the point sample at the shifted coordinate is the
    /// GE's texel, edges included.
    #[test]
    fn the_nearest_shift_is_the_whole_rule() {
        for size in [16u32, 64, 512] {
            let shift = shift_of(size, size, false, false, true)[0];
            for i in 16..size * 16 {
                let uv = i as f32 / (16 * size) as f32;
                assert_eq!(point(uv + shift, size as f32), nearest_texel(uv * size as f32) as i64, "{i} of {size}");
            }
        }
    }

    #[test]
    fn who_takes_which_shift() {
        assert_eq!(shift_of(32, 64, true, false, false), [-1.0 / 1024.0, -1.0 / 2048.0]);
        // The GE's filter cuts itself; through mode's tie stays.
        assert_eq!(shift_of(32, 64, true, true, true), [FILTER_TIE / 32.0, FILTER_TIE / 64.0]);
        assert_eq!(shift_of(32, 64, true, true, false), [-FILTER_TIE / 32.0, -FILTER_TIE / 64.0]);
        assert_eq!(shift_of(32, 64, false, true, true), [-NEAREST_TIE / 32.0, -NEAREST_TIE / 64.0]);
        // Through mode takes the texel after an edge.
        assert_eq!(shift_of(32, 64, false, false, false), [0.0; 2]);
    }

    #[test]
    fn the_shift_goes_into_the_offsets() {
        let (row_u, row_v) = ([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]);
        assert_eq!(shifted_raw_uv(row_u, row_v, false, [0.5, 0.25]), ([1.0, 2.0, 3.5, 4.25], row_v));
        assert_eq!(shifted_raw_uv(row_u, row_v, true, [0.5, 0.25]), ([1.0, 2.0, 3.0, 4.5], [5.0, 6.0, 7.0, 8.25]));
    }

    fn next_pixel(i: usize) -> usize {
        (i * 7919) % 960
    }

    /// Off: the coordinates as they came, whatever the derivatives.
    #[test]
    fn off_is_the_coordinate_itself() {
        let mut next = generator(0x5EED_0004);
        for _ in 0..4000 {
            let uv = ((next() >> 8) as f32 / 16_777_216.0 - 0.5) * 8.0;
            for (dx, dy) in [([uv * 0.01, 0.003], [0.0, uv]), ([0.0; 2], [0.0; 2])] {
                for fused in [false, true] {
                    assert_eq!(program_uv([uv, -uv], dx, dy, [3.5, 8.5], &OFF, fused), [uv, -uv]);
                }
            }
        }
    }

    /// nativeres_textured_f.cg `ShortTexel` on `uniform`'s values: the texel
    /// and the fraction of the GE (its sample half a texel back, cut to 16ths),
    /// the gather well inside the corner its four texels share.
    #[test]
    fn the_short_filter() {
        for size in [8u32, 16, 32, 64, 128, 256, 512] {
            let [sixteenths, _, _, _, step, _, _, _] = uniform(size, size, true);
            for place in -40..(16 * size as i32 + 40) {
                for within in [0.0f32, 0.3, 0.9] {
                    let uv = (place as f32 + within) / sixteenths;
                    let whole = (uv * sixteenths).floor();
                    let ge = whole as i32 - 8; // the GE's sample, 16ths of a texel
                    let half = whole * (1.0 / 16.0) + 0.5;
                    assert_eq!(half - half.floor(), (ge & 15) as f32 / 16.0);
                    // The gather takes the texel left of its place less half a texel, and the next.
                    let from = (whole * step + 0.5 * step) * size as f32 - 0.5;
                    let texel = (ge >> 4) as f32;
                    assert!(from > texel + 1.0 / 64.0 && from < texel + 1.0 - 1.0 / 64.0, "{place} of {size}: {from}, not in {texel}");
                }
            }
        }
    }

    /// The same of our targets (texture_cache `gather_target`), whose sizes are
    /// no powers of two: the coordinates in 16ths are to the bit those of the
    /// four point samples (nativeres_textured_f.cg `GeTexel`), and the gather is
    /// as well inside.
    #[test]
    fn the_short_filter_of_our_targets() {
        for size in (32u32..=512).step_by(32).chain([272, 480, 544, 960]) {
            let [sixteenths, _, _, _, step, _, _, _] = uniform(size, size, true);
            for part in -(1i32 << 12)..(1 << 16) + (1 << 12) {
                let uv = part as f32 / 65536.0 + 1.0 / 3.0e6;
                assert_eq!((uv * sixteenths).to_bits(), (uv * size as f32 * 16.0).to_bits());
                let whole = (uv * sixteenths).floor();
                let from = (whole * step + 0.5 * step) * size as f32 - 0.5;
                let texel = ((whole as i32 - 8) >> 4) as f32;
                assert!(from > texel + 1.0 / 33.0 && from < texel + 1.0 - 1.0 / 33.0, "{part} of {size}: {from}, not in {texel}");
            }
        }
    }

    /// Phantasy Star Portable's letters (through mode, 1.25 x 1.58 texels per
    /// pixel): at the hub's (271, 213) the sample is on whole sixteenths, u
    /// 2630 and 2570, and the GE takes the ones before (Sony's 66, 82, 99;
    /// ours 82, 99, 115). Every other sample stays in its sixteenth.
    #[test]
    fn the_filters_sample_on_a_sixteenth_is_the_one_before() {
        let [u, v] = shift_of(512, 256, true, true, false);
        let sixteenth = |uv: f32, shift: f32, size: f32| ((uv + shift) * (size * 16.0)).floor() as i32;
        for whole in [2630, 2570, 868, 892, 16, 8191] {
            let at = whole as f32 / 8192.0;
            assert_eq!(sixteenth(at, u, 512.0), whole - 1);
            for off in [0.05f32, 1.0 / 3.0, 2.0 / 3.0, 0.95] {
                assert_eq!(sixteenth(at + off / 8192.0, u, 512.0), whole);
            }
        }
        // A transformed layer's stays, a hair below it (the Vita's rounding) too.
        let up = shift_of(512, 256, true, true, true)[0];
        for whole in [2630, 4186, 16, 8191] {
            for noise in [0.0f32, -0.01] {
                assert_eq!(sixteenth((whole as f32 + noise) / 8192.0, up, 512.0), whole);
            }
        }
        assert_eq!(sixteenth(998.0 / 4096.0, v, 256.0), 997);
        assert_eq!(sixteenth(1343.3334 / 4096.0, v, 256.0), 1343);
    }

    #[test]
    fn only_bilinear_draws_off_the_grid_filter_as_the_ge() {
        assert!(!filters(true, false, true), "off by default");
        GE_TEXTURES.store(true, Ordering::Relaxed);
        let taken = [filters(true, false, true), filters(false, false, true), filters(true, true, true), filters(true, false, false)];
        GE_TEXTURES.store(false, Ordering::Relaxed);
        assert_eq!(taken, [true, false, false, false]);
    }

    #[test]
    fn the_uniform_follows_the_draw() {
        assert_eq!(uniform(256, 64, false), [4096.0, 1024.0, 8.0, 0.0, 1.0 / 4096.0, 1.0 / 1024.0, 0.0, 0.0]);
        // Bilinear: the centre at 1/16 texel per PSP pixel.
        assert_eq!(uniform(256, 64, true)[..4], [4096.0, 1024.0, 0.5, 0.0]);
        assert!(applies(false, false, 1) && applies(false, false, 0));
        assert!(!applies(true, false, 0) && !applies(false, true, 0) && !applies(false, false, 4));
    }

    /// Off, every draw takes its plain program: the ones with the centre
    /// texels cost 7 to 10 ms of GPU time a frame.
    #[test]
    fn the_centre_texels_are_off() {
        assert!(!centre_for(true) && !centre_for(false));
    }

    /// Draws that read one of our targets never take the centre texels.
    #[test]
    fn textures_from_our_targets_never_take_the_centre() {
        for on_grid in [false, true] {
            for levels in 0..8 {
                assert!(!applies(on_grid, true, levels));
            }
        }
    }

    fn corner(x: f32, y: f32, w: f32, u: f32, v: f32) -> FrameVertex {
        FrameVertex { x, y, w, u, v, ..FrameVertex::default() }
    }

    /// A quad's two triangles over (x0, y0)..(x1, y1), its texture (64
    /// texels) `du` x `dv` texels per PSP pixel.
    fn quad(du: f32, dv: f32) -> [[FrameVertex; 3]; 2] {
        let at = |x: f32, y: f32| corner(x, y, 1.0, (x - 10.0) * du / 64.0, (y - 20.0) * dv / 64.0);
        let (a, b, c, d) = (at(10.0, 20.0), at(210.0, 20.0), at(10.0, 120.0), at(210.0, 120.0));
        [[a, b, c], [b, d, c]]
    }

    fn quad_magnified(du: f32, dv: f32, linear: bool) -> bool {
        any_magnified(&mut quad(du, dv).into_iter().flatten(), [64.0, 64.0], linear, MOST_CORNERS, true)
    }

    #[test]
    fn a_layer_is_magnified_where_its_texels_are_larger_than_the_steps() {
        // Nearest: up to a texel per pixel.
        assert!(quad_magnified(0.5, 0.5, false) && quad_magnified(1.0, 1.0, false));
        assert!(!quad_magnified(1.5, 1.5, false));
        // Along one axis is enough.
        assert!(quad_magnified(1.5, 0.5, false) && quad_magnified(0.5, 1.5, false));
        // Bilinear: up to 1/16 texel per pixel.
        assert!(!quad_magnified(0.5, 0.5, true) && !quad_magnified(0.1, 0.1, true));
        assert!(quad_magnified(0.05, 0.05, true) && quad_magnified(0.0625, 0.5, true));
        // No change: what rounding makes of it.
        assert!(quad_magnified(0.0, 0.0, true) && quad_magnified(0.0, 0.5, true) && quad_magnified(2.0, 0.0, false));
    }

    #[test]
    fn unknown_draws_are_magnified() {
        let many = quad(4.0, 4.0).into_iter().flatten().cycle().take(MOST_CORNERS + 3);
        assert!(any_magnified(&mut many.into_iter(), [64.0, 64.0], false, MOST_CORNERS, true));
        for bad in [0.0, -1.0, f32::NAN] {
            let [mut triangle, _] = quad(4.0, 4.0);
            triangle[1].w = bad;
            assert!(triangle_magnified(&triangle, [64.0; 2], 1.0, false), "w {bad}");
        }
        let [mut triangle, _] = quad(4.0, 4.0);
        triangle[2].x = f32::NAN;
        assert!(triangle_magnified(&triangle, [64.0; 2], 1.0, false));
        // Two corners on one point: nothing drawn.
        let [mut triangle, _] = quad(0.5, 0.5);
        triangle[1] = triangle[0];
        assert!(!triangle_magnified(&triangle, [64.0; 2], 1.0, false));
    }

    /// Random triangles, flat and in perspective, their corners moved by up
    /// to the grids' error: wherever a pixel of ours inside has a change
    /// within the limit (as the program takes it: the difference to the next
    /// pixel), the triangle was called magnified; and most of the others
    /// were not.
    #[test]
    fn a_magnified_pixel_is_never_missed() {
        let mut next = generator(0x5EED_0006);
        let mut random = move || (next() >> 8) as f32 / 16_777_216.0;
        let (mut with, mut without, mut called) = (0u32, 0u32, 0u32);
        for round in 0..60_000 {
            let linear = round % 2 == 0;
            let limit = limit(linear);
            let size = [64.0, 128.0];
            let extent = [6.0, 40.0, 200.0][round % 3];
            let depth = [0.0, 0.5, 6.0][round / 3 % 3];
            // Texels per pixel around the limit, up to 30 times past it.
            let scale = limit * (0.3 + 30.0 * random() * random());
            let (ux, uy, vx, vy) = (random() - 0.5, random() - 0.5, random() - 0.5, random() - 0.5);
            let triangle = [0; 3].map(|_| {
                let (x, y) = (extent * random(), extent * random());
                let w = 1.0 + depth * random();
                corner(x, y, w, 2.0 * scale * (ux * x + uy * y) * w / size[0], 2.0 * scale * (vx * x + vy * y) * w / size[1])
            });
            let says = triangle_magnified(&triangle, size, limit, false);
            called += says as u32;
            let mut moved = triangle;
            for corner in &mut moved {
                corner.x += CORNER_ERROR * (2.0 * random() - 1.0);
                corner.y += CORNER_ERROR * (2.0 * random() - 1.0);
            }
            let edge = |p: &FrameVertex, q: &FrameVertex, at: (f32, f32)| (q.x - p.x) * (at.1 - p.y) - (q.y - p.y) * (at.0 - p.x);
            let area = edge(&moved[0], &moved[1], (moved[2].x, moved[2].y));
            if area.abs() < 0.5 {
                continue;
            }
            let at = |at: (f32, f32)| {
                let weights = [edge(&moved[1], &moved[2], at) / area, edge(&moved[2], &moved[0], at) / area, edge(&moved[0], &moved[1], at) / area];
                let q: f32 = (0..3).map(|i| weights[i] / moved[i].w).sum();
                let sum = |f: &dyn Fn(&FrameVertex) -> f32| (0..3).map(|i| weights[i] * f(&moved[i]) / moved[i].w).sum::<f32>() / q;
                (weights, [sum(&|c| c.u) * size[0], sum(&|c| c.v) * size[1]])
            };
            let mut has = false;
            for step in 0..400 {
                let place = (0.5 * ((extent * 2.0 * random()) as u32 as f32) + 0.25, 0.5 * ((step % 20) as f32 * extent / 10.0).floor() + 0.25);
                let (weights, here) = at(place);
                if weights.iter().any(|&weight| weight < 0.0) {
                    continue;
                }
                let (right, below) = (at((place.0 + 0.5, place.1)).1, at((place.0, place.1 + 0.5)).1);
                let change = |to: [f32; 2]| [0, 1].map(|c| 2.0 * (to[c] - here[c]));
                let [x, y] = psp_centre_axes(change(right), change(below), linear);
                has |= x || y;
            }
            with += has as u32;
            without += !has as u32;
            assert!(says || !has, "round {round}: {triangle:?} linear {linear}");
        }
        std::println!("{with} triangles with a magnified pixel, {without} without; {called} called magnified");
        assert!(with > 5000 && without > 5000 && called < with + without / 2);
    }
}
