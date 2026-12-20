//! Normal alpha blends whose source is opaque everywhere.
//!
//! The GE blends a source of alpha 255 with "source alpha, one minus
//! source alpha, add" into exactly the source: its terms ((2c + 1)(2f + 1))
//! >> 10 give c for f = 255 and 0 for f = 0 (`frame::ge_blend_term`). So a
//! draw into a 16-bit target whose every fragment has alpha 255 can take
//! the frame-read program for "no blending" (`ReadWay::Off`: no frame read,
//! the same cut and dither) and draw the same picture. Monster Hunter
//! Freedom draws its whole ground that way (normal blending on, opaque
//! palettes, vertex alpha 255): the frame reads cost the river field
//! several ms of GPU time.
//!
//! A fragment's alpha is the texel's times the vertex's ((p + 1) t >> 8,
//! 255 only when both are 255), so this module answers two questions: is
//! every texel the GPU can sample opaque (`opaque_table_entries`, for our
//! palette textures), and is every vertex's final alpha 255
//! (`lowest_vertex_alpha`, `RawColors::alpha_always_255`). Interpolated
//! alphas between vertices of alpha 255 are 255, and so are filtered texels
//! between opaque ones.

use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{draw_flags, Draw, Frame, GpuLights, RawColors, ReadVariant, ReadWay};
use crate::raw_vertex::lighting;
use crate::vertex::VertexFormat;

/// `opaque_table_entries` bit: the first 16 entries are opaque (enough for
/// 4-bit index textures, which sample only those).
pub const FIRST_16_OPAQUE: u8 = 1;
/// `opaque_table_entries` bit: all 256 entries are opaque.
pub const ALL_256_OPAQUE: u8 = 2;

/// `opaque_table_entries` bit: the first 16 entries have alpha 0 or 255.
pub const FIRST_16_CUTOUT: u8 = 4;
/// `opaque_table_entries` bit: all 256 entries have alpha 0 or 255.
pub const ALL_256_CUTOUT: u8 = 8;

/// Which parts of a 256-colour table (RGBA, `texture::palette_rgba`) are
/// opaque: `FIRST_16_OPAQUE`, `ALL_256_OPAQUE`, and which have no alpha
/// between 0 and 255: `FIRST_16_CUTOUT`, `ALL_256_CUTOUT`.
pub fn opaque_table_entries(table: &[u32; 256]) -> u8 {
    // Per entry: 1 if its alpha is below 255, 2 if it is between 0 and 255.
    let kinds = |entries: &[u32]| {
        entries.iter().fold(0u32, |kinds, entry| {
            let alpha = entry >> 24;
            kinds | (alpha != 0xFF) as u32 | ((alpha.wrapping_sub(1) < 0xFE) as u32) << 1
        })
    };
    let first = kinds(&table[..16]);
    let all = first | kinds(&table[16..]);
    let bit = |kinds: u32, kind: u32, bit: u8| if kinds & kind == 0 { bit } else { 0 };
    bit(first, 1, FIRST_16_OPAQUE) | bit(all, 1, ALL_256_OPAQUE) | bit(first, 2, FIRST_16_CUTOUT) | bit(all, 2, ALL_256_CUTOUT)
}

/// True if a palette texture of PSP format `format` (4 = 4-bit indices,
/// 5..7 = 8, 16, 32 bits) samples only opaque entries of a table with
/// `opaque_table_entries` result `entries`.
pub fn palette_texture_opaque(format: u8, entries: u8) -> bool {
    if format == 4 {
        entries & FIRST_16_OPAQUE != 0
    } else {
        entries & ALL_256_OPAQUE != 0
    }
}

/// True if a palette texture of PSP format `format` (as
/// `palette_texture_opaque`) samples only entries of alpha 0 or 255 of a table
/// with `opaque_table_entries` result `entries`.
pub fn palette_texture_cutout(format: u8, entries: u8) -> bool {
    entries & if format == 4 { FIRST_16_CUTOUT } else { ALL_256_CUTOUT } != 0
}

/// Normal and additive blends into 8-bit targets of sprites cut out by their
/// palette (`palette_texture_cutout`, every vertex alpha 255, the nearest
/// texel) go without a frame read (`cutout_draw`): on by default; off: through
/// the frame-read program, the same pixels. Debug `cutoutsources`, replay
/// `--no-cutout-sources`.
pub static CUTOUT_SOURCES: AtomicBool = AtomicBool::new(true);

/// Whether `draw`, textured from a palette of alphas 0 and 255 only and of
/// vertex alpha 255 everywhere, has only these two alphas in its fragments
/// too. The GE's modulate ((p + 1) t) >> 8 gives the texel's alpha t for p =
/// 255, and the nearest texel is one of the palette's entries: not where the
/// texture is filtered or has mip levels. The GE's normal blend is then the
/// source or the target itself (`frame::ge_blend_term` with a factor of 255
/// gives the color, with 0 nothing), its additive one their sum or the
/// target, and so are GXM's: s x 1 + d x 0 and s x 0 + d x 1.
///
/// Without fog and alpha test only (the programs without a frame read gain
/// nothing there), and vertices of ours in screen space: the colors of others
/// cost a read of the game's memory.
pub fn cutout_draw(draw: &Draw) -> bool {
    const WANTED: u32 = draw_flags::TEXTURED;
    const NOT: u32 = draw_flags::LINEAR_FILTER | draw_flags::MIPS | draw_flags::FOG | draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES;
    draw.flags & (WANTED | NOT) == WANTED && draw.transform == 0 && CUTOUT_SOURCES.load(Ordering::Relaxed)
}

/// Palette textures whose palette has transparent entries no texel uses
/// count as opaque (`texels_use_only_opaque_entries`, found when they are
/// decoded: `TextureCache::opaque_rows`): on by default; off: only those
/// whose whole palette is opaque, as before. Debug `usedentries`.
pub static USED_ENTRIES: AtomicBool = AtomicBool::new(true);

/// Largest texture `texels_use_only_opaque_entries` looks at, in bytes of
/// indices: ~3 cycles a byte, once per decode.
pub const USED_ENTRIES_MOST_BYTES: usize = 32 * 1024;

/// True if every index in `data` (the bytes a palette texture of PSP format
/// `format`, 4 or 5, is decoded from; padding beside the texels counts too)
/// names an opaque entry of `table` (`texture::palette_rgba`): whatever the
/// texture unit samples, nearest or filtered, is opaque then. Need for Speed
/// Underground Rivals' sky: 253 of 256 entries used, the 3 transparent ones
/// not. False for other formats, no data or more than
/// `USED_ENTRIES_MOST_BYTES`.
pub fn texels_use_only_opaque_entries(format: u8, data: &[u8], table: &[u32; 256]) -> bool {
    if !matches!(format, 4 | 5) || data.is_empty() || data.len() > USED_ENTRIES_MOST_BYTES {
        return false;
    }
    let transparent = |index: usize| table[index] >> 24 != 0xFF;
    // Per byte of `data`: 1 if it names a transparent entry.
    let mut bad = [0u8; 256];
    for (byte, bad) in bad.iter_mut().enumerate() {
        *bad = if format == 4 { transparent(byte & 0xF) || transparent(byte >> 4) } else { transparent(byte) } as u8;
    }
    // In pieces on the stack: `data` may be a texture's own memory, slow to
    // read byte by byte. Most textures with transparent texels end at the
    // first piece.
    let mut piece = [0u8; 256];
    data.chunks(piece.len()).all(|bytes| {
        let piece = &mut piece[..bytes.len()];
        piece.copy_from_slice(bytes);
        piece.iter().fold(0, |any, &byte| any | bad[byte as usize]) == 0
    })
}

/// The lowest alpha (widened to 8 bits, as `VertexFormat` decodes colours)
/// of the vertices in `vertices` (whole vertices of `format`, back to
/// back), or None if the format has no colour (the draw's material colour
/// counts then). A trailing part vertex is left out.
pub fn lowest_vertex_alpha(format: VertexFormat, vertices: &[u8]) -> Option<u8> {
    let layout = format.layout();
    let at = layout.color_offset? as usize;
    let stride = layout.size as usize;
    if stride == 0 {
        return Some(0);
    }
    let fields = vertices.chunks_exact(stride);
    let half = |vertex: &[u8]| u16::from_le_bytes([vertex[at], vertex[at + 1]]);
    Some(match format.color_format_bits() {
        // 565: no alpha (opaque).
        4 => 0xFF,
        // 5551: the top bit.
        5 => {
            if fields.into_iter().all(|vertex| half(vertex) & 0x8000 != 0) {
                0xFF
            } else {
                0
            }
        }
        // 4444: the top nibble, widened x 17.
        6 => fields.map(|vertex| (half(vertex) >> 12) as u8).min().unwrap_or(0xF) * 17,
        // 8888: the top byte.
        _ => fields.map(|vertex| vertex[at + 3]).min().unwrap_or(0xFF),
    })
}

/// GPU-lit draws whose light set gives every vertex an alpha of 255
/// (`lit_alpha_reaches`) count as opaque sources: on by default; off: only
/// those made opaque, as before. Debug `litopaque`.
pub static LIT_OPAQUE: AtomicBool = AtomicBool::new(true);

/// True if every vertex of a draw lit by the GPU with `lights` ends up with
/// an alpha of at least `target`, when the lowest vertex alpha is `lowest`
/// (None: the vertices have no colour).
///
/// The GE's lights add nothing to the alpha: a light's colour factor has
/// alpha 1 (2 x 0 + 1), so each light's term ((2 x 0 + 1)(2m + 1)) >> 10
/// is 0 (ppsspp-ref GPU/Software/Lighting.cpp). The emission has no alpha
/// either. What is left is the ambient product ((2a + 1)(2m + 1)) >> 10 of
/// AMBIENT_ALPHA a and the material's ambient alpha m (the vertex's alpha
/// under MATERIAL_UPDATE): 255 exactly when both are 255. The vertex
/// programs compute that product as the GE (nativeres_raw_v.cg, core
/// `GpuLights::ge_color_part`); the float ones (point lights outside God
/// of War's set) saturate(a m), at least as low: both are asked. A draw
/// made opaque (`material_diffuse` w) has 255.
pub fn lit_alpha_reaches(lights: &GpuLights, lowest: Option<u8>, target: u8) -> bool {
    if target == 0 || lights.material_diffuse[3] > 0.5 {
        return true;
    }
    let to8 = |value: f32| ((value * 255.0 + 0.5) as i32).clamp(0, 255) as u32;
    let (material, material_float) = if lights.from_vertex[0] > 0.5 {
        let Some(alpha) = lowest else {
            return false;
        };
        (alpha as u32, alpha as f32 * (1.0 / 255.0))
    } else {
        (to8(lights.material_ambient[3]), lights.material_ambient[3])
    };
    let ge = ((2 * to8(lights.ambient[3]) + 1) * (2 * material + 1)) >> 10;
    let float = (lights.ambient[3] * material_float).clamp(0.0, 1.0) * 255.0;
    ge >= target as u32 && float >= target as f32
}

impl RawColors {
    /// True if every vertex of a raw draw with these colour rules ends up
    /// with alpha 255 when the lowest vertex alpha is `lowest` (None: the
    /// vertices have no colour). Each rule (`RawColors::color`: ambient
    /// lighting, opaque, doubling, replace) keeps a higher alpha at least
    /// as high, so the lowest one decides. Lit by the GPU's lights: only
    /// when the draw is made opaque (the lights' alpha isn't looked at;
    /// `alpha_reaches_lit` looks).
    pub fn alpha_always_255(&self, lowest: Option<u8>) -> bool {
        self.alpha_reaches(lowest, 0xFF)
    }

    /// `alpha_reaches`, with the light set of a draw lit by the GPU
    /// (`lights`, None if it has none) asked as well (`lit_alpha_reaches`,
    /// while `LIT_OPAQUE` is on): a draw that isn't made opaque reaches
    /// `target` when its lights give that alpha. Other draws as
    /// `alpha_reaches`.
    pub fn alpha_reaches_lit(&self, lights: Option<&GpuLights>, lowest: Option<u8>, target: u8) -> bool {
        if self.alpha_reaches(lowest, target) {
            return true;
        }
        self.rules[0] == lighting::LIGHTS
            && LIT_OPAQUE.load(Ordering::Relaxed)
            && lights.is_some_and(|lights| lit_alpha_reaches(lights, lowest, target))
    }

    /// `least_alpha_reaching` for `alpha_reaches_lit`.
    pub fn least_alpha_reaching_lit(&self, lights: Option<&GpuLights>, target: u8) -> Option<u8> {
        least_reaching(|lowest| self.alpha_reaches_lit(lights, Some(lowest), target))
    }

    /// True if every vertex of a raw draw with these colour rules ends up
    /// with an alpha of at least `target` when the lowest vertex alpha is
    /// `lowest` (None: no colour); `alpha_always_255` for 255. Lit by the
    /// GPU's lights: only when the draw is made opaque (or for target 0).
    pub fn alpha_reaches(&self, lowest: Option<u8>, target: u8) -> bool {
        if self.rules[0] == lighting::LIGHTS {
            return self.rules[1] != 0.0 || target == 0;
        }
        let vertex = lowest.map(|alpha| (alpha as u32) << 24 | 0x00FF_FFFF);
        self.color(vertex) >> 24 >= target as u32
    }

    /// The lowest vertex alpha (8 bits) that these rules turn into 255
    /// (`alpha_always_255`), or None if not even 255 does: a draw's vertices
    /// all end up opaque exactly when each has at least this alpha
    /// (`least_alpha_reaching(255)`).
    pub fn least_opaque_alpha(&self) -> Option<u8> {
        self.least_alpha_reaching(0xFF)
    }

    /// The lowest vertex alpha (8 bits) that these rules turn into at least
    /// `target` (`alpha_reaches`), or None if not even 255 does. Every rule
    /// keeps a higher alpha at least as high (ambient lighting's product and
    /// emission, doubling, the opaque and replace rules set it), so the
    /// answer is a threshold, found by halving 0..255.
    pub fn least_alpha_reaching(&self, target: u8) -> Option<u8> {
        least_reaching(|lowest| self.alpha_reaches(Some(lowest), target))
    }
}

/// The lowest vertex alpha for which `reaches` holds, None if not even 255
/// does; `reaches` must hold for every alpha above one for which it holds.
fn least_reaching(reaches: impl Fn(u8) -> bool) -> Option<u8> {
    if !reaches(0xFF) {
        return None;
    }
    if reaches(0) {
        return Some(0);
    }
    // 0 fails, 255 passes: the threshold lies in (low, high].
    let (mut low, mut high) = (0u8, 0xFFu8);
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if reaches(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    Some(high)
}

/// True if every vertex a raw draw uses has an alpha (widened to 8 bits as
/// `lowest_vertex_alpha`) of at least `least`: the vertices of its index
/// runs (`runs`: `stored` as [primitive type, count, first vertex] triples)
/// or the ones its indices name, not the whole span `first..end` between
/// them (`raw_vertex_span`). The other vertices of the span give no
/// fragment: Kenka Bancho's train draws ~100 vertices each out of a model
/// buffer of ~1,800 that every draw spans, and on the Vita each vertex read
/// is an uncached load from PSP RAM (~0.2 us): 12.6 MB of spans a frame cost
/// the display thread 88 ms, the used vertices are 0.8 MB.
///
/// `window`: the draw's vertices from its vertex 0, back to back in
/// `format` (which has a colour), at least up to `end`. Each used vertex is
/// read once (`seen`: one bit per vertex of `first..end`, zero, at least
/// (end - first) / 32 words rounded up), and the scan stops at the first
/// one below `least`. False if a vertex lies outside `window`, `first..end`
/// or `seen`.
pub fn used_alphas_reach(
    format: VertexFormat,
    window: &[u8],
    stored: &[u16],
    runs: bool,
    (first, end): (u32, u32),
    least: u8,
    seen: &mut [u32],
) -> bool {
    let layout = format.layout();
    let Some(at) = layout.color_offset else {
        return false; // no colour: the caller asks the rules alone
    };
    let bits = format.color_format_bits();
    if least == 0 || bits == 4 {
        return true; // every alpha reaches 0; 565 has none: 255
    }
    let stride = layout.size as usize;
    // The byte that holds the alpha: the high byte of a 16-bit colour, the
    // top byte of 8888. One load per vertex (uncached on the Vita).
    let byte = at as usize + if bits == 7 { 3 } else { 1 };
    let alpha = |high: u8| -> u8 {
        match bits {
            5 => if high & 0x80 != 0 { 0xFF } else { 0 },
            6 => (high >> 4) * 17,
            _ => high,
        }
    };
    let mut check = |vertex: u32| -> bool {
        let Some(slot) = vertex.checked_sub(first).filter(|_| vertex < end) else {
            return false;
        };
        let (word, bit) = ((slot / 32) as usize, 1u32 << (slot % 32));
        let Some(seen_word) = seen.get_mut(word) else {
            return false;
        };
        if *seen_word & bit != 0 {
            return true;
        }
        *seen_word |= bit;
        window.get(vertex as usize * stride + byte).is_some_and(|&high| alpha(high) >= least)
    };
    if runs {
        for run in stored.chunks_exact(3) {
            // Sprites: two vertices per count (as `raw_vertex_span`).
            let count = if run[0] as u32 == crate::command::primitive::RECTANGLES { 2 * run[1] as u32 } else { run[1] as u32 };
            let start = run[2] as u32;
            if !(start..start + count).all(&mut check) {
                return false;
            }
        }
        true
    } else {
        stored.iter().all(|&index| check(index as u32))
    }
}

/// `used_alphas_reach` with the alpha bytes loaded `BATCH` at a time:
/// the used vertices' offsets are gathered first, then `BATCH` loads are
/// issued back to back before any is compared, so that loads from uncached
/// memory can be in flight together instead of each waiting for the one
/// before (vita draw.rs `OPAQUE_BATCH`). The same answer: it is "every used
/// vertex lies in `window`, `first..end` and `seen` and has an alpha of at
/// least `least`", whatever the order; at most `BATCH - 1` vertices more are
/// read before a scan that fails stops.
pub fn used_alphas_reach_batched<const BATCH: usize>(
    format: VertexFormat,
    window: &[u8],
    stored: &[u16],
    runs: bool,
    (first, end): (u32, u32),
    least: u8,
    seen: &mut [u32],
) -> bool {
    let layout = format.layout();
    let Some(at) = layout.color_offset else {
        return false; // no colour: the caller asks the rules alone
    };
    let bits = format.color_format_bits();
    if least == 0 || bits == 4 {
        return true; // every alpha reaches 0; 565 has none: 255
    }
    let stride = layout.size as usize;
    let byte = at as usize + if bits == 7 { 3 } else { 1 };
    let alpha = |high: u8| -> u8 {
        match bits {
            5 => if high & 0x80 != 0 { 0xFF } else { 0 },
            6 => (high >> 4) * 17,
            _ => high,
        }
    };
    let mut batch = [0usize; BATCH];
    let mut count = 0usize;
    // Loads the batch (padded with its first offset: every load is one
    // inside the window), then compares.
    let flush = |batch: &mut [usize; BATCH], count: usize| -> bool {
        for slot in count..BATCH {
            batch[slot] = batch[0];
        }
        let base = window.as_ptr();
        let mut highs = [0u8; BATCH];
        for (high, &offset) in highs.iter_mut().zip(batch.iter()) {
            // Safe: every offset was checked against the window's length.
            *high = unsafe { core::ptr::read_volatile(base.add(offset)) };
        }
        highs.iter().all(|&high| alpha(high) >= least)
    };
    let mut check = |vertex: u32| -> bool {
        let Some(slot) = vertex.checked_sub(first).filter(|_| vertex < end) else {
            return false;
        };
        let (word, bit) = ((slot / 32) as usize, 1u32 << (slot % 32));
        let Some(seen_word) = seen.get_mut(word) else {
            return false;
        };
        if *seen_word & bit != 0 {
            return true;
        }
        *seen_word |= bit;
        let offset = vertex as usize * stride + byte;
        if offset >= window.len() {
            return false;
        }
        batch[count] = offset;
        count += 1;
        if count == BATCH {
            count = 0;
            return flush(&mut batch, BATCH);
        }
        true
    };
    let all = if runs {
        let mut all = true;
        for run in stored.chunks_exact(3) {
            let count = if run[0] as u32 == crate::command::primitive::RECTANGLES { 2 * run[1] as u32 } else { run[1] as u32 };
            let start = run[2] as u32;
            if !(start..start + count).all(&mut check) {
                all = false;
                break;
            }
        }
        all
    } else {
        stored.iter().all(|&index| check(index as u32))
    };
    all && (count == 0 || flush(&mut batch, count))
}

/// The variant for a draw whose every fragment has alpha 255: a normal
/// alpha blend (frame read or GXM's) becomes no blending, the same picture
/// (module comment); anything else stays.
pub fn for_opaque_source(variant: ReadVariant) -> ReadVariant {
    match variant {
        ReadVariant::Fast { way: ReadWay::Normal | ReadWay::Precut, keep_alpha, dither, green6, fogless, wide: false, stencil_test: false } => {
            ReadVariant::Fast { way: ReadWay::Off, keep_alpha, dither, green6, fogless, wide: false, stencil_test: false }
        }
        // (The specular added to the source, opaque or not: the same.)
        ReadVariant::Fast { way: ReadWay::NormalSpecular, keep_alpha, dither, green6, fogless, wide: false, stencil_test: false } => {
            ReadVariant::Fast { way: ReadWay::OffSpecular, keep_alpha, dither, green6, fogless, wide: false, stencil_test: false }
        }
        other => other,
    }
}

/// True if an alpha test with fragment-program uniform `uniform` (x, y, z:
/// a fragment passes when (alpha - x)(y - alpha) z > 0, draw.rs
/// `alpha_test_uniform`) lets alpha 255 through. A draw whose every
/// fragment has alpha 255 then passes it everywhere and can drop it: no
/// `discard` (the GPU pays for it even where it passes), the same picture
/// and depth.
pub fn alpha_test_lets_255_pass(uniform: [f32; 4]) -> bool {
    (255.0 - uniform[0]) * (uniform[1] - 255.0) * uniform[2] > 0.0
}

/// True if an alpha test with fragment-program uniform `uniform` (as
/// `alpha_test_lets_255_pass`) passes exactly the alphas from a lower bound
/// up (greater, greater or equal, equal 255; nearly every test games use):
/// then "discard where alpha < x" is the same test as the two-sided
/// (alpha - x)(y - alpha) z < 0, since y - alpha > 0 for every alpha
/// 0..255. The fast frame-read programs test that way (3 instructions
/// less, nativeres_textured_read_f.cg READ_TEST); the other tests take the
/// generic program.
pub fn alpha_test_is_one_sided(uniform: [f32; 4]) -> bool {
    uniform[2] > 0.0 && uniform[1] > 255.0
}

/// The lowest alpha `l` (0..255) such that an alpha test with uniform
/// `uniform` (as `alpha_test_lets_255_pass`) passes every alpha from `l` to
/// 255, whole or not: a draw whose fragments all have at least that alpha
/// passes it everywhere and can drop it, the same picture and depth. None
/// if 255 itself doesn't pass. The test passes strictly between x and y
/// (z > 0) or strictly outside them (z < 0); x and y lie half-way between
/// whole numbers (draw.rs `alpha_test_uniform`), the GE's integer test.
pub fn alpha_test_passes_from(uniform: [f32; 4]) -> Option<u8> {
    let (x, y, z) = (uniform[0], uniform[1], uniform[2]);
    let (low, high) = if x <= y { (x, y) } else { (y, x) };
    // The first whole number above `bound` (0 below 0), None past 255.
    let above = |bound: f32| -> Option<u8> {
        if bound < 0.0 {
            Some(0)
        } else if bound < 255.0 {
            Some(bound as u8 + 1)
        } else {
            None
        }
    };
    if z > 0.0 && low < high {
        // (low, high): all of [l, 255] when 255 < high and l > low.
        if high > 255.0 { above(low) } else { None }
    } else if z < 0.0 {
        // Outside [low, high]: below it entirely, or above it.
        if low > 255.0 { Some(0) } else { above(high) }
    } else {
        None
    }
}

/// How far below the GE's product the GPU's fragment alpha may fall
/// (`fragment_alpha_floor`): bilinear filtering between texels of at least
/// t gives at least t up to its float rounding, and the program's product
/// t x v rounds its own way. Two levels cover both by far.
pub const FRAGMENT_ALPHA_SLACK: u32 = 2;

/// A lower bound of a textured fragment's alpha when every texel the GPU
/// can sample has alpha at least `texel` and every vertex at least
/// `vertex` (both final, 8 bits): the GE's modulate ((v + 1) t) >> 8 less
/// `FRAGMENT_ALPHA_SLACK`. It is also at most each of t and v, so it bounds
/// the other texture functions too (replace: t, decal: v).
pub fn fragment_alpha_floor(texel: u8, vertex: u8) -> u8 {
    (((vertex as u32 + 1) * texel as u32) >> 8).saturating_sub(FRAGMENT_ALPHA_SLACK) as u8
}

/// The lowest vertex alpha that makes `fragment_alpha_floor(texel, v)` at
/// least `needed`, or None if not even 255 does (it grows with v).
pub fn vertex_alpha_needed(texel: u8, needed: u8) -> Option<u8> {
    if fragment_alpha_floor(texel, 0xFF) < needed {
        return None;
    }
    // Halving: the floor at `high` reaches `needed`.
    let (mut low, mut high) = (0u32, 0xFFu32);
    if fragment_alpha_floor(texel, 0) >= needed {
        return Some(0);
    }
    while high - low > 1 {
        let middle = (low + high) / 2;
        if fragment_alpha_floor(texel, middle as u8) >= needed {
            high = middle;
        } else {
            low = middle;
        }
    }
    Some(high as u8)
}

/// The lowest alpha among the first 16 entries and among all 256 of a
/// 256-colour table (RGBA, `texture::palette_rgba`): what a 4-bit and an
/// 8-bit index texture can sample (`palette_texture_lowest_alpha`).
pub fn table_lowest_alphas(table: &[u32; 256]) -> [u8; 2] {
    let lowest = |entries: &[u32]| entries.iter().map(|entry| (entry >> 24) as u8).min().unwrap_or(0xFF);
    let first = lowest(&table[..16]);
    [first, first.min(lowest(&table[16..]))]
}

/// The lowest alpha a palette texture of PSP format `format` (as
/// `palette_texture_opaque`) samples from a table with `table_lowest_alphas`
/// result `lowest`.
pub fn palette_texture_lowest_alpha(format: u8, lowest: [u8; 2]) -> u8 {
    if format == 4 { lowest[0] } else { lowest[1] }
}

/// How far past its own value a texture coordinate may be taken as
/// sampled, in texels: the GPU's rounding of interpolated coordinates
/// (inside the triangle they lie between the vertices' values) and of its
/// filter positions is far below this.
const ROW_SLACK: f32 = 1.0 / 16.0;

/// The last texel row (0..height-1) a draw with V clamped can sample when
/// its largest texture coordinate v (0..1 across the texture) is `v_max`:
/// nearest filtering takes row floor(t), bilinear rows floor(t - 0.5) and
/// the next (t = v x height), each counted `ROW_SLACK` further.
pub fn last_sampled_row(v_max: f32, height: u16, linear: bool) -> u32 {
    let t = v_max * height as f32 + ROW_SLACK;
    // floor (no_std): `as` truncates toward 0 and saturates.
    let floor = |x: f32| {
        let i = x as i32;
        if (i as f32) > x { i - 1 } else { i }
    };
    let last = if linear { floor(t - 0.5) + 1 } else { floor(t) };
    (last.max(0) as u32).min((height as u32).saturating_sub(1))
}

/// The first texel row a draw can sample when its smallest texture
/// coordinate v is `v_min`, before any wrapping (-1: the row above row 0,
/// which a repeating V takes from the bottom): nearest filtering takes row
/// floor(t), bilinear floor(t - 0.5) and the next (t = v x height), each
/// counted `ROW_SLACK` further up. A bilinear draw from v = 0 starts at -1.
pub fn first_sampled_row(v_min: f32, height: u16, linear: bool) -> i32 {
    let t = v_min * height as f32 - ROW_SLACK;
    let floor = |x: f32| {
        let i = x as i32;
        if (i as f32) > x { i - 1 } else { i }
    };
    if linear { floor(t - 0.5) } else { floor(t) }
}

/// True if a draw with these `flags`, texture height and screen-space
/// `vertices` samples only the texture's first `rows` rows (the ones
/// `texture::opaque_rows` found opaque; `ALL_ROWS_OPAQUE`: all). Only for
/// V clamped (repeating wraps to the bottom rows) and without mip levels
/// (other levels aren't counted by rows). The fragments' coordinates lie
/// between the vertices', so the largest v bounds them.
pub fn samples_only_rows(vertices: &[crate::frame::FrameVertex], flags: u32, height: u16, rows: u16) -> bool {
    if rows == crate::texture::ALL_ROWS_OPAQUE {
        return true;
    }
    if rows == 0 || vertices.is_empty() || flags & draw_flags::CLAMP_V == 0 || flags & draw_flags::MIPS != 0 {
        return false;
    }
    let mut v_max = f32::MIN;
    for vertex in vertices {
        if !vertex.v.is_finite() {
            return false;
        }
        v_max = v_max.max(vertex.v);
    }
    last_sampled_row(v_max, height, flags & draw_flags::LINEAR_FILTER != 0) < rows as u32
}

/// The colour all of a draw's CPU `vertices` share (0xAABBGGRR), if they
/// do: such a draw is shaded by the constant-colour program
/// (nativeres_textured_const_f.cg, `const_tint`) instead of the flat one,
/// the same pixels in half the instructions (God of War's full-screen bloom
/// passes). None for no vertices.
pub fn constant_color(vertices: &[crate::frame::FrameVertex]) -> Option<u32> {
    let color = vertices.first()?.color;
    vertices.iter().all(|vertex| vertex.color == color).then_some(color)
}

/// Flat draws of a few colors, each triangle of one, through the
/// constant-color program run by run (`color_runs`; debug `colorruns`,
/// default on); off: through the flat one as a whole.
pub static COLOR_RUNS: AtomicBool = AtomicBool::new(true);

/// The most runs a draw is split into.
pub const MOST_COLOR_RUNS: usize = 16;

/// The PSP pixels a run has to cover on average: 4 fragments each, ~2 ns
/// less a fragment, against a draw call and uniforms of its own.
const LEAST_RUN_PIXELS: f32 = 1024.0;

/// The runs of neighboring triangles of one color of a draw, in its order.
pub struct ColorRuns {
    /// Where each ends in the draw's list (corners), and its color (0xAABBGGRR).
    runs: [(u32, u32); MOST_COLOR_RUNS],
    count: usize,
}

impl ColorRuns {
    pub fn as_slice(&self) -> &[(u32, u32)] {
        &self.runs[..self.count]
    }
}

/// The color runs of the triangle list `indices` over a draw's CPU `vertices`,
/// if every triangle has one color and it pays (`MOST_COLOR_RUNS`,
/// `LEAST_RUN_PIXELS`; corners flat on the screen). The capture joins sprites
/// of the same state into one draw: Final Fantasy's fog layers are 128x128
/// textures over the whole screen, each sprite of a color of its own. Each
/// run is shaded as a draw of `constant_color`, the same pixels; the same
/// triangles in the same order.
pub fn color_runs(vertices: &[crate::frame::FrameVertex], indices: &[u16]) -> Option<ColorRuns> {
    if !COLOR_RUNS.load(Ordering::Relaxed) || indices.is_empty() || indices.len() % 3 != 0 {
        return None;
    }
    let mut found = ColorRuns { runs: [(0, 0); MOST_COLOR_RUNS], count: 0 };
    let mut pixels = 0.0;
    for (triangle, corners) in indices.chunks_exact(3).enumerate() {
        let [a, b, c] = [vertices.get(corners[0] as usize)?, vertices.get(corners[1] as usize)?, vertices.get(corners[2] as usize)?];
        if b.color != a.color || c.color != a.color || a.w != 1.0 || b.w != 1.0 || c.w != 1.0 {
            return None;
        }
        let end = 3 * (triangle as u32 + 1);
        match found.runs[..found.count].last_mut() {
            Some(run) if run.1 == a.color => run.0 = end,
            _ => {
                *found.runs.get_mut(found.count)? = (end, a.color);
                found.count += 1;
            }
        }
        // Half its box on the screen.
        let width = a.x.max(b.x).max(c.x).min(480.0) - a.x.min(b.x).min(c.x).max(0.0);
        let height = a.y.max(b.y).max(c.y).min(272.0) - a.y.min(b.y).min(c.y).max(0.0);
        pixels += width.max(0.0) * height.max(0.0) * 0.5;
    }
    (pixels >= LEAST_RUN_PIXELS * found.count as f32).then_some(found)
}

/// The constant-colour program's uTint for vertex colour `color`
/// (0xAABBGGRR) and the draw's colour scale (1, or 2 with colour doubling:
/// RGB only): (p + 1) x scale / 256 per channel, what the flat program
/// multiplies the texel's whole value with ((p + 1) t >> 8 as the GE's
/// modulate, nativeres_textured_flat_f.cg). Exact in f32: p + 1 <= 256 and
/// the scale a power of two.
pub fn const_tint(color: u32, scale: f32) -> [f32; 4] {
    let mut tint = [0.0f32; 4];
    for (channel, value) in tint.iter_mut().enumerate() {
        let plus_one = (((color >> (8 * channel)) & 0xFF) + 1) as f32;
        *value = plus_one * if channel < 3 { scale } else { 1.0 } * (1.0 / 256.0);
    }
    tint
}

/// The vertex numbers a raw draw (`draw_flags::RAW_VERTICES`) uses, as
/// `first..end` counted from its window (`Draw::first_vertex`): from its
/// index runs or its triangle list. None without any.
pub fn raw_vertex_span(frame: &Frame, draw: &Draw) -> Option<(u32, u32)> {
    stored_span(frame.stored_indices(draw)?, draw.flags & draw_flags::INDEX_RUNS != 0)
}

/// `raw_vertex_span` of a draw's stored words (`runs`: index runs).
pub fn stored_span(stored: &[u16], runs: bool) -> Option<(u32, u32)> {
    let (mut first, mut end) = (u32::MAX, 0u32);
    if runs {
        for run in stored.chunks_exact(3) {
            // [primitive type, count, first vertex]; sprites: two per count.
            let vertices = if run[0] as u32 == crate::command::primitive::RECTANGLES { 2 * run[1] as u32 } else { run[1] as u32 };
            first = first.min(run[2] as u32);
            end = end.max(run[2] as u32 + vertices);
        }
    } else {
        for &index in stored {
            first = first.min(index as u32);
            end = end.max(index as u32 + 1);
        }
    }
    (first < end).then_some((first, end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::ge_blend_term;
    use crate::raw_vertex::replace;

    #[test]
    fn a_normal_blend_of_an_opaque_source_is_the_source() {
        for source in 0..=255 {
            for target in 0..=255 {
                assert_eq!(ge_blend_term(source, 255) + ge_blend_term(target, 0), source, "source {source}, target {target}");
            }
        }
    }

    /// A sprite's two triangles, `left..right` x 0..272.
    fn sprite(left: f32, right: f32, color: u32) -> [crate::frame::FrameVertex; 6] {
        [(left, 0.0), (right, 0.0), (right, 272.0), (left, 0.0), (right, 272.0), (left, 272.0)]
            .map(|(x, y)| crate::frame::FrameVertex { x, y, w: 1.0, ..vertex(color) })
    }

    #[test]
    fn joined_sprites_of_one_color_each_are_split_into_runs() {
        // Final Fantasy's fog: two layers' colors in turn, some sprites off the screen.
        let colors = [0x1DFF_DCFF, 0x7EFF_DCFF, 0x7EFF_DCFF, 0x1DFF_DCFF];
        let edges = [(-100.0, 300.0), (0.0, 480.0), (300.0, 700.0), (500.0, 900.0)];
        let vertices: Vec<_> = colors.iter().zip(edges).flat_map(|(&color, (left, right))| sprite(left, right, color)).collect();
        let indices: Vec<u16> = (0..24).collect();
        let runs = color_runs(&vertices, &indices).expect("runs");
        assert_eq!(runs.as_slice(), [(6, colors[0]), (18, colors[1]), (24, colors[3])]);
        // Every triangle once, in order, in a run of its corners' color.
        let mut first = 0;
        for &(end, color) in runs.as_slice() {
            assert!(end > first && (first..end).all(|corner| vertices[indices[corner as usize] as usize].color == color));
            first = end;
        }
        assert_eq!(first as usize, indices.len());
    }

    #[test]
    fn draws_the_constant_color_program_cannot_take_or_that_do_not_pay_stay_whole() {
        let list: Vec<u16> = (0..6).collect();
        let whole = sprite(0.0, 480.0, 0x80FF_FFFF);
        assert!(color_runs(&whole, &list).is_some());
        // A gradient, a corner with depth, an index outside, no whole triangles.
        let mut gradient = whole;
        gradient[4].color = 0x81FF_FFFF;
        assert!(color_runs(&gradient, &list).is_none());
        let mut deep = whole;
        deep[2].w = 2.0;
        assert!(color_runs(&deep, &list).is_none());
        assert!(color_runs(&whole[..5], &list).is_none());
        assert!(color_runs(&whole, &list[..4]).is_none());
        assert!(color_runs(&whole, &[]).is_none());
        // Text: many small glyphs; and too many runs of any size.
        let glyphs: Vec<_> = (0..4).flat_map(|i| sprite(i as f32, i as f32 + 1.0, i)).collect();
        assert!(color_runs(&glyphs, &(0..24).collect::<Vec<u16>>()).is_none());
        let many: Vec<_> = (0..=MOST_COLOR_RUNS as u32).flat_map(|color| sprite(0.0, 480.0, color)).collect();
        let all: Vec<u16> = (0..many.len() as u16).collect();
        assert!(color_runs(&many, &all).is_none());
        assert_eq!(color_runs(&many, &all[6..]).expect("as many as fit").as_slice().len(), MOST_COLOR_RUNS);
    }

    fn vertex(color: u32) -> crate::frame::FrameVertex {
        crate::frame::FrameVertex { color, ..Default::default() }
    }

    #[test]
    fn a_draw_has_a_constant_colour_only_if_every_vertex_has_it() {
        assert_eq!(constant_color(&[]), None);
        assert_eq!(constant_color(&[vertex(0xFF33_4C65)]), Some(0xFF33_4C65));
        assert_eq!(constant_color(&[vertex(0xFFFF_FFFF); 6]), Some(0xFFFF_FFFF));
        let mut vertices = [vertex(0xFFFF_FFFF); 6];
        vertices[5].color = 0xFEFF_FFFF;
        assert_eq!(constant_color(&vertices), None);
    }

    /// The constant-colour program's product t x uTint - 127.5 / 256, taken to
    /// bytes as its floor saturated at 255 (the program's conversion), is the
    /// GE's modulate (p + 1) t >> 8 (x 2 with colour doubling, clamped) that
    /// the flat program works out from the vertex colour, for every texel
    /// value, colour byte and scale; every step is exact in f32.
    #[test]
    fn the_constant_tint_gives_the_flat_programs_bytes() {
        for scale in [1u32, 2] {
            for p in 0..=255u32 {
                let tint = const_tint(p | p << 8 | p << 16 | p << 24, scale as f32);
                for t in 0..=255u32 {
                    // RGB (scaled) and alpha (never scaled).
                    for (channel, factor) in [(0, scale), (3, 1)] {
                        let product = t as f32 * tint[channel];
                        assert_eq!(product as f64, (t * (p + 1) * factor) as f64 / 256.0, "exact product: t {t} p {p}");
                        let shifted = product - 127.5 / 256.0;
                        // The conversion to bytes rounds to nearest: + 0.5, floor, saturate.
                        let byte = ((shifted + 0.5) as u32).min(255);
                        let ge = ((t * (p + 1)) >> 8) * factor;
                        let ge = if factor == 2 { (t * (p + 1) * 2 >> 8).min(255) } else { ge };
                        assert_eq!(byte, ge, "t {t} p {p} scale {factor}");
                    }
                }
            }
        }
    }

    #[test]
    fn only_normal_blends_become_unblended() {
        let fast = |way, keep_alpha, dither| ReadVariant::Fast { way, keep_alpha, dither, green6: false, fogless: false, wide: false, stencil_test: false };
        for keep_alpha in [false, true] {
            for dither in [false, true] {
                for way in [ReadWay::Normal, ReadWay::Precut] {
                    assert_eq!(for_opaque_source(fast(way, keep_alpha, dither)), fast(ReadWay::Off, keep_alpha, dither));
                }
                for way in [ReadWay::Add, ReadWay::Off, ReadWay::Invisible] {
                    assert_eq!(for_opaque_source(fast(way, keep_alpha, dither)), fast(way, keep_alpha, dither));
                }
            }
        }
        assert_eq!(for_opaque_source(ReadVariant::Generic), ReadVariant::Generic);
    }

    #[test]
    fn alpha_tests_that_let_255_pass() {
        // As draw.rs `alpha_test_uniform(lo, hi, outside)` builds them.
        let uniform = |lo: f32, hi: f32, outside: bool| [lo - 0.5, hi + 0.5, if outside { -1.0 } else { 1.0 }, 0.0];
        for reference in 0..=255 {
            let r = reference as f32;
            assert!(alpha_test_lets_255_pass(uniform(r, 255.0, false)), "greater or equal {reference}");
            assert_eq!(alpha_test_lets_255_pass(uniform(r + 1.0, 255.0, false)), reference < 255, "greater {reference}");
            assert_eq!(alpha_test_lets_255_pass(uniform(r, r, false)), reference == 255, "equal {reference}");
            assert_eq!(alpha_test_lets_255_pass(uniform(r, r, true)), reference != 255, "not equal {reference}");
            assert_eq!(alpha_test_lets_255_pass(uniform(0.0, r, false)), reference == 255, "less or equal {reference}");
            assert!(!alpha_test_lets_255_pass(uniform(0.0, r - 1.0, false)), "less {reference}");
        }
        assert!(!alpha_test_lets_255_pass(uniform(1.0, 0.0, false)), "never");
    }

    #[test]
    fn alpha_tests_pass_everything_from_their_threshold() {
        // As draw.rs `alpha_test_uniform(lo, hi, outside)` builds them.
        let uniform = |lo: f32, hi: f32, outside: bool| [lo - 0.5, hi + 0.5, if outside { -1.0 } else { 1.0 }, 0.0];
        let passes = |u: [f32; 4], a: f32| (a - u[0]) * (u[1] - a) * u[2] > 0.0;
        let mut checked = 0;
        for outside in [false, true] {
            for lo in -1..=257 {
                for hi in -1..=257 {
                    let u = uniform(lo as f32, hi as f32, outside);
                    let from = alpha_test_passes_from(u);
                    match from {
                        Some(l) => {
                            // Every alpha from l, whole or between (filtered fragments).
                            for quarter in (4 * l as u32)..=(4 * 255) {
                                let a = quarter as f32 / 4.0;
                                assert!(passes(u, a), "lo {lo} hi {hi} outside {outside}: from {l}, {a} fails");
                            }
                            // The lowest such whole number: from l - 1 on, some
                            // alpha (whole or between) fails.
                            if l > 0 {
                                let below = (0..4).map(|q| (l - 1) as f32 + q as f32 / 4.0);
                                assert!(below.clone().any(|a| !passes(u, a)), "lo {lo} hi {hi} outside {outside}: all from {} pass", l - 1);
                            }
                            checked += 1;
                        }
                        None => assert!(!passes(u, 255.0), "lo {lo} hi {hi} outside {outside}: 255 passes"),
                    }
                }
            }
        }
        assert!(checked > 30_000);
        // Kenka Bancho's walls: GREATER 1 passes from 2.
        assert_eq!(alpha_test_passes_from(uniform(2.0, 255.0, false)), Some(2));
        assert_eq!(alpha_test_passes_from(uniform(1.0, 0.0, false)), None, "never");
        assert_eq!(alpha_test_passes_from([0.0, 300.0, 0.0, 0.0]), None, "z 0: never");
    }

    #[test]
    fn the_fragment_alpha_floor_bounds_every_texture_function() {
        for texel in 0..=255u8 {
            for vertex in 0..=255u8 {
                let floor = fragment_alpha_floor(texel, vertex);
                let modulate = ((vertex as u32 + 1) * texel as u32) >> 8;
                assert!(floor as u32 + FRAGMENT_ALPHA_SLACK <= modulate.max(FRAGMENT_ALPHA_SLACK), "t {texel} v {vertex}");
                assert!(floor <= texel && floor <= vertex, "t {texel} v {vertex}: replace and decal");
            }
            for needed in 0..=255u8 {
                let brute = (0..=255u8).find(|&v| fragment_alpha_floor(texel, v) >= needed);
                assert_eq!(vertex_alpha_needed(texel, needed), brute, "t {texel} needed {needed}");
            }
        }
        // The train: texels of 254, the test from 2: vertices of 4 or more.
        assert_eq!(vertex_alpha_needed(254, 2), Some(4));
        assert_eq!(fragment_alpha_floor(254, 255), 252);
    }

    #[test]
    fn the_lowest_alpha_of_a_table() {
        let mut table = [0xFF00_0000u32; 256];
        assert_eq!(table_lowest_alphas(&table), [255, 255]);
        table[200] = 0xFE12_3456;
        assert_eq!(table_lowest_alphas(&table), [255, 254]);
        assert_eq!(palette_texture_lowest_alpha(4, table_lowest_alphas(&table)), 255);
        assert_eq!(palette_texture_lowest_alpha(5, table_lowest_alphas(&table)), 254);
        table[3] = 0x1000_0000;
        assert_eq!(table_lowest_alphas(&table), [16, 16]);
    }

    #[test]
    fn rules_reach_a_target_from_a_threshold() {
        for colors in rule_sets() {
            for target in [0u8, 1, 2, 4, 128, 252, 254, 255] {
                let least = colors.least_alpha_reaching(target);
                for alpha in 0..=255u8 {
                    assert_eq!(colors.alpha_reaches(Some(alpha), target), least.is_some_and(|least| alpha >= least), "rules {:?} target {target} alpha {alpha}", colors.rules);
                }
            }
            assert_eq!(colors.least_alpha_reaching(255), colors.least_opaque_alpha());
        }
    }

    #[test]
    fn one_sided_alpha_tests_are_the_lower_bound_alone() {
        // As draw.rs `alpha_test_uniform(lo, hi, outside)` and
        // `alpha_test_bounds` (not equal 0 as greater or equal 1) build them.
        let uniform = |lo: f32, hi: f32, outside: bool| [lo - 0.5, hi + 0.5, if outside { -1.0 } else { 1.0 }, 0.0];
        let two_sided = |u: [f32; 4], a: f32| (a - u[0]) * (u[1] - a) * u[2] >= 0.0;
        let one_sided = |u: [f32; 4], a: f32| a >= u[0];
        for reference in 0..=255 {
            let r = reference as f32;
            let tests = [
                (uniform(r, 255.0, false), true),        // greater or equal
                (uniform(r + 1.0, 255.0, false), true),  // greater
                (uniform(r, r, false), reference == 255), // equal (255: from 255 up)
                (uniform(r, r, true), false),            // not equal
                (uniform(0.0, r, false), reference == 255), // less or equal (255: all)
                (uniform(0.0, r - 1.0, false), false),   // less
            ];
            for (i, (u, expected)) in tests.into_iter().enumerate() {
                assert_eq!(alpha_test_is_one_sided(u), expected, "test {i} reference {reference}");
                if expected {
                    for alpha in 0..=255 {
                        let a = alpha as f32;
                        assert_eq!(one_sided(u, a), two_sided(u, a), "test {i} reference {reference} alpha {alpha}");
                    }
                }
            }
        }
        // Never (draw.rs `alpha_test_bounds`: 1..0): the generic program.
        assert!(!alpha_test_is_one_sided(uniform(1.0, 0.0, false)), "never");
    }

    #[test]
    fn opaque_tables_by_part() {
        let mut table = [0xFF00_0000u32; 256];
        assert_eq!(opaque_table_entries(&table), FIRST_16_OPAQUE | ALL_256_OPAQUE | FIRST_16_CUTOUT | ALL_256_CUTOUT);
        table[200] = 0x7F12_3456;
        assert_eq!(opaque_table_entries(&table), FIRST_16_OPAQUE | FIRST_16_CUTOUT);
        assert!(palette_texture_opaque(4, FIRST_16_OPAQUE));
        assert!(!palette_texture_opaque(5, FIRST_16_OPAQUE));
        table[3] = 0xFE00_0000;
        assert_eq!(opaque_table_entries(&table), 0);
        assert!(!palette_texture_opaque(4, 0));
    }

    #[test]
    fn cutout_tables_by_part() {
        let mut table = [0xFF00_0000u32; 256];
        table[0] = 0x0012_3456;
        let entries = opaque_table_entries(&table);
        assert_eq!(entries, FIRST_16_CUTOUT | ALL_256_CUTOUT);
        assert!(palette_texture_cutout(4, entries) && palette_texture_cutout(5, entries));
        assert!(!palette_texture_opaque(4, entries) && !palette_texture_opaque(5, entries));
        for alpha in [1u32, 127, 254] {
            table[200] = alpha << 24;
            let entries = opaque_table_entries(&table);
            assert_eq!(entries, FIRST_16_CUTOUT, "alpha {alpha}");
            assert!(palette_texture_cutout(4, entries) && !palette_texture_cutout(5, entries));
            table[15] = alpha << 24;
            assert_eq!(opaque_table_entries(&table), 0, "alpha {alpha}");
            table[15] = 0xFF00_0000;
        }
        table[200] = 0;
        assert_eq!(opaque_table_entries(&table), FIRST_16_CUTOUT | ALL_256_CUTOUT);
    }

    #[test]
    fn cutout_sprites_need_no_frame_read() {
        // The fragment's alpha is the texel's under a vertex alpha of 255.
        for texel in 0..=255u32 {
            assert_eq!(((255 + 1) * texel) >> 8, texel);
        }
        // The GE's blends of alpha 255 and 0, for every color and target, as
        // GXM's factors 1 and 0 give them.
        for color in 0..=255u32 {
            assert_eq!((ge_blend_term(color, 255), ge_blend_term(color, 0)), (color, 0));
        }
        let draw = |flags: u32| Draw { flags, ..Default::default() };
        assert!(cutout_draw(&draw(draw_flags::TEXTURED | draw_flags::CLAMP_U | draw_flags::DOUBLE_COLOR)));
        assert!(!cutout_draw(&draw(0)));
        for not in [draw_flags::LINEAR_FILTER, draw_flags::MIPS, draw_flags::FOG, draw_flags::RAW_VERTICES, draw_flags::CACHED_VERTICES] {
            assert!(!cutout_draw(&draw(draw_flags::TEXTURED | not)), "{not:x}");
        }
        assert!(!cutout_draw(&Draw { transform: 1, ..draw(draw_flags::TEXTURED) }));
    }

    #[test]
    fn only_the_entries_texels_use_count() {
        let mut table = [0xFF00_0000u32; 256];
        table[200] = 0x7F12_3456;
        table[9] = 0;
        let clear = vec![7u8; 1000];
        assert!(texels_use_only_opaque_entries(5, &clear, &table));
        for at in [0, 255, 256, 999] {
            let mut data = clear.clone();
            data[at] = 200;
            assert!(!texels_use_only_opaque_entries(5, &data, &table), "byte {at}");
            // 4-bit: entries 8 and 12; then 9 in either half of the byte.
            assert!(texels_use_only_opaque_entries(4, &data, &table));
            data[at] = 0x97;
            assert!(!texels_use_only_opaque_entries(4, &data, &table), "high half of byte {at}");
            data[at] = 0x79;
            assert!(!texels_use_only_opaque_entries(4, &data, &table), "low half of byte {at}");
        }
        assert!(!texels_use_only_opaque_entries(5, &[], &table));
        assert!(!texels_use_only_opaque_entries(3, &clear, &table), "direct colour");
        assert!(!texels_use_only_opaque_entries(5, &vec![7; USED_ENTRIES_MOST_BYTES + 1], &table));
    }

    /// VERTEX_TYPE: 16-bit texture coordinates and positions with colour
    /// format `color` (4..7), as MHF's ground (0x11a = 4444).
    fn format(color: u32) -> VertexFormat {
        VertexFormat(2 | color << 2 | 2 << 7)
    }

    /// Vertices of `format` with colours `colors` (the field's raw bits).
    fn vertices(format: VertexFormat, colors: &[u32]) -> Vec<u8> {
        let layout = format.layout();
        let mut bytes = vec![0u8; layout.size as usize * colors.len()];
        for (vertex, &color) in bytes.chunks_exact_mut(layout.size as usize).zip(colors) {
            let at = layout.color_offset.unwrap() as usize;
            let size = if format.color_format_bits() == 7 { 4 } else { 2 };
            vertex[at..at + size].copy_from_slice(&color.to_le_bytes()[..size]);
        }
        bytes
    }

    #[test]
    fn the_lowest_vertex_alpha_per_colour_format() {
        assert_eq!(format(6).0, 0x11a);
        let f4444 = format(6);
        assert_eq!(lowest_vertex_alpha(f4444, &vertices(f4444, &[0xF123, 0xFFFF])), Some(255));
        assert_eq!(lowest_vertex_alpha(f4444, &vertices(f4444, &[0xF123, 0xEFFF])), Some(238));
        let f5551 = format(5);
        assert_eq!(lowest_vertex_alpha(f5551, &vertices(f5551, &[0x8000, 0xFFFF])), Some(255));
        assert_eq!(lowest_vertex_alpha(f5551, &vertices(f5551, &[0x8000, 0x7FFF])), Some(0));
        let f8888 = format(7);
        assert_eq!(lowest_vertex_alpha(f8888, &vertices(f8888, &[0xFF00_0000, 0xFE00_0000])), Some(254));
        let f565 = format(4);
        assert_eq!(lowest_vertex_alpha(f565, &vertices(f565, &[0x0000])), Some(255));
        // No colour field: the material decides.
        assert_eq!(lowest_vertex_alpha(VertexFormat(2 | 2 << 7), &[0u8; 64]), None);
        // A part vertex at the end is left out.
        let mut bytes = vertices(f4444, &[0xFFFF]);
        bytes.extend_from_slice(&[0u8; 3]);
        assert_eq!(lowest_vertex_alpha(f4444, &bytes), Some(255));
    }

    #[test]
    fn the_colour_rules_keep_the_lowest_alpha_deciding() {
        let plain = RawColors { material: [255.0, 255.0, 255.0, 255.0], ..RawColors::default() };
        assert!(plain.alpha_always_255(Some(255)));
        assert!(!plain.alpha_always_255(Some(254)));
        // Without a vertex colour: the material's alpha.
        assert!(plain.alpha_always_255(None));
        assert!(!RawColors { material: [255.0, 255.0, 255.0, 200.0], ..plain }.alpha_always_255(None));
        // Made opaque, doubled (128 -> 255), replaced with white.
        assert!(RawColors { rules: [0.0, 1.0, 0.0, 0.0], ..plain }.alpha_always_255(Some(0)));
        let doubled = RawColors { rules: [0.0, 0.0, 0.0, 1.0], ..plain };
        assert!(doubled.alpha_always_255(Some(128)));
        assert!(!doubled.alpha_always_255(Some(127)));
        assert!(RawColors { rules: [0.0, 0.0, replace::ALL, 0.0], ..plain }.alpha_always_255(Some(0)));
        assert!(!RawColors { rules: [0.0, 0.0, replace::RGB, 0.0], ..plain }.alpha_always_255(Some(0)));
        // Ambient lighting of the vertex colour: alpha 255 x ambient 255 is 255.
        let ambient = RawColors { ambient: [255.0; 4], rules: [lighting::VERTEX_MATERIAL, 0.0, 0.0, 0.0], ..plain };
        assert!(ambient.alpha_always_255(Some(255)));
        assert!(!RawColors { ambient: [255.0, 255.0, 255.0, 254.0], ..ambient }.alpha_always_255(Some(255)));
        // The GPU's lights: only when made opaque.
        let lit = RawColors { rules: [lighting::LIGHTS, 0.0, 0.0, 0.0], ..plain };
        assert!(!lit.alpha_always_255(Some(255)));
        assert!(RawColors { rules: [lighting::LIGHTS, 1.0, 0.0, 0.0], ..plain }.alpha_always_255(Some(255)));
    }

    /// Light sets of every kind the alpha depends on: ambient alpha,
    /// material ambient alpha or the vertex's, made opaque or not, with
    /// lights that add colour (diffuse, specular, a point light's ambient).
    fn light_sets() -> Vec<GpuLights> {
        let mut sets = Vec::new();
        for ambient in [255u32, 254, 200, 128, 1, 0] {
            for material in [255u32, 254, 128, 0] {
                for from_vertex in [0.0, 1.0] {
                    for opaque in [0.0, 1.0] {
                        for point in [0.0, 1.0] {
                            let mut lights = GpuLights::default();
                            lights.ambient = [0.3, 0.3, 0.3, ambient as f32 / 255.0];
                            lights.material_ambient = [1.0, 1.0, 1.0, material as f32 / 255.0];
                            lights.material_diffuse = [1.0, 1.0, 1.0, opaque];
                            lights.material_specular = [1.0, 1.0, 1.0, 1.0];
                            lights.emissive = [0.2, 0.2, 0.2, 4.0];
                            lights.from_vertex = [from_vertex; 4];
                            lights.to_light[0] = [0.0, 0.0, 1.0, point];
                            lights.half[0] = if point > 0.5 { [1.0, 0.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0, 0.0] };
                            lights.diffuse[0] = [1.0, 1.0, 1.0, 0.0];
                            lights.specular[0] = [1.0, 1.0, 1.0, 1.0 - point];
                            lights.light_ambient[0] = [0.5, 0.5, 0.5, 0.0];
                            sets.push(lights);
                        }
                    }
                }
            }
        }
        sets
    }

    #[test]
    fn the_lights_alpha_is_the_ambient_product_alone() {
        let rows = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        for lights in light_sets() {
            for vertex_alpha in [255u32, 254, 128, 0] {
                let vertex = vertex_alpha << 24 | 0x00C0_8040;
                // What the vertex programs give (the GE's integer lighting
                // and the float one), facing the light and away from it.
                let lit = [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.6, 0.0, 0.8]].iter().flat_map(|&normal| {
                    [
                        lights.ge_color_part(vertex, normal, &rows, [0.0, 0.0, -2.0], crate::lighting::LitPart::Primary),
                        lights.float_color_part(vertex, normal, &rows, [0.0, 0.0, -2.0], crate::lighting::LitPart::Primary),
                    ]
                });
                let lowest = lit.map(|color| color >> 24).min().unwrap();
                for target in 0..=255u8 {
                    let reaches = lit_alpha_reaches(&lights, Some(vertex_alpha as u8), target);
                    // Never a yes the programs' alpha falls short of.
                    assert!(!reaches || lowest >= target as u32, "{lights:?} vertex {vertex:08x} target {target}: lit alpha {lowest}");
                    if target == 255 {
                        assert_eq!(reaches, lowest == 255, "{lights:?} vertex {vertex:08x}");
                    }
                }
            }
        }
    }

    #[test]
    fn lit_draws_reach_by_their_lights() {
        let plain = RawColors { material: [255.0, 255.0, 255.0, 255.0], ..RawColors::default() };
        let lit = RawColors { rules: [lighting::LIGHTS, 0.0, 0.0, 0.0], ..plain };
        let mut lights = GpuLights { ambient: [0.2, 0.2, 0.2, 1.0], material_ambient: [1.0; 4], ..GpuLights::default() };
        assert!(lit.alpha_reaches_lit(Some(&lights), Some(0), 255));
        assert!(!lit.alpha_reaches_lit(None, Some(255), 255));
        assert_eq!(lit.least_alpha_reaching_lit(Some(&lights), 255), Some(0));
        // The ambient from the vertex (MATERIAL_UPDATE): its alpha decides.
        lights.from_vertex = [1.0, 0.0, 0.0, 0.0];
        assert_eq!(lit.least_alpha_reaching_lit(Some(&lights), 255), Some(255));
        assert!(!lit.alpha_reaches_lit(Some(&lights), None, 255));
        lights.ambient[3] = 254.0 / 255.0;
        assert_eq!(lit.least_alpha_reaching_lit(Some(&lights), 255), None);
        // Other rules: their lights aren't asked.
        let ambient = RawColors { rules: [lighting::VERTEX_MATERIAL, 0.0, 0.0, 0.0], ..plain };
        assert_eq!(ambient.alpha_reaches_lit(Some(&lights), Some(255), 255), ambient.alpha_reaches(Some(255), 255));
        // Switched off: as before.
        LIT_OPAQUE.store(false, Ordering::Relaxed);
        let off = lit.alpha_reaches_lit(Some(&GpuLights { ambient: [0.0, 0.0, 0.0, 1.0], material_ambient: [1.0; 4], ..GpuLights::default() }), Some(255), 255);
        LIT_OPAQUE.store(true, Ordering::Relaxed);
        assert!(!off);
    }

    #[test]
    fn a_raw_draw_spans_its_runs_and_its_listed_vertices() {
        let mut frame = crate::frame::new_boxed_frame();
        let listed = [7u16, 3, 9, 3, 4, 5];
        let runs = [crate::command::primitive::TRIANGLE_STRIP as u16, 10, 20, crate::command::primitive::RECTANGLES as u16, 2, 4];
        frame.indices[..6].copy_from_slice(&listed);
        frame.indices[6..12].copy_from_slice(&runs);
        frame.index_count = 12;
        let draw = Draw { first_index: 0, index_count: 6, flags: draw_flags::RAW_VERTICES, ..Draw::default() };
        assert_eq!(raw_vertex_span(&frame, &draw), Some((3, 10)));
        let run_draw = Draw { first_index: 6, index_count: 6, flags: draw_flags::RAW_VERTICES | draw_flags::INDEX_RUNS, ..draw };
        // The strip: 20..30; the sprites: 4..8.
        assert_eq!(raw_vertex_span(&frame, &run_draw), Some((4, 30)));
        assert_eq!(raw_vertex_span(&frame, &Draw { index_count: 0, ..draw }), None);
    }

    /// A format without vertex alpha (no colour, 565): the rules alone answer
    /// as the scan of its vertices does (vita draw.rs `memos::NO_ALPHA`).
    #[test]
    fn formats_without_alpha_need_no_vertex() {
        let bytes = [0u8; 64];
        for colors in rule_sets() {
            for target in [1, 128, 255] {
                let five65 = VertexFormat(0x112);
                let scanned = colors.least_alpha_reaching_lit(None, target).is_some_and(|least| {
                    used_alphas_reach(five65, &bytes, &[0, 1, 2], false, (0, 3), least, &mut [0])
                });
                assert_eq!(colors.alpha_reaches_lit(None, Some(0xFF), target), scanned, "{colors:?} {target}");
                assert_eq!(lowest_vertex_alpha(five65, &bytes), Some(0xFF));
                assert_eq!(lowest_vertex_alpha(VertexFormat(0x142), &bytes), None);
            }
        }
    }

    /// Colour rules of every kind `alpha_always_255` knows.
    fn rule_sets() -> Vec<RawColors> {
        let plain = RawColors { material: [255.0, 255.0, 255.0, 255.0], ..RawColors::default() };
        let mut sets = Vec::new();
        for lit in [lighting::NONE, lighting::VERTEX_MATERIAL, lighting::MATERIAL, lighting::LIGHTS] {
            for opaque in [0.0, 1.0] {
                for replacing in [replace::NONE, replace::RGB, replace::ALL] {
                    for doubled in [0.0, 1.0] {
                        for (ambient, emissive) in [(255.0, 0.0), (254.0, 0.0), (128.0, 0.0), (100.0, 60.0), (0.0, 255.0), (0.0, 0.0)] {
                            for material in [255.0, 254.0, 200.0] {
                                sets.push(RawColors {
                                    material: [255.0, 255.0, 255.0, material],
                                    ambient: [255.0, 255.0, 255.0, ambient],
                                    emissive: [0.0, 0.0, 0.0, emissive],
                                    rules: [lit, opaque, replacing, doubled],
                                    ..plain
                                });
                            }
                        }
                    }
                }
            }
        }
        sets
    }

    #[test]
    fn the_least_opaque_alpha_is_the_threshold_of_the_rules() {
        for colors in rule_sets() {
            let least = colors.least_opaque_alpha();
            for alpha in 0..=255u8 {
                assert_eq!(
                    colors.alpha_always_255(Some(alpha)),
                    least.is_some_and(|least| alpha >= least),
                    "rules {:?} ambient {:?} emissive {:?} material {:?}, alpha {alpha}, least {least:?}",
                    colors.rules,
                    colors.ambient,
                    colors.emissive,
                    colors.material
                );
            }
        }
        let plain = RawColors { material: [255.0, 255.0, 255.0, 255.0], ..RawColors::default() };
        assert_eq!(plain.least_opaque_alpha(), Some(255));
        assert_eq!(RawColors { rules: [0.0, 0.0, 0.0, 1.0], ..plain }.least_opaque_alpha(), Some(128));
        assert_eq!(RawColors { rules: [0.0, 1.0, 0.0, 0.0], ..plain }.least_opaque_alpha(), Some(0));
        assert_eq!(RawColors { rules: [lighting::LIGHTS, 0.0, 0.0, 0.0], ..plain }.least_opaque_alpha(), None);
    }

    /// The reference for `used_alphas_reach`: the used vertices (runs or
    /// indices) gathered, and the old whole-slice `lowest_vertex_alpha`.
    fn reach_by_gathering(format: VertexFormat, window: &[u8], stored: &[u16], runs: bool, least: u8) -> bool {
        let stride = format.layout().size as usize;
        let mut used: Vec<u32> = if runs {
            stored
                .chunks_exact(3)
                .flat_map(|run| {
                    let count = if run[0] as u32 == crate::command::primitive::RECTANGLES { 2 * run[1] as u32 } else { run[1] as u32 };
                    run[2] as u32..run[2] as u32 + count
                })
                .collect()
        } else {
            stored.iter().map(|&index| index as u32).collect()
        };
        used.sort_unstable();
        used.dedup();
        let mut gathered = Vec::new();
        for vertex in used {
            gathered.extend_from_slice(&window[vertex as usize * stride..][..stride]);
        }
        lowest_vertex_alpha(format, &gathered).map_or(true, |lowest| lowest >= least)
    }

    #[test]
    fn only_the_used_vertices_decide() {
        use crate::command::primitive::{RECTANGLES, TRIANGLE_STRIP};
        // A model buffer of 200 vertices: a draw that names a few of them
        // is opaque even where vertices between them are not.
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        for bits in [5, 6, 7] {
            let format = format(bits);
            for round in 0..200 {
                // Mostly opaque vertices, some not (more of them in later rounds).
                let colors: Vec<u32> = (0..200)
                    .map(|_| {
                        let random = next();
                        let opaque = random % 100 >= round / 4;
                        match bits {
                            5 => (if opaque { 0x8000 } else { 0 }) | (random & 0x7FFF),
                            6 => (if opaque { 0xF000 } else { (random >> 4) % 15 << 12 }) | (random & 0x0FFF),
                            _ => (if opaque { 0xFF00_0000 } else { (random % 255) << 24 }) | (random & 0xFF_FFFF),
                        }
                    })
                    .collect();
                let window = vertices(format, &colors);
                let least = [0xFF, 0x80, 0x11, 0][round as usize % 4];
                let listed: Vec<u16> = (0..1 + next() % 40).map(|_| (next() % 200) as u16).collect();
                let runs = [TRIANGLE_STRIP as u16, (1 + next() % 20) as u16, (next() % 150) as u16, RECTANGLES as u16, (1 + next() % 5) as u16, (next() % 150) as u16];
                for (stored, are_runs) in [(&listed[..], false), (&runs[..], true)] {
                    let expected = reach_by_gathering(format, &window, stored, are_runs, least);
                    let mut seen = [0u32; 7];
                    assert_eq!(
                        used_alphas_reach(format, &window, stored, are_runs, (0, 200), least, &mut seen),
                        expected,
                        "bits {bits} round {round} least {least} runs {are_runs}"
                    );
                    let mut seen = [0u32; 7];
                    assert_eq!(used_alphas_reach_batched::<4>(format, &window, stored, are_runs, (0, 200), least, &mut seen), expected);
                    let mut seen = [0u32; 7];
                    assert_eq!(used_alphas_reach_batched::<8>(format, &window, stored, are_runs, (0, 200), least, &mut seen), expected);
                    // A span that starts later (the bits count from it).
                    let first = stored.iter().copied().min().unwrap_or(0) as u32;
                    if !are_runs {
                        let mut seen = [0u32; 7];
                        assert_eq!(used_alphas_reach(format, &window, stored, false, (first, 200), least, &mut seen), expected);
                    }
                }
            }
        }
        // Where every vertex of the span is used: the old whole-span answer.
        let f4444 = format(6);
        let window = vertices(f4444, &[0xF000, 0xF000, 0xE000, 0xF000]);
        let all = [0u16, 1, 2, 3];
        assert_eq!(lowest_vertex_alpha(f4444, &window), Some(0xEE));
        assert!(!used_alphas_reach(f4444, &window, &all, false, (0, 4), 0xFF, &mut [0]));
        assert!(used_alphas_reach(f4444, &window, &all, false, (0, 4), 0xEE, &mut [0]));
        // Vertex 2 left out: opaque.
        assert!(used_alphas_reach(f4444, &window, &[0, 1, 3, 3, 1], false, (0, 4), 0xFF, &mut [0]));
        // 565: no alpha (255); least 0: anything.
        assert!(used_alphas_reach(format(4), &[], &all, false, (0, 4), 0xFF, &mut [0]));
        assert!(used_alphas_reach(f4444, &[], &all, false, (0, 4), 0, &mut [0]));
        // Outside the window, the span or the bits: false.
        assert!(!used_alphas_reach(f4444, &window[..window.len() - f4444.layout().size as usize], &all, false, (0, 4), 0xEE, &mut [0]));
        assert!(!used_alphas_reach(f4444, &window, &all, false, (1, 4), 0xEE, &mut [0]));
        assert!(!used_alphas_reach(f4444, &window, &all, false, (0, 3), 0xEE, &mut [0]));
        assert!(!used_alphas_reach(f4444, &window, &all, false, (0, 40), 0xEE, &mut []));
        // No colour field: the caller asks the rules.
        assert!(!used_alphas_reach(VertexFormat(2 | 2 << 7), &[0u8; 64], &all, false, (0, 4), 0xFF, &mut [0]));
        // Batched: the same edge answers.
        assert!(!used_alphas_reach_batched::<8>(f4444, &window, &all, false, (0, 4), 0xFF, &mut [0]));
        assert!(used_alphas_reach_batched::<8>(f4444, &window, &all, false, (0, 4), 0xEE, &mut [0]));
        assert!(used_alphas_reach_batched::<4>(f4444, &window, &[0, 1, 3, 3, 1], false, (0, 4), 0xFF, &mut [0]));
        assert!(!used_alphas_reach_batched::<4>(f4444, &window[..window.len() - f4444.layout().size as usize], &all, false, (0, 4), 0xEE, &mut [0]));
        assert!(!used_alphas_reach_batched::<8>(f4444, &window, &all, false, (0, 3), 0xEE, &mut [0]));
        assert!(!used_alphas_reach_batched::<8>(f4444, &window, &all, false, (0, 40), 0xEE, &mut []));
    }

    #[test]
    fn rows_a_draw_samples() {
        use crate::frame::FrameVertex;
        use crate::texture::ALL_ROWS_OPAQUE;
        // NFS UR's title background: 512 high, v up to 271.493 texels,
        // bilinear: rows 0..271 (the picture) and, counted with the slack,
        // 272 (weight ~0); opaque rows 280.
        let v_max = 0.530260f32;
        assert_eq!(last_sampled_row(v_max, 512, true), 272);
        assert_eq!(last_sampled_row(v_max, 512, false), 271);
        // Bilinear: the row below a row's centre counts from the slack on.
        assert_eq!(last_sampled_row(10.4 / 16.0, 16, true), 10);
        assert_eq!(last_sampled_row(10.45 / 16.0, 16, true), 11);
        assert_eq!(last_sampled_row(10.99 / 16.0, 16, false), 11);
        // Clamped to the texture.
        assert_eq!(last_sampled_row(2.0, 16, true), 15);
        assert_eq!(last_sampled_row(-1.0, 16, true), 0);
        let at = |v: f32| FrameVertex { v, ..Default::default() };
        let vertices = [at(-0.000963), at(v_max), at(0.2)];
        let clamped = draw_flags::TEXTURED | draw_flags::LINEAR_FILTER | draw_flags::CLAMP_U | draw_flags::CLAMP_V;
        assert!(samples_only_rows(&vertices, clamped, 512, 280));
        assert!(samples_only_rows(&vertices, clamped, 512, 273));
        assert!(!samples_only_rows(&vertices, clamped, 512, 272));
        // Repeating V, mip levels, no rows, no vertices, NaN: no.
        assert!(!samples_only_rows(&vertices, clamped & !draw_flags::CLAMP_V, 512, 280));
        assert!(!samples_only_rows(&vertices, clamped | draw_flags::MIPS, 512, 280));
        assert!(!samples_only_rows(&vertices, clamped, 512, 0));
        assert!(!samples_only_rows(&[], clamped, 512, 280));
        assert!(!samples_only_rows(&[at(f32::NAN)], clamped, 512, 280));
        // A whole opaque texture: any draw.
        assert!(samples_only_rows(&[], 0, 512, ALL_ROWS_OPAQUE));
    }
}
