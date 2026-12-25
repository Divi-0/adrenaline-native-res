//! Turns GE draws into a [`Frame`] description for the Vita GPU.
//!
//! For every PRIM command we read the vertices, convert the primitive to
//! plain triangles, and record the render state that matters for 2D:
//! texture, colours, blending, filtering, wrapping and scissor. Through
//! mode (screen-space 2D) vertices are used as they are; 3D vertices are
//! transformed to the screen first (`transform.rs`; Final Fantasy's world
//! map and intro).
//!
//! What is simplified for now (counted in the stats as "approx"):
//! - Texture functions other than modulate and replace are drawn as modulate.
//! - Blending: see `blend.rs` (fixed colours, doubled factors, alpha test).
//! - 3D: no lighting (vertex or material colours instead), texture
//!   coordinates only from the vertices, no depth test (draws land in list
//!   order), triangles and rectangles off the GE's screen range left out.

use crate::vertex_cache::{self, bounds_of, data_hash, Lookup, RunKey, VertexCache};
use crate::blend::{self, scale_color};
use crate::color::opaque;
use crate::command::{op, primitive, Command};
use crate::display_list::{CommandVisitor, MAX_PRIM_BATCH};
use crate::prim_batch::{Calls, PrimBatch};
use crate::draw_stream::{DrawStream, Job, JobKind, QueuedDraw};
use crate::frame_builder::FrameBuilder;
use crate::frame::{draw_flags, test_flags, Catalog, Draw, Frame, FrameVertex, Geometry, PalettePlace, TextureDescriptor};
use crate::ge_state::GeState;
use crate::lighting::{pack_normal, pack_s8_normal, pack_scaled_normal};
use crate::transform::{TransformBuilder, TransformInputs, VertexLighting};
use crate::memory::{physical, PspMemory};
use crate::near_cut::RangeMarks;
use crate::patch::CurveScratch;
use crate::snapshot::{Reader, Writer};
use crate::stats::FrameStats;
use crate::texture::{describe_current_texture, is_palette_format};
use crate::transform::{RowTransform, Texgen, Transform, TransformCache};
use crate::vertex::{CommonLayout, IndexFormat, Raw3d, Vertex, VertexBytes, VertexFormat, VertexLayout, MAX_WEIGHTS};

/// Palettes are up to 1 KiB; allow 2 KiB like PPSSPP for odd games.
const MAX_PALETTE_WORDS: usize = 512;

/// Texture functions (TEXTURE_FUNCTION bits 0..3).
/// Why a draw is drawn approximately (`Prepared::approximations`, a mask of
/// these): counted per reason in `FrameStats::approximated_by_reason`.
pub mod approx {
    /// Partly masked colour channels (COLOR_MASK): drawn unmasked.
    pub const MASKED_COLOR: u32 = 1 << 0;
    /// A blend factor the Vita can't do (`blend::translate`).
    pub const BLEND: u32 = 1 << 1;
    /// Texture function other than modulate/replace: drawn as modulate.
    pub const TEXTURE_FUNCTION: u32 = 1 << 2;
    /// Fog on an untextured draw (only textured draws are fogged so far).
    pub const UNTEXTURED_FOG: u32 = 1 << 3;
    /// LIGHTMODE 1: the separate specular colour added before texturing.
    pub const SEPARATE_SPECULAR: u32 = 1 << 4;
    /// Generated texture coordinates (TEXTURE_MAP_MODE 1/2).
    pub const TEXGEN: u32 = 1 << 5;
    /// Lit with lights while `lighting::LIGHTS_ON` left them out.
    pub const LIGHTS_LEFT_OUT: u32 = 1 << 6;
    /// Alpha test with blending off: normal blending stands in for it
    /// (`blend::translate`; transparent texels still write depth).
    pub const ALPHA_TEST: u32 = 1 << 7;
    /// Stencil ops write: the target's alpha gets the fragment's alpha, not
    /// the stencil value (`blend::alpha_write`).
    pub const STENCIL_ALPHA: u32 = 1 << 8;
    pub const NAMES: [&str; 9] = [
        "masked colour",
        "blend factor",
        "texture function",
        "untextured fog",
        "separate specular",
        "texgen",
        "lights left out",
        "alpha test as blending",
        "stencil as fragment alpha",
    ];
}

/// Samples the data of the draw's texture at its first use in the frame
/// (`Frame::texture_samples`, `texture::quick_sample`): 8 words straight from
/// PSP RAM, while the GE sync holds the game at this frame. VRAM textures
/// (read from the plugin's copy, which has its own update rules:
/// `vram_requests`): `sample_vram_texture`.
///
/// The copier reads them (a sample task, `copy_tasks::Layout::Sample`)
/// where it can read the memory now: 8 uncached reads for each of ~400
/// textures per MTX race frame were ~1 ms of the capture thread's run, the
/// thread the game waits for. The GE sync and the frame's end wait for the
/// tasks, so the sample is still taken while the game is held.
fn sample_texture(catalog: &mut Catalog, stats: &mut FrameStats, memory: &mut impl PspMemory, queues: &mut Queues, prepared: &Prepared) {
    let started = crate::cycles::start(crate::cycles::SAMPLE);
    let index = prepared.draw.texture;
    if prepared.draw.flags & draw_flags::TEXTURED != 0 && !catalog.is_sampled(index) {
        sample_texture_at(catalog, stats, memory, queues.stream, index);
        copy_rewritten_texture(catalog, stats, memory, queues, index);
        if let Some(builder) = queues.builder.as_deref() {
            builder.note_textures(catalog.textures().len());
        }
    }
    crate::cycles::add(crate::cycles::SAMPLE, started);
}

/// The frame's texture `index` (sampled just now): its bytes copied into the
/// raw arena for the display (`Catalog::add_texture_copy`) if it is one the
/// game rewrites in place (`texture_copies::watched`) and it holds other
/// pixels than in the last frame that drew it. By the copier, as any run's
/// vertices: the GE sync holds the game until it is done. Without room (or
/// an arena) the display reads PSP RAM, as for every other texture.
fn copy_rewritten_texture(catalog: &mut Catalog, stats: &mut FrameStats, memory: &mut impl PspMemory, queues: &mut Queues, index: u32) {
    let Some(texture) = catalog.textures().get(index as usize) else {
        return;
    };
    let Some(place) = crate::texture_copies::watched(physical(texture.address)) else {
        return;
    };
    copy_watched_texture(catalog, stats, memory, queues, index, place);
}

#[inline(never)]
fn copy_watched_texture(catalog: &mut Catalog, stats: &mut FrameStats, memory: &mut impl PspMemory, queues: &mut Queues, index: u32, place: usize) {
    use crate::texture_copies::{source, MAX_FRAME_BYTES, MAX_FRAME_COPIES};
    let texture = catalog.textures()[index as usize];
    let (Some((address, bytes)), Some(builder)) = (source(&texture), queues.builder.as_deref_mut()) else {
        return;
    };
    let copies = catalog.texture_copies();
    // (The same sheet drawn with another palette: one copy serves both.)
    if copies.iter().any(|copy| copy.place(address, bytes).is_some()) {
        return;
    }
    let Some(sample) = crate::texture_copies::sample(&texture, &mut |positions, out| memory.read_samples(address, positions, out).is_some()) else {
        return;
    };
    if !builder.texture_watcher.changed(place, (address, bytes), sample) {
        return;
    }
    let copied: u32 = copies.iter().map(|copy| copy.bytes).sum();
    let copy = if copies.len() < MAX_FRAME_COPIES && copied + bytes <= MAX_FRAME_BYTES { builder.copy_texture(queues.stream, memory, address, bytes) } else { None };
    match copy {
        Some(copy) => {
            catalog.add_texture_copy(copy);
            stats.texture_copies += 1;
        }
        None => builder.texture_watcher.forget(place),
    }
}

/// Samples the frame's texture `index` (RAM textures, once a frame:
/// `Catalog::is_sampled`), by a copier task or here.
pub(crate) fn sample_texture_at(catalog: &mut Catalog, stats: &mut FrameStats, memory: &mut impl PspMemory, stream: &mut DrawStream, index: u32) {
    if crate::bench::experiment(crate::bench::SKIP_TEXTURE_SAMPLES)
        || catalog.is_sampled(index)
        || !crate::texture_cache::QUICK_CHECKS.load(core::sync::atomic::Ordering::Relaxed)
    {
        return;
    }
    let Some(texture) = catalog.textures().get(index as usize).copied() else {
        return;
    };
    let address = physical(texture.address);
    if !(crate::memory::RAM_START..crate::memory::RAM_END).contains(&address) {
        sample_vram_texture(catalog, stats, stream, index, &texture);
        return;
    }
    let Some(positions) = crate::texture::quick_sample_positions(&texture) else {
        return;
    };
    // (The copier's word loads need a word-aligned address.)
    if address % 4 == 0 && !crate::bench::experiment(crate::bench::NO_SAMPLE_TASKS) {
        // `quick_sample_positions` had data: `data_size` is some.
        let words = crate::texture::data_size(&texture).unwrap_or(0) / 4;
        let last = positions[crate::texture::QUICK_SAMPLES - 1] as u32;
        if let Some(place) = catalog.texture_sample_place(index) {
            let layout = crate::copy_tasks::Layout::Sample { words };
            let task = crate::copy_tasks::CopyTask { source: address, length: 4 * (last + 1), destination: place as *mut u8, layout };
            if stream.hand_over_task(memory, task) {
                stats.texture_sample_tasks += 1;
                sample_top_rows(catalog, stats, memory, stream, index, &texture, address);
                return;
            }
            // Read here after all (below); a failed read leaves it unsampled.
            catalog.unmark_sampled(index);
        }
    }
    let mut words = [0u32; crate::texture::QUICK_SAMPLES];
    if memory.read_samples(address, &positions, &mut words).is_some() {
        catalog.set_texture_sample(index, crate::texture::quick_sample(&words));
        stats.texture_samples_taken += 1;
        sample_top_rows(catalog, stats, memory, stream, index, &texture, address);
    }
}

/// The frame's texture `index` in VRAM: the words the display compares
/// (`texture_cache::drawn_sample`), from the plugin's
/// copy as this frame's enqueue left it. The display keeps the texture it
/// has if these are its pixels, even when the game has loaded others there
/// since (`TextureCache::moved_on_from`).
///
/// Read past the capture's memory: that would note the blocks as read by the
/// capture (`VramRequests::block_ready`), which asks for them one by one and
/// keeps `VramRequests::narrow` from sparing the game's thread. Not copied
/// yet: the sample matches nothing, the display decodes as without one.
/// Without a copier's reader (the replay: one frame, nothing cached) none is
/// taken.
#[inline(never)]
fn sample_vram_texture(catalog: &mut Catalog, stats: &mut FrameStats, stream: &DrawStream, index: u32, texture: &TextureDescriptor) {
    let Some(reader) = stream.reader() else {
        return;
    };
    let address = crate::memory::fold_vram_mirror(physical(texture.address));
    if address % 4 != 0
        || !(crate::memory::VRAM_START..crate::memory::VRAM_END).contains(&address)
        || !crate::texture_cache::KEEP_DRAWN.load(core::sync::atomic::Ordering::Relaxed)
    {
        return;
    }
    let inside_words = ((crate::memory::VRAM_END - address) / 4) as usize;
    let sample =
        crate::texture_cache::drawn_sample(texture, &mut |positions, out| sample_vram_wrapping(reader.sample, address, inside_words, positions, out));
    // (Marked sampled also with 0: not tried again in this frame.)
    catalog.set_texture_sample(index, sample);
    stats.texture_samples_taken += (sample != 0) as u32;
}

/// `sample` (a reader's) of the words at `positions` from VRAM `address`,
/// whose first `inside_words` lie before VRAM's end: those past it from
/// VRAM's start, as the GE reads them (`memory::vram_wrap`). The positions
/// rise (the samples' do); false if not.
fn sample_vram_wrapping(
    sample: fn(address: u32, positions: &[usize], out: &mut [u32]) -> bool,
    address: u32,
    inside_words: usize,
    positions: &[usize],
    out: &mut [u32],
) -> bool {
    let split = positions.partition_point(|&position| position < inside_words);
    if split == positions.len() {
        return sample(address, positions, out);
    }
    if !positions.windows(2).all(|pair| pair[0] <= pair[1]) || (split != 0 && !sample(address, &positions[..split], &mut out[..split])) {
        return false;
    }
    let mut rebased = [0usize; 64];
    let mut done = split;
    while done < positions.len() {
        let count = (positions.len() - done).min(rebased.len());
        for (rebased, &position) in rebased.iter_mut().zip(&positions[done..done + count]) {
            *rebased = position - inside_words;
        }
        if !sample(crate::memory::VRAM_START, &rebased[..count], &mut out[done..done + count]) {
            return false;
        }
        done += count;
    }
    true
}

/// The frame's texture `index` (sampled just now, PSP RAM `address`): its
/// top sample too if it is taller than the screen
/// (`texture::top_sample_words`), the same way, while the game is held.
/// The display compares it where the frame's draws read only those rows
/// (`TextureCache::moved_on`).
fn sample_top_rows(
    catalog: &mut Catalog,
    stats: &mut FrameStats,
    memory: &mut impl PspMemory,
    stream: &mut DrawStream,
    index: u32,
    texture: &TextureDescriptor,
    address: u32,
) {
    if !crate::texture_cache::TOP_SAMPLES.load(core::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let Some(words) = crate::texture::top_sample_words(texture) else {
        return;
    };
    let Some(place) = catalog.texture_top_sample_place(index) else {
        return;
    };
    let positions = crate::texture::quick_sample_positions_in(words as usize);
    if address % 4 == 0 && !crate::bench::experiment(crate::bench::NO_SAMPLE_TASKS) {
        let last = positions[crate::texture::QUICK_SAMPLES - 1] as u32;
        let layout = crate::copy_tasks::Layout::Sample { words };
        let task = crate::copy_tasks::CopyTask { source: address, length: 4 * (last + 1), destination: place as *mut u8, layout };
        if stream.hand_over_task(memory, task) {
            stats.texture_sample_tasks += 1;
            return;
        }
    }
    let mut sampled = [0u32; crate::texture::QUICK_SAMPLES];
    if memory.read_samples(address, &positions, &mut sampled).is_some() {
        // Safe: the entry is in the frame and this texture's alone
        // (`Catalog::texture_top_sample_place`).
        unsafe { place.write(crate::texture::quick_sample(&sampled)) };
        stats.texture_samples_taken += 1;
    }
}

/// Why a draw's vertices were decoded on the CPU instead of going to the
/// GPU raw (`raw_arena`): counted per reason in `FrameStats::fallback_prims`
/// / `fallback_vertices` (capture log and replay: `cpu=`), so the CPU path
/// can be driven to zero game by game. The first reason that applies, in
/// this order.
pub mod fallback {
    /// Through mode (screen-space 2D): no raw program for it yet.
    pub const THROUGH: usize = 0;
    /// Raw vertices switched off, or no raw arena.
    pub const RAW_OFF: usize = 1;
    /// Morphing (several vertex sets blended by the GE).
    pub const MORPH: usize = 2;
    /// No GPU transform for the draw (`Prepared::gpu_transform`: untextured
    /// 3D draws).
    pub const UNTEXTURED: usize = 3;
    /// Lit with lights the GPU path doesn't take (`may_go_raw`: not
    /// directional, a colour function other than the plain one, no normals).
    pub const LIGHTS: usize = 4;
    /// 3D rectangles the raw sprite program can't draw (lights, FIX A,
    /// weights, indexed, no whole sprite).
    pub const SPRITES: usize = 5;
    /// The raw path tried and refused for another reason than those below
    /// (too many vertices for a window, a PRIM without a whole triangle).
    pub const REFUSED: usize = 6;
    /// No room in the raw arena (recent frames still use it; `raw=` counts
    /// these runs too).
    pub const ARENA_FULL: usize = 7;
    /// A frame table full: transforms, light sets, raw colours, bones,
    /// indices.
    pub const TABLES_FULL: usize = 8;
    /// The vertices or indices couldn't be read.
    pub const UNREADABLE: usize = 9;
    /// Texture coordinates from the transform (`Texgen`): only the CPU
    /// works them out.
    pub const TEXGEN: usize = 10;
    pub const COUNT: usize = 11;
    pub const NAMES: [&str; COUNT] =
        ["through", "raw_off", "morph", "untextured", "lights", "sprites", "refused", "arena_full", "tables_full", "unreadable", "texgen"];
}

/// Why a PRIM drawn with this state goes to the CPU (`fallback`), asked
/// where the raw path has turned it down; `raw` the raw arena (`None`:
/// none), which knows why it turned the draw down last (`RawArena::refusal`),
/// or `refused`: why the capture thread's builder turned it down
/// (`frame_builder`, which holds the arena then).
fn fallback_reason(
    prepared: &Prepared,
    inputs: Option<&TransformInputs>,
    format: VertexFormat,
    primitive_type: u32,
    raw: Option<&crate::raw_arena::RawArena>,
    refused: Option<usize>,
) -> usize {
    let Some(inputs) = inputs.filter(|_| !format.is_through()) else {
        return fallback::THROUGH;
    };
    if !crate::raw_arena::ENABLED.load(core::sync::atomic::Ordering::Relaxed) {
        return fallback::RAW_OFF;
    }
    // The draw's own reasons first: the capture thread's builder turns
    // those down without naming one (NFS UR's menu: 375 draws counted as
    // raw_off).
    if format.morph_count() != 1 {
        fallback::MORPH
    } else if prepared.texgen.is_some_and(|texgen| !texgen.goes_raw(format, inputs.lighting().is_some() && !prepared.lighting_unused)) {
        fallback::TEXGEN
    } else if !prepared.gpu_transform && !prepared.raw_colored {
        fallback::UNTEXTURED
    } else if !may_go_raw(prepared, inputs.lighting().map(|lighting| lighting.raw_ready(format)), format) {
        fallback::LIGHTS
    } else if primitive_type == primitive::RECTANGLES {
        fallback::SPRITES
    } else {
        // No arena (or a builder that didn't try): raw_off.
        refused.or(raw.map(|raw| raw.refusal)).unwrap_or(fallback::RAW_OFF)
    }
}

/// Notes why the raw path turns a draw down if it does so now
/// (`RawArena::refusal`): call before each step that can fail.
#[inline(always)]
fn refusing(raw: &mut crate::raw_arena::RawArena, reason: usize) {
    raw.refusal = reason;
}

/// Counts `prims` PRIMs with `vertices` PSP vertices as decoded on the CPU
/// for `reason` (`fallback`).
fn count_fallback(stats: &mut FrameStats, reason: usize, prims: u32, vertices: u32) {
    stats.fallback_prims[reason] += prims;
    stats.fallback_vertices[reason] += vertices;
}

/// Counts a draw's approximations (`approx` mask) `times` times.
fn count_approximations(stats: &mut FrameStats, mask: u32, times: u32) {
    if mask == 0 {
        return;
    }
    stats.approximated_draws += mask.count_ones() * times;
    for bit in 0..approx::NAMES.len() {
        if mask & (1 << bit) != 0 {
            stats.approximated_by_reason[bit] += times;
        }
    }
}

const TEXTURE_FUNCTION_MODULATE: u32 = 0;
const TEXTURE_FUNCTION_REPLACE: u32 = 3;

/// The palette last loaded into the GE with CLUT_LOAD. It stays loaded
/// across frames until the game loads another one.
///
/// A load only notes where the palette is (address and length): nothing is
/// read on the capture thread, the one the game waits for (GE sync). MTX
/// Mototrax loads a palette before nearly every draw (Los Angeles race
/// start: ~720 loads per frame from ~470 addresses, ~270 KB of uncached
/// reads); copying them as the list was walked cost the capture thread ~2.9
/// ms per frame (2026-11-09). Now the first draw of a frame that uses a
/// palette gives it a place in the frame (`Catalog::add_palette`, by address
/// and length; `unstored`), and that draw's job carries the copy
/// (`QueuedDraw::palette`): the copier reads the words with the job's
/// vertices, the recorder thread stores them and their hash
/// (`Geometry::fill_palette`), and at the frame's end the textures get the
/// hash (`Frame::resolve_palette_hashes`). A palette loaded again from the
/// same address in the same frame is read once.
///
/// When the words are read: the capture always read them when it walked the
/// list, not when the game's GE would have loaded them; now a little later
/// still, when the copier gets to the job (before the game is let go at the
/// GE sync, as for vertices).
pub struct LoadedPalette {
    /// Physical address of the loaded words; 0: `given`.
    address: u32,
    word_count: u32,
    /// Words restored from a saved state that held words, not an address
    /// (dumps made before 2026-11-09, `load_state`): used as they are.
    given: [u32; MAX_PALETTE_WORDS],
    /// Changes whenever another palette is loaded (not when the loaded one
    /// is loaded again), so a draw can tell cheaply that its palette is
    /// still the one it had (`DrawStateCache::fits`).
    generation: u32,
    /// A palette placed in the frame whose words no job carries yet: the
    /// next queued draw takes it (`take_unstored`).
    unstored: Option<PaletteFill>,
    /// Palettes that change every frame, read at the walk's start
    /// (`early_palettes`; the capture reads and notes them).
    pub early: crate::early_palettes::EarlyPalettes,
}

/// A palette placed in the frame (`Catalog::add_palette`) and where its
/// words are read from (physical address; 0: `LoadedPalette::given`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PaletteFill {
    pub place: PalettePlace,
    pub address: u32,
}

impl LoadedPalette {
    pub const fn new() -> Self {
        LoadedPalette {
            address: 0,
            word_count: 0,
            given: [0; MAX_PALETTE_WORDS],
            generation: 0,
            unstored: None,
            early: crate::early_palettes::EarlyPalettes::new(),
        }
    }

    /// What tells loaded palettes apart: address and length.
    pub(crate) fn key(&self) -> (u32, u32) {
        (self.address, self.word_count)
    }

    /// The palette with this `key` loaded again (as `load`).
    pub(crate) fn load_again(&mut self, key: (u32, u32)) {
        if key != self.key() {
            (self.address, self.word_count) = key;
            self.generation = self.generation.wrapping_add(1);
        }
    }

    /// The words restored from a saved state (`given`), for a fill from
    /// address 0.
    pub(crate) fn given_words(&self) -> &[u32] {
        &self.given[..self.word_count as usize]
    }

    /// Back to no palette loaded (a new game).
    pub fn clear(&mut self) {
        self.address = 0;
        self.word_count = 0;
        self.unstored = None;
        self.generation = self.generation.wrapping_add(1);
        self.early.clear();
    }

    /// A new frame: a palette placed in the old one is no concern of it.
    /// The loaded palette stays loaded.
    pub fn next_frame(&mut self) {
        self.unstored = None;
    }

    /// The palette placed in the frame whose words no job carries yet, if
    /// any (the queued draw that takes it carries them).
    #[cfg(test)]
    pub(crate) fn take_unstored(&mut self) -> Option<PaletteFill> {
        self.unstored.take()
    }

    /// `take_unstored` for a draw of `frame`: a palette read at the walk's
    /// start (`early_palettes`: one the game rewrites every frame) is
    /// stored into the frame now, with those words, and none is left for
    /// the job to read (later, when the game may have written the next
    /// frame's).
    pub(crate) fn take_unstored_in(&mut self, frame: *mut Frame, stats: &mut FrameStats) -> Option<PaletteFill> {
        let fill = self.unstored.take()?;
        if fill.address == 0 || frame.is_null() {
            return Some(fill);
        }
        let Some(words) = self.early.words(fill.address, fill.place.word_count) else {
            return Some(fill);
        };
        // Safe: `frame` is the frame being recorded; the place is this
        // palette's own (nobody else writes it).
        let Some((stored, hash)) = (unsafe { Frame::palette_place_raw(frame, fill.place) }) else {
            return Some(fill);
        };
        let count = (fill.place.word_count as usize).min(MAX_PALETTE_WORDS);
        // Safe: `palette_place_raw` checked that `count` words fit there.
        let stored = unsafe { core::slice::from_raw_parts_mut(stored, count) };
        let readable = words.len().min(count);
        stored[..readable].copy_from_slice(&words[..readable]);
        stored[readable..].fill(0);
        // Safe: as above.
        unsafe { *hash = crate::texture::hash_words(stored) };
        stats.early_palettes += 1;
        None
    }

    /// Saves where the palette is (and the words restored from an older
    /// state, if those are loaded).
    pub fn save_state(&self, out: &mut Writer) {
        out.u32(self.address);
        out.u32(self.word_count);
        if self.address == 0 {
            for word in self.given_words() {
                out.u32(*word);
            }
        }
    }

    /// `version` of the snapshot: up to 3, the words were saved (a palette
    /// loaded before the dump started is then used as saved); since 4 the
    /// address and length (its words are read from the dump's memory).
    pub fn load_state(&mut self, input: &mut Reader, version: u32) -> Option<()> {
        let address = if version >= 4 { input.u32()? } else { 0 };
        let word_count = input.u32()? as usize;
        if word_count > MAX_PALETTE_WORDS {
            return None;
        }
        if address == 0 {
            for index in 0..word_count {
                self.given[index] = input.u32()?;
            }
        }
        self.address = address;
        self.word_count = word_count as u32;
        self.unstored = None;
        self.generation = self.generation.wrapping_add(1);
        Some(())
    }

    /// CLUT_LOAD: `blocks` x 32 bytes from the palette address. Only noted.
    fn load(&mut self, ge: &GeState, blocks: u32) {
        let address = physical(ge.clut_address());
        let word_count = (blocks as usize * 8).min(MAX_PALETTE_WORDS) as u32;
        if (address, word_count) != self.key() {
            self.address = address;
            self.word_count = word_count;
            self.generation = self.generation.wrapping_add(1);
        }
    }

    /// The loaded palette's place in the frame, for a draw that uses it;
    /// a new place is noted as `unstored`. `None` if the frame is full.
    fn place_in(&mut self, catalog: &mut Catalog) -> Option<PalettePlace> {
        let placed = catalog.palette_count();
        let place = catalog.add_palette(self.address, self.word_count)?;
        if catalog.palette_count() != placed {
            self.unstored = Some(PaletteFill { place, address: self.address });
        }
        Some(place)
    }
}

/// The opcodes `Recorder` visits (its `wants`, the same for every recorder).
pub fn recorder_wants(opcode: u8) -> bool {
    opcode == op::PRIM || opcode == op::CLUT_LOAD || opcode == op::BEZIER || opcode == op::SPLINE || FrameStats::new_wants(opcode)
}

/// Visits commands and records 2D draws into `frame` and statistics into
/// `stats`. Created for each walk; the palette outlives it.
pub struct Recorder<'a> {
    pub stats: &'a mut FrameStats,
    pub frame: Option<&'a mut Frame>,
    pub palette: &'a mut LoadedPalette,
    pub draw_states: &'a mut DrawStateCache,
    /// Where the draws wait for their vertices to be recorded.
    pub stream: &'a mut DrawStream,
    /// Writes the draws the GPU takes raw itself, on this thread
    /// (`frame_builder`), while recording into a frame; `None`: all go to
    /// the stream.
    pub builder: Option<&'a mut FrameBuilder>,
    /// Where curves are tessellated on this thread (`record_curve`; the
    /// recorder thread has its own); `None`: they aren't drawn.
    pub curves: Option<&'a mut CurveScratch>,
    /// The curves queued with raw rooms, whose tiles the next same curve
    /// copies (`patch::MEMO`); `None`: none copied.
    pub curve_memo: Option<&'a mut crate::patch::CurveMemo>,
    /// Lists called again in this walk (`list_memo`); `None`: all walked.
    pub lists: Option<&'a mut crate::list_memo::ListMemo>,
}

impl CommandVisitor for Recorder<'_> {
    /// Draws and palette loads, plus what the statistics count; everything
    /// else only sets registers.
    #[inline]
    fn wants(&self, opcode: u8) -> bool {
        recorder_wants(opcode)
    }

    /// PRIMs that follow each other directly come as one batch.
    #[inline]
    fn batches_prims(&self) -> bool {
        true
    }

    fn visit<M: PspMemory>(&mut self, command: Command, ge: &GeState, memory: &mut M) {
        let started = crate::cycles::start(crate::cycles::VISIT);
        self.visit_now(command, ge, memory);
        crate::cycles::add(crate::cycles::VISIT, started);
    }

    fn visit_prims<M: PspMemory>(&mut self, prims: &[Command], ge: &GeState, memory: &mut M) {
        crate::cycles::add(crate::cycles::CALIBRATION, crate::cycles::start(crate::cycles::CALIBRATION));
        let started = crate::cycles::start(crate::cycles::PRIMS);
        self.visit_prims_now(prims, ge, memory);
        crate::cycles::add(crate::cycles::PRIMS, started);
    }

    fn visit_batch<M: PspMemory>(&mut self, batch: &PrimBatch, ge: &GeState, memory: &mut M) {
        // One PRIM: the way of single draws.
        if batch.prims().len() < 2 {
            return self.visit_prims(batch.prims(), ge, memory);
        }
        crate::cycles::add(crate::cycles::CALIBRATION, crate::cycles::start(crate::cycles::CALIBRATION));
        let started = crate::cycles::start(crate::cycles::PRIMS);
        self.visit_batch_now(batch, ge, memory);
        crate::cycles::add(crate::cycles::PRIMS, started);
    }

    #[inline(always)]
    fn enter_list<M: PspMemory>(&mut self, target: u32, ge: &mut GeState, memory: &mut M) -> bool {
        self.lists.is_some() && self.repeat_list(target, ge, memory)
    }

    #[inline(always)]
    fn list_returned(&mut self, pc: u32, ge: &mut GeState) {
        if self.lists.is_some() {
            self.remember_list(pc, ge);
        }
    }
}

impl Recorder<'_> {
    /// `ListMemo::enter` with what this recorder records into.
    #[inline(never)]
    fn repeat_list<M: PspMemory>(&mut self, target: u32, ge: &mut GeState, memory: &mut M) -> bool {
        let (Some(lists), Some(frame), Some(builder)) = (self.lists.as_deref_mut(), self.frame.as_deref_mut(), self.builder.as_deref_mut()) else {
            return false;
        };
        let mut walked = crate::list_memo::Walked { ge, builder, stream: self.stream, frame, palette: self.palette, stats: self.stats };
        lists.enter(target, &mut walked, memory)
    }

    /// `ListMemo::returned`, likewise.
    #[inline(never)]
    fn remember_list(&mut self, pc: u32, ge: &mut GeState) {
        let (Some(lists), Some(frame), Some(builder)) = (self.lists.as_deref_mut(), self.frame.as_deref_mut(), self.builder.as_deref_mut()) else {
            return;
        };
        let mut walked = crate::list_memo::Walked { ge, builder, stream: self.stream, frame, palette: self.palette, stats: self.stats };
        lists.returned(physical(pc), &mut walked);
    }

    fn visit_now<M: PspMemory>(&mut self, command: Command, ge: &GeState, memory: &mut M) {
        crate::phase::enter(crate::phase::RECORD);
        match command.opcode() {
            op::PRIM => self.visit_prims(&[command], ge, memory),
            op::CLUT_LOAD => {
                self.stats.visit(command, ge, memory);
                if !crate::bench::experiment(crate::bench::SKIP_PALETTES) {
                    crate::phase::enter(crate::phase::PALETTE);
                    self.palette.load(ge, command.data() & 0x3F);
                }
            }
            op::BEZIER | op::SPLINE => {
                self.stats.visit(command, ge, memory);
                self.visit_curve(command, ge, memory);
            }
            _ => {
                // A transfer may write lists or vertices (`list_memo`).
                if let Some(lists) = self.lists.as_deref_mut().filter(|_| command.opcode() == op::TRANSFER_START) {
                    lists.clear();
                }
                self.stats.visit(command, ge, memory)
            }
        }
    }

    fn visit_curve<M: PspMemory>(&mut self, command: Command, ge: &GeState, memory: &mut M) {
        let (Some(frame), Some(scratch)) = (self.frame.as_deref_mut(), self.curves.as_deref_mut()) else {
            return;
        };
        let frame: *mut Frame = frame;
        // Safe: only the producer (this thread) uses the catalog.
        let mut catalog = unsafe { Frame::catalog_raw(frame) };
        let builder = self.builder.as_deref_mut().filter(|builder| builder.is_active());
        let mut queues = Queues { stream: self.stream, builder };
        let states = (&mut *self.palette, &mut *self.draw_states);
        let scratch = (scratch, self.curve_memo.as_deref_mut());
        record_curve(frame, &mut catalog, self.stats, states, ge, memory, command, &mut queues, scratch);
    }

    fn visit_batch_now<M: PspMemory>(&mut self, batch: &PrimBatch, ge: &GeState, memory: &mut M) {
        crate::phase::enter(crate::phase::RECORD);
        self.stats.count_draws(batch.prims().len() as u32, batch.vertices(), ge);
        if let Some(frame) = self.frame.as_deref_mut() {
            let frame: *mut Frame = frame;
            // Safe: only the producer (this thread) uses the catalog.
            let mut catalog = unsafe { Frame::catalog_raw(frame) };
            let builder = self.builder.as_deref_mut().filter(|builder| builder.is_active());
            let mut queues = Queues { stream: self.stream, builder };
            if batch.all_triangles() && can_batch_state(ge) {
                let calls = Calls::Batch(*batch, ge.vertex_address);
                queue_batch(frame, &mut catalog, self.stats, self.palette, self.draw_states, ge, memory, calls, &mut queues);
            } else {
                record_prims(frame, &mut catalog, self.stats, self.palette, self.draw_states, ge, memory, batch.prims(), &mut queues);
            }
        }
    }

    fn visit_prims_now<M: PspMemory>(&mut self, prims: &[Command], ge: &GeState, memory: &mut M) {
        crate::phase::enter(crate::phase::RECORD);
        self.stats.count_prims(prims, ge);
        if let Some(frame) = self.frame.as_deref_mut() {
            // The frame's catalog is the producer's; its geometry belongs to
            // whoever records the queued jobs (`draw_stream`).
            let frame: *mut Frame = frame;
            // Safe: only the producer (this thread) uses the catalog.
            let mut catalog = unsafe { Frame::catalog_raw(frame) };
            let builder = self.builder.as_deref_mut().filter(|builder| builder.is_active());
            let mut queues = Queues { stream: self.stream, builder };
            record_prims(frame, &mut catalog, self.stats, self.palette, self.draw_states, ge, memory, prims, &mut queues);
        }
    }
}

/// VERTEX_TYPE's index format bits (11-12).
const INDEX_FORMAT_BITS: u32 = 3 << 11;

/// One PRIM command and where its data is: each PRIM of a batch starts
/// where the one before ended (`GeState::advance_after_draw`).
#[derive(Clone, Copy)]
pub(crate) struct PrimCall {
    pub primitive_type: u32,
    pub count: u32,
    pub vertex_address: u32,
    pub index_address: u32,
}

impl PrimCall {
    pub(crate) const EMPTY: PrimCall = PrimCall { primitive_type: 0, count: 0, vertex_address: 0, index_address: 0 };
}

/// Records PRIM commands that follow each other directly in the list (one
/// or a batch from `walk`, see `CommandVisitor::visit_prims`). Nothing in
/// the GE state changes between them but the data addresses, so a batch of
/// 3D lists, strips and fans has its state worked out once and its
/// vertices read in one run, like PPSSPP's inner PRIM loop
/// (GPUCommonHW.cpp Execute_Prim) and ExtendNonIndexedPrim. MTX Mototrax:
/// ~88% of its ~10,000 PRIMs per frame follow another PRIM.
///
/// The state is worked out here; the vertices are recorded by `run_job`
/// from the draw stream (`draw_stream`), in the same order.
#[allow(clippy::too_many_arguments)]
fn record_prims(
    frame: *mut Frame,
    catalog: &mut Catalog,
    stats: &mut FrameStats,
    palette: &mut LoadedPalette,
    draw_states: &mut DrawStateCache,
    ge: &GeState,
    memory: &mut impl PspMemory,
    prims: &[Command],
    stream: &mut Queues,
) {
    let format = ge.vertex_format();
    let vertex_size = ge.vertex_layout().size;
    // Only the batch's own calls are written: clearing all 32 first was
    // 512 bytes of stores per batch for nothing.
    let mut calls = [core::mem::MaybeUninit::<PrimCall>::uninit(); MAX_PRIM_BATCH];
    if crate::bench::experiment(crate::bench::ZEROED_CALLS) {
        calls.fill(core::mem::MaybeUninit::new(PrimCall::EMPTY));
    }
    let (mut vertex_address, mut index_address) = (ge.vertex_address, ge.index_address);
    let len = prims.len().min(MAX_PRIM_BATCH);
    for (call, prim) in calls.iter_mut().zip(&prims[..len]) {
        let count = prim.data() & 0xFFFF;
        call.write(PrimCall { primitive_type: (prim.data() >> 16) & 7, count, vertex_address, index_address });
        match format.index_format() {
            IndexFormat::None => vertex_address = vertex_address.wrapping_add(count * vertex_size),
            index => index_address = index_address.wrapping_add(count * index.size()),
        }
    }
    // Safe: the loop wrote the first `len` calls.
    let calls = unsafe { core::slice::from_raw_parts(calls.as_ptr() as *const PrimCall, len) };
    if calls.len() > 1 && can_batch(ge, calls) {
        queue_batch(frame, catalog, stats, palette, draw_states, ge, memory, Calls::Prims(calls), stream);
    } else if calls.len() > 1 && (can_batch_indexed(ge, calls) || can_batch_through(ge, calls)) {
        queue_draw(frame, catalog, stats, palette, draw_states, ge, memory, calls, stream);
    } else {
        for call in calls {
            queue_draw(frame, catalog, stats, palette, draw_states, ge, memory, core::slice::from_ref(call), stream);
        }
    }
}

/// Where the producer's draws go: the stream's job queue, and, while it
/// writes the frame's raw draws itself, the capture thread's builder.
pub(crate) struct Queues<'a> {
    pub stream: &'a mut DrawStream,
    pub builder: Option<&'a mut FrameBuilder>,
}

impl Queues<'_> {
    /// Writes a draw's PRIMs as raw draws on this thread
    /// (`FrameBuilder::try_record`) and queues the palette it placed, if any,
    /// for the recorder to store. `Err(reason)`: queue it as a job
    /// (`fallback` reason, `None` if the builder didn't try).
    fn write_direct(
        &mut self,
        frame: *mut Frame,
        stats: &mut FrameStats,
        memory: &mut impl PspMemory,
        palette: &mut LoadedPalette,
        (prepared, ge, inputs): (&Prepared, &GeState, &TransformInputs),
        calls: &Calls,
    ) -> Result<(), Option<usize>> {
        let Some(builder) = self.builder.as_deref_mut() else {
            return Err(None);
        };
        if crate::bench::experiment(crate::bench::SKIP_QUEUE) {
            return Ok(());
        }
        let format = ge.vertex_format();
        let previous = crate::phase::enter(crate::phase::DIRECT);
        let started = crate::cycles::start(crate::cycles::DIRECT);
        let written = builder.try_record(frame, self.stream, memory, format, ge.vertex_layout(), prepared, ge.material_color(), inputs, calls);
        crate::cycles::add(crate::cycles::DIRECT, started);
        crate::phase::leave(previous);
        written?;
        if let Some(fill) = palette.take_unstored_in(frame, stats) {
            // The copier stores it (and hashes it) straight into the frame,
            // as the recorder would have (`copy_tasks::Layout::Palette`):
            // one copy task instead of a job through the recorder. Words
            // restored from an old state (address 0) still go as a job.
            // Safe: `frame` is the frame being recorded.
            let place = (fill.address != 0 && !crate::bench::experiment(crate::bench::NO_PALETTE_TASKS))
                .then(|| unsafe { Frame::palette_place_raw(frame, fill.place) })
                .flatten();
            if let Some((words, hash)) = place {
                let count = (fill.place.word_count as usize).min(MAX_PALETTE_WORDS) as u32;
                let layout = crate::copy_tasks::Layout::Palette { words: fill.place.word_count, hash };
                let task = crate::copy_tasks::CopyTask { source: fill.address, length: 4 * count, destination: words as *mut u8, layout };
                // False only if copied at once and unreadable: stored as
                // far as readable either way.
                self.stream.copy_task(memory, task);
                return Ok(());
            }
            let draw = QueuedDraw {
                kind: JobKind::Palette,
                prepared: *prepared,
                material_color: 0,
                format: 0,
                calls: &[],
                transform: None,
                memory: [(0, 0), (0, 0)],
                hash_vertices: false,
                zero_copy_vertices: false,
                index_bounds: None,
                palette: Some(fill),
                given_palette: palette.given_words(),
                segment: 0,
                refused: None,
            };
            self.stream.queue(frame, stats, memory, draw);
        }
        Ok(())
    }
}

/// True if a batch of indexed PRIMs can be one job: triangles, strips and
/// fans from one vertex buffer (indexed PRIMs never move the vertex
/// address; their indices follow each other). The job copies the indices
/// once and the vertices once, over the span all of them use, and records
/// the PRIMs one by one as before. Monster Hunter Freedom draws its models
/// one triangle (a 3-index strip) per PRIM, ~1,400 per frame: one job and
/// one copy each, of vertices 0..highest index, was ~3.7 MiB of slow PSP
/// reads per frame (the copier busy ~37 ms).
fn can_batch_indexed(ge: &GeState, calls: &[PrimCall]) -> bool {
    ge.vertex_format().index_format() != IndexFormat::None
        && calls.iter().all(|call| {
            (primitive::TRIANGLES..=primitive::TRIANGLE_FAN).contains(&call.primitive_type)
                && call.vertex_address == calls[0].vertex_address
        })
}

/// Through-mode PRIMs that follow each other are one job (true, default) or
/// one each (false, before 2026-12-25): the same frames. Debug
/// `throughbatch`, replay NATIVERES_THROUGH_BATCH.
pub static THROUGH_BATCHES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The most vertex bytes of a batch of through-mode PRIMs (`can_batch_through`):
/// far below what the queue takes as one job.
const THROUGH_BATCH_BYTES: u32 = 16 * 1024;

/// True if a batch of through-mode PRIMs can be one job of `queue_draw`: no
/// index buffer, so their vertices follow each other as one stretch of
/// memory, copied once; the recorder records them one by one as before.
/// God of War lays its blurs over the picture as ~330 strips of 4 to 32
/// vertices in ~15 states a frame.
fn can_batch_through(ge: &GeState, calls: &[PrimCall]) -> bool {
    let format = ge.vertex_format();
    let vertices = calls.iter().fold(0u32, |sum, call| sum + call.count); // at most 32 x 65,535
    format.is_through()
        && format.index_format() == IndexFormat::None
        && THROUGH_BATCHES.load(core::sync::atomic::Ordering::Relaxed)
        && vertices * ge.vertex_layout().size <= THROUGH_BATCH_BYTES
        && calls.iter().all(|call| (primitive::TRIANGLES..=primitive::RECTANGLES).contains(&call.primitive_type))
}

/// True if a batch of these PRIMs can be one job: 3D lists, strips and
/// fans without an index buffer, with a state that is drawn (see
/// `queue_draw`'s first checks, which the PRIMs one by one would make).
fn can_batch(ge: &GeState, calls: &[PrimCall]) -> bool {
    Calls::Prims(calls).all_triangles() && can_batch_state(ge)
}

/// `can_batch` for lists, strips and fans: what the GE's state says.
fn can_batch_state(ge: &GeState) -> bool {
    let format = ge.vertex_format();
    !format.is_through()
        && format.index_format() == IndexFormat::None
        && !(ge.is_clear_mode() && !ge.clear_writes_color() && !ge.clear_writes_depth() && !ge.clear_writes_stencil())
        && !(writes_no_color(ge) && !writes_depth(ge))
}

/// Queues a batch of 3D PRIMs (see `can_batch`) as one job: the state
/// worked out once, the vertices of all of them (one stretch of memory)
/// copied. Recorded by `record_batch_vertices`.
#[allow(clippy::too_many_arguments)]
fn queue_batch(
    frame: *mut Frame,
    catalog: &mut Catalog,
    stats: &mut FrameStats,
    palette: &mut LoadedPalette,
    draw_states: &mut DrawStateCache,
    ge: &GeState,
    memory: &mut impl PspMemory,
    calls: Calls,
    queues: &mut Queues,
) {
    let Some(prepared) = prepare(catalog, stats, palette, draw_states, ge) else {
        // The frame is full (counted once); the other PRIMs find the same.
        let mut room = [const { core::mem::MaybeUninit::uninit() }; MAX_PRIM_BATCH];
        for &call in &one_by_one(&calls, ge, &mut room)[1..] {
            queue_draw(frame, catalog, stats, palette, draw_states, ge, memory, core::slice::from_ref(&call), queues);
        }
        return;
    };
    count_approximations(stats, prepared.approximations, calls.len() as u32);
    sample_texture(catalog, stats, memory, queues, &prepared);
    let format = ge.vertex_format();
    let previous = crate::phase::enter(crate::phase::TRANSFORM);
    let transform = draw_states.transforms.get_with_generation(ge, format);
    crate::phase::leave(previous);
    let refused = match queues.write_direct(frame, stats, memory, palette, (&prepared, ge, transform.0), &calls) {
        Ok(()) => return,
        Err(refused) => refused,
    };
    let mut room = [const { core::mem::MaybeUninit::uninit() }; MAX_PRIM_BATCH];
    let calls = one_by_one(&calls, ge, &mut room);
    let vertices = calls.iter().map(|call| call.count).sum::<u32>() * ge.vertex_layout().size;
    let stream = &mut *queues.stream;
    let raw = goes_raw(&prepared, transform.0.lighting(), format);
    let draw = QueuedDraw {
        kind: JobKind::Batch,
        prepared,
        material_color: ge.material_color(),
        format: format.0,
        calls,
        transform: Some(transform),
        memory: [(calls[0].vertex_address, vertices), (0, 0)],
        hash_vertices: !raw,
        zero_copy_vertices: raw && crate::raw_arena::zero_copy_taken(calls[0].vertex_address, vertices, format),
        index_bounds: None,
        palette: palette.take_unstored_in(frame, stats),
        given_palette: palette.given_words(),
        segment: queues.builder.as_deref_mut().map_or(0, |builder| builder.fallback_segment()),
        refused,
    };
    if crate::bench::experiment(crate::bench::SKIP_QUEUE) {
        return;
    }
    let previous = crate::phase::enter(crate::phase::QUEUE);
    let queue_started = crate::cycles::start(crate::cycles::QUEUE);
    stream.queue(frame, stats, memory, draw);
    crate::cycles::add(crate::cycles::QUEUE, queue_started);
    crate::phase::leave(previous);
}

/// `calls` as the recorder takes them, each PRIM with its address (a batch's
/// written into `room`).
#[inline(never)]
fn one_by_one<'r>(calls: &Calls<'r>, ge: &GeState, room: &'r mut [core::mem::MaybeUninit<PrimCall>; MAX_PRIM_BATCH]) -> &'r [PrimCall] {
    match *calls {
        Calls::Prims(calls) => calls,
        Calls::Batch(batch, address) => {
            let mut len = 0;
            for (slot, call) in room.iter_mut().zip(batch.calls((address, ge.index_address), (ge.vertex_layout().size, 0))) {
                slot.write(call);
                len += 1;
            }
            // Safe: the loop wrote the first `len`.
            unsafe { core::slice::from_raw_parts(room.as_ptr() as *const PrimCall, len) }
        }
    }
}

/// Queues one PRIM, or a batch of indexed ones (`can_batch_indexed`): the
/// state worked out once, the memory of the vertices (and indices) copied.
/// Recorded by `record_vertices`, PRIM by PRIM.
#[allow(clippy::too_many_arguments)]
fn queue_draw(
    frame: *mut Frame,
    catalog: &mut Catalog,
    stats: &mut FrameStats,
    palette: &mut LoadedPalette,
    draw_states: &mut DrawStateCache,
    ge: &GeState,
    memory: &mut impl PspMemory,
    calls: &[PrimCall],
    queues: &mut Queues,
) {
    let call = calls[0];
    // Points and lines: drawn on the CPU path (`record_lines`), or left out
    // with `line::LINES` off. Also left out: textured ones without texture
    // coordinates, which take the last ones an earlier draw read (the GE's
    // carry, `VertexFormat::has_texcoords`; KB's speech bubble outlines
    // sample the frame being drawn that way).
    let carried_uv = ge.is_texture_enabled() && !ge.is_clear_mode() && !ge.vertex_format().has_texcoords();
    if call.primitive_type < primitive::TRIANGLES && (!crate::line::enabled() || carried_uv) {
        stats.skipped_point_line_draws += 1;
        return;
    }
    if ge.is_clear_mode() && !ge.clear_writes_color() && !ge.clear_writes_depth() && !ge.clear_writes_stencil() {
        return; // clears nothing
    }
    // Draws that change no visible colour only update alpha, stencil or
    // depth, typically to build a mask for later draws. Drawing them would
    // be wrong (Final Fantasy's load screen: white rectangles that only mark
    // the stencil buffer). Those that write depth are kept, drawn so that
    // they keep the colour (MTX Mototrax: depth-only shapes), and so are
    // marks the target's alpha can take (`blend::stencil_mark`).
    if writes_no_color(ge) && !writes_depth(ge) && !(ge.vertex_format().is_through() && blend::stencil_mark(ge).is_some()) {
        stats.color_masked_draws += if ge.vertex_format().is_through() { calls.len() as u32 } else { 1 };
        return;
    }
    let Some(prepared) = prepare(catalog, stats, palette, draw_states, ge) else {
        return;
    };
    count_approximations(stats, prepared.approximations, calls.len() as u32);
    sample_texture(catalog, stats, memory, queues, &prepared);
    let mut refused = None;
    if !ge.vertex_format().is_through() && queues.builder.is_some() {
        let previous = crate::phase::enter(crate::phase::TRANSFORM);
        let (inputs, _) = draw_states.transforms.get_with_generation(ge, ge.vertex_format());
        crate::phase::leave(previous);
        match queues.write_direct(frame, stats, memory, palette, (&prepared, ge, inputs), &Calls::Prims(calls)) {
            Ok(()) => return,
            Err(reason) => refused = reason,
        }
    }
    let stream = &mut *queues.stream;

    // The memory the vertices are in: with an index buffer, the indices (of
    // all the calls: they follow each other) and the vertices from the
    // lowest to the highest index (as PPSSPP's GetIndexBounds; reads find
    // their words by address).
    let format = ge.vertex_format();
    let vertex_size = ge.vertex_layout().size;
    let index_format = format.index_format();
    let mut producer_bounds = None;
    let memory_ranges = if index_format == IndexFormat::None {
        // (Several PRIMs, `can_batch_through`: each one's vertices follow the
        // last one's.)
        let count = calls.iter().map(|call| call.count).sum::<u32>();
        [(call.vertex_address, count * vertex_size), (0, 0)]
    } else {
        let count = calls.iter().map(|call| call.count).sum::<u32>();
        let previous = crate::phase::enter(crate::phase::INDICES);
        let bounds = if crate::bench::experiment(crate::bench::SKIP_HIGHEST_INDEX) {
            Some((0, count.saturating_sub(1)))
        } else {
            index_bounds(memory, index_format, call.index_address, count)
        };
        crate::phase::leave(previous);
        producer_bounds = bounds;
        let vertices = bounds.map_or((call.vertex_address, 0), |(lowest, highest)| {
            (call.vertex_address.wrapping_add(lowest.saturating_mul(vertex_size)), (highest - lowest + 1).saturating_mul(vertex_size))
        });
        [(call.index_address, count * index_format.size()), vertices]
    };
    let previous = crate::phase::enter(crate::phase::TRANSFORM);
    let transform = (!format.is_through()).then(|| draw_states.transforms.get_with_generation(ge, format));
    crate::phase::leave(previous);
    if crate::bench::experiment(crate::bench::SKIP_QUEUE) {
        return;
    }
    let draw = QueuedDraw {
        kind: JobKind::Single,
        prepared,
        material_color: ge.material_color(),
        format: format.0,
        calls,
        transform,
        memory: memory_ranges,
        // Only runs read the vertex cache (`record_3d_run`: no index buffer),
        // and not those recorded raw.
        hash_vertices: transform.is_some_and(|(inputs, _)| {
            format.index_format() == crate::vertex::IndexFormat::None
                && (call.primitive_type == primitive::RECTANGLES || !goes_raw(&prepared, inputs.lighting(), format))
        }),
        // Single PRIMs are mostly small; their vertices are copied. An
        // indexed batch's vertex span can stay in PSP RAM where its indices
        // will be converted (`record_raw_converted`).
        zero_copy_vertices: transform.is_some_and(|(inputs, _)| {
            index_format != IndexFormat::None
                && crate::raw_arena::INDEXED_DRAWS.load(core::sync::atomic::Ordering::Relaxed)
                && goes_raw(&prepared, inputs.lighting(), format)
                && calls.iter().all(|call| (primitive::TRIANGLES..=primitive::TRIANGLE_FAN).contains(&call.primitive_type))
                && crate::raw_arena::zero_copy_taken(memory_ranges[1].0, memory_ranges[1].1, format)
        }),
        index_bounds: producer_bounds,
        palette: palette.take_unstored_in(frame, stats),
        given_palette: palette.given_words(),
        segment: queues.builder.as_deref_mut().map_or(0, |builder| builder.fallback_segment()),
        refused,
    };
    let previous = crate::phase::enter(crate::phase::QUEUE);
    let queue_started = crate::cycles::start(crate::cycles::QUEUE);
    stream.queue(frame, stats, memory, draw);
    crate::cycles::add(crate::cycles::QUEUE, queue_started);
    crate::phase::leave(previous);
}

/// A BEZIER or SPLINE command (`patch`), on the capture thread: checked,
/// counted against the frame's budget, its control points read, then
/// tessellated here or by the recorder thread (`patch::SPLIT`): here, a
/// tile at a time (`patch::tiles`, `patch::evaluate`), each tile queued as
/// an indexed triangle list in the tiles' vertex format
/// (`patch::curve_format`) read through `patch::CurveMemory`; there, queued
/// as one job with its state and its control points' memory
/// (`record_curve_job`). The same draws either way. Kenka Bancho's yard
/// barrier, the orange glow at the gate, is six of them (2026-11-28): left
/// out before; PPSSPP's SubmitCurve draws them. Lines and points
/// (PATCH_PRIMITIVE) aren't drawn, as for PRIMs; through mode and skinned
/// curves are left out (PPSSPP calls those unusual).
#[allow(clippy::too_many_arguments)]
fn record_curve(
    frame: *mut Frame,
    catalog: &mut Catalog,
    stats: &mut FrameStats,
    (palette, draw_states): (&mut LoadedPalette, &mut DrawStateCache),
    ge: &GeState,
    memory: &mut impl PspMemory,
    command: Command,
    queues: &mut Queues,
    (scratch, memo): (&mut CurveScratch, Option<&mut crate::patch::CurveMemo>),
) {
    use crate::patch::{curve_format, evaluate_after, halves, tiles, vertex_words, CurveJob, CurveMemory, MemoFind, Sampled, Surface, INDEX_BASE, MAX_POINTS, VERTEX_BASE};
    if !crate::patch::CURVES.load(core::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let spline = command.opcode() == op::SPLINE;
    let division = ge.register(op::PATCH_DIVISION);
    let Some(surface) = Surface::of(spline, command.data(), division) else {
        return;
    };
    if ge.register(op::PATCH_PRIMITIVE) & 3 != 0 {
        stats.skipped_point_line_draws += 1;
        return;
    }
    let format = ge.vertex_format();
    let count = (surface.points_u * surface.points_v) as usize;
    if format.is_through() || format.has_weights() || count > MAX_POINTS {
        stats.curves_skipped += 1;
        return;
    }
    if writes_no_color(ge) && !writes_depth(ge) {
        stats.color_masked_draws += 1;
        return;
    }
    // A curve that would take the frame's tessellation past the budget is
    // left out whole (`patch::BUDGET`: a frame recorded too slowly for the
    // game's GE sync is dropped, the picture stands still).
    let cost = surface.cost();
    let budget = crate::patch::BUDGET.load(core::sync::atomic::Ordering::Relaxed);
    if budget != 0 && stats.curve_cost.saturating_add(cost) > budget {
        stats.curves_over_budget += 1;
        return;
    }
    stats.curve_cost += cost;
    // Read here whoever tessellates: an unreadable curve is left out before
    // its state is worked out (the frame's catalog as without the split).
    if !read_control_points(format, ge.vertex_address, ge.index_address, memory, &mut scratch.points[..count]) {
        stats.unreadable_draws += 1;
        stats.last_unreadable_address = ge.vertex_address;
        return;
    }
    let sampled = Sampled {
        normals: format.has_normals() || ge.register(op::LIGHTING_ENABLE) & 1 != 0 || ge.register(op::TEXTURE_MAP_MODE) & 3 == 2,
        colors: format.has_color(),
        texcoords: ge.vertex_layout().texcoord_offset.is_some(),
        facing: ge.register(op::PATCH_FACING) & 1 != 0,
    };
    // The draws' state: the GE's with the tiles' vertex format.
    let tile_format = curve_format(sampled);
    let mut curve_ge = ge.clone();
    curve_ge.set_register(Command(((op::VERTEX_TYPE as u32) << 24) | tile_format.0));
    curve_ge.vertex_address = VERTEX_BASE;
    curve_ge.index_address = INDEX_BASE;
    // A curve the same as one queued before (`patch::MEMO`) goes to the
    // recorder thread, which copies its tiles from that one's room. Only
    // with a recorder thread of its own: the replay keeps them where
    // `patch::SPLIT` puts them.
    let job = CurveJob::new(spline, command.data(), division, sampled, format);
    let mut memo = memo.filter(|_| {
        use core::sync::atomic::Ordering::Relaxed;
        crate::patch::MEMO.load(Relaxed) && crate::patch::RAW_TILES.load(Relaxed)
    });
    let found = match memo.as_deref_mut() {
        Some(memo) => {
            let builder = queues.builder.as_deref();
            let holds = |position: u64, bytes: u32| builder.is_some_and(|builder| builder.raw_holds(position, bytes));
            memo.find(&job, (ge.vertex_address, ge.index_address), &scratch.points[..count], holds)
        }
        None => MemoFind::New,
    };
    // Tessellated here into a raw room (`patch::WALK_RAW`): queued as a job
    // that only writes the tiles' draws. A curve seen the same without a
    // room to copy from gets one either way, there or on the recorder.
    let consumer_thread = queues.stream.has_consumer_thread();
    let walk_raw = crate::patch::walk_raw(consumer_thread);
    let same = consumer_thread
        && match found {
            MemoFind::Copy(_) => true,
            MemoFind::Same => !walk_raw,
            MemoFind::New => false,
        };
    let to_recorder = same || crate::patch::to_recorder(queues.stream.jobs_waiting(), consumer_thread);
    let walk_raw = !to_recorder && walk_raw;
    if to_recorder || walk_raw {
        stats.curves_to_recorder += to_recorder as u32;
        let memo = memo.map(|memo| (memo, found, (ge.vertex_address, ge.index_address)));
        let walk = walk_raw.then_some((&mut *scratch, &surface));
        queue_curve_job(frame, catalog, stats, (palette, draw_states), (ge, &curve_ge), memory, (job, memo, walk), queues);
    } else {
        let words = vertex_words(sampled);
        let mut previous = None;
        for tile in tiles(&surface) {
            let (vertex_count, index_count) =
                evaluate_after(&surface, &scratch.points[..count], sampled, &tile, previous.as_ref(), &mut scratch.vertices, halves(&mut scratch.indices));
            previous = Some(tile);
            let mut curve_memory = CurveMemory {
                inner: &mut *memory,
                vertices: &scratch.vertices[..vertex_count * words],
                indices: &scratch.indices[..index_count.div_ceil(2)],
            };
            let call = PrimCall { primitive_type: primitive::TRIANGLES, count: index_count as u32, vertex_address: VERTEX_BASE, index_address: INDEX_BASE };
            let tile_states = (&mut *palette, &mut *draw_states);
            record_curve_tile(frame, catalog, stats, tile_states, &curve_ge, &mut curve_memory, call, vertex_count as u32, queues);
            stats.curve_draws += 1;
        }
    }
    // The state worked out with the curve's own vertex format isn't the
    // next PRIM's, whatever the state counter says.
    draw_states.forget();
}

/// `record_curve` for the recorder thread: the curve queued as one job
/// (`JobKind::Curve`) with its state (`curve_ge`: the GE's with the tiles'
/// vertex format) and the memory of its control points (and their indices),
/// as an indexed PRIM's (`queue_draw`); `record_curve_job` tessellates it.
#[allow(clippy::too_many_arguments)]
fn queue_curve_job(
    frame: *mut Frame,
    catalog: &mut Catalog,
    stats: &mut FrameStats,
    (palette, draw_states): (&mut LoadedPalette, &mut DrawStateCache),
    (ge, curve_ge): (&GeState, &GeState),
    memory: &mut impl PspMemory,
    (curve, memo, walk): (
        crate::patch::CurveJob,
        Option<(&mut crate::patch::CurveMemo, crate::patch::MemoFind, (u32, u32))>,
        Option<(&mut CurveScratch, &crate::patch::Surface)>,
    ),
    queues: &mut Queues,
) {
    let Some(prepared) = prepare(catalog, stats, palette, draw_states, curve_ge) else {
        return;
    };
    count_approximations(stats, prepared.approximations, 1);
    sample_texture(catalog, stats, memory, queues, &prepared);
    let format = ge.vertex_format();
    let tile_format = curve_ge.vertex_format();
    let sampled = curve.sampled();
    let count = curve.point_count();
    let vertex_size = ge.vertex_layout().size;
    let index_format = format.index_format();
    let memory_ranges = if index_format == IndexFormat::None {
        [(ge.vertex_address, count * vertex_size), (0, 0)]
    } else {
        let bounds = index_bounds(memory, index_format, ge.index_address, count);
        let vertices = bounds.map_or((ge.vertex_address, 0), |(lowest, highest)| {
            (ge.vertex_address.wrapping_add(lowest.saturating_mul(vertex_size)), (highest - lowest + 1).saturating_mul(vertex_size))
        });
        [(ge.index_address, count * index_format.size()), vertices]
    };
    let transform = draw_states.transforms.get_with_generation(curve_ge, tile_format);
    // The tiles raw (`patch::RAW_TILES`): their room in the raw arena and
    // their table entries, taken here where both are written.
    let points_call = PrimCall { primitive_type: primitive::TRIANGLES, count, vertex_address: ge.vertex_address, index_address: ge.index_address };
    let walking = walk.is_some();
    let mut calls = [points_call; 3];
    let mut call_count = 1;
    if crate::patch::RAW_TILES.load(core::sync::atomic::Ordering::Relaxed) {
        let room = (|| {
            let surface = curve.surface()?;
            let colors = raw_colors_if_enabled(&prepared, ge.material_color(), transform.0.lighting(), tile_format)?;
            let bytes = crate::patch::tile_bytes(&surface, sampled);
            let stride = 4 * crate::patch::vertex_words(sampled) as u32;
            if bytes > crate::raw_arena::WINDOW_BYTES {
                return None;
            }
            let builder = queues.builder.as_deref_mut()?;
            builder.curve_room(frame, &mut *queues.stream, &mut *memory, tile_format, transform.0, &colors, (bytes, stride))
        })();
        if let Some((mut room, call)) = room.and_then(|room| room.to_call().map(|call| (room, call))) {
            queues.stream.set_curve_arena(room.base);
            calls[1] = call;
            call_count = 2;
            // Tessellated on this thread (`patch::WALK_RAW`): the tiles
            // into the room now, one after another as the recorder thread
            // writes them; the job only writes their draws.
            if let Some((scratch, surface)) = walk {
                let words = crate::patch::vertex_words(sampled);
                let points = &scratch.points[..count as usize];
                let mut at = room.offset as usize;
                let mut previous = None;
                for tile in crate::patch::tiles(surface) {
                    let indices = crate::patch::halves(&mut scratch.indices);
                    let vertex_count = crate::patch::evaluate_after(surface, points, sampled, &tile, previous.as_ref(), &mut scratch.vertices, indices).0;
                    previous = Some(tile);
                    let bytes = vertex_count * words * 4;
                    // Safe: the room was just reserved for this curve's tiles
                    // (`patch::tile_bytes`) in this frame's arena; nothing else
                    // writes it, the GPU reads it only after the frame.
                    unsafe { core::ptr::copy_nonoverlapping(scratch.vertices.as_ptr() as *const u8, room.base.add(at), bytes) };
                    at += bytes;
                }
                room.written = true;
                stats.curve_walk_raw += 1;
            }
            // The memo's (`patch::MEMO`): the room's id, the earlier room
            // to copy from, and this room for the next one.
            if let Some((memo, found, addresses)) = memo {
                room.room = memo.room_id();
                if let (crate::patch::MemoFind::Copy(source), false) = (found, room.written) {
                    room.source = Some(source);
                    stats.curve_memo_hits += 1;
                }
                memo.note_room(&curve, addresses, &room, curve.surface().map_or(0, |surface| crate::patch::tile_bytes(&surface, sampled)));
            }
            if room.room != 0 || room.written {
                calls[2] = room.memo_call();
                call_count = 3;
            }
        }
    }
    // A job whose tiles are written reads no control points.
    let written = calls[..call_count].get(2).is_some_and(|call| call.index_address & crate::patch::WRITTEN != 0);
    if walking && !written {
        // Not written here after all (no room): the recorder thread
        // tessellates it, as `patch::SPLIT` would have it.
        stats.curves_to_recorder += 1;
    }
    let memory_ranges = if written { [(0, 0), (0, 0)] } else { memory_ranges };
    let draw = QueuedDraw {
        kind: JobKind::Curve(curve),
        prepared,
        material_color: ge.material_color(),
        format: tile_format.0,
        calls: &calls[..call_count],
        transform: Some(transform),
        memory: memory_ranges,
        hash_vertices: false,
        zero_copy_vertices: false,
        index_bounds: None,
        palette: palette.take_unstored_in(frame, stats),
        given_palette: palette.given_words(),
        segment: queues.builder.as_deref_mut().map_or(0, |builder| builder.fallback_segment()),
        refused: None,
    };
    queues.stream.queue(frame, stats, memory, draw);
}

/// One tile of a curve (`record_curve`): `queue_draw`'s work for an indexed
/// triangle list of `vertex_count` vertices.
#[allow(clippy::too_many_arguments)]
fn record_curve_tile(
    frame: *mut Frame,
    catalog: &mut Catalog,
    stats: &mut FrameStats,
    (palette, draw_states): (&mut LoadedPalette, &mut DrawStateCache),
    ge: &GeState,
    memory: &mut impl PspMemory,
    call: PrimCall,
    vertex_count: u32,
    queues: &mut Queues,
) {
    let Some(prepared) = prepare(catalog, stats, palette, draw_states, ge) else {
        return;
    };
    count_approximations(stats, prepared.approximations, 1);
    sample_texture(catalog, stats, memory, queues, &prepared);
    let format = ge.vertex_format();
    let calls = [call];
    let draw = QueuedDraw {
        kind: JobKind::Single,
        prepared,
        material_color: ge.material_color(),
        format: format.0,
        calls: &calls,
        transform: Some(draw_states.transforms.get_with_generation(ge, format)),
        memory: [(call.index_address, 2 * call.count), (call.vertex_address, vertex_count * ge.vertex_layout().size)],
        hash_vertices: false,
        zero_copy_vertices: false,
        index_bounds: Some((0, vertex_count - 1)),
        palette: palette.take_unstored_in(frame, stats),
        given_palette: palette.given_words(),
        segment: queues.builder.as_deref_mut().map_or(0, |builder| builder.fallback_segment()),
        refused: None,
    };
    queues.stream.queue(frame, stats, memory, draw);
}

/// A curve job (`record_curve`), on the recorder thread: its control points
/// read from the job's memory (`call`: their count and addresses), its grid
/// evaluated a tile at a time as the GE does it (`patch::tiles`,
/// `patch::evaluate`), each tile recorded as an indexed triangle list in the
/// tiles' vertex format (the job's), read through `patch::CurveMemory`.
#[allow(clippy::too_many_arguments)]
fn record_curve_job(
    geometry: &mut Geometry,
    stats: &mut FrameStats,
    job: &Job,
    (curve, call, raw): (crate::patch::CurveJob, PrimCall, Option<crate::patch::CurveRaw>),
    mut transform: Option<JobTransform>,
    memory: &mut impl PspMemory,
    (mut cache, scratch): (Option<&mut VertexCache>, &mut CurveScratch),
) {
    use crate::patch::{evaluate_after, halves, tile_bytes, tile_indices, tiles, vertex_words, CurveMemory, INDEX_BASE, MAX_POINTS, VERTEX_BASE};
    let Some(surface) = curve.surface() else {
        return;
    };
    let sampled = curve.sampled();
    // The memo's copy (`patch::MEMO`): the whole room's tiles from an
    // earlier room of the same curve that this thread finished writing.
    let copied = raw.and_then(|room| room.source.map(|source| (room, source))).filter(|&(_, source)| {
        crate::patch::MEMO.load(core::sync::atomic::Ordering::Relaxed) && scratch.is_finished(source.room)
    });
    // Or the capture thread wrote them (`patch::WALK_RAW`).
    let written = raw.is_some_and(|room| room.written);
    if let (Some((room, source)), false) = (copied, written) {
        // Safe: both rooms lie in this frame's arena, the source one written
        // whole by this thread (`CurveScratch::finished`) and still held
        // (the capture thread checked it, `RawArena::holds`: the protection
        // moves only after this frame's jobs), the new one this job's own.
        let bytes = tile_bytes(&surface, sampled) as usize;
        unsafe { core::ptr::copy_nonoverlapping(room.base.add(source.offset as usize) as *const u8, room.base.add(room.offset as usize), bytes) };
        stats.curve_memo_copied += 1;
    }
    let count = (call.count as usize).min(MAX_POINTS);
    let CurveScratch { points, vertices, indices, .. } = &mut *scratch;
    let points = &mut points[..count];
    let copied = copied.is_some() || written;
    if !copied && !read_control_points(curve.points_format(), call.vertex_address, call.index_address, memory, points) {
        stats.unreadable_draws += 1;
        stats.last_unreadable_address = call.vertex_address;
        return;
    }
    let words = vertex_words(sampled);
    let format = VertexFormat(job.format);
    if let Some(room) = raw {
        // The tiles into the room the capture thread reserved, each drawn
        // raw as a triangle list of its vertices' numbers in the window
        // (`FrameBuilder::curve_room`, as `frame_builder::Writer::indexed`).
        let stride = 4 * words as u32;
        let mut at = room.offset;
        let mut previous = None;
        for tile in tiles(&surface) {
            let (vertex_count, index_count) = if copied {
                (tile.vertex_count(), tile_indices(&tile, halves(indices)))
            } else {
                let counts = evaluate_after(&surface, points, sampled, &tile, previous.as_ref(), vertices, halves(indices));
                previous = Some(tile);
                // Safe: the room is this job's, reserved in this frame's arena
                // for all its tiles (`patch::tile_bytes`), written by nothing else.
                unsafe { core::ptr::copy_nonoverlapping(vertices.as_ptr() as *const u8, room.base.add(at as usize), counts.0 * words * 4) };
                counts
            };
            let bytes = (vertex_count * words * 4) as u32;
            let first = (at - room.window) / stride;
            let draw = Draw { first_index: geometry.index_count(), ..job.prepared.draw };
            let Some(out) = geometry.reserve_indices(index_count) else {
                stats.frame_overflows += 1;
                return;
            };
            for (out, &index) in out.iter_mut().zip(halves(indices).iter()) {
                *out = first as u16 + index;
            }
            let draw = Draw {
                transform: room.transform,
                raw_colors: room.colors,
                bones: room.bones,
                vertex_format: format.0 & !crate::frame_builder::INDEX_FORMAT_BITS,
                ..draw
            };
            geometry.finish_raw_listed_draw(draw, room.window, false, 0);
            at += bytes;
            stats.curve_raw_tiles += 1;
            stats.curve_draws += 1;
        }
        scratch.note_finished(room.room);
        return;
    }
    let layout = format.layout();
    let mut previous = None;
    for tile in tiles(&surface) {
        let (vertex_count, index_count) = evaluate_after(&surface, points, sampled, &tile, previous.as_ref(), vertices, halves(indices));
        previous = Some(tile);
        let mut curve_memory = CurveMemory {
            inner: &mut *memory,
            vertices: &vertices[..vertex_count * words],
            indices: &indices[..index_count.div_ceil(2)],
        };
        let call = PrimCall { primitive_type: primitive::TRIANGLES, count: index_count as u32, vertex_address: VERTEX_BASE, index_address: INDEX_BASE };
        let prepared = &job.prepared;
        record_vertices(geometry, stats, &mut curve_memory, format, &layout, transform.as_mut(), prepared, job.material_color, call, cache.as_deref_mut());
        stats.curve_draws += 1;
    }
}

/// `PspMemory::RECORDS_CURVE_JOBS` of `memory`'s type (a constant: the
/// branch it decides is compiled away).
#[inline(always)]
fn records_curve_jobs<M: PspMemory>(_memory: &M) -> bool {
    M::RECORDS_CURVE_JOBS
}

/// The control points of a curve into `points` (as the GE reads them:
/// through the index buffer if `format` has one), scaled to the GE's
/// numbers. False if one can't be read.
fn read_control_points(
    format: VertexFormat,
    vertex_address: u32,
    index_address: u32,
    memory: &mut impl PspMemory,
    points: &mut [crate::patch::ControlPoint],
) -> bool {
    let layout = format.layout();
    let (position_scale, texcoord_scale) = (format.position_scale(), format.texcoord_scale());
    for (n, point) in points.iter_mut().enumerate() {
        let n = n as u32;
        let index = match format.index_format() {
            IndexFormat::None => Some(n),
            IndexFormat::U8 => memory.read_u8(index_address.wrapping_add(n)).map(u32::from),
            IndexFormat::U16 => memory.read_u16(index_address.wrapping_add(2 * n)).map(u32::from),
            IndexFormat::U32 => memory.read_u32(index_address.wrapping_add(4 * n)),
        };
        let address = |index: u32| vertex_address.wrapping_add(index.wrapping_mul(layout.size));
        let Some(vertex) = index.and_then(|index| format.read(memory, address(index), &layout)) else {
            return false;
        };
        *point = crate::patch::ControlPoint {
            position: [vertex.x * position_scale, vertex.y * position_scale, vertex.z * position_scale],
            texcoord: [vertex.u * texcoord_scale, vertex.v * texcoord_scale],
            color: vertex.color.unwrap_or(0).to_le_bytes(),
        };
    }
    true
}

/// The lowest and highest of the `count` indices at `address` (`None`:
/// none readable; indices after the first unreadable one don't count), to
/// know which vertices an indexed draw reads.
///
/// Reads whole words, a chunk at a time (like PPSSPP's GetIndexBounds over
/// a pointer): MTX's race frames have ~100,000 indices, and reading each one
/// through `read_u16` was a noticeable part of the capture thread's time.
fn index_bounds(memory: &mut impl PspMemory, format: IndexFormat, address: u32, count: u32) -> Option<(u32, u32)> {
    const CHUNK_WORDS: usize = 64;
    let index_size = format.size();
    if index_size == 0 || count == 0 {
        return None;
    }
    if address % index_size != 0 {
        // Misaligned indices would straddle words: index by index.
        return bounds_one_by_one(memory, format, address, 0, count);
    }
    let end = address.wrapping_add(count * index_size);
    let mut bounds: Option<(u32, u32)> = None;
    let mut word_address = address & !3;
    let mut words = [0u32; CHUNK_WORDS];
    while word_address < end {
        let chunk = (((end - word_address + 3) / 4) as usize).min(CHUNK_WORDS);
        if memory.read_words(word_address, &mut words[..chunk]).is_none() {
            // Part of it is unreadable: index by index up to that point.
            let first = (word_address.max(address) - address) / index_size;
            let rest = bounds_one_by_one(memory, format, address, first, count);
            return match (bounds, rest) {
                (Some(a), Some(b)) => Some(widen(widen(a, b.0), b.1)),
                _ => bounds.or(rest),
            };
        }
        for (number, &word) in words[..chunk].iter().enumerate() {
            let at = word_address + 4 * number as u32;
            let mut offset = 0;
            while offset < 4 {
                let index_at = at + offset;
                if index_at >= address && index_at < end {
                    let value = (word >> (8 * offset)) & if index_size == 4 { u32::MAX } else { (1 << (8 * index_size)) - 1 };
                    bounds = Some(bounds.map_or((value, value), |bounds| widen(bounds, value)));
                }
                offset += index_size;
            }
        }
        word_address += 4 * chunk as u32;
    }
    bounds
}

pub(crate) fn widen((low, high): (u32, u32), value: u32) -> (u32, u32) {
    (low.min(value), high.max(value))
}

/// `index_bounds` index by index, from index `first`, up to the first
/// unreadable one.
fn bounds_one_by_one(memory: &mut impl PspMemory, format: IndexFormat, address: u32, first: u32, count: u32) -> Option<(u32, u32)> {
    let size = format.size();
    (first..count)
        .map_while(|n| read_index(memory, format, address + n * size))
        .fold(None, |bounds, value| Some(bounds.map_or((value, value), |bounds| widen(bounds, value))))
}

fn read_index(memory: &mut impl PspMemory, format: IndexFormat, at: u32) -> Option<u32> {
    match format {
        IndexFormat::U8 => memory.read_u8(at).map(u32::from),
        IndexFormat::U16 => memory.read_u16(at).map(u32::from),
        _ => memory.read_u32(at),
    }
}

/// Records a queued job's vertices into the geometry (the second half of
/// recording a draw, see `draw_stream`). `memory` holds the job's copied
/// memory (or, for a job too big to queue, PSP memory itself).
/// `run_job_now`, measured (`cycles::JOBS`).
/// Stores the words of a palette the job's draw placed in the frame
/// (`LoadedPalette`): copied with the job's memory (the copier read them),
/// or read now where the job reads PSP memory directly. Zeros if they
/// can't be read.
fn store_palette(geometry: &mut Geometry, fill: PaletteFill, memory: &mut impl PspMemory) {
    let count = (fill.place.word_count as usize).min(MAX_PALETTE_WORDS);
    if let Some(words) = memory.borrow_words(fill.address, count) {
        geometry.fill_palette(fill.place, words);
        return;
    }
    let mut words = [0u32; MAX_PALETTE_WORDS];
    let mut readable = count;
    if memory.read_words(fill.address, &mut words[..count]).is_none() {
        // Partly unreadable: what can be read, up to the first word that can't.
        readable = (0..count)
            .take_while(|&index| memory.read_u32(fill.address + 4 * index as u32).map(|word| words[index] = word).is_some())
            .count();
    }
    geometry.fill_palette(fill.place, &words[..readable]);
}

/// A 3D job's transform: its inputs, which is all a raw draw needs
/// (`raw_blocks`: the vertex program multiplies), and the CPU's `Transform`,
/// worked out from them only for draws decoded on the CPU (`built`).
pub(crate) struct JobTransform<'a> {
    pub inputs: &'a TransformInputs,
    builder: &'a mut TransformBuilder,
    /// Why the capture thread's builder turned the job's draw down
    /// (`QueuedDraw::refused`), for `fallback_reason`.
    pub refused: Option<usize>,
}

impl<'a> JobTransform<'a> {
    pub(crate) fn new(inputs: &'a TransformInputs, builder: &'a mut TransformBuilder, refused: Option<usize>) -> Self {
        JobTransform { inputs, builder, refused }
    }

    /// The CPU's transform (`TransformBuilder::build`: redone only where the
    /// inputs changed since the last one built).
    fn built(&mut self) -> &Transform {
        let building = crate::phase::recorder::enter(crate::phase::recorder::TRANSFORM);
        let transform = self.builder.build(self.inputs);
        crate::phase::recorder::leave(building);
        transform
    }
}

pub(crate) fn run_job(
    geometry: &mut Geometry,
    stats: &mut FrameStats,
    job: &Job,
    calls: &[PrimCall],
    transform: Option<JobTransform>,
    memory: &mut impl PspMemory,
    (cache, curves): (Option<&mut VertexCache>, &mut CurveScratch),
) {
    let started = crate::cycles::start(crate::cycles::JOBS);
    run_job_now(geometry, stats, job, calls, transform, memory, (cache, curves));
    crate::cycles::add(crate::cycles::JOBS, started);
}

fn run_job_now(
    geometry: &mut Geometry,
    stats: &mut FrameStats,
    job: &Job,
    calls: &[PrimCall],
    mut transform: Option<JobTransform>,
    memory: &mut impl PspMemory,
    (mut cache, curves): (Option<&mut VertexCache>, &mut CurveScratch),
) {
    if let Some(fill) = job.palette {
        let previous = crate::phase::recorder::enter(crate::phase::recorder::PALETTE);
        store_palette(geometry, fill, memory);
        crate::phase::recorder::leave(previous);
    }
    if job.kind == JobKind::Palette {
        return;
    }
    if let (JobKind::Curve(curve), Some(&call)) = (job.kind, calls.first()) {
        let raw = calls.get(1).map(|&room| crate::patch::CurveRaw::from_calls(room, calls.get(2).copied(), curves.arena)).filter(|room| !room.base.is_null());
        // Curve jobs come only from the queue (`record_curve` never sends one
        // down `DrawStream::queue`'s synchronous path: a few KB of control
        // points), so only its copies need the tessellation built.
        if records_curve_jobs(memory) {
            let previous = crate::phase::recorder::enter(crate::phase::recorder::CPU_DECODE);
            record_curve_job(geometry, stats, job, (curve, call, raw), transform, memory, (cache, curves));
            crate::phase::recorder::leave(previous);
        } else {
            debug_assert!(false, "a curve job recorded from the producer's memory");
        }
        return;
    }
    let format = VertexFormat(job.format);
    let layout = format.layout();
    if let Some(transform) = transform.as_mut() {
        let state = (&job.prepared, job.material_color);
        if record_texgen_calls(geometry, stats, memory, (format, &layout), transform, state, calls, cache.as_deref_mut()) {
            return;
        }
    }
    if transform.is_none() && record_through_calls(geometry, stats, memory, (format, &layout), (&job.prepared, job.material_color), calls) {
        return;
    }
    match (job.kind, transform.as_mut()) {
        (JobKind::Batch, Some(transform)) => record_batch_vertices(
            geometry,
            stats,
            memory,
            format,
            &layout,
            transform,
            &job.prepared,
            job.material_color,
            calls,
            cache,
        ),
        (_, mut transform) => {
            if let Some(transform) = transform.as_deref() {
                let indexed = (&job.prepared, job.material_color, job.index_bounds);
                if record_raw_indexed(geometry, memory, format, &layout, transform.inputs, indexed, calls, cache.as_deref_mut()) {
                    return;
                }
            }
            for &call in calls {
                record_vertices(
                    geometry,
                    stats,
                    memory,
                    format,
                    &layout,
                    transform.as_deref_mut(),
                    &job.prepared,
                    job.material_color,
                    call,
                    cache.as_deref_mut(),
                );
            }
        }
    }
}

/// Indexed 3D PRIMs (a job of one PRIM or of several, `can_batch_indexed`)
/// as one raw draw for the GPU (`record_raw_run`). False (nothing recorded)
/// where they can't go raw: the CPU path then records them PRIM by PRIM.
/// Monster Hunter Freedom draws everything indexed: on the CPU path a
/// village frame (~41,000 vertices) kept the recorder busy ~150 ms.
#[allow(clippy::too_many_arguments)]
fn record_raw_indexed(
    geometry: &mut Geometry,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    inputs: &TransformInputs,
    (prepared, material_color, bounds): (&Prepared, u32, Option<(u32, u32)>),
    calls: &[PrimCall],
    cache: Option<&mut VertexCache>,
) -> bool {
    if format.index_format() == IndexFormat::None
        || format.is_through()
        || !calls.iter().all(|call| (primitive::TRIANGLES..=primitive::TRIANGLE_FAN).contains(&call.primitive_type))
    {
        return false;
    }
    let Some(fields) = raw_colors_if_enabled(prepared, material_color, inputs.lighting(), format) else {
        return false;
    };
    let draw = Draw { first_vertex: geometry.vertex_count(), first_index: geometry.index_count(), ..prepared.draw };
    record_raw_draw(geometry, memory, format, layout, inputs, (calls, bounds), &fields, cache, draw)
}

/// A batch's vertices: chunks of up to RUN_VERTICES vertices read, decoded
/// and transformed in one run each and drawn as one draw. A chunk
/// `record_3d_run` doesn't take (a vertex behind the near plane, unreadable
/// data, the geometry full) goes through `record_vertices` PRIM by PRIM, so
/// the outcome is what the PRIMs one by one would give.
#[allow(clippy::too_many_arguments)]
fn record_batch_vertices(
    geometry: &mut Geometry,
    stats: &mut FrameStats,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    job_transform: &mut JobTransform,
    prepared: &Prepared,
    material_color: u32,
    calls: &[PrimCall],
    mut cache: Option<&mut VertexCache>,
) {
    let color_of = RunColor { prepared, material_color };
    let colors = prepared.color_key(material_color);
    // Raw PSP vertices for the GPU (`raw_arena`), where the draw allows it.
    let inputs = job_transform.inputs;
    let raw_colors = raw_colors_if_enabled(prepared, material_color, inputs.lighting(), format);
    let mut start = 0;
    while start < calls.len() {
        let mut end = start + 1;
        let mut vertices = calls[start].count as usize;
        while end < calls.len() && vertices + calls[end].count as usize <= RUN_VERTICES {
            vertices += calls[end].count as usize;
            end += 1;
        }
        let chunk = &calls[start..end];
        let mut draw = Draw { first_vertex: geometry.vertex_count(), first_index: geometry.index_count(), ..prepared.draw };
        if let Some(fields) = raw_colors.as_ref() {
            if record_raw_draw(geometry, memory, format, layout, inputs, (chunk, None), fields, cache.as_deref_mut(), draw) {
                start = end;
                continue;
            }
        }
        let raw = cache.as_deref().and_then(|cache| cache.raw.as_ref());
        let reason = fallback_reason(prepared, Some(inputs), format, chunk[0].primitive_type, raw, job_transform.refused);
        let gpu = GpuRun { wanted: prepared.gpu_transform, cache: cache.as_deref_mut(), colors, lighting: prepared.gpu_lighting() };
        let transform = job_transform.built();
        let previous = crate::phase::recorder::enter(crate::phase::recorder::CPU_DECODE);
        // Texgen draws: per PRIM below (`record_vertices_now`'s corner path).
        let run = if prepared.texgen.is_some() {
            Run::NotHandled
        } else {
            record_3d_run(geometry, memory, format, layout, transform, chunk, draw.first_vertex, color_of, gpu)
        };
        crate::phase::recorder::leave(previous);
        match run {
            Run::Recorded { transform, cached } => {
                // (Chunks the run path turns down are counted PRIM by PRIM
                // in `record_vertices_now`.)
                count_fallback(stats, reason, chunk.len() as u32, chunk.iter().map(|call| call.count).sum());
                draw.transform = transform;
                draw.flags |= draw_flags::INDEX_RUNS;
                if let Some(window) = cached {
                    geometry.finish_cached_draw(draw, window);
                } else {
                    geometry.finish_draw(draw);
                }
            }
            Run::FrameFull | Run::NotHandled => {
                geometry.undo_draw(&draw);
                for &call in chunk {
                    record_vertices(
                        geometry,
                        stats,
                        memory,
                        format,
                        layout,
                        Some(&mut *job_transform),
                        prepared,
                        material_color,
                        call,
                        cache.as_deref_mut(),
                    );
                }
            }
        }
        start = end;
    }
}

/// What a draw's GE state says before its vertices are read (`prepare`).
#[derive(Clone, Copy)]
pub(crate) struct Prepared {
    /// The draw without its vertex and index ranges and the RECTANGLES flag.
    pub draw: Draw,
    /// Approximations to count for every PRIM drawn with it (`approx` mask).
    approximations: u32,
    /// Through mode: 1 / texture size (texel coordinates to 0..1); 3D: 1.
    texel_scale: (f32, f32),
    /// The vertex alpha counts (blending, or a clear writing the stencil):
    /// otherwise vertices are made opaque.
    blending: bool,
    /// Source factor "fixed colour": multiplied into the colours instead.
    source_scale: Option<u32>,
    /// Doubled source alpha factors: the vertex alpha is doubled instead.
    double_source_alpha: bool,
    /// The colours' RGB made 255 (`blend::Blend::source_white`: logic ops),
    /// or with `mark` the mark's colour.
    source_white: bool,
    /// The draw only marks the stencil (`source_white` is set too: the one
    /// check in `frame_color`).
    mark: Option<blend::StencilMark>,
    /// The colours' RGB times 2 x their alpha (`blend::Blend::source_doubled`).
    source_doubled: bool,
    /// TEXTURE_FUNCTION bits 0..3, and whether the texture alpha is used.
    function: u32,
    uses_texture_alpha: bool,
    /// The GPU transforms this draw's vertices where the fast path can
    /// (`DrawStateCache::gpu_transform`; textured 3D draws only, so far).
    gpu_transform: bool,
    /// An untextured 3D draw that may go raw (`RAW_UNTEXTURED`, `needs_raw`):
    /// only as raw vertices, never the GPU-transform runs (the display draws
    /// those textured only); else the CPU route.
    raw_colored: bool,
    /// Lit 3D draws without lights: their colours (`AmbientLighting`).
    ambient_lighting: Option<AmbientLighting>,
    /// Generated texture coordinates (TEXTURE_MAP_MODE 1, `Texgen`): the
    /// draw takes neither the GPU transform nor the run path, and the
    /// per-corner path sets each vertex's u, v from it.
    texgen: Option<Texgen>,
    /// Lit with lights, but the texture replaces the lit colour, alpha too
    /// (`LIT_REPLACE_RAW`): raw as an unlit draw.
    lighting_unused: bool,
}

/// The colour of a lit 3D vertex when no light is on (MTX's whole world,
/// ~8,100 PRIMs per race frame): the GE's lighting reduces to the material
/// emission plus the global ambient light times the material's ambient
/// colour, which is the vertex colour when MATERIAL_UPDATE says so. Per
/// channel, alpha too, rounded as PPSSPP's software lighting does it
/// (GPU/Software/Lighting.cpp, `ProcessSIMD`: factors 2c + 1, product
/// >> 10, clamped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AmbientLighting {
    /// AMBIENT_COLOR | AMBIENT_ALPHA << 24.
    ambient: u32,
    /// MATERIAL_EMISSIVE (RGB; adds nothing to alpha).
    emissive: u32,
    /// MATERIAL_UPDATE bit 0: the vertex colour is the material's ambient.
    vertex_ambient: bool,
    /// MATERIAL_AMBIENT | MATERIAL_ALPHA << 24, for vertices without a
    /// colour or when the vertex colour isn't used.
    material: u32,
}

impl AmbientLighting {
    /// For a 3D draw with the current GE state: `Some` if it is lit with
    /// no light on.
    fn of(ge: &GeState) -> Option<AmbientLighting> {
        let lit = ge.register(op::LIGHTING_ENABLE) & 1 != 0;
        let any_light = (0..4).any(|light| ge.register(op::LIGHT_ENABLE_0 + light) & 1 != 0);
        (lit && !any_light).then(|| AmbientLighting {
            ambient: (ge.register(op::AMBIENT_COLOR) & 0x00FF_FFFF) | (ge.register(op::AMBIENT_ALPHA) & 0xFF) << 24,
            emissive: ge.register(op::MATERIAL_EMISSIVE) & 0x00FF_FFFF,
            vertex_ambient: ge.register(op::MATERIAL_UPDATE) & 1 != 0,
            material: ge.material_color(),
        })
    }

    /// The lit colour of a vertex with colour `vertex` (`None`: none).
    fn color(&self, vertex: Option<u32>) -> u32 {
        let material = match vertex {
            Some(color) if self.vertex_ambient => color,
            _ => self.material,
        };
        let mut lit = 0;
        for shift in [0, 8, 16, 24] {
            let channel = |word: u32| (word >> shift) & 0xFF;
            let ambient = ((2 * channel(material) + 1) * (2 * channel(self.ambient) + 1)) >> 10;
            lit |= (ambient + channel(self.emissive)).min(255) << shift;
        }
        lit
    }
}

impl Prepared {
    /// A vertex's colour before `frame_color`: its own (`None`: none) or
    /// the material colour, lit if the draw is (`AmbientLighting`).
    #[inline]
    fn base_color(&self, vertex: Option<u32>, material_color: u32) -> u32 {
        match &self.ambient_lighting {
            Some(lighting) => lighting.color(vertex),
            None => vertex.unwrap_or(material_color),
        }
    }

    pub(crate) const EMPTY: Prepared = Prepared {
        draw: crate::draw_stream::EMPTY_DRAW,
        approximations: 0,
        texel_scale: (1.0, 1.0),
        blending: false,
        source_scale: None,
        double_source_alpha: false,
        source_white: false,
        mark: None,
        source_doubled: false,
        function: 0,
        uses_texture_alpha: false,
        gpu_transform: false,
        raw_colored: false,
        ambient_lighting: None,
        texgen: None,
        lighting_unused: false,
    };

    /// Whether the GPU may light this draw's lit vertices (nativeres_3d_v.cg):
    /// `Some(opaque)` if it gets the GPU transform and `frame_color` does
    /// nothing to their colour but, for unblended draws, make it opaque
    /// (`GpuLights::material_diffuse` a). Others are lit on the CPU.
    fn gpu_lighting(&self) -> Option<bool> {
        let textured = self.draw.flags & draw_flags::TEXTURED != 0;
        let plain = self.source_scale.is_none()
            && !self.double_source_alpha
            && !self.source_white
            && !self.source_doubled
            && (!textured || self.function == TEXTURE_FUNCTION_MODULATE);
        (self.gpu_transform && plain).then_some(!self.blending)
    }

    /// Identifies how `frame_color` turns a vertex colour (with this
    /// material colour) into the stored one (`vertex_cache::RunKey`).
    fn color_key(&self, material_color: u32) -> u32 {
        let textured = self.draw.flags & draw_flags::TEXTURED != 0;
        let lighting = self.ambient_lighting;
        let bits = [
            material_color,
            self.function,
            textured as u32
                | (self.blending as u32) << 1
                | (self.double_source_alpha as u32) << 2
                | (self.uses_texture_alpha as u32) << 3
                | (self.source_white as u32) << 4
                | (self.source_doubled as u32) << 5,
            self.source_scale.map_or(0, |scale| scale | 1 << 31),
            lighting.map_or(0, |lighting| lighting.ambient),
            lighting.map_or(0, |lighting| lighting.emissive | (lighting.vertex_ambient as u32) << 31 | 1 << 30),
            lighting.map_or(0, |lighting| lighting.material),
        ];
        bits.iter().fold(0x811C_9DC5u32, |hash, &word| (hash ^ word).wrapping_mul(0x0100_0193))
    }

    /// The colour a vertex ends up with: for textured draws the colour the
    /// texture is multiplied with.
    #[inline]
    fn frame_color(&self, color: u32) -> u32 {
        let textured = self.draw.flags & draw_flags::TEXTURED != 0;
        let color = if self.blending { color } else { opaque(color) }; // unblended: written as is, alpha doesn't matter
        let color = if self.double_source_alpha { double_alpha(color) } else { color };
        let color = match self.function {
            // Replace: the texture colour as is. Its alpha too, unless the
            // texture alpha is switched off; then the vertex alpha is used.
            TEXTURE_FUNCTION_REPLACE if textured && self.uses_texture_alpha => 0xFFFF_FFFF,
            TEXTURE_FUNCTION_REPLACE if textured => 0x00FF_FFFF | (color & 0xFF00_0000),
            _ => color,
        };
        let color = match self.source_scale {
            Some(scale) => scale_color(color, scale),
            None => color,
        };
        let color = if self.source_doubled { times_double_alpha(color) } else { color };
        match self.mark {
            _ if !self.source_white => color,
            None => color | 0x00FF_FFFF,
            Some(mark) => mark.color(color),
        }
    }
}

/// Works out the state part of a draw (reusing the last draw's when the
/// GE state is the same, see `DrawStateCache`). `None` if the draw can't be
/// recorded (the frame is full).
fn prepare(
    catalog: &mut Catalog,
    stats: &mut FrameStats,
    palette: &mut LoadedPalette,
    draw_states: &mut DrawStateCache,
    ge: &GeState,
) -> Option<Prepared> {
    let previous = crate::phase::enter(crate::phase::PREPARE);
    let started = crate::cycles::start(crate::cycles::PREPARE);
    let prepared = prepare_now(catalog, stats, palette, draw_states, ge);
    crate::cycles::add(crate::cycles::PREPARE, started);
    crate::phase::leave(previous);
    prepared
}

fn prepare_now(
    catalog: &mut Catalog,
    stats: &mut FrameStats,
    palette: &mut LoadedPalette,
    draw_states: &mut DrawStateCache,
    ge: &GeState,
) -> Option<Prepared> {
    // Most draws have the same state as the one before (FF1's menu: 94%).
    let keep = crate::bench::experiment(crate::bench::SKIP_STATE_WORK) && draw_states.state.is_some();
    if !keep && !draw_states.fits(ge, palette, catalog) {
        let Some(state) = work_out_draw_state(catalog, stats, palette, ge) else {
            draw_states.forget();
            return None;
        };
        draw_states.store(state, ge, palette);
    }
    let state = draw_states.state?;
    let mut draw = state.draw;
    let mut approximations = state.approximations;
    let textured = draw.flags & draw_flags::TEXTURED != 0;

    // Textured draws: how the texture is combined with the vertex colour.
    let texture_function = ge.register(op::TEXTURE_FUNCTION);
    let function = texture_function & 7;
    let uses_texture_alpha = texture_function & (1 << 8) != 0;
    if textured {
        if texture_function & (1 << 16) != 0 {
            draw.flags |= draw_flags::DOUBLE_COLOR;
        }
        if !(function == TEXTURE_FUNCTION_MODULATE || function == TEXTURE_FUNCTION_REPLACE) {
            approximations |= approx::TEXTURE_FUNCTION;
        }
    }

    // 3D: transformed to screen pixels, texture coordinates already
    // fractions of the texture (through mode has texels).
    let format = ge.vertex_format();
    let texel_scale = if format.is_through() { state.texel_scale } else { (1.0, 1.0) };
    let mut ambient_lighting = None;
    let mut lit_with_lights = false;
    let mut lighting_unused = false;
    let texgen = if textured && !format.is_through() { Texgen::of(ge, format) } else { None };
    if !format.is_through() && !crate::bench::experiment(crate::bench::SKIP_TRANSFORM_LOOKUP) {
        let transform = draw_states.transforms.get(ge, format);
        if transform.has_fog() {
            draw.flags |= draw_flags::FOG;
            draw.fog_color = ge.register(op::FOG_COLOR) & 0x00FF_FFFF;
            if !textured {
                approximations |= approx::UNTEXTURED_FOG;
            }
        }
        // Lit without lights: `AmbientLighting`; with lights: the
        // transform's `Lights`, approximated only where the GE would add a
        // separate specular colour after texturing.
        // (Lit with lights while `LIGHTS_ON` switched them off: drawn
        // unlit, counted.)
        ambient_lighting = AmbientLighting::of(ge);
        let lit = ge.register(op::LIGHTING_ENABLE) & 1 != 0;
        // Separate specular: exact where the GPU lights the draw (its
        // shader adds the specular part after texturing) and for untextured
        // draws (clamped parts added, the same as clamping the sum).
        // Texgen: raw only where the raw program's texture coordinates do
        // it (`Texgen::goes_raw`), else the CPU route (texgen_run.rs); its
        // draws never take the GPU transform runs (`record_3d_run`).
        lit_with_lights = transform.lighting().is_some();
        // The separate specular colour is added after the texture.
        lighting_unused = textured
            && function == TEXTURE_FUNCTION_REPLACE
            && uses_texture_alpha
            && transform.lighting().is_some_and(|lights| !lights.approximated())
            && LIT_REPLACE_RAW.load(core::sync::atomic::Ordering::Relaxed);
        let raw_texgen = texgen.is_none_or(|texgen| texgen.goes_raw(format, lit_with_lights));
        let gpu_lit = draw_states.gpu_transform && textured && !format.is_through() && raw_texgen;
        match transform.lighting() {
            Some(lights) if lights.approximated() && textured && !(gpu_lit && lights.raw_ready(format)) => {
                approximations |= approx::SEPARATE_SPECULAR
            }
            None if lit && ambient_lighting.is_none() => approximations |= approx::LIGHTS_LEFT_OUT,
            _ => {}
        }
        // Texgen: exact for mode 1 (`Texgen`; projective ones divide per
        // pixel with `transform::PROJECTIVE_PER_PIXEL`, else per corner);
        // mode 2 (shade mapping) not done yet.
        let per_pixel = crate::transform::PROJECTIVE_PER_PIXEL.load(core::sync::atomic::Ordering::Relaxed);
        if textured && ge.register(op::TEXTURE_MAP_MODE) & 3 != 0 && texgen.is_none_or(|texgen| texgen.projective && !per_pixel) {
            approximations |= approx::TEXGEN;
        }
    }

    Some(Prepared {
        draw,
        approximations,
        texel_scale,
        blending: state.blending,
        source_scale: state.source_scale,
        double_source_alpha: state.double_source_alpha,
        source_white: state.source_white,
        mark: state.mark,
        source_doubled: state.source_doubled,
        function,
        uses_texture_alpha,
        gpu_transform: draw_states.gpu_transform
            && textured
            && !format.is_through()
            && texgen.is_none_or(|texgen| texgen.goes_raw(format, lit_with_lights)),
        raw_colored: draw_states.gpu_transform
            && !textured
            && !format.is_through()
            && !lit_with_lights
            && needs_raw(&draw)
            && RAW_UNTEXTURED.load(core::sync::atomic::Ordering::Relaxed),
        ambient_lighting,
        texgen,
        lighting_unused,
    })
}

/// `record_vertices_now`, measured whole (`cycles::GENERAL`).
#[allow(clippy::too_many_arguments)]
fn record_vertices(
    geometry: &mut Geometry,
    stats: &mut FrameStats,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    transform: Option<&mut JobTransform>,
    prepared: &Prepared,
    material_color: u32,
    call: PrimCall,
    cache: Option<&mut VertexCache>,
) {
    let started = crate::cycles::start(crate::cycles::GENERAL);
    record_vertices_now(geometry, stats, memory, format, layout, transform, prepared, material_color, call, cache);
    crate::cycles::add(crate::cycles::GENERAL, started);
}

/// Records one PRIM's vertices (its state worked out already, `queue_draw`).
#[allow(clippy::too_many_arguments)]
fn record_vertices_now(
    geometry: &mut Geometry,
    stats: &mut FrameStats,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    transform: Option<&mut JobTransform>,
    prepared: &Prepared,
    material_color: u32,
    call: PrimCall,
    mut cache: Option<&mut VertexCache>,
) {
    let PrimCall { primitive_type, count, .. } = call;
    let mut draw = Draw { first_vertex: geometry.vertex_count(), first_index: geometry.index_count(), ..prepared.draw };
    let inputs = transform.as_ref().map(|transform| transform.inputs);
    if primitive_type == primitive::RECTANGLES {
        // Rectangles are never culled (PPSSPP: no cull for GE_PRIM_RECTANGLES).
        draw.flags = (draw.flags | draw_flags::RECTANGLES) & !(draw_flags::CULL | draw_flags::CULL_CCW);
        // 3D: raw sprites for the GPU where the draw allows it.
        if let Some(inputs) = inputs {
            if record_raw_sprites(geometry, memory, format, layout, inputs, prepared, material_color, call, cache.as_deref_mut(), draw) {
                return;
            }
        }
    } else if let (Some(inputs), IndexFormat::None, true) = (inputs, format.index_format(), primitive_type >= primitive::TRIANGLES) {
        // Raw PSP vertices for the GPU where the draw allows it, as a
        // batch's runs (MTX: ~440 single PRIMs per race frame).
        if let Some(fields) = raw_colors_if_enabled(prepared, material_color, inputs.lighting(), format) {
            if record_raw_draw(geometry, memory, format, layout, inputs, (&[call], None), &fields, cache.as_deref_mut(), draw) {
                return;
            }
        }
    }
    // Everything below decodes the vertices on the CPU.
    let raw = cache.as_deref().and_then(|cache| cache.raw.as_ref());
    let refused = transform.as_ref().and_then(|transform| transform.refused);
    count_fallback(stats, fallback_reason(prepared, inputs, format, primitive_type, raw, refused), 1, count);
    let transform = transform.map(|transform| transform.built());
    let decoding = crate::phase::recorder::enter(crate::phase::recorder::CPU_DECODE);
    record_on_cpu(geometry, stats, memory, format, layout, transform, prepared, material_color, call, cache, draw);
    crate::phase::recorder::leave(decoding);
}

/// `record_vertices_now`'s CPU half: the vertices decoded (and for 3D
/// transformed, or left to the GPU transform through the vertex cache)
/// into the frame's vertices.
#[allow(clippy::too_many_arguments)]
fn record_on_cpu(
    geometry: &mut Geometry,
    stats: &mut FrameStats,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    transform: Option<&Transform>,
    prepared: &Prepared,
    material_color: u32,
    call: PrimCall,
    cache: Option<&mut VertexCache>,
    mut draw: Draw,
) {
    let PrimCall { primitive_type, count, .. } = call;
    let texel_scale = prepared.texel_scale;
    let first_vertex = draw.first_vertex;

    let frame_color = |color: u32| prepared.frame_color(color);
    let to_frame = |vertex: &Vertex, color: u32, fog: f32, w: f32| FrameVertex {
        x: vertex.x,
        y: vertex.y,
        // The PSP clamps depth to 0..65535 (per pixel; per vertex here).
        z: vertex.z.clamp(0.0, 65535.0) / 65535.0,
        w,
        u: vertex.u * texel_scale.0,
        v: vertex.v * texel_scale.1,
        color: frame_color(color),
        fog,
    };
    let color_of = |vertex: &Vertex| prepared.base_color(vertex.color, material_color);

    // Where the GE rounds the screen positions toward (2D drawn through the
    // matrices, texel_grid `viewport_centre`).
    let linear = draw_flags::TEXTURED | draw_flags::LINEAR_FILTER;
    if let Some(transform) = transform.filter(|_| draw.flags & linear == linear) {
        draw.set_screen_centre(transform.viewport_origin());
    }

    // 3D strips, fans and triangle lists of consecutive vertices: read and
    // transform the whole run at once.
    if let Some(transform) = transform {
        if (primitive::TRIANGLES..=primitive::TRIANGLE_FAN).contains(&primitive_type) && format.index_format() == IndexFormat::None && prepared.texgen.is_none() {
            let run_color = RunColor { prepared, material_color };
            let gpu = GpuRun { wanted: prepared.gpu_transform, cache, colors: prepared.color_key(material_color), lighting: prepared.gpu_lighting() };
            match record_3d_run(geometry, memory, format, layout, transform, &[call], first_vertex, run_color, gpu) {
                Run::Recorded { transform, cached } => {
                    draw.transform = transform;
                    if transform != 0 {
                        draw.vertex_format = 0; // the transform has the centre
                    }
                    draw.flags |= draw_flags::INDEX_RUNS;
                    if let Some(window) = cached {
                        geometry.finish_cached_draw(draw, window);
                    } else {
                        geometry.finish_draw(draw);
                    }
                    stats.long_runs += (count as usize > RUN_VERTICES) as u32;
                    return;
                }
                Run::FrameFull => {
                    geometry.undo_draw(&draw);
                    stats.frame_overflows += 1;
                    return;
                }
                Run::NotHandled => {} // the general path below
            }
        }
    }

    // Lit 3D draws with lights: colours from the normals (`Lights`). Worked
    // out only here: most lit runs took the run path above.
    let lit = transform.and_then(Transform::vertex_lighting);

    // Unskinned texgen draws of consecutive vertices (lit or not, any
    // source): four vertices at a time (`record_texgen_run`),
    // the same vertices and triangles as below. Checking (TEXGEN_RUNS 2):
    // recorded both ways, the results compared (`texgen_check`).
    let mut texgen_check_hash = None;
    if let (Some(transform), Some(texgen)) = (transform, prepared.texgen.as_ref()) {
        let shape = (primitive::TRIANGLES..=primitive::TRIANGLE_FAN).contains(&primitive_type) && format.index_format() == IndexFormat::None;
        let mode = TEXGEN_RUNS.load(core::sync::atomic::Ordering::Relaxed);
        if shape && mode != 0 {
            if let Some(kernel) = transform.texgen_kernel(texgen) {
                let run = TexgenRun::new(kernel, prepared, material_color, lit.as_ref(), *texgen, format, layout, call, first_vertex);
                let started = crate::cycles::start(crate::cycles::TEXGEN_RUN);
                let recorded = record_texgen_run(geometry, memory, run, transform, &color_of, &to_frame, call);
                crate::cycles::add(crate::cycles::TEXGEN_RUN, started);
                match recorded {
                    Some(recorded) if mode == 1 => return finish_on_cpu(geometry, stats, call, &draw, recorded),
                    Some(recorded) => {
                        texgen_check_hash = Some(recorded_hash(geometry, &draw, &recorded));
                        geometry.undo_draw(&draw);
                    }
                    None => geometry.undo_draw(&draw), // the general path below
                }
            }
        }
    }

    // Read the vertices.
    let general_phase = crate::phase::recorder::enter(match prepared.texgen {
        Some(_) => crate::phase::recorder::TEXGEN_GENERAL,
        None => crate::phase::recorder::CPU_DECODE,
    });
    let mut corners = VertexReader::new(format, layout, memory, call.vertex_address, call.index_address);
    let mut screen_corners = CornerCache::new();
    let mut through_corners = ThroughCorners::new();
    // A curve tile (`record_curve`, its vertices served at `patch::VERTEX_BASE`)
    // is an indexed triangle list over a grid: a vertex is a corner of up to
    // six triangles, more than `CornerCache`'s last three remember. Its
    // corners are kept per vertex index (a tile has at most TILE_VERTICES).
    let mut tile_corners = (call.vertex_address == crate::patch::VERTEX_BASE
        && format.index_format() != IndexFormat::None
        && crate::patch::SHARED_CORNERS.load(core::sync::atomic::Ordering::Relaxed))
    .then_some([None::<Corner>; crate::patch::TILE_VERTICES]);

    let range = transform.map(Transform::screen_range);

    let recorded: Result<(), Failure> = match primitive_type {
        primitive::POINTS | primitive::LINES | primitive::LINE_STRIP => {
            draw.flags &= !(draw_flags::CULL | draw_flags::CULL_CCW); // a quad of ours, either winding
            let mut end = |index: u32| -> Result<Option<FrameVertex>, Failure> {
                let vertex = corners.get(index).ok_or(Failure::Unreadable)?;
                let color = match &lit {
                    Some(lighting) => corners.lit_color(index, lighting).ok_or(Failure::Unreadable)?,
                    None => color_of(&vertex),
                };
                Ok(line_end(transform, prepared, &vertex, color))
            };
            let scissor = (draw.scissor_left as i32, draw.scissor_top as i32, draw.scissor_right as i32, draw.scissor_bottom as i32);
            record_lines(geometry, first_vertex, primitive_type, count, scissor, &mut end)
        }
        primitive::RECTANGLES => {
            // Each pair of vertices gives opposite corners; the second
            // vertex's colour is used for the whole rectangle.
            (0..count / 2).try_for_each(|pair| {
                let (Some(a), Some(b)) = (corners.get(pair * 2), corners.get(pair * 2 + 1)) else {
                    return Err(Failure::Unreadable);
                };
                let color = match &lit {
                    Some(lighting) => corners.lit_color(pair * 2 + 1, lighting).ok_or(Failure::Unreadable)?,
                    None => color_of(&b),
                };
                // 3D: both corners on the screen, unless the GE throws the
                // rectangle away (`Transform::rectangle`). It is flat on the
                // screen, so drawn without perspective (w = 1).
                let (a, b) = match transform.as_ref() {
                    None => ((a, 1.0), (b, 1.0)),
                    Some(transform) => match transform.rectangle([&a, &b], color) {
                        Some([a, b]) => (a, b),
                        None => return Ok(()),
                    },
                };
                let (mut a, b) = (to_frame(&a.0, color, a.1, 1.0), to_frame(&b.0, color, b.1, 1.0));
                a.z = b.z; // like the colour, the depth of the second vertex
                let top_right = FrameVertex { x: b.x, u: b.u, ..a };
                let bottom_left = FrameVertex { x: a.x, u: a.u, ..b };
                // Six vertices in order (the display side keeps the filter
                // inside each sprite by looking at its six corners).
                for corner in [a, top_right, bottom_left, top_right, b, bottom_left] {
                    geometry.add_corner(first_vertex, corner).ok_or(Failure::FrameFull)?;
                }
                Ok(())
            })
        }
        _ => (2..count).try_for_each(|i| {
            let indices = match primitive_type {
                primitive::TRIANGLES if i % 3 == 2 => [i - 2, i - 1, i],
                primitive::TRIANGLES => return Ok(()),
                primitive::TRIANGLE_STRIP => crate::frame::strip_triangle(i - 2),
                _ => [0, i - 1, i], // TRIANGLE_FAN
            };
            match transform.as_ref() {
                None => {
                    let made = indices.map(|index| {
                        through_corners.get(index, || corners.get(index).map(|vertex| to_frame(&vertex, color_of(&vertex), 1.0, 1.0)))
                    });
                    let [Some(a), Some(b), Some(c)] = made else {
                        return Err(Failure::Unreadable);
                    };
                    for vertex in [a, b, c] {
                        geometry.add_corner(first_vertex, vertex).ok_or(Failure::FrameFull)?;
                    }
                }
                Some(transform) => {
                    // 3D. Strips and fans share corners between triangles:
                    // each vertex is read, transformed and stored once, and
                    // the triangles refer to it by index.
                    let mut screen = [Corner::Unreadable; 3];
                    for (slot, index) in indices.into_iter().enumerate() {
                        // The corner's place in `tile_corners`, and the corner if made already.
                        let shared = tile_corners.as_ref().and_then(|_| corners.index_of(index)).filter(|&i| (i as usize) < crate::patch::TILE_VERTICES);
                        if let (Some(table), Some(i)) = (tile_corners.as_ref(), shared) {
                            if let Some(made) = table[i as usize] {
                                screen[slot] = made;
                                stats.curve_corners_shared += 1;
                                continue;
                            }
                        }
                        let mut make = |index: u32, corners: &mut VertexReader<'_, _>| {
                            // The fast path, straight from the vertex's fields.
                            let (raw, base) = match &lit {
                                None => match corners.get_3d(index) {
                                    Some(raw) => (raw, prepared.base_color(raw.color, material_color)),
                                    None => return Corner::Unreadable,
                                },
                                Some(lighting) => match corners.get_3d_lit(index) {
                                    Some((raw, normal)) => (raw, lighting.color(&raw, normal)),
                                    None => return Corner::Unreadable,
                                },
                            };
                            let color = frame_color(base);
                            match transform.frame_vertex(&raw, color) {
                                Some(vertex) if range.is_some_and(|range| !range.holds(vertex.x, vertex.y)) => Corner::OffRange,
                                Some(mut vertex) => {
                                    if let Some(texgen) = &prepared.texgen {
                                        let normal = if texgen.needs_normal() { corners.get_3d_lit(index).and_then(|(_, normal)| normal) } else { None };
                                        transform.apply_texgen(texgen, &raw, normal, &mut vertex);
                                    }
                                    match geometry.add_vertex(first_vertex, vertex) {
                                        Some(number) => Corner::OnScreen(number),
                                        None => Corner::FrameFull,
                                    }
                                }
                                None => Corner::BehindNearPlane,
                            }
                        };
                        screen[slot] = match (tile_corners.as_mut(), shared) {
                            (Some(table), Some(i)) => *table[i as usize].insert(make(index, &mut corners)),
                            _ => screen_corners.get(index, |index| make(index, &mut corners)),
                        };
                    }
                    if let [Corner::OnScreen(a), Corner::OnScreen(b), Corner::OnScreen(c)] = screen {
                        // All in front of the near plane (the usual case).
                        for number in [a, b, c] {
                            geometry.add_index(number).ok_or(Failure::FrameFull)?;
                        }
                    } else if screen.contains(&Corner::Unreadable) {
                        return Err(Failure::Unreadable);
                    } else if screen.contains(&Corner::FrameFull) {
                        return Err(Failure::FrameFull);
                    } else if screen.contains(&Corner::OffRange) {
                        // Thrown away whole, whatever its other corners (`near_cut`).
                    } else {
                        cut_triangle(geometry, &mut corners, transform, lit.as_ref(), prepared.texgen.as_ref(), indices, &color_of, &to_frame, first_vertex)?;
                    }
                }
            }
            Ok(())
        }),
    };
    crate::phase::recorder::leave(general_phase);
    if let Some(fast) = texgen_check_hash {
        texgen_check(fast, recorded_hash(geometry, &draw, &recorded), geometry.vertex_count() - draw.first_vertex);
    }
    finish_on_cpu(geometry, stats, call, &draw, recorded);
}

/// What a draw recorded (before `finish_on_cpu`): its vertices' bits, its
/// indices and the outcome, hashed (FNV-1a), for `texgen_check`.
fn recorded_hash(geometry: &Geometry, draw: &Draw, recorded: &Result<(), Failure>) -> u32 {
    let outcome = match recorded {
        Ok(()) => 0,
        Err(Failure::Unreadable) => 1,
        Err(Failure::FrameFull) => 2,
    };
    let vertices = geometry.vertices_from(draw.first_vertex).iter().flat_map(|v| [v.x, v.y, v.z, v.w, v.u, v.v, f32::from_bits(v.color), v.fog].map(f32::to_bits));
    let indices = geometry.indices_from(draw.first_index).iter().map(|&index| index as u32);
    core::iter::once(outcome).chain(vertices).chain(indices).fold(0x811C_9DC5u32, |hash, word| (hash ^ word).wrapping_mul(0x0100_0193))
}

/// TEXGEN_RUNS 2: texgen draws recorded by `record_texgen_run` and by the
/// general path, and how many of them came out different (expected 0;
/// debug `texgencheck` reads and clears them): [checked draws, differing
/// draws, vertices of the checked draws].
pub static TEXGEN_CHECKS: [core::sync::atomic::AtomicU32; 3] = [const { core::sync::atomic::AtomicU32::new(0) }; 3];

fn texgen_check(fast: u32, general: u32, vertices: u32) {
    use core::sync::atomic::Ordering::Relaxed;
    TEXGEN_CHECKS[0].fetch_add(1, Relaxed);
    TEXGEN_CHECKS[1].fetch_add((fast != general) as u32, Relaxed);
    TEXGEN_CHECKS[2].fetch_add(vertices, Relaxed);
}

/// Points and lines (`record_on_cpu`) as the GE lights their pixels
/// (`line`): each run of lit pixels one quad over exactly those pixels (two
/// triangles, six corners), a point its pixel. `end(i)` gives vertex `i` on
/// the screen (`None`: behind the near plane, its segments left out). Along
/// a line its colour, depth, fog and texture coordinates go from one end's to
/// the other's (Gouraud: PPSSPP Rasterizer.cpp DrawLine, `LineColorAt`), set
/// at the quad's edges so that the GPU's interpolation gives the line's
/// value at each pixel's centre; w = 1, flat on the screen like rectangles.
/// LINES pairs vertices, LINE_STRIP joins each to the one before; a last
/// odd vertex of LINES is ignored (as PPSSPP). Only pixels inside the
/// `scissor` (left, top, right, bottom, inclusive) are lit, as on the GE,
/// which also bounds the work for a line far off the screen. Not generic
/// (`dyn`): one copy for all the memory types `record_on_cpu` is made for.
#[inline(never)]
fn record_lines(
    geometry: &mut Geometry,
    first_vertex: u32,
    primitive_type: u32,
    count: u32,
    scissor: (i32, i32, i32, i32),
    end: &mut dyn FnMut(u32) -> Result<Option<FrameVertex>, Failure>,
) -> Result<(), Failure> {
    use crate::line::{line_runs, point_pixel, subpixel, Run};
    let quad = |geometry: &mut Geometry, (left, top, right, bottom): (i32, i32, i32, i32), at: &dyn Fn(f32, f32) -> FrameVertex| {
        let (l, t, r, b) = (left as f32, top as f32, right as f32, bottom as f32);
        for (x, y) in [(l, t), (r, t), (l, b), (r, t), (r, b), (l, b)] {
            geometry.add_corner(first_vertex, at(x, y)).ok_or(Failure::FrameFull)?;
        }
        Ok(())
    };
    if primitive_type == primitive::POINTS {
        for i in 0..count {
            let Some(point) = end(i)? else { continue };
            let (x, y) = point_pixel(subpixel(point.x), subpixel(point.y));
            if !(scissor.0..=scissor.2).contains(&x) || !(scissor.1..=scissor.3).contains(&y) {
                continue;
            }
            quad(geometry, (x, y, x + 1, y + 1), &|x, y| FrameVertex { x, y, ..point })?;
        }
        return Ok(());
    }
    let segment = |geometry: &mut Geometry, a: FrameVertex, b: FrameVertex| -> Result<(), Failure> {
        let (x0, y0, x1, y1) = (subpixel(a.x), subpixel(a.y), subpixel(b.x), subpixel(b.y));
        let mut result = Ok(());
        line_runs(x0, y0, x1, y1, scissor, &mut |run| {
            if result.is_err() {
                return;
            }
            let (a0, a1) = if run.x_major { (x0, x1) } else { (y0, y1) };
            let at = |x: f32, y: f32| {
                let edge = if run.x_major { x } else { y };
                FrameVertex { x, y, ..lerp_vertex(&a, &b, Run::t_at(edge as i32, a0, a1)) }
            };
            result = quad(geometry, run.rect(), &at);
        });
        result
    };
    if primitive_type == primitive::LINES {
        for pair in 0..count / 2 {
            if let (Some(a), Some(b)) = (end(2 * pair)?, end(2 * pair + 1)?) {
                segment(geometry, a, b)?;
            }
        }
    } else {
        let mut previous = if count > 0 { end(0)? } else { None };
        for i in 1..count {
            let next = end(i)?;
            if let (Some(a), Some(b)) = (previous, next) {
                segment(geometry, a, b)?;
            }
            previous = next;
        }
    }
    Ok(())
}

/// A point or line end on the screen as `record_on_cpu`'s `to_frame` makes
/// it (3D: transformed; `None` behind the near plane: its segments are left
/// out, the GE would cut them). Not generic, like `record_lines`.
#[inline(never)]
fn line_end(transform: Option<&Transform>, prepared: &Prepared, vertex: &Vertex, color: u32) -> Option<FrameVertex> {
    let (screen, fog) = match transform {
        None => (*vertex, 1.0),
        // Outside the GE's screen range: the GE drops its segments whole
        // (`Transform::in_screen_range`). A vertex just in front of the
        // camera (w near 0) lands far off: Kenka Bancho's fight effects
        // once made a 9-vertex line strip step millions of pixels (234 ms).
        Some(transform) => transform
            .apply_with_fog(vertex, color)
            .filter(|(screen, _)| transform.in_screen_range(screen) || !crate::line::SCREEN_RANGE.load(core::sync::atomic::Ordering::Relaxed))?,
    };
    Some(FrameVertex {
        x: screen.x,
        y: screen.y,
        z: screen.z.clamp(0.0, 65535.0) / 65535.0,
        w: 1.0,
        u: screen.u * prepared.texel_scale.0,
        v: screen.v * prepared.texel_scale.1,
        color: prepared.frame_color(color),
        fog,
    })
}

/// A point `t` of the way from `a` to `b` (`record_lines`; t may lie a little
/// outside 0..1 at a quad's edge): every field linear, the colour per
/// channel clamped to 0..255, the depth to 0..1.
fn lerp_vertex(a: &FrameVertex, b: &FrameVertex, t: f32) -> FrameVertex {
    let mix = |p: f32, q: f32| p + (q - p) * t;
    let mut color = 0;
    for shift in [0, 8, 16, 24] {
        let channel = mix(((a.color >> shift) & 0xFF) as f32, ((b.color >> shift) & 0xFF) as f32);
        color |= ((channel + 0.5).clamp(0.0, 255.0) as u32) << shift;
    }
    FrameVertex {
        x: mix(a.x, b.x),
        y: mix(a.y, b.y),
        z: mix(a.z, b.z).clamp(0.0, 1.0),
        w: 1.0,
        u: mix(a.u, b.u),
        v: mix(a.v, b.v),
        color,
        fog: mix(a.fog, b.fog),
    }
}

/// The end of `record_on_cpu`: the draw finished, or dropped for its failure.
fn finish_on_cpu(geometry: &mut Geometry, stats: &mut FrameStats, call: PrimCall, draw: &Draw, recorded: Result<(), Failure>) {
    match recorded {
        Ok(()) => geometry.finish_draw(*draw),
        Err(failure) => {
            geometry.undo_draw(draw);
            match failure {
                Failure::Unreadable => {
                    stats.unreadable_draws += 1;
                    stats.last_unreadable_address = call.vertex_address;
                }
                Failure::FrameFull => stats.frame_overflows += 1,
            }
        }
    }
}

/// `record_on_cpu`'s triangles with a corner behind the near plane: the
/// GE's pieces of it (`near_cut::cut`), new vertices each used once. Rare:
/// the vertices are read and transformed again. Lit draws take their
/// colours from `lit`, others from `color_of`; texture coordinates the GE
/// makes (`texgen`) are made before the cut, as on the GE.
#[allow(clippy::too_many_arguments)]
fn cut_triangle<M: PspMemory>(
    geometry: &mut Geometry,
    corners: &mut VertexReader<M>,
    transform: &Transform,
    lit: Option<&VertexLighting>,
    texgen: Option<&Texgen>,
    indices: [u32; 3],
    color_of: &impl Fn(&Vertex) -> u32,
    to_frame: &impl Fn(&Vertex, u32, f32, f32) -> FrameVertex,
    first_vertex: u32,
) -> Result<(), Failure> {
    let [Some(a), Some(b), Some(c)] = indices.map(|index| corners.get(index)) else {
        return Err(Failure::Unreadable);
    };
    let mut colors = [a, b, c].map(|vertex| color_of(&vertex));
    if let Some(lighting) = lit {
        for (color, index) in colors.iter_mut().zip(indices) {
            *color = corners.lit_color(index, lighting).ok_or(Failure::Unreadable)?;
        }
    }
    let mut made = [[0.0; 3]; 3];
    if let Some(texgen) = texgen {
        for (coordinates, index) in made.iter_mut().zip(indices) {
            let (raw, normal) = corners.get_3d_lit(index).ok_or(Failure::Unreadable)?;
            *coordinates = transform.texgen_stq(texgen, &raw, normal);
        }
    }
    let fits = transform.cut_triangle(&[a, b, c], &colors, texgen.map(|_| &made), &mut |corner, clip| {
        let vertex = to_frame(corner, clip.color, clip.fog, clip.w);
        geometry.add_corner(first_vertex, vertex).is_some()
    });
    if fits { Ok(()) } else { Err(Failure::FrameFull) }
}

/// Texgen draws four vertices at a time (`record_texgen_run`): 1
/// (default), or each vertex on its own as before (0, for A/Bs), or both
/// and compared (2, `TEXGEN_CHECKS`); debug `texgenruns`, replay
/// NATIVERES_TEXGEN_RUNS. Same frames either way.
pub static TEXGEN_RUNS: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(1);

/// Vertices per chunk of `record_texgen_run`: a multiple of 3 (a list's
/// triangles never straddle two chunks) and of 4 (`TexgenKernel::transform4`).
const TEXGEN_CHUNK: u32 = 60;

/// Words a chunk can span (as RUN_WORDS).
const TEXGEN_WORDS: usize = TEXGEN_CHUNK as usize * 17 + 1;

/// A vertex of `record_texgen_run` as the general path's `CornerCache`
/// knows it.
#[derive(Clone, Copy, PartialEq)]
enum Numbered {
    /// Not used by a triangle yet.
    Unset,
    /// Stored as this vertex number of the draw.
    On(u16),
    /// Behind the near plane (not stored; its triangles are cut).
    Behind,
}

/// `record_texgen_run`'s draw and what it carries from chunk to chunk. Its
/// two steps per chunk (`pass`, `emit`) don't depend on the memory type,
/// so they are in the plugin once, not once per memory type the recorder
/// is built for.
struct TexgenRun<'a> {
    kernel: crate::texgen_run::TexgenKernel,
    prepared: &'a Prepared,
    material_color: u32,
    /// Lit draws: the lighting (`Transform::vertex_lighting`).
    lit: Option<&'a VertexLighting<'a>>,
    texgen: Texgen,
    format: VertexFormat,
    layout: &'a VertexLayout,
    primitive_type: u32,
    first_vertex: u32,
    /// Unskinned common layouts at even addresses: fields read directly
    /// (`VertexFormat::read_common_unskinned`; NFS UR's menu: 0x112).
    direct: Option<CommonLayout>,
    /// Vertex 0 (fans) and the two vertices before the chunk.
    first: Numbered,
    previous: [Numbered; 2],
    /// `pass` put the chunk's vertices into the frame's spare room (else
    /// into the scratch vertices).
    in_place: bool,
}

/// Room for a chunk's vertices where the frame has none or they are
/// numbered triangle by triangle (`TexgenRun::pass` and `emit`): filled
/// in only when first needed (no 2 KiB to clear for every draw).
type TexgenScratch = Option<[FrameVertex; TEXGEN_CHUNK as usize]>;

impl<'a> TexgenRun<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        kernel: crate::texgen_run::TexgenKernel,
        prepared: &'a Prepared,
        material_color: u32,
        lit: Option<&'a VertexLighting<'a>>,
        texgen: Texgen,
        format: VertexFormat,
        layout: &'a VertexLayout,
        call: PrimCall,
        first_vertex: u32,
    ) -> Self {
        let stride = layout.size;
        let direct = format.common_layout(layout).filter(|_| !format.has_weights() && call.vertex_address % 2 == 0 && stride % 2 == 0);
        TexgenRun {
            kernel,
            prepared,
            material_color,
            lit,
            texgen,
            format,
            layout,
            primitive_type: call.primitive_type,
            first_vertex,
            direct,
            first: Numbered::Unset,
            previous: [Numbered::Unset; 2],
            in_place: false,
        }
    }

    /// Pass 1 of a chunk: its `n` vertices from `words` (the first at byte
    /// `skew`), into the frame if it has room (`spare_vertices`), else into
    /// `scratch`. The vertices behind the near plane (bit k: vertex k);
    /// `None` if one can't be decoded.
    #[inline(never)]
    fn pass(&mut self, geometry: &mut Geometry, scratch: &mut TexgenScratch, words: &[u32], skew: u32, n: u32) -> Option<u64> {
        let spare = geometry.spare_vertices(self.first_vertex, n);
        self.in_place = spare.is_some();
        let out = match spare {
            Some(spare) => spare,
            None => &mut scratch.get_or_insert([FrameVertex::default(); TEXGEN_CHUNK as usize])[..n as usize],
        };
        let (format, layout, stride) = (self.format, self.layout, self.layout.size);
        let mut finish = TexgenFinish {
            prepared: self.prepared,
            material_color: self.material_color,
            lit: self.lit,
            texgen: self.texgen,
            last_color: None,
            last_finished: self.prepared.frame_color(self.prepared.base_color(None, self.material_color)),
        };
        // The normal where lighting or the texgen needs it, as the general
        // path reads it (`VertexReader::get_3d_lit`).
        let shaded = self.lit.is_some() || self.texgen.needs_normal();
        let normals = shaded && layout.normal_offset.is_some();
        // s16 normals are read straight into lanes too, where only the
        // texgen needs them.
        let plain = self.lit.is_none() && (!self.texgen.needs_normal() || (normals && format.normal_format() == 2));
        match &self.direct {
            // Unlit (NFS UR's menu: ~85 % of the texgen vertices; the race's
            // reflections on the car, 3,960 vertices with normals): per
            // vertex only its colour on the ARM side.
            Some(common) if plain => texgen_pass_direct(&self.kernel, words, skew, n, format, layout, common, &mut finish, out),
            _ => texgen_pass(&self.kernel, n, out, |k, count| {
                // Any format: each vertex decoded on its own.
                let mut lanes = [[0.0f32; 4]; 5];
                let (mut colors, mut sources) = ([0u32; 4], [[0.0f32; 4]; 3]);
                for lane in 0..4 {
                    let bytes = VertexBytes::new(words, skew + (k + lane.min(count - 1)) * stride);
                    let raw = format.decode_3d(&bytes, layout)?;
                    let normal = if normals { Some(format.decode_normal(&bytes, layout)?) } else { None };
                    let (color, source) = finish.finish(raw.color, || raw, normal);
                    let lane = lane as usize;
                    for (field, value) in lanes.iter_mut().zip([raw.position[0], raw.position[1], raw.position[2], raw.texcoord[0], raw.texcoord[1]]) {
                        field[lane] = value;
                    }
                    colors[lane] = color;
                    for (row, value) in sources.iter_mut().zip(source) {
                        row[lane] = value;
                    }
                }
                let [x, y, z, u, v] = lanes;
                Some((crate::texgen_run::Fields4::from_lanes(x, y, z, u, v), colors, crate::texgen_run::Normals4::from_lanes(&sources)))
            }),
        }
    }

    /// The triangles of the chunk of `n` vertices from vertex `chunk` on
    /// (those whose last vertex is in it), after its `pass` (`behind`), in
    /// the general path's order; `cut` cuts a triangle at the near plane
    /// (`cut_triangle`).
    #[inline(never)]
    fn emit(
        &mut self,
        geometry: &mut Geometry,
        scratch: &mut TexgenScratch,
        chunk: u32,
        n: u32,
        behind: u64,
        cut: &mut dyn FnMut(&mut Geometry, [u32; 3]) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let (primitive_type, first_vertex) = (self.primitive_type, self.first_vertex);
        let (first, previous) = (self.first, self.previous);
        let triangles = match primitive_type {
            primitive::TRIANGLES => chunk / 3..(chunk + n) / 3,
            _ => chunk.saturating_sub(2)..chunk + n - 2,
        };
        let corners_of = |t: u32| match primitive_type {
            primitive::TRIANGLES => [3 * t, 3 * t + 1, 3 * t + 2],
            primitive::TRIANGLE_STRIP => crate::frame::strip_triangle(t),
            _ => [0, t + 1, t + 2], // TRIANGLE_FAN
        };
        // The vertices before the chunk its triangles use, all on the screen.
        let before_ok = match primitive_type {
            _ if chunk == 0 => true,
            primitive::TRIANGLES => true,
            primitive::TRIANGLE_STRIP => matches!(previous, [Numbered::On(_), Numbered::On(_)]),
            _ => matches!((first, previous[1]), (Numbered::On(_), Numbered::On(_))),
        };
        let earlier = |v: u32| match v {
            0 => first,
            _ if v + 1 == chunk => previous[1],
            _ => previous[0], // v + 2 == chunk
        };
        let mut numbered = [Numbered::Unset; TEXGEN_CHUNK as usize];
        if behind == 0 && self.in_place && before_ok {
            // All on the screen: the vertices as they are, numbered in order.
            let base = geometry.vertex_count() - first_vertex;
            geometry.commit_vertices(n);
            for (k, slot) in numbered[..n as usize].iter_mut().enumerate() {
                *slot = Numbered::On((base + k as u32) as u16);
            }
            let number = |v: u32| match if v >= chunk { numbered[(v - chunk) as usize] } else { earlier(v) } {
                Numbered::On(number) => number,
                _ => unreachable!("all on the screen"),
            };
            let indices = geometry.reserve_indices(3 * triangles.len()).ok_or(Failure::FrameFull)?;
            for (three, t) in indices.chunks_exact_mut(3).zip(triangles) {
                for (index, v) in three.iter_mut().zip(corners_of(t)) {
                    *index = number(v);
                }
            }
        } else {
            // Triangle by triangle, as the general path.
            crate::phase::recorder::enter(crate::phase::recorder::TEXGEN_SLOW);
            let scratch = scratch.get_or_insert([FrameVertex::default(); TEXGEN_CHUNK as usize]);
            if self.in_place {
                let spare = geometry.spare_vertices(first_vertex, n).expect("room seen by pass");
                scratch[..n as usize].copy_from_slice(spare);
            }
            for t in triangles {
                let corners = corners_of(t);
                let mut state = [Numbered::Unset; 3];
                for (slot, v) in state.iter_mut().zip(corners) {
                    if v >= chunk {
                        let k = (v - chunk) as usize;
                        if numbered[k] == Numbered::Unset {
                            numbered[k] = if behind & (1 << k) != 0 {
                                Numbered::Behind
                            } else {
                                Numbered::On(geometry.add_vertex(first_vertex, scratch[k]).ok_or(Failure::FrameFull)?)
                            };
                        }
                        *slot = numbered[k];
                    } else {
                        *slot = earlier(v);
                    }
                }
                if let [Numbered::On(a), Numbered::On(b), Numbered::On(c)] = state {
                    for number in [a, b, c] {
                        geometry.add_index(number).ok_or(Failure::FrameFull)?;
                    }
                } else {
                    cut(geometry, corners)?;
                }
            }
        }
        // What the next chunk's triangles need of this one.
        let state_of = |v: u32| if v >= chunk { numbered[(v - chunk) as usize] } else { earlier(v) };
        let last = chunk + n - 1;
        self.previous = [state_of(last - 1), state_of(last)];
        if chunk == 0 {
            self.first = numbered[0];
        }
        Ok(())
    }
}

/// `record_on_cpu` for an unskinned texgen draw, lit or not, any texgen
/// source (`Transform::texgen_kernel`, `TexgenFinish`), a non-indexed
/// list, strip or fan: per chunk of TEXGEN_CHUNK vertices, all of them
/// worked out four at a time (`TexgenRun::pass`, `TexgenKernel::transform4`,
/// straight into the frame where it has room), then the chunk's triangles
/// in the general path's order (`TexgenRun::emit`). The general path
/// numbers each vertex when a triangle first uses it, which for these
/// primitives is the vertices' order; so a chunk with nothing behind the
/// near plane is its vertices as they are, and the others are numbered
/// triangle by triangle as there, with its cut code (`cut_triangle`, with
/// `color_of` and `to_frame`). The frame comes out the same as the general
/// path's.
///
/// `None` (the draw to be undone and done by the general path) for a
/// vertex that can't be decoded or a chunk whose words can't be read.
fn record_texgen_run<M: PspMemory>(
    geometry: &mut Geometry,
    memory: &mut M,
    mut run: TexgenRun,
    transform: &Transform,
    color_of: &impl Fn(&Vertex) -> u32,
    to_frame: &impl Fn(&Vertex, u32, f32, f32) -> FrameVertex,
    call: PrimCall,
) -> Option<Result<(), Failure>> {
    let PrimCall { primitive_type, count, vertex_address, index_address, .. } = call;
    // The vertices the triangles use (a list's incomplete last triangle:
    // none of its vertices).
    let used = match primitive_type {
        primitive::TRIANGLES => count / 3 * 3,
        _ if count >= 3 => count,
        _ => 0,
    };
    let (format, layout, first_vertex, lit, texgen) = (run.format, run.layout, run.first_vertex, run.lit, run.texgen);
    let stride = layout.size;
    let bytes_used = format.bytes_used(layout);
    // Filled in only when first needed (as `TexgenScratch`).
    let mut copy: Option<[u32; TEXGEN_WORDS]> = None;
    let mut scratch: TexgenScratch = None;
    let mut chunk = 0;
    while chunk < used {
        let n = (used - chunk).min(TEXGEN_CHUNK);
        let address = vertex_address.wrapping_add(chunk * stride);
        let skew = address & 3;
        let word_count = (skew + stride * (n - 1) + bytes_used).div_ceil(4) as usize;
        let started = crate::cycles::start(crate::cycles::TEXGEN_PASS);
        let behind = match memory.borrow_words(address & !3, word_count) {
            Some(words) => run.pass(geometry, &mut scratch, words, skew, n)?,
            None => {
                let words = copy.get_or_insert([0; TEXGEN_WORDS]).get_mut(..word_count)?;
                memory.read_words(address & !3, words)?;
                run.pass(geometry, &mut scratch, words, skew, n)?
            }
        };
        crate::cycles::add(crate::cycles::TEXGEN_PASS, started);
        let mut cut = |geometry: &mut Geometry, corners: [u32; 3]| {
            let mut reader = VertexReader::new(format, layout, memory, vertex_address, index_address);
            cut_triangle(geometry, &mut reader, transform, lit, Some(&texgen), corners, color_of, to_frame, first_vertex)
        };
        let outer = crate::phase::recorder::enter(crate::phase::recorder::TEXGEN_EMIT);
        let emitted = run.emit(geometry, &mut scratch, chunk, n, behind, &mut cut);
        crate::phase::recorder::leave(outer);
        if let Err(failure) = emitted {
            return Some(Err(failure));
        }
        chunk += n;
    }
    Some(Ok(()))
}

/// A job's PRIMs of unlit texgen from the position that the CPU records go
/// through `record_texgen_calls`, what is the same for all of them worked out
/// once (true, default), or one by one through `record_vertices` (false, as
/// before 2026-12-24). The same frames either way. Debug `texgencalls`,
/// replay NATIVERES_TEXGEN_CALLS.
pub static TEXGEN_CALLS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// All of a job's `calls` where they are such draws (`TEXGEN_CALLS`) with a
/// `VertexFormat::float_layout`: God of War's fight draws ~1,150 strips of
/// about six vertices a frame this way, ~20 to a job. Per PRIM only its
/// vertices, its triangles and `Geometry::finish_draw` are left, all as
/// `record_on_cpu` makes them. PRIMs that aren't whole in front of the near
/// plane and on the GE's screen range, too long for one chunk or without room
/// or readable words go through `record_vertices`. False: nothing recorded,
/// not such a job.
#[allow(clippy::too_many_arguments)]
fn record_texgen_calls<M: PspMemory>(
    geometry: &mut Geometry,
    stats: &mut FrameStats,
    memory: &mut M,
    (format, layout): (VertexFormat, &VertexLayout),
    job_transform: &mut JobTransform,
    (prepared, material_color): (&Prepared, u32),
    calls: &[PrimCall],
    mut cache: Option<&mut VertexCache>,
) -> bool {
    use core::sync::atomic::Ordering::Relaxed;
    let Some(texgen) = prepared.texgen.as_ref().filter(|texgen| texgen.from_position()) else {
        return false;
    };
    let Some(fields) = format.float_layout(layout).filter(|_| format.index_format() == IndexFormat::None && format.morph_count() == 1) else {
        return false;
    };
    let lit = job_transform.inputs.lighting().is_some();
    if lit || !TEXGEN_CALLS.load(Relaxed) || TEXGEN_RUNS.load(Relaxed) != 1 || !calls.iter().any(|call| takes_texgen_call(call, layout)) {
        return false;
    }
    // (None of these goes raw: `Texgen::goes_raw` knows no texgen from the
    // position.)
    let raw = cache.as_deref().and_then(|cache| cache.raw.as_ref());
    let reason = fallback_reason(prepared, Some(job_transform.inputs), format, primitive::TRIANGLES, raw, job_transform.refused);
    let transform = job_transform.built();
    let Some(kernel) = transform.texgen_kernel(texgen) else {
        return false;
    };
    let mut state = prepared.draw;
    let linear = draw_flags::TEXTURED | draw_flags::LINEAR_FILTER;
    if state.flags & linear == linear {
        state.set_screen_centre(transform.viewport_origin());
    }
    let mut finish = TexgenFinish {
        prepared,
        material_color,
        lit: None,
        texgen: *texgen,
        last_color: None,
        last_finished: prepared.frame_color(prepared.base_color(None, material_color)),
    };
    for &call in calls {
        let decoding = crate::phase::recorder::enter(crate::phase::recorder::CPU_DECODE);
        let recorded = takes_texgen_call(&call, layout) && record_texgen_call(geometry, memory, &kernel, layout, &fields, &mut finish, &state, call);
        crate::phase::recorder::leave(decoding);
        if recorded {
            count_fallback(stats, reason, 1, call.count);
        } else {
            let cache = cache.as_deref_mut();
            record_vertices(geometry, stats, memory, format, layout, Some(&mut *job_transform), prepared, material_color, call, cache);
        }
    }
    true
}

/// Through-mode PRIMs are written whole (`through_run`; true, default) or
/// vertex by vertex (false, before 2026-12-25): the same frames. Debug
/// `throughruns`, replay NATIVERES_THROUGH_RUNS.
pub static THROUGH_RUNS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// PRIMs written whole (`THROUGH_RUNS`) since the session started.
pub static WRITTEN_WHOLE: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// A job's through-mode PRIMs, each written whole (`through_run`); those it
/// doesn't take go through `record_vertices`. False: nothing recorded, the
/// format is left to the general path.
fn record_through_calls<M: PspMemory>(
    geometry: &mut Geometry,
    stats: &mut FrameStats,
    memory: &mut M,
    (format, layout): (VertexFormat, &VertexLayout),
    (prepared, material_color): (&Prepared, u32),
    calls: &[PrimCall],
) -> bool {
    if !THROUGH_RUNS.load(core::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    let Some(fields) = crate::through_run::ThroughFields::of(format, layout) else {
        return false;
    };
    let look = crate::through_run::ThroughLook {
        texel_scale: prepared.texel_scale,
        plain: prepared.frame_color(prepared.base_color(None, material_color)),
        color: &|color| prepared.frame_color(prepared.base_color(Some(color), material_color)),
        textured: prepared.draw.flags & draw_flags::TEXTURED != 0,
    };
    let mut whole = 0;
    for &call in calls {
        let PrimCall { primitive_type, count, vertex_address: address, .. } = call;
        let mut draw = Draw { first_vertex: geometry.vertex_count(), first_index: geometry.index_count(), ..prepared.draw };
        if primitive_type == primitive::RECTANGLES {
            draw.flags = (draw.flags | draw_flags::RECTANGLES) & !(draw_flags::CULL | draw_flags::CULL_CCW); // as `record_vertices_now`
        }
        let decoding = crate::phase::recorder::enter(crate::phase::recorder::CPU_DECODE);
        let recorded = fields.takes(primitive_type, count, address) && {
            let (skew, length) = (address as usize & 3, fields.bytes(count));
            memory.borrow_words(address & !3, (skew + length).div_ceil(4)).is_some_and(|words| {
                // Safe: the words' bytes.
                let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, 4 * words.len()) };
                fields.record(geometry, primitive_type, count, &bytes[skew..skew + length], &look)
            })
        };
        crate::phase::recorder::leave(decoding);
        if recorded {
            count_fallback(stats, fallback::THROUGH, 1, count);
            geometry.finish_draw(draw);
            whole += 1;
        } else {
            record_vertices(geometry, stats, memory, format, layout, None, prepared, material_color, call, None);
        }
    }
    WRITTEN_WHOLE.fetch_add(whole, core::sync::atomic::Ordering::Relaxed);
    true
}

/// Whether `record_texgen_call` can take `call`: a list, strip or fan with
/// triangles, one chunk at most, at an address that is a multiple of 4.
fn takes_texgen_call(call: &PrimCall, layout: &VertexLayout) -> bool {
    (primitive::TRIANGLES..=primitive::TRIANGLE_FAN).contains(&call.primitive_type)
        && (3..=TEXGEN_CHUNK).contains(&call.count)
        && (call.vertex_address | layout.size) % 4 == 0
}

/// One PRIM of `record_texgen_calls` as `record_texgen_run` records it when
/// all its vertices are on the screen: into the frame as they are, numbered
/// in order. False: nothing recorded (a vertex behind the near plane or off
/// the screen range, no room, unreadable words).
#[allow(clippy::too_many_arguments)]
fn record_texgen_call<M: PspMemory>(
    geometry: &mut Geometry,
    memory: &mut M,
    kernel: &crate::texgen_run::TexgenKernel,
    layout: &VertexLayout,
    fields: &crate::vertex::FloatLayout,
    finish: &mut TexgenFinish,
    state: &Draw,
    call: PrimCall,
) -> bool {
    // (A list's incomplete last triangle: none of its vertices.)
    let list = call.primitive_type == primitive::TRIANGLES;
    let n = if list { call.count / 3 * 3 } else { call.count };
    let stride = layout.size as usize;
    let Some(words) = memory.borrow_words(call.vertex_address, n as usize * stride / 4) else {
        return false;
    };
    let draw = Draw { first_vertex: geometry.vertex_count(), first_index: geometry.index_count(), ..*state };
    let Some(out) = geometry.spare_vertices(draw.first_vertex, n) else {
        return false;
    };
    let start = words.as_ptr() as *const u8;
    let to = out.as_ptr();
    let behind = texgen_pass(kernel, n, out, |k, count| {
        // Safe: `words` holds the PRIM's `n` whole vertices, position and
        // colour at multiples of 4 (`FloatLayout`, `takes_texgen_call`).
        let first = unsafe { start.add(stride * k as usize) };
        // Both sides are cold (as in `texgen_pass_direct`); the PRIMs' vertices
        // follow one another in both.
        crate::texture::prefetch_line(first.wrapping_add(8 * stride));
        crate::texture::prefetch_line(first.wrapping_add(10 * stride));
        for ahead in 8..12 {
            crate::texture::prefetch_line(to.wrapping_add(k as usize + ahead) as *const u8);
        }
        let positions = unsafe { crate::texgen_run::Fields4::gather_positions(first, stride, count as usize, fields.position_offset as usize) };
        let colors = [0usize, 1, 2, 3].map(|lane| {
            let color = unsafe { first.add(lane.min(count as usize - 1) * stride + fields.color_offset as usize).cast::<u32>().read() };
            finish.finish_unlit(Some(color))
        });
        Some((positions, colors, crate::texgen_run::Normals4::unused()))
    });
    if behind != Some(0) {
        return false;
    }
    let triangles = if list { n / 3 } else { n - 2 };
    let Some(indices) = geometry.reserve_indices(3 * triangles as usize) else {
        return false;
    };
    for (three, t) in indices.chunks_exact_mut(3).zip(0..triangles) {
        let corners = match call.primitive_type {
            primitive::TRIANGLES => [3 * t, 3 * t + 1, 3 * t + 2],
            primitive::TRIANGLE_STRIP => crate::frame::strip_triangle(t),
            _ => [0, t + 1, t + 2], // TRIANGLE_FAN
        };
        for (index, corner) in three.iter_mut().zip(corners) {
            *index = corner as u16;
        }
    }
    geometry.commit_vertices(n);
    geometry.finish_draw(draw);
    true
}

/// Pass 1 of `record_texgen_run` for one chunk: `n` vertices into `out`,
/// four at a time; `read4(k, count)` gives vertices k.. k + count - 1 (the
/// lanes after them: the last again) as lanes: raw position and texture
/// coordinates, finished colours, texgen normal sources (`None`:
/// unreadable, then so is the chunk). The vertices behind the near plane
/// (bit k: vertex k), from the kernel's flags read once at the end.
#[inline(always)]
fn texgen_pass(
    kernel: &crate::texgen_run::TexgenKernel,
    n: u32,
    out: &mut [FrameVertex],
    mut read4: impl FnMut(u32, u32) -> Option<(crate::texgen_run::Fields4, [u32; 4], crate::texgen_run::Normals4)>,
) -> Option<u64> {
    let mut front = [0u16; TEXGEN_CHUNK as usize + 4];
    let mut k = 0;
    let outer = crate::phase::recorder::enter(crate::phase::recorder::TEXGEN_READ);
    while k < n {
        let count = (n - k).min(4);
        crate::phase::recorder::enter(crate::phase::recorder::TEXGEN_READ);
        let Some((fields, colors, sources)) = read4(k, count) else {
            crate::phase::recorder::leave(outer);
            return None;
        };
        let stored = &mut out[k as usize..(k + count) as usize];
        crate::phase::recorder::enter(crate::phase::recorder::TEXGEN_KERNEL);
        let flags: &mut [u16; 4] = (&mut front[k as usize..k as usize + 4]).try_into().expect("four flags");
        kernel.transform4(&fields, colors, &sources, stored, flags);
        k += 4;
    }
    crate::phase::recorder::leave(outer);
    let behind = front[..n as usize].iter().enumerate().fold(0u64, |mask, (k, &flag)| mask | ((flag == 0) as u64) << k);
    Some(behind)
}

/// How `TexgenRun::pass` finishes a decoded vertex: its colour (lit by
/// `lit`, else `Prepared::base_color`, worked out again only when the
/// vertex colour changes; then `frame_color`) and, for texgen from the
/// normal, the source vector (`Texgen::normal_source`), from the vertex
/// colour, the raw fields (asked for only to light) and the normal
/// (`None`: the format has none).
struct TexgenFinish<'a> {
    prepared: &'a Prepared,
    material_color: u32,
    lit: Option<&'a VertexLighting<'a>>,
    texgen: Texgen,
    last_color: Option<u32>,
    last_finished: u32,
}

impl TexgenFinish<'_> {
    /// `finish`'s colour of an unlit vertex.
    #[inline(always)]
    fn finish_unlit(&mut self, vertex_color: Option<u32>) -> u32 {
        if vertex_color != self.last_color {
            self.last_color = vertex_color;
            self.last_finished = self.finished(vertex_color);
        }
        self.last_finished
    }

    #[inline(never)]
    fn finished(&self, vertex_color: Option<u32>) -> u32 {
        self.prepared.frame_color(self.prepared.base_color(vertex_color, self.material_color))
    }

    #[inline(always)]
    fn finish(&mut self, vertex_color: Option<u32>, raw: impl FnOnce() -> Raw3d, normal: Option<[f32; 3]>) -> (u32, [f32; 3]) {
        let color = match self.lit {
            Some(lighting) => {
                let outer = crate::phase::recorder::enter(crate::phase::recorder::TEXGEN_LIGHT);
                let color = self.prepared.frame_color(lighting.color(&raw(), normal));
                crate::phase::recorder::leave(outer);
                color
            }
            None => {
                if vertex_color != self.last_color {
                    self.last_color = vertex_color;
                    self.last_finished = self.prepared.frame_color(self.prepared.base_color(vertex_color, self.material_color));
                }
                self.last_finished
            }
        };
        let source = if self.texgen.needs_normal() { self.texgen.normal_source(normal) } else { [0.0; 3] };
        (color, source)
    }
}

/// `texgen_pass` for an unlit draw of an unskinned `CommonLayout` at an even
/// address (texgen from normals: s16 ones): positions, texture coordinates
/// and normals straight into lanes (`Fields4::gather`, `Normals4::gather`), the colour with one load per
/// vertex (`VertexFormat::read_common_color`, per colour format) and
/// finished only when it changes (`TexgenFinish::finish_unlit`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn texgen_pass_direct(
    kernel: &crate::texgen_run::TexgenKernel,
    words: &[u32],
    skew: u32,
    n: u32,
    format: VertexFormat,
    layout: &VertexLayout,
    common: &CommonLayout,
    finish: &mut TexgenFinish,
    out: &mut [FrameVertex],
) -> Option<u64> {
    let start = words.as_ptr() as *const u8;
    let stride = layout.size;
    let to = out.as_ptr();
    let (position_offset, texcoord_offset) = (common.position_offset as usize, common.texcoord_offset as usize);
    let normal_offset = layout.normal_offset.filter(|_| finish.texgen.needs_normal()).map(|offset| offset as usize);
    let (normal_scale, normalized) = (format.normal_scale(), finish.texgen.normalizes());
    // Safe: `words` covers every field of the chunk's `n` vertices (its
    // span), the first starts at an even address and the stride is even.
    macro_rules! pass {
        ($color:literal) => {
            texgen_pass(kernel, n, out, |k, count| {
                let first = unsafe { start.add((skew + stride * k) as usize) };
                // Both sides are cold (the copier's bytes, the frame's next
                // vertices): asked for eight vertices ahead.
                crate::texture::prefetch_line(first.wrapping_add(8 * stride as usize));
                crate::texture::prefetch_line(first.wrapping_add(10 * stride as usize));
                for ahead in 8..12 {
                    crate::texture::prefetch_line(to.wrapping_add(k as usize + ahead) as *const u8);
                }
                let fields = unsafe { crate::texgen_run::Fields4::gather(first, stride as usize, count as usize, position_offset, texcoord_offset) };
                let colors = [0u32, 1, 2, 3].map(|lane| {
                    let vertex = unsafe { first.add(lane.min(count - 1) as usize * stride as usize) };
                    finish.finish_unlit(unsafe { VertexFormat::read_common_color::<$color>(vertex, common) })
                });
                let sources = match normal_offset {
                    Some(offset) => unsafe { crate::texgen_run::Normals4::gather(first, stride as usize, count as usize, offset, normal_scale, normalized) },
                    None => crate::texgen_run::Normals4::unused(),
                };
                Some((fields, colors, sources))
            })
        };
    }
    match format.color_format_bits() {
        4 => pass!(4),
        5 => pass!(5),
        6 => pass!(6),
        _ => pass!(0),
    }
}

/// Most vertices `record_3d_run` takes of a batch; longer PRIMs are runs of
/// their own (`LONG_RUNS`).
const RUN_VERTICES: usize = 64;

/// Most vertices of a long run; longer PRIMs take the general path.
const LONG_RUN_VERTICES: usize = 4096;

/// A single PRIM of more than `RUN_VERTICES` vertices decoded on the CPU is
/// one run too where the memory can lend its words in one piece (true,
/// default), instead of going corner by corner through the general path
/// (false). The same triangles either way. Need for Speed Underground
/// Rivals' cars have untextured strips of some hundred vertices. Debug
/// `longruns`, replay NATIVERES_LONG_RUNS.
pub static LONG_RUNS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Runs lit on the CPU whose vertices have neither a normal nor a colour,
/// under directional lights only, light one vertex for all of them (true,
/// default) or each on its own (false, the same colour every time). Need for
/// Speed Underground Rivals' cars: black parts of bare positions, half of the
/// recorder's time at a race start. Debug `litonce`, replay NATIVERES_LIT_ONCE.
pub static LIT_ONCE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Words a run can span: the biggest vertex (8 float weights, float texture
/// coordinates, colour, float normal and position: 68 bytes) times
/// RUN_VERTICES, plus one word for an unaligned start.
const RUN_WORDS: usize = RUN_VERTICES * 17 + 1;

/// What `record_3d_run` did.
enum Run {
    /// The vertices and triangles are in the geometry (none if there is no
    /// whole triangle); the draw is still to be finished, with this
    /// `Draw::transform` (0: screen space), and with `cached` the first
    /// vertex of the vertex cache's window it is in, if the vertices are
    /// there (`Geometry::finish_cached_draw`).
    Recorded { transform: u32, cached: Option<u32> },
    /// No room in the geometry; the draw's vertices must be dropped.
    FrameFull,
    /// Nothing done: a case for the general path.
    NotHandled,
}

/// Whole triangles of a list, strip or fan of `count` vertices.
pub(crate) fn triangle_count(primitive_type: u32, count: u32) -> u32 {
    match primitive_type {
        primitive::TRIANGLES => count / 3,
        _ => count.saturating_sub(2),
    }
}

/// Records 3D lists, strips and fans without an index buffer whose
/// vertices follow each other in memory (one PRIM, or a batch of PRIMs with
/// the same state, see `record_batch`), the way PPSSPP decodes a draw's
/// vertex range in one go (DrawEngineCommon: SubmitPrim queues the range,
/// DecodeVerts decodes it in a loop): the vertices are read in one piece,
/// decoded and transformed in a tight loop, stored once each, and the
/// triangles added as indices. Leaves the geometry unchanged and answers
/// `NotHandled` for what the general path does differently: a vertex
/// behind the near plane (its triangles are cut), unreadable data, more
/// than RUN_VERTICES vertices in a batch (a single PRIM: `LONG_RUNS`).
///
/// Gives the triangles the general path gives, in the same order. (In a
/// batch the vertices of a PRIM's incomplete last triangle are stored too,
/// unused: they lie between the PRIMs' vertices.)
/// Whether the last `record_3d_run_now` found its run by the mini hash
/// alone (for measuring, `cycles::RUNS_QUICK`).
static LAST_RUN_QUICK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// The frame colour of a run's vertex from its PSP colour (`None`: the
/// material colour). One named type for every caller of `record_3d_run`,
/// instead of a closure per caller: closures defined in functions generic
/// over the PSP memory are a type of their own per memory type, and each
/// such type compiled the run decoders (`decode_run`, ~35 KiB) once more.
#[derive(Clone, Copy)]
struct RunColor<'a> {
    prepared: &'a Prepared,
    material_color: u32,
}

impl RunColor<'_> {
    #[inline(always)]
    fn of(&self, color: Option<u32>) -> u32 {
        self.prepared.frame_color(self.prepared.base_color(color, self.material_color))
    }
}

/// `record_3d_run_now`, measured by outcome (`cycles::RUNS_*`).
#[allow(clippy::too_many_arguments)]
fn record_3d_run(
    geometry: &mut Geometry,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    transform: &Transform,
    calls: &[PrimCall],
    first_vertex: u32,
    color: RunColor,
    gpu: GpuRun,
) -> Run {
    let started = crate::cycles::start(crate::cycles::RUNS_CACHED);
    let run = record_3d_run_now(geometry, memory, format, layout, transform, calls, first_vertex, color, gpu);
    let quick = LAST_RUN_QUICK.load(core::sync::atomic::Ordering::Relaxed);
    let part = match run {
        Run::Recorded { cached: Some(_), .. } if quick => crate::cycles::RUNS_QUICK,
        Run::Recorded { cached: Some(_), .. } => crate::cycles::RUNS_CACHED,
        Run::Recorded { .. } => crate::cycles::RUNS_DECODED,
        _ => crate::cycles::RUNS_FAILED,
    };
    crate::cycles::add(part, started);
    run
}

#[allow(clippy::too_many_arguments)]
fn record_3d_run_now(
    geometry: &mut Geometry,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    transform: &Transform,
    calls: &[PrimCall],
    first_vertex: u32,
    color: RunColor,
    gpu: GpuRun,
) -> Run {
    // All vertices up to the last PRIM's last whole triangle.
    let (last, before) = calls.split_last().expect("at least one PRIM");
    let last_used = match last.primitive_type {
        primitive::TRIANGLES => last.count / 3 * 3,
        _ if last.count >= 3 => last.count,
        _ => 0,
    };
    let used = (before.iter().map(|call| call.count).sum::<u32>() + last_used) as usize;
    if used == 0 {
        return Run::Recorded { transform: 0, cached: None };
    }
    // Long runs are transformed here, as the general path does it: not for the
    // GPU transform and not cached (both made for runs of RUN_VERTICES).
    let long = used > RUN_VERTICES;
    if long && (calls.len() != 1 || used > LONG_RUN_VERTICES || !LONG_RUNS.load(core::sync::atomic::Ordering::Relaxed)) {
        return Run::NotHandled;
    }
    let gpu = if long { GpuRun { wanted: false, cache: None, ..gpu } } else { gpu };
    let stride = layout.size;
    let address = calls[0].vertex_address;
    let skew = address & 3;
    let span = skew + stride * (used as u32 - 1) + format.bytes_used(layout);
    let word_count = span.div_ceil(4) as usize;
    if word_count > RUN_WORDS && !long {
        return Run::NotHandled;
    }

    // Decoded and transformed straight into the geometry (as PPSSPP decodes
    // into its vertex buffer): vertex i of the run becomes number base + i
    // of the draw. Something the general path must do instead: the geometry
    // goes back to where the run started.
    let start = geometry.vertex_count();
    let common = format.common_layout(layout);
    // Lit draws with lights: colours from the normals, which only the
    // decoding loop reads (`store_lit_run`, with `Transform::vertex_lighting`
    // worked out there: GPU-lit runs don't need it); not cached (the colours
    // depend on the matrices and lights).
    let lit = transform.lights.is_some();
    // Lit runs the GPU lights (`Prepared::gpu_lighting`, directional
    // lights): their vertices keep the raw colour and the normal
    // (`store_gpu_lit_run`), so they go through the vertex cache like unlit
    // ones; the lights go with the draw's transform. `Some(opaque)`.
    let gpu_lit = match (transform.lights.as_ref(), gpu.lighting) {
        (Some(lights), Some(opaque)) if gpu.wanted && lights.gpu_ready() => Some(opaque),
        _ => None,
    };
    // Unskinned vertices of a common layout at even addresses (the GE's
    // rule anyway; MTX: ~70% of its vertices): fields read directly.
    // Single-weight formats likewise (MTX: most of its skinned vertices
    // hang on one bone with weight 1.0).
    let direct = common.filter(|_| (!format.has_weights() || format.weight_count() == 1) && skew % 2 == 0 && !lit);
    let decoding = RunDecode { used, skew, stride, first_vertex, format, layout, transform, direct, common, gpu_lit: gpu_lit.is_some(), color };
    let decode_as = |geometry: &mut Geometry, words: &[u32], gpu_transform: bool, rows: &RowTransform| -> Run {
        decode_run(geometry, &decoding, words, gpu_transform, rows)
    };
    // For the GPU if it can take the whole run (no vertex skinned on the
    // CPU, none behind the near plane), else the CPU's fast path as before.
    // Formats with several weights always skin on the CPU.
    // Several weights: skinned while decoding, for the GPU too (as PPSSPP);
    // not cached (the bones change from frame to frame).
    let several_bones = transform.skins_several_bones();
    let try_gpu = gpu.wanted;
    let rows = transform.rows();
    // Runs for the GPU go through the vertex cache (their decoded vertices
    // don't depend on the matrices), unless skinned.
    let mut cache = gpu.cache.filter(|_| try_gpu && !several_bones && (!lit || gpu_lit.is_some()));
    let colors = if gpu_lit.is_some() { GPU_LIT_COLORS } else { gpu.colors };
    let key = RunKey { address, vertex_count: used as u32, format: format.0, texcoords: rows.texcoord_bits(), colors };
    // The rows the GPU gets for this run: with the run's weight folded in
    // for single-weight runs whose vertices all share one weight; for
    // skinned runs those for skinned positions.
    let mut gpu_rows = if several_bones { transform.skinned_row_transform() } else { rows };
    // A run the cache holds is mostly found by its mini hash (a few sample
    // words read in one go, `vertex_cache::find_quick`): then its bytes
    // aren't read at all (on the Vita not even copied in).
    let first_word = address & !3;
    let quick_wanted = vertex_cache::QUICK_HITS.load(core::sync::atomic::Ordering::Relaxed);
    let mini = cache.as_ref().filter(|_| quick_wanted).and_then(|_| {
        let mut positions = [0usize; vertex_cache::SAMPLE_WORDS];
        let mut count = 0;
        for position in vertex_cache::sample_positions(word_count) {
            positions[count] = position;
            count += 1;
        }
        let mut samples = [0u32; vertex_cache::SAMPLE_WORDS];
        memory.read_samples(first_word, &positions[..count], &mut samples[..count])?;
        Some(vertex_cache::sample_hash(word_count, samples[..count].iter().copied()))
    });
    let mut quick_hit = None;
    if let (Some(cache), Some(mini)) = (cache.as_deref_mut(), mini) {
        if let Some((cached, weight)) = cache.find_quick(&key, mini) {
            let hit_rows = weight.map_or(gpu_rows, |weight| transform.weighted_rows(weight));
            // GPU-lit: a negative weight would turn the normals around.
            let weight_ok = gpu_lit.is_none() || weight.is_none_or(|weight| weight > 0.0);
            if weight_ok && hit_rows.in_front(&cached.bounds) && hit_rows.on_range(&cached.bounds, cache.vertices(&cached)) {
                gpu_rows = hit_rows;
                quick_hit = Some(cached.start);
            }
        }
    }
    let caching = cache.is_some();
    // `words`: the run's words (decoded); `hashed`: what its hash covers,
    // the job's whole vertex range where it can be had (`hash_words`), as
    // the copier hashed it (`copied`, `draw_stream::CopiedRange::hash`).
    let mut place = |geometry: &mut Geometry, words: &[u32], hashed: &[u32], copied: Option<u64>| -> Result<Placed, Run> {
        let hash_started = crate::cycles::start(crate::cycles::HASH);
        let hash = cache.as_ref().map(|_| copied.unwrap_or_else(|| data_hash(hashed)));
        if hash.is_some() {
            crate::cycles::add(crate::cycles::HASH, hash_started);
        }
        let mut known = false;
        let mut cpu_only = false;
        // Looked up first: a hit needs neither the words (with the copier's
        // hash) nor the weight scan below (the same bytes have the weight
        // stored with them, `vertex_cache::Cached::weight`).
        if let (Some(cache), Some(hash)) = (cache.as_deref_mut(), hash) {
            let lookup_started = crate::cycles::start(crate::cycles::RUN_LOOKUP);
            let lookup = cache.find(&key, hash, mini);
            crate::cycles::add(crate::cycles::RUN_LOOKUP, lookup_started);
            match lookup {
                Lookup::Cached(cached) => {
                    let hit_rows = cached.weight.map_or(gpu_rows, |weight| transform.weighted_rows(weight));
                    // GPU-lit: a negative weight would turn the normals around
                    // (never stored that way; as `find_quick`'s hits).
                    let weight_ok = gpu_lit.is_none() || cached.weight.is_none_or(|weight| weight > 0.0);
                    if weight_ok && hit_rows.in_front(&cached.bounds) && hit_rows.on_range(&cached.bounds, cache.vertices(&cached)) {
                        gpu_rows = hit_rows;
                        return Ok(Placed::Cache { start: cached.start });
                    }
                    known = true; // cached, but maybe partly behind the near plane or off the GE's screen now
                }
                Lookup::CpuOnly => cpu_only = true,
                Lookup::Changing => known = true, // for the GPU, but not stored
                Lookup::Unknown => {}
            }
        }
        let mut weight = None;
        // Lit runs (no direct path) too: MTX's riders hang on one bone
        // with weight 248/128; unfolded, their GPU attempt failed at every
        // run, which was then decoded and lit a second time for the CPU.
        let byte_weight = direct.is_some() || (lit && format.has_byte_weights());
        if try_gpu && byte_weight && format.weight_count() == 1 {
            weight = shared_weight(words, skew, stride, used);
            if let Some(weight) = weight {
                gpu_rows = transform.weighted_rows(weight);
            }
        }
        // GPU-lit: a weight of 0 or less would turn the normals (the normal
        // rows hold world x bone without the weight): lit on the CPU.
        let gpu_possible = try_gpu && !cpu_only && (gpu_lit.is_none() || weight.is_none_or(|weight| weight > 0.0));
        let decoded = match gpu_possible {
            true => match decode_as(geometry, words, true, &gpu_rows) {
                // (In front of the near plane as decoded; the GPU can't throw
                // away the triangles off the GE's screen range.)
                run if matches!(run, Run::NotHandled)
                    || matches!(run, Run::Recorded { .. }) && !gpu_rows.all_on_range(geometry.vertices_from(start)) =>
                {
                    geometry.truncate_vertices(start);
                    if let (Some(cache), Some(hash)) = (cache.as_deref_mut(), hash) {
                        cache.mark_cpu_only(&key, hash);
                    }
                    decode_as(geometry, words, false, &rows)
                }
                done => done,
            },
            false => decode_as(geometry, words, false, &rows),
        };
        match decoded {
            Run::Recorded { transform: 0, .. } => Ok(Placed::Frame { model_space: false }),
            Run::Recorded { .. } => {
                if let (Some(cache), Some(hash), false) = (cache.as_deref_mut(), hash, known) {
                    let vertices = geometry.vertices_from(start);
                    if let Some(cached) = cache.store(&key, hash, mini, weight, vertices, bounds_of(vertices)) {
                        geometry.truncate_vertices(start);
                        return Ok(Placed::Cache { start: cached.start });
                    }
                }
                Ok(Placed::Frame { model_space: true })
            }
            Run::NotHandled => {
                geometry.truncate_vertices(start);
                Err(Run::NotHandled)
            }
            Run::FrameFull => Err(Run::FrameFull),
        }
    };
    LAST_RUN_QUICK.store(quick_hit.is_some(), core::sync::atomic::Ordering::Relaxed);
    // The hash covers every PRIM's vertices (the job's vertex range, which
    // the copier copied and hashed), the same whoever works it out.
    let total = calls.iter().map(|call| call.count).sum::<u32>();
    let hash_words = ((skew + stride * total).div_ceil(4) as usize).max(word_count);
    let placed = match quick_hit {
        Some(start) => Ok(Placed::Cache { start }),
        None => {
            let copied = if caching { memory.copied_hash(first_word, hash_words) } else { None };
            match memory.borrow_words(first_word, hash_words) {
                Some(all) => place(geometry, &all[..word_count], all, copied),
                // Not all of the range at hand: the run's own words (hashed
                // as they are; only where the range couldn't be read whole).
                None => match memory.borrow_words(first_word, word_count) {
                    Some(words) => place(geometry, words, words, None),
                    // Too long for the copy below.
                    None if long => return Run::NotHandled,
                    None => {
                        // Across two memory blocks: copied first.
                        let mut copy = [0u32; RUN_WORDS];
                        if memory.read_words(first_word, &mut copy[..word_count]).is_none() {
                            return Run::NotHandled;
                        }
                        place(geometry, &copy[..word_count], &copy[..word_count], None)
                    }
                },
            }
        }
    };
    let (base, model_space, cached) = match placed {
        Ok(Placed::Frame { model_space }) => ((start - first_vertex) as u16, model_space, None),
        // Indices count from the start of the run's window of the cache.
        Ok(Placed::Cache { start }) => ((start - vertex_cache::window_of(start)) as u16, true, Some(vertex_cache::window_of(start))),
        Err(run) => return run,
    };
    // The vertices are in model space: the draw's transform goes along,
    // GPU-lit ones with their lights (`GpuTransform::light_set`).
    let entry_started = crate::cycles::start(crate::cycles::RUN_ENTRY);
    let mut entry = gpu_rows.gpu_transform();
    if let (true, Some(opaque), Some(lights)) = (model_space, gpu_lit, transform.lights.as_ref()) {
        match geometry.add_light_set(&lights.gpu(format.has_color(), opaque)) {
            Some(number) => {
                entry.normal_rows = transform.gpu_normal_rows(lights);
                entry.light_set[0] = number as f32;
            }
            None => {
                // The table is full: the CPU lights this run after all.
                geometry.truncate_vertices(start);
                return Run::NotHandled;
            }
        }
    }
    let transform_number = if model_space {
        match geometry.add_transform(&entry) {
            Some(number) => number,
            None => {
                // The table is full: the CPU transforms this run after all.
                geometry.truncate_vertices(start);
                return Run::NotHandled;
            }
        }
    } else {
        0
    };
    crate::cycles::add(crate::cycles::RUN_ENTRY, entry_started);

    // The triangles as index runs (`draw_flags::INDEX_RUNS`): per PRIM its
    // primitive type, vertex count and first vertex; the display thread
    // writes the triangle corners (into the GPU's index buffer, which it
    // filled by copying them before). PRIMs without a whole triangle add
    // nothing, as before.
    let runs = calls.iter().filter(|call| triangle_count(call.primitive_type, call.count) > 0).count();
    let indices_started = crate::cycles::start(crate::cycles::INDICES);
    let Some(out) = geometry.reserve_indices(3 * runs) else {
        return Run::FrameFull;
    };
    let mut records = out.chunks_exact_mut(3);
    let mut offset = base;
    for call in calls {
        if triangle_count(call.primitive_type, call.count) > 0 {
            let record = records.next().expect("reserved for every run");
            record.copy_from_slice(&[call.primitive_type as u16, call.count as u16, offset]);
        }
        offset = offset.wrapping_add(call.count as u16);
    }
    crate::cycles::add(crate::cycles::INDICES, indices_started);
    Run::Recorded { transform: transform_number, cached }
}

/// The colour rules (`frame::RawColors`) for a draw's raw runs: what
/// `Prepared::base_color` and `frame_color` do, for the shader. `None` where
/// the draw can't go raw: no GPU transform, morphing, or lights the GPU
/// path doesn't take. A fixed source colour (FIX A) goes raw as
/// `RawColors::scale` (not with lights, not as raw sprites). Lit with
/// lights (`raw_vertex::lighting::LIGHTS`): what the GPU-lit path takes
/// (`Prepared::gpu_lighting`: directional lights, the plain colour
/// function), and only formats with normals. Skinned formats (any number of
/// weights) are skinned in the shader where the run's weights differ.
fn raw_color_fields(
    prepared: &Prepared,
    material_color: u32,
    lights: Option<&crate::lighting::LightingRegisters>,
    format: VertexFormat,
) -> Option<crate::frame::RawColors> {
    use crate::frame::RawColors;
    use crate::raw_vertex::{channels, lighting, replace};
    if !may_go_raw(prepared, lights.map(|lights| lights.raw_ready(format)), format) {
        return None;
    }
    let lights = lights.filter(|_| !prepared.lighting_unused);
    // Texgen from the texture coordinates: its scale and offset in place of
    // the camera's (`Texgen::raw_form`); from the normal: its rows
    // (`Texgen::raw_rows`).
    let (texgen, texgen_v, texgen_source) = match prepared.texgen {
        None => ([0.0; 4], [0.0; 4], [0.0; 4]),
        Some(texgen) => match (texgen.raw_form(format), texgen.raw_rows(format, lights.is_some())) {
            (Some(uv), _) => (uv, [0.0; 4], [1.0, 0.0, 0.0, 0.0]),
            (None, Some([u, v])) => (u, v, [2.0, 0.0, 0.0, 0.0]),
            (None, None) => return None, // can't happen: `may_go_raw`
        },
    };
    if lights.is_some() {
        let opaque = prepared.gpu_lighting()?;
        // White without a vertex colour (the light set's materials are used
        // then); alpha forced only for unblended draws, as the light set does.
        return Some(RawColors {
            material: [255.0; 4],
            ambient: [0.0; 4],
            emissive: [0.0; 4],
            rules: [lighting::LIGHTS, if opaque { 1.0 } else { 0.0 }, replace::NONE, 0.0],
            scale: [0.0; 4],
            texgen,
            texgen_v,
            texgen_source,
        });
    }
    let textured = prepared.draw.flags & draw_flags::TEXTURED != 0;
    let replacing = match prepared.function {
        TEXTURE_FUNCTION_REPLACE if textured && prepared.uses_texture_alpha => replace::ALL,
        TEXTURE_FUNCTION_REPLACE if textured => replace::RGB,
        _ => replace::NONE,
    };
    let opaque = if prepared.blending { 0.0 } else { 1.0 };
    let (lit, material, ambient, emissive) = match &prepared.ambient_lighting {
        Some(light) => (
            if light.vertex_ambient { lighting::VERTEX_MATERIAL } else { lighting::MATERIAL },
            channels(light.material),
            channels(light.ambient),
            channels(light.emissive),
        ),
        None => (lighting::NONE, channels(material_color), [0.0; 4], [0.0; 4]),
    };
    let doubled = if prepared.double_source_alpha { 1.0 } else { 0.0 };
    let scale = prepared.source_scale.map_or([0.0; 4], |scale| {
        let [r, g, b, _] = channels(scale);
        [r, g, b, 1.0]
    });
    Some(RawColors { material, ambient, emissive, rules: [lit, opaque, replacing, doubled], scale, texgen, texgen_v, texgen_source })
}

/// Whether a draw's runs can go raw (`raw_color_fields` gives colour rules),
/// without working the rules out: the producer asks it for every batch so
/// the copier doesn't hash vertices nobody looks up
/// (`draw_stream::QueuedDraw::hash_vertices`).
///
/// `lights_gpu_ready`: `None` without lights, else whether the raw
/// programs can light with them (`LightingRegisters::raw_ready`).
fn may_go_raw(prepared: &Prepared, lights_gpu_ready: Option<bool>, format: VertexFormat) -> bool {
    // Texgen draws only where the raw program's texture coordinates do it
    // (`Texgen::goes_raw`); the others stay on the CPU route (texgen_run.rs).
    // Logic ops' white sources too (their colours are made on the CPU).
    let lights_gpu_ready = lights_gpu_ready.filter(|_| !prepared.lighting_unused);
    if format.morph_count() != 1 || prepared.texgen.is_some_and(|texgen| !texgen.goes_raw(format, lights_gpu_ready.is_some())) || prepared.source_white || prepared.source_doubled {
        return false;
    }
    match lights_gpu_ready {
        Some(gpu_ready) => prepared.gpu_lighting().is_some() && gpu_ready && format.has_normals(),
        None => prepared.gpu_transform || prepared.raw_colored,
    }
}

/// Untextured 3D draws as raw vertices (`Prepared::raw_colored`; the display
/// draws them as textured with a white texture, the same programs and the
/// same depth arithmetic as the textured raw draws). Phantasy Star
/// Portable's character creator draws its gray bars untextured at the very
/// depth of the raw background layers under them with ">=": on the CPU
/// route their depth came out a float step below the raw layers' (two
/// arithmetics for one PSP depth), and from the right half on the bars
/// failed the test (the background showed through; Sony draws them whole).
/// Unlit or lit without lights only (lights: the CPU route), never 3D
/// rectangles (`record_raw_sprites`), and only where it makes a difference
/// (`needs_raw`). false = the CPU route, as before 2026-12-21. Debug
/// `rawcolored`.
pub static RAW_UNTEXTURED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Whether untextured `draw` comes out otherwise on the CPU route: its depth
/// counts (it can fail its depth test or writes depth; without the test none
/// is written, ppsspp-ref GPU/Software/FuncId.cpp:96), it is fogged or its
/// alpha test can fail (the display's untextured programs know neither). The
/// others gain nothing from going raw and lose what their corners give on the
/// CPU: joined with their neighbours, drawn by the plain colour programs,
/// found by what they cover. Need for Speed Underground Rivals fades its glow
/// buffer with such a draw: gone raw, the buffer went unfound (core
/// `feedback`), its glow drawn whole instead of by tile.
fn needs_raw(draw: &Draw) -> bool {
    let depth_test = draw.tests & test_flags::DEPTH_TEST != 0;
    let can_fail = (draw.tests >> test_flags::DEPTH_FUNCTION_SHIFT) & 7 != DEPTH_ALWAYS;
    let depth_counts = depth_test && (can_fail || draw.tests & test_flags::DEPTH_WRITE_DISABLED == 0);
    depth_counts || draw.flags & draw_flags::FOG != 0 || crate::zero_alpha::alpha_test_can_fail(draw.tests)
}

/// Draws lit with lights whose texture replaces the vertex colour, alpha too
/// (TEXTURE_FUNCTION replace with the texture's alpha, no separate
/// specular): the lighting shows nowhere, so they go raw as unlit draws
/// (`Prepared::lighting_unused`). The GPU's lighting only knows the modulate
/// function, and lit on the CPU they came at another depth than the raw
/// draws they lie on: Phantasy Star Portable draws the glowing parts of a
/// character's clothes again over the clothes, the same triangles with
/// ">=", and parts of them failed the test. false = the CPU route, as before
/// 2026-12-21. Debug `litreplace`.
pub static LIT_REPLACE_RAW: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Whether a batch queued now will be recorded raw (see `may_go_raw`): raw
/// vertices on (`raw_arena::ENABLED`) and a draw that allows them. Runs may
/// still fall back to the old path (no room, unreadable); they then hash
/// their words themselves.
fn goes_raw(prepared: &Prepared, lighting: Option<&crate::lighting::LightingRegisters>, format: VertexFormat) -> bool {
    crate::raw_arena::ENABLED.load(core::sync::atomic::Ordering::Relaxed)
        && may_go_raw(prepared, lighting.map(|registers| registers.raw_ready(format)), format)
}

/// `raw_color_fields` while raw vertices are on (`raw_arena::ENABLED`).
pub(crate) fn raw_colors_if_enabled(
    prepared: &Prepared,
    material_color: u32,
    lights: Option<&crate::lighting::LightingRegisters>,
    format: VertexFormat,
) -> Option<crate::frame::RawColors> {
    if !crate::raw_arena::ENABLED.load(core::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    raw_color_fields(prepared, material_color, lights, format)
}

/// Records `calls` as one raw draw (`record_raw_run`) from `draw` (the
/// prepared draw at the geometry's current end); `bounds`: indexed PRIMs'
/// lowest and highest index as the producer found them (`Job::index_bounds`).
/// False if it can't (no raw arena, or the run can't go raw): nothing is
/// recorded then, and the caller records the PRIMs the old way.
#[allow(clippy::too_many_arguments)]
fn record_raw_draw(
    geometry: &mut Geometry,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    inputs: &TransformInputs,
    (calls, bounds): (&[PrimCall], Option<(u32, u32)>),
    colors: &crate::frame::RawColors,
    cache: Option<&mut VertexCache>,
    mut draw: Draw,
) -> bool {
    let Some(raw) = cache.and_then(|cache| cache.raw.as_mut()) else {
        return false;
    };
    match record_raw_run(geometry, memory, format, layout, inputs, (calls, bounds), colors, raw) {
        Some(placed) => {
            draw.transform = placed.transform;
            // The vertices as the GPU reads them: plain vertices (an indexed
            // run's indices were converted or its vertices gathered), so no
            // index bits (one program per vertex layout).
            draw.vertex_format = format.0 & !INDEX_FORMAT_BITS;
            draw.raw_colors = placed.colors;
            draw.bones = placed.bones;
            match (placed.window, placed.listed) {
                (RawPlace::Arena(window), false) => geometry.finish_raw_draw(draw, window),
                (RawPlace::PspRam(address), false) => geometry.finish_raw_psp_draw(draw, address, layout.size),
                (RawPlace::Arena(window), true) => geometry.finish_raw_listed_draw(draw, window, false, 0),
                (RawPlace::PspRam(address), true) => geometry.finish_raw_listed_draw(draw, address, true, crate::frame::span_words(0, placed.span_end)),
            }
            true
        }
        None => {
            geometry.undo_draw(&draw);
            false
        }
    }
}

/// Records a 3D rectangles PRIM as raw sprites (`draw_flags::RAW_SPRITES`):
/// each sprite's vertex pair written four times into the raw arena, one
/// index run `[RECTANGLES, sprites, first corner]`. False (nothing recorded)
/// where it can't: raw vertices off or no arena, colour rules the sprite
/// shader doesn't do (lit with lights, skinning: it has neither), an odd
/// PRIM without a whole sprite, unreadable, or no room; the CPU path then
/// draws them.
#[allow(clippy::too_many_arguments)]
fn record_raw_sprites(
    geometry: &mut Geometry,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    inputs: &TransformInputs,
    prepared: &Prepared,
    material_color: u32,
    call: PrimCall,
    cache: Option<&mut VertexCache>,
    mut draw: Draw,
) -> bool {
    let sprites = call.count / 2;
    let drawable = crate::raw_arena::SPRITES.load(core::sync::atomic::Ordering::Relaxed);
    // Untextured: the CPU route (the sprite programs are drawn textured only).
    if !drawable || !sprites_suit_raw(format, sprites) || prepared.draw.flags & draw_flags::TEXTURED == 0 {
        return false;
    }
    let Some(colors) = raw_colors_if_enabled(prepared, material_color, inputs.lighting(), format) else {
        return false;
    };
    // The sprite program has neither lights, FIX A nor normals (nativeres_raw_sprite_v.cg).
    if colors.rules[0] == crate::raw_vertex::lighting::LIGHTS || colors.scale[3] != 0.0 || colors.texgen_from_normal() {
        return false;
    }
    let Some(raw) = cache.and_then(|cache| cache.raw.as_mut()) else {
        return false;
    };
    let stride = layout.size;
    let address = call.vertex_address;
    let skew = address & 3;
    let length = stride * (2 * sprites - 1) + format.bytes_used(layout);
    refusing(raw, fallback::UNREADABLE);
    let Some(words) = memory.borrow_words(address & !3, (skew + length).div_ceil(4) as usize) else {
        return false;
    };
    refusing(raw, fallback::TABLES_FULL);
    // Safe to view as bytes: `words` covers the PRIM (borrowed for its span).
    let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
    let source = &bytes[skew as usize..];
    let pair = 2 * stride as usize;
    let Some(tables) = geometry.raw_tables() else {
        return false;
    };
    let Some(number) = crate::raw_blocks::raw_transform(tables, inputs, None) else {
        return false;
    };
    let Some(colors_number) = tables.add_raw_colors(&colors) else {
        return false;
    };
    // A block of four pairs per sprite; whole blocks into the window, so
    // the first corner of each sprite is a multiple of 4.
    refusing(raw, fallback::ARENA_FULL);
    let Some((placed, out)) = raw.reserve(4 * pair as u32 * sprites, 4 * pair as u32) else {
        return false;
    };
    let copying = crate::phase::recorder::enter(crate::phase::recorder::ARENA);
    for (sprite, block) in out.chunks_exact_mut(4 * pair).enumerate() {
        // The last vertex may end before a whole stride: what's there.
        let start = sprite * pair;
        let end = (start + pair).min(source.len());
        for corner in block.chunks_exact_mut(pair) {
            corner[..end - start].copy_from_slice(&source[start..end]);
        }
    }
    crate::phase::recorder::leave(copying);
    let first_corner = 4 * placed.first_vertex(4 * pair as u32);
    refusing(raw, fallback::TABLES_FULL);
    let Some(record) = geometry.reserve_indices(3) else {
        return false;
    };
    record.copy_from_slice(&[primitive::RECTANGLES as u16, sprites as u16, first_corner as u16]);
    draw.transform = number;
    draw.vertex_format = format.0;
    draw.raw_colors = colors_number;
    draw.bones = 0;
    draw.flags |= draw_flags::RAW_SPRITES;
    geometry.finish_raw_draw(draw, placed.window);
    true
}

/// Whether `sprites` rectangles of this format can be raw sprites: at least
/// one, few enough for 16-bit corner numbers, no weights (the sprite program
/// doesn't skin), and not indexed: indexed rectangles name their vertices by
/// index, and the raw sprites are copied from the vertices in a row.
pub(crate) fn sprites_suit_raw(format: VertexFormat, sprites: u32) -> bool {
    sprites > 0 && sprites <= 65_536 / 4 && !format.has_weights() && format.index_format() == IndexFormat::None
}

/// Records a run of PRIMs as raw PSP vertices (`draw_flags::RAW_VERTICES`):
/// their bytes copied into the raw arena as they are, the triangles as index
/// runs counted from the arena window, a transform (with `raw_uv`) and the
/// colour rules (`colors`, see `raw_color_fields`), and the bones if the
/// shader skins it. Returns what the draw needs (`RawRun`); `None` if the
/// run can't go raw
/// (unreadable, single weights that differ, no room): the caller records it
/// the old way.
#[allow(clippy::too_many_arguments)]
fn record_raw_run(
    geometry: &mut Geometry,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    inputs: &TransformInputs,
    (calls, bounds): (&[PrimCall], Option<(u32, u32)>),
    colors: &crate::frame::RawColors,
    raw: &mut crate::raw_arena::RawArena,
) -> Option<RawRun> {
    refusing(raw, fallback::REFUSED);
    if format.index_format() != IndexFormat::None {
        return record_raw_indexed_run(geometry, memory, format, layout, inputs, (calls, bounds), colors, raw);
    }
    // All vertices up to the last PRIM's last whole triangle (as `record_3d_run`).
    let (last, before) = calls.split_last()?;
    let last_used = match last.primitive_type {
        primitive::TRIANGLES => last.count / 3 * 3,
        _ if last.count >= 3 => last.count,
        _ => 0,
    };
    let used = before.iter().map(|call| call.count).sum::<u32>() + last_used;
    if used == 0 || used > 65_536 {
        return None;
    }
    let stride = layout.size;
    let address = calls[0].vertex_address;
    let skew = address & 3;
    let length = stride * (used - 1) + format.bytes_used(layout);
    // Zero copy: the GPU reads the vertices from PSP RAM; the CPU doesn't
    // look at them.
    let in_psp_ram = memory.zero_copy(address, length);
    refusing(raw, fallback::UNREADABLE);
    let words = if in_psp_ram { &[][..] } else { memory.borrow_words(address & !3, (skew + length).div_ceil(4) as usize)? };
    refusing(raw, fallback::TABLES_FULL);
    let (number, colors_number, bones) = raw_entry(geometry, format, inputs, colors)?;
    let runs = calls.iter().filter(|call| triangle_count(call.primitive_type, call.count) > 0).count();
    refusing(raw, fallback::ARENA_FULL);
    let (window, mut first) = if in_psp_ram {
        raw.stats.psp_ram += 1;
        raw.stats.psp_ram_bytes += length;
        (RawPlace::PspRam(address), 0)
    } else {
        // Safe to view as bytes: `words` covers the run (borrowed for its span).
        let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
        let copying = crate::phase::recorder::enter(crate::phase::recorder::ARENA);
        let placed = raw.put(&bytes[skew as usize..(skew + length) as usize], stride);
        crate::phase::recorder::leave(copying);
        let placed = placed?;
        (RawPlace::Arena(placed.window), placed.first_vertex(stride))
    };
    raw.stats.lit += (colors.rules[0] == crate::raw_vertex::lighting::LIGHTS) as u32;
    refusing(raw, fallback::TABLES_FULL);
    let out = geometry.reserve_indices(3 * runs)?;
    let mut records = out.chunks_exact_mut(3);
    for call in calls {
        if triangle_count(call.primitive_type, call.count) > 0 {
            let record = records.next().expect("reserved for every run");
            record.copy_from_slice(&[call.primitive_type as u16, call.count as u16, first as u16]);
        }
        first += call.count;
    }
    Some(RawRun { transform: number, colors: colors_number, bones, window, listed: false, span_end: 0 })
}

/// A raw draw's transform (`raw_blocks::raw_transform`: its object, camera
/// and, lit by the GPU, light set), raw colours and bones (skinned formats,
/// one weight too: the program skins): `(Draw::transform, Draw::raw_colors,
/// Draw::bones)`.
fn raw_entry(
    geometry: &mut Geometry,
    format: VertexFormat,
    inputs: &TransformInputs,
    colors: &crate::frame::RawColors,
) -> Option<(u32, u32, u32)> {
    let previous = crate::phase::recorder::enter(crate::phase::recorder::RAW_ENTRY);
    let entry = raw_entry_now(geometry, format, inputs, colors);
    crate::phase::recorder::leave(previous);
    entry
}

fn raw_entry_now(
    geometry: &mut Geometry,
    format: VertexFormat,
    inputs: &TransformInputs,
    colors: &crate::frame::RawColors,
) -> Option<(u32, u32, u32)> {
    raw_table_entries(geometry.raw_tables()?, format, inputs, colors)
}

/// `raw_entry`'s work on the raw tables (also the capture thread's,
/// `frame_builder`).
pub(crate) fn raw_table_entries(
    tables: &mut crate::frame::RawTables,
    format: VertexFormat,
    inputs: &TransformInputs,
    colors: &crate::frame::RawColors,
) -> Option<(u32, u32, u32)> {
    let lit = colors.rules[0] == crate::raw_vertex::lighting::LIGHTS;
    let bones = if format.has_weights() { tables.add_bones(inputs.bones())? + 1 } else { 0 };
    let lighting = lit.then(|| (format.has_color(), colors.rules[1] != 0.0));
    let number = crate::raw_blocks::raw_transform(tables, inputs, lighting)?;
    let colors_number = tables.add_raw_colors(colors)?;
    Some((number, colors_number, bones))
}

/// Indexed PRIMs as a raw run: each index's vertex copied, in index
/// order, into the raw arena, so the GPU draws them as the plain
/// triangles, strips and fans they then are (index runs as for
/// `record_raw_run`). PPSSPP decodes the index range and keeps the
/// indices; gathering keeps our raw draws on index runs. The vertices come
/// from the job's copy (lowest..highest index, `queue_draw`). Skinned
/// formats (Monster Hunter Freedom places its static models with one 16-bit
/// weight per vertex) are skinned by the program. `None` if anything is
/// unreadable or doesn't fit (arena room may be left used).
#[allow(clippy::too_many_arguments)]
fn record_raw_gathered(
    geometry: &mut Geometry,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    inputs: &TransformInputs,
    (calls, bounds): (&[PrimCall], Option<(u32, u32)>),
    colors: &crate::frame::RawColors,
    raw: &mut crate::raw_arena::RawArena,
) -> Option<RawRun> {
    // Whole triangles of each PRIM (as `record_raw_run`'s last one).
    let used_of = |call: &PrimCall| match call.primitive_type {
        primitive::TRIANGLES => call.count / 3 * 3,
        _ if call.count >= 3 => call.count,
        _ => 0,
    };
    let used: u32 = calls.iter().map(used_of).sum();
    if used == 0 || used > 65_536 {
        return None;
    }
    let index_format = format.index_format();
    let index_size = index_format.size();
    let stride = layout.size;
    // All indices (the calls' follow each other) and the vertices they
    // name must be readable before anything is placed.
    let index_start = calls[0].index_address;
    let count: u32 = calls.iter().map(|call| call.count).sum();
    let index_skew = index_start & 3;
    let index_words = (index_skew + count * index_size).div_ceil(4) as usize;
    refusing(raw, fallback::UNREADABLE);
    memory.borrow_words(index_start & !3, index_words)?;
    let (lowest, highest) = bounds_of_job(memory, index_format, index_start, count, bounds)?;
    let span_start = calls[0].vertex_address.wrapping_add(lowest * stride);
    let span_skew = span_start & 3;
    let span_length = (highest - lowest) * stride + format.bytes_used(layout);
    let span_words = (span_skew + span_length).div_ceil(4) as usize;
    memory.borrow_words(span_start & !3, span_words)?;

    refusing(raw, fallback::ARENA_FULL);
    let (placed, out) = raw.reserve(used * stride, stride)?;
    let gathering = crate::phase::recorder::enter(crate::phase::recorder::GATHER);
    let gathered = gather_vertices(memory, format, calls, used_of, index_start, index_words, span_start, span_words, lowest, stride, out);
    crate::phase::recorder::leave(gathering);
    gathered?;
    let lit = colors.rules[0] == crate::raw_vertex::lighting::LIGHTS;
    refusing(raw, fallback::TABLES_FULL);
    let (number, colors_number, bones) = raw_entry(geometry, format, inputs, colors)?;
    let runs = calls.iter().filter(|call| used_of(call) >= 3).count();
    let out_indices = geometry.reserve_indices(3 * runs)?;
    let mut first = placed.first_vertex(stride);
    for (record, call) in out_indices.chunks_exact_mut(3).zip(calls.iter().filter(|call| used_of(call) >= 3)) {
        let take = used_of(call);
        record.copy_from_slice(&[call.primitive_type as u16, take as u16, first as u16]);
        first += take;
    }
    raw.stats.lit += lit as u32;
    raw.stats.gathered += 1;
    Some(RawRun { transform: number, colors: colors_number, bones, window: RawPlace::Arena(placed.window), listed: false, span_end: 0 })
}

/// The lowest and highest index of a job's `count` indices at
/// `index_start`: the producer's (`Job::index_bounds`, the vertex range it
/// had copied), or scanned now where the job has none (a draw recorded at
/// once, a dump's state).
fn bounds_of_job(
    memory: &mut impl PspMemory,
    format: IndexFormat,
    index_start: u32,
    count: u32,
    bounds: Option<(u32, u32)>,
) -> Option<(u32, u32)> {
    if bounds.is_some() {
        return bounds;
    }
    let scanning = crate::phase::recorder::enter(crate::phase::recorder::INDICES);
    let bounds = index_bounds(memory, format, index_start, count);
    crate::phase::recorder::leave(scanning);
    bounds
}

/// A span this many times larger than the corners it serves is gathered
/// instead of copied whole (`record_raw_indexed_run`): copying it would move
/// more bytes than gathering the corners' vertices.
pub(crate) const SPARSE_SPAN: u32 = 4;

/// Indexed PRIMs as a raw draw: their indices converted
/// (`record_raw_converted`) where `raw_arena::INDEXED_DRAWS` is on and the
/// vertex span isn't much larger than what the PRIMs use; else (and where
/// the conversion can't) each corner's vertex gathered
/// (`record_raw_gathered`).
#[allow(clippy::too_many_arguments)]
fn record_raw_indexed_run(
    geometry: &mut Geometry,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    inputs: &TransformInputs,
    (calls, bounds): (&[PrimCall], Option<(u32, u32)>),
    colors: &crate::frame::RawColors,
    raw: &mut crate::raw_arena::RawArena,
) -> Option<RawRun> {
    if crate::raw_arena::INDEXED_DRAWS.load(core::sync::atomic::Ordering::Relaxed) {
        let count: u32 = calls.iter().map(|call| call.count).sum();
        let (lowest, highest) = bounds_of_job(memory, format.index_format(), calls[0].index_address, count, bounds)?;
        let corners: u32 = calls.iter().map(|call| 3 * triangle_count(call.primitive_type, call.count)).sum();
        let span = highest - lowest + 1;
        let span_start = calls[0].vertex_address.wrapping_add(lowest.wrapping_mul(layout.size));
        let span_length = (highest - lowest) * layout.size + format.bytes_used(layout);
        // Left in PSP RAM, a span costs no copy however sparse it is.
        let in_psp_ram = memory.zero_copy(span_start, span_length);
        if in_psp_ram || span <= SPARSE_SPAN * corners {
            let converting = crate::phase::recorder::enter(crate::phase::recorder::CONVERT);
            let run = record_raw_converted(geometry, memory, format, layout, inputs, calls, colors, raw, (lowest, highest), in_psp_ram);
            crate::phase::recorder::leave(converting);
            return run;
        }
    }
    record_raw_gathered(geometry, memory, format, layout, inputs, (calls, bounds), colors, raw)
}

/// Indexed PRIMs (triangles, strips, fans; `calls`) as a raw draw that keeps
/// their indices, as PPSSPP's hardware path keeps them (DrawEngineCommon:
/// the vertex range from the lowest to the highest index decoded once, the
/// indices rebased to it): the vertices from index `lowest` to `highest`
/// copied into the raw arena in one piece (or left in PSP RAM: `in_psp_ram`,
/// zero copy), and each PRIM's whole triangles written as a triangle list of
/// 16-bit vertex numbers, `first + index - lowest`, `first` being the span's
/// first vertex in its window (0 in PSP RAM). The corners come in
/// `frame::run_indices`' order (lists 3t, 3t+1, 3t+2; strips
/// `strip_triangle`; fans 0, t+1, t+2): the triangles gathering gives, in the
/// same order and winding (`draw_flags::CULL`).
///
/// The bounds are the producer's, the indices the copier's (copied a little
/// later): an index outside them means the game rewrote the list meanwhile,
/// and the draw is turned down as unreadable. `None` where it can't (nothing
/// recorded but arena room and table entries).
#[allow(clippy::too_many_arguments)]
fn record_raw_converted(
    geometry: &mut Geometry,
    memory: &mut impl PspMemory,
    format: VertexFormat,
    layout: &VertexLayout,
    inputs: &TransformInputs,
    calls: &[PrimCall],
    colors: &crate::frame::RawColors,
    raw: &mut crate::raw_arena::RawArena,
    (lowest, highest): (u32, u32),
    in_psp_ram: bool,
) -> Option<RawRun> {
    let corners: u32 = calls.iter().map(|call| 3 * triangle_count(call.primitive_type, call.count)).sum();
    if corners == 0 || highest - lowest >= 65_536 {
        return None;
    }
    let stride = layout.size;
    let index_format = format.index_format();
    let index_start = calls[0].index_address;
    let count: u32 = calls.iter().map(|call| call.count).sum();
    let index_skew = index_start & 3;
    let index_words = (index_skew + count * index_format.size()).div_ceil(4) as usize;
    let span_start = calls[0].vertex_address.wrapping_add(lowest.wrapping_mul(stride));
    let span_skew = span_start & 3;
    let span_length = (highest - lowest) * stride + format.bytes_used(layout);

    // The span: copied into the arena, or left where it is.
    let lit = colors.rules[0] == crate::raw_vertex::lighting::LIGHTS;
    let (place, first) = if in_psp_ram {
        raw.stats.psp_ram += 1;
        raw.stats.psp_ram_bytes += span_length;
        (RawPlace::PspRam(span_start), 0)
    } else {
        refusing(raw, fallback::UNREADABLE);
        let words = memory.borrow_words(span_start & !3, (span_skew + span_length).div_ceil(4) as usize)?;
        // Safe to view as bytes: `words` covers the span (borrowed for it).
        let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
        refusing(raw, fallback::ARENA_FULL);
        let copying = crate::phase::recorder::enter(crate::phase::recorder::ARENA);
        let placed = raw.put(&bytes[span_skew as usize..(span_skew + span_length) as usize], stride);
        crate::phase::recorder::leave(copying);
        let placed = placed?;
        (RawPlace::Arena(placed.window), placed.first_vertex(stride))
    };

    refusing(raw, fallback::TABLES_FULL);
    let out = geometry.reserve_indices(corners as usize)?;
    refusing(raw, fallback::UNREADABLE);
    let words = memory.borrow_words(index_start & !3, index_words)?;
    // Safe to view as bytes: `words` covers every index.
    let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
    let indices = &bytes[index_skew as usize..];
    let converted = match index_format {
        IndexFormat::U8 => convert_indices::<1>(indices, calls, (lowest, highest), first, out),
        IndexFormat::U16 => convert_indices::<2>(indices, calls, (lowest, highest), first, out),
        _ => convert_indices::<4>(indices, calls, (lowest, highest), first, out),
    };
    if !converted {
        return None;
    }
    let (number, colors_number, bones) = raw_entry(geometry, format, inputs, colors)?;
    raw.stats.lit += lit as u32;
    raw.stats.converted += 1;
    // In PSP RAM the converted indices count from the span's first vertex
    // (`first` 0), all inside the bounds (`convert_indices` checked them).
    let span_end = if in_psp_ram { highest - lowest + 1 } else { 0 };
    Some(RawRun { transform: number, colors: colors_number, bones, window: place, listed: true, span_end })
}

/// `record_raw_converted`'s indices: each PRIM's whole triangles from
/// `indices` (the PRIMs' indices one after the other, `SIZE` bytes each,
/// little-endian) as `first + index - lowest` into `out`, in
/// `frame::run_indices`' corner order. False if an index lies outside
/// `lowest..=highest` (`out` is then partly written).
///
/// Per PRIM, not per corner: one slice of its indices and one of its
/// corners, each index read once (strips and fans keep the last two in a
/// sliding window) and the range checked once per PRIM through the largest
/// value. The corner-by-corner version (a closure per corner, a bounds
/// check per index and per corner, the primitive matched per triangle) was
/// the capture thread's largest part in MHF's intro (~945 indexed draws,
/// 11 % of the capture thread, ~4.4 ms per frame; 2026-11-19).
pub(crate) fn convert_indices<const SIZE: usize>(
    indices: &[u8],
    calls: &[PrimCall],
    (lowest, highest): (u32, u32),
    first: u32,
    out: &mut [u16],
) -> bool {
    // An index's number counted from `lowest` (wrapping: below `lowest`
    // becomes huge and fails the range check).
    #[inline(always)]
    fn number<const SIZE: usize>(index: &[u8], lowest: u32) -> u32 {
        let value = match SIZE {
            1 => index[0] as u32,
            2 => u16::from_le_bytes([index[0], index[1]]) as u32,
            _ => u32::from_le_bytes([index[0], index[1], index[2], index[3]]),
        };
        value.wrapping_sub(lowest)
    }
    let range = highest - lowest;
    // Wrapping: an out-of-range value is written before the PRIM's check refuses it.
    let corner = |value: u32| first.wrapping_add(value) as u16;
    let mut written = 0;
    let mut start = 0; // the PRIM's first index, counted from the job's first
    for call in calls {
        let count = call.count as usize;
        let triangles = triangle_count(call.primitive_type, call.count) as usize;
        let Some(source) = indices.get(start * SIZE..(start + count) * SIZE) else {
            return false;
        };
        start += count;
        let Some(target) = out.get_mut(written..written + 3 * triangles) else {
            return false;
        };
        written += 3 * triangles;
        if triangles == 0 {
            continue;
        }
        let mut source = source.chunks_exact(SIZE).map(|index| number::<SIZE>(index, lowest));
        let mut largest = 0;
        if call.primitive_type == primitive::TRIANGLES {
            for (out, value) in target.iter_mut().zip(source) {
                largest = largest.max(value);
                *out = corner(value);
            }
        } else {
            // Strips: triangle t is (t, t + 1, t + 2), every second one's
            // first two swapped (`frame::strip_triangle`); fans: (0, t + 1,
            // t + 2).
            let strip = call.primitive_type == primitive::TRIANGLE_STRIP;
            let (Some(mut a), Some(mut b)) = (source.next(), source.next()) else {
                return false;
            };
            largest = a.max(b);
            for (t, (triangle, c)) in target.chunks_exact_mut(3).zip(source).enumerate() {
                largest = largest.max(c);
                let swap = strip && t % 2 == 1;
                triangle[0] = corner(if swap { b } else { a });
                triangle[1] = corner(if swap { a } else { b });
                triangle[2] = corner(c);
                if strip {
                    a = b;
                }
                b = c;
            }
        }
        if largest > range {
            return false;
        }
    }
    true
}

/// `convert_indices` for indices whose bounds are their own (`lowest` the
/// smallest of all of them, the largest at most `lowest + 65,535`:
/// `frame_builder`'s indexed draws take the bounds from these very
/// indices), so no index can lie outside and nothing is checked. Writes the
/// same corners: `first + index - lowest` in 16 bits is the index's low 16
/// bits plus one `delta`, so each corner is one load and one add. A loop
/// per primitive type: strips two triangles per step (`a b c`, `c b d`: the
/// odd one's first two swapped without a test), fans with their first
/// index held. The shared loop of `convert_indices` worked out the swap and
/// the largest value per triangle, ~22 instructions per triangle (MHF's
/// intro: ~7,600 five-index strips per frame, ~1.1M cycles). False only if
/// `indices` or `out` are too short for `calls`.
///
/// One pointer walk over the whole draw: each PRIM costs two end checks
/// (its indices, its corners) and the type test, nothing else on entry. MHF's
/// quest draws are ~15 strips of ~4.8 indices each (9,451 strips a frame),
/// so the entry dominated: the slice form before (re-slice, `split_at`, two
/// chunk iterators and the remainder per PRIM) cost ~2.45 ms of the walk
/// for 80,874 corners (2026-11-30).
pub(crate) fn convert_indices_in_bounds<const SIZE: usize>(indices: &[u8], calls: &[PrimCall], lowest: u32, first: u32, out: &mut [u16]) -> bool {
    let delta = first.wrapping_sub(lowest) as u16;
    // The index at `at`: its low 16 bits (all of a 1- or 2-byte one, the
    // first half of a little-endian 4-byte one) plus `delta`.
    // SAFETY (callers): `at..at + SIZE` lies inside `indices`.
    #[inline(always)]
    unsafe fn corner<const SIZE: usize>(at: *const u8, delta: u16) -> u16 {
        let low = if SIZE == 1 { *at as u16 } else { u16::from_le(core::ptr::read_unaligned(at as *const u16)) };
        low.wrapping_add(delta)
    }
    let (source_end, target_end) = (indices.len(), out.len());
    let mut read = 0; // byte offset of the PRIM's first index
    let mut written = 0; // the PRIM's first corner
    for call in calls {
        let count = call.count as usize;
        let strip_triangles = count.saturating_sub(2);
        let triangles = if call.primitive_type == primitive::TRIANGLES { count / 3 } else { strip_triangles };
        let (next_read, next_written) = (read + count * SIZE, written + 3 * triangles);
        if next_read > source_end || next_written > target_end {
            return false;
        }
        // SAFETY: `read..next_read` lies inside `indices` and
        // `written..next_written` inside `out` (checked just above); every
        // read and write below stays within them (counted per type).
        unsafe {
            let source = indices.as_ptr().add(read);
            let mut target = out.as_mut_ptr().add(written);
            if call.primitive_type == primitive::TRIANGLES {
                for t in 0..3 * triangles {
                    *target.add(t) = corner::<SIZE>(source.add(t * SIZE), delta);
                }
            } else if strip_triangles > 0 {
                let mut a = corner::<SIZE>(source, delta);
                let mut b = corner::<SIZE>(source.add(SIZE), delta);
                let mut at = source.add(2 * SIZE);
                if call.primitive_type == primitive::TRIANGLE_STRIP {
                    // Triangles 2k and 2k + 1 of indices a b c d: a b c, c b d.
                    let mut left = strip_triangles;
                    while left >= 2 {
                        let c = corner::<SIZE>(at, delta);
                        let d = corner::<SIZE>(at.add(SIZE), delta);
                        *target = a;
                        *target.add(1) = b;
                        *target.add(2) = c;
                        *target.add(3) = c;
                        *target.add(4) = b;
                        *target.add(5) = d;
                        (a, b) = (c, d);
                        at = at.add(2 * SIZE);
                        target = target.add(6);
                        left -= 2;
                    }
                    // An odd count of triangles: the last one, even, a b c.
                    if left == 1 {
                        *target = a;
                        *target.add(1) = b;
                        *target.add(2) = corner::<SIZE>(at, delta);
                    }
                } else {
                    // Fans: triangle t is (0, t + 1, t + 2).
                    for _ in 0..strip_triangles {
                        let c = corner::<SIZE>(at, delta);
                        *target = a;
                        *target.add(1) = b;
                        *target.add(2) = c;
                        b = c;
                        at = at.add(SIZE);
                        target = target.add(3);
                    }
                }
            }
        }
        (read, written) = (next_read, next_written);
    }
    true
}

/// `record_raw_gathered`'s copy: each index's vertex, in index order, into
/// `out` (one stride each, a short last vertex filled with zeros). The
/// number of bytes written; `None` if the indices or the span can't be read.
#[allow(clippy::too_many_arguments)]
fn gather_vertices(
    memory: &mut impl PspMemory,
    format: VertexFormat,
    calls: &[PrimCall],
    used_of: impl Fn(&PrimCall) -> u32,
    index_start: u32,
    index_words: usize,
    span_start: u32,
    span_words: usize,
    lowest: u32,
    stride: u32,
    out: &mut [u8],
) -> Option<usize> {
    let index_format = format.index_format();
    let index_size = index_format.size();
    let index_skew = index_start & 3;
    let span_skew = span_start & 3;
    let mut written = 0usize;
    let mut position = 0u32; // index number from `index_start`
    let mut indices = [0u32; 64];
    for call in calls {
        let take = used_of(call);
        let mut done = 0;
        while done < take {
            let chunk = ((take - done) as usize).min(indices.len());
            {
                let words = memory.borrow_words(index_start & !3, index_words)?;
                // Safe to view as bytes: `words` covers every index.
                let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
                for (n, index) in indices[..chunk].iter_mut().enumerate() {
                    let at = (index_skew + (position + done + n as u32) * index_size) as usize;
                    *index = match index_format {
                        IndexFormat::U8 => bytes[at] as u32,
                        IndexFormat::U16 => u16::from_le_bytes([bytes[at], bytes[at + 1]]) as u32,
                        _ => u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]),
                    };
                }
            }
            let words = memory.borrow_words(span_start & !3, span_words)?;
            // Safe to view as bytes: `words` covers the span.
            let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
            for &index in &indices[..chunk] {
                // Indices outside the span (the game rewrote them after the
                // producer found the bounds): turned down as unreadable.
                let from = (span_skew as usize).wrapping_add((index.wrapping_sub(lowest) as usize).wrapping_mul(stride as usize));
                if from >= bytes.len() {
                    return None;
                }
                // The span's last vertex may end after its last used byte.
                let length = (stride as usize).min(bytes.len() - from);
                out[written..written + length].copy_from_slice(&bytes[from..from + length]);
                out[written + length..written + stride as usize].fill(0);
                written += stride as usize;
            }
            done += chunk as u32;
        }
        position += call.count;
    }
    Some(written)
}

/// What `record_raw_run` gives the draw: its `Draw::transform`,
/// `Draw::raw_colors` and `Draw::bones`, where its indices count vertices
/// from (`Draw::first_vertex`), and whether they are a plain triangle list
/// (`listed`: converted indices) or index runs.
struct RawRun {
    transform: u32,
    colors: u32,
    bones: u32,
    window: RawPlace,
    listed: bool,
    /// Listed in PSP RAM: one past the highest vertex number of its indices
    /// (`Geometry::finish_raw_listed_draw`), else 0.
    span_end: u32,
}

/// Where a raw run's vertices are.
enum RawPlace {
    /// Copied into the raw arena: the window's byte offset.
    Arena(u32),
    /// Left in PSP RAM (zero copy): the PSP address of its first vertex.
    PspRam(u32),
}

/// What `decode_run` needs of a run besides its memory and rows (worked
/// out by `record_3d_run_now`).
struct RunDecode<'a> {
    used: usize,
    skew: u32,
    stride: u32,
    first_vertex: u32,
    format: VertexFormat,
    layout: &'a VertexLayout,
    transform: &'a Transform,
    /// Fields read directly (`store_direct_run_as`).
    direct: Option<CommonLayout>,
    common: Option<CommonLayout>,
    /// Lit on the GPU (`store_gpu_lit_run`) when transformed there.
    gpu_lit: bool,
    color: RunColor<'a>,
}

/// `record_3d_run_now`'s decoding of a run's words into the geometry, for
/// the GPU (`gpu_transform`) or the CPU. Generic over nothing, and never
/// inlined: the decoders it inlines (~35 KiB) are compiled once, not once
/// per PSP memory type and caller (2026-11-25: 4 copies in the release
/// plugin, 6 in the debug one).
#[inline(never)]
fn decode_run(geometry: &mut Geometry, decoding: &RunDecode, words: &[u32], gpu_transform: bool, rows: &RowTransform) -> Run {
    let RunDecode { used, skew, stride, first_vertex, format, layout, transform, direct, common, gpu_lit, color } = *decoding;
    // The colour by a plain type, not a closure: in this one big function
    // LLVM outlined a colour closure, a call per vertex (GoW recorder +1 ms,
    // 2026-11-25); `RunColor::of` is always inlined.
    let run_color = &color;
    let run = RunInput { words, used, skew, stride, first_vertex };
    if let Some(common) = direct {
        return if gpu_transform {
            store_direct_run_as::<true>(geometry, &run, format, transform, rows, &common, run_color)
        } else {
            store_direct_run_as::<false>(geometry, &run, format, transform, rows, &common, run_color)
        };
    }
    if gpu_transform && gpu_lit {
        return store_gpu_lit_run(geometry, &run, format, layout, transform, rows);
    }
    if let Some(lighting) = &transform.vertex_lighting() {
        return if gpu_transform {
            store_lit_run::<true>(geometry, &run, format, layout, transform, rows, lighting, run_color)
        } else {
            store_lit_run::<false>(geometry, &run, format, layout, transform, rows, lighting, run_color)
        };
    }
    // One loop per decoder (each call is inlined and compiled on its own).
    if gpu_transform {
        store_decoded_run::<true>(geometry, &run, format, layout, common, transform, rows, run_color)
    } else {
        store_decoded_run::<false>(geometry, &run, format, layout, common, transform, rows, run_color)
    }
}

/// Where a run's vertices are (see `record_3d_run`).
struct RunInput<'a> {
    /// The run's memory, from the word holding its first byte.
    words: &'a [u32],
    used: usize,
    /// Where the first vertex starts in `words`, in bytes.
    skew: u32,
    stride: u32,
    first_vertex: u32,
}

/// `store_run` for unskinned (`SKINNED` false) and single-weight vertices
/// of a common layout: each field read with one load
/// (`VertexFormat::read_common_unskinned`), the transform in locals
/// (`RowTransform`, NEON on the Vita). A single-weight vertex whose weight
/// is the one folded into the rows (`RowTransform::weight`: 1.0, or the
/// run's for the GPU) uses the rows with the bone folded in, like
/// `Transform::frame_vertex`; others go through `frame_vertex`.
fn store_direct_run<const COLOR: u32, const SKINNED: bool, const GPU: bool>(
    geometry: &mut Geometry,
    run: &RunInput,
    transform: &Transform,
    rows: &RowTransform,
    common: &CommonLayout,
    run_color: &RunColor,
) -> Run {
    let start = run.words.as_ptr() as *const u8;
    let mut marks = RangeMarks::new(&transform.screen_range());
    for index in 0..run.used as u32 {
        // Safe: `record_3d_run` made `words` cover every field of the run's
        // `used` vertices (its span), and checked the first starts at an even
        // address; the stride of a format with 16-bit fields is even.
        let (vertex, (position, texcoord, color)) = unsafe {
            let vertex = start.add((run.skew + run.stride * index) as usize);
            (vertex, VertexFormat::read_common_unskinned::<COLOR>(vertex, common))
        };
        let color = run_color.of(color);
        let screen = if SKINNED {
            // Safe: as above.
            let weight = unsafe { VertexFormat::read_first_weight(vertex) } as f32 * (1.0 / 128.0);
            let mut weights = [0.0; MAX_WEIGHTS];
            weights[0] = weight;
            // The rows fold in the bone x their weight (1, or the run's
            // weight: `Transform::weighted_rows`).
            if weight == rows.weight {
                vertex_with_rows::<GPU>(rows, position, texcoord, color)
            } else if GPU {
                None // skinned on the CPU: the run goes the CPU path
            } else {
                transform.frame_vertex(&Raw3d { position, texcoord, color: None, weights }, color)
            }
        } else {
            vertex_with_rows::<GPU>(rows, position, texcoord, color)
        };
        let Some(screen) = screen else {
            return Run::NotHandled;
        };
        if !GPU {
            marks.note(screen.x, screen.y);
        }
        if geometry.add_vertex(run.first_vertex, screen).is_none() {
            return Run::FrameFull;
        }
    }
    if !marks.all_inside() {
        return Run::NotHandled; // the general path throws triangles away
    }
    recorded::<GPU>()
}

/// The weight all `used` vertices of a single-weight run share (8-bit
/// weights, the first byte of each vertex, as `store_direct_run` reads
/// them), or `None` if they differ. Reads one byte per vertex: cheap next
/// to decoding, so it's done for cache hits too. (The CPU path's runs; raw
/// draws are skinned by the program, `raw_blocks`.)
fn shared_weight(words: &[u32], skew: u32, stride: u32, used: usize) -> Option<f32> {
    // Safe to view as bytes: `words` covers the run's span (`record_3d_run`).
    let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
    let weight_at = |index: usize| bytes.get((skew + stride * index as u32) as usize).copied();
    let first = weight_at(0)?;
    (1..used).all(|index| weight_at(index) == Some(first)).then_some(first as f32 * (1.0 / 128.0))
}

/// A vertex from its raw fields with the fast path's rows: in screen space
/// (`RowTransform::apply`), or for the GPU in model space
/// (`RowTransform::model_vertex`). `None` behind the near plane.
#[inline(always)]
fn vertex_with_rows<const GPU: bool>(rows: &RowTransform, position: [f32; 3], texcoord: [f32; 2], color: u32) -> Option<FrameVertex> {
    if GPU {
        rows.model_vertex(position, texcoord, color)
    } else {
        rows.apply(position, texcoord, color)
    }
}

/// What the store loops below return for a recorded run: the vertices in
/// model space (`transform` 1, `record_3d_run` then adds the table entry)
/// or in screen space (0).
fn recorded<const GPU: bool>() -> Run {
    Run::Recorded { transform: GPU as u32, cached: None }
}

/// How `record_3d_run` may record a run for the GPU transform: `wanted`
/// (`Prepared::gpu_transform`), and with the vertex cache, if there is one
/// (`colors`: `Prepared::color_key`).
struct GpuRun<'a> {
    wanted: bool,
    cache: Option<&'a mut VertexCache>,
    colors: u32,
    /// `Prepared::gpu_lighting`.
    lighting: Option<bool>,
}

/// `vertex_cache::RunKey::colors` of GPU-lit runs: their vertices hold the
/// raw vertex colour (and the packed normal), whatever the draw state.
const GPU_LIT_COLORS: u32 = 0x4C49_5452;

/// Where `record_3d_run` put a run's vertices.
enum Placed {
    /// In the frame, in model space or not.
    Frame { model_space: bool },
    /// In the vertex cache, from this vertex on.
    Cache { start: u32 },
}

/// `store_direct_run` for the format's colour and weights.
fn store_direct_run_as<const GPU: bool>(
    geometry: &mut Geometry,
    run: &RunInput,
    format: VertexFormat,
    transform: &Transform,
    rows: &RowTransform,
    common: &CommonLayout,
    run_color: &RunColor,
) -> Run {
    match (format.has_weights(), format.color_format_bits()) {
        (false, 4) => store_direct_run::<4, false, GPU>(geometry, run, transform, rows, common, run_color),
        (false, 5) => store_direct_run::<5, false, GPU>(geometry, run, transform, rows, common, run_color),
        (false, 6) => store_direct_run::<6, false, GPU>(geometry, run, transform, rows, common, run_color),
        (false, _) => store_direct_run::<0, false, GPU>(geometry, run, transform, rows, common, run_color),
        (true, 4) => store_direct_run::<4, true, GPU>(geometry, run, transform, rows, common, run_color),
        (true, 5) => store_direct_run::<5, true, GPU>(geometry, run, transform, rows, common, run_color),
        (true, 6) => store_direct_run::<6, true, GPU>(geometry, run, transform, rows, common, run_color),
        (true, _) => store_direct_run::<0, true, GPU>(geometry, run, transform, rows, common, run_color),
    }
}

/// `store_run` with the decoder for the format (one loop per decoder).
fn store_decoded_run<const GPU: bool>(
    geometry: &mut Geometry,
    run: &RunInput,
    format: VertexFormat,
    layout: &VertexLayout,
    common: Option<CommonLayout>,
    transform: &Transform,
    rows: &RowTransform,
    run_color: &RunColor,
) -> Run {
    let color = |_: &VertexBytes, raw: &Raw3d| Some(run_color.of(raw.color));
    match (common, format.color_format_bits()) {
        (Some(common), 4) => store_run::<GPU>(geometry, run, transform, rows, color, |bytes| Some(VertexFormat::decode_common::<4>(bytes, &common))),
        (Some(common), 5) => store_run::<GPU>(geometry, run, transform, rows, color, |bytes| Some(VertexFormat::decode_common::<5>(bytes, &common))),
        (Some(common), 6) => store_run::<GPU>(geometry, run, transform, rows, color, |bytes| Some(VertexFormat::decode_common::<6>(bytes, &common))),
        (Some(common), _) => store_run::<GPU>(geometry, run, transform, rows, color, |bytes| Some(VertexFormat::decode_common::<0>(bytes, &common))),
        (None, _) => store_run::<GPU>(geometry, run, transform, rows, color, |bytes| format.decode_3d(bytes, layout)),
    }
}

/// The GPU-lit counterpart of `store_run::<true>`: vertices in model space
/// with their raw colour (white without one) and their normal packed into
/// `w` (`lighting::pack_normal`); nativeres_3d_v.cg lights them. Normals of
/// several-bone vertices are skinned here (as their positions), single-bone
/// and unskinned ones stay raw (`Transform::gpu_normal_rows`). A vertex the
/// GPU can't take (zero normal, a weight not folded into the rows, no
/// normal on a one-bone draw) leaves the run to the CPU.
fn store_gpu_lit_run(geometry: &mut Geometry, run: &RunInput, format: VertexFormat, layout: &VertexLayout, transform: &Transform, rows: &RowTransform) -> Run {
    let has_normals = layout.normal_offset.is_some();
    if !has_normals && format.has_weights() && !transform.skins_normals() {
        return Run::NotHandled; // (0, 0, 1) must not go through the bone
    }
    // MTX's lit formats (16-bit positions and texture coordinates, 8-bit
    // normals, its riders and bikes): one loop per colour format with the
    // fields at fixed offsets, as `store_decoded_run` (the general decoders
    // per vertex made lit runs ~55% dearer than unlit ones on the Vita).
    if let (Some(common), Some(normal_offset), true) = (format.common_layout(layout), layout.normal_offset, format.has_s8_normals()) {
        return match format.color_format_bits() {
            4 => store_gpu_lit_common::<4>(geometry, run, transform, rows, &common, normal_offset),
            5 => store_gpu_lit_common::<5>(geometry, run, transform, rows, &common, normal_offset),
            6 => store_gpu_lit_common::<6>(geometry, run, transform, rows, &common, normal_offset),
            _ => store_gpu_lit_common::<0>(geometry, run, transform, rows, &common, normal_offset),
        };
    }
    let decode = |bytes: &VertexBytes| format.decode_3d(bytes, layout);
    let normal = |bytes: &VertexBytes| if has_normals { format.decode_normal(bytes, layout) } else { Some([0.0, 0.0, 1.0]) };
    if transform.skins_normals() {
        store_gpu_lit_skinned(geometry, run, transform, decode, normal)
    } else {
        store_gpu_lit_unskinned(geometry, run, transform, rows, decode, |bytes| normal(bytes).map(pack_normal))
    }
}

/// `store_gpu_lit_run` for a `CommonLayout` with 8-bit normals, its colour
/// format (VERTEX_TYPE bits 2..4) fixed at compile time.
fn store_gpu_lit_common<const COLOR: u32>(
    geometry: &mut Geometry,
    run: &RunInput,
    transform: &Transform,
    rows: &RowTransform,
    common: &CommonLayout,
    normal_offset: u32,
) -> Run {
    let decode = |bytes: &VertexBytes| Some(VertexFormat::decode_common::<COLOR>(bytes, common));
    if transform.skins_normals() {
        let normal = |bytes: &VertexBytes| Some(VertexFormat::s8_normal(bytes, normal_offset).map(|byte| byte as i8 as f32 * (1.0 / 128.0)));
        store_gpu_lit_skinned(geometry, run, transform, decode, normal)
    } else {
        // Raw 8-bit normals pack from their bytes (`pack_s8_normal`).
        let packed = |bytes: &VertexBytes| Some(pack_s8_normal(VertexFormat::s8_normal(bytes, normal_offset)));
        store_gpu_lit_unskinned(geometry, run, transform, rows, decode, packed)
    }
}

/// The GPU-lit loop for vertices whose normals stay raw (unskinned or on
/// one bone: `Transform::gpu_normal_rows` turns them on the GPU). `packed`
/// gives a vertex's packed normal; a zero normal, or a weight the rows
/// don't fold in, leaves the run to the CPU.
#[inline(always)]
fn store_gpu_lit_unskinned(
    geometry: &mut Geometry,
    run: &RunInput,
    transform: &Transform,
    rows: &RowTransform,
    decode: impl Fn(&VertexBytes) -> Option<Raw3d>,
    packed: impl Fn(&VertexBytes) -> Option<u32>,
) -> Run {
    let rows = *rows;
    for index in 0..run.used as u32 {
        let bytes = VertexBytes::new(run.words, run.skew + run.stride * index);
        let (Some(raw), Some(packed)) = (decode(&bytes), packed(&bytes)) else {
            return Run::NotHandled;
        };
        if packed == 0 || !transform.uses_these_rows(&rows, &raw.weights) {
            return Run::NotHandled;
        }
        let Some(mut vertex) = rows.model_vertex(raw.position, raw.texcoord, raw.color.unwrap_or(0xFFFF_FFFF)) else {
            return Run::NotHandled;
        };
        vertex.w = f32::from_bits(packed);
        if geometry.add_vertex(run.first_vertex, vertex).is_none() {
            return Run::FrameFull;
        }
    }
    recorded::<true>()
}

/// The GPU-lit loop for several-bone vertices: position and normal skinned
/// here in one pass (`Transform::skin_position_and_normal`), the normal
/// packed by its direction (`pack_scaled_normal`).
#[inline(always)]
fn store_gpu_lit_skinned(
    geometry: &mut Geometry,
    run: &RunInput,
    transform: &Transform,
    decode: impl Fn(&VertexBytes) -> Option<Raw3d>,
    normal: impl Fn(&VertexBytes) -> Option<[f32; 3]>,
) -> Run {
    let skinned = transform.skinned_row_transform();
    for index in 0..run.used as u32 {
        let bytes = VertexBytes::new(run.words, run.skew + run.stride * index);
        let (Some(raw), Some(normal)) = (decode(&bytes), normal(&bytes)) else {
            return Run::NotHandled;
        };
        let (position, normal) = transform.skin_position_and_normal(&raw, normal);
        let packed = pack_scaled_normal(normal);
        if packed == 0 {
            return Run::NotHandled;
        }
        let Some(mut vertex) = skinned.model_vertex(position, raw.texcoord, raw.color.unwrap_or(0xFFFF_FFFF)) else {
            return Run::NotHandled;
        };
        vertex.w = f32::from_bits(packed);
        if geometry.add_vertex(run.first_vertex, vertex).is_none() {
            return Run::FrameFull;
        }
    }
    recorded::<true>()
}

/// `store_run` for lit draws with lights: each vertex's normal read too and
/// its colour lit (`Transform::lit_color`). MTX Mototrax: its riders and
/// bikes, ~2,200 PRIMs per race frame.
fn store_lit_run<const GPU: bool>(
    geometry: &mut Geometry,
    run: &RunInput,
    format: VertexFormat,
    layout: &VertexLayout,
    transform: &Transform,
    rows: &RowTransform,
    lighting: &VertexLighting,
    run_color: &RunColor,
) -> Run {
    let has_normals = layout.normal_offset.is_some();
    // Vertices with nothing to light them by but the draw's own state: one
    // colour, worked out once.
    let alike = !has_normals && layout.color_offset.is_none() && lighting.same_without_normals() && LIT_ONCE.load(core::sync::atomic::Ordering::Relaxed);
    let blank = Raw3d { position: [0.0; 3], texcoord: [0.0; 2], color: None, weights: [0.0; MAX_WEIGHTS] };
    let shared = alike.then(|| run_color.of(Some(lighting.color(&blank, None))));
    let color = |bytes: &VertexBytes, raw: &Raw3d| {
        if shared.is_some() {
            return shared;
        }
        let normal = if has_normals { Some(format.decode_normal(bytes, layout)?) } else { None };
        Some(run_color.of(Some(lighting.color(raw, normal))))
    };
    store_run::<GPU>(geometry, run, transform, rows, color, |bytes| format.decode_3d(bytes, layout))
}

/// Decodes (`decode` reads one vertex's fields), transforms and stores a
/// run's vertices, `color` giving each vertex's colour (`None`:
/// unreadable). `rows`: the run's (`Transform::rows`, or `weighted_rows`
/// for a run of one shared weight). Always inlined, so each decoder gets a
/// loop of its own with nothing but its fields in it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store_run<const GPU: bool>(
    geometry: &mut Geometry,
    run: &RunInput,
    transform: &Transform,
    rows: &RowTransform,
    color: impl Fn(&VertexBytes, &Raw3d) -> Option<u32>,
    decode: impl Fn(&VertexBytes) -> Option<Raw3d>,
) -> Run {
    // The unskinned case in locals (copied: kept in registers), the rest as before.
    let rows = *rows;
    // Several weights, for the GPU: skinned here, the rest on the GPU
    // (`Transform::skins_several_bones`).
    let skinned = (GPU && transform.skins_several_bones()).then(|| transform.skinned_row_transform());
    let mut marks = RangeMarks::new(&transform.screen_range());
    for index in 0..run.used as u32 {
        let bytes = VertexBytes::new(run.words, run.skew + run.stride * index);
        let Some(raw) = decode(&bytes) else {
            return Run::NotHandled;
        };
        let Some(color) = color(&bytes, &raw) else {
            return Run::NotHandled;
        };
        let screen = if transform.uses_these_rows(&rows, &raw.weights) {
            vertex_with_rows::<GPU>(&rows, raw.position, raw.texcoord, color)
        } else if let Some(skinned) = &skinned {
            vertex_with_rows::<true>(skinned, transform.skin_position(&raw), raw.texcoord, color)
        } else if GPU {
            None // one weight, not the run's: the run goes the CPU path
        } else {
            transform.frame_vertex(&raw, color)
        };
        let Some(screen) = screen else {
            return Run::NotHandled;
        };
        if !GPU {
            marks.note(screen.x, screen.y);
        }
        if geometry.add_vertex(run.first_vertex, screen).is_none() {
            return Run::FrameFull;
        }
    }
    if !marks.all_inside() {
        return Run::NotHandled; // the general path throws triangles away
    }
    recorded::<GPU>()
}

/// Why a draw couldn't be recorded.
enum Failure {
    /// Some of its vertices couldn't be read.
    Unreadable,
    /// The frame (or the draw's 16-bit index range) is full.
    FrameFull,
}

/// A 3D vertex after the transform.
#[derive(Clone, Copy, PartialEq)]
enum Corner {
    /// Its data couldn't be read.
    Unreadable,
    /// Behind the near plane: its triangles must be cut (rare, done anew).
    BehindNearPlane,
    /// In front of it, off the GE's screen range: its triangles are thrown
    /// away (`near_cut`).
    OffRange,
    /// On the screen, but the frame has no room left for it.
    FrameFull,
    /// Stored in the frame: its number within the draw (for the indices).
    OnScreen(u16),
}

/// The last few transformed vertices of a draw, by vertex number. A strip
/// uses vertices n-2, n-1, n for triangle n, a fan 0, n-1, n: keeping the
/// first vertex and the last three means every vertex is transformed once
/// (MTX Mototrax: ~3000 strips per frame).
struct CornerCache {
    first: Option<Corner>,
    recent: [(u32, Corner); 3],
}

impl CornerCache {
    fn new() -> Self {
        CornerCache { first: None, recent: [(u32::MAX, Corner::Unreadable); 3] }
    }

    #[inline]
    fn get(&mut self, index: u32, make: impl FnOnce(u32) -> Corner) -> Corner {
        if index == 0 {
            if let Some(first) = self.first {
                return first;
            }
        }
        let slot = &mut self.recent[index as usize % 3];
        if slot.0 != index {
            *slot = (index, make(index));
            if index == 0 {
                self.first = Some(slot.1);
            }
        }
        slot.1
    }
}

/// Through-mode corners are made once per vertex of a strip or fan (true,
/// default) or for every triangle again (false, as before 2026-12-24): the
/// same vertices either way. Debug `throughcorners`, replay
/// NATIVERES_THROUGH_CORNERS.
pub static THROUGH_CORNERS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The last corners made of a through-mode PRIM's triangles, by vertex. Every
/// triangle still gets vertices of its own in the frame (the display's 2D
/// rules look at them three by three); only reading and converting a vertex
/// that the triangle before had is saved. God of War's fight: 329 strips of
/// ~10 vertices a frame, nearly every vertex in three triangles.
struct ThroughCorners {
    recent: [(u32, FrameVertex); 3],
    shared: bool,
}

impl ThroughCorners {
    fn new() -> Self {
        let shared = THROUGH_CORNERS.load(core::sync::atomic::Ordering::Relaxed);
        ThroughCorners { recent: [(u32::MAX, FrameVertex::default()); 3], shared }
    }

    /// Vertex `index` as made by `make` (`None`: unreadable, asked again
    /// next time).
    #[inline]
    fn get(&mut self, index: u32, make: impl FnOnce() -> Option<FrameVertex>) -> Option<FrameVertex> {
        let slot = &mut self.recent[index as usize % 3];
        if slot.0 != index || !self.shared {
            *slot = (index, make()?);
        }
        Some(slot.1)
    }
}

/// The parts of a draw that follow from the GE state alone, not from its
/// vertices: worked out once and reused while the state stays the same.
#[derive(Clone, Copy, Debug, PartialEq)]
struct DrawState {
    /// `first_vertex`, `vertex_count` and the RECTANGLES, DOUBLE_COLOR and
    /// FOG flags (with `fog_color`) are filled in per draw.
    draw: Draw,
    /// The frame's texture entry `draw.texture` (when textured), to check
    /// that it is still there when the state is reused.
    texture: TextureDescriptor,
    /// The frame's stencil state `draw.blend` names (`blend::stencil_index`),
    /// to check likewise.
    stencil: crate::blend::StencilState,
    /// 1 / texture size, to turn texel coordinates into 0..1. Sizes are
    /// powers of two, so multiplying by this is exact (the same as dividing).
    texel_scale: (f32, f32),
    /// The vertex alpha counts (blending, or a clear writing the stencil):
    /// otherwise vertices are made opaque.
    blending: bool,
    /// Source factor "fixed colour": multiplied into the colours instead.
    source_scale: Option<u32>,
    /// Doubled source alpha factors: the vertex alpha is doubled instead.
    double_source_alpha: bool,
    /// The colours' RGB made 255 (`blend::Blend::source_white`), or `mark`'s.
    source_white: bool,
    /// The draw only marks the stencil (`Prepared::mark`).
    mark: Option<blend::StencilMark>,
    /// The colours' RGB times 2 x their alpha (`blend::Blend::source_doubled`).
    source_doubled: bool,
    /// Approximations to count for every draw with this state (`approx` mask).
    approximations: u32,
    /// Textured with a palette format: the loaded palette is part of the state.
    uses_palette: bool,
}

/// The state of the last draw and what it was worked out from. Reusing it
/// gives exactly what working it out again would: same registers, same
/// palette and the same texture entry in the frame mean the same texture
/// index, palette copy and flags.
pub struct DrawStateCache {
    state: Option<DrawState>,
    state_changes: u32,
    /// The palette the state was worked out with (when it uses one): its
    /// load generation, and its address and length.
    palette_generation: u32,
    palette_key: (u32, u32),
    /// 3D draws: the last transform (see `TransformCache`).
    transforms: TransformCache,
    /// Whether textured 3D draws on the fast path are left to the GPU's
    /// transform (`frame::GpuTransform`; `Capture::set_gpu_transform`).
    /// The setting, not a cache: `forget` keeps it.
    pub gpu_transform: bool,
}

impl DrawStateCache {
    pub const fn new() -> Self {
        DrawStateCache {
            state: None,
            state_changes: 0,
            palette_generation: 0,
            palette_key: (0, 0),
            transforms: TransformCache::new(),
            gpu_transform: false,
        }
    }

    pub fn forget(&mut self) {
        self.state = None;
        self.transforms.forget();
    }

    /// True if the stored state is the one a draw with the current GE
    /// state, palette and frame has.
    fn fits(&mut self, ge: &GeState, palette: &mut LoadedPalette, catalog: &Catalog) -> bool {
        let Some(state) = &self.state else {
            return false;
        };
        if self.state_changes != ge.state_changes() {
            return false;
        }
        let texture_still_there = state.draw.flags & draw_flags::TEXTURED == 0
            || catalog.textures().get(state.draw.texture as usize) == Some(&state.texture);
        if !texture_still_there {
            return false;
        }
        // Its stencil state is in this frame's table (a new frame starts
        // an empty one).
        if let Some(index) = crate::blend::stencil_index(state.draw.blend) {
            if catalog.stencil_state(index) != Some(state.stencil) {
                return false;
            }
        }
        // Its dither matrix too.
        if state.draw.flags & draw_flags::DITHER != 0 && catalog.dither_matrix_of(&state.draw) != Some(ge_dither_matrix(ge)) {
            return false;
        }
        if !state.uses_palette || self.palette_generation == palette.generation {
            return true;
        }
        // Other palettes were loaded since: the same state if the one
        // loaded now is its palette again.
        if self.palette_key == palette.key() {
            self.palette_generation = palette.generation;
            return true;
        }
        false
    }

    fn store(&mut self, state: DrawState, ge: &GeState, palette: &mut LoadedPalette) {
        if state.uses_palette {
            self.palette_generation = palette.generation;
            self.palette_key = palette.key();
        }
        self.state = Some(state);
        self.state_changes = ge.state_changes();
    }
}

/// Draws with dithering on and a matrix of zeros are not dithered (true, the
/// default): the GE adds the matrix's value before its cut, so nothing. Need
/// for Speed Underground Rivals draws everything that way; its dithered
/// programs' extra read cost 2.4 of the race's 31.7 ms of GPU time, and the
/// add of its glow buffer had to dither the whole screen again. Debug
/// `zerodither`; acts at capture.
pub static ZERO_DITHER_OFF: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The GE's dither matrix as `Frame::dither_matrices` keeps it.
fn ge_dither_matrix(ge: &GeState) -> u64 {
    let row = |index: u8| (ge.register(op::DITHER_ROW_0 + index) & 0xFFFF) as u64;
    row(0) | row(1) << 16 | row(2) << 32 | row(3) << 48
}

/// Works out a draw's state: render target, tests, scissor, texture (added
/// to the frame with its palette) and blending. `None` if the frame is full.
fn work_out_draw_state(catalog: &mut Catalog, stats: &mut FrameStats, palette: &mut LoadedPalette, ge: &GeState) -> Option<DrawState> {
    let mut approximations = 0;
    if ge.register(op::COLOR_MASK) & 0x00FF_FFFF != 0 {
        approximations |= approx::MASKED_COLOR;
    }

    let mut draw = Draw {
        framebuffer: ge.framebuffer_address(),
        tests: test_state(ge),
        ..Draw::default()
    };
    if draw.tests & test_flags::DEPTH_TEST != 0 {
        let (address, stride) = ge.depth_buffer();
        catalog.note_depth_buffer(draw.framebuffer, address, stride);
    }
    (draw.scissor_left, draw.scissor_top, draw.scissor_right, draw.scissor_bottom) = ge.scissor();
    // 16-bit targets: the display cuts colours as the GE does
    // (`draw_flags::TARGET_FORMAT_SHIFT`); dithering not in clear mode
    // (PPSSPP neither), nor with every colour bit masked (the mask keeps
    // the colour the dither would change).
    let target = match ge.register(op::FRAMEBUFFER_PIXEL_FORMAT) & 3 {
        0 => draw_flags::TARGET_565,
        1 => draw_flags::TARGET_5551,
        2 => draw_flags::TARGET_4444,
        _ => 0,
    };
    draw.flags |= target << draw_flags::TARGET_FORMAT_SHIFT;
    let colour_masked = ge.register(op::COLOR_MASK) & 0x00FF_FFFF == 0x00FF_FFFF;
    if target != 0 && ge.register(op::DITHER_ENABLE) & 1 != 0 && !ge.is_clear_mode() && !colour_masked {
        let matrix = ge_dither_matrix(ge);
        // A matrix of zeros adds nothing: not dithered (`ZERO_DITHER_OFF`).
        if matrix != 0 || !ZERO_DITHER_OFF.load(core::sync::atomic::Ordering::Relaxed) {
            draw.flags |= draw_flags::DITHER;
            draw.tests |= (catalog.add_dither_matrix(matrix) as u32) << test_flags::DITHER_MATRIX_SHIFT;
        }
    }
    // Back-face culling; never in clear mode (`draw_flags::CULL`).
    if ge.register(op::CULL_FACE_ENABLE) & 1 != 0 && !ge.is_clear_mode() {
        draw.flags |= draw_flags::CULL | if ge.register(op::CULL) & 1 != 0 { draw_flags::CULL_CCW } else { 0 };
    }

    // Texture state. Clear-mode draws are never textured.
    let mut texel_scale = (1.0, 1.0);
    let mut texture = TextureDescriptor::default();
    let mut uses_palette = false;
    if ge.is_texture_enabled() && !ge.is_clear_mode() {
        texture = describe_current_texture(ge);
        if is_palette_format(texture.format) {
            uses_palette = true;
            let Some(place) = palette.place_in(catalog) else {
                stats.frame_overflows += 1;
                return None;
            };
            texture.palette_offset = place.offset;
            texture.palette_word_count = place.word_count;
            // Its index for now (the words aren't read yet): the hash of the
            // words once the frame is finished.
            texture.palette_hash = place.index;
        }
        texel_scale = (1.0 / texture.width as f32, 1.0 / texture.height as f32);
        // Mip levels, if the menu option wants them (`texture::MIP_MODE`).
        let mips = crate::texture::describe_levels(ge, &texture);
        if let Some(mips) = &mips {
            texture.flags |= ((mips.count - 1) as u16) << crate::frame::texture_flags::LEVELS_SHIFT;
        }
        let Some(index) = catalog.add_texture(texture) else {
            stats.frame_overflows += 1;
            return None;
        };
        draw.texture = index;
        draw.flags |= draw_flags::TEXTURED;
        if let Some(mips) = &mips {
            catalog.set_texture_levels(index, &mips.levels);
            draw.flags |= draw_flags::MIPS
                | if mips.linear { draw_flags::MIP_LINEAR } else { 0 }
                | match mips.slope_base {
                    // Slope mode (setting `slopemip`): the level per pixel.
                    Some(base) => draw_flags::pack_slope_base(base),
                    None => (mips.bias_eighths as u8 as u32) << draw_flags::MIP_BIAS_SHIFT,
                };
        }

        let filter = ge.register(op::TEXTURE_FILTER);
        let wrap = ge.register(op::TEXTURE_WRAP);
        if filter & (1 << 8) != 0 {
            draw.flags |= draw_flags::LINEAR_FILTER;
        }
        if wrap & 1 != 0 {
            draw.flags |= draw_flags::CLAMP_U;
        }
        if wrap & (1 << 8) != 0 {
            draw.flags |= draw_flags::CLAMP_V;
        }
    }

    // The target's alpha is the PSP's stencil: kept unless the draw writes
    // the stencil (`blend::alpha_write`). A clear's vertex alpha is the
    // stencil value, so it isn't made opaque (`blending` below).
    let alpha_write = blend::alpha_write(ge);
    draw.blend = blend::alpha_write_bits(alpha_write, ge.clear_writes_color());
    // A draw that only marks the stencil: the alpha written or added, its
    // alpha test in the vertex alpha (`blend::StencilMark`).
    let mark = if writes_no_color(ge) && !writes_depth(ge) { blend::stencil_mark(ge) } else { None };
    // A stencil test and a constant written, done exactly on the target's
    // alpha (`blend::stencil`): named by its index in the frame's table.
    let stencil = if mark.is_some() { blend::Stencil::Off } else { blend::stencil(ge) };
    let exact_stencil = match stencil {
        blend::Stencil::Exact(state) | blend::Stencil::Tested(state) => catalog
            .add_stencil_state(state)
            .map(|index| {
                if stencil == blend::Stencil::Tested(state) {
                    draw.blend &= !blend::BLEND_WRITES_ALPHA; // its value isn't done: kept
                }
                draw.blend |= (index as u32 + 1) << blend::BLEND_STENCIL_SHIFT
            })
            .is_some(),
        _ => mark.is_some(),
    };
    let unwritten = exact_stencil && matches!(stencil, blend::Stencil::Tested(_));
    if alpha_write == (blend::AlphaWrite::Fragment { approximated: true }) && (!exact_stencil || unwritten) {
        approximations |= approx::STENCIL_ALPHA;
    }
    let blend = if mark.is_some() { None } else { blend::translate(ge) };
    if let Some(mark) = mark {
        draw.flags |= draw_flags::BLEND;
        draw.blend = mark.blend();
        draw.tests &= !test_flags::ALPHA_TEST;
    }
    if let Some(blend) = blend {
        draw.flags |= draw_flags::BLEND;
        draw.blend |= blend.pack();
        if blend.approximated {
            approximations |= if ge.is_blend_enabled() { approx::BLEND } else { approx::ALPHA_TEST };
            if ge.is_blend_enabled() {
                stats.approx_blend = [op::BLEND_MODE, op::BLEND_FIXED_A, op::BLEND_FIXED_B].map(|opcode| ge.register(opcode) & 0x00FF_FFFF);
                stats.approx_blend_states += 1;
            }
        }
    }

    let stencil = crate::blend::stencil_index(draw.blend).and_then(|index| catalog.stencil_state(index)).unwrap_or_default();
    Some(DrawState {
        draw,
        stencil,
        texture,
        texel_scale,
        blending: blend.is_some() || mark.is_some() || alpha_write == blend::AlphaWrite::StencilClear,
        source_scale: blend.and_then(|blend| blend.source_scale),
        double_source_alpha: blend.is_some_and(|blend| blend.double_source_alpha),
        source_white: mark.is_some() || blend.is_some_and(|blend| blend.source_white),
        mark,
        source_doubled: blend.is_some_and(|blend| blend.source_doubled),
        approximations,
        uses_palette,
    })
}

/// `rgba` with its alpha doubled, at most 255.
fn double_alpha(rgba: u32) -> u32 {
    let alpha = ((rgba >> 24) * 2).min(255);
    (rgba & 0x00FF_FFFF) | alpha << 24
}

/// `rgba` with its RGB times 2 x its alpha, as the GE's blend term
/// (`frame::ge_blend_term`), at most 255 (the GE clamps the sum: the same).
fn times_double_alpha(rgba: u32) -> u32 {
    let alpha = rgba >> 24;
    let channel = |shift: u32| crate::frame::ge_blend_term((rgba >> shift) & 0xFF, 2 * alpha).min(255) << shift;
    rgba & 0xFF00_0000 | channel(0) | channel(8) | channel(16)
}

/// Blend factor "FIX": use the fixed colour from BLEND_FIXED_A / _B.
const BLEND_FACTOR_FIXED: u32 = 0xA;

/// True if the draw cannot change any visible colour: either all colour
/// bits are masked, or blending computes `source * 0 + destination * 1`
/// (fixed factors black and white), which keeps every pixel as it was.
fn writes_no_color(ge: &GeState) -> bool {
    if ge.register(op::COLOR_MASK) & 0x00FF_FFFF == 0x00FF_FFFF {
        return true;
    }
    // A logic op acts after the blend: NOOP keeps the target, the others
    // write (an INVERTED after a blend that kept the target inverts it).
    match blend::logic_op(ge) {
        Some(blend::LogicOp::Noop) => return true,
        Some(_) => return false,
        None => {}
    }
    if !ge.is_blend_enabled() || ge.is_clear_mode() {
        return false;
    }
    let blend = ge.register(op::BLEND_MODE);
    let (source, destination, equation) = (blend & 0xF, (blend >> 4) & 0xF, (blend >> 8) & 7);
    let add = 0;
    equation == add
        && source == BLEND_FACTOR_FIXED
        && ge.register(op::BLEND_FIXED_A) & 0x00FF_FFFF == 0
        && destination == BLEND_FACTOR_FIXED
        && ge.register(op::BLEND_FIXED_B) & 0x00FF_FFFF == 0x00FF_FFFF
}

/// True if a (non-clear) draw writes depth: the PSP writes depth only with
/// the depth test on.
fn writes_depth(ge: &GeState) -> bool {
    !ge.is_clear_mode() && ge.register(op::DEPTH_TEST_ENABLE) & 1 != 0 && ge.register(op::DEPTH_WRITE_DISABLE) & 1 == 0
}

/// Depth compare function "always" (ZTEST register value).
const DEPTH_ALWAYS: u32 = 1;

/// The per-pixel tests a draw runs with, packed into `Draw::tests`.
/// In clear mode the GE skips all tests and writes depth if the clear
/// asks for it: recorded as the depth test "always".
fn test_state(ge: &GeState) -> u32 {
    if ge.is_clear_mode() {
        return if ge.clear_writes_depth() { test_flags::DEPTH_TEST | DEPTH_ALWAYS << test_flags::DEPTH_FUNCTION_SHIFT } else { 0 };
    }
    let enabled = |opcode: u8| ge.register(opcode) & 1 != 0;
    let mut tests = 0;
    if enabled(op::ALPHA_TEST_ENABLE) {
        let alpha_test = ge.register(op::ALPHA_TEST);
        tests |= test_flags::ALPHA_TEST
            | (alpha_test & 7) << test_flags::ALPHA_FUNCTION_SHIFT
            | ((alpha_test >> 8) & 0xFF) << test_flags::ALPHA_REFERENCE_SHIFT
            | ((alpha_test >> 16) & 0xFF) << test_flags::ALPHA_MASK_SHIFT;
    }
    if enabled(op::DEPTH_TEST_ENABLE) {
        tests |= test_flags::DEPTH_TEST | (ge.register(op::DEPTH_TEST) & 7) << test_flags::DEPTH_FUNCTION_SHIFT;
    }
    if enabled(op::STENCIL_TEST_ENABLE) {
        tests |= test_flags::STENCIL_TEST;
    }
    if enabled(op::LOGIC_OP_ENABLE) {
        tests |= test_flags::LOGIC_OP;
    }
    if enabled(op::COLOR_TEST_ENABLE) {
        tests |= test_flags::COLOR_TEST;
    }
    if enabled(op::DEPTH_WRITE_DISABLE) {
        tests |= test_flags::DEPTH_WRITE_DISABLED;
    }
    tests
}

/// Reads the n-th vertex of the current draw, following the index buffer
/// if there is one.
///
/// Vertices are decoded straight from the memory's cache when it can lend
/// them (`PspMemory::borrow_words`), which saves copying them: most 2D draws
/// are a single rectangle of two vertices, so this runs for every draw.
struct VertexReader<'a, M: PspMemory> {
    format: VertexFormat,
    layout: &'a VertexLayout,
    memory: &'a mut M,
    /// Bytes of each vertex that are read (`VertexFormat::bytes_used`).
    used: u32,
    vertex_address: u32,
    index_address: u32,
}

impl<'a, M: PspMemory> VertexReader<'a, M> {
    /// The vertices at `vertex_address` (and their indices at
    /// `index_address`, for formats with an index buffer).
    fn new(format: VertexFormat, layout: &'a VertexLayout, memory: &'a mut M, vertex_address: u32, index_address: u32) -> Self {
        VertexReader {
            format,
            layout,
            memory,
            used: format.bytes_used(layout),
            vertex_address,
            index_address,
        }
    }

    /// The n-th vertex's fields for the 3D fast path (`VertexFormat::decode_3d`).
    #[inline]
    fn get_3d(&mut self, n: u32) -> Option<Raw3d> {
        let (format, layout) = (self.format, self.layout);
        self.decode_with(n, |bytes| format.decode_3d(bytes, layout))
    }

    /// `get_3d` and the vertex's normal (`None`: the format has none), for
    /// lit draws.
    fn get_3d_lit(&mut self, n: u32) -> Option<(Raw3d, Option<[f32; 3]>)> {
        let (format, layout) = (self.format, self.layout);
        self.decode_with(n, |bytes| {
            let raw = format.decode_3d(bytes, layout)?;
            let normal = if layout.normal_offset.is_some() { Some(format.decode_normal(bytes, layout)?) } else { None };
            Some((raw, normal))
        })
    }

    /// The n-th vertex's lit colour (before `frame_color`).
    fn lit_color(&mut self, n: u32, lighting: &VertexLighting) -> Option<u32> {
        let (raw, normal) = self.get_3d_lit(n)?;
        Some(lighting.color(&raw, normal))
    }

    /// `decode` applied to the n-th vertex's bytes.
    #[inline]
    fn decode_with<T>(&mut self, n: u32, decode: impl Fn(&VertexBytes) -> Option<T>) -> Option<T> {
        let address = self.address_of(n)?;
        let skew = address & 3;
        let words = ((skew + self.used + 3) / 4) as usize;
        if let Some(words) = self.memory.borrow_words(address & !3, words) {
            return decode(&VertexBytes::new(words, skew));
        }
        // Not lent by the memory (e.g. across two blocks): copied.
        let mut copy = [0u32; 20];
        self.memory.read_words(address & !3, copy.get_mut(..words)?)?;
        decode(&VertexBytes::new(&copy[..words], skew))
    }

    /// Where the n-th vertex of the draw is, following the index buffer.
    #[inline]
    fn address_of(&mut self, n: u32) -> Option<u32> {
        let index = self.index_of(n)?;
        Some(self.vertex_address.wrapping_add(index.wrapping_mul(self.layout.size)))
    }

    /// The n-th vertex's index (n itself without an index buffer).
    #[inline]
    fn index_of(&mut self, n: u32) -> Option<u32> {
        Some(match self.format.index_format() {
            IndexFormat::None => n,
            IndexFormat::U8 => self.memory.read_u8(self.index_address + n)? as u32,
            IndexFormat::U16 => self.memory.read_u16(self.index_address + 2 * n)? as u32,
            IndexFormat::U32 => self.memory.read_u32(self.index_address + 4 * n)?,
        })
    }

    fn get(&mut self, n: u32) -> Option<Vertex> {
        let address = self.address_of(n)?;
        let skew = address & 3;
        let words = ((skew + self.used + 3) / 4) as usize;
        if let Some(words) = self.memory.borrow_words(address & !3, words) {
            return self.format.decode(&VertexBytes::new(words, skew), self.layout);
        }
        self.format.read(self.memory, address, self.layout)
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn index_bounds_read_words_and_match_index_by_index() {
        use crate::memory::test_memory::TestMemory;
        let mut memory = TestMemory::default();
        let base = 0x0890_0000;
        // 300 u16 indices (more than one chunk) starting at a halfword
        // boundary, then unreadable memory.
        let words: Vec<u32> = (0..152u32).map(|n| ((n * 7 % 251) << 16) | (n * 13 % 509)).collect();
        memory.write(base, &words);
        for (format, address, count) in [
            (IndexFormat::U16, base + 2, 300),
            (IndexFormat::U8, base + 1, 500),
            (IndexFormat::U32, base + 4, 140),
            (IndexFormat::U16, base + 2, 400), // runs past the readable words
            (IndexFormat::U16, base + 600, 1),
        ] {
            let values: Vec<u32> = (0..count).map_while(|n| read_index(&mut memory, format, address + n * format.size())).collect();
            let expected = values.iter().min().copied().zip(values.iter().max().copied());
            assert_eq!(index_bounds(&mut memory, format, address, count), expected, "{format:?} {count}");
        }
        assert_eq!(index_bounds(&mut memory, IndexFormat::U16, 0x0A00_0000, 4), None);
    }

    use super::*;
    use crate::block_cache::{BlockCache, BlockSource, BLOCK_SIZE, BLOCK_WORDS};
    use crate::draw_stream::StreamHooks;
    use crate::frame::new_boxed_frame;
    use crate::memory::test_memory::TestMemory;

    const VERTICES: u32 = 0x0890_0000;
    /// Through mode, u16 texcoords, 8888 colour, s16 positions (16 bytes).
    const SPRITE_FORMAT: u32 = (1 << 23) | 2 | (7 << 2) | (2 << 7);

    fn cmd(opcode: u8, data: u32) -> Command {
        Command(((opcode as u32) << 24) | data)
    }

    /// Records one PRIM command with argument `prim_data`.
    fn record_prim_data(
        frame: &mut Frame,
        stats: &mut FrameStats,
        palette: &mut LoadedPalette,
        draw_states: &mut DrawStateCache,
        ge: &GeState,
        memory: &mut impl PspMemory,
        prim_data: u32,
    ) {
        record_now(frame, stats, palette, draw_states, ge, memory, &[cmd(op::PRIM, prim_data)]);
    }

    /// `record_prims` with the draw stream drained right after.
    fn record_now(
        frame: &mut Frame,
        stats: &mut FrameStats,
        palette: &mut LoadedPalette,
        draw_states: &mut DrawStateCache,
        ge: &GeState,
        memory: &mut impl PspMemory,
        prims: &[Command],
    ) {
        let mut stream = Box::new(DrawStream::new());
        let frame: *mut Frame = frame;
        // Safe: one thread; the catalog is only used here.
        let mut catalog = unsafe { Frame::catalog_raw(frame) };
        record_prims(frame, &mut catalog, stats, palette, draw_states, ge, memory, prims, &mut Queues { stream: &mut stream, builder: None });
        stream.finish(stats);
    }

    /// Writes a 16-byte sprite vertex.
    fn vertex(memory: &mut TestMemory, address: u32, x: i16, y: i16, u: u16, v: u16, color: u32) {
        memory.write(address, &[(v as u32) << 16 | u as u32, color, (y as u16 as u32) << 16 | x as u16 as u32, 0]);
    }

    /// Phantasy Star Portable sets up to three dither matrices in a frame:
    /// each draw keeps the one the GE has when it is drawn, draws of one
    /// matrix share its entry, and draws of two never merge.
    #[test]
    fn each_draw_is_dithered_with_the_matrix_set_when_it_is_drawn() {
        let mut frame = new_boxed_frame();
        let (mut stats, mut palette, mut ge) = (FrameStats::new(), LoadedPalette::new(), GeState::new());
        ge.set_register(cmd(op::FRAMEBUFFER_PIXEL_FORMAT, 1));
        ge.set_register(cmd(op::DITHER_ENABLE, 1));
        let background = [0x1d0c, 0xf3e2, 0x0c1d, 0xe2f3];
        let text = [0xf304, 0x1d2e, 0x04f3, 0x2e1d];
        let word = |rows: [u32; 4]| rows.iter().enumerate().fold(0u64, |matrix, (row, &value)| matrix | (value as u64) << (16 * row));
        let frame_pointer: *mut Frame = &mut *frame;
        // Safe: one thread; the catalog is only used here.
        let mut catalog = unsafe { Frame::catalog_raw(frame_pointer) };
        let draws = [background, text, background].map(|rows| {
            for (row, value) in rows.into_iter().enumerate() {
                ge.set_register(cmd(op::DITHER_ROW_0 + row as u8, value));
            }
            work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap().draw
        });
        drop(catalog);
        assert_eq!(draws.each_ref().map(|draw| frame.dither_matrix_of(draw)), [word(background), word(text), word(background)]);
        assert_eq!(draws[0].tests, draws[2].tests, "one entry per matrix");
        assert_ne!(draws[0].tests, draws[1].tests, "never merged");

        // More matrices than entries: the newest keeps its own.
        let frame_pointer: *mut Frame = &mut *frame;
        // Safe: as above.
        let mut catalog = unsafe { Frame::catalog_raw(frame_pointer) };
        for row_0 in 1..8 {
            ge.set_register(cmd(op::DITHER_ROW_0, row_0));
            let draw = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap().draw;
            assert_eq!(catalog.dither_matrix_of(&draw).map(|matrix| matrix & 0xFFFF), Some(row_0 as u64));
        }
    }

    /// `ge_state::DRAW_STATE_REGISTERS` is complete: for many GE states
    /// (random register values, so enables, texture formats with and
    /// without palettes, clear mode and blend modes all come up), changing
    /// any register not listed leaves the worked-out draw state the same.
    #[test]
    fn draws_into_16_bit_targets_say_so_with_their_dithering() {
        // MHF draws into a 5551 framebuffer with dithering on (guild hall,
        // 2026-11-17); FF1 and MTX into 8888 ones.
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        let mut palette = LoadedPalette::new();
        let frame_pointer: *mut Frame = &mut *frame;
        // Safe: one thread; the catalog is only used here.
        let mut catalog = unsafe { Frame::catalog_raw(frame_pointer) };
        let mut ge = GeState::new();
        ge.set_register(cmd(op::FRAMEBUFFER_PIXEL_FORMAT, 1));
        ge.set_register(cmd(op::DITHER_ENABLE, 1));
        for (row, value) in [0x000f0f, 0x00f0f1, 0x000f0f, 0x0000f1].into_iter().enumerate() {
            ge.set_register(cmd(op::DITHER_ROW_0 + row as u8, value));
        }
        let state = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
        assert_eq!(crate::frame::target_channel_bits(state.draw.flags), Some([5, 5, 5, 1]));
        assert_ne!(state.draw.flags & draw_flags::DITHER, 0);
        drop(catalog);
        let matrix = 0x000f0f | 0x00f0f1 << 16 | 0x000f0f << 32 | 0x0000f1 << 48;
        assert_eq!(frame.dither_matrix_of(&state.draw), matrix);

        // Dithering on with a matrix of zeros (all of Need for Speed
        // Underground Rivals): nothing is added, so the draw isn't dithered,
        // and the frame keeps the matrix of the draws that are.
        let frame_pointer: *mut Frame = &mut *frame;
        // Safe: as above.
        let mut catalog = unsafe { Frame::catalog_raw(frame_pointer) };
        for row in 0..4 {
            // (The registers hold 16 bits.)
            ge.set_register(cmd(op::DITHER_ROW_0 + row, 0xFF_0000));
        }
        let state = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
        assert_eq!(state.draw.flags & draw_flags::DITHER, 0);
        drop(catalog);
        assert_eq!(frame.dither_matrix_of(&state.draw), matrix);

        let frame_pointer: *mut Frame = &mut *frame;
        // Safe: as above.
        let mut catalog = unsafe { Frame::catalog_raw(frame_pointer) };
        ge.set_register(cmd(op::DITHER_ROW_0 + 3, 0x0000f1));
        let formats = [(0, Some([5, 6, 5, 0])), (2, Some([4, 4, 4, 4])), (3, None)];
        for (format, bits) in formats {
            ge.set_register(cmd(op::FRAMEBUFFER_PIXEL_FORMAT, format));
            let state = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
            assert_eq!(crate::frame::target_channel_bits(state.draw.flags), bits, "format {format}");
            assert_eq!(state.draw.flags & draw_flags::DITHER != 0, bits.is_some(), "format {format}");
        }
        // No dithering when it is off, nor in clear mode.
        ge.set_register(cmd(op::FRAMEBUFFER_PIXEL_FORMAT, 1));
        ge.set_register(cmd(op::DITHER_ENABLE, 0));
        let state = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
        assert_eq!(state.draw.flags & draw_flags::DITHER, 0);
        ge.set_register(cmd(op::DITHER_ENABLE, 1));
        ge.set_register(cmd(op::CLEAR_MODE, 1));
        let state = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
        assert_eq!(state.draw.flags & draw_flags::DITHER, 0);
        assert_ne!(state.draw.flags & draw_flags::TARGET_FORMAT_MASK, 0, "clears are still cut");
        // Nor with every colour bit masked (NFS UR's title, draw 13: a depth
        // mask drawn with dithering on): the GE adds the dither before the
        // write, and the mask keeps every colour bit (PPSSPP DrawPixel.cpp).
        ge.set_register(cmd(op::CLEAR_MODE, 0));
        ge.set_register(cmd(op::COLOR_MASK, 0xFF_FFFF));
        let state = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
        assert_eq!(state.draw.flags & draw_flags::DITHER, 0);
        // Part of the colour written: dithered.
        ge.set_register(cmd(op::COLOR_MASK, 0xFF_FF00));
        let state = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
        assert_ne!(state.draw.flags & draw_flags::DITHER, 0);
    }

    #[test]
    fn registers_left_out_of_the_draw_state_do_not_change_it() {
        use crate::ge_state::DRAW_STATE_REGISTERS;
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        let mut palette = LoadedPalette::new();
        let frame: *mut Frame = &mut *frame;
        // Safe: one thread; the catalog is only used here.
        let mut catalog = unsafe { Frame::catalog_raw(frame) };
        let mut seed = 0x1234_5678u32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed & 0xFF_FFFF
        };
        let (mut textured, mut paletted) = (0, 0);
        for _ in 0..300 {
            let mut ge = GeState::new();
            for opcode in DRAW_STATE_REGISTERS {
                ge.set_register(cmd(opcode, random()));
            }
            let expected = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
            textured += (expected.draw.flags & draw_flags::TEXTURED != 0) as u32;
            paletted += expected.uses_palette as u32;
            for opcode in (0..=255u8).filter(|opcode| !DRAW_STATE_REGISTERS.contains(opcode)) {
                let mut changed = ge.clone();
                changed.set_register(cmd(opcode, random()));
                let state = work_out_draw_state(&mut catalog, &mut stats, &mut palette, &changed).unwrap();
                assert_eq!(state, expected, "opcode {opcode:02x}");
            }
        }
        assert!(textured > 30 && paletted > 5, "textured {textured}, with palette {paletted}");
    }

    /// NFS UR's race: the screen (0x04000000) and the glow buffer
    /// (0x040cc000) both test depth in the depth buffer at 0x04088000
    /// (ZBP 0x088000, ZBW 512): the frame notes it per framebuffer, a draw
    /// without depth test notes nothing.
    #[test]
    fn draws_note_their_framebuffers_depth_buffer() {
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        let mut palette = LoadedPalette::new();
        let frame_pointer: *mut Frame = &mut *frame;
        {
            // Safe: one thread; the catalog is only used in this block.
            let mut catalog = unsafe { Frame::catalog_raw(frame_pointer) };
            let mut ge = GeState::new();
            ge.set_register(cmd(op::DEPTH_BUFFER_POINTER, 0x08_8000));
            ge.set_register(cmd(op::DEPTH_BUFFER_WIDTH, 512));
            ge.set_register(cmd(op::FRAMEBUFFER_POINTER, 0x0C_C000));
            work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
            ge.set_register(cmd(op::DEPTH_TEST_ENABLE, 1));
            ge.set_register(cmd(op::FRAMEBUFFER_POINTER, 0));
            work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
            ge.set_register(cmd(op::FRAMEBUFFER_POINTER, 0x0C_C000));
            work_out_draw_state(&mut catalog, &mut stats, &mut palette, &ge).unwrap();
        }
        assert_eq!(frame.depth_buffer_of(0x0400_0000), Some((0x0408_8000, 512)));
        assert_eq!(frame.depth_buffer_of(0x040C_C000), Some((0x0408_8000, 512)));
        assert_eq!(frame.depth_buffer_count, 2);
    }

    fn ge_for_sprites() -> GeState {
        let mut ge = GeState::new();
        ge.set_register(cmd(op::VERTEX_TYPE, SPRITE_FORMAT));
        ge.set_register(cmd(op::ALPHA_BLEND_ENABLE, 1));
        // The whole 480x272 screen (lines and points light no pixel outside).
        ge.set_register(cmd(op::SCISSOR_2, 479 | (271 << 10)));
        ge.vertex_address = VERTICES;
        ge
    }

    #[test]
    fn rectangle_becomes_two_triangles() {
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 10, 20, 0, 0, 0xFF00_0000);
        vertex(&mut memory, VERTICES + 16, 30, 40, 0, 0, 0xFFFF_FFFF);
        let ge = ge_for_sprites();
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        let mut palette = LoadedPalette::new();

        record_prim_data(&mut frame, &mut stats, &mut palette, &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);

        assert_eq!(frame.vertices().len(), 6);
        assert_eq!(frame.draws().len(), 1);
        let xs: Vec<f32> = frame.vertices().iter().map(|v| v.x).collect();
        assert_eq!(xs, vec![10.0, 30.0, 10.0, 30.0, 30.0, 10.0]);
        // Second vertex's colour for the whole rectangle.
        assert!(frame.vertices().iter().all(|v| v.color == 0xFFFF_FFFF));
    }

    /// GE lines are drawn (they were left out before 2026-12-05: Kenka
    /// Bancho's enemy health bars lost their frame, a line strip): each run
    /// of pixels the GE lights (`line::line_runs`) one quad over exactly
    /// those pixels. Through mode, integer positions are pixel corners: the
    /// line along y = 20 lights row 20 (its top corner), x 10..29; the one
    /// down x = 30 lights column 30 (its left corner), y 20..39.
    #[test]
    fn line_strip_becomes_one_quad_per_run() {
        let _lines = LINES_SWITCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 10, 20, 0, 0, 0xFF88_8888);
        vertex(&mut memory, VERTICES + 16, 30, 20, 0, 0, 0xFF88_8888);
        vertex(&mut memory, VERTICES + 32, 30, 40, 0, 0, 0xFF88_8888);
        let ge = ge_for_sprites();
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::LINE_STRIP << 16) | 3);

        assert_eq!(stats.skipped_point_line_draws, 0);
        assert_eq!(frame.draws().len(), 1);
        let corners: Vec<(f32, f32)> = frame.vertices().iter().map(|v| (v.x, v.y)).collect();
        assert_eq!(corners.len(), 12, "{corners:?}");
        let bounds = |quad: &[(f32, f32)]| {
            let xs = quad.iter().map(|c| c.0);
            let ys = quad.iter().map(|c| c.1);
            (xs.clone().fold(f32::MAX, f32::min), ys.clone().fold(f32::MAX, f32::min), xs.fold(f32::MIN, f32::max), ys.fold(f32::MIN, f32::max))
        };
        assert_eq!(bounds(&corners[..6]), (10.0, 20.0, 30.0, 21.0));
        assert_eq!(bounds(&corners[6..]), (30.0, 20.0, 31.0, 40.0));
        assert!(frame.vertices().iter().all(|v| v.color == 0xFF88_8888));
        assert_eq!(frame.draws()[0].flags & (draw_flags::CULL | draw_flags::CULL_CCW), 0);

        // Off (debug `lines 0`): left out as before.
        crate::line::LINES.store(false, core::sync::atomic::Ordering::Relaxed);
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::LINE_STRIP << 16) | 3);
        crate::line::LINES.store(true, core::sync::atomic::Ordering::Relaxed);
        assert_eq!((frame.draws().len(), stats.skipped_point_line_draws), (0, 1));

        // Textured without texture coordinates (the GE's carried UVs, not
        // kept): left out, as KB's speech bubble outlines.
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::VERTEX_TYPE, SPRITE_FORMAT & !3));
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::LINE_STRIP << 16) | 3);
        assert_eq!((frame.draws().len(), stats.skipped_point_line_draws), (0, 1));
    }

    /// Held by the tests that draw points and lines: one of them switches
    /// `line::LINES` off for a moment, and the tests run side by side.
    static LINES_SWITCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A point lights the pixel it is in: one pixel-sized quad.
    #[test]
    fn point_becomes_a_pixel_quad() {
        let _lines = LINES_SWITCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 7, 9, 0, 0, 0xFF00_00FF);
        let ge = ge_for_sprites();
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::POINTS << 16) | 1);
        let corners: Vec<(f32, f32)> = frame.vertices().iter().map(|v| (v.x, v.y)).collect();
        assert_eq!(corners.len(), 6, "{corners:?}");
        assert!(corners.iter().all(|&(x, y)| (x == 7.0 || x == 8.0) && (y == 9.0 || y == 10.0)), "{corners:?}");
    }

    #[test]
    fn textured_rectangle_has_normalised_uvs() {
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0xFFFF_FFFF);
        vertex(&mut memory, VERTICES + 16, 32, 16, 32, 16, 0xFFFF_FFFF);
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        ge.set_register(cmd(op::TEXTURE_FORMAT, 3));
        ge.set_register(cmd(op::TEXTURE_SIZE_0, 6 | (5 << 8))); // 64 x 32
        ge.set_register(cmd(op::TEXTURE_ADDRESS_0, 0x95_0000));
        ge.set_register(cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0040));
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        let mut palette = LoadedPalette::new();

        record_prim_data(&mut frame, &mut stats, &mut palette, &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);

        let texture = frame.textures()[0];
        assert_eq!((texture.width, texture.height, texture.address), (64, 32, 0x0895_0000));
        let corner = frame.vertices()[4];
        assert_eq!((corner.u, corner.v), (0.5, 0.5));
        assert!(frame.vertices().iter().all(|vertex| vertex.color == 0xFFFF_FFFF && vertex.w == 1.0));
        assert_eq!(stats.approximated_draws, 0);
    }

    #[test]
    fn texture_function_sets_the_vertex_colours() {
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0x8012_3456);
        vertex(&mut memory, VERTICES + 16, 32, 16, 32, 16, 0x8012_3456);
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        ge.set_register(cmd(op::TEXTURE_FORMAT, 3));
        ge.set_register(cmd(op::TEXTURE_SIZE_0, 6 | (5 << 8))); // 64 x 32
        ge.set_register(cmd(op::TEXTURE_ADDRESS_0, 0x95_0000));
        ge.set_register(cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0040));
        let mut colors = Vec::new();
        // Modulate; replace without and with the texture's alpha.
        for function in [0, 3, 3 | (1 << 8)] {
            ge.set_register(cmd(op::TEXTURE_FUNCTION, function));
            let mut frame = new_boxed_frame();
            let mut stats = FrameStats::new();
            record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);
            colors.push(frame.vertices()[0].color);
            assert_eq!(stats.approximated_draws, 0);
        }
        assert_eq!(colors, [0x8012_3456, 0x80FF_FFFF, 0xFFFF_FFFF]);
    }

    #[test]
    fn unblended_draws_become_opaque() {
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0x0012_3456);
        vertex(&mut memory, VERTICES + 16, 1, 1, 0, 0, 0x0012_3456);
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::ALPHA_BLEND_ENABLE, 0));
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);
        assert_eq!(frame.vertices()[0].color, 0xFF12_3456);
    }

    #[test]
    fn draws_with_all_color_bits_masked_are_not_recorded() {
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0xFFFF_FFFF);
        vertex(&mut memory, VERTICES + 16, 8, 8, 0, 0, 0xFFFF_FFFF);
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::COLOR_MASK, 0xFF_FFFF));
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);
        assert!(frame.draws().is_empty());
        assert_eq!(stats.color_masked_draws, 1);
    }

    #[test]
    fn stencil_only_draws_with_keep_blending_are_not_recorded() {
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0xFFFF_FFFF);
        vertex(&mut memory, VERTICES + 16, 8, 8, 0, 0, 0xFFFF_FFFF);
        let mut ge = ge_for_sprites();
        // source * FIXA(black) + destination * FIXB(white)
        ge.set_register(cmd(op::BLEND_MODE, 0x0AA));
        ge.set_register(cmd(op::BLEND_FIXED_A, 0));
        ge.set_register(cmd(op::BLEND_FIXED_B, 0xFF_FFFF));
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);
        assert!(frame.draws().is_empty());

        // A real fixed-colour blend is still drawn.
        ge.set_register(cmd(op::BLEND_FIXED_A, 0x80_8080));
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);
        assert_eq!(frame.draws().len(), 1);
    }

    /// Final Fantasy's menu: a colour-keeping rectangle (alpha test == ff)
    /// counts the stencil up over the right-hand windows, the big window is
    /// drawn where it isn't 1. The mark was left out and the test skipped:
    /// the windows lay on top of the big one, two blue layers for one.
    #[test]
    fn a_colour_keeping_draw_that_counts_the_stencil_up_is_a_mark() {
        use crate::blend::{adds_alpha, channel_mask, stencil_index, ChannelMask};
        let mut memory = TestMemory::default();
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::FRAMEBUFFER_PIXEL_FORMAT, 3)); // 8888
        ge.set_register(cmd(op::BLEND_MODE, 0x0AA)); // FIX A black, FIX B white
        ge.set_register(cmd(op::BLEND_FIXED_A, 0));
        ge.set_register(cmd(op::BLEND_FIXED_B, 0xFF_FFFF));
        ge.set_register(cmd(op::ALPHA_TEST_ENABLE, 1));
        ge.set_register(cmd(op::ALPHA_TEST, 0xFF_FF02));
        ge.set_register(cmd(op::STENCIL_TEST_ENABLE, 1));
        ge.set_register(cmd(op::STENCIL_TEST, 0xFF_0001));
        ge.set_register(cmd(op::STENCIL_OP, 0x04_0404));
        let record = |ge: &GeState, memory: &mut TestMemory, alpha: u32| {
            vertex(memory, VERTICES, 306, 22, 0, 0, alpha << 24 | 0xFF_FFFF);
            vertex(memory, VERTICES + 16, 442, 250, 0, 0, alpha << 24 | 0xFF_FFFF);
            let mut frame = new_boxed_frame();
            let mut stats = FrameStats::new();
            record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), ge, memory, (primitive::RECTANGLES << 16) | 2);
            (frame, stats)
        };
        // 1 added to the alpha alone; a vertex alpha the test fails adds 0.
        let (frame, stats) = record(&ge, &mut memory, 0xFF);
        let draw = *frame.draws().first().expect("the mark is drawn");
        assert_eq!((channel_mask(draw.blend), adds_alpha(draw.blend)), (ChannelMask { rgb: false, alpha: true }, true));
        assert!(frame.vertices().iter().all(|vertex| vertex.color == 0x0100_0000));
        assert_eq!((draw.tests & test_flags::ALPHA_TEST, stats.approximated_draws, stats.color_masked_draws), (0, 0, 0));
        assert!(record(&ge, &mut memory, 0xFE).0.vertices().iter().all(|vertex| vertex.color == 0));

        // In 3D: left out as before.
        ge.set_register(cmd(op::VERTEX_TYPE, SPRITE_FORMAT & !0x80_0000));
        assert!(record(&ge, &mut memory, 0xFF).0.draws().is_empty());
        ge.set_register(cmd(op::VERTEX_TYPE, SPRITE_FORMAT));

        // The window: tested exactly, the alpha kept (its own count isn't done: counted).
        ge.set_register(cmd(op::ALPHA_TEST_ENABLE, 0));
        ge.set_register(cmd(op::BLEND_MODE, 0x032));
        ge.set_register(cmd(op::STENCIL_TEST, 0x0F_0103));
        let (frame, stats) = record(&ge, &mut memory, 0xCF);
        let draw = frame.draws()[0];
        let state = stencil_index(draw.blend).and_then(|index| frame.stencil_states.get(index).copied()).expect("a stencil state");
        assert_eq!((state.test(), state.write()), (Some((3, 1, 0x0F)), None));
        assert!(!state.passes(1) && state.passes(0) && state.passes(2));
        assert_eq!((draw.blend & crate::blend::BLEND_WRITES_ALPHA, stats.approximated_by_reason[8]), (0, 1));
    }

    /// The framebuffer's alpha is the PSP's stencil. MTX Mototrax clears it
    /// to 0 with each frame (CLEAR 701, material alpha 0) and writes it
    /// nowhere else; its blur quad weights the previous frame by it. We made
    /// every unblended draw (the clear too) opaque and wrote alpha with
    /// every draw: the blur kept 95 % of old frames (ghost sky, slot 8).
    #[test]
    fn only_stencil_clears_write_the_targets_alpha() {
        use crate::blend::{BLEND_ALPHA_ONLY, BLEND_WRITES_ALPHA};
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0x0000_0000);
        vertex(&mut memory, VERTICES + 16, 8, 8, 0, 0, 0x0000_0000);
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::ALPHA_BLEND_ENABLE, 0));
        ge.set_register(cmd(op::FRAMEBUFFER_PIXEL_FORMAT, 3)); // 8888
        let record = |ge: &GeState, memory: &mut TestMemory| {
            let mut frame = new_boxed_frame();
            let mut stats = FrameStats::new();
            record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), ge, memory, (primitive::RECTANGLES << 16) | 2);
            let draw = frame.draws().first().copied();
            (draw.map(|draw| draw.blend), frame.vertices().first().map(|vertex| vertex.color), stats.approximated_by_reason[8])
        };

        // The clear: colour, stencil, depth. Its alpha 0 is written as is.
        ge.set_register(cmd(op::CLEAR_MODE, 0x701));
        let (blend, color, _) = record(&ge, &mut memory);
        assert_eq!(blend.map(|blend| blend & (BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY)), Some(BLEND_WRITES_ALPHA));
        assert_eq!(color, Some(0x0000_0000));

        // The stencil alone: drawn (it was left out), only the alpha written.
        ge.set_register(cmd(op::CLEAR_MODE, 0x201));
        let (blend, _, _) = record(&ge, &mut memory);
        assert_eq!(blend.map(|blend| blend & (BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY)), Some(BLEND_WRITES_ALPHA | BLEND_ALPHA_ONLY));

        // A clear of colour and depth keeps it.
        ge.set_register(cmd(op::CLEAR_MODE, 0x501));
        let (blend, _, _) = record(&ge, &mut memory);
        assert_eq!(blend.map(|blend| blend & BLEND_WRITES_ALPHA), Some(0));

        // Draws keep it, unblended (made opaque, alpha unused) or blended.
        ge.set_register(cmd(op::CLEAR_MODE, 0));
        let (blend, color, _) = record(&ge, &mut memory);
        assert_eq!((blend, color), (Some(0), Some(0xFF00_0000)));
        ge.set_register(cmd(op::ALPHA_BLEND_ENABLE, 1));
        ge.set_register(cmd(op::BLEND_MODE, 0x032)); // src alpha, 1 - src alpha
        let (blend, _, _) = record(&ge, &mut memory);
        assert_eq!(blend.map(|blend| blend & BLEND_WRITES_ALPHA), Some(0));

        // Stencil ops that write a constant: exact, the frame's stencil
        // state named (`blend::stencil`). Others write the fragment alpha,
        // counted as approximated (not when ALPHA_MASK keeps every bit).
        ge.set_register(cmd(op::STENCIL_TEST_ENABLE, 1));
        ge.set_register(cmd(op::STENCIL_OP, 0x02_0000)); // REPLACE on pass
        let (blend, _, approximated) = record(&ge, &mut memory);
        assert_eq!((blend.map(|blend| blend & BLEND_WRITES_ALPHA), approximated), (Some(BLEND_WRITES_ALPHA), 0));
        assert_eq!(blend.and_then(crate::blend::stencil_index), Some(0));
        ge.set_register(cmd(op::STENCIL_TEST, 1)); // always
        ge.set_register(cmd(op::STENCIL_OP, 0x04_0000)); // INCR on pass
        let (blend, _, approximated) = record(&ge, &mut memory);
        assert_eq!((blend.map(|blend| blend & BLEND_WRITES_ALPHA), approximated), (Some(BLEND_WRITES_ALPHA), 1));
        assert_eq!(blend.and_then(crate::blend::stencil_index), None);
        ge.set_register(cmd(op::ALPHA_MASK, 0xFF));
        let (blend, _, approximated) = record(&ge, &mut memory);
        assert_eq!((blend.map(|blend| blend & BLEND_WRITES_ALPHA), approximated), (Some(0), 0));

        // 565 framebuffers have no stencil: written as before.
        ge.set_register(cmd(op::FRAMEBUFFER_PIXEL_FORMAT, 0));
        ge.set_register(cmd(op::STENCIL_TEST_ENABLE, 0));
        let (blend, _, _) = record(&ge, &mut memory);
        assert_eq!(blend.map(|blend| blend & BLEND_WRITES_ALPHA), Some(BLEND_WRITES_ALPHA));
    }

    /// Blends still approximated (coloured FIX B, destination alpha) are
    /// counted with the GE's blend registers, so the capture log says which
    /// ones a scene uses (`approx_blend=mode/FIX A/FIX B`).
    #[test]
    fn approximated_blends_are_counted_with_their_registers() {
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0xFFFF_FFFF);
        vertex(&mut memory, VERTICES + 16, 8, 8, 0, 0, 0xFFFF_FFFF);
        let mut ge = ge_for_sprites();
        // source * FIXA + destination * FIXB, FIX B coloured: approximated.
        ge.set_register(cmd(op::BLEND_MODE, 0x0AA));
        ge.set_register(cmd(op::BLEND_FIXED_A, 0x80_8080));
        ge.set_register(cmd(op::BLEND_FIXED_B, 0x20_4060));
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);
        assert_eq!(frame.draws().len(), 1);
        assert_eq!(stats.approximated_by_reason[1], 1, "blend factor");
        assert_eq!((stats.approx_blend, stats.approx_blend_states), ([0x0AA, 0x80_8080, 0x20_4060], 1));
        let mut line = String::new();
        crate::report::write_frame(&mut line, &stats).unwrap();
        assert!(line.contains("approx=1[1:1] approx_blend=0000aa/808080/204060x1"), "{line}");
    }

    /// A sprite textured with a CLUT8 texture whose palette (`blocks` x 32
    /// bytes) is loaded from 0x0880_0000 (`load_palette`).
    fn ge_for_palette_sprites() -> GeState {
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        ge.set_register(cmd(op::TEXTURE_FORMAT, 5)); // CLUT8
        ge.set_register(cmd(op::TEXTURE_SIZE_0, 4 | (4 << 8))); // 16 x 16
        ge.set_register(cmd(op::TEXTURE_ADDRESS_0, 0x95_0000));
        ge.set_register(cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0010));
        ge.set_register(cmd(op::CLUT_ADDRESS, 0x80_0000));
        ge.set_register(cmd(op::CLUT_ADDRESS_UPPER, 0x08_0000));
        ge
    }

    fn load_palette(palette: &mut LoadedPalette, ge: &GeState, blocks: u32) {
        let mut stats = FrameStats::new();
        let mut frame = new_boxed_frame();
        let mut stream = Box::new(DrawStream::new());
        let mut draw_states = DrawStateCache::new();
        let mut recorder = Recorder {
            stats: &mut stats,
            frame: Some(&mut frame),
            palette,
            draw_states: &mut draw_states,
            stream: &mut stream,
            builder: None,
            curves: None,
            curve_memo: None,
            lists: None,
        };
        recorder.visit(cmd(op::CLUT_LOAD, blocks), ge, &mut TestMemory::default());
    }

    /// CLUT_LOAD reads nothing (the capture thread's time, 2026-11-09): the
    /// first draw of the frame that uses the palette places it, the words
    /// are read with that draw's job, and the frame's texture carries their
    /// hash once the frame is finished. A second draw with the same palette
    /// in the frame uses the same place, even after the game rewrote it.
    #[test]
    fn a_palette_is_read_with_the_first_draw_that_uses_it() {
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0xFFFF_FFFF);
        vertex(&mut memory, VERTICES + 16, 16, 16, 16, 16, 0xFFFF_FFFF);
        let mut ge = ge_for_palette_sprites();
        let mut palette = LoadedPalette::new();
        load_palette(&mut palette, &ge, 1);
        let generation = palette.generation;
        load_palette(&mut palette, &ge, 1);
        assert_eq!(palette.generation, generation, "loading the loaded palette again is no change");
        // Written after the load, before the draw: the draw's job reads it.
        memory.write(0x0880_0000, &[0x1111_1111; 8]);

        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        let mut draw_states = DrawStateCache::new();
        let sprite = (primitive::RECTANGLES << 16) | 2;
        record_prim_data(&mut frame, &mut stats, &mut palette, &mut draw_states, &ge, &mut memory, sprite);
        memory.write(0x0880_0000, &[0x2222_2222; 8]);
        ge.vertex_address = VERTICES;
        ge.set_register(cmd(op::ALPHA_TEST_ENABLE, 1)); // another state: worked out again
        record_prim_data(&mut frame, &mut stats, &mut palette, &mut draw_states, &ge, &mut memory, sprite);
        assert_eq!(frame.draws().len(), 2);
        assert_eq!(frame.palettes(), &[crate::frame::FramePalette { address: 0x0880_0000, word_count: 8, offset: 0 }]);
        assert_eq!(frame.palette_words[..8], [0x1111_1111; 8], "read once in the frame");
        assert_eq!(frame.textures()[0].palette_hash, 0, "the palette's index while recording");
        frame.resolve_palette_hashes();
        assert_eq!(frame.textures()[0].palette_hash, crate::texture::hash_words(&[0x1111_1111; 8]));
        assert!(palette.take_unstored().is_none(), "the job took it");
    }

    /// A palette loaded when a dump starts comes back with the dump's state:
    /// by address since snapshot version 4, as words from older dumps.
    #[test]
    fn the_loaded_palette_is_saved_and_restored() {
        let ge = ge_for_palette_sprites();
        let mut palette = LoadedPalette::new();
        load_palette(&mut palette, &ge, 2);
        let mut bytes = [0u8; 64];
        let mut out = Writer::new(&mut bytes);
        palette.save_state(&mut out);
        assert_eq!(out.len(), 8, "address and length");
        let mut restored = LoadedPalette::new();
        restored.load_state(&mut Reader::new(&bytes), 4).unwrap();
        assert_eq!(restored.key(), (0x0880_0000, 16));

        // Version 3: the words themselves; a draw stores them as they are.
        let mut bytes = [0u8; 64];
        let mut old = Writer::new(&mut bytes);
        old.u32(8);
        (0..8).for_each(|word| old.u32(0x100 + word));
        let mut palette = LoadedPalette::new();
        palette.load_state(&mut Reader::new(&bytes), 3).unwrap();
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0xFFFF_FFFF);
        vertex(&mut memory, VERTICES + 16, 16, 16, 16, 16, 0xFFFF_FFFF);
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut palette, &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);
        assert_eq!(frame.palettes()[0].address, 0);
        assert_eq!(frame.palette_words[..8], [0x100, 0x101, 0x102, 0x103, 0x104, 0x105, 0x106, 0x107]);
    }

    /// 3D with float positions and identity matrices; the viewport maps
    /// clip (x, y) to screen (100 + 10 x, 100 + 10 y).
    fn ge_for_3d() -> GeState {
        let mut ge = GeState::new();
        let float = |value: f32| value.to_bits() >> 8;
        ge.set_register(cmd(op::VERTEX_TYPE, 3 << 7)); // float positions, 3D
        // Projection: w = 1, x and y as they are; viewport: screen = 100 + 10 * clip.
        ge.set_register(cmd(op::PROJECTION_MATRIX_NUMBER, 0));
        for value in [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0] {
            ge.set_register(cmd(op::PROJECTION_MATRIX_DATA, float(value)));
        }
        for (number, data) in [(op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA), (op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA)] {
            ge.set_register(cmd(number, 0));
            for value in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] {
                ge.set_register(cmd(data, float(value)));
            }
        }
        for (opcode, value) in [(op::VIEWPORT_X_SCALE, 10.0), (op::VIEWPORT_Y_SCALE, 10.0), (op::VIEWPORT_X_CENTER, 100.0), (op::VIEWPORT_Y_CENTER, 100.0)] {
            ge.set_register(cmd(opcode, float(value)));
        }
        ge.set_register(cmd(op::SCISSOR_2, 479 | (271 << 10)));
        ge
    }

    /// A 3D line with an end outside the GE's screen range (0..4096 before
    /// the screen offset) is thrown away whole, as on the GE (PPSSPP
    /// `ProcessLine`). Kenka Bancho's fight effects: a 9-vertex line strip
    /// with an end just in front of the camera stepped millions of pixels in
    /// the recorder (234 ms, the capture 700 ms behind).
    #[test]
    fn a_3d_line_with_an_end_off_the_ge_screen_is_left_out() {
        let _lines = LINES_SWITCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        // Screen x = 100 + 10 x: 100, 110, then 1e7 (off the GE's screen).
        positions_3d(&mut memory, &mut ge, VERTICES, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0e6, 0.5, 0.0]]);
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::LINE_STRIP << 16) | 3);
        let corners: Vec<(f32, f32)> = frame.vertices().iter().map(|v| (v.x, v.y)).collect();
        assert_eq!(corners.len(), 6, "only the first segment: {corners:?}");
        assert!(corners.iter().all(|&(x, y)| (100.0..=110.0).contains(&x) && (100.0..=101.0).contains(&y)), "{corners:?}");

        // The range counts before the screen offset: with an offset of 4000,
        // GE x 4100 (x = 400) is framebuffer x 100, on the framebuffer but
        // off the GE's screen; GE x 4095 (x = 399.5) is still on it.
        let mut ge = ge_for_3d();
        ge.set_register(cmd(op::SCREEN_OFFSET_X, 4000 << 4));
        positions_3d(&mut memory, &mut ge, VERTICES, &[[398.0, 0.0, 0.0], [400.0, 0.0, 0.0]]);
        let mut frame = new_boxed_frame();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::LINES << 16) | 2);
        assert_eq!(frame.vertices().len(), 0);
        positions_3d(&mut memory, &mut ge, VERTICES, &[[398.0, 0.0, 0.0], [399.5, 0.0, 0.0]]);
        let mut frame = new_boxed_frame();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::LINES << 16) | 2);
        let xs: Vec<f32> = frame.vertices().iter().map(|v| v.x).collect();
        assert!(!xs.is_empty() && xs.iter().all(|&x| (80.0..=95.0).contains(&x)), "framebuffer x 80 .. 95: {xs:?}");
    }

    /// A triangle the near plane cuts gets its made texture coordinates
    /// before the cut, as on the GE (s, t and q interpolated along the cut
    /// edges): Need for Speed Underground Rivals' wall next to the car.
    #[test]
    fn a_cut_triangle_keeps_its_made_texture_coordinates() {
        let float24 = |value: f32| value.to_bits() >> 8;
        // One corner behind the near plane (z < -1), then two.
        for (name, positions) in [("one behind", [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 4.0, -3.0]]), ("two behind", [[0.0, 0.0, 0.0], [4.0, 0.0, -3.0], [2.0, 4.0, -3.0]])] {
            // q = 1, then q = 1 + x / 4.
            for q_from_x in [0.0, 0.25] {
                for indexed in [false, true] {
                    let mut memory = TestMemory::default();
                    let mut ge = ge_for_3d();
                    ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
                    ge.set_register(cmd(op::TEXTURE_MAP_MODE, 1));
                    ge.set_register(cmd(op::TEXGEN_MATRIX_NUMBER, 0));
                    for value in [2.0, 3.0, q_from_x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 1.0] {
                        ge.set_register(cmd(op::TEXGEN_MATRIX_DATA, float24(value)));
                    }
                    positions_3d(&mut memory, &mut ge, VERTICES, &positions);
                    if indexed {
                        ge.set_register(cmd(op::VERTEX_TYPE, (3 << 7) | (3 << 11)));
                        memory.write(VERTICES + 0x100, &[0u32, 1, 2]);
                        ge.index_address = VERTICES + 0x100;
                    }
                    let mut frame = new_boxed_frame();
                    record_now(&mut frame, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, &[cmd(op::PRIM, primitive::TRIANGLES << 16 | 3)]);
                    let corners: Vec<FrameVertex> = frame.draws().iter().flat_map(|draw| frame.screen_corners(draw)).collect();
                    let way = format!("{name}, q from x {q_from_x}, indexed {indexed}");
                    assert_eq!(corners.len(), if name == "one behind" { 6 } else { 3 }, "{way}");
                    for corner in corners {
                        // Screen x = 100 + 10 x, w = 1.
                        let x = (corner.x - 100.0) / 10.0;
                        let q = 1.0 + q_from_x * x;
                        let made = [(2.0 * x + 0.25) / q, (3.0 * x + 0.5) / q, 1.0 / q];
                        for (got, want) in [corner.u, corner.v, corner.w].into_iter().zip(made) {
                            assert!((got - want).abs() < 1e-3, "{way}, x {x}: {got} instead of {want}");
                        }
                    }
                }
            }
        }
    }

    /// A 3D triangle with a corner in front of the camera but off the GE's
    /// screen range is thrown away whole (PPSSPP `ProcessTriangle`), also when
    /// the near plane doesn't cut it, whichever way its corners are made.
    /// Phantasy Star Portable's beam, grown past the range.
    #[test]
    fn a_3d_triangle_with_a_corner_off_the_ge_screen_is_left_out() {
        use crate::vertex_cache::VertexCache;
        // Screen x = 100 + 10 x: the last corner at 5100, off the GE's
        // screen; the first triangle has only the others.
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [500.0, 1.0, 0.0]];
        let float24 = |value: f32| value.to_bits() >> 8;
        let textured = (op::TEXTURE_MAP_ENABLE, 1);
        let lit = [(op::LIGHTING_ENABLE, 1), (op::LIGHT_ENABLE_0, 1), (op::LIGHT_TYPE_0, 1), (op::LIGHT_X_0 + 2, float24(1.0)), (op::LIGHT_AMBIENT_0 + 1, 0xC0_C0C0)];
        let ways: [(&str, &[(u8, u32)], bool, bool); 7] = [
            ("a run", &[], false, false),
            ("a lit run", &lit, false, false),
            ("indexed", &[], true, false),
            ("texture coordinates made, four at a time", &[textured, (op::TEXTURE_MAP_MODE, 1)], false, false),
            ("texture coordinates made, one by one", &[textured, (op::TEXTURE_MAP_MODE, 1)], true, false),
            ("transformed by the GPU", &[textured], false, true),
            ("transformed by the GPU, indexed", &[textured], true, true),
        ];
        for (way, registers, indexed, gpu_transform) in ways {
            for (primitive_type, order) in [(primitive::TRIANGLE_STRIP, vec![0u32, 1, 2, 3]), (primitive::TRIANGLES, vec![0, 1, 2, 2, 1, 3]), (primitive::TRIANGLE_FAN, vec![1, 2, 0, 3])] {
                let mut memory = TestMemory::default();
                let mut ge = ge_for_3d();
                registers.iter().for_each(|&(opcode, value)| ge.set_register(cmd(opcode, value)));
                if indexed {
                    positions_3d(&mut memory, &mut ge, VERTICES, &positions);
                    ge.set_register(cmd(op::VERTEX_TYPE, (3 << 7) | (3 << 11)));
                    memory.write(VERTICES + 0x100, &order);
                    ge.index_address = VERTICES + 0x100;
                } else {
                    let ordered: Vec<[f32; 3]> = order.iter().map(|&i| positions[i as usize]).collect();
                    positions_3d(&mut memory, &mut ge, VERTICES, &ordered);
                }
                let mut frame = new_boxed_frame();
                let mut states = DrawStateCache::new();
                states.gpu_transform = gpu_transform;
                record_now(&mut frame, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut states, &ge, &mut memory, &[cmd(op::PRIM, primitive_type << 16 | order.len() as u32)]);
                let corners: Vec<(f32, f32)> = frame.draws().iter().flat_map(|draw| frame.screen_corners(draw)).map(|v| (v.x, v.y)).collect();
                assert_eq!(corners.len(), 3, "{way}, primitive {primitive_type}: {corners:?}");
                assert!(corners.iter().all(|&(x, _)| x <= 110.0), "{way}, primitive {primitive_type}: {corners:?}");
            }
        }

        // From the vertex cache: stored while it was on the screen, then moved
        // off it (the range counts before the screen offset).
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        positions_3d(&mut memory, &mut ge, VERTICES, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [3.0, 1.0, 0.0]]);
        let arena: &'static mut [FrameVertex] = Box::leak(vec![FrameVertex::default(); 256].into_boxed_slice());
        let mut stream = Box::new(DrawStream::new());
        stream.set_vertex_cache(Some(Box::leak(Box::new(VertexCache::new(arena)))));
        let mut states = DrawStateCache::new();
        states.gpu_transform = true;
        for (center, corners) in [(100.0, 6), (100.0, 6), (4080.0, 3), (4100.0, 0), (100.0, 6)] {
            ge.set_register(cmd(op::VIEWPORT_X_CENTER, float24(center)));
            ge.set_register(cmd(op::SCREEN_OFFSET_X, (center as u32 - 100) << 4));
            let mut frame = new_boxed_frame();
            let frame_pointer: *mut Frame = &mut *frame;
            // Safe: one thread; the catalog is only used here.
            let mut catalog = unsafe { Frame::catalog_raw(frame_pointer) };
            let mut stats = FrameStats::new();
            let queues = &mut Queues { stream: &mut *stream, builder: None };
            record_prims(frame_pointer, &mut catalog, &mut stats, &mut LoadedPalette::new(), &mut states, &ge, &mut memory, &[cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 4)], queues);
            stream.finish(&mut stats);
            let cache = stream.vertex_cache_mut().unwrap();
            cache.next_frame();
            (frame.vertex_cache, frame.vertex_cache_len) = (cache.arena().as_ptr(), cache.arena().len() as u32);
            let found: Vec<f32> = frame.draws().iter().flat_map(|draw| frame.screen_corners(draw)).map(|v| v.x).collect();
            assert_eq!(found.len(), corners, "viewport centre {center}: {found:?}");
        }
    }

    /// 3D rectangles (PPSSPP `ProcessRect`): left out with a corner off the
    /// GE's screen range, one behind the camera (w <= 0) or both past the near
    /// plane; with one past the plane drawn whole, not cut, its place
    /// anywhere.
    #[test]
    fn a_3d_rectangle_with_a_corner_off_the_ge_screen_is_left_out() {
        let record = |positions: [[f32; 3]; 2], w_from_z: bool| {
            let mut memory = TestMemory::default();
            let mut ge = ge_for_3d();
            if w_from_z {
                // w = 1 - z / 4: z = 4 and on lies behind the camera.
                ge.set_register(cmd(op::PROJECTION_MATRIX_NUMBER, 11));
                ge.set_register(cmd(op::PROJECTION_MATRIX_DATA, (-0.25f32).to_bits() >> 8));
            }
            positions_3d(&mut memory, &mut ge, VERTICES, &positions);
            let mut frame = new_boxed_frame();
            record_prim_data(&mut frame, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::RECTANGLES << 16) | 2);
            frame.vertices().len()
        };
        assert_eq!(record([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], false), 6);
        assert_eq!(record([[0.0, 0.0, 0.0], [500.0, 1.0, 0.0]], false), 0, "off the range");
        assert_eq!(record([[0.0, -11.0, 0.0], [1.0, 1.0, 0.0]], false), 0, "above it");
        assert_eq!(record([[0.0, 0.0, 0.0], [1.0, 1.0, -3.0]], false), 6, "one corner past the near plane");
        assert_eq!(record([[0.0, 0.0, 0.0], [500.0, 1.0, -3.0]], false), 6, "one past the near plane: its range isn't asked");
        assert_eq!(record([[0.0, 0.0, -2.0], [1.0, 1.0, -3.0]], false), 0, "both past it");
        assert_eq!(record([[0.0, 0.0, 0.0], [1.0, 1.0, 5.0]], true), 0, "behind the camera");
    }

    /// The GE rounds a transformed vertex toward the viewport's centre, a
    /// through-mode one down (texel_grid `subpixel`): a textured draw the CPU
    /// transformed keeps its centre. Need for Speed's menu panels (texgen,
    /// the CPU route) were sampled a sixteenth of a texel off without it.
    #[test]
    fn a_linear_textured_draw_the_cpu_transforms_keeps_the_viewport_centre() {
        let mut memory = TestMemory::default();
        let mut record = |ge: &mut GeState| {
            positions_3d(&mut memory, ge, VERTICES, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
            ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
            ge.set_register(cmd(op::TEXTURE_ADDRESS_0, 0x0010_0000));
            ge.set_register(cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x0808_0000 | 16));
            ge.set_register(cmd(op::TEXTURE_SIZE_0, 4 | 4 << 8));
            ge.set_register(cmd(op::TEXTURE_FORMAT, 3));
            let mut frame = new_boxed_frame();
            let mut stats = FrameStats::new();
            record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), ge, &mut memory, (primitive::TRIANGLES << 16) | 3);
            assert_eq!(frame.draws().len(), 1);
            frame.draws()[0]
        };
        let mut ge = ge_for_3d();
        ge.set_register(cmd(op::TEXTURE_FILTER, 1 | 1 << 8));
        let draw = record(&mut ge);
        assert_eq!((draw.flags & draw_flags::RAW_VERTICES, draw.transform), (0, 0), "transformed on the CPU");
        assert_eq!(draw.screen_centre(), Some((100.0, 100.0)));
        // Nearest filter: not sampled between texels, nothing kept.
        ge.set_register(cmd(op::TEXTURE_FILTER, 0));
        assert_eq!(record(&mut ge).screen_centre(), None);
        // Through mode: none.
        let mut ge = ge_for_3d();
        ge.set_register(cmd(op::TEXTURE_FILTER, 1 | 1 << 8));
        ge.set_register(cmd(op::VERTEX_TYPE, 3 << 7 | 1 << 23));
        assert_eq!(record(&mut ge).screen_centre(), None);
        // To the sixteenth, negative centres too; out of range: none.
        let mut draw = Draw::default();
        draw.set_screen_centre((-12.5, 136.0625));
        assert_eq!(draw.screen_centre(), Some((-12.5, 136.0625)));
        draw.set_screen_centre((4000.0, 136.0));
        assert_eq!(draw.screen_centre(), None);
    }

    /// Writes float positions to `address` and points the GE at them.
    fn positions_3d(memory: &mut TestMemory, ge: &mut GeState, address: u32, positions: &[[f32; 3]]) {
        let words: Vec<u32> = positions.iter().flatten().map(|value| value.to_bits()).collect();
        memory.write(address, &words);
        ge.vertex_address = address;
    }

    /// PPSSPP's rounding (factors 2c + 1, >> 10): full channels stay full,
    /// half ambient halves, emission adds and clamps, alpha too.
    #[test]
    fn ambient_lighting_without_lights_scales_the_vertex_colour() {
        let lighting = AmbientLighting { ambient: 0xFF80_80FF, emissive: 0x0000_0010, vertex_ambient: true, material: 0x8000_00FF };
        // R: 255 x 255 + 16 -> 255 (clamped); G: 255 x 128 -> 128; B: 0 x 128 -> 0; A: 255 x 255.
        assert_eq!(lighting.color(Some(0xFF00_FFFF)), 0xFF00_80FF);
        // No vertex colour: the material's (R 255, A 128 x 255 = 128).
        assert_eq!(lighting.color(None), 0x8000_00FF);
        // MATERIAL_UPDATE off: the material's even with a vertex colour.
        let material_only = AmbientLighting { vertex_ambient: false, ..lighting };
        assert_eq!(material_only.color(Some(0xFFFF_FFFF)), 0x8000_00FF);
        let white = AmbientLighting { ambient: 0xFFFF_FFFF, emissive: 0, vertex_ambient: true, material: 0 };
        assert_eq!(white.color(Some(0x8040_2010)), 0x8040_2010);
    }

    #[test]
    fn a_lit_draw_without_lights_is_drawn_with_the_ambient_light() {
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        // Float positions with 8888 colours (colour before position).
        ge.set_register(cmd(op::VERTEX_TYPE, (3 << 7) | (7 << 2)));
        let float = |value: f32| value.to_bits();
        let words: Vec<u32> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
            .iter()
            .flat_map(|&[x, y]| [0xFFFF_FFFF, float(x), float(y), float(0.0)])
            .collect();
        memory.write(VERTICES, &words);
        ge.vertex_address = VERTICES;
        ge.set_register(cmd(op::LIGHTING_ENABLE, 1));
        ge.set_register(cmd(op::MATERIAL_UPDATE, 1));
        ge.set_register(cmd(op::AMBIENT_COLOR, 0x40_8080));
        ge.set_register(cmd(op::AMBIENT_ALPHA, 0xFF));

        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::TRIANGLES << 16) | 3);
        assert_eq!(frame.draws().len(), 1);
        assert!(frame.vertices[..3].iter().all(|vertex| vertex.color == 0xFF40_8080), "{:08x}", frame.vertices[0].color);
        assert_eq!(stats.approximated_draws, 0, "lit without lights is no approximation now");

        // With a light on (direction 0 = (0, 0, 1), along the missing
        // normal's (0, 0, 1)): its diffuse colour adds to the ambient light.
        ge.set_register(cmd(op::LIGHT_ENABLE_0, 1));
        ge.set_register(cmd(op::MATERIAL_UPDATE, 3));
        ge.set_register(cmd(op::LIGHT_AMBIENT_0 + 1, 0x20_2020));
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::TRIANGLES << 16) | 3);
        assert_eq!(frame.vertices[0].color, 0xFF60_A0A0);
        assert_eq!(stats.approximated_draws, 0);
    }

    /// Lit draws with a light: each vertex's colour from its normal, the
    /// same through the run path (no index buffer) and the general path
    /// (8-bit indices), skinned normals included.
    #[test]
    fn lit_draws_with_a_light_are_shaded_by_their_normals() {
        let float = |value: f32| value.to_bits();
        let float24 = |value: f32| value.to_bits() >> 8;
        // Two triangles: the first faces the light (normal +z), the second
        // away from it (-z). Float positions and normals, 8888 colours.
        let words: Vec<u32> = (0..6)
            .flat_map(|index| {
                let facing = if index < 3 { 1.0 } else { -1.0 };
                let (x, y) = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)][index % 3];
                [0xFF80_8080, float(0.0), float(0.0), float(facing), float(x), float(y), float(0.0)]
            })
            .collect();
        for (indexed, skinned) in [(false, false), (true, false), (false, true)] {
            let mut memory = TestMemory::default();
            let mut ge = ge_for_3d();
            // Colour 8888 (bits 2..4), float normals (5..6), float positions (7..8).
            let mut format = (7 << 2) | (3 << 5) | (3 << 7);
            let mut vertex_words = words.clone();
            if skinned {
                // One float weight of 1.0, before the other fields; the bone
                // turns normals around (z -> -z): the first triangle now
                // faces away and the second faces the light.
                format |= (3 << 9) | (0 << 14);
                vertex_words = words.chunks(7).flat_map(|vertex| [&[float(1.0)][..], vertex].concat()).collect();
                ge.set_register(cmd(op::BONE_MATRIX_NUMBER, 0));
                for value in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0] {
                    ge.set_register(cmd(op::BONE_MATRIX_DATA, float24(value)));
                }
            }
            memory.write(VERTICES, &vertex_words);
            ge.vertex_address = VERTICES;
            if indexed {
                format |= 1 << 11; // 8-bit indices
                memory.write(VERTICES + 0x1000, &[0x0302_0100, 0x0000_0504]);
                ge.index_address = VERTICES + 0x1000;
            }
            ge.set_register(cmd(op::VERTEX_TYPE, format));
            ge.set_register(cmd(op::LIGHTING_ENABLE, 1));
            ge.set_register(cmd(op::LIGHT_ENABLE_0, 1));
            ge.set_register(cmd(op::LIGHT_X_0 + 2, float24(1.0))); // towards the light: +z
            ge.set_register(cmd(op::LIGHT_AMBIENT_0 + 1, 0xFF_FFFF)); // white diffuse
            ge.set_register(cmd(op::MATERIAL_UPDATE, 3));
            ge.set_register(cmd(op::AMBIENT_ALPHA, 0xFF));

            let mut frame = new_boxed_frame();
            let mut stats = FrameStats::new();
            record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::TRIANGLES << 16) | 6);
            assert_eq!(frame.draws().len(), 1, "indexed {indexed} skinned {skinned}");
            let draw = frame.draws()[0];
            let colors: Vec<u32> = (0..6)
                .map(|corner| {
                    let number = if draw.flags & draw_flags::INDEX_RUNS != 0 { corner } else { frame.indices[draw.first_index as usize + corner] as usize };
                    frame.vertices[draw.first_vertex as usize + number].color
                })
                .collect();
            let (lit, dark) = (0xFF80_8080, 0xFF00_0000);
            let expected = if skinned { [dark, dark, dark, lit, lit, lit] } else { [lit, lit, lit, dark, dark, dark] };
            assert_eq!(colors, expected, "indexed {indexed} skinned {skinned}");
        }
    }

    /// CULL_FACE_ENABLE and CULL become the draw's cull flags; clear mode
    /// and rectangles are never culled; strips are stored with one winding
    /// (every second triangle's first two corners swapped).
    #[test]
    fn culling_goes_into_the_draw_flags_and_strips_keep_one_winding() {
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        positions_3d(&mut memory, &mut ge, VERTICES, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]);
        // Indexed (general path): the indices are stored as they are.
        ge.set_register(cmd(op::VERTEX_TYPE, (3 << 7) | (1 << 11)));
        memory.write(VERTICES + 0x100, &[0x0302_0100]);
        ge.index_address = VERTICES + 0x100;
        ge.set_register(cmd(op::CULL_FACE_ENABLE, 1));
        ge.set_register(cmd(op::CULL, 1));
        let record = |ge: &GeState, memory: &mut TestMemory, prim: u32| {
            let mut frame = new_boxed_frame();
            record_prim_data(&mut frame, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut DrawStateCache::new(), ge, memory, prim);
            frame
        };
        let frame = record(&ge, &mut memory, (primitive::TRIANGLE_STRIP << 16) | 4);
        let draw = frame.draws()[0];
        assert_eq!(draw.flags & (draw_flags::CULL | draw_flags::CULL_CCW), draw_flags::CULL | draw_flags::CULL_CCW);
        let corners: Vec<(f32, f32)> = frame.screen_corners(&draw).map(|vertex| (vertex.x, vertex.y)).collect();
        // Strip 0 1 2, 1 2 3: stored as 0 1 2 and 2 1 3, both turning the same way.
        let turn = |c: &[(f32, f32)]| (c[1].0 - c[0].0) * (c[2].1 - c[0].1) - (c[1].1 - c[0].1) * (c[2].0 - c[0].0);
        assert_eq!(corners.len(), 6);
        assert!(turn(&corners[..3]) * turn(&corners[3..]) > 0.0, "{corners:?}");

        ge.set_register(cmd(op::CULL, 0));
        let draw = record(&ge, &mut memory, (primitive::TRIANGLES << 16) | 3).draws()[0];
        assert_eq!(draw.flags & (draw_flags::CULL | draw_flags::CULL_CCW), draw_flags::CULL);
        let draw = record(&ge, &mut memory, (primitive::RECTANGLES << 16) | 2).draws()[0];
        assert_eq!(draw.flags & draw_flags::CULL, 0, "rectangles aren't culled");
        ge.set_register(cmd(op::CLEAR_MODE, 1 | 1 << 8));
        let draw = record(&ge, &mut memory, (primitive::TRIANGLES << 16) | 3).draws()[0];
        assert_eq!(draw.flags & draw_flags::CULL, 0, "clears aren't culled");
    }

    #[test]
    fn three_d_triangles_are_transformed() {
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        positions_3d(&mut memory, &mut ge, VERTICES, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]);

        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::TRIANGLES << 16) | 3);
        assert_eq!(frame.draws().len(), 1);
        let corners: Vec<(f32, f32)> = frame.vertices[..3].iter().map(|vertex| (vertex.x, vertex.y)).collect();
        assert_eq!(corners, [(100.0, 100.0), (110.0, 100.0), (100.0, 120.0)]);
        assert_eq!((stats.skipped_3d_draws, stats.approximated_draws), (0, 0));
    }

    #[test]
    fn the_gpu_transform_draws_what_the_cpu_draws() {
        // Textured 3D: a strip in front, then one with a vertex behind the
        // near plane (clip z < -w), which the CPU clips as before.
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [0.0, 1.0, 0.0], [1.0, 1.0, -0.5], [0.0, 2.0, 0.0], [1.0, 2.0, -3.0], [0.0, 3.0, 0.0]];
        positions_3d(&mut memory, &mut ge, VERTICES, &positions);
        let prims = [cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 4), cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 3)];
        let mut record = |gpu_transform: bool| {
            let mut frame = new_boxed_frame();
            let mut states = DrawStateCache::new();
            states.gpu_transform = gpu_transform;
            let mut ge = ge.clone();
            for prim in prims {
                record_now(&mut frame, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut states, &ge, &mut memory, &[prim]);
                ge.advance_after_draw(prim.data() & 0xFFFF);
            }
            frame
        };
        let (cpu, gpu) = (record(false), record(true));
        let screen = |frame: &Frame| -> Vec<FrameVertex> { frame.draws().iter().flat_map(|draw| frame.screen_corners(draw)).collect() };
        assert_eq!(screen(&gpu), screen(&cpu));
        // (description_hash differs: draws with different transforms don't
        // merge, so the GPU frame has two draws where the CPU's has one.)
        assert_eq!(gpu.vertex_hash(), cpu.vertex_hash());
        let transforms: Vec<u32> = gpu.draws().iter().map(|draw| draw.transform).collect();
        assert_eq!(transforms, [1, 0], "the GPU transforms the first strip only");
        assert!(cpu.draws().iter().all(|draw| draw.transform == 0));
        // Model space as read.
        assert_eq!((gpu.vertices[1].x, gpu.vertices[1].z), (1.0, 0.5));
    }

    /// Lit draws the GPU lights (`store_gpu_lit_run`): the same picture as
    /// the CPU's lighting (colours within two steps, positions exact),
    /// unskinned and with one bone (MTX's riders: 8-bit weight 248/128); the
    /// draw's transform carries the lights, its vertices the raw colour.
    #[test]
    fn gpu_lit_draws_look_like_cpu_lit_ones() {
        let float = |value: f32| value.to_bits();
        let float24 = |value: f32| value.to_bits() >> 8;
        for skinned in [false, true] {
            let mut memory = TestMemory::default();
            let mut ge = ge_for_3d();
            ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
            // [u8 weight, 3 pad] 8888 colour, float normal, float position.
            let mut format = (7 << 2) | (3 << 5) | (3 << 7);
            if skinned {
                format |= 1 << 9; // one u8 weight
                // The bone turns about z by 90 degrees.
                ge.set_register(cmd(op::BONE_MATRIX_NUMBER, 0));
                for value in [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] {
                    ge.set_register(cmd(op::BONE_MATRIX_DATA, float24(value)));
                }
            }
            ge.set_register(cmd(op::VERTEX_TYPE, format));
            let mut bytes: Vec<u8> = Vec::new();
            for (index, (x, y)) in [(0.0f32, 0.0f32), (0.4, 0.0), (0.0, 0.4), (0.4, 0.4)].into_iter().enumerate() {
                if skinned {
                    bytes.extend([248, 0, 0, 0]);
                }
                let tilt = index as f32 * 0.3;
                for word in [0xFF60_A0C0, float(tilt), float(0.5), float(1.0), float(x), float(y), float(0.0)] {
                    bytes.extend(u32::to_le_bytes(word));
                }
            }
            let words: Vec<u32> = bytes.chunks(4).map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap())).collect();
            memory.write(VERTICES, &words);
            ge.vertex_address = VERTICES;
            ge.set_register(cmd(op::LIGHTING_ENABLE, 1));
            ge.set_register(cmd(op::LIGHT_ENABLE_0, 1));
            ge.set_register(cmd(op::LIGHT_TYPE_0, 1)); // diffuse and specular
            ge.set_register(cmd(op::LIGHT_X_0, float24(0.3)));
            ge.set_register(cmd(op::LIGHT_X_0 + 1, float24(0.2)));
            ge.set_register(cmd(op::LIGHT_X_0 + 2, float24(1.0)));
            ge.set_register(cmd(op::LIGHT_AMBIENT_0 + 1, 0xC0_C0C0));
            ge.set_register(cmd(op::LIGHT_AMBIENT_0 + 2, 0x80_8080));
            ge.set_register(cmd(op::MATERIAL_UPDATE, 3));
            ge.set_register(cmd(op::MATERIAL_SPECULAR, 0xFF_FFFF));
            ge.set_register(cmd(op::MATERIAL_SPECULAR_COEFFICIENT, float24(4.0)));
            ge.set_register(cmd(op::AMBIENT_COLOR, 0x20_2020));
            ge.set_register(cmd(op::AMBIENT_ALPHA, 0xFF));
            let prim = cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 4);
            let mut record = |gpu_transform: bool| {
                let mut frame = new_boxed_frame();
                let mut states = DrawStateCache::new();
                states.gpu_transform = gpu_transform;
                record_now(&mut frame, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut states, &ge, &mut memory, &[prim]);
                frame
            };
            let (cpu, gpu) = (record(false), record(true));
            let screen = |frame: &Frame| -> Vec<FrameVertex> { frame.draws().iter().flat_map(|draw| frame.screen_corners(draw)).collect() };
            let (cpu_corners, gpu_corners) = (screen(&cpu), screen(&gpu));
            assert_eq!(gpu_corners.len(), 6, "skinned {skinned}");
            for (a, b) in cpu_corners.iter().zip(&gpu_corners) {
                assert!((a.x - b.x).abs() < 1e-3 && (a.y - b.y).abs() < 1e-3, "skinned {skinned}: {a:?} {b:?}");
                for shift in [0, 8, 16, 24] {
                    let difference = ((a.color >> shift) & 0xFF).abs_diff((b.color >> shift) & 0xFF);
                    // The GPU route lights as the GE (each term truncated, lighting
                    // GE_DIRECTIONAL_LIGHTING), the CPU route in float: a level per term.
                    assert!(difference <= 4, "skinned {skinned}: {:08x} {:08x}", a.color, b.color);
                }
            }
            let draw = gpu.draws()[0];
            let transform = gpu.transform_of(&draw).expect("model space");
            assert!(gpu.light_set_of(transform).is_some(), "skinned {skinned}: the lights go along");
            assert_eq!(gpu.vertices[0].color, 0xFF60_A0C0, "the raw colour is stored");
            assert_ne!(cpu_corners[0].color, 0xFF60_A0C0, "and it is lit");
        }
    }

    /// The GPU-lit loops for MTX's lit formats (`store_gpu_lit_common`:
    /// 16-bit positions and texture coordinates, 4444 colour, 8-bit normals)
    /// with no bone, one bone (weight 248/128, as MTX's riders) and three
    /// bones (skinned here, one weight zero): the CPU's lighting's picture.
    #[test]
    fn gpu_lit_runs_of_mtx_formats_look_like_cpu_lit_ones() {
        let float24 = |value: f32| value.to_bits() >> 8;
        for bones in [0usize, 1, 3] {
            let mut memory = TestMemory::default();
            let mut ge = ge_for_3d();
            ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
            let mut format = 2 | (6 << 2) | (1 << 5) | (2 << 7);
            if bones > 0 {
                format |= (1 << 9) | ((bones as u32 - 1) << 14); // u8 weights
            }
            ge.set_register(cmd(op::VERTEX_TYPE, format));
            // Bone b: turned about z by 30 b degrees, scaled by 1 + b / 4,
            // moved by (0.1 b, 0, 0).
            ge.set_register(cmd(op::BONE_MATRIX_NUMBER, 0));
            for bone in 0..bones {
                let (sin, cos) = (bone as f32 * 0.5236).sin_cos();
                let k = 1.0 + bone as f32 / 4.0;
                for value in [cos * k, sin * k, 0.0, -sin * k, cos * k, 0.0, 0.0, 0.0, k, 0.1 * bone as f32, 0.0, 0.0] {
                    ge.set_register(cmd(op::BONE_MATRIX_DATA, float24(value)));
                }
            }
            let layout = VertexFormat(format).layout();
            assert!(VertexFormat(format).common_layout(&layout).is_some() && VertexFormat(format).has_s8_normals(), "the specialised loops' formats");
            let mut bytes: Vec<u8> = Vec::new();
            for (index, (x, y)) in [(0.0f32, 0.0f32), (0.4, 0.0), (0.0, 0.4), (0.4, 0.4)].into_iter().enumerate() {
                let mut vertex = vec![0u8; layout.size as usize];
                let weights: &[u8] = match bones {
                    1 => &[248],
                    3 => &[[64, 40, 24], [72, 40, 16], [80, 40, 8], [88, 40, 0]][index],
                    _ => &[],
                };
                vertex[..weights.len()].copy_from_slice(weights);
                let at = layout.texcoord_offset.unwrap() as usize;
                vertex[at..at + 4].copy_from_slice(&[0x00, 0x40, 0x00, 0x20]);
                let at = layout.color_offset.unwrap() as usize;
                vertex[at..at + 2].copy_from_slice(&0xF8ACu16.to_le_bytes());
                let at = layout.normal_offset.unwrap() as usize;
                vertex[at..at + 3].copy_from_slice(&[(index as i8 * 30) as u8, 64, 100]);
                let at = layout.position_offset as usize;
                for (axis, value) in [x, y, 0.0].into_iter().enumerate() {
                    vertex[at + 2 * axis..at + 2 * axis + 2].copy_from_slice(&((value * 32767.0) as i16).to_le_bytes());
                }
                bytes.extend(vertex);
            }
            bytes.resize(bytes.len().div_ceil(4) * 4, 0);
            let words: Vec<u32> = bytes.chunks(4).map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap())).collect();
            memory.write(VERTICES, &words);
            ge.vertex_address = VERTICES;
            ge.set_register(cmd(op::LIGHTING_ENABLE, 1));
            ge.set_register(cmd(op::LIGHT_ENABLE_0, 1));
            ge.set_register(cmd(op::LIGHT_TYPE_0, 1)); // diffuse and specular
            ge.set_register(cmd(op::LIGHT_X_0, float24(0.3)));
            ge.set_register(cmd(op::LIGHT_X_0 + 1, float24(0.2)));
            ge.set_register(cmd(op::LIGHT_X_0 + 2, float24(1.0)));
            ge.set_register(cmd(op::LIGHT_AMBIENT_0 + 1, 0xC0_C0C0));
            ge.set_register(cmd(op::LIGHT_AMBIENT_0 + 2, 0x80_8080));
            ge.set_register(cmd(op::MATERIAL_UPDATE, 3));
            ge.set_register(cmd(op::MATERIAL_SPECULAR, 0xFF_FFFF));
            ge.set_register(cmd(op::MATERIAL_SPECULAR_COEFFICIENT, float24(4.0)));
            ge.set_register(cmd(op::AMBIENT_COLOR, 0x20_2020));
            ge.set_register(cmd(op::AMBIENT_ALPHA, 0xFF));
            let prim = cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 4);
            let mut record = |gpu_transform: bool| {
                let mut frame = new_boxed_frame();
                let mut states = DrawStateCache::new();
                states.gpu_transform = gpu_transform;
                record_now(&mut frame, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut states, &ge, &mut memory, &[prim]);
                frame
            };
            let (cpu, gpu) = (record(false), record(true));
            let screen = |frame: &Frame| -> Vec<FrameVertex> { frame.draws().iter().flat_map(|draw| frame.screen_corners(draw)).collect() };
            let (cpu_corners, gpu_corners) = (screen(&cpu), screen(&gpu));
            assert_eq!(gpu_corners.len(), 6, "{bones} bones");
            for (a, b) in cpu_corners.iter().zip(&gpu_corners) {
                assert!((a.x - b.x).abs() < 1e-3 && (a.y - b.y).abs() < 1e-3, "{bones} bones: {a:?} {b:?}");
                for shift in [0, 8, 16, 24] {
                    let difference = ((a.color >> shift) & 0xFF).abs_diff((b.color >> shift) & 0xFF);
                    // The GPU route lights as the GE (each term truncated, lighting
                    // GE_DIRECTIONAL_LIGHTING), the CPU route in float: a level per term.
                    assert!(difference <= 4, "{bones} bones: {:08x} {:08x}", a.color, b.color);
                }
            }
            let draw = gpu.draws()[0];
            let transform = gpu.transform_of(&draw).expect("model space: the GPU-lit loop took the run");
            assert!(gpu.light_set_of(transform).is_some(), "{bones} bones: the lights go along");
            assert_ne!(cpu_corners[0].color, gpu.vertices[0].color, "{bones} bones: lit");
        }
    }

    #[test]
    fn skinned_runs_with_several_bones_go_to_the_gpu_and_draw_what_the_cpu_draws() {
        // Two weights per vertex (float), two bones: skinned while decoding,
        // the rest on the GPU (as PPSSPP), and the same picture as the CPU.
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        let float = |value: f32| value.to_bits() >> 8;
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        ge.set_register(cmd(op::VERTEX_TYPE, (3 << 9) | (1 << 14) | (3 << 7)));
        ge.set_register(cmd(op::BONE_MATRIX_NUMBER, 0));
        // Bone 0: identity; bone 1: moved by (1, 0.5, 0).
        for value in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.5, 0.0] {
            ge.set_register(cmd(op::BONE_MATRIX_DATA, float(value)));
        }
        let vertices: [[f32; 5]; 4] =
            [[1.0, 0.0, 0.0, 0.0, 0.0], [0.5, 0.5, 1.0, 0.0, 0.5], [0.25, 0.75, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 1.0, -0.5]];
        let words: Vec<u32> = vertices.iter().flatten().map(|value| value.to_bits()).collect();
        memory.write(VERTICES, &words);
        ge.vertex_address = VERTICES;
        let prim = cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 4);
        let mut record = |gpu_transform: bool| {
            let mut frame = new_boxed_frame();
            let mut states = DrawStateCache::new();
            states.gpu_transform = gpu_transform;
            record_now(&mut frame, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut states, &ge, &mut memory, &[prim]);
            frame
        };
        let (cpu, gpu) = (record(false), record(true));
        let screen = |frame: &Frame| -> Vec<FrameVertex> { frame.draws().iter().flat_map(|draw| frame.screen_corners(draw)).collect() };
        assert_eq!(screen(&gpu).len(), 6);
        assert_eq!(screen(&gpu), screen(&cpu));
        assert_eq!(gpu.draws()[0].transform, 1, "the GPU transforms the skinned strip");
        assert_eq!(cpu.draws()[0].transform, 0);
        // Model space after skinning: vertex 2 = 0.25 x p + 0.75 x (p + (1, 0.5, 0)).
        assert_eq!((gpu.vertices[2].x, gpu.vertices[2].y), (0.75, 1.375));
    }

    #[test]
    fn cached_runs_draw_what_decoded_runs_draw() {
        use crate::vertex_cache::VertexCache;
        // A textured strip in front and one partly behind the near plane.
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [0.0, 1.0, 0.0], [1.0, 1.0, -0.5], [0.0, 2.0, 0.0], [1.0, 2.0, -3.0], [0.0, 3.0, 0.0]];
        positions_3d(&mut memory, &mut ge, VERTICES, &positions);
        let prims = [cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 4), cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 3)];
        let arena: &'static mut [FrameVertex] = Box::leak(vec![FrameVertex::default(); 256].into_boxed_slice());
        let cache: &'static mut VertexCache = Box::leak(Box::new(VertexCache::new(arena)));
        let mut stream = Box::new(DrawStream::new());
        stream.set_vertex_cache(Some(cache));

        let mut record = |gpu_transform: bool, stream: &mut DrawStream| {
            let mut frame = new_boxed_frame();
            let mut states = DrawStateCache::new();
            states.gpu_transform = gpu_transform;
            let mut ge = ge.clone();
            let frame_pointer: *mut Frame = &mut *frame;
            for prim in prims {
                // Safe: one thread; the catalog is only used here.
                let mut catalog = unsafe { Frame::catalog_raw(frame_pointer) };
                let mut stats = FrameStats::new();
                let queues = &mut Queues { stream: &mut *stream, builder: None };
                record_prims(frame_pointer, &mut catalog, &mut stats, &mut LoadedPalette::new(), &mut states, &ge, &mut memory, &[prim], queues);
                stream.finish(&mut stats);
                ge.advance_after_draw(prim.data() & 0xFFFF);
            }
            if let Some(cache) = stream.vertex_cache_mut() {
                frame.vertex_cache = cache.arena().as_ptr();
                frame.vertex_cache_len = cache.arena().len() as u32;
            }
            frame
        };
        let screen = |frame: &Frame| -> Vec<FrameVertex> { frame.draws().iter().flat_map(|draw| frame.screen_corners(draw)).collect() };

        let cpu = record(false, &mut DrawStream::new());
        let first = record(true, &mut stream);
        let stats = stream.vertex_cache_mut().unwrap().next_frame();
        assert_eq!((stats.hits, stats.stored), (0, 1), "the strip in front is stored");
        let second = record(true, &mut stream);
        let stats = stream.vertex_cache_mut().unwrap().next_frame();
        assert_eq!((stats.hits, stats.stored), (1, 0), "and found again");

        assert_eq!(screen(&first), screen(&cpu));
        assert_eq!(screen(&second), screen(&cpu));
        let flags: Vec<bool> = second.draws().iter().map(|draw| draw.flags & draw_flags::CACHED_VERTICES != 0).collect();
        assert_eq!(flags, [true, false]);
        assert_eq!(second.vertices().len(), cpu.vertices().len() - 4, "the cached strip's vertices aren't in the frame");
    }

    #[test]
    fn vertex_reader_matches_reading_one_by_one() {
        let mut memory = TestMemory::default();
        // Small values in every word so floats compare equal (no NaNs). 400
        // words, then unreadable memory: late vertices of long draws are
        // only partly readable.
        let words: Vec<u32> = (0..400u32).map(|i| i.wrapping_mul(0x0103_0507) & 0x3F7F_7F7F).collect();
        memory.write(VERTICES, &words);
        let mut compared = 0;
        for texcoord in [0, 2, 3] {
            for color in [0, 5, 7] {
                for position in 1..4 {
                    for weights in [0, (3 << 9) | (7 << 14)] {
                        let mut ge = GeState::new();
                        let format = (1 << 23) | texcoord | (color << 2) | (position << 7) | weights;
                        ge.set_register(cmd(op::VERTEX_TYPE, format));
                        for skew in 0..4 {
                            ge.vertex_address = VERTICES + skew;
                            for count in [1, 2, 3, 7, 40] {
                                let mut reader = VertexReader::new(ge.vertex_format(), ge.vertex_layout(), &mut memory, ge.vertex_address, ge.index_address);
                                let windowed: Vec<_> = (0..count).map(|n| reader.get(n)).collect();
                                for (n, vertex) in windowed.into_iter().enumerate() {
                                    let address = ge.vertex_address + n as u32 * ge.vertex_layout().size;
                                    let alone = ge.vertex_format().read(&mut memory, address, ge.vertex_layout());
                                    assert_eq!(vertex, alone, "format {format:#x} skew {skew} count {count} vertex {n}");
                                    compared += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(compared, 3 * 3 * 3 * 2 * 4 * (1 + 2 + 3 + 7 + 40));
    }

    /// Blocks from a list of words starting at `VERTICES`.
    struct WordsSource(Vec<u32>);

    impl BlockSource for WordsSource {
        fn copy_block(&mut self, address: u32, out: &mut [u32; BLOCK_WORDS]) -> bool {
            let first = (address.wrapping_sub(VERTICES) / 4) as usize;
            let Some(words) = self.0.get(first..first + BLOCK_WORDS) else {
                return false;
            };
            out.copy_from_slice(words);
            true
        }
    }

    #[test]
    fn vertices_borrowed_from_the_block_cache_match_reading_one_by_one() {
        let words: Vec<u32> = (0..2 * BLOCK_WORDS as u32).map(|i| i.wrapping_mul(0x0103_0507) & 0x3F7F_7F7F).collect();
        let mut reference = TestMemory::default();
        reference.write(VERTICES, &words);
        let mut store = crate::block_cache::BlockStore::<{ crate::block_cache::SMALL_BLOCKS }>::new();
        let mut cache = BlockCache::new(&mut store, WordsSource(words));
        let mut compared = 0;
        for format in [SPRITE_FORMAT, (1 << 23) | 3 | (5 << 2) | (3 << 7), (1 << 23) | (3 << 7) | (3 << 9) | (7 << 14)] {
            let mut ge = GeState::new();
            ge.set_register(cmd(op::VERTEX_TYPE, format));
            // Around the block boundary: vertices inside the first block,
            // across the boundary (not lendable) and inside the second.
            for skew in 0..4 {
                ge.vertex_address = VERTICES + BLOCK_SIZE - 3 * ge.vertex_layout().size + skew;
                for n in 0..6 {
                    let borrowed = VertexReader::new(ge.vertex_format(), ge.vertex_layout(), &mut cache, ge.vertex_address, ge.index_address).get(n);
                    let alone = VertexReader::new(ge.vertex_format(), ge.vertex_layout(), &mut reference, ge.vertex_address, ge.index_address).get(n);
                    assert_eq!(borrowed, alone, "format {format:#x} skew {skew} vertex {n}");
                    assert!(borrowed.is_some() || skew % 4 != 0);
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, 3 * 4 * 6);
    }

    #[test]
    fn a_3d_strip_stores_each_vertex_once() {
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        positions_3d(&mut memory, &mut ge, VERTICES, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]);
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::TRIANGLE_STRIP << 16) | 4);

        assert_eq!(frame.vertices().len(), 4);
        // Stored as one index run (strip, 4 vertices, from 0), drawn as two triangles.
        assert_eq!(frame.indices(), &[primitive::TRIANGLE_STRIP as u16, 4, 0]);
        // (The second triangle's first two corners swapped: one winding, `strip_triangle`.)
        assert_eq!(frame.draw_indices(&frame.draws()[0]).collect::<Vec<_>>(), [0, 1, 2, 2, 1, 3]);
        let corners: Vec<(f32, f32)> = frame.draw_corners(&frame.draws()[0]).map(|vertex| (vertex.x, vertex.y)).collect();
        assert_eq!(corners, [(100.0, 100.0), (110.0, 100.0), (100.0, 110.0), (100.0, 110.0), (110.0, 100.0), (110.0, 110.0)]);

        // A second strip with the same state joins the draw; its indices
        // count on from the first strip's vertices.
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::TRIANGLE_STRIP << 16) | 4);
        assert_eq!(frame.draws().len(), 1);
        assert_eq!(&frame.indices()[3..], &[primitive::TRIANGLE_STRIP as u16, 4, 4], "the run's first vertex moved on");
        assert_eq!(frame.draw_indices(&frame.draws()[0]).collect::<Vec<_>>(), [0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]);
    }

    #[test]
    fn a_batch_of_prims_gives_what_they_give_one_by_one() {
        // A strip of 5, a list of 4 (one triangle, one vertex left over), a
        // strip of 2 (no triangle) and a fan of 4, one after the other.
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        let positions: Vec<[f32; 3]> = (0..15).map(|i| [i as f32 * 0.25, (i % 3) as f32 * 0.5, 0.0]).collect();
        positions_3d(&mut memory, &mut ge, VERTICES, &positions);
        let prims = [
            cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 5),
            cmd(op::PRIM, primitive::TRIANGLES << 16 | 4),
            cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 2),
            cmd(op::PRIM, primitive::TRIANGLE_FAN << 16 | 4),
        ];
        let corners = |frame: &Frame| -> Vec<(f32, f32)> {
            frame.draws().iter().flat_map(|draw| frame.draw_corners(draw).map(|v| (v.x, v.y)).collect::<Vec<_>>()).collect()
        };

        let mut batched = new_boxed_frame();
        let mut stats = FrameStats::new();
        let mut states = DrawStateCache::new();
        record_now(&mut batched, &mut stats, &mut LoadedPalette::new(), &mut states, &ge, &mut memory, &prims);

        let mut alone = new_boxed_frame();
        let mut states = DrawStateCache::new();
        let mut one_by_one = ge.clone();
        for prim in prims {
            record_now(&mut alone, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut states, &one_by_one, &mut memory, &[prim]);
            one_by_one.advance_after_draw(prim.data() & 0xFFFF);
        }

        assert_eq!(corners(&batched), corners(&alone));
        assert_eq!((3 + 1 + 0 + 2) * 3, batched.corner_count(), "all triangles");
        assert_eq!(batched.draws().len(), 1);
    }

    #[test]
    fn a_consumer_thread_records_what_the_producer_alone_records() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        // 2,000 strips of 3..8 vertices from one buffer, one PRIM each (a
        // job each): the rings wrap several times.
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        let positions: Vec<[f32; 3]> = (0..20_000).map(|i| [(i % 97) as f32 * 0.01, (i % 89) as f32 * 0.01, 0.0]).collect();
        positions_3d(&mut memory, &mut ge, VERTICES, &positions);
        let prims: Vec<Command> = (0..2000).map(|i| cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | (3 + i % 6))).collect();
        let corners = |frame: &Frame| -> Vec<(u32, u32)> {
            frame.draws().iter().flat_map(|draw| frame.draw_corners(draw).map(|v| (v.x.to_bits(), v.y.to_bits())).collect::<Vec<_>>()).collect()
        };
        let mut record = |frame: &mut Frame, stream: &mut DrawStream| {
            let mut ge = ge.clone();
            let mut states = DrawStateCache::new();
            let mut palette = LoadedPalette::new();
            let mut stats = FrameStats::new();
            let frame: *mut Frame = frame;
            for &prim in &prims {
                // Safe: the catalog is only used by this (the producer's) thread.
                let mut catalog = unsafe { Frame::catalog_raw(frame) };
                let queues = &mut Queues { stream: &mut *stream, builder: None };
                record_prims(frame, &mut catalog, &mut stats, &mut palette, &mut states, &ge, &mut memory, &[prim], queues);
                ge.advance_after_draw(prim.data() & 0xFFFF);
            }
            stream.finish(&mut stats);
        };

        let mut alone = new_boxed_frame();
        record(&mut alone, &mut DrawStream::new());

        static HOOKS: StreamHooks = StreamHooks { wake_consumer: || {}, wait: std::thread::yield_now };
        let stream: &'static mut DrawStream = Box::leak(Box::new(DrawStream::new()));
        stream.set_hooks(Some(&HOOKS));
        let shared = stream as *const DrawStream as usize;
        let done = Arc::new(AtomicBool::new(false));
        let consumer = {
            let done = done.clone();
            std::thread::spawn(move || {
                // Safe: `DrawStream` is Sync; the stream lives for ever.
                let stream = unsafe { &*(shared as *const DrawStream) };
                while !done.load(Ordering::Acquire) {
                    stream.record_published();
                    std::thread::yield_now();
                }
            })
        };
        let mut threaded = new_boxed_frame();
        record(&mut threaded, stream);
        done.store(true, Ordering::Release);
        consumer.join().unwrap();

        assert!(alone.corner_count() > 10_000);
        assert_eq!(corners(&threaded), corners(&alone));
        assert_eq!(threaded.draws().len(), alone.draws().len());
    }

    /// Test memory whose main RAM the copier reads (`PspMemory::defer`),
    /// through `copier_test_read` (a plain function, as on the Vita).
    struct DeferrableTestMemory(TestMemory);

    impl PspMemory for DeferrableTestMemory {
        fn read_u32(&mut self, address: u32) -> Option<u32> {
            self.0.read_u32(address)
        }
        fn defer(&mut self, address: u32, _bytes: u32) -> bool {
            address >= crate::memory::RAM_START
        }
    }

    static COPIER_TEST_MEMORY: std::sync::Mutex<Option<TestMemory>> = std::sync::Mutex::new(None);

    static COPIER_TEST_READS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn copier_test_read(address: u32, out: &mut [u32]) -> bool {
        COPIER_TEST_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut memory = COPIER_TEST_MEMORY.lock().unwrap();
        let memory = memory.as_mut().unwrap();
        for (index, word) in out.iter_mut().enumerate() {
            match memory.read_u32(address + 4 * index as u32) {
                Some(value) => *word = value,
                None => return false,
            }
        }
        true
    }

    fn copier_test_sample(address: u32, positions: &[usize], out: &mut [u32]) -> bool {
        positions.iter().zip(out.iter_mut()).all(|(&position, word)| copier_test_read(address + 4 * position as u32, core::slice::from_mut(word)))
    }

    #[test]
    fn a_copier_thread_and_a_consumer_thread_record_what_the_producer_alone_records() {
        use crate::draw_stream::{CopierHooks, DeferredReader};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        // As above: 2,000 strips, a job each, the rings wrap several times.
        let mut memory = TestMemory::default();
        let mut ge = ge_for_3d();
        let positions: Vec<[f32; 3]> = (0..20_000).map(|i| [(i % 97) as f32 * 0.01, (i % 89) as f32 * 0.01, 0.0]).collect();
        positions_3d(&mut memory, &mut ge, VERTICES, &positions);
        *COPIER_TEST_MEMORY.lock().unwrap() = Some(memory.clone());
        let prims: Vec<Command> = (0..2000).map(|i| cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | (3 + i % 6))).collect();
        let corners = |frame: &Frame| -> Vec<(u32, u32)> {
            frame.draws().iter().flat_map(|draw| frame.draw_corners(draw).map(|v| (v.x.to_bits(), v.y.to_bits())).collect::<Vec<_>>()).collect()
        };
        let mut memory = DeferrableTestMemory(memory);
        let mut record = |frame: &mut Frame, stream: &mut DrawStream| {
            let mut ge = ge.clone();
            let mut states = DrawStateCache::new();
            let mut palette = LoadedPalette::new();
            let mut stats = FrameStats::new();
            let frame: *mut Frame = frame;
            for &prim in &prims {
                // Safe: the catalog is only used by this (the producer's) thread.
                let mut catalog = unsafe { Frame::catalog_raw(frame) };
                let queues = &mut Queues { stream: &mut *stream, builder: None };
                record_prims(frame, &mut catalog, &mut stats, &mut palette, &mut states, &ge, &mut memory, &[prim], queues);
                ge.advance_after_draw(prim.data() & 0xFFFF);
            }
            stream.finish(&mut stats);
        };

        let mut alone = new_boxed_frame();
        record(&mut alone, &mut DrawStream::new());

        const READER: DeferredReader = DeferredReader { read: copier_test_read, sample: copier_test_sample, copy_bytes: |_, _| false };
        static HOOKS: StreamHooks = StreamHooks { wake_consumer: || {}, wait: std::thread::yield_now };
        static COPIER: CopierHooks = CopierHooks { wake: || {} };

        // Single thread first: no copier thread takes the jobs, so the
        // producer copies them, as for a copier that fell behind
        // (`COPIER_LAG_JOBS`), and before it drains.
        let mut drained = new_boxed_frame();
        let mut stream = Box::new(DrawStream::new());
        stream.set_reader(Some(READER));
        stream.set_copier(Some(&COPIER));
        let helped_before = crate::draw_stream::PRODUCER_COPIES.load(Ordering::Relaxed);
        record(&mut drained, &mut stream);
        assert_eq!(corners(&drained), corners(&alone));
        assert!(crate::draw_stream::PRODUCER_COPIES.load(Ordering::Relaxed) > helped_before, "the producer helped");
        assert!(COPIER_TEST_READS.load(Ordering::Relaxed) >= 2000, "every job's vertices went through the reader");

        let stream: &'static mut DrawStream = Box::leak(Box::new(DrawStream::new()));
        stream.set_hooks(Some(&HOOKS));
        stream.set_reader(Some(READER));
        stream.set_copier(Some(&COPIER));
        let shared = stream as *const DrawStream as usize;
        let done = Arc::new(AtomicBool::new(false));
        let spawn = |copier: bool| {
            let done = done.clone();
            std::thread::spawn(move || {
                // Safe: `DrawStream` is Sync; the stream lives for ever.
                let stream = unsafe { &*(shared as *const DrawStream) };
                while !done.load(Ordering::Acquire) {
                    if copier {
                        stream.copy_published();
                    } else {
                        stream.record_published();
                    }
                    std::thread::yield_now();
                }
            })
        };
        let threads = [spawn(true), spawn(false)];
        let mut threaded = new_boxed_frame();
        let reads_before = COPIER_TEST_READS.load(Ordering::Relaxed);
        record(&mut threaded, stream);
        assert!(stream.all_copied() && stream.is_idle());
        assert!(COPIER_TEST_READS.load(Ordering::Relaxed) - reads_before >= 2000, "the copier thread read them");
        done.store(true, Ordering::Release);
        for thread in threads {
            thread.join().unwrap();
        }

        assert!(alone.corner_count() > 10_000);
        assert_eq!(corners(&threaded), corners(&alone));
        assert_eq!(threaded.draws().len(), alone.draws().len());
    }

    static SAMPLE_TEST_MEMORY: std::sync::Mutex<Option<TestMemory>> = std::sync::Mutex::new(None);
    static SAMPLE_TEST_READS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn sample_test_bytes(address: u32, out: &mut [u8]) -> bool {
        SAMPLE_TEST_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut memory = SAMPLE_TEST_MEMORY.lock().unwrap();
        let memory = memory.as_mut().unwrap();
        out.iter_mut().enumerate().all(|(n, byte)| {
            let at = address + n as u32;
            memory.read_u32(at & !3).map(|word| *byte = (word >> (8 * (at & 3))) as u8).is_some()
        })
    }

    /// A VRAM texture's sample is the one the display compares, read past
    /// the capture's memory where there is a copier's reader (read through
    /// it, its blocks would count as read by the capture).
    #[test]
    fn a_vram_texture_is_sampled_past_the_captures_memory() {
        crate::texture_cache::KEEP_DRAWN_SMALL.store(true, core::sync::atomic::Ordering::Relaxed); // (off by default)
        use crate::draw_stream::DeferredReader;
        const TILES: u32 = 0x0417_4000;
        fn word(address: u32) -> u32 {
            (address ^ TILES).wrapping_mul(0x9E37_79B9)
        }
        fn read(_: u32, _: &mut [u32]) -> bool {
            false
        }
        fn bytes(_: u32, _: &mut [u8]) -> bool {
            false
        }
        fn sample(address: u32, positions: &[usize], out: &mut [u32]) -> bool {
            out.iter_mut().zip(positions).for_each(|(out, &position)| *out = word(address + 4 * position as u32));
            true
        }
        let big = TextureDescriptor { address: TILES, buffer_width: 512, width: 512, height: 512, format: crate::texture::format::CLUT8, ..Default::default() };
        let small = TextureDescriptor { address: TILES, buffer_width: 64, width: 64, height: 64, ..big };
        let mut frame = new_boxed_frame();
        let frame: *mut Frame = &mut *frame;
        // Safe: the catalog is only used by this thread.
        let mut catalog = unsafe { Frame::catalog_raw(frame) };
        let (big_at, small_at) = (catalog.add_texture(big).unwrap(), catalog.add_texture(small).unwrap());
        let mut stream = Box::new(DrawStream::new());
        stream.set_reader(Some(DeferredReader { read, sample, copy_bytes: bytes }));
        let (mut stats, mut memory) = (FrameStats::new(), TestMemory::default()); // (nothing readable in it)
        for index in [big_at, small_at] {
            sample_texture_at(&mut catalog, &mut stats, &mut memory, &mut stream, index);
        }
        let wanted = [big, small].map(|texture| crate::texture_cache::drawn_sample(&texture, &mut |positions, out| sample(TILES, positions, out)));
        // Safe: as above.
        let frame = unsafe { &*frame };
        assert!(!wanted.contains(&0));
        assert_eq!([big_at, small_at].map(|index| frame.texture_sample(index as usize)), wanted);
    }

    /// Phantasy Star Portable's UI sheet (256x256 CLUT8 at 0x041F50C0) runs
    /// past VRAM's end. Its sample was read as one run past the end, which
    /// the Vita's reader refuses (`badread=..@041f50c0+fcc0`): unsampled.
    /// Sampled as the GE reads it, on from VRAM's start, it is the sample the
    /// display takes of its copy (`texture_cache` wraps it the same way).
    #[test]
    fn a_vram_texture_running_past_vram_end_is_sampled_on_from_vram_start() {
        use crate::draw_stream::DeferredReader;
        use crate::memory::{VRAM_END, VRAM_START};
        const SHEET: u32 = 0x041F_50C0;
        fn word(address: u32) -> u32 {
            address.wrapping_mul(0x9E37_79B9) | 1
        }
        fn read(_: u32, _: &mut [u32]) -> bool {
            false
        }
        fn bytes(_: u32, _: &mut [u8]) -> bool {
            false
        }
        // As the Vita's: a run past VRAM's end is refused.
        fn sample(address: u32, positions: &[usize], out: &mut [u32]) -> bool {
            let last = positions.iter().copied().max().unwrap_or(0) as u32;
            if address < VRAM_START || address + 4 * (last + 1) > VRAM_END {
                return false;
            }
            out.iter_mut().zip(positions).for_each(|(out, &position)| *out = word(address + 4 * position as u32));
            true
        }
        let sheet = TextureDescriptor {
            address: SHEET,
            buffer_width: 256,
            width: 256,
            height: 256,
            format: crate::texture::format::CLUT8,
            swizzled: 1,
            ..Default::default()
        };
        let mut frame = new_boxed_frame();
        let frame: *mut Frame = &mut *frame;
        // Safe: the catalog is only used by this thread.
        let mut catalog = unsafe { Frame::catalog_raw(frame) };
        let index = catalog.add_texture(sheet).unwrap();
        let mut stream = Box::new(DrawStream::new());
        stream.set_reader(Some(DeferredReader { read, sample, copy_bytes: bytes }));
        let (mut stats, mut memory) = (FrameStats::new(), TestMemory::default());
        sample_texture_at(&mut catalog, &mut stats, &mut memory, &mut stream, index);
        let wrapped = |address: u32| if address >= VRAM_END { address - (VRAM_END - VRAM_START) } else { address };
        let wanted = crate::texture_cache::drawn_sample(&sheet, &mut |positions, out| {
            out.iter_mut().zip(positions).for_each(|(out, &position)| *out = word(wrapped(SHEET + 4 * position as u32)));
            true
        });
        // Safe: as above.
        let frame = unsafe { &*frame };
        assert_ne!(wanted, 0);
        assert_eq!(frame.texture_sample(index as usize), wanted);
    }

    /// The capture thread notes the textures of a frame it queues for the
    /// recorder as it walks it (`EarlyBoard::note_textures`).
    #[test]
    fn the_board_lists_the_textures_of_a_frame_the_recorder_makes() {
        use crate::early_frame::{EarlyBoard, EarlyCursor, FrameBases};
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0xFFFF_FFFF);
        vertex(&mut memory, VERTICES + 16, 32, 16, 32, 16, 0xFFFF_FFFF);
        memory.write(0x0895_0000, &[7; 4096]);
        let mut cache = VertexCache::new(Box::leak(vec![FrameVertex::default(); 64].into_boxed_slice()));
        cache.set_raw_arena(Box::leak(vec![0u8; 2 * crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice()));
        let board: &'static EarlyBoard = Box::leak(Box::new(EarlyBoard::new()));
        let mut builder = FrameBuilder::new();
        builder.set_lists(Some(crate::frame_builder::DirectLists::boxed()));
        builder.set_board(Some(board));
        let mut stream = Box::new(DrawStream::new());
        let mut frame = new_boxed_frame();
        let frame: *mut Frame = &mut *frame;
        // The frame before had no checkpoint either.
        for _ in 0..2 {
            assert!(builder.begin_frame(true, Some(&mut cache)));
            builder.begin_early(&mut stream);
            board.set_frame(frame, 1, FrameBases::NONE);
        }
        let cursor = EarlyCursor::start(board).unwrap();
        let (mut states, mut palette, mut stats) = (DrawStateCache::new(), LoadedPalette::new(), FrameStats::new());
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        ge.set_register(cmd(op::TEXTURE_FORMAT, 3));
        ge.set_register(cmd(op::TEXTURE_SIZE_0, 5 | (4 << 8)));
        ge.set_register(cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0020));
        for (address, count) in [(0x95_0000, 1), (0x95_0000, 1), (0x95_2000, 2)] {
            ge.set_register(cmd(op::TEXTURE_ADDRESS_0, address));
            // Safe: the catalog is only used by this (the producer's) thread.
            let mut catalog = unsafe { Frame::catalog_raw(frame) };
            let queues = &mut Queues { stream: &mut stream, builder: Some(&mut builder) };
            record_prims(frame, &mut catalog, &mut stats, &mut palette, &mut states, &ge, &mut memory, &[cmd(op::PRIM, (primitive::RECTANGLES << 16) | 2)], queues);
            assert_eq!(cursor.listed_textures(board), count);
            // Safe: the board's slot; a listed descriptor is written.
            let listed = unsafe { (*board.frame().0).textures[count as usize - 1] };
            assert_eq!((listed.address & 0x00FF_FFFF, listed.width, listed.height), (address, 32, 16));
        }
        stream.finish(&mut stats);
    }

    /// `copy_rewritten_texture`: a watched sheet drawn with two palettes is
    /// copied once, in the frames whose pixels changed; one that isn't
    /// watched never.
    #[test]
    fn a_watched_texture_is_copied_when_its_pixels_changed() {
        use crate::texture_copies::{self, TextureCopy};
        const SHEET: u32 = 0x0896_0000;
        let _lock = texture_copies::TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        texture_copies::watch_none();
        let sheet = TextureDescriptor { address: SHEET, buffer_width: 256, width: 256, height: 512, format: crate::texture::format::CLUT4, ..Default::default() };
        let other_palette = TextureDescriptor { clut_format: 3, ..sheet };
        let mut memory = TestMemory::default();
        let mut words: Vec<u32> = (0..16 * 1024u32).map(|n| n.wrapping_mul(0x9E37_79B9)).collect();
        memory.write(SHEET, &words);
        let mut cache = VertexCache::new(Box::leak(vec![FrameVertex::default(); 64].into_boxed_slice()));
        cache.set_raw_arena(Box::leak(vec![0u8; 2 * crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice()));
        let mut builder = FrameBuilder::new();
        builder.set_lists(Some(crate::frame_builder::DirectLists::boxed()));
        assert!(builder.begin_frame(true, Some(&mut cache)));
        let mut stream = Box::new(DrawStream::new());
        // A frame drawing with the sheet under both palettes: its copies.
        let mut draw = |memory: &mut TestMemory| -> (Vec<TextureCopy>, u32) {
            let mut frame = new_boxed_frame();
            let frame: *mut Frame = &mut *frame;
            // Safe: the catalog is only used by this thread.
            let mut catalog = unsafe { Frame::catalog_raw(frame) };
            let mut stats = FrameStats::new();
            for texture in [sheet, other_palette] {
                let index = catalog.add_texture(texture).unwrap();
                copy_rewritten_texture(&mut catalog, &mut stats, memory, &mut Queues { stream: &mut stream, builder: Some(&mut builder) }, index);
            }
            (catalog.texture_copies().to_vec(), stats.texture_copies)
        };
        assert_eq!(draw(&mut memory).1, 0, "not watched");
        texture_copies::watch(&sheet);
        let (copies, count) = draw(&mut memory);
        assert_eq!((copies.len(), count), (1, 1), "one for both palettes");
        // Safe: the arena's bytes, 64 KiB of them.
        let copied = unsafe { core::slice::from_raw_parts(copies[0].data as *const u32, words.len()) };
        assert_eq!(copied, &words[..]);
        assert_eq!(draw(&mut memory).1, 0, "the same pixels: no copy");
        words[17 * 32] ^= 0x10;
        memory.write(SHEET, &words);
        assert_eq!(draw(&mut memory).1, 1, "changed");
        texture_copies::watch_none();
    }

    #[test]
    fn a_texture_sampled_by_the_copier_gets_the_sample_the_capture_thread_takes() {
        use crate::draw_stream::{CopierHooks, DeferredReader};
        use std::sync::atomic::Ordering;
        let mut memory = TestMemory::default();
        vertex(&mut memory, VERTICES, 0, 0, 0, 0, 0xFFFF_FFFF);
        vertex(&mut memory, VERTICES + 16, 32, 16, 32, 16, 0xFFFF_FFFF);
        // A 64 x 32 32-bit texture (2,048 words), every word different.
        let words: Vec<u32> = (0..2048u32).map(|n| n.wrapping_mul(0x9E37_79B9) | 1).collect();
        memory.write(0x0895_0000, &words);
        *SAMPLE_TEST_MEMORY.lock().unwrap() = Some(memory.clone());
        let mut ge = ge_for_sprites();
        ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
        ge.set_register(cmd(op::TEXTURE_FORMAT, 3));
        ge.set_register(cmd(op::TEXTURE_SIZE_0, 6 | (5 << 8)));
        ge.set_register(cmd(op::TEXTURE_ADDRESS_0, 0x95_0000));
        ge.set_register(cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0040));
        let prim = cmd(op::PRIM, (primitive::RECTANGLES << 16) | 2);
        let mut memory = DeferrableTestMemory(memory);
        // Two draws with the texture: sampled at the first only.
        let mut record = |frame: &mut Frame, stream: &mut DrawStream| {
            let (mut states, mut palette, mut stats) = (DrawStateCache::new(), LoadedPalette::new(), FrameStats::new());
            let frame: *mut Frame = frame;
            for _ in 0..2 {
                // Safe: the catalog is only used by this (the producer's) thread.
                let mut catalog = unsafe { Frame::catalog_raw(frame) };
                let queues = &mut Queues { stream: &mut *stream, builder: None };
                record_prims(frame, &mut catalog, &mut stats, &mut palette, &mut states, &ge, &mut memory, &[prim], queues);
            }
            stream.finish(&mut stats);
        };

        let mut alone = new_boxed_frame();
        record(&mut alone, &mut DrawStream::new());
        let positions = crate::texture::quick_sample_positions_in(words.len());
        assert_eq!(alone.texture_sample(0), crate::texture::quick_sample(&positions.map(|position| words[position])));

        // The jobs' memory (the vertices) from this test's memory too.
        fn read(address: u32, out: &mut [u32]) -> bool {
            let mut memory = SAMPLE_TEST_MEMORY.lock().unwrap();
            let memory = memory.as_mut().unwrap();
            out.iter_mut().enumerate().all(|(n, word)| memory.read_u32(address + 4 * n as u32).map(|value| *word = value).is_some())
        }
        // The texture's sample words counted (the jobs sample their vertices
        // with it too).
        fn sample(address: u32, positions: &[usize], out: &mut [u32]) -> bool {
            if address == 0x0895_0000 {
                SAMPLE_TEST_READS.fetch_add(positions.len(), std::sync::atomic::Ordering::Relaxed);
            }
            positions.iter().zip(out.iter_mut()).all(|(&position, word)| read(address + 4 * position as u32, core::slice::from_mut(word)))
        }
        const READER: DeferredReader = DeferredReader { read, sample, copy_bytes: sample_test_bytes };
        static COPIER: CopierHooks = CopierHooks { wake: || {} };
        let mut stream = Box::new(DrawStream::new());
        stream.set_reader(Some(READER));
        stream.set_copier(Some(&COPIER));
        let mut tasked = new_boxed_frame();
        record(&mut tasked, &mut stream);
        assert_eq!(tasked.texture_sample(0), alone.texture_sample(0));
        assert_eq!(SAMPLE_TEST_READS.load(Ordering::Relaxed), 8, "the copier's reader sampled the 8 words, once");
    }

    #[test]
    fn strip_becomes_triangles() {
        let mut memory = TestMemory::default();
        for i in 0..4 {
            vertex(&mut memory, VERTICES + 16 * i, i as i16, 0, 0, 0, 0xFFFF_FFFF);
        }
        let ge = ge_for_sprites();
        let mut frame = new_boxed_frame();
        let mut stats = FrameStats::new();
        record_prim_data(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, (primitive::TRIANGLE_STRIP << 16) | 4);
        let xs: Vec<f32> = frame.vertices().iter().map(|v| v.x).collect();
        // The second triangle's first two corners swapped (`strip_triangle`).
        assert_eq!(xs, vec![0.0, 1.0, 2.0, 2.0, 1.0, 3.0]);
    }

    /// Memory that lends its words (as a job's copied memory does).
    struct Lending {
        base: u32,
        words: Vec<u32>,
    }

    impl PspMemory for Lending {
        fn read_u32(&mut self, address: u32) -> Option<u32> {
            self.words.get((address.checked_sub(self.base)? / 4) as usize).copied()
        }
        fn borrow_words(&mut self, address: u32, count: usize) -> Option<&[u32]> {
            let first = (address.checked_sub(self.base)? / 4) as usize;
            self.words.get(first..first + count)
        }
    }

    /// PRIMs of more than RUN_VERTICES vertices as one run (`LONG_RUNS`): the
    /// triangles of the general path, bit by bit, for strips, lists and fans,
    /// unlit and lit; one with a vertex behind the near plane still takes the
    /// general path.
    #[test]
    fn long_prims_are_one_run_with_the_same_triangles() {
        use core::sync::atomic::Ordering::Relaxed;
        let float24 = |value: f32| value.to_bits() >> 8;
        let count = 347u32; // a list's last two vertices make no triangle
        for lit in [false, true] {
            for primitive_type in [primitive::TRIANGLES, primitive::TRIANGLE_STRIP, primitive::TRIANGLE_FAN] {
                for behind in [false, true] {
                    let mut ge = ge_for_3d();
                    // 8888 colour, float normal, float position.
                    ge.set_register(cmd(op::VERTEX_TYPE, (7 << 2) | (3 << 5) | (3 << 7)));
                    ge.vertex_address = VERTICES;
                    if lit {
                        for (register, value) in [
                            (op::LIGHTING_ENABLE, 1),
                            (op::LIGHT_ENABLE_0, 1),
                            (op::LIGHT_TYPE_0, 1),
                            (op::LIGHT_X_0, float24(0.3)),
                            (op::LIGHT_X_0 + 2, float24(1.0)),
                            (op::LIGHT_AMBIENT_0 + 1, 0xC0_C0C0),
                            (op::LIGHT_AMBIENT_0 + 2, 0x80_8080),
                            (op::MATERIAL_UPDATE, 3),
                            (op::MATERIAL_SPECULAR, 0xFF_FFFF),
                            (op::MATERIAL_SPECULAR_COEFFICIENT, float24(4.0)),
                            (op::AMBIENT_COLOR, 0x20_2020),
                        ] {
                            ge.set_register(cmd(register, value));
                        }
                    }
                    let words: Vec<u32> = (0..count)
                        .flat_map(|i| {
                            let turn = i as f32 * 0.37;
                            let z = if behind && i == 200 { -3.0 } else { 0.4 * (turn * 1.7).sin() };
                            let (x, y) = (3.0 * turn.cos(), 2.0 * turn.sin() + i as f32 * 0.013);
                            let color = 0x8000_0000 | i.wrapping_mul(0x0012_3457) & 0x7FFF_FFFF;
                            [color, turn.sin().to_bits(), 0.2f32.to_bits(), turn.cos().to_bits(), x.to_bits(), y.to_bits(), z.to_bits()]
                        })
                        .collect();
                    let record = |long: bool| {
                        LONG_RUNS.store(long, Relaxed);
                        let mut memory = Lending { base: VERTICES, words: words.clone() };
                        let (mut frame, mut stats) = (new_boxed_frame(), FrameStats::new());
                        record_now(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, &[cmd(op::PRIM, primitive_type << 16 | count)]);
                        LONG_RUNS.store(true, Relaxed);
                        let corners: Vec<[u32; 8]> = frame
                            .draws()
                            .iter()
                            .flat_map(|draw| frame.screen_corners(draw))
                            .map(|v| [v.x, v.y, v.z, v.w, v.u, v.v, f32::from_bits(v.color), v.fog].map(f32::to_bits))
                            .collect();
                        (corners, stats.long_runs)
                    };
                    let ((old, old_runs), (new, new_runs)) = (record(false), record(true));
                    let case = format!("lit {lit}, primitive {primitive_type}, behind {behind}");
                    assert!(old.len() > 300, "{case}: {} corners", old.len());
                    assert!(old == new, "{case}: other triangles");
                    assert_eq!((old_runs, new_runs), (0, !behind as u32), "{case}: long runs");
                }
            }
        }
    }

    /// Through-mode corners made once per vertex (`THROUGH_CORNERS`) give the
    /// frame of making them for every triangle: strips, fans and lists, and
    /// where the readable memory ends in the middle of a PRIM.
    #[test]
    fn through_corners_made_once_give_the_same_frame() {
        use core::sync::atomic::Ordering::Relaxed;
        let format = VertexFormat(0x80_011E); // through: u16 uv, 8888, s16 position
        assert_eq!(format.layout().size, 16);
        for primitive_type in [primitive::TRIANGLES, primitive::TRIANGLE_STRIP, primitive::TRIANGLE_FAN] {
            for readable in [64, 20] {
                let mut ge = ge_for_3d();
                ge.set_register(cmd(op::VERTEX_TYPE, format.0));
                ge.vertex_address = VERTICES;
                let words: Vec<u32> = (0..readable)
                    .flat_map(|i: u32| [i * 3 << 16 | i, 0x8000_0000 | i.wrapping_mul(0x0004_3457), (i * 7 % 200) << 16 | i * 5 % 400, i * 9])
                    .collect();
                let prims: Vec<Command> = [4u32, 3, 7, 30, 2, 5].iter().map(|count| cmd(op::PRIM, primitive_type << 16 | count)).collect();
                let record = |once: bool| {
                    THROUGH_CORNERS.store(once, Relaxed);
                    let mut memory = Lending { base: VERTICES, words: words.clone() };
                    let (mut frame, mut stats) = (new_boxed_frame(), FrameStats::new());
                    record_now(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, &prims);
                    THROUGH_CORNERS.store(true, Relaxed);
                    let bits = |v: &FrameVertex| [v.x, v.y, v.z, v.w, v.u, v.v, f32::from_bits(v.color), v.fog].map(f32::to_bits);
                    let vertices: Vec<[u32; 8]> = frame.vertices().iter().map(bits).collect();
                    (frame.draws().to_vec(), vertices, frame.indices[..frame.index_count as usize].to_vec())
                };
                let (each, once) = (record(false), record(true));
                let case = format!("primitive {primitive_type}, {readable} readable");
                assert!(each.1.len() > 10, "{case}: {} vertices", each.1.len());
                assert!(each == once, "{case}: recorded otherwise");
            }
        }
    }

    /// Through-mode PRIMs written whole (`THROUGH_RUNS`): the draws, vertices
    /// and indices of the general path, bit by bit, for every colour format,
    /// without texture coordinates too, for lists, strips, fans and rectangles
    /// (too short, longer than a run, with vertices left over, at addresses
    /// that are no multiple of 4), one job or a job each, blended or not, and where the readable
    /// memory ends in the middle of a PRIM.
    #[test]
    fn through_mode_prims_written_whole_are_the_same_frame() {
        use core::sync::atomic::Ordering::Relaxed;
        let _switch = THROUGH_SWITCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let counts = [4u32, 3, 7, 34, 2, 1, 64, 65, 5, 6];
        let mut taken = 0;
        // u16 texture coordinates or none, colours none and 5650 to 8888; and
        // float positions, which stay on the general path.
        for format in [0x80_0102, 0x80_0112, 0x80_0116, 0x80_011A, 0x80_011E, 0x80_0100, 0x80_011C, 0x80_019E].map(VertexFormat) {
            let size = format.layout().size;
            for (primitive_type, skew, blending, short) in [
                (primitive::TRIANGLES, 0, true, false),
                (primitive::TRIANGLE_STRIP, 0, false, false),
                (primitive::TRIANGLE_STRIP, 2, true, false),
                (primitive::TRIANGLE_STRIP, 0, true, true),
                (primitive::TRIANGLE_FAN, 0, true, false),
                (primitive::RECTANGLES, 0, false, false),
                (primitive::RECTANGLES, 2, true, true),
            ] {
                let mut ge = ge_for_3d();
                ge.set_register(cmd(op::VERTEX_TYPE, format.0));
                ge.set_register(cmd(op::ALPHA_BLEND_ENABLE, blending as u32));
                ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
                ge.set_register(cmd(op::TEXTURE_SIZE_0, 6 | 5 << 8));
                ge.set_register(cmd(op::TEXTURE_ADDRESS_0, 0x95_0000));
                ge.set_register(cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0040));
                ge.vertex_address = VERTICES + skew;
                // Bytes without a pattern the fields could share. (Floats:
                // small whole numbers, all finite.)
                let float = format.position_format() == 3;
                let vertices = counts.iter().sum::<u32>() / if short { 2 } else { 1 };
                let words: Vec<u32> = (0..(vertices * size + skew).div_ceil(4))
                    .map(|i| if float { ((i * 7 % 300) as f32).to_bits() } else { (i / 5).wrapping_mul(0x9E37_79B1) ^ i.wrapping_mul(0x0003_4567) })
                    .collect();
                let prims: Vec<Command> = counts.iter().map(|count| cmd(op::PRIM, primitive_type << 16 | count)).collect();
                let record = |whole: bool, batched: bool| {
                    THROUGH_RUNS.store(whole, Relaxed);
                    THROUGH_BATCHES.store(batched, Relaxed);
                    let mut memory = Lending { base: VERTICES, words: words.clone() };
                    let (mut frame, mut stats) = (new_boxed_frame(), FrameStats::new());
                    record_now(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, &prims);
                    THROUGH_RUNS.store(true, Relaxed);
                    THROUGH_BATCHES.store(true, Relaxed);
                    let bits = |v: &FrameVertex| [v.x, v.y, v.z, v.w, v.u, v.v, f32::from_bits(v.color), v.fog].map(f32::to_bits);
                    let vertices: Vec<[u32; 8]> = frame.vertices().iter().map(bits).collect();
                    let counted = (stats.fallback_prims, stats.fallback_vertices, stats.unreadable_draws, stats.frame_overflows);
                    (frame.draws().to_vec(), vertices, frame.indices[..frame.index_count as usize].to_vec(), counted)
                };
                let each = record(false, false);
                let case = format!("format {:x}, primitive {primitive_type}, skew {skew}, blending {blending}, short {short}", format.0);
                taken += each.1.len();
                for (whole, batched) in [(true, false), (false, true), (true, true)] {
                    let way = record(whole, batched);
                    assert_eq!(each.3, way.3, "{case}, whole {whole}, batched {batched}: counted otherwise");
                    assert!((&each.0, &each.1, &each.2) == (&way.0, &way.1, &way.2), "{case}, whole {whole}, batched {batched}: recorded otherwise");
                }
            }
        }
        assert!(taken > 10_000, "{taken} vertices");
        assert!(WRITTEN_WHOLE.load(Relaxed) > 300, "few written whole");
    }

    /// Held by the tests that switch how 2D PRIMs are recorded.
    static THROUGH_SWITCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Untextured 2D strips that only cut a rectangle into pieces
    /// (`JOIN_STRIPS`): God of War's depth clear, nine strips of 30 pieces, is
    /// nine rectangles in one draw, whose corners are the strips' own; a
    /// textured one stays in pieces.
    #[test]
    fn strips_of_a_rectangles_pieces_are_the_rectangle() {
        use crate::join_strips::JOIN_STRIPS;
        use core::sync::atomic::Ordering::Relaxed;
        const PIECES: usize = 30;
        let _switch = THROUGH_SWITCH.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // A vertex: u, v, x, y, z (u16 each).
        let shorts: Vec<u16> = (0..9)
            .flat_map(|row| (0..=PIECES as i32).flat_map(move |k| [(k, row), (k, row + 1)]))
            .flat_map(|(k, row)| [32 * k, 32 * row, 16 * k, 16 * row, 0xFFFF].map(|value| value as u16))
            .collect();
        let words: Vec<u32> = shorts.chunks(2).map(|two| two[0] as u32 | (*two.get(1).unwrap_or(&0) as u32) << 16).collect();
        let record = |textured: bool, join: bool| {
            let mut ge = ge_for_3d();
            ge.set_register(cmd(op::VERTEX_TYPE, 0x80_0102));
            ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, textured as u32));
            ge.set_register(cmd(op::TEXTURE_SIZE_0, 9 | 9 << 8));
            ge.set_register(cmd(op::TEXTURE_ADDRESS_0, 0x95_0000));
            ge.set_register(cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0200));
            ge.vertex_address = VERTICES;
            let mut memory = Lending { base: VERTICES, words: words.clone() };
            let prims = [cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 2 * (PIECES as u32 + 1)); 9];
            let (mut frame, mut stats) = (new_boxed_frame(), FrameStats::new());
            JOIN_STRIPS.store(join, Relaxed);
            record_now(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, &prims);
            JOIN_STRIPS.store(true, Relaxed);
            assert_eq!(frame.draws().len(), 1, "textured {textured}, joined {join}");
            let draw = frame.draws()[0];
            frame.screen_corners(&draw).collect::<Vec<_>>()
        };
        let whole = record(false, false);
        assert_eq!(whole.len(), 9 * 6 * PIECES);
        // Six corners a piece: the first piece's left ones, the last one's right ones.
        let rectangles: Vec<_> = whole
            .chunks(6 * PIECES)
            .flat_map(|row| {
                let (first, last) = (&row[..6], &row[6 * PIECES - 6..]);
                [first[0], first[1], last[2], last[3], first[4], last[5]]
            })
            .collect();
        assert_eq!(record(false, true), rectangles);
        assert_eq!(record(true, true), record(true, false));
    }

    /// A job's PRIMs of texgen from the position at once (`TEXGEN_CALLS`): the
    /// draws, vertices and indices of recording them one by one, bit by bit,
    /// for strips, lists and fans, projective or not, with PRIMs behind the
    /// near plane, too short or too long among them.
    #[test]
    fn a_jobs_texgen_prims_are_recorded_as_one_by_one() {
        use core::sync::atomic::Ordering::Relaxed;
        let float24 = |value: f32| value.to_bits() >> 8;
        // God of War's format: u16 texture coordinates, 8888, s8 normals, float positions.
        let format = VertexFormat(0x1BE);
        let projective = [0.3, -0.7, 0.01, 0.2, 0.6, -0.02, -0.4, 0.1, 0.3, 0.5, 0.25, 1.5];
        let affine = [0.3, -0.7, 0.0, 0.2, 0.6, 0.0, -0.4, 0.1, 0.0, 0.5, 0.25, 1.0];
        let counts = [6u32, 5, 61, 2, 9, 60, 3, 7, 8, 4];
        for matrix in [projective, affine] {
            for primitive_type in [primitive::TRIANGLES, primitive::TRIANGLE_STRIP, primitive::TRIANGLE_FAN] {
                for behind in [false, true] {
                    let mut ge = ge_for_3d();
                    ge.set_register(cmd(op::VERTEX_TYPE, format.0));
                    ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
                    ge.set_register(cmd(op::TEXTURE_SIZE_0, 4 | 4 << 8));
                    ge.set_register(cmd(op::TEXTURE_ADDRESS_0, 0x95_0000));
                    ge.set_register(cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0010));
                    ge.set_register(cmd(op::TEXTURE_MAP_MODE, 1));
                    ge.set_register(cmd(op::TEXGEN_MATRIX_NUMBER, 0));
                    for value in matrix {
                        ge.set_register(cmd(op::TEXGEN_MATRIX_DATA, float24(value)));
                    }
                    ge.vertex_address = VERTICES;
                    let words: Vec<u32> = (0..counts.iter().sum::<u32>())
                        .flat_map(|i| {
                            let turn = i as f32 * 0.37;
                            let z = if behind && i % 40 == 30 { -3.0 } else { 0.4 * (turn * 1.7).sin() };
                            let (x, y) = (3.0 * turn.cos(), 2.0 * turn.sin() + i as f32 * 0.013);
                            [i, 0x8000_0000 | (i / 3).wrapping_mul(0x0012_3457), 0x0040_2010, x.to_bits(), y.to_bits(), z.to_bits()]
                        })
                        .collect();
                    assert_eq!(format.layout().size, 24);
                    let prims: Vec<Command> = counts.iter().map(|count| cmd(op::PRIM, primitive_type << 16 | count)).collect();
                    let record = |at_once: bool| {
                        TEXGEN_CALLS.store(at_once, Relaxed);
                        let mut memory = Lending { base: VERTICES, words: words.clone() };
                        let (mut frame, mut stats) = (new_boxed_frame(), FrameStats::new());
                        record_now(&mut frame, &mut stats, &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, &prims);
                        TEXGEN_CALLS.store(true, Relaxed);
                        let vertices: Vec<[u32; 8]> = frame
                            .vertices()
                            .iter()
                            .map(|v| [v.x, v.y, v.z, v.w, v.u, v.v, f32::from_bits(v.color), v.fog].map(f32::to_bits))
                            .collect();
                        let draws = frame.draws().to_vec();
                        (draws, vertices, frame.indices[..frame.index_count as usize].to_vec(), stats.fallback_prims, stats.fallback_vertices)
                    };
                    let (each, at_once) = (record(false), record(true));
                    let case = format!("primitive {primitive_type}, behind {behind}, projective {}", matrix[2] != 0.0);
                    assert!(each.1.len() > 100, "{case}: {} vertices", each.1.len());
                    assert!(each == at_once, "{case}: recorded otherwise");
                }
            }
        }
    }

    /// Bare positions lit by the CPU light one vertex for all (`LIT_ONCE`): the
    /// colours of lighting each, under directional lights; a point light
    /// still gives each vertex its own.
    #[test]
    fn bare_positions_are_lit_once() {
        use core::sync::atomic::Ordering::Relaxed;
        let float24 = |value: f32| value.to_bits() >> 8;
        for point in [false, true] {
            for skinned in [false, true] {
                let mut ge = ge_for_3d();
                // Float positions; skinned: one float weight before them.
                ge.set_register(cmd(op::VERTEX_TYPE, (3 << 7) | if skinned { 3 << 9 } else { 0 }));
                ge.vertex_address = VERTICES;
                if skinned {
                    ge.set_register(cmd(op::BONE_MATRIX_NUMBER, 0));
                    for value in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] {
                        ge.set_register(cmd(op::BONE_MATRIX_DATA, float24(value)));
                    }
                }
                for (register, value) in [
                    (op::LIGHTING_ENABLE, 1),
                    (op::LIGHT_ENABLE_0, 1),
                    (op::LIGHT_TYPE_0, if point { 0x101 } else { 1 }),
                    (op::LIGHT_X_0, float24(0.3)),
                    (op::LIGHT_X_0 + 2, float24(2.0)),
                    (op::LIGHT_ATTENUATION_A_0, float24(0.5)),
                    (op::LIGHT_ATTENUATION_A_0 + 1, float24(0.3)),
                    (op::LIGHT_AMBIENT_0 + 1, 0xC0_A060),
                    (op::LIGHT_AMBIENT_0 + 2, 0x80_8080),
                    (op::MATERIAL_AMBIENT, 0x10_2030),
                    (op::MATERIAL_DIFFUSE, 0x60_8040),
                    (op::MATERIAL_SPECULAR, 0x20_2020),
                    (op::MATERIAL_SPECULAR_COEFFICIENT, float24(4.0)),
                    (op::AMBIENT_COLOR, 0x20_2020),
                ] {
                    ge.set_register(cmd(register, value));
                }
                let words: Vec<u32> = (0..90)
                    .flat_map(|i| {
                        let turn = i as f32 * 0.37;
                        let position = [3.0 * turn.cos(), 2.0 * turn.sin(), 0.3 * (turn * 1.7).sin()].map(f32::to_bits);
                        skinned.then_some(1f32.to_bits()).into_iter().chain(position)
                    })
                    .collect();
                let record = |once: bool| {
                    LIT_ONCE.store(once, Relaxed);
                    let mut memory = Lending { base: VERTICES, words: words.clone() };
                    let mut frame = new_boxed_frame();
                    record_now(&mut frame, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut DrawStateCache::new(), &ge, &mut memory, &[cmd(op::PRIM, primitive::TRIANGLE_STRIP << 16 | 90)]);
                    LIT_ONCE.store(true, Relaxed);
                    frame.draws().iter().flat_map(|draw| frame.screen_corners(draw)).collect::<Vec<FrameVertex>>()
                };
                let (each, once) = (record(false), record(true));
                let case = format!("point light {point}, skinned {skinned}");
                assert!(each.len() >= 88 * 3 - 6, "{case}: {} corners", each.len());
                assert!(each == once, "{case}: other vertices");
                let colors = each.iter().map(|vertex| vertex.color).collect::<std::collections::BTreeSet<_>>();
                assert_eq!(colors.len() == 1, !point, "{case}: {} colours", colors.len());
                assert!(colors.iter().all(|color| color & 0xFF_FFFF != 0), "{case}: lit");
            }
        }
    }

    /// Monster Hunter Freedom draws everything indexed (one triangle per
    /// PRIM): the CPU path took ~150 ms per village frame on the Vita.
    /// Indexed PRIMs go raw: the arena holds the vertices the indices name,
    /// in index order, one index run per PRIM; the one 16-bit weight every
    /// vertex has is skinned by the program (its bone in the bone table).
    #[test]
    fn indexed_prims_gather_their_vertices_into_raw_runs() {
        let ge = ge_for_3d();
        // One 16-bit weight, float positions, 8-bit indices: 16-byte vertices.
        let format = VertexFormat((2 << 9) | (3 << 7) | (1 << 11));
        let layout = format.layout();
        assert_eq!(layout.size, 16);
        let inputs = crate::transform::TransformInputs::of(&ge, format);
        let mut words = Vec::new();
        for i in 0..10u32 {
            words.extend([0x8000, (i as f32).to_bits(), 0f32.to_bits(), 0f32.to_bits()]); // weight 1.0
        }
        words.extend([u32::from_le_bytes([7, 8, 9, 2]), u32::from_le_bytes([3, 4, 0, 0])]);
        let mut memory = Lending { base: VERTICES, words };
        let indices = VERTICES + 160;
        let strip = |index_address| PrimCall { primitive_type: primitive::TRIANGLE_STRIP, count: 3, vertex_address: VERTICES, index_address };
        let calls = [strip(indices), strip(indices + 3)];
        let colors = raw_color_fields(&Prepared { gpu_transform: true, ..Prepared::EMPTY }, 0xFFFF_FFFF, inputs.lighting(), format).expect("raw");
        let mut raw = crate::raw_arena::RawArena::new(Box::leak(vec![0u8; crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice()));
        let mut frame = new_boxed_frame();
        let first_index = frame.indices().len();
        let run = {
            let (mut geometry, _) = frame.split();
            record_raw_gathered(&mut geometry, &mut memory, format, &layout, &inputs, (&calls, None), &colors, &mut raw).expect("gathered")
        };
        assert_ne!(run.bones, 0, "one weight: skinned by the program (its bone in the table)");
        let RawPlace::Arena(window) = run.window else { panic!("in the arena") };
        let runs = &frame.indices()[first_index..];
        assert_eq!(runs.len(), 6);
        assert_eq!((runs[0], runs[1], runs[4]), (primitive::TRIANGLE_STRIP as u16, 3, 3));
        assert_eq!(runs[5], runs[2] + 3);
        let x_of = |vertex: u16| {
            let at = window as usize + 16 * vertex as usize + 4;
            f32::from_le_bytes(raw.bytes()[at..at + 4].try_into().unwrap())
        };
        let xs: Vec<f32> = (0..6).map(|n| x_of(runs[2] + n)).collect();
        assert_eq!(xs, vec![7.0, 8.0, 9.0, 2.0, 3.0, 4.0]);
    }

    /// Indexed rectangles were taken by the raw sprite path, which copies
    /// each sprite's vertex pair from the vertices in a row (found reading
    /// the code, 2026-11-16; no dump has indexed sprites): they must be left
    /// to the CPU path, which reads them by index.
    #[test]
    fn indexed_rectangles_are_not_raw_sprites() {
        let plain = VertexFormat((3 << 7) | (2 << 2));
        assert!(sprites_suit_raw(plain, 4));
        for index_bits in [1 << 11, 2 << 11, 3 << 11] {
            assert!(!sprites_suit_raw(VertexFormat(plain.0 | index_bits), 4), "index format {}", index_bits >> 11);
        }
        assert!(!sprites_suit_raw(plain, 0), "no whole sprite");
    }

    /// Indexed PRIMs as `record_raw_converted` and `record_raw_gathered`
    /// record them (a list, a strip and a fan using different parts of one
    /// buffer, for each index size): the corners name the same vertices in
    /// the same order. Float positions, x = the vertex's number.
    /// `convert_indices_in_bounds` as it was until 2026-11-30 (slices and
    /// chunk iterators per PRIM): the reference the pointer walk must match.
    fn convert_indices_in_bounds_sliced<const SIZE: usize>(indices: &[u8], calls: &[PrimCall], lowest: u32, first: u32, out: &mut [u16]) -> bool {
        let delta = first.wrapping_sub(lowest) as u16;
        fn corner<const SIZE: usize>(index: &[u8], delta: u16) -> u16 {
            let low = if SIZE == 1 { index[0] as u16 } else { u16::from_le_bytes([index[0], index[1]]) };
            low.wrapping_add(delta)
        }
        let mut written = 0;
        let mut start = 0;
        for call in calls {
            let count = call.count as usize;
            let triangles = triangle_count(call.primitive_type, call.count) as usize;
            let Some(source) = indices.get(start * SIZE..(start + count) * SIZE) else {
                return false;
            };
            start += count;
            let Some(target) = out.get_mut(written..written + 3 * triangles) else {
                return false;
            };
            written += 3 * triangles;
            if triangles == 0 {
                continue;
            }
            match call.primitive_type {
                primitive::TRIANGLES => {
                    for (out, index) in target.iter_mut().zip(source.chunks_exact(SIZE)) {
                        *out = corner::<SIZE>(index, delta);
                    }
                }
                primitive::TRIANGLE_STRIP => {
                    let (head, rest) = source.split_at(2 * SIZE);
                    let mut a = corner::<SIZE>(&head[..SIZE], delta);
                    let mut b = corner::<SIZE>(&head[SIZE..], delta);
                    let mut pairs = target.chunks_exact_mut(6);
                    let mut next = rest.chunks_exact(2 * SIZE);
                    for (six, cd) in (&mut pairs).zip(&mut next) {
                        let c = corner::<SIZE>(&cd[..SIZE], delta);
                        let d = corner::<SIZE>(&cd[SIZE..], delta);
                        six.copy_from_slice(&[a, b, c, c, b, d]);
                        a = c;
                        b = d;
                    }
                    let last = pairs.into_remainder();
                    if !last.is_empty() {
                        let at = rest.len() - next.remainder().len();
                        last.copy_from_slice(&[a, b, corner::<SIZE>(&rest[at..at + SIZE], delta)]);
                    }
                }
                _ => {
                    let (head, rest) = source.split_at(2 * SIZE);
                    let a = corner::<SIZE>(&head[..SIZE], delta);
                    let mut b = corner::<SIZE>(&head[SIZE..], delta);
                    for (three, index) in target.chunks_exact_mut(3).zip(rest.chunks_exact(SIZE)) {
                        let c = corner::<SIZE>(index, delta);
                        three.copy_from_slice(&[a, b, c]);
                        b = c;
                    }
                }
            }
        }
        true
    }

    /// `convert_indices` as it was until 2026-11-19 (corner by corner): the
    /// reference the per-PRIM version must match.
    fn convert_indices_corner_by_corner<const SIZE: usize>(
        indices: &[u8],
        calls: &[PrimCall],
        (lowest, highest): (u32, u32),
        first: u32,
        out: &mut [u16],
    ) -> bool {
        let index = |position: u32| -> u32 {
            let at = position as usize * SIZE;
            match SIZE {
                1 => indices[at] as u32,
                2 => u16::from_le_bytes([indices[at], indices[at + 1]]) as u32,
                _ => u32::from_le_bytes([indices[at], indices[at + 1], indices[at + 2], indices[at + 3]]),
            }
        };
        let range = highest - lowest;
        let mut written = 0;
        let mut start = 0;
        for call in calls {
            let corner_of = |offset: u32| -> Option<u16> {
                let value = index(start + offset).wrapping_sub(lowest);
                (value <= range).then_some(first.wrapping_add(value) as u16)
            };
            for t in 0..triangle_count(call.primitive_type, call.count) {
                let corners = match call.primitive_type {
                    primitive::TRIANGLES => [3 * t, 3 * t + 1, 3 * t + 2],
                    primitive::TRIANGLE_STRIP => crate::frame::strip_triangle(t),
                    _ => [0, t + 1, t + 2],
                };
                for corner in corners {
                    let Some(number) = corner_of(corner) else {
                        return false;
                    };
                    out[written] = number;
                    written += 1;
                }
            }
            start += call.count;
        }
        true
    }

    /// The per-PRIM conversion writes exactly what the corner-by-corner one
    /// did: random mixes of lists, strips and fans (counts 0..40, short
    /// ones too), every index size, and out-of-range indices refused.
    #[test]
    fn converted_indices_match_the_corner_by_corner_conversion() {
        fn check<const SIZE: usize>(seed: &mut u32) {
            let mut next = |limit: u32| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (*seed >> 8) % limit
            };
            for round in 0..400 {
                let prims = 1 + next(6);
                let mut calls = Vec::new();
                let mut values = Vec::new();
                for _ in 0..prims {
                    let primitive_type = [primitive::TRIANGLES, primitive::TRIANGLE_STRIP, primitive::TRIANGLE_FAN][next(3) as usize];
                    let count = next(40);
                    calls.push(PrimCall { primitive_type, count, vertex_address: 0, index_address: 0 });
                    let base = 100 + next(50);
                    values.extend((0..count).map(|_| base + next(if SIZE == 1 { 100 } else { 3000 })));
                }
                let (mut lowest, mut highest) = (values.iter().copied().min().unwrap_or(0), values.iter().copied().max().unwrap_or(0));
                if round % 5 == 4 && !values.is_empty() {
                    // Bounds that leave some index out: both must refuse.
                    if round % 2 == 0 { lowest += 1 } else { highest -= 1 }
                    if lowest > highest { continue; }
                }
                let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()[..SIZE].to_vec()).collect();
                let corners: u32 = calls.iter().map(|call| 3 * triangle_count(call.primitive_type, call.count)).sum();
                let first = next(1000);
                let mut wanted = vec![0u16; corners as usize];
                let mut got = vec![0u16; corners as usize];
                let ok_wanted = convert_indices_corner_by_corner::<SIZE>(&bytes, &calls, (lowest, highest), first, &mut wanted);
                let ok_got = convert_indices::<SIZE>(&bytes, &calls, (lowest, highest), first, &mut got);
                assert_eq!(ok_got, ok_wanted, "size {SIZE} round {round}");
                if ok_wanted {
                    assert_eq!(got, wanted, "size {SIZE} round {round}");
                }
            }
        }
        let mut seed = 7;
        check::<1>(&mut seed);
        check::<2>(&mut seed);
        check::<4>(&mut seed);
    }

    /// The unchecked conversion (`convert_indices_in_bounds`, bounds taken
    /// from the indices themselves) writes exactly what the checked one
    /// writes: random mixes of lists, strips and fans (counts 0..40, odd
    /// and even strips, short PRIMs without triangles), every index size,
    /// 4-byte indices above 65,535 too, `first` below and above `lowest`.
    #[test]
    fn in_bounds_conversion_matches_the_checked_one() {
        fn check<const SIZE: usize>(seed: &mut u32) {
            let mut next = |limit: u32| {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (*seed >> 8) % limit
            };
            for round in 0..600 {
                let prims = 1 + next(8);
                let mut calls = Vec::new();
                let mut values = Vec::new();
                let base = match SIZE {
                    1 => next(100),
                    2 => next(60_000),
                    _ => next(200_000),
                };
                for _ in 0..prims {
                    let primitive_type = [primitive::TRIANGLES, primitive::TRIANGLE_STRIP, primitive::TRIANGLE_FAN][next(3) as usize];
                    let count = if next(3) == 0 { next(6) } else { next(40) };
                    calls.push(PrimCall { primitive_type, count, vertex_address: 0, index_address: 0 });
                    values.extend((0..count).map(|_| base + next(if SIZE == 1 { 150 } else { 5000 })));
                }
                if values.is_empty() {
                    continue;
                }
                let (lowest, highest) = (*values.iter().min().unwrap(), *values.iter().max().unwrap());
                let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()[..SIZE].to_vec()).collect();
                let corners: u32 = calls.iter().map(|call| 3 * triangle_count(call.primitive_type, call.count)).sum();
                let first = next(70_000);
                let mut wanted = vec![0u16; corners as usize];
                let mut got = vec![0xAAAAu16; corners as usize];
                assert!(convert_indices::<SIZE>(&bytes, &calls, (lowest, highest), first, &mut wanted), "size {SIZE} round {round}");
                assert!(convert_indices_in_bounds::<SIZE>(&bytes, &calls, lowest, first, &mut got), "size {SIZE} round {round}");
                assert_eq!(got, wanted, "size {SIZE} round {round}");
                let mut sliced = vec![0x5555u16; corners as usize];
                assert!(convert_indices_in_bounds_sliced::<SIZE>(&bytes, &calls, lowest, first, &mut sliced));
                assert_eq!(got, sliced, "size {SIZE} round {round}: against the slice form");
                // Odd starts (a 2-byte index buffer after one byte): unaligned reads.
                if SIZE > 1 {
                    let mut shifted = vec![0u8; bytes.len() + 1];
                    shifted[1..].copy_from_slice(&bytes);
                    let mut odd = vec![0x3333u16; corners as usize];
                    assert!(convert_indices_in_bounds::<SIZE>(&shifted[1..], &calls, lowest, first, &mut odd));
                    assert_eq!(odd, wanted, "size {SIZE} round {round}: odd start");
                }
                // Too little room: refused, not a panic.
                if corners > 0 {
                    let mut short = vec![0u16; corners as usize - 1];
                    assert!(!convert_indices_in_bounds::<SIZE>(&bytes, &calls, lowest, first, &mut short));
                    assert!(!convert_indices_in_bounds::<SIZE>(&bytes[..bytes.len() - SIZE], &calls, lowest, first, &mut got));
                }
            }
        }
        let mut seed = 5;
        check::<1>(&mut seed);
        check::<2>(&mut seed);
        check::<4>(&mut seed);
    }

    #[test]
    fn converted_indices_draw_the_triangles_gathering_draws() {
        let ge = ge_for_3d();
        let values: [u32; 15] = [3, 4, 5, 9, 8, 7, 10, 12, 11, 13, 14, 19, 15, 16, 17];
        // Lists 3t..; strips with every second triangle's first two swapped;
        // fans from their first vertex.
        let wanted: Vec<f32> =
            [3, 4, 5, 9, 8, 7, 10, 12, 11, 11, 12, 13, 11, 13, 14, 19, 15, 16, 19, 16, 17].iter().map(|&x| x as f32).collect();
        for (index_bits, size) in [(1u32, 1u32), (2, 2), (3, 4)] {
            let format = VertexFormat((3 << 7) | (index_bits << 11));
            let layout = format.layout();
            assert_eq!(layout.size, 12);
            let inputs = crate::transform::TransformInputs::of(&ge, format);
            let mut words = Vec::new();
            for i in 0..20u32 {
                words.extend([(i as f32).to_bits(), 0, 0]);
            }
            let mut bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()[..size as usize].to_vec()).collect();
            bytes.resize(bytes.len().div_ceil(4) * 4, 0);
            words.extend(bytes.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())));
            let indices = VERTICES + 20 * 12;
            let call = |primitive_type, count, at: u32| PrimCall { primitive_type, count, vertex_address: VERTICES, index_address: indices + at * size };
            let calls = [call(primitive::TRIANGLES, 6, 0), call(primitive::TRIANGLE_STRIP, 5, 6), call(primitive::TRIANGLE_FAN, 4, 11)];
            let colors = raw_color_fields(&Prepared { gpu_transform: true, ..Prepared::EMPTY }, 0xFFFF_FFFF, inputs.lighting(), format).expect("raw");
            let mut corners_x = Vec::new();
            for convert in [true, false] {
                let mut memory = Lending { base: VERTICES, words: words.clone() };
                let mut raw = crate::raw_arena::RawArena::new(Box::leak(vec![0u8; crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice()));
                raw.put(&[0; 36], 12).unwrap(); // not at the window's start
                let mut frame = new_boxed_frame();
                let run = {
                    let (mut geometry, _) = frame.split();
                    if convert {
                        record_raw_converted(&mut geometry, &mut memory, format, &layout, &inputs, &calls, &colors, &mut raw, (3, 19), false)
                    } else {
                        record_raw_gathered(&mut geometry, &mut memory, format, &layout, &inputs, (&calls, Some((3, 19))), &colors, &mut raw)
                    }
                    .expect("recorded")
                };
                assert_eq!(run.listed, convert);
                let RawPlace::Arena(window) = run.window else { panic!("in the arena") };
                let numbers: Vec<u16> =
                    if convert { frame.indices().to_vec() } else { frame.indices().chunks_exact(3).flat_map(crate::frame::run_indices).collect() };
                let x_of = |vertex: u16| {
                    let at = window as usize + 12 * vertex as usize;
                    f32::from_le_bytes(raw.bytes()[at..at + 4].try_into().unwrap())
                };
                corners_x.push(numbers.into_iter().map(x_of).collect::<Vec<f32>>());
            }
            assert_eq!(corners_x[0], wanted, "converted, {size}-byte indices");
            assert_eq!(corners_x[1], wanted, "gathered, {size}-byte indices");
        }
    }

    /// The producer found the bounds; the copier copied the indices later.
    /// An index outside the bounds (the game rewrote the list in between)
    /// must turn the conversion down, not index past the copied span.
    #[test]
    fn an_index_outside_the_producers_bounds_turns_the_conversion_down() {
        let ge = ge_for_3d();
        let format = VertexFormat((3 << 7) | (1 << 11));
        let layout = format.layout();
        let inputs = crate::transform::TransformInputs::of(&ge, format);
        let mut words = Vec::new();
        for i in 0..8u32 {
            words.extend([(i as f32).to_bits(), 0, 0]);
        }
        words.push(u32::from_le_bytes([2, 3, 7, 0])); // 7: past the bounds below
        let calls = [PrimCall { primitive_type: primitive::TRIANGLES, count: 3, vertex_address: VERTICES, index_address: VERTICES + 8 * 12 }];
        let colors = raw_color_fields(&Prepared { gpu_transform: true, ..Prepared::EMPTY }, 0xFFFF_FFFF, inputs.lighting(), format).expect("raw");
        let mut raw = crate::raw_arena::RawArena::new(Box::leak(vec![0u8; crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice()));
        let mut frame = new_boxed_frame();
        let (mut geometry, _) = frame.split();
        let mut memory = Lending { base: VERTICES, words: words.clone() };
        assert!(record_raw_converted(&mut geometry, &mut memory, format, &layout, &inputs, &calls, &colors, &mut raw, (2, 5), false).is_none());
        let mut memory = Lending { base: VERTICES, words };
        assert!(record_raw_gathered(&mut geometry, &mut memory, format, &layout, &inputs, (&calls, Some((2, 5))), &colors, &mut raw).is_none());
    }

    /// Phantasy Star Portable's character creator (2026-12-21): its gray
    /// bars are untextured 3D quads at the very depth of the raw background
    /// layers under them, drawn with ">=". On the CPU route their depth came
    /// out a float step below the raw layers' and the right halves failed the
    /// test. An untextured 3D draw must go raw (colour rules without the
    /// texture's replace), yet never take the GPU-transform runs: the
    /// display draws those model-space vertices textured only.
    #[test]
    fn untextured_3d_draws_go_raw_but_never_take_the_gpu_transform_runs() {
        let mut ge = ge_for_3d();
        let format = ge.vertex_format();
        let inputs = crate::transform::TransformInputs::of(&ge, format);
        let mut frame = new_boxed_frame();
        let (_, mut catalog) = frame.split();
        let mut states = DrawStateCache::new();
        states.gpu_transform = true;
        // The bars' depth test: ">=", depth written.
        ge.set_register(cmd(op::DEPTH_TEST_ENABLE, 1));
        ge.set_register(cmd(op::DEPTH_TEST, 7));
        let bar = prepare(&mut catalog, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut states, &ge).expect("a state");
        assert_eq!(bar.draw.flags & draw_flags::TEXTURED, 0, "the test's draw is untextured");
        assert!(!bar.gpu_transform, "untextured draws must not take the GPU-transform runs");
        assert!(may_go_raw(&bar, None, format), "untextured 3D draws stay on the CPU route");
        let colors = raw_color_fields(&bar, 0xFF63_6363, inputs.lighting(), format).expect("raw");
        assert_eq!(colors.rules[2], crate::raw_vertex::replace::NONE);
        assert_eq!(colors.material, [99.0, 99.0, 99.0, 255.0]);
        // Without the switch (`RAW_UNTEXTURED`): the CPU route, for its own reason.
        let off = Prepared { raw_colored: false, ..bar };
        assert!(!may_go_raw(&off, None, format));
        assert_eq!(fallback_reason(&off, Some(&inputs), format, primitive::TRIANGLES, None, None), fallback::UNTEXTURED);
    }

    /// Untextured 3D draws go raw where the CPU route draws them otherwise
    /// than the GE: their depth counts, they are fogged (God of War's shadow
    /// blobs, without a depth test) or their alpha test can fail. The others
    /// stay on the CPU route: Need for Speed's glow fade (depth "always",
    /// nothing written, alpha ">= 0"), Kenka Bancho's speech bubbles (no depth
    /// test). A clear ("always", written) puts its depth under later draws.
    #[test]
    fn untextured_draws_go_raw_only_where_the_cpu_route_draws_them_otherwise() {
        let depth = |test, function, no_write| [(op::DEPTH_TEST_ENABLE, test), (op::DEPTH_TEST, function), (op::DEPTH_WRITE_DISABLE, no_write)];
        let alpha = |function: u32, reference: u32, mask: u32| [(op::ALPHA_TEST_ENABLE, 1), (op::ALPHA_TEST, function | reference << 8 | mask << 16)];
        let raw = |registers: &[(u8, u32)]| {
            let mut ge = ge_for_3d();
            registers.iter().for_each(|&(opcode, value)| ge.set_register(cmd(opcode, value)));
            let mut frame = new_boxed_frame();
            let (_, mut catalog) = frame.split();
            let mut states = DrawStateCache::new();
            states.gpu_transform = true;
            let draw = prepare(&mut catalog, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut states, &ge).expect("a state");
            assert_eq!(draw.draw.flags & draw_flags::TEXTURED, 0);
            may_go_raw(&draw, None, ge.vertex_format())
        };
        // Its depth decides nothing and goes nowhere (without a test none is written).
        assert!(!raw(&depth(0, 7, 0)) && !raw(&depth(0, 1, 1)) && !raw(&depth(1, 1, 1)));
        // Written, or tested.
        assert!(raw(&depth(1, 1, 0)) && raw(&depth(1, 0, 1)) && raw(&depth(1, 7, 1)) && raw(&depth(1, 5, 1)) && raw(&depth(1, 2, 0)));
        // An alpha test that can fail, and those that can't.
        assert!(raw(&alpha(6, 0, 0xFF)) && raw(&alpha(0, 0, 0xFF)) && raw(&alpha(7, 1, 0xFF)));
        assert!(!raw(&alpha(1, 9, 0xFF)) && !raw(&alpha(7, 0, 0xFF)) && !raw(&alpha(7, 0x0F, 0xF0)));
        // Fog.
        assert!(raw(&[(op::FOG_ENABLE, 1)]));
    }

    /// MTX's puddle squares (a savestate, 2026-11-10): the water is
    /// drawn with blend factor FIX A over raw ground, with an equal-depth
    /// GEQUAL. FIX A kept the water off the raw path, the two paths' depths
    /// differed by a few ulps, and the GPU flipped the test per 32x32 tile.
    /// A FIX A draw must go raw, its scale in the colour rules.
    #[test]
    fn fix_a_draws_go_raw_like_the_ground_they_cover() {
        let ge = ge_for_3d();
        let format = VertexFormat(3 << 7);
        let inputs = crate::transform::TransformInputs::of(&ge, format);
        let water = Prepared { gpu_transform: true, blending: true, source_scale: Some(0x00C8_C8C8), ..Prepared::EMPTY };
        assert!(may_go_raw(&water, None, format), "FIX A no longer keeps a draw off the raw path");
        let colors = raw_color_fields(&water, 0xFFFF_FFFF, inputs.lighting(), format).expect("FIX A goes raw");
        assert_eq!(colors.scale, [200.0, 200.0, 200.0, 1.0]);
        assert_eq!(colors.color(Some(0x80FF_FFFF)), crate::blend::scale_color(0x80FF_FFFF, 0x00C8_C8C8));
        let ground = Prepared { source_scale: None, ..water };
        assert_eq!(raw_color_fields(&ground, 0xFFFF_FFFF, inputs.lighting(), format).expect("raw").scale, [0.0; 4]);
    }

    /// Need for Speed Underground Rivals' cars: the environment map is added
    /// over the paint with an equal-depth GEQUAL, texgen from the normal.
    /// Transformed on the CPU, a corner could snap to the next step of the
    /// GPU's sub-pixel grid than the paint's, which tilts its triangle's
    /// depth by its slope over that step (up to hundreds of times the depth
    /// bias, in a model of the grid with 1/16 pixel): the
    /// whole triangle failed the test for a frame, a dark wedge in the
    /// window. The overlay must go raw as the paint does, at the same
    /// position bit for bit, with the texgen's own texture coordinates.
    #[test]
    fn texgen_from_the_normal_goes_raw_like_the_paint_it_covers() {
        let mut ge = ge_for_3d();
        // 16-bit positions and normals, 16-bit texture coordinates, no colour
        // (NFS UR's car format).
        let format = VertexFormat(0x142);
        ge.set_register(cmd(op::VERTEX_TYPE, format.0));
        ge.set_register(cmd(op::TEXTURE_MAP_MODE, 1 | 2 << 8));
        ge.set_register(cmd(op::TEXGEN_MATRIX_NUMBER, 0));
        // One of the game's matrices (race-start.bin): both coordinates from x and y.
        for value in [-0.0849f32, -0.0043, 0.0, -0.4923, 0.0205, 0.0, 0.0195, 0.4996, 0.0, 0.5, -0.15, 1.0] {
            ge.set_register(cmd(op::TEXGEN_MATRIX_DATA, value.to_bits() >> 8));
        }
        let inputs = crate::transform::TransformInputs::of(&ge, format);
        let texgen = Texgen::of(&ge, format).expect("texgen");
        let paint = Prepared { gpu_transform: true, ..Prepared::EMPTY };
        let overlay = Prepared { texgen: Some(texgen), blending: true, ..paint };
        assert!(may_go_raw(&overlay, None, format), "the overlay stays on the CPU route");
        let colors = |prepared: &Prepared| raw_color_fields(prepared, 0xFF40_8020, inputs.lighting(), format).expect("raw");
        let (under, over) = (colors(&paint), colors(&overlay));

        let layout = format.layout();
        let stride = layout.size as usize;
        let mut seed = 12345u32;
        let bytes: Vec<u8> = (0..300 * stride)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 16) as u8
            })
            .collect();
        let mut frame = new_boxed_frame();
        let (transform, camera) = {
            let (mut geometry, _) = frame.split();
            let tables = geometry.raw_tables().expect("tables");
            let number = crate::raw_blocks::raw_transform(tables, &inputs, None).expect("transform");
            assert_eq!(number, 1);
            (frame.raw_transforms[0], frame.raw_cameras[0])
        };
        let corners = |colors| -> Vec<FrameVertex> {
            crate::raw_vertex::RawCorners::new(&frame, 0, format.0, (transform, camera), colors, &[], 0..300u16, false).over(&bytes).collect()
        };
        let (under, over) = (corners(under), corners(over));
        assert_eq!((under.len(), over.len()), (300, 300));
        for (k, (a, b)) in under.iter().zip(&over).enumerate() {
            assert_eq!([a.x, a.y, a.z, a.w].map(f32::to_bits), [b.x, b.y, b.z, b.w].map(f32::to_bits), "vertex {k}");
            let fields = crate::raw_vertex::decode_raw(&bytes, k * stride, format, &layout).unwrap();
            let raw = crate::vertex::Raw3d { position: fields.position, texcoord: fields.texcoord, color: None, weights: fields.weights };
            let (u, v) = texgen.uv(&raw, Some(fields.normal));
            assert!((b.u - u).abs() < 1.0e-6 && (b.v - v).abs() < 1.0e-6, "vertex {k}: {} {} for {u} {v}", b.u, b.v);
        }
    }

    /// Phantasy Star Portable's mission (2026-12-21): the glowing belt of a
    /// character is the clothes' triangles once more, ">=" at the same depth,
    /// lit like them but with the texture function "replace" and the texture's
    /// alpha. The clothes go raw; lit on the CPU the belt came at depths a
    /// step off and had holes. It must go raw, as an unlit white draw.
    #[test]
    fn lit_draws_whose_texture_replaces_the_colour_go_raw_unlit() {
        let format = VertexFormat(0x322); // Phantasy Star Portable's, with one weight
        let mut ge = ge_for_3d();
        ge.set_register(cmd(op::VERTEX_TYPE, format.0));
        ge.set_register(cmd(op::LIGHTING_ENABLE, 1));
        ge.set_register(cmd(op::LIGHT_ENABLE_0, 1));
        let inputs = crate::transform::TransformInputs::of(&ge, format);
        assert!(inputs.lighting().is_some());
        let clothes = Prepared { gpu_transform: true, blending: true, ..Prepared::EMPTY };
        let mut belt = Prepared { function: TEXTURE_FUNCTION_REPLACE, uses_texture_alpha: true, lighting_unused: true, ..clothes };
        belt.draw.flags |= draw_flags::TEXTURED;
        assert_eq!(raw_color_fields(&clothes, 0xFFFF_FFFF, inputs.lighting(), format).expect("raw").rules[0], crate::raw_vertex::lighting::LIGHTS);
        let colors = raw_color_fields(&belt, 0xFF40_8020, inputs.lighting(), format).expect("the belt stays on the CPU route");
        assert_eq!((colors.rules[0], colors.rules[2]), (crate::raw_vertex::lighting::NONE, crate::raw_vertex::replace::ALL));
        assert_eq!(colors.color(None), 0xFFFF_FFFF);
        // As before (`LIT_REPLACE_RAW` off): the CPU route, for its lights.
        let off = Prepared { lighting_unused: false, ..belt };
        assert!(raw_color_fields(&off, 0xFF40_8020, inputs.lighting(), format).is_none());
        assert_eq!(fallback_reason(&off, Some(&inputs), format, primitive::TRIANGLES, None, None), fallback::LIGHTS);
    }

    /// `Prepared::lighting_unused` as `prepare` finds it.
    #[test]
    fn lighting_is_unused_only_where_the_texture_replaces_the_alpha_too() {
        let unused = |texture_function: u32, light_mode: u32| {
            let mut ge = ge_for_3d();
            ge.set_register(cmd(op::VERTEX_TYPE, 0x122));
            ge.set_register(cmd(op::TEXTURE_MAP_ENABLE, 1));
            ge.set_register(cmd(op::LIGHTING_ENABLE, 1));
            ge.set_register(cmd(op::LIGHT_ENABLE_0, 1));
            ge.set_register(cmd(op::LIGHT_TYPE_0, 1)); // directional, diffuse and specular
            ge.set_register(cmd(op::LIGHT_MODE, light_mode));
            ge.set_register(cmd(op::TEXTURE_FUNCTION, texture_function));
            let mut frame = new_boxed_frame();
            let (_, mut catalog) = frame.split();
            let mut states = DrawStateCache::new();
            states.gpu_transform = true;
            let prepared = prepare(&mut catalog, &mut FrameStats::new(), &mut LoadedPalette::new(), &mut states, &ge).expect("a state");
            assert_ne!(prepared.draw.flags & draw_flags::TEXTURED, 0, "the test's draw is textured");
            prepared.lighting_unused
        };
        assert!(unused(TEXTURE_FUNCTION_REPLACE | 1 << 8, 0));
        assert!(!unused(TEXTURE_FUNCTION_REPLACE, 0), "the lit alpha counts");
        assert!(!unused(TEXTURE_FUNCTION_MODULATE | 1 << 8, 0));
        assert!(!unused(TEXTURE_FUNCTION_REPLACE | 1 << 8, 1), "the specular colour is added after the texture");
    }
}
