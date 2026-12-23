//! The display thread's texture cache: the decoded GPU texture for each
//! texture a frame uses, and when a texture has to be decoded again.
//!
//! A PSP texture is pixel data in PSP memory plus a description
//! ([`TextureDescriptor`]); the game can change the pixels at any time
//! without telling anyone. Decoding every texture every frame is far too
//! slow, so decoded textures are kept, keyed by their description, and their
//! data is re-checked now and then:
//!
//! - New textures are decoded at once (unless this frame's texture work is
//!   past its deadline, or their VRAM copy hasn't arrived: then the frame
//!   waits, see [`Lookup::Waiting`]).
//! - A cached texture is re-checked (copied out of PSP memory and hashed) at
//!   most every [`VERIFY_INTERVAL`] frames, and at most
//!   [`VERIFY_BYTES_PER_FRAME`] bytes are re-checked per frame. A changed
//!   texture therefore shows up a few frames late.
//! - Textures that changed at their last re-check are re-checked at every
//!   use; ones that changed at several re-checks in a row are *volatile* and
//!   decoded again without hashing first (see `look_up`).
//! - Big textures are compared by a sample of their data at every use
//!   ([`staging::sample_hash`]); big direct-colour ones are also re-checked
//!   by a worker thread ([`refresh`]); all others (in RAM) by a few words the capture sampled
//!   while the GE drew the frame (`Frame::texture_samples`), compared with
//!   the same words of the data they were decoded from
//!   ([`staging::quick_hash`]): a mismatch re-checks them at once.
//!
//! The pieces:
//! - [`gpu`]: GPU texture handles, formats and sizes.
//! - `memory`: the memory budget, retired textures, evicting old ones.
//! - [`arena`]: the texture arena most textures' memory comes from.
//! - [`staging`]: copying texture data out of PSP memory and hashing it.
//! - [`refresh`]: re-checking big textures on a worker thread.
//!
//! Everything that touches the Vita (GPU textures, PSP memory, the clock,
//! the worker thread, the log) goes through [`Host`], so all of this runs
//! in PC tests (`tests.rs` replays bugs that were fixed before).

pub mod arena;
pub mod gpu;
mod memory;
pub mod refresh;
pub mod staging;
#[cfg(test)]
mod tests;

use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{Frame, TextureDescriptor, MAX_TEXTURES};
use crate::opaque_source::{opaque_table_entries, palette_texture_opaque, texels_use_only_opaque_entries, USED_ENTRIES};
use crate::shown_texels;
use crate::texture::{self, format, DecodeError, OpaqueBox};
use crate::texture_copies::TextureCopy;
use crate::vram_requests::{VRAM_SIZE, VRAM_START};

use gpu::{can_unswizzle_on_gpu, GpuFormat, GpuTexture, TextureShape};
use arena::PageArena;
use memory::Retired;
use refresh::{PendingRefresh, RefreshJob, RefreshResult};
pub use staging::drawn_sample;
use staging::{quick_hash, sample_hash, small_vram_sample, stage, staged_quick_hash, staged_small_sample, staged_top_hash, top_hash, FrameHash, StagedLayout};

/// The frame being looked up and the texture's index in it, if all its
/// draws are known (`TextureCache::look_up_one`'s `complete`).
type Readers<'a> = Option<(&'a Frame, usize)>;

pub use memory::{ARENA_IDLE_FRAMES, ARENA_SLACK, BUDGET_BYTES, KEEP_TURNS, MEMORY_MINIMUM, MEMORY_RESERVE, RETIRE_FRAMES, SPARE_FRAMES};

/// Debug switch `latework` (1, the default): texture work that begins past
/// `TEXTURE_DEADLINE_US` gets that time from its own start; 0: new textures
/// then wait for the next frame, as before 2026-12-12.
pub static LATE_WORK: AtomicBool = AtomicBool::new(true);

/// Debug switch `owncopy` (1, the default): a VRAM texture waits for the
/// plugin's copy of its own blocks; 0: for the newest request of all, as
/// before 2026-12-12.
pub static OWN_VRAM_COPY: AtomicBool = AtomicBool::new(true);

/// Final Fantasy's world map uses ~160 textures per frame (32x32 windows
/// into its tile set); with 128 entries every frame decoded them all again.
pub const CACHE_SIZE: usize = 512;
/// A cached texture is re-checked at most this often (frames).
pub const VERIFY_INTERVAL: u32 = 8;
/// Changed at this many re-checks in a row: volatile.
pub const VOLATILE_CHANGES: u8 = 2;
/// Volatile textures are hashed only every this many decodes.
pub const HASH_VOLATILE_EVERY: u32 = 4;
/// Buckets of the lookup hint table (see `find`): a power of two, several
/// times `CACHE_SIZE`, so that few textures share a bucket.
const HINT_BUCKETS: usize = 4096;
/// Whether cached textures are compared with the frame's capture-time
/// samples (`Frame::texture_samples`; on by default).
pub static QUICK_CHECKS: AtomicBool = AtomicBool::new(true);
/// Whether textures taller than the screen get a second capture sample
/// over their first `texture::TOP_SAMPLE_ROWS` rows, which the display
/// compares where the frame's draws read only those rows (`moved_on`; on
/// by default; off: the whole texture's sample decides, as before).
pub static TOP_SAMPLES: AtomicBool = AtomicBool::new(true);
/// Whether a tall texture that changed is decoded again only down to
/// `texture::TOP_SAMPLE_ROWS` rows where the complete frame's draws read
/// none below (`TextureCache::decodes_top_rows`; on by default; off: always
/// whole, as before). Kenka Bancho's intro movie: 272 of 512 rows of a
/// 1 MiB texture, every game frame.
pub static TOP_ROW_DECODES: AtomicBool = AtomicBool::new(true);
/// Whether `reads_only_top_rows` also proves triangles (raw ones too) by
/// their pixel centres inside the scissor (`largest_sampled_v_of_triangles`)
/// and takes draws with V repeating (`WrapTap`); on by default; off: only
/// draws with their vertices on the CPU and V clamped, triangles bounded by
/// their corners, as before. Need for Speed Underground Rivals' intro movie.
pub static TRIANGLE_ROWS: AtomicBool = AtomicBool::new(true);
/// Whether textures whose decode would copy their staged bytes as they are
/// (`gpu::stages_as_texels`: linear 8888 and 16-bit texels in whole rows)
/// are staged straight into the GPU texture's memory, with no staging
/// buffer and no decode pass (on by default; off: staged, then decoded, as
/// before). Kenka Bancho's intro movie: 532 KiB a game frame.
pub static STAGE_INTO_TEXTURES: AtomicBool = AtomicBool::new(true);
/// Whether big palette textures are compared by `sample_hash` at every use
/// like big direct-colour ones (on by default; off: only the capture's
/// samples and the regular re-checks, as before 2026-11-28).
pub static SAMPLE_PALETTE_TEXTURES: AtomicBool = AtomicBool::new(true);
/// Re-check budget per frame.
pub const VERIFY_BYTES_PER_FRAME: u32 = 128 * 1024;
/// Wide textures (`FrameStart::wide`) take 8 bytes a texel (a palette
/// texture 1): only textures up to this many texels are widened ... None:
/// the GE_GATHER programs filter a decoded texture as it is at the speed of
/// a wide one (God of War, one frozen frame: 137.2 ms GPU without wide ones,
/// 138.7 with those up to 8192 texels, the same pixels; ~950 KiB of textures
/// less), and the GE_WIDE programs have no centre texels, so they draw
/// copies of our targets only (vita draw.rs, wide_targets.rs). Before the
/// gather 8192 was the best limit; 128x128 wide textures thrash the texture
/// cache (8x a palette texture's bytes).
pub const WIDE_MAX_TEXELS: u32 = 0;
/// The limit in use (debug "widemax"; `WIDE_MAX_TEXELS` by default).
pub static WIDE_MAX: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(WIDE_MAX_TEXELS);
/// ... and only while the texture arena keeps this much free for the
/// others; else a texture stays as it was (the same pixels either way,
/// only slower to draw). God of War's title as wide everywhere took 7.4 MiB
/// of textures (1.1 as palette textures), more than the 6 MiB arena, and
/// pushed the rest into main memory (free memory touched 0); its pixels sit
/// on few small textures (title: 1 MiB of wide textures carries 87 % of
/// them).
pub const WIDE_ARENA_RESERVE: u32 = 1536 * 1024;
/// Textures kept as before for lack of room are widened once there is, at
/// most this many per frame (each a decode on the display thread).
pub const WIDE_UPGRADES_PER_FRAME: u32 = 2;
/// Textures this big (and direct colour) are sampled at every use and
/// re-checked by the worker; smaller ones take < 1 ms on the display thread.
pub const BACKGROUND_MIN_BYTES: u32 = 64 * 1024;

/// Big VRAM textures the game rewrote after the GE drew the frame keep the
/// pixels it drew (`TextureCache::moved_on_from`; debug `keepdrawn`, default
/// on). Off: decoded from the new ones, as before 2026-12-19.
pub static KEEP_DRAWN: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);
/// The same for VRAM textures under `BACKGROUND_MIN_BYTES` (debug
/// `keepdrawnsmall`; needs `KEEP_DRAWN` too). Off (default): the capture
/// takes no sample of them. No game was seen to need it (Final Fantasy's menu
/// crystals were their palettes, `early_palettes::STILL_EARLY`), and Need for
/// Speed's race has up to 90 a frame: 0.6-1.1 ms of the capture.
pub static KEEP_DRAWN_SMALL: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Small VRAM textures not used for a while are re-checked at their first use
/// whatever the frame's budget and deadline (debug `recheckreturned`, default
/// on). Off: when the budget had room, as before 2026-12-20. Final Fantasy
/// loads its two fog layers again as the menu closes, now and then each where
/// the other was: a 128 KiB tile set used the budget up first, and the field
/// came back for a frame with the old layers in the new ones' palettes.
pub static RECHECK_RETURNED: AtomicBool = AtomicBool::new(true);
/// Small RAM textures the frame before didn't draw are re-checked at their
/// next use whatever the interval and the deadline, up to
/// `RETURNED_BYTES_PER_FRAME` (debug `recheckram`, default on). Off: only when
/// the capture's samples differ or `VERIFY_INTERVAL` is over, as before
/// 2026-12-22. Phantasy Star Portable's character creator builds the character
/// into three places in turn at each step of an option; its faces differ in no
/// word the samples read, so the first place, drawn again two frames later,
/// kept the old face for up to 0.4 s, in the new one's palette.
pub static RECHECK_RETURNED_RAM: AtomicBool = AtomicBool::new(true);
/// Bytes of RAM textures coming back re-checked per frame, beside
/// `VERIFY_BYTES_PER_FRAME`: a 3D scene's textures come and go all the time.
/// The creator's character has under 48 KiB.
pub const RETURNED_BYTES_PER_FRAME: u32 = 64 * 1024;
/// Texture work per frame: once this long has passed since the display loop
/// started, new textures wait for the next frame and re-checks are skipped.
/// Final Fantasy's battle start brings ~25 new textures at once (a 50 ms
/// frame); instead our last picture is shown for a frame while they are
/// decoded. A deadline rather than a fixed 8 ms of texture work: frames
/// usually arrive as the loop starts, and drawing them takes 1-3 ms more,
/// so 12 ms still makes the refresh at 16.7 ms. With 8 ms the battle's
/// appearance fell back to the original picture for one frame (3 textures
/// left).
///
/// Where the texture work itself begins past the deadline (a loop that
/// waited for the GPU), the refresh is missed already: the time then counts
/// from where the work began (`LATE_WORK`). New textures left for later there
/// only brought Sony's picture in for a frame or two, at nearly every new
/// texture of NFS's race (GPU-bound: ~90 ms a frame).
pub const TEXTURE_DEADLINE_US: u32 = 12_000;
/// At most this many frames in a row wait for textures past the deadline,
/// so a game that always needs more never falls back for good.
pub const MAX_DEFERRED_FRAMES: u32 = 3;
const FRAME_HASHES: usize = 64;
/// `FrameStart::trace_address` for tracing all VRAM textures ("tracetex 1").
pub const TRACE_VRAM: u32 = 1;
/// Textures that failed to decode are remembered so we don't retry (and
/// log) them every frame; retried when their pixel data changes.
const FAILED_TEXTURES: usize = 32;
/// A texture that failed for lack of memory (or room in the cache) is tried
/// again after this many frames (with the same data; changed data at once).
/// Remembered for good, MTX's HUD stayed missing for the rest of a race
/// after memory was short once (2026-11-09: one 64x64 CLUT8 texture, 40 draws).
const RETRY_FAILED_FRAMES: u32 = 30;

/// Everything the cache needs from the Vita (or from a test).
///
/// The worker thread uses one too (in [`refresh::run_refresh`]): only
/// `psp_memory`, `copy`, `decode`, `captured_frame_number` and `now_us`.
pub trait Host {
    /// Bytes of the texture arena (see [`arena`]), which the host makes on
    /// the first call; 0 if there is none (then every texture gets memory
    /// of its own). Asked once.
    fn texture_arena_bytes(&mut self) -> u32;
    /// A new GPU texture of this shape, or None if it can't be made. Its
    /// memory: `shape.bytes()` at byte `arena_offset` of the texture arena,
    /// or with None a memory block of its own.
    fn create_texture(&mut self, shape: &TextureShape, arena_offset: Option<u32>) -> Option<GpuTexture>;
    fn free_texture(&mut self, texture: GpuTexture);
    /// Decodes `data` (staged as texture `as_texture`) into `texture`, which
    /// has format `format`: palette indices, 16-bit texels, or RGBA with
    /// `palette` (the texture's own palette words) and, with `smooth`,
    /// transparent texels bled (see `texture::bleed_transparent_texels`).
    /// `level`: the mip level `as_texture` is (0, or a level of a texture
    /// with levels, `TextureShape::levels`): written at its place in the
    /// texture (`texture::mip_level_offset`). At level 0 `as_texture` may
    /// be the texture's first rows only (`TOP_ROW_DECODES`: its height is
    /// `texture::TOP_SAMPLE_ROWS`): those rows are written, the others left
    /// as they are.
    fn decode(
        &mut self,
        texture: GpuTexture,
        format: GpuFormat,
        as_texture: &TextureDescriptor,
        data: &[u8],
        palette: &[u32],
        smooth: bool,
        level: u8,
    ) -> Result<(), DecodeError>;
    /// Copies `wanted`'s data as `layout` says (`staging::stage`) straight
    /// into level 0 of `texture`, whose rows are the staged rows
    /// (`gpu::stages_as_texels`). Returns the size copied, or 0 as `stage`.
    fn stage_into_texture(&mut self, texture: GpuTexture, wanted: &TextureDescriptor, layout: &StagedLayout) -> u32;
    /// The first `size` bytes of `texture`'s memory (level 0), as staged
    /// there by `stage_into_texture`.
    fn texture_bytes(&self, texture: GpuTexture, size: u32) -> &[u8];
    /// Copies `picture`, a byte a texel (`shown_texels`), to its place in the
    /// memory of `texture`, a fresh one of `shape` (`TextureShape::shown`).
    fn write_shown_texels(&mut self, texture: GpuTexture, shape: &TextureShape, picture: &[u8]);
    /// True if the GPU unswizzle can run for textures of this size now
    /// (its vertices, program and depth surface exist or could be made).
    fn gpu_unswizzle_ready(&mut self, width: u16, height: u16) -> bool;
    /// Copies the swizzled data of `wanted` into `raw` (a render-target
    /// texture of `target`'s shape) and has the GPU unswizzle it into
    /// `target`, in a scene of its own before the frame's. False if nothing
    /// could be submitted.
    fn unswizzle_on_gpu(&mut self, wanted: &TextureDescriptor, target: GpuTexture, raw: GpuTexture) -> bool;
    /// Waits until the GPU has finished everything submitted.
    fn wait_for_gpu(&mut self);
    /// Free main memory for the app, in bytes.
    fn free_memory(&self) -> u32;

    /// PSP memory at physical `address` (VRAM: the plugin's copy of it), or
    /// None if it isn't mapped. The game may write it while we read.
    fn psp_memory(&self, address: u32, size: u32) -> Option<&[u8]>;
    /// The same as words (`address` is word-aligned).
    fn psp_words(&self, address: u32, size: u32) -> Option<&[u32]>;
    /// From now on `psp_memory` and `psp_words` read what lies in `copy`
    /// there, not in PSP memory (`texture_copies`; `TextureCopy::NONE`: all
    /// from PSP memory).
    fn use_copy(&mut self, copy: TextureCopy);
    /// Copies out of PSP memory, fast (DMA for big copies on the Vita).
    fn copy(&self, target: &mut [u8], source: &[u8]);
    /// The shared VRAM copy request table.
    fn vram(&self) -> VramState;
    /// Whether the plugin's copy holds all of a VRAM texture already, even
    /// with a newer request on its way (`opaque_memo::AddedBlocks::is_copied`).
    fn vram_texture_copied(&self, texture: &TextureDescriptor) -> bool;
    /// The frame number of the last frame the capture completed.
    fn captured_frame_number(&self) -> u32;

    /// True if there is a worker thread for [`refresh`].
    fn has_refresh_worker(&self) -> bool;
    /// Hands the (idle) worker a job.
    fn start_refresh(&mut self, job: &RefreshJob);
    /// The worker's result once it is done with the job, until `end_refresh`.
    fn finished_refresh(&self) -> Option<RefreshResult>;
    /// The result has been used: the worker is idle again.
    fn end_refresh(&mut self);

    /// Microseconds since some fixed point.
    fn now_us(&self) -> u64;
    /// Appends a line to the render log.
    fn log(&mut self, text: fmt::Arguments);
}

/// The PSP plugin's VRAM copies (`psp_link::VramRequestTable`, see
/// `vram_requests`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VramState {
    /// The table we last asked for, and the one the plugin last copied.
    pub generation: u32,
    pub copied_generation: u32,
    /// VRAM blocks the plugin found changed so far.
    pub changes: u32,
}

impl VramState {
    /// True while the plugin hasn't yet copied the VRAM ranges we last asked
    /// for: VRAM textures must not be decoded (or re-checked) then, the copy
    /// area may still hold old or no data. Takes one frame flip.
    pub fn copy_pending(&self) -> bool {
        self.copied_generation != self.generation
    }
}

/// What a frame gets for one of its textures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    Ready(GpuTexture),
    /// Not for now: its VRAM copy hasn't arrived yet, or this frame's
    /// texture work is past its deadline. The frame should wait rather than
    /// be drawn with holes.
    Waiting,
    /// Can't be decoded (unsupported, out of memory, cache full).
    Unavailable,
    /// A PSP framebuffer we draw ourselves (one of `FrameStart::render_targets`):
    /// the display side uses its render target instead (render to texture,
    /// e.g. MTX Mototrax's screen effects; decoding the 1 MiB framebuffer
    /// from VRAM took ~20 ms every frame and gave the PSP's resolution).
    RenderTarget,
}

/// What `TextureCache::prefetch` did with a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prefetched {
    /// Decoded now: its frame finds it ready.
    Decoded,
    /// The cache holds it already (its frame's lookup re-checks it as due).
    Cached,
    /// Left to its frame's lookup (VRAM, a render target, another mode).
    Skipped,
    /// Couldn't be decoded (its frame's lookup will say why).
    Failed,
}

/// How many render targets `FrameStart::render_targets` can name: the
/// display side's two screen targets and six off-screen ones (8 since
/// 2026-11-22, was 4: God of War's title names six, and the two left out
/// were decoded from VRAM every frame).
pub const MAX_RENDER_TARGETS: usize = 8;

/// True if `texture` is a framebuffer the display side draws itself, or a
/// tile inside one (`offscreen::placement`: the display reads its part of
/// that target). Index formats aren't: a framebuffer read as palette
/// indices means something else than its colours.
fn is_render_target(start: &FrameStart, textures: &[TextureDescriptor], texture: &TextureDescriptor) -> bool {
    if texture.address == 0 || texture::is_palette_format(texture.format) {
        return false;
    }
    if start.render_targets.contains(&texture.address) {
        return true;
    }
    let (base, x) = crate::offscreen::placement(textures, texture.address);
    x > 0 && start.render_targets.contains(&base)
}

/// Set once per frame by the C side.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStart {
    /// The PSP frame being drawn (`Frame::frame_number`).
    pub frame_number: u32,
    /// Counts drawn frames; the ages in this module are in these.
    pub render_count: u32,
    /// Menu option "NativeRes Texture Filter": 1 = smooth.
    pub smooth: bool,
    /// Palette and 8888 textures of up to `WIDE_MAX` texels (none by
    /// default) as `GpuFormat::Wide16` (`gpu::wide_texture`), while the
    /// display side draws with the PSP-depth set (God of War).
    pub wide: bool,
    /// Log every lookup of the
    /// textures at this address. 0 = off, [`TRACE_VRAM`]: waits and decodes
    /// of all VRAM textures, and frames drawn again.
    pub trace_address: u32,
    /// When the display loop started this frame (low 32 bits of `now_us`),
    /// for [`TEXTURE_DEADLINE_US`].
    pub loop_start_us: u32,
    /// PSP framebuffers (VRAM addresses) the display side has drawn into
    /// render targets of its own, 0 = unused. Textures there are
    /// [`Lookup::RenderTarget`]. Not the framebuffer the frame draws into.
    pub render_targets: [u32; MAX_RENDER_TARGETS],
}

/// Counters of the texture cache's work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureStats {
    pub decode_us: u64,
    /// Worker time for the refreshes.
    pub refresh_us: u64,
    pub hashed_bytes: u64,
    pub decodes: u32,
    /// Textures refreshed by the worker thread.
    pub refreshes: u32,
    /// Textures that couldn't be allocated.
    pub create_failures: u32,
    /// Bytes of GPU textures now (cached + retired); not a counter.
    pub texture_bytes: u32,
    /// Cached textures retired to make room or memory (not replaced ones).
    pub evictions: u32,
    /// Bytes of the texture arena in use now; not a counter.
    pub arena_bytes: u32,
    /// `find` calls, and of them those whose hint missed (a scan of all
    /// entries).
    pub finds: u32,
    pub scans: u32,
    /// Decodes whose data no longer matched the frame's capture-time sample.
    pub moved_on: u32,
    /// Big VRAM textures kept as the frame drew them, rewritten since
    /// (`TextureCache::moved_on_from`), and watched RAM ones
    /// (`TextureCache::rewritten_since`).
    pub kept_drawn: u32,
    /// Small textures back in use re-checked (`RECHECK_RETURNED`,
    /// `RECHECK_RETURNED_RAM`).
    pub returned_checks: u32,
    /// Textures kept although their whole sample changed: the frame reads
    /// only their top rows, which hadn't (`TextureCache::moved_on`).
    pub top_rows_kept: u32,
    /// Decodes of a texture's top rows only (`TOP_ROW_DECODES`).
    pub top_row_decodes: u32,
    /// Decodes staged straight into the texture (`STAGE_INTO_TEXTURES`).
    pub staged_into_textures: u32,
    /// Re-checks done between frames (`TextureCache::check_ahead`).
    pub checked_ahead: u32,
}

/// Where this frame's texture time went, for the slow-frame log line
/// (mirrored in C as NativeResTextureTimes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameTimes {
    pub trim_us: u64,
    pub hash_us: u64,
    pub allocate_us: u64,
    pub decode_us: u64,
}

/// One cached texture.
#[derive(Clone, Copy)]
struct Entry {
    /// `palette_offset` is ignored when comparing, and index textures'
    /// whole palette (see `same_texture`).
    key: TextureDescriptor,
    /// Hash of its data when it was last hashed.
    data_hash: u32,
    /// None: a free slot.
    texture: Option<GpuTexture>,
    shape: TextureShape,
    /// Render count of the last frame that used it.
    last_used: u32,
    /// Render count when its data was last re-checked.
    verified_at: u32,
    /// Decoded for the smooth filter.
    smooth: bool,
    /// Decoded in the wide mode (`FrameStart::wide`).
    wide: bool,
    /// Re-checks in a row that found new pixels.
    changes: u8,
    /// Decodes in a row without hashing.
    unhashed: u8,
    /// Big (`is_sampled_at_every_use`): `sample_hash` of the data it was decoded from.
    /// Small and in VRAM: `staged_small_sample` of it.
    sample_hash: u32,
    /// `quick_hash` of the data it was decoded from (0 = unknown: swapped
    /// in by the worker), compared with the frame's capture-time sample
    /// (`lookup_sample`).
    quick: u32,
    /// The same for its top rows (`top_hash`; 0 = unknown or none),
    /// compared with the frame's top sample (`lookup_top_sample`).
    top_quick: u32,
    /// Rows from the top whose decoded texels all have alpha 255
    /// (`texture::opaque_rows`; with mip levels `ALL_ROWS_OPAQUE` or 0):
    /// `TextureCache::opaque_rows`.
    opaque_rows: u16,
    /// Where not all are: the box from its top left whose texels have
    /// (`texture::opaque_box`; one level only).
    opaque_box: OpaqueBox,
    /// A palette texture whose palette has transparent entries none of its
    /// texels use (core opaque_source `texels_use_only_opaque_entries`): the
    /// palette that was found with (`palette_mark`); 0: none.
    opaque_with: u32,
    /// Rows decoded, from the top: the key's height, or
    /// `texture::TOP_SAMPLE_ROWS` (`TOP_ROW_DECODES`; the rows below hold
    /// anything). Such an entry has no `quick` (its `top_quick` is checked
    /// instead) and serves only frames whose draws read none of the rows
    /// below (`TextureCache::decodes_top_rows`).
    rows: u16,
    /// Its `texture::TexelMask` in `TextureCache::masks` (`NO_MASK`: none),
    /// valid while that slot names this entry and its texture (`mask_of`).
    mask: u8,
    /// Its picture of shown texels is made and worth using (`shown_texels`).
    /// Only in the wide mode, whose palette textures have their palette in
    /// the key: the picture goes with it.
    shown: bool,
}

impl Entry {
    /// True if only its top rows are decoded (`rows`).
    fn has_top_rows_only(&self) -> bool {
        self.rows < self.key.height
    }

    /// Its sample of the pixels decoded, and the frame's capture-time
    /// sample to compare it with: the whole texture's, or the top rows'
    /// for an entry with only those (0: unknown).
    /// Not for VRAM: its sample is another one (`TextureCache::moved_on_from`).
    fn samples(&self, cache: &TextureCache) -> (u32, u32) {
        if is_in_vram(&self.key) {
            (self.quick, 0)
        } else if self.has_top_rows_only() {
            (self.top_quick, cache.lookup_top_sample)
        } else {
            (self.quick, cache.lookup_sample)
        }
    }
}

/// The palette of palette texture `texture`, for `Entry::opaque_with`: never 0.
fn palette_mark(texture: &TextureDescriptor) -> u32 {
    let hash = crate::texture::hash_words(&[texture.palette_hash, texture.clut_format, texture.palette_word_count]);
    hash.max(1)
}

/// `Entry::mask` of an entry without one.
const NO_MASK: u8 = 0xFF;
/// Texel masks kept (`TexelMask`, 512 bytes each): textures of the draws a
/// zero-alpha cull may thin out, a few a frame (God of War's light streaks).
const MASK_SLOTS: usize = 16;

/// A `TexelMask` and the entry (and its GPU texture) it was made for.
#[derive(Clone, Copy)]
struct MaskSlot {
    owner: u16,
    texture: Option<GpuTexture>,
    mask: texture::TexelMask,
}

const NO_DESCRIPTOR: TextureDescriptor = TextureDescriptor {
    address: 0,
    buffer_width: 0,
    width: 0,
    height: 0,
    format: 0,
    swizzled: 0,
    flags: 0,
    clut_format: 0,
    palette_offset: 0,
    palette_word_count: 0,
    palette_hash: 0,
};

const NO_SHAPE: TextureShape = TextureShape { width: 0, height: 0, format: GpuFormat::Rgba8888, render_target: false, levels: 1, shown: false };

const FREE_ENTRY: Entry = Entry {
    key: NO_DESCRIPTOR,
    data_hash: 0,
    texture: None,
    shape: NO_SHAPE,
    last_used: 0,
    verified_at: 0,
    smooth: false,
    wide: false,
    changes: 0,
    unhashed: 0,
    sample_hash: 0,
    quick: 0,
    top_quick: 0,
    opaque_rows: 0,
    opaque_box: OpaqueBox::NONE,
    opaque_with: 0,
    rows: 0,
    mask: NO_MASK,
    shown: false,
};

const FREE_RETIRED: Retired = Retired { texture: None, shape: NO_SHAPE, ready_at: 0 };

#[derive(Clone, Copy)]
struct FailedTexture {
    key: TextureDescriptor,
    data_hash: u32,
    /// `render_count` from which it may be tried again; `u32::MAX`: never
    /// (it can't be decoded).
    retry_at: u32,
}

pub struct TextureCache {
    entries: [Entry; CACHE_SIZE],
    retired: [Retired; CACHE_SIZE],
    /// Bytes of GPU textures, cached and retired.
    bytes: u32,
    /// Where most textures' memory comes from (see [`arena`]).
    arena: PageArena,
    /// True once the host was asked for the arena.
    arena_asked: bool,
    /// Where a texture was found last time, by a hash of what makes it the
    /// same texture (see `find`): entry slots, only hints. Two per bucket:
    /// with one, two textures of a frame sharing a bucket took each other's
    /// hint every frame and both scanned all entries (MTX: 16-47 scans per
    /// frame of ~300-400 lookups).
    hints: [[u16; 2]; HINT_BUCKETS],
    // This frame (see `FrameStart`):
    frame_number: u32,
    render_count: u32,
    smooth: bool,
    wide: bool,
    /// Widenings left this frame (`WIDE_UPGRADES_PER_FRAME`).
    wide_upgrades: u32,
    /// Arena bytes wide textures may still take this frame
    /// (`arena_reclaimable` at its start, less the wide ones made since).
    wide_room: u32,
    trace_address: u32,
    loop_start_us: u32,
    /// Where the deadline for new textures counts from (`LATE_WORK`).
    work_start_us: u32,
    /// Re-check bytes left this frame.
    verify_budget: u32,
    /// What is left of `RETURNED_BYTES_PER_FRAME` in this frame.
    returned_budget: u32,
    frame_hashes: [FrameHash; FRAME_HASHES],
    frame_hash_count: usize,
    /// The entry `check_ahead` goes on at, and the frame it is checking after.
    ahead_next: usize,
    ahead_after: u32,
    times: FrameTimes,
    /// Frames in a row that waited for textures.
    deferred_frames: u32,
    /// `VramState::changes` when we last looked.
    seen_vram_changes: u32,
    failed: [Option<FailedTexture>; FAILED_TEXTURES],
    /// The mip levels of the texture being looked up (`Frame::texture_levels`),
    /// used when its flags say it has levels.
    lookup_levels: crate::frame::TextureLevels,
    /// The frame's capture-time sample of the texture being looked up
    /// (`Frame::texture_samples`; 0 = none), set like `lookup_levels`.
    /// A big VRAM texture's is `staging::drawn_sample`.
    pub lookup_sample: u32,
    /// The frame's top sample of the texture being looked up
    /// (`Frame::texture_top_sample`; 0 = none), set like `lookup_sample`.
    pub lookup_top_sample: u32,
    /// The host reads the next lookup's texture from the frame's copy of it
    /// (`Host::use_copy`).
    lookup_copied: bool,
    /// See `moved_on`.
    moved_on: u32,
    /// Textures of the frame being looked up (one bit per index) whose
    /// whole sample says "moved on" but whose top rows are what the frame
    /// drew (`shows_same_top_rows`): left out only if one of the frame's
    /// draws reads further down (`moved_on`).
    top_rows_same: [u32; MAX_TEXTURES / 32],
    /// Textures of the frame being looked up that `look_up_one` has done
    /// already (one bit per index), so `look_up_rest` skips them.
    looked_up: [u32; MAX_TEXTURES / 32],
    /// Per texture of the last `textures_for_frame`: `opaque_rows`.
    frame_opaque_rows: [u16; MAX_TEXTURES],
    /// The same: `opaque_box`.
    frame_opaque_boxes: [OpaqueBox; MAX_TEXTURES],
    /// The `opaque_rows` of the entry the last `look_up` returned
    /// `Lookup::Ready` from (`ready`).
    last_opaque_rows: u16,
    /// Its `opaque_box`.
    last_opaque_box: OpaqueBox,
    /// Its `opaque_with`.
    last_opaque_with: u32,
    /// Texel masks of entries (`Entry::mask`).
    masks: [MaskSlot; MASK_SLOTS],
    /// Per texture of the last `textures_for_frame`: its mask's slot (`NO_MASK`: none).
    frame_masks: [u8; MAX_TEXTURES],
    /// The mask slot of the entry the last `look_up` returned (`ready`).
    last_mask: u8,
    /// Per texture of the last `textures_for_frame`: the 4 KiB page of its
    /// memory its picture of shown texels starts at (0: none).
    frame_shown: [u8; MAX_TEXTURES],
    /// That page of the entry the last `look_up` returned (`ready`).
    last_shown: u8,
    failed_next: usize,
    refresh: Option<PendingRefresh>,
    stats: TextureStats,
}

impl Default for TextureCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureCache {
    pub const fn new() -> Self {
        TextureCache {
            entries: [FREE_ENTRY; CACHE_SIZE],
            retired: [FREE_RETIRED; CACHE_SIZE],
            bytes: 0,
            arena: PageArena::new(),
            arena_asked: false,
            hints: [[0; 2]; HINT_BUCKETS],
            frame_number: 0,
            render_count: 0,
            smooth: false,
            wide: false,
            wide_upgrades: 0,
            wide_room: 0,
            trace_address: 0,
            loop_start_us: 0,
            work_start_us: 0,
            verify_budget: VERIFY_BYTES_PER_FRAME,
            returned_budget: RETURNED_BYTES_PER_FRAME,
            frame_hashes: [FrameHash { address: 0, size: 0, data_size: 0, hash: 0, quick: 0, top: 0 }; FRAME_HASHES],
            frame_hash_count: 0,
            ahead_next: 0,
            ahead_after: 0,
            times: FrameTimes { trim_us: 0, hash_us: 0, allocate_us: 0, decode_us: 0 },
            deferred_frames: 0,
            seen_vram_changes: 0,
            failed: [None; FAILED_TEXTURES],
            lookup_levels: crate::frame::TextureLevels { address: [0; 8], buffer_width: [0; 8], log2_size: [0; 8] },
            lookup_sample: 0,
            lookup_top_sample: 0,
            lookup_copied: false,
            moved_on: 0,
            top_rows_same: [0; MAX_TEXTURES / 32],
            looked_up: [0; MAX_TEXTURES / 32],
            frame_opaque_rows: [0; MAX_TEXTURES],
            frame_opaque_boxes: [OpaqueBox::NONE; MAX_TEXTURES],
            last_opaque_rows: 0,
            last_opaque_box: OpaqueBox::NONE,
            last_opaque_with: 0,
            masks: [MaskSlot { owner: 0, texture: None, mask: texture::TexelMask::EMPTY }; MASK_SLOTS],
            frame_masks: [NO_MASK; MAX_TEXTURES],
            last_mask: NO_MASK,
            frame_shown: [0; MAX_TEXTURES],
            last_shown: 0,
            failed_next: 0,
            refresh: None,
            stats: TextureStats {
                decode_us: 0,
                refresh_us: 0,
                hashed_bytes: 0,
                decodes: 0,
                refreshes: 0,
                create_failures: 0,
                texture_bytes: 0,
                evictions: 0,
                arena_bytes: 0,
                finds: 0,
                scans: 0,
                moved_on: 0,
                kept_drawn: 0,
                returned_checks: 0,
                top_rows_kept: 0,
                top_row_decodes: 0,
                staged_into_textures: 0,
                checked_ahead: 0,
            },
        }
    }

    /// Looks up (and decodes where needed) every texture of `frame` once,
    /// into `out` (indexed like `frame.textures`). Starts at a different
    /// texture each frame, so the re-check budget is shared fairly.
    /// `staging` is a buffer of `staging::STAGING_SIZE` bytes.
    pub fn textures_for_frame<H: Host>(
        &mut self,
        host: &mut H,
        staging: &mut [u8],
        frame: &Frame,
        start: FrameStart,
        out: &mut [Lookup; MAX_TEXTURES],
    ) {
        self.begin_lookups(host, start);
        self.look_up_rest(host, staging, frame, &start, out);
    }

    /// A frame's lookups begin: `begin_frame`, no texture looked up yet.
    /// Then `look_up_one` for textures wanted before the frame is complete
    /// (Stage C: draws drawn while the capture still records the frame),
    /// and `look_up_rest` for the others once it is.
    pub fn begin_lookups<H: Host>(&mut self, host: &mut H, start: FrameStart) {
        self.begin_frame(host, start);
        self.moved_on = 0;
        self.top_rows_same = [0; MAX_TEXTURES / 32];
        self.looked_up = [0; MAX_TEXTURES / 32];
    }

    /// The frame begun with `begin_lookups` is complete (published): the
    /// lookups still to come (`look_up_rest`) count the texture work deadline
    /// (`TEXTURE_DEADLINE_US`) from `loop_start_us`, the publish's loop start,
    /// as `begin_frame` counts a frame's from its loop's start. The lookups
    /// before ran in the display's wait for the publish, which may last
    /// longer than the deadline: counted from there, a new texture among
    /// the frame's last draws waited for the next frame.
    pub fn resume_lookups<H: Host>(&mut self, host: &H, loop_start_us: u32) {
        let late = (host.now_us() as u32).wrapping_sub(loop_start_us) > TEXTURE_DEADLINE_US;
        self.loop_start_us = loop_start_us;
        self.work_start_us = if late && LATE_WORK.load(Ordering::Relaxed) { host.now_us() as u32 } else { loop_start_us };
    }

    /// Every texture of `frame` that `look_up_one` didn't look up since
    /// `begin_lookups`, into `out`, starting at a different texture each
    /// frame (see `textures_for_frame`).
    pub fn look_up_rest<H: Host>(&mut self, host: &mut H, staging: &mut [u8], frame: &Frame, start: &FrameStart, out: &mut [Lookup; MAX_TEXTURES]) {
        let textures = frame.textures();
        let palette_words = &frame.palette_words[..(frame.palette_word_count as usize).min(frame.palette_words.len())];
        let count = textures.len();
        for n in 0..count {
            let index = (n + self.render_count as usize) % count;
            if self.looked_up[index / 32] & (1 << (index % 32)) != 0 {
                continue;
            }
            let samples = (frame.texture_sample(index), frame.texture_top_sample(index));
            out[index] = self.look_up_one(host, staging, palette_words, textures, &textures[index], frame.texture_levels(index), samples, frame.texture_copy(&textures[index]), index, start, Some(frame));
        }
    }

    /// Looks up texture `index` of the frame begun with `begin_lookups`:
    /// `texture` (its palette hash resolved, `Frame::resolve_palette_hashes`),
    /// with its mip levels and capture-time samples (`samples`: the whole
    /// texture's and its top rows', `Frame::texture_sample` /
    /// `texture_top_sample`) and the frame's copy of its data
    /// (`Frame::texture_copy`); `palette_words` and
    /// `textures` are the frame's (as far as recorded: those `texture` uses
    /// must be in place). Notes its opaque rows, mask and whether the game
    /// moved on from it, as `textures_for_frame` does; `look_up_rest` skips
    /// it if it was ready. `complete`: the frame, if all its draws are known
    /// (None while the capture still records it): only then may a tall
    /// texture be decoded down to its top rows (`decodes_top_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn look_up_one<H: Host>(
        &mut self,
        host: &mut H,
        staging: &mut [u8],
        palette_words: &[u32],
        textures: &[TextureDescriptor],
        texture: &TextureDescriptor,
        levels: &crate::frame::TextureLevels,
        (sample, top_sample): (u32, u32),
        copy: TextureCopy,
        index: usize,
        start: &FrameStart,
        complete: Option<&Frame>,
    ) -> Lookup {
        if index >= MAX_TEXTURES {
            return Lookup::Unavailable;
        }
        self.last_opaque_rows = 0;
        self.last_opaque_box = OpaqueBox::NONE;
        self.last_opaque_with = 0;
        self.last_mask = NO_MASK;
        self.last_shown = 0;
        let lookup = if is_render_target(start, textures, texture) {
            Lookup::RenderTarget
        } else {
            // A texture with mip levels: their table for the lookup.
            self.lookup_levels = *levels;
            self.lookup_sample = sample;
            self.lookup_top_sample = top_sample;
            self.lookup_copied = !copy.data.is_null();
            if self.lookup_copied {
                host.use_copy(copy);
            }
            let lookup = self.texture_reading(host, staging, palette_words, texture, complete.map(|frame| (frame, index)));
            if self.lookup_copied {
                host.use_copy(TextureCopy::NONE);
                self.lookup_copied = false;
            }
            if matches!(lookup, Lookup::Ready(_)) && self.shows_other_pixels(texture) {
                if self.shows_same_top_rows(texture) {
                    // Decided once the frame's draws are all known (`moved_on`).
                    self.top_rows_same[index / 32] |= 1 << (index % 32);
                } else {
                    self.moved_on += 1;
                    self.stats.moved_on += 1;
                }
            }
            self.lookup_top_sample = 0;
            lookup
        };
        let ready = matches!(lookup, Lookup::Ready(_));
        // (Drawn with another palette than the one looked at: not known.)
        if self.last_opaque_with != 0 && self.last_opaque_with == palette_mark(texture) && USED_ENTRIES.load(Ordering::Relaxed) {
            self.last_opaque_rows = texture::ALL_ROWS_OPAQUE;
        }
        self.frame_opaque_rows[index] = if ready { self.last_opaque_rows } else { 0 };
        self.frame_opaque_boxes[index] = if ready { self.last_opaque_box } else { OpaqueBox::NONE };
        self.frame_masks[index] = if ready { self.last_mask } else { NO_MASK };
        self.frame_shown[index] = if ready { self.last_shown } else { 0 };
        // Done for the frame; one that isn't ready is asked again by
        // `look_up_rest` (a VRAM copy may have come meanwhile).
        if ready {
            self.looked_up[index / 32] |= 1 << (index % 32);
        }
        lookup
    }

    /// Decodes `texture`, a texture of the frame the capture is still
    /// recording, ahead of that frame's lookups, if the cache doesn't hold
    /// it yet: its lookups then find it ready. Arguments as `look_up_one`;
    /// `start` is the coming frame's (its filter mode and render targets).
    ///
    /// The display thread calls it while it waits for that frame (Vita
    /// frame_loop/early.rs `prefetch_step`). Kenka Bancho's train brings
    /// ~32 new textures in its first frame (~20 ms of decodes), whose walk
    /// takes the capture ~37 ms with the display idle: decoded at the
    /// publish, they passed the deadline and the frame was shown two
    /// refreshes late.
    ///
    /// Only new textures in RAM, as `look_up` decodes them at a frame's
    /// lookup, minus the deadline (the display has nothing else to do). Nothing of
    /// the frame state the lookups keep changes (frame number, re-check
    /// budget, textures looked up): a cached texture is left to its frame's
    /// lookup (re-checks, mode switches), so is VRAM (its copy comes with
    /// the frame's requests), a render target and a texture in another
    /// filter mode than the cache's (or wide). The decode counts as used by
    /// the last frame begun (`render_count`): the budget doesn't evict it for
    /// another prefetch, and its frame's lookup finds it verified.
    ///
    /// Exact as the frame's own decode: the same bytes from PSP memory,
    /// read earlier; if the game rewrote them after the GE drew with them,
    /// the frame's lookup compares the capture's sample (`sample`) with the
    /// decoded data's as it does for every cached texture, and re-checks it.
    #[allow(clippy::too_many_arguments)]
    pub fn prefetch<H: Host>(
        &mut self,
        host: &mut H,
        staging: &mut [u8],
        palette_words: &[u32],
        textures: &[TextureDescriptor],
        texture: &TextureDescriptor,
        levels: &crate::frame::TextureLevels,
        sample: u32,
        start: &FrameStart,
    ) -> Prefetched {
        // (Before the first frame's lookups the arena isn't made yet.)
        if !self.arena_asked
            || start.smooth != self.smooth
            || start.wide
            || self.wide
            || is_in_vram(texture)
            || is_render_target(start, textures, texture)
        {
            return Prefetched::Skipped;
        }
        if self.find(texture).is_some() {
            return Prefetched::Cached;
        }
        // No hash kept from the last frame's lookups: the game may have
        // loaded new data at those addresses since (a train's textures
        // where the loading screen's were).
        self.frame_hash_count = 0;
        // Not past any deadline (`past_deadline`); the frame's lookups set
        // their own start again.
        self.loop_start_us = host.now_us() as u32;
        self.work_start_us = self.loop_start_us;
        self.lookup_levels = *levels;
        self.lookup_sample = sample;
        let decodes = self.stats.decodes;
        let lookup = self.look_up(host, staging, palette_words, texture, None);
        self.frame_hash_count = 0;
        self.lookup_sample = 0;
        match lookup {
            Lookup::Ready(_) if self.stats.decodes != decodes => Prefetched::Decoded,
            Lookup::Ready(_) => Prefetched::Cached,
            _ => Prefetched::Failed,
        }
    }

    /// `prefetch` for a texture known from the recorded frame's list alone
    /// (`early_frame::EarlyCursor::listed_textures`): `texture` as the
    /// capture wrote it (its palette hash still an index), `words` where the
    /// frame's palette words go. They may not be there yet, so an index
    /// texture only (or one without a palette): its pixels don't depend on
    /// them. `Entry::opaque_with` does: it names the palette by its words'
    /// hash, so both are taken from one copy of whatever the words are now,
    /// and another palette in the frame itself just doesn't match it.
    ///
    /// Big direct-colour ones are left to the frame: pictures a game makes
    /// itself, mostly made again every frame (Final Fantasy's copies of the
    /// screen at a battle's start).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn prefetch_listed<H: Host>(
        &mut self,
        host: &mut H,
        staging: &mut [u8],
        words: &[u32],
        textures: &[TextureDescriptor],
        texture: &TextureDescriptor,
        levels: &crate::frame::TextureLevels,
        start: &FrameStart,
    ) -> Prefetched {
        let uses_palette = texture::is_palette_format(texture.format);
        if (uses_palette && !self.is_index_texture(texture)) || is_big_direct_colour(texture) || is_in_vram(texture) {
            return Prefetched::Skipped;
        }
        // Most of a list, in every frame: before its palette is copied.
        if self.find(texture).is_some() {
            return Prefetched::Cached;
        }
        let mut wanted = *texture;
        let mut palette = [0u32; 256];
        let mut count = 0;
        if uses_palette {
            for (copy, word) in palette.iter_mut().zip(texture_palette(texture, words)) {
                // Safe: a plain word; the copier may write it right now.
                *copy = unsafe { core::ptr::read_volatile(word) };
                count += 1;
            }
            wanted.palette_hash = texture::hash_words(&palette[..count]);
        }
        // The copy is the texture's palette alone.
        wanted.palette_offset = 0;
        // (No sample: the frame's lookup compares the capture's.)
        self.prefetch(host, staging, &palette[..count], textures, &wanted, levels, 0, start)
    }

    /// Re-checks one of the textures the next frame's lookups would re-check
    /// (used by the last frame, `VERIFY_INTERVAL` old by then), while the
    /// display thread has nothing else to do. Unchanged: it counts as
    /// re-checked by that frame. Changed: left as it is, so that frame's
    /// lookup finds out again and decodes it. The data is read a little
    /// earlier than there; what the game writes in between, that frame's
    /// capture-time sample shows, as it does for the frames between two
    /// re-checks. Not the textures the worker re-checks, nor any that may be
    /// changing. `Some(bytes hashed)`, or None: none left for that frame.
    pub fn check_ahead<H: Host>(&mut self, host: &mut H, staging: &mut [u8]) -> Option<u32> {
        if self.ahead_after != self.render_count {
            self.ahead_after = self.render_count;
            self.ahead_next = 0;
            // Nothing hashed for the frame before counts as this re-check.
            self.frame_hash_count = 0;
        }
        let next_frame = self.render_count.wrapping_add(1);
        let due = |entry: &Entry| {
            entry.texture.is_some()
                && entry.last_used == next_frame.wrapping_sub(1)
                && next_frame.wrapping_sub(entry.verified_at) >= VERIFY_INTERVAL
                && entry.changes == 0
                && entry.unhashed == 0
                && !entry.has_top_rows_only()
        };
        while let Some(slot) = (self.ahead_next..self.entries.len()).find(|&slot| due(&self.entries[slot])) {
            self.ahead_next = slot + 1;
            let key = self.entries[slot].key;
            let vram_pending = is_in_vram(&key) && host.vram().copy_pending() && !(OWN_VRAM_COPY.load(Ordering::Relaxed) && host.vram_texture_copied(&key));
            if vram_pending || self.can_refresh_in_background(host, &key) {
                continue;
            }
            let (mut staged, mut quick, mut top) = (0, 0, 0);
            let hash = self.data_hash(host, staging, &key, &StagedLayout::of(&key), &mut staged, &mut quick, &mut top);
            let entry = &mut self.entries[slot];
            if hash == entry.data_hash {
                // As `look_up` leaves an unchanged one.
                entry.verified_at = next_frame;
                (entry.quick, entry.top_quick) = (quick, top);
                self.stats.checked_ahead += 1;
            }
            return Some(staged);
        }
        None
    }

    /// How many rows from the top of the last `textures_for_frame`'s
    /// texture `index` (ready) have only texels of alpha 255
    /// (`texture::opaque_rows`, `ALL_ROWS_OPAQUE`: all; 0 if not ready): a
    /// draw sampling only those rows sees an opaque texture.
    pub fn opaque_rows(&self, index: usize) -> u16 {
        self.frame_opaque_rows.get(index).copied().unwrap_or(0)
    }

    /// Where not all rows are opaque: the box from the texture's top left
    /// that is (`texture::opaque_box`).
    pub fn opaque_box(&self, index: usize) -> OpaqueBox {
        self.frame_opaque_boxes.get(index).copied().unwrap_or_default()
    }

    /// The `texture::TexelMask` of the last `textures_for_frame`'s texture
    /// `index` (ready, decoded on the CPU from 4-bit indices or 4444 / 5551 /
    /// 8888 texels, without mip levels), made from the bytes its texture was
    /// decoded from. None if it has none.
    pub fn texel_mask(&self, index: usize) -> Option<&texture::TexelMask> {
        let slot = *self.frame_masks.get(index)? as usize;
        self.masks.get(slot).map(|slot| &slot.mask)
    }

    /// Where in the memory of the last `textures_for_frame`'s texture `index`
    /// its picture of shown texels starts (`shown_texels`; bytes from its
    /// first texel). None if it has none that is worth using.
    pub fn shown_texels(&self, index: usize) -> Option<usize> {
        self.frame_shown.get(index).filter(|&&page| page != 0).map(|&page| page as usize * 0x1000)
    }

    /// The slot of entry `slot`'s mask, if it is still its own.
    fn mask_of(&self, slot: usize) -> u8 {
        let entry = &self.entries[slot];
        match self.masks.get(entry.mask as usize) {
            Some(mask) if mask.owner as usize == slot && mask.texture == entry.texture && entry.texture.is_some() => entry.mask,
            _ => NO_MASK,
        }
    }

    /// Keeps `mask` for entry `slot` (decoded just now) in a free mask slot,
    /// or the one whose entry was used longest ago; returns its slot.
    fn keep_mask(&mut self, slot: usize, mask: texture::TexelMask) -> u8 {
        let owned = |cache: &Self, at: usize| {
            let owner = cache.masks[at].owner as usize;
            (cache.mask_of(owner) as usize == at).then(|| cache.entries[owner].last_used)
        };
        let place = (0..MASK_SLOTS).find(|&at| owned(self, at).is_none()).unwrap_or_else(|| (0..MASK_SLOTS).min_by_key(|&at| owned(self, at)).unwrap_or(0));
        self.masks[place] = MaskSlot { owner: slot as u16, texture: self.entries[slot].texture, mask };
        place as u8
    }

    /// `Lookup::Ready` with entry `slot`'s texture, noting whether it is
    /// opaque (`opaque`).
    fn ready(&mut self, slot: usize) -> Lookup {
        self.last_mask = self.mask_of(slot);
        let entry = &self.entries[slot];
        self.last_opaque_rows = entry.opaque_rows;
        self.last_opaque_box = entry.opaque_box;
        self.last_opaque_with = entry.opaque_with;
        self.last_shown = if entry.shown { (entry.shape.shown_offset() / 0x1000) as u8 } else { 0 };
        Lookup::Ready(entry.texture.unwrap())
    }

    /// Textures of the last `textures_for_frame` whose pixels the game had
    /// rewritten before we read them (`shows_other_pixels`): the frame can't
    /// be drawn as the GE drew it, and isn't shown (nativeres_render.c).
    /// `frame` is the frame looked up, complete: a texture whose top rows
    /// are the ones it drew with (`top_rows_same`) counts only if one of
    /// its draws may read below them (`reads_only_top_rows`).
    pub fn moved_on(&mut self, frame: &Frame) -> u32 {
        for word in 0..MAX_TEXTURES / 32 {
            let mut bits = core::mem::take(&mut self.top_rows_same[word]);
            while bits != 0 {
                let index = word * 32 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if reads_only_top_rows(frame, index, self.smooth, WrapTap::Ignored) {
                    self.stats.top_rows_kept += 1;
                } else {
                    self.moved_on += 1;
                    self.stats.moved_on += 1;
                }
            }
        }
        self.moved_on
    }

    /// True if `wanted` may be decoded down to its first
    /// `texture::TOP_SAMPLE_ROWS` rows for this frame (`TOP_ROW_DECODES`):
    /// it is taller and not DXT (`texture::top_sample_words`), the capture
    /// sampled those rows (`lookup_top_sample`: what such an entry is
    /// checked by, `Entry::samples`), and every draw of the complete frame
    /// (`readers`) reads none of the rows below (`reads_only_top_rows`, also
    /// false in the smooth mode). Rows nobody samples: the same picture.
    fn decodes_top_rows(&self, wanted: &TextureDescriptor, readers: Readers<'_>) -> bool {
        TOP_ROW_DECODES.load(Ordering::Relaxed)
            && TOP_SAMPLES.load(Ordering::Relaxed)
            && self.lookup_top_sample != 0
            && texture::top_sample_words(wanted).is_some()
            && readers.is_some_and(|(frame, index)| reads_only_top_rows(frame, index, self.smooth, WrapTap::Counts))
    }

    /// After `shows_other_pixels` said yes for `wanted`: true if the
    /// frame's top sample of it (`lookup_top_sample`) is that of the
    /// pixels we have, so only rows below `texture::TOP_SAMPLE_ROWS` may
    /// differ from what the frame drew with.
    fn shows_same_top_rows(&mut self, wanted: &TextureDescriptor) -> bool {
        if self.lookup_top_sample == 0 || !TOP_SAMPLES.load(Ordering::Relaxed) {
            return false;
        }
        self.find(wanted).is_some_and(|slot| self.entries[slot].top_quick == self.lookup_top_sample)
    }

    /// True if the texture we have for `wanted` (just looked up) was decoded
    /// from other data than the capture sampled for this frame
    /// (`lookup_sample`): the game wrote new pixels after the GE drew the
    /// frame (MTX's menus load the next screen's textures while the last
    /// frame of the old one is on its way; decoded then, they showed as
    /// noise or wrong tiles; the level previews flashed another track's).
    /// Not for VRAM (no capture sample), textures whose sample we don't know
    /// (swapped in by the worker) nor volatile ones (rewritten every frame:
    /// always newer than the frame, and that's fine).
    fn shows_other_pixels(&mut self, wanted: &TextureDescriptor) -> bool {
        if self.lookup_sample == 0 || !QUICK_CHECKS.load(Ordering::Relaxed) {
            return false;
        }
        match self.find(wanted) {
            Some(slot) => {
                // (An entry with only its top rows: their sample.)
                let entry = &self.entries[slot];
                let (quick, sample) = entry.samples(self);
                quick != 0 && sample != 0 && quick != sample && entry.changes < VOLATILE_CHANGES
            }
            None => false,
        }
    }

    /// Once per frame, before its textures are looked up.
    pub fn begin_frame<H: Host>(&mut self, host: &mut H, start: FrameStart) {
        let begin_us = host.now_us();
        if start.trace_address == TRACE_VRAM && start.frame_number == self.frame_number {
            let vram = host.vram();
            host.log(format_args!(
                "trace: frame {} again (captured {}) render {} vram gen {}/{} changes {}\n",
                start.frame_number,
                host.captured_frame_number(),
                start.render_count,
                vram.copied_generation,
                vram.generation,
                vram.changes
            ));
        }
        // Game frames went by without ours (renderer off, frames the capture
        // skipped, a CPU-drawn loading screen), or the numbers started again
        // (a savestate load): PSP memory may hold anything new by now, but
        // `render_count`, which the re-checks count in, stood still. So every
        // texture is due for a re-check now, past the byte budget. MTX's
        // level-select previews came back as noise otherwise: the last
        // track's indices with the new track's palettes.
        let skipped = start.frame_number.wrapping_sub(self.frame_number);
        let after_gap = self.frame_number != 0 && skipped > VERIFY_INTERVAL;
        self.frame_number = start.frame_number;
        self.render_count = start.render_count;
        if after_gap {
            let due = start.render_count.wrapping_sub(VERIFY_INTERVAL);
            for entry in self.entries.iter_mut().filter(|entry| entry.texture.is_some()) {
                entry.verified_at = due;
            }
        }
        self.smooth = start.smooth;
        self.wide = start.wide;
        self.wide_upgrades = WIDE_UPGRADES_PER_FRAME;
        self.trace_address = start.trace_address;
        self.loop_start_us = start.loop_start_us;
        let late = (begin_us as u32).wrapping_sub(start.loop_start_us) > TEXTURE_DEADLINE_US;
        self.work_start_us = if late && LATE_WORK.load(Ordering::Relaxed) { begin_us as u32 } else { start.loop_start_us };
        self.times = FrameTimes::default();
        if !self.arena_asked {
            self.arena_asked = true;
            self.arena.set_size(host.texture_arena_bytes());
        }
        self.finish_refresh(host, start.frame_number);
        self.recheck_vram_textures_if_changed(host);
        self.trim(host);
        self.wide_room = if self.wide { self.arena_reclaimable() } else { 0 };
        self.verify_budget = if after_gap { u32::MAX } else { VERIFY_BYTES_PER_FRAME };
        self.returned_budget = RETURNED_BYTES_PER_FRAME;
        self.frame_hash_count = 0;
        self.times.trim_us = host.now_us() - begin_us;
    }

    /// After the frame: whether it waited for textures (not drawn).
    pub fn end_frame(&mut self, waited: bool) {
        self.deferred_frames = if waited { self.deferred_frames + 1 } else { 0 };
    }

    /// The counters since the last call; resets them.
    pub fn take_stats(&mut self) -> TextureStats {
        let stats = TextureStats { texture_bytes: self.bytes, arena_bytes: self.arena.used_bytes(), ..self.stats };
        self.stats = TextureStats::default();
        stats
    }

    pub fn frame_times(&self) -> FrameTimes {
        self.times
    }

    /// Bytes of GPU textures, cached and retired.
    pub fn bytes(&self) -> u32 {
        self.bytes
    }

    /// Takes `bytes` (whole pages) of the texture arena for the host for
    /// good (the host's own GPU surfaces: wide copies of render targets,
    /// vita wide_targets.rs): their byte offset there; None before the
    /// arena exists (the first frame makes it) or without a free run of
    /// pages that long (the host may ask again later). The pages are never
    /// given back: the arena only shrinks for textures.
    pub fn reserve_arena(&mut self, bytes: u32) -> Option<u32> {
        if !self.arena.exists() {
            return None;
        }
        self.arena.allocate(bytes)
    }

    /// The GPU texture for frame texture `wanted` (`palette_words`: the
    /// frame's), decoding it if needed.
    pub fn texture_for<H: Host>(
        &mut self,
        host: &mut H,
        staging: &mut [u8],
        palette_words: &[u32],
        wanted: &TextureDescriptor,
    ) -> Lookup {
        self.texture_reading(host, staging, palette_words, wanted, None)
    }

    /// `texture_for`, `readers` the complete frame and `wanted`'s index in
    /// it, if known (`Readers`).
    fn texture_reading<H: Host>(
        &mut self,
        host: &mut H,
        staging: &mut [u8],
        palette_words: &[u32],
        wanted: &TextureDescriptor,
        readers: Readers<'_>,
    ) -> Lookup {
        // Data running past VRAM's end: read through a copy of it as the GE
        // reads it, the part past the end from VRAM's start (`vram_wrap`),
        // made at the top of the staging buffer.
        if let Some((copy, rest)) = wrapped_vram_copy(host, wanted, staging) {
            host.use_copy(copy);
            let lookup = self.texture_reading_as_is(host, rest, palette_words, wanted, readers);
            host.use_copy(TextureCopy::NONE);
            return lookup;
        }
        self.texture_reading_as_is(host, staging, palette_words, wanted, readers)
    }

    /// `texture_reading` with PSP memory as the host reads it.
    fn texture_reading_as_is<H: Host>(
        &mut self,
        host: &mut H,
        staging: &mut [u8],
        palette_words: &[u32],
        wanted: &TextureDescriptor,
        readers: Readers<'_>,
    ) -> Lookup {
        let traced = match self.trace_address {
            0 => false,
            TRACE_VRAM => false, // traced inside look_up, see trace_vram
            address => wanted.address & 0x0FFF_FFFF == address & 0x0FFF_FFFF,
        };
        if !traced {
            return self.look_up(host, staging, palette_words, wanted, readers);
        }
        let cached = self.find(wanted).is_some();
        let decodes = self.stats.decodes;
        let lookup = self.look_up(host, staging, palette_words, wanted, readers);
        let (data_hash, verified_at) = match self.find(wanted) {
            Some(slot) => (self.entries[slot].data_hash, self.entries[slot].verified_at),
            None => (0, 0),
        };
        let vram = host.vram();
        if self.trace_address == TRACE_VRAM && lookup != Lookup::Waiting && self.stats.decodes == decodes {
            return lookup; // only waits and decodes
        }
        host.log(format_args!(
            "trace {:08x} {}x{} fmt {} frame {} (captured {}) render {}: {}{}{}{} data {:08x} verified {} vram gen {}/{} changes {}\n",
            wanted.address,
            wanted.width,
            wanted.height,
            wanted.format,
            self.frame_number,
            host.captured_frame_number(),
            self.render_count,
            if cached { "cached" } else { "new" },
            if self.stats.decodes != decodes { " decoded" } else { "" },
            if matches!(lookup, Lookup::Ready(_)) { "" } else { " NULL" },
            if lookup == Lookup::Waiting { " waiting" } else { "" },
            data_hash,
            verified_at,
            vram.copied_generation,
            vram.generation,
            vram.changes
        ));
        lookup
    }

    /// 4- and 8-bit palette textures are kept as raw indices
    /// (`GpuFormat::Palette8`); their colours come from a palette table
    /// chosen per draw, so the palette is no part of what makes them the
    /// same. Otherwise Final Fantasy's world map, which animates its water
    /// by switching palettes, decoded ~180 tiles again every 8 frames.
    /// Not with the smooth filter or as `Wide16` (decoded with their palette).
    fn is_index_texture(&self, texture: &TextureDescriptor) -> bool {
        !self.smooth && texture::is_vita_palette_format(texture.format) && !(self.wide && gpu::wide_texture(texture))
    }

    /// True if `wanted` may be widened now (`WIDE_MAX`,
    /// `WIDE_ARENA_RESERVE`; never without an arena).
    fn wide_fits(&self, wanted: &TextureDescriptor) -> bool {
        let texels = wanted.width as u32 * wanted.height as u32;
        let bytes = TextureShape::new(wanted, GpuFormat::Wide16, false).bytes();
        texels <= WIDE_MAX.load(Ordering::Relaxed) && self.arena.exists() && self.wide_room >= bytes + WIDE_ARENA_RESERVE
    }

    fn same_texture(&self, a: &TextureDescriptor, b: &TextureDescriptor) -> bool {
        let same_data = a.address == b.address
            && a.buffer_width == b.buffer_width
            && a.width == b.width
            && a.height == b.height
            && a.format == b.format
            && a.swizzled == b.swizzled
            && a.flags == b.flags;
        if !same_data || self.is_index_texture(a) {
            return same_data;
        }
        a.clut_format == b.clut_format && a.palette_word_count == b.palette_word_count && a.palette_hash == b.palette_hash
    }

    /// The hint bucket for `texture`: a hash of what `same_texture`
    /// compares (the palette only where it counts).
    fn hint_bucket(&self, texture: &TextureDescriptor) -> usize {
        let mix = |hash: u32, value: u32| (hash ^ value).wrapping_mul(0x0100_0193);
        let mut hash = mix(0x811C_9DC5, texture.address);
        hash = mix(hash, texture.buffer_width);
        hash = mix(hash, texture.width as u32 | (texture.height as u32) << 16);
        hash = mix(hash, texture.format as u32 | (texture.swizzled as u32) << 8 | (texture.flags as u32) << 16);
        if !self.is_index_texture(texture) {
            hash = mix(hash, texture.clut_format);
            hash = mix(hash, texture.palette_word_count);
            hash = mix(hash, texture.palette_hash);
        }
        (hash ^ hash >> 16) as usize % HINT_BUCKETS
    }

    /// The cache slot holding `wanted`, if any. A race frame in MTX looks up
    /// ~393 textures, and scanning the 512 entries (~46 KiB, more than the
    /// CPU's 32 KiB L1 cache) for each took milliseconds per frame. So the
    /// slot where a texture was found is remembered in `hints` (the last two
    /// per bucket); a hint is checked before use (entries change without
    /// updating it), and only without a good hint are the entries scanned.
    fn find(&mut self, wanted: &TextureDescriptor) -> Option<usize> {
        let bucket = self.hint_bucket(wanted);
        self.stats.finds += 1;
        for hinted in self.hints[bucket] {
            let entry = &self.entries[hinted as usize];
            if entry.texture.is_some() && self.same_texture(&entry.key, wanted) {
                return Some(hinted as usize);
            }
        }
        self.stats.scans += 1;
        let found = self.entries.iter().position(|entry| entry.texture.is_some() && self.same_texture(&entry.key, wanted));
        if let Some(slot) = found {
            // Newest first; the older hint stays as the second.
            let hints = &mut self.hints[bucket];
            *hints = [slot as u16, hints[0]];
        }
        found
    }

    /// "tracetex 1": a VRAM texture waits or is decoded (only then, so the
    /// trace costs nothing on the common path).
    fn trace_vram<H: Host>(&self, host: &mut H, wanted: &TextureDescriptor, what: &str) {
        if self.trace_address != TRACE_VRAM || !is_in_vram(wanted) {
            return;
        }
        let vram = host.vram();
        host.log(format_args!(
            "vram {:08x} {}x{}: {} frame {} (captured {}) render {} gen {}/{} changes {}
",
            wanted.address,
            wanted.width,
            wanted.height,
            what,
            self.frame_number,
            host.captured_frame_number(),
            self.render_count,
            vram.copied_generation,
            vram.generation,
            vram.changes
        ));
    }

    /// A new texture is left for the next frame: the frame's texture work has
    /// taken its time (`TEXTURE_DEADLINE_US`).
    fn defers_new_textures<H: Host>(&self, host: &H) -> bool {
        self.deferred_frames < MAX_DEFERRED_FRAMES && (host.now_us() as u32).wrapping_sub(self.work_start_us) > TEXTURE_DEADLINE_US
    }

    fn past_deadline<H: Host>(&self, host: &H) -> bool {
        (host.now_us() as u32).wrapping_sub(self.loop_start_us) > TEXTURE_DEADLINE_US
    }

    /// The PSP plugin found VRAM blocks changed (e.g. the game loaded the
    /// field's tiles where the menu's graphics were): our VRAM textures are
    /// re-checked at their next use rather than at their next regular
    /// check, so old pixels don't stay on screen for long.
    fn recheck_vram_textures_if_changed<H: Host>(&mut self, host: &mut H) {
        let changes = host.vram().changes;
        if changes == self.seen_vram_changes {
            return;
        }
        self.seen_vram_changes = changes;
        let mut marked = 0;
        for entry in self.entries.iter_mut() {
            if entry.texture.is_some() && is_in_vram(&entry.key) {
                entry.verified_at = self.render_count.wrapping_sub(VERIFY_INTERVAL);
                marked += 1;
            }
        }
        // MTX changes VRAM every frame with no texture there: a line per
        // frame filled the render log.
        if marked > 0 {
            host.log(format_args!("vram changed ({} blocks so far): re-checking {} textures\n", changes, marked));
        }
    }

    fn has_failed_before(&self, wanted: &TextureDescriptor, data_hash: u32) -> bool {
        let render_count = self.render_count;
        self.failed.iter().flatten().any(|failed| {
            self.same_texture(&failed.key, wanted)
                && failed.data_hash == data_hash
                && (failed.retry_at == u32::MAX || (failed.retry_at.wrapping_sub(render_count) as i32) > 0)
        })
    }

    /// `transient`: it failed for lack of memory or room, not because it
    /// can't be decoded; then it is tried again after RETRY_FAILED_FRAMES.
    fn remember_failure<H: Host>(&mut self, host: &mut H, wanted: &TextureDescriptor, data_hash: u32, reason: &str, result: i32, transient: bool) {
        log_texture(host, reason, wanted, result);
        let retry_at = if transient { self.render_count.wrapping_add(RETRY_FAILED_FRAMES) } else { u32::MAX };
        self.failed[self.failed_next] = Some(FailedTexture { key: *wanted, data_hash, retry_at });
        self.failed_next = (self.failed_next + 1) % FAILED_TEXTURES;
    }

    /// Whether the frame drew entry `slot`'s pixels, a VRAM texture's, and
    /// the game has written others there since (`now`: `sample_hash`, for a
    /// small one `small_vram_sample`, of the plugin's copy as it is). The
    /// capture took the same sample at the texture's first use in the frame
    /// (`lookup_sample`).
    ///
    /// Final Fantasy loads the light rays of a battle start over the map's
    /// tiles right after the last field frame, which is still on its way to
    /// the screen: its floor and walls were decoded from the rays' bytes, a
    /// frame of noise at most battle starts (2026-12-19). Frames whose RAM
    /// textures were rewritten are left out (`moved_on`); here the pixels
    /// are still cached, so the frame is drawn as the GE drew it.
    ///
    /// Asked only for a texture the last frames used: its range was checked
    /// at this frame's enqueue (`vram_requests::RECENT_FRAMES`), so the
    /// copy the capture sampled was what the GE read.
    ///
    /// A change the sample misses can't keep old pixels for long: they stay
    /// only while the copy's sample is another one than the frame's, so the
    /// next frame (drawn from what is there now) is hashed and decoded.
    fn moved_on_from(&self, slot: usize, wanted: &TextureDescriptor, now: u32) -> bool {
        let entry = &self.entries[slot];
        KEEP_DRAWN.load(Ordering::Relaxed)
            && self.lookup_sample != 0
            && is_in_vram(wanted)
            && now != entry.sample_hash
            && self.lookup_sample == entry.sample_hash | 1
    }

    /// Whether the cached pixels of entry `slot` (`wanted`, about to be
    /// hashed or decoded again) are the ones the GE drew the frame with,
    /// while PSP RAM holds others by now: the frame's sample of the texture
    /// is the cached pixels' and not that of the RAM. Decoded now, the frame
    /// would show the next one's pixels or be left out (`moved_on`).
    ///
    /// Only for textures the capture copies when they change
    /// (`texture_copies`; they are watched from here on): a change the
    /// sample misses can't hide behind the next one then, the copy says.
    fn rewritten_since<H: Host>(&self, host: &H, slot: usize, wanted: &TextureDescriptor) -> bool {
        if self.lookup_copied
            || self.lookup_sample == 0
            || !crate::texture_copies::ENABLED.load(Ordering::Relaxed)
            || crate::texture_copies::source(wanted).is_none()
        {
            return false;
        }
        let entry = &self.entries[slot];
        let (cached, drawn) = entry.samples(self);
        if drawn == 0 || cached != drawn {
            return false;
        }
        let now = if entry.has_top_rows_only() { top_hash(host, wanted) } else { quick_hash(host, wanted) };
        now != 0 && now != drawn
    }

    /// The lookup itself, see the module description.
    fn look_up<H: Host>(
        &mut self,
        host: &mut H,
        staging: &mut [u8],
        palette_words: &[u32],
        wanted: &TextureDescriptor,
        readers: Readers<'_>,
    ) -> Lookup {
        let render_count = self.render_count;
        let mut found = self.find(wanted);
        // Decoded for the other filter mode: decode again.
        if let Some(slot) = found {
            if self.entries[slot].smooth != self.smooth || self.entries[slot].wide != self.wide {
                self.evict(slot);
                found = None;
            }
        }
        // Kept as before for lack of room (`wide_fits`): widened once there
        // is (God of War's title kept most of its textures from the boot
        // screens' time, when the arena was full), a few per frame, also
        // past the deadline (God of War's loop nearly always is): decoded
        // at once, never waited for.
        // Decoded now, never waited for (past the deadline too).
        let mut decode_now = false;
        if let Some(slot) = found {
            if self.wide
                && self.wide_upgrades > 0
                && self.entries[slot].shape.format != GpuFormat::Wide16
                && !is_in_vram(wanted)
                && GpuFormat::for_texture(wanted, self.smooth, true) == GpuFormat::Wide16
                && self.wide_fits(wanted)
            {
                self.wide_upgrades -= 1;
                self.evict(slot);
                found = None;
                decode_now = true;
            }
        }
        // Decoded down to its top rows (`Entry::rows`), but this frame may
        // read below them, or its draws aren't all known yet: decoded whole
        // now. Else this frame's answer serves the decode below too.
        let mut top_rows = None;
        if let Some(slot) = found {
            if self.entries[slot].has_top_rows_only() {
                let reads_top_rows = self.decodes_top_rows(wanted, readers);
                top_rows = Some(reads_top_rows);
                if !reads_top_rows {
                    self.evict(slot);
                    found = None;
                    decode_now = true;
                }
            }
        }

        let vram_pending = misses_vram_copy(host, wanted);
        // Compared by `sample_hash` at every use (palette textures too).
        let big = is_sampled_at_every_use(wanted);
        // Decoded on the worker, and new ones not hashed first.
        let big_direct = is_big_direct_colour(wanted);
        let mut new_sample_hash = 0;
        // The samples showed a change: decode without a full hash.
        let mut sampled = false;

        if let Some(slot) = found {
            if vram_pending && render_count.wrapping_sub(self.entries[slot].last_used) > VERIFY_INTERVAL {
                // A VRAM texture not used for a while: its range may have
                // been dropped from the copy requests meanwhile (after
                // vram_requests::KEEP_FRAMES unused frames) and asked for
                // again now, so the copy we decoded from may be outdated, and
                // the new copy hasn't arrived. Wait for it like for a new
                // texture; its old verified_at makes the next frame re-check
                // it. Final Fantasy's prologue draws a lightning bolt from
                // VRAM for ~3 frames now and then: its first frame showed the
                // old pixels of that VRAM area in the bolt's blue palette.
                self.trace_vram(host, wanted, "waiting (unused, copy pending)");
                return Lookup::Waiting;
            }
            let entry = &mut self.entries[slot];
            let used_lately = render_count.wrapping_sub(entry.last_used) < crate::vram_requests::RECENT_FRAMES;
            // (Big ones are sampled below. Nothing else tells these ones'
            // old pixels: the capture takes no sample of them.)
            let returned = !big
                && is_in_vram(wanted)
                && render_count.wrapping_sub(entry.last_used) > VERIFY_INTERVAL
                && RECHECK_RETURNED.load(Ordering::Relaxed);
            // (The capture samples these, but a few words miss a change.)
            let returned_ram = !big
                && !is_in_vram(wanted)
                && render_count.wrapping_sub(entry.last_used) > 1
                && RECHECK_RETURNED_RAM.load(Ordering::Relaxed);
            entry.last_used = render_count;
            // Changed at its last re-check: re-checked now, past the budgets.
            let mut changing = entry.changes > 0 && !vram_pending;
            if !vram_pending && big {
                new_sample_hash = sample_hash(host, wanted);
                if used_lately && self.moved_on_from(slot, wanted, new_sample_hash) {
                    self.stats.kept_drawn += 1;
                    return self.ready(slot);
                }
                let entry = &mut self.entries[slot];
                if new_sample_hash != entry.sample_hash {
                    sampled = true;
                    changing = true;
                    if entry.changes == 0 {
                        entry.changes = 1;
                    }
                } else if changing {
                    entry.changes = 0; // same samples: not changing (any more)
                    changing = false;
                }
            }
            // (An entry with only its top rows: their sample.)
            let (quick, sample) = self.entries[slot].samples(self);
            if !vram_pending && sample != 0 && quick != 0 && sample != quick && QUICK_CHECKS.load(Ordering::Relaxed) {
                // The capture's sample of the data the frame was drawn with
                // isn't the cached pixels': re-checked now (hashed and
                // decoded if it changed; big ones decoded without the hash).
                // The same: kept, even if the game has written other pixels
                // there since (the next screen's, loading: decoded now, with
                // this frame's palette, they were noise).
                changing = true;
                if big && !sampled {
                    sampled = true;
                    new_sample_hash = sample_hash(host, wanted);
                    let entry = &mut self.entries[slot];
                    if entry.changes == 0 {
                        entry.changes = 1;
                    }
                }
            }
            // Copied because the capture saw other pixels than in the frame
            // before: compared (with the copy), whatever the samples say.
            let mut recheck_now = false;
            if returned_ram && !changing && !self.lookup_copied && self.entries[slot].verified_at != render_count {
                let size = StagedLayout::of(wanted).size;
                if size <= self.returned_budget {
                    self.returned_budget -= size;
                    self.stats.returned_checks += 1;
                    recheck_now = true;
                }
            }
            if !changing && !recheck_now && !self.lookup_copied {
                if render_count.wrapping_sub(self.entries[slot].verified_at) < VERIFY_INTERVAL || vram_pending {
                    return self.ready(slot);
                }
                // Big: the worker re-checks it, off this thread's budgets.
                if self.can_refresh_in_background(host, wanted) {
                    if self.start_refresh(host, slot, wanted) {
                        self.entries[slot].verified_at = render_count;
                    }
                    return self.ready(slot);
                }
                let size = StagedLayout::of(wanted).size;
                // One texture per frame may exceed the budget, otherwise
                // textures bigger than the budget would never be re-checked.
                let fits_budget = size <= self.verify_budget || self.verify_budget == VERIFY_BYTES_PER_FRAME;
                if returned {
                    self.stats.returned_checks += 1;
                } else if !fits_budget || self.past_deadline(host) {
                    return self.ready(slot);
                } else {
                    self.verify_budget = self.verify_budget.saturating_sub(size);
                }
            }
            if used_lately
                && self.lookup_sample != 0
                && is_in_vram(wanted)
                && is_small(wanted)
                && self.moved_on_from(slot, wanted, small_vram_sample(host, wanted))
            {
                self.stats.kept_drawn += 1;
                return self.ready(slot);
            }
            if self.rewritten_since(host, slot, wanted) {
                self.stats.kept_drawn += 1;
                crate::texture_copies::watch(wanted);
                return self.ready(slot);
            }
            self.entries[slot].verified_at = render_count;
        } else if vram_pending || (!decode_now && self.defers_new_textures(host)) {
            self.trace_vram(host, wanted, if vram_pending { "waiting (new, copy pending)" } else { "waiting (deadline)" });
            return Lookup::Waiting; // drawn from a following frame on
        }

        // Textures that changed at every re-check lately (Final Fantasy's
        // animated battle intro rays, 512 KiB each) are decoded again without
        // hashing first: the hash would only confirm the change and costs
        // about as much as the decode, together too much for one frame.
        // Every HASH_VOLATILE_EVERY-th time they are hashed, to notice when
        // they stop changing. An unhashed decode keeps the last hash we
        // computed, so that check compares against real data (it used to
        // compare against 0, and such a texture never stopped counting as
        // volatile).
        let layout = StagedLayout::of(wanted);
        let mut staged_size = 0;
        let mut data_hash = 0;
        // The quick sample of the data hashed (`staged_quick_hash`).
        let mut hashed_quick = 0;
        let mut hashed_top = 0;
        let mut changes = found.map_or(0, |slot| self.entries[slot].changes);
        let mut unhashed = 0u8;
        let volatile_unhashed = |entry: &Entry| {
            entry.changes >= VOLATILE_CHANGES && (entry.unhashed as u32) + 1 < HASH_VOLATILE_EVERY
        };
        match found {
            Some(slot) if sampled || volatile_unhashed(&self.entries[slot]) => {
                unhashed = self.entries[slot].unhashed.saturating_add(1);
                data_hash = self.entries[slot].data_hash;
            }
            // New and big: its samples find changes, no need for the full
            // hash (~3 ms for 512 KiB, three at once when Final Fantasy's
            // battle-start rays begin). Hash 0: the first regular re-check
            // hashes it.
            None if big_direct => unhashed = 1,
            _ => {
                let hash_start = host.now_us();
                data_hash = self.data_hash(host, staging, wanted, &layout, &mut staged_size, &mut hashed_quick, &mut hashed_top);
                self.times.hash_us += host.now_us() - hash_start;
                if let Some(slot) = found {
                    let entry = &mut self.entries[slot];
                    if entry.data_hash == data_hash {
                        // Same pixels as at the last hash. If it was decoded
                        // without hashing since then, it may show other
                        // pixels: decode once more. Either way it no longer
                        // counts as changing.
                        let decoded_unhashed = entry.unhashed > 0;
                        entry.changes = 0;
                        entry.unhashed = 0;
                        // The sample of the data just hashed, not of the
                        // memory now: the game may have written new pixels
                        // since (staged_quick_hash).
                        entry.quick = if entry.has_top_rows_only() { 0 } else { hashed_quick };
                        entry.top_quick = hashed_top;
                        if !decoded_unhashed {
                            return self.ready(slot);
                        }
                        changes = 0;
                    } else {
                        changes = changes.saturating_add(1);
                    }
                }
            }
        }
        if found.is_none() && self.has_failed_before(wanted, data_hash) {
            return Lookup::Unavailable;
        }
        if let Some(slot) = found {
            // Same texture, new pixels: decode into a fresh texture, because
            // the GPU may still be drawing the previous frame with the old one.
            self.evict(slot);
        }

        // Only the PSP-depth games' programs read the picture of shown texels.
        let shown = self.wide && !self.smooth && shown_texels::suits(wanted);
        let mut format = GpuFormat::for_texture(wanted, self.smooth, self.wide);
        if format == GpuFormat::Wide16 {
            if self.wide_fits(wanted) {
                self.wide_room = self.wide_room.saturating_sub(TextureShape { shown, ..TextureShape::new(wanted, format, false) }.bytes());
            } else {
                format = GpuFormat::for_texture(wanted, self.smooth, false);
            }
        }
        let allocate_start = host.now_us();
        let Some(slot) = self.make_room(host, TextureShape { shown, ..TextureShape::new(wanted, format, false) }.bytes()) else {
            self.times.allocate_us += host.now_us() - allocate_start;
            self.remember_failure(host, wanted, data_hash, "texture cache full", -1, true);
            return Lookup::Unavailable;
        };
        let mut on_gpu = can_unswizzle_on_gpu(wanted, self.smooth);
        let mut texture = self.acquire(host, TextureShape { shown, ..TextureShape::new(wanted, format, on_gpu) });
        if texture.is_none() && on_gpu {
            on_gpu = false; // no render target: the CPU unswizzles
            texture = self.acquire(host, TextureShape { shown, ..TextureShape::new(wanted, format, false) });
        }
        self.times.allocate_us += host.now_us() - allocate_start;
        let Some(texture) = texture else {
            self.remember_failure(host, wanted, data_hash, "out of texture memory", -1, true);
            return Lookup::Unavailable;
        };
        let shape = TextureShape { shown, ..TextureShape::new(wanted, format, on_gpu) };

        if !sampled && big {
            // What the next use compares with.
            new_sample_hash = sample_hash(host, wanted);
        }
        // The quick sample of the pixels decoded: of the staged bytes on the
        // CPU path (set below), of the memory before the GPU reads it on the
        // GPU path (16-bit textures only).
        let mut quick = if on_gpu { quick_hash(host, wanted) } else { 0 };
        let mut top_quick = if on_gpu { top_hash(host, wanted) } else { 0 };
        let decode_start = host.now_us();
        let mut result = Ok(());
        // Unswizzled on the GPU: not looked at (16-bit with alpha: rarely opaque).
        let mut opaque_rows = 0;
        let mut opaque_box = OpaqueBox::NONE;
        let mut opaque_with = 0;
        let mut texel_mask = None;
        let mut has_shown = false;
        // `Entry::sample_hash` of a small VRAM texture.
        let mut small = 0;
        // Rows decoded (`Entry::rows`).
        let mut rows = wanted.height;
        if !on_gpu || !self.unswizzle_on_gpu(host, wanted, texture, shape) {
            // A texture seen changing (Kenka Bancho's intro movie: every game
            // frame), without mip levels, whose draws this frame read only its
            // top rows: just those rows staged and decoded. Its staged layout
            // is the whole one's first rows (one piece per row or 8-row
            // block row), so bytes staged whole for the hash serve too.
            let top_only = found.is_some()
                && crate::frame::texture_level_count(wanted) == 1
                && top_rows.unwrap_or_else(|| self.decodes_top_rows(wanted, readers));
            let decoded = if top_only {
                rows = texture::TOP_SAMPLE_ROWS as u16;
                self.stats.top_row_decodes += 1;
                StagedLayout::of(&TextureDescriptor { height: rows, ..*wanted })
            } else {
                layout
            };
            // Not hashed (the hash came from an earlier copy this frame, or
            // there was none): staged now.
            let staged_now = staged_size == 0;
            // Bytes the decode would only copy: staged straight into the
            // texture, no staging copy and no decode pass.
            let into_texture = staged_now
                && STAGE_INTO_TEXTURES.load(Ordering::Relaxed)
                && gpu::stages_as_texels(&decoded.as_texture, format, self.smooth);
            let palette = texture_palette(wanted, palette_words);
            if into_texture {
                staged_size = host.stage_into_texture(texture, wanted, &decoded);
                // (As the decode of no data.)
                result = if staged_size == 0 { Err(DecodeError::BadAddress) } else { Ok(()) };
                self.stats.staged_into_textures += 1;
            } else {
                if staged_now {
                    staged_size = stage(host, wanted, &decoded, staging);
                }
                let data = &staging[..staged_size.min(decoded.size) as usize];
                // Palette textures: their colours come per frame (palette tables).
                result = host.decode(texture, format, &decoded.as_texture, data, palette, self.smooth, 0);
            }
            // The bytes decoded (and the staging buffer after them).
            let (staged, spare) = staging.split_at_mut(staged_size.min(decoded.size) as usize);
            let data = if into_texture { host.texture_bytes(texture, staged_size) } else { &*staged };
            if staged_now {
                // (Top rows only: the whole sample would read the rows
                // below from PSP memory now, not what we decoded.)
                quick = if top_only { 0 } else { staged_quick_hash(host, wanted, &decoded, data) };
                top_quick = staged_top_hash(host, wanted, &decoded, data);
            } else {
                // The bytes hashed are the ones decoded.
                quick = if top_only { 0 } else { hashed_quick };
                top_quick = hashed_top;
            }
            if is_in_vram(wanted) && is_small(wanted) && !top_only {
                small = staged_small_sample(&decoded, data);
            }
            opaque_rows = texture::opaque_rows(data, &decoded.as_texture);
            if opaque_rows != texture::ALL_ROWS_OPAQUE && crate::frame::texture_level_count(wanted) == 1 && !top_only {
                opaque_box = texture::opaque_box(data, &decoded.as_texture);
            }
            // Palette textures drawn with a palette table: opaque if no texel
            // uses a transparent entry of this palette.
            if format == GpuFormat::Palette8
                && crate::frame::texture_level_count(wanted) == 1
                && opaque_rows != texture::ALL_ROWS_OPAQUE
                && !top_only
                && result.is_ok()
            {
                let mut table = [0u32; 256];
                texture::palette_rgba(wanted, palette, &mut table);
                if !palette_texture_opaque(wanted.format, opaque_table_entries(&table)) && texels_use_only_opaque_entries(wanted.format, data, &table) {
                    opaque_with = palette_mark(wanted);
                }
            }
            // Where it shows, for the zero-alpha cull (one level only; only
            // if some cell can be transparent at all; not from some rows).
            if crate::frame::texture_level_count(wanted) == 1 && opaque_rows != texture::ALL_ROWS_OPAQUE && !top_only {
                texel_mask = texture::texel_mask(data, &decoded.as_texture).filter(|mask| {
                    let transparent = if wanted.format == texture::format::CLUT4 {
                        let mut table = [0u32; 256];
                        texture::palette_rgba(wanted, palette, &mut table);
                        (0..16).filter(|&k| table[k] >> 24 == 0).fold(0u16, |bits, k| bits | 1 << k)
                    } else {
                        texture::TexelMask::DIRECT_TRANSPARENT
                    };
                    mask.cells().iter().any(|&used| used & !transparent == 0)
                });
            }
            // Where a sample shows anything, for the programs that skip the
            // rest (`shown_texels`).
            if shown && opaque_rows != texture::ALL_ROWS_OPAQUE && !top_only && result.is_ok() {
                let clear = shown_texels::write(data, &decoded.as_texture, palette, spare);
                if clear.is_some_and(|clear| shown_texels::pays(clear, wanted)) {
                    host.write_shown_texels(texture, &shape, &spare[..wanted.width as usize * wanted.height as usize]);
                    has_shown = true;
                }
            }
            if format == GpuFormat::Wide16 && texture::is_vita_palette_format(wanted.format) {
                // Decoded with its palette (part of the key): opaque as its
                // palette table would be (the display side's palette
                // textures, frame_loop `find_palettes`), worked out once.
                let mut table = [0u32; 256];
                texture::palette_rgba(wanted, palette, &mut table);
                let entries = crate::opaque_source::opaque_table_entries(&table);
                opaque_rows = if crate::opaque_source::palette_texture_opaque(wanted.format, entries) { texture::ALL_ROWS_OPAQUE } else { 0 };
            }
            // Mip levels 1.. (menu "NativeRes Distant Textures"): each staged
            // from its own address and decoded into its place. Only level 0
            // is hashed: a game rewrites a texture's levels with it.
            let levels = crate::frame::texture_level_count(wanted) as usize;
            for level in 1..levels {
                if result.is_err() {
                    break;
                }
                let level_texture = texture::level_descriptor(wanted, &self.lookup_levels, level);
                let level_layout = StagedLayout::of(&level_texture);
                let size = stage(host, &level_texture, &level_layout, staging) as usize;
                result = if size == 0 {
                    Err(DecodeError::BadAddress)
                } else {
                    // Levels: any level may be sampled, so all or nothing.
                    if opaque_rows != texture::ALL_ROWS_OPAQUE
                        || texture::opaque_rows(&staging[..size], &level_layout.as_texture) != texture::ALL_ROWS_OPAQUE
                    {
                        opaque_rows = 0;
                    }
                    host.decode(texture, format, &level_layout.as_texture, &staging[..size], palette, self.smooth, level as u8)
                };
            }
        }
        let decode_us = host.now_us() - decode_start;
        if !big {
            new_sample_hash = if is_in_vram(wanted) { small } else { quick };
        }
        // (Top rows only: their samples.)
        // (VRAM: no such sample.)
        let (decoded_sample, frame_sample) = if is_in_vram(wanted) {
            (0, 0)
        } else if rows < wanted.height {
            (top_quick, self.lookup_top_sample)
        } else {
            (quick, self.lookup_sample)
        };
        if frame_sample != 0 && decoded_sample != frame_sample {
            // (The capture copies it from now on.)
            crate::texture_copies::watch(wanted);
            // The game wrote other pixels there after the GE drew the frame:
            // what we decoded isn't what the frame showed.
            host.log(format_args!(
                "moved on: {:08x} {}x{} fmt {} sampled {:08x} at capture, {:08x} decoded ({}){}\n",
                wanted.address,
                wanted.width,
                wanted.height,
                wanted.format,
                frame_sample,
                decoded_sample,
                if found.is_some() { "changed" } else { "new" },
                if rows < wanted.height {
                    ", top rows decoded"
                } else if self.lookup_top_sample != 0 && top_quick == self.lookup_top_sample {
                    ", top rows same"
                } else {
                    ""
                }
            ));
        }
        self.stats.decode_us += decode_us;
        self.times.decode_us += decode_us;
        self.stats.decodes += 1;
        if let Err(error) = result {
            self.remember_failure(host, wanted, data_hash, "decode failed", error.code() as i32, false);
            self.free_now(host, texture, shape); // never used by the GPU
            return Lookup::Unavailable;
        }
        log_texture(host, "decoded", wanted, 0);
        self.trace_vram(host, wanted, if found.is_some() { "decoded again" } else { "decoded new" });
        host.log(format_args!(
            "  in {} us, data hash {:08x}, {:?}, {} rows, wide room {} KiB\n",
            decode_us,
            data_hash,
            format,
            rows,
            self.wide_room / 1024
        ));

        let bucket = self.hint_bucket(wanted);
        let hints = &mut self.hints[bucket];
        *hints = [slot as u16, hints[0]];
        self.entries[slot] = Entry {
            key: *wanted,
            data_hash,
            texture: Some(texture),
            shape,
            last_used: render_count,
            verified_at: render_count,
            smooth: self.smooth,
            wide: self.wide,
            changes,
            unhashed,
            sample_hash: new_sample_hash,
            quick,
            top_quick,
            opaque_rows,
            opaque_box,
            opaque_with,
            rows,
            mask: NO_MASK,
            shown: has_shown,
        };
        if let Some(mask) = texel_mask {
            self.entries[slot].mask = self.keep_mask(slot, mask);
        }
        self.ready(slot)
    }

    /// Has the GPU unswizzle `wanted` into `target` (see
    /// `gpu::can_unswizzle_on_gpu`). The swizzled data goes into a texture
    /// of its own for the GPU to read, in its 16-bit layout
    /// (`GpuFormat::raw_16_bit`), a render target too
    /// (GPU-mapped), retired afterwards like any replaced texture. False,
    /// having submitted nothing, if it can't.
    fn unswizzle_on_gpu<H: Host>(
        &mut self,
        host: &mut H,
        wanted: &TextureDescriptor,
        target: GpuTexture,
        shape: TextureShape,
    ) -> bool {
        let bytes = wanted.width as u32 * wanted.height as u32 * 2;
        if host.psp_memory(wanted.address & 0x0FFF_FFFF, bytes).is_none()
            || !host.gpu_unswizzle_ready(wanted.width, wanted.height)
        {
            return false;
        }
        let Some(raw_format) = GpuFormat::raw_16_bit(wanted) else {
            return false;
        };
        let raw_shape = TextureShape { format: raw_format, ..shape };
        let Some(raw) = self.acquire(host, raw_shape) else {
            return false;
        };
        let submitted = host.unswizzle_on_gpu(wanted, target, raw);
        if !self.retire(raw, raw_shape) {
            host.wait_for_gpu(); // retired list full: free it once the GPU is done
            self.free_now(host, raw, raw_shape);
        }
        submitted
    }
}

/// Whether `reads_only_top_rows` counts the bilinear filter's tap above
/// row 0 of a draw with V repeating, which is the texture's last row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WrapTap {
    /// It counts as a row read below the top rows: for a decode down to
    /// the top rows (`decodes_top_rows`), which would leave that row as
    /// it was.
    Counts,
    /// It doesn't: for keeping a frame whose texture changed only below
    /// its top rows (`moved_on`). The GE taps that row too (Need for
    /// Speed Underground Rivals' intro movie: 1/16 of it in the first
    /// pixel row; the row lies in the other movie buffer, which the game
    /// refills meanwhile, so its contents at the GE's draw aren't fixed
    /// either). Left out, the frame's whole picture is held back.
    Ignored,
}

/// True if no draw of `frame` that uses its texture `index` can sample a
/// row at or below `texture::TOP_SAMPLE_ROWS`: each one has no mip levels,
/// its vertices on the CPU or in the raw arena (not raw in PSP RAM: the CPU
/// never saw those), the largest v its fragments can have
/// (`largest_sampled_v`) gives a last sampled row above
/// (`opaque_source::last_sampled_row`, nearest or bilinear; nearest too for
/// bilinear draws on the texel grid that mix no row below in,
/// `GridSampling::reads_no_row_below`), and V clamped
/// or a first sampled row of at least -1 by its smallest corner v
/// (`opaque_source::first_sampled_row`; V repeating, row -1 is the last
/// row: the tap next to row 0, which counts as `wrap_tap` says; rows above
/// it are the bottom rows). Never in the smooth mode (`smooth`: the display
/// filters nearest draws bilinearly too, pulled in by half a texel per
/// sprite, Vita draw.rs `keep_filter_inside_sprites`; not counted here).
/// Asked only for textures whose whole sample said "moved on" (`moved_on`)
/// and tall ones decoded again or decoded down to their top rows
/// (`decodes_top_rows`): a pass over the frame's draws then, never
/// otherwise.
pub fn reads_only_top_rows(frame: &Frame, index: usize, smooth: bool, wrap_tap: WrapTap) -> bool {
    use crate::frame::draw_flags;
    let Some(texture) = frame.textures().get(index).filter(|_| !smooth) else {
        return false;
    };
    frame.draws().iter().filter(|draw| draw.flags & draw_flags::TEXTURED != 0 && draw.texture as usize == index).all(|draw| {
        if draw.flags & (draw_flags::RAW_PSP_RAM | draw_flags::MIPS) != 0 {
            return false;
        }
        if !TRIANGLE_ROWS.load(Ordering::Relaxed) && draw.flags & (draw_flags::RAW_VERTICES | draw_flags::CLAMP_V) != draw_flags::CLAMP_V {
            return false;
        }
        let linear = draw.flags & draw_flags::LINEAR_FILTER != 0;
        let Some((smallest, largest)) = corner_v_range(frame, draw) else {
            return false;
        };
        if draw.flags & draw_flags::CLAMP_V == 0 {
            // Repeating: row -1 is the last row (the tap next to row 0),
            // rows above it are the bottom rows.
            match crate::opaque_source::first_sampled_row(smallest, texture.height, linear) {
                -1 if wrap_tap == WrapTap::Ignored => {}
                row if row < 0 => return false,
                _ => {}
            }
        }
        let v = largest_sampled_v(frame, draw, largest);
        let above = |linear: bool| crate::opaque_source::last_sampled_row(v, texture.height, linear) < texture::TOP_SAMPLE_ROWS;
        // (A bilinear draw one texel to a pixel takes the nearest texel, or
        // with it 1/16 of a neighbour: its last row mixes the next one in
        // only if that is the one below. Asked only where that decides.)
        above(linear) || linear && above(false) && crate::texel_grid::grid_sampling(frame, draw).is_some_and(|grid| grid.reads_no_row_below())
    })
}

/// The smallest and largest corner v of `draw`, as the GPU draws it
/// (`Frame::screen_corners`); `None` if one isn't finite; (`f32::MAX`,
/// `f32::MIN`) without corners.
#[inline(never)]
fn corner_v_range(frame: &Frame, draw: &crate::frame::Draw) -> Option<(f32, f32)> {
    let (mut smallest, mut largest) = (f32::MAX, f32::MIN);
    for corner in frame.screen_corners(draw) {
        if !corner.v.is_finite() {
            return None;
        }
        smallest = smallest.min(corner.v);
        largest = largest.max(corner.v);
    }
    Some((smallest, largest))
}

/// The scales a frame is drawn at (Vita pixels per PSP pixel): 2 on the
/// 960x544 targets, 1 off-screen (Vita targets.rs `pixel_scale`).
const RENDER_SCALES: [f32; 2] = [1.0, 2.0];

/// The largest texture coordinate v (0..1) a fragment of `draw` can be
/// sampled at, given its largest corner v `largest` (`corner_v_range`).
///
/// Any draw: at most its largest corner v (the fragments' coordinates lie
/// between their triangle's corners'). Screen-space rectangles (`RECTANGLES`, no
/// transform), whose quads have one v along their top edge and one along
/// their bottom edge: v is affine in y, and it is sampled only at the
/// quad's pixel centres, (k + 1/2) / scale for each `RENDER_SCALES` value:
/// from the first at or below its top edge to the last above its bottom
/// edge (the top-left rule). Kenka Bancho's movie sprites end at v =
/// 272/512 exactly, on the edge of row 272; their last centres are at
/// 271.75 texels (271.5 at scale 1). Triangles (raw ones too, as the GPU
/// draws them: `Frame::screen_corners`): at the pixel centres inside the
/// scissor (`largest_sampled_v_of_triangles`); Need for Speed Underground
/// Rivals' intro movie strip ends at v = 272/512 at y = 273.00128, past the
/// screen, its last centres at 270.75 texels.
fn largest_sampled_v(frame: &Frame, draw: &crate::frame::Draw, largest: f32) -> f32 {
    use crate::frame::draw_flags;
    let sampled = if draw.flags & (draw_flags::RECTANGLES | draw_flags::RAW_VERTICES) == draw_flags::RECTANGLES && draw.transform == 0 {
        largest_sampled_v_of_quads(frame.draw_corners(draw))
    } else if !TRIANGLE_ROWS.load(Ordering::Relaxed) {
        None
    } else {
        let scissor = [
            draw.scissor_left as f32,
            draw.scissor_top as f32,
            draw.scissor_right as f32 + 1.0,
            draw.scissor_bottom as f32 + 1.0,
        ];
        largest_sampled_v_of_triangles(&mut frame.screen_corners(draw), scissor)
    };
    // (Never above the corners' bound.)
    sampled.map_or(largest, |v| v.min(largest))
}

/// Triangles past this many in one draw are bounded by their corners only
/// (`largest_sampled_v_of_triangles`): the pass runs on the display thread.
const MAX_CLIPPED_TRIANGLES: u32 = 512;

/// A point of a triangle clipped in screen space, with v / w and 1 / w,
/// which are affine in screen space (perspective-correct interpolation).
#[derive(Clone, Copy)]
struct ClipPoint {
    x: f32,
    y: f32,
    v_over_w: f32,
    one_over_w: f32,
}

/// The part of `points[..count]` (a convex polygon) on the kept side of
/// x (or y with `vertical`) = `bound`: at or above it with `above`, else at
/// or below. Returns the new count in `out`.
fn clip_points(points: &[ClipPoint], vertical: bool, bound: f32, above: bool, out: &mut [ClipPoint; 8]) -> usize {
    let side = |point: &ClipPoint| {
        let at = if vertical { point.y } else { point.x };
        if above { at - bound } else { bound - at }
    };
    let mut count = 0;
    let mut push = |point: ClipPoint| {
        if count < out.len() {
            out[count] = point;
            count += 1;
        }
    };
    for (k, current) in points.iter().enumerate() {
        let next = &points[(k + 1) % points.len()];
        let (a, b) = (side(current), side(next));
        if a >= 0.0 {
            push(*current);
        }
        if (a >= 0.0) != (b >= 0.0) {
            let t = a / (a - b);
            let mix = |p: f32, q: f32| p + (q - p) * t;
            push(ClipPoint {
                x: mix(current.x, next.x),
                y: mix(current.y, next.y),
                v_over_w: mix(current.v_over_w, next.v_over_w),
                one_over_w: mix(current.one_over_w, next.one_over_w),
            });
        }
    }
    count
}

/// The largest v at the pixel centres of `corners`' triangles (three
/// corners each, screen space, `FrameVertex::w` the clip w) that lie inside
/// `scissor` (left, top, right, bottom; PSP pixels, right and bottom
/// excluded), at each `RENDER_SCALES` value: each triangle cut to the
/// rectangle of those centres, v (interpolated with 1/w, as the GPU does:
/// a ratio of two affine functions, whose largest value on a convex
/// polygon is at one of its corners) at the cut polygon's corners.
/// `f32::MIN` if no triangle has a centre inside; `None` if a corner isn't
/// finite or has w <= 0. Past `MAX_CLIPPED_TRIANGLES`, triangles count with
/// their largest corner v.
pub fn largest_sampled_v_of_triangles(corners: &mut dyn Iterator<Item = crate::frame::FrameVertex>, scissor: [f32; 4]) -> Option<f32> {
    let mut largest = f32::MIN;
    let mut triangles = 0u32;
    loop {
        let (Some(a), Some(b), Some(c)) = (corners.next(), corners.next(), corners.next()) else {
            return Some(largest);
        };
        let triangle = [a, b, c];
        if triangle.iter().any(|corner| !(corner.x.is_finite() && corner.y.is_finite() && corner.v.is_finite() && corner.w > 0.0 && corner.w.is_finite())) {
            return None;
        }
        triangles += 1;
        if triangles > MAX_CLIPPED_TRIANGLES {
            largest = triangle.iter().fold(largest, |most, corner| most.max(corner.v));
            continue;
        }
        let start = triangle.map(|corner| ClipPoint { x: corner.x, y: corner.y, v_over_w: corner.v / corner.w, one_over_w: 1.0 / corner.w });
        for scale in RENDER_SCALES {
            let half = 0.5 / scale;
            let (left, top, right, bottom) = (scissor[0] + half, scissor[1] + half, scissor[2] - half, scissor[3] - half);
            let mut points = [start[0]; 8];
            points[..3].copy_from_slice(&start);
            let mut count = 3;
            for (vertical, bound, above) in [(false, left, true), (false, right, false), (true, top, true), (true, bottom, false)] {
                let mut out = [start[0]; 8];
                count = clip_points(&points[..count], vertical, bound, above, &mut out);
                points = out;
                if count == 0 {
                    break;
                }
            }
            for point in &points[..count] {
                largest = largest.max(point.v_over_w / point.one_over_w);
            }
        }
    }
}

/// `largest_sampled_v` for corners that are axis-aligned quads, six per
/// quad, each with one v at its top y and one at its bottom y; `None` if
/// one isn't (the corners' bound applies then) or there are none. A quad
/// without a pixel centre adds nothing.
fn largest_sampled_v_of_quads<'a>(mut corners: impl Iterator<Item = &'a crate::frame::FrameVertex>) -> Option<f32> {
    let floor = crate::ge_math::floor;
    let mut largest = None::<f32>;
    loop {
        let mut quad = [crate::frame::FrameVertex::default(); 6];
        let mut count = 0;
        for slot in quad.iter_mut() {
            match corners.next() {
                Some(corner) => {
                    *slot = *corner;
                    count += 1;
                }
                None => break,
            }
        }
        if count == 0 {
            return largest;
        }
        if count < 6 {
            return None;
        }
        let top = quad.iter().map(|corner| corner.y).fold(f32::MAX, f32::min);
        let bottom = quad.iter().map(|corner| corner.y).fold(f32::MIN, f32::max);
        let at = |y: f32| quad.iter().find(|corner| corner.y == y).map(|corner| corner.v);
        let (Some(v_top), Some(v_bottom)) = (at(top), at(bottom)) else {
            return None;
        };
        let affine = quad.iter().all(|corner| (corner.y == top && corner.v == v_top) || (corner.y == bottom && corner.v == v_bottom));
        if !affine || !(bottom > top) {
            return None;
        }
        let v_at = |y: f32| v_top + (v_bottom - v_top) * ((y - top) / (bottom - top));
        for scale in RENDER_SCALES {
            // Centre rows k: top <= (k + 1/2) / scale < bottom.
            let first = -floor(0.5 - top * scale); // ceil(top * scale - 1/2)
            let last = -floor(0.5 - bottom * scale) - 1.0;
            if first > last {
                continue;
            }
            let ends = v_at((first + 0.5) / scale).max(v_at((last + 0.5) / scale));
            largest = Some(largest.map_or(ends, |v: f32| v.max(ends)));
        }
    }
}

/// True while a VRAM texture waits for the plugin's copy of its blocks. Its
/// own blocks only: where the game asks for new ones all the time (NFS's
/// race) some request is nearly always on its way.
pub fn misses_vram_copy<H: Host>(host: &H, texture: &TextureDescriptor) -> bool {
    is_in_vram(texture)
        && host.vram().copy_pending()
        && !(OWN_VRAM_COPY.load(Ordering::Relaxed) && host.vram_texture_copied(texture))
}

/// True if `texture` lies in PSP VRAM (any mirror's address).
pub fn is_in_vram(texture: &TextureDescriptor) -> bool {
    let address = texture.address & 0x0FFF_FFFF;
    (VRAM_START..VRAM_START + VRAM_SIZE).contains(&address)
}

/// Whether `texture`'s data runs past VRAM's end (`memory::vram_wrap`).
pub(crate) fn wraps_vram_end(texture: &TextureDescriptor) -> bool {
    texture::data_size(texture).is_some_and(|size| crate::memory::vram_wrap(texture.address, size).is_some())
}

/// For a texture whose data runs past VRAM's end (`wraps_vram_end`, no mip
/// levels): its data as the GE reads it, up to VRAM's end and then from
/// VRAM's start, copied into the top of `staging`, as a copy for
/// `Host::use_copy`, and the rest of `staging`. None for other textures,
/// one bigger than half the staging buffer, or if VRAM can't be read. (The
/// refresh worker and the GPU unswizzle read PSP memory themselves: not for
/// such a texture.)
fn wrapped_vram_copy<'a, H: Host>(host: &H, texture: &TextureDescriptor, staging: &'a mut [u8]) -> Option<(TextureCopy, &'a mut [u8])> {
    let address = texture.address & 0x0FFF_FFFF;
    // (At every lookup: textures outside VRAM and its mirrors leave first.)
    if address & 0x0F00_0000 != VRAM_START || crate::frame::texture_level_count(texture) != 1 {
        return None;
    }
    let size = texture::data_size(texture)?;
    let inside = crate::memory::vram_wrap(address, size)? as usize;
    let at = staging.len().checked_sub(size as usize)? & !15;
    if at < staging.len() / 2 {
        return None;
    }
    let first = host.psp_memory(address, inside as u32)?;
    let second = host.psp_memory(VRAM_START, size - inside as u32)?;
    let (rest, copy) = staging.split_at_mut(at);
    host.copy(&mut copy[..inside], first);
    host.copy(&mut copy[inside..size as usize], second);
    Some((TextureCopy { address, bytes: size, data: copy.as_ptr() }, rest))
}

fn is_big_direct_colour(texture: &TextureDescriptor) -> bool {
    texture.format < format::CLUT4 && is_sampled_at_every_use(texture)
}

/// Big textures of any format are compared by `sample_hash` at every use:
/// the capture's few sampled words miss most rewrites of big data. Kenka
/// Bancho's whiteout after the train rewrites a 512x512 CLUT8 mask every
/// frame; checked only by those words, 12 frames drew the first frame's
/// mask under the current palette (the hole jumped back and forth).
pub(crate) fn is_sampled_at_every_use(texture: &TextureDescriptor) -> bool {
    (texture.format < format::CLUT4 || SAMPLE_PALETTE_TEXTURES.load(Ordering::Relaxed))
        && texture::data_size(texture).unwrap_or(0) >= BACKGROUND_MIN_BYTES
}

/// Too small for that (`BACKGROUND_MIN_BYTES`); its data size is known.
pub(crate) fn is_small(texture: &TextureDescriptor) -> bool {
    texture::data_size(texture).is_some_and(|bytes| bytes < BACKGROUND_MIN_BYTES)
}

/// The texture's own part of the frame's palette words.
pub fn texture_palette<'a>(texture: &TextureDescriptor, palette_words: &'a [u32]) -> &'a [u32] {
    let start = (texture.palette_offset as usize).min(palette_words.len());
    let end = (start + texture.palette_word_count as usize).min(palette_words.len());
    &palette_words[start..end]
}

fn log_texture<H: Host>(host: &mut H, what: &str, texture: &TextureDescriptor, result: i32) {
    host.log(format_args!(
        "{}: addr={:08x} bufw={} {}x{} fmt={} swz={} clut={:06x} pal={}+{} hash={:08x} result={}\n",
        what,
        texture.address,
        texture.buffer_width,
        texture.width,
        texture.height,
        texture.format,
        texture.swizzled,
        texture.clut_format,
        texture.palette_offset,
        texture.palette_word_count,
        texture.palette_hash,
        result
    ));
}
