//! Reading texture data out of PSP memory.
//!
//! The Vita maps PSP RAM uncached, so the CPU reads it extremely slowly
//! (hashing 1 MiB of textures took ~190 ms per frame). DMA copies are fast,
//! so each texture's data is first copied into a normal, cached buffer (the
//! *staging* buffer) and hashed / decoded there.

use crate::frame::TextureDescriptor;
use crate::texture;
use core::sync::atomic::Ordering;

use super::{Host, TextureCache, FRAME_HASHES};

/// Size of a staging buffer: the largest texture, 512x512 x 4 bytes.
pub const STAGING_SIZE: usize = 1024 * 1024;

/// Big direct-colour textures are compared by one word per this many bytes
/// at every use (see [`sample_hash`]).
pub const SAMPLE_STEP: u32 = 1024;

/// What the staging buffer holds for a texture. A texture whose buffer is
/// wider than itself (Final Fantasy's world map tiles: 32x32 windows into a
/// 512-wide sheet) is staged as just its own texels, `pieces` runs of
/// `piece_bytes` that lie `source_step` apart in PSP memory; `as_texture`
/// then describes them (buffer width = width). Others are staged in one
/// piece as they are. See `texture::compact_layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedLayout {
    /// Decode / hash the staged data as this texture.
    pub as_texture: TextureDescriptor,
    /// Bytes staged; 0: unsupported format.
    pub size: u32,
    pub pieces: u32,
    pub piece_bytes: u32,
    pub source_step: u32,
}

impl StagedLayout {
    /// The compact layout where there is one, otherwise the whole data.
    pub fn of(texture: &TextureDescriptor) -> StagedLayout {
        match texture::compact_layout(texture) {
            Some(compact) => StagedLayout {
                as_texture: compact.compact,
                size: compact.pieces * compact.piece_bytes,
                pieces: compact.pieces,
                piece_bytes: compact.piece_bytes,
                source_step: compact.source_step,
            },
            None => StagedLayout::whole(texture),
        }
    }

    /// The texture's data in one piece, as it lies in PSP memory.
    pub fn whole(texture: &TextureDescriptor) -> StagedLayout {
        let size = texture::data_size(texture).unwrap_or(0);
        StagedLayout { as_texture: *texture, size, pieces: 1, piece_bytes: size, source_step: 0 }
    }

    /// Bytes of PSP memory the pieces span.
    fn span(&self) -> u32 {
        (self.pieces - 1) * self.source_step + self.piece_bytes
    }
}

/// Copies the data of `texture` into `staging` as `layout` describes.
/// Returns its size, or 0 if the texture is unsupported, too big or
/// outside PSP memory.
pub fn stage<H: Host>(host: &H, texture: &TextureDescriptor, layout: &StagedLayout, staging: &mut [u8]) -> u32 {
    if layout.size == 0 || layout.size as usize > staging.len() {
        return 0;
    }
    let address = texture.address & 0x0FFF_FFFF;
    let piece_bytes = layout.piece_bytes as usize;
    // Past VRAM's end: on from VRAM's start, as the GE reads it
    // (`memory::vram_wrap`; asked as one run it would be refused).
    let Some(inside) = crate::memory::vram_wrap(address, layout.span()) else {
        let Some(source) = host.psp_memory(address, layout.span()) else {
            return 0;
        };
        for piece in 0..layout.pieces as usize {
            let from = piece * layout.source_step as usize;
            let to = piece * piece_bytes;
            host.copy(&mut staging[to..to + piece_bytes], &source[from..from + piece_bytes]);
        }
        return layout.size;
    };
    let (Some(head), Some(tail)) = (host.psp_memory(address, inside), host.psp_memory(crate::memory::VRAM_START, layout.span() - inside)) else {
        return 0;
    };
    for piece in 0..layout.pieces as usize {
        let from = piece * layout.source_step as usize;
        let to = piece * piece_bytes;
        // Bytes from..split lie before VRAM's end, split..from + piece_bytes after it.
        let split = (inside as usize).clamp(from, from + piece_bytes);
        if split > from {
            host.copy(&mut staging[to..to + split - from], &head[from..split]);
        }
        if split < from + piece_bytes {
            let at = split - inside as usize;
            host.copy(&mut staging[to + split - from..to + piece_bytes], &tail[at..at + from + piece_bytes - split]);
        }
    }
    layout.size
}

/// A cheap check of a big direct-colour texture for changes, done at every
/// use: one word per [`SAMPLE_STEP`] bytes, read straight from PSP memory,
/// at a different column in each step (~0.4 ms for 512 KiB). 0 if the data
/// can't be read.
///
/// Final Fantasy's battle-start rays draw the previous frames, which the
/// game copies into one of three 512 KiB textures every few frames; with
/// only the regular re-checks (every `VERIFY_INTERVAL` frames) we drew
/// snapshots several frames old and the effect looked completely
/// different. Changes the samples miss are still found by those re-checks.
pub fn sample_hash<H: Host>(host: &H, texture: &TextureDescriptor) -> u32 {
    let size = texture::data_size(texture).unwrap_or(0);
    let Some(words) = WordsAsRead::of(host, texture.address & 0x0FFF_FFFF, size) else {
        return 0;
    };
    fold_samples(size, &mut |positions, out| {
        out.iter_mut().zip(positions).all(|(out, &position)| words.get(position).map(|word| *out = word).is_some())
    })
}

/// The words of `sample_hash`, read by `read(positions, out)` and folded;
/// 0 if one can't be read. (One copy of the code for the display and the
/// capture: main memory is short.)
#[inline(never)]
fn fold_samples(size: u32, read: &mut dyn FnMut(&[usize], &mut [u32]) -> bool) -> u32 {
    const CHUNK: usize = 64;
    let steps = (size / SAMPLE_STEP) as usize;
    let (mut positions, mut words) = ([0usize; CHUNK], [0u32; CHUNK]);
    let mut hash = 0x811C_9DC5u32;
    let mut first = 0;
    while first < steps {
        let count = (steps - first).min(CHUNK);
        for (k, position) in positions[..count].iter_mut().enumerate() {
            let step = (first + k) as u32;
            *position = ((step * SAMPLE_STEP + (step * 68) % SAMPLE_STEP) / 4) as usize;
        }
        if !read(&positions[..count], &mut words[..count]) {
            return 0;
        }
        for &word in &words[..count] {
            hash = (hash ^ word).wrapping_mul(0x0100_0193);
        }
        first += count;
    }
    hash
}

/// Words sampled of a small VRAM texture (`small_positions`), at most: runs
/// of neighbours, because one load of a burst costs about what one word does
/// (Need for Speed's race draws 90 such textures a frame).
const SMALL_SAMPLES: usize = 64;
const SMALL_RUN: usize = 8;

/// Where a small texture is sampled, as word positions in its staged data
/// (its own texels, without the rest of a wider sheet): all of it up to
/// `SMALL_SAMPLES` words, else eight runs spread over it, each starting at
/// another column. Returns how many.
fn small_positions(layout: &StagedLayout, positions: &mut [usize; SMALL_SAMPLES]) -> usize {
    let words = (layout.size / 4) as usize;
    if words <= SMALL_SAMPLES {
        positions.iter_mut().enumerate().for_each(|(k, position)| *position = k);
        return words;
    }
    let runs = words / SMALL_RUN;
    for (k, position) in positions.iter_mut().enumerate() {
        let part = k / SMALL_RUN;
        let (from, to) = (part * runs / SMALL_RUN, (part + 1) * runs / SMALL_RUN);
        *position = (from + (3 * part) % (to - from)) * SMALL_RUN + k % SMALL_RUN;
    }
    SMALL_SAMPLES
}

/// The sample of a VRAM texture under `BACKGROUND_MIN_BYTES`, its words read
/// by `read(positions, out)`. 0 if it can't be sampled; else never 0.
fn small_sample(layout: &StagedLayout, read: &mut dyn FnMut(&[usize], &mut [u32]) -> bool) -> u32 {
    let (mut positions, mut words) = ([0usize; SMALL_SAMPLES], [0u32; SMALL_SAMPLES]);
    let count = small_positions(layout, &mut positions);
    if count == 0 || layout.piece_bytes % 4 != 0 || layout.source_step % 4 != 0 {
        return 0;
    }
    let (piece, step) = ((layout.piece_bytes / 4) as usize, (layout.source_step / 4) as usize);
    for position in &mut positions[..count] {
        *position = *position / piece * step + *position % piece;
    }
    if !read(&positions[..count], &mut words[..count]) {
        return 0;
    }
    fold(&words[..count]) | 1
}

fn fold(words: &[u32]) -> u32 {
    words.iter().fold(0x811C_9DC5u32, |hash, &word| (hash ^ word).wrapping_mul(0x0100_0193))
}

/// `drawn_sample` of small VRAM `texture` as the plugin's copy is now.
pub fn small_vram_sample<H: Host>(host: &H, texture: &TextureDescriptor) -> u32 {
    let layout = StagedLayout::of(texture);
    let Some(source) = (layout.size != 0).then(|| WordsAsRead::of(host, texture.address & 0x0FFF_FFFF, layout.span())).flatten() else {
        return 0;
    };
    small_sample(&layout, &mut |positions, out| {
        out.iter_mut().zip(positions).for_each(|(out, &position)| *out = source.get(position).unwrap_or(0));
        true
    })
}

/// The same of the bytes staged for it with `layout`: of the very pixels
/// decoded, whatever the copy holds by now.
pub fn staged_small_sample(layout: &StagedLayout, staged: &[u8]) -> u32 {
    if (staged.len() as u32) < layout.size {
        return 0;
    }
    let mut positions = [0usize; SMALL_SAMPLES];
    let count = small_positions(layout, &mut positions);
    if count == 0 || layout.piece_bytes % 4 != 0 || layout.source_step % 4 != 0 {
        return 0;
    }
    let word = |position: usize| u32::from_le_bytes([staged[4 * position], staged[4 * position + 1], staged[4 * position + 2], staged[4 * position + 3]]);
    fold(&positions.map(|position| if position < staged.len() / 4 { word(position) } else { 0 })[..count]) | 1
}

/// The sample the capture takes of a VRAM texture at its first use in a
/// frame (`Frame::texture_samples`), the words read by `read(positions,
/// out)`: a big one's is `sample_hash`, a small one's `small_sample`. 0,
/// which means "not sampled", if the texture isn't compared this way or a
/// word can't be read; else never 0.
pub fn drawn_sample(texture: &TextureDescriptor, read: &mut dyn FnMut(&[usize], &mut [u32]) -> bool) -> u32 {
    if super::is_small(texture) {
        return if super::KEEP_DRAWN_SMALL.load(Ordering::Relaxed) { small_sample(&StagedLayout::of(texture), read) } else { 0 };
    }
    if !super::is_sampled_at_every_use(texture) {
        return 0;
    }
    match fold_samples(texture::data_size(texture).unwrap_or(0), read) {
        0 => 0,
        hash => hash | 1,
    }
}

/// `texture::quick_sample` of the texture's data as it is now (0 if it
/// can't be read): what a cached texture was decoded from, compared with
/// the frame's capture-time sample (`Frame::texture_samples`).
pub fn quick_hash<H: Host>(host: &H, texture: &TextureDescriptor) -> u32 {
    texture::quick_sample_positions(texture).map_or(0, |positions| hash_now_at(host, texture, &positions))
}

/// `quick_hash` of the texture's top sample positions
/// (`texture::top_sample_positions`; 0 if it has none).
pub fn top_hash<H: Host>(host: &H, texture: &TextureDescriptor) -> u32 {
    texture::top_sample_positions(texture).map_or(0, |positions| hash_now_at(host, texture, &positions))
}

/// `texture::quick_sample` of the texture's data words at `positions`, as
/// they are now (0 if one can't be read). Data running past VRAM's end is
/// read on from VRAM's start, as the GE and the decode read it
/// (`memory::vram_wrap`).
fn hash_now_at<H: Host>(host: &H, texture: &TextureDescriptor, positions: &[usize; texture::QUICK_SAMPLES]) -> u32 {
    let size = texture::data_size(texture).unwrap_or(0);
    let Some(data) = WordsAsRead::of(host, texture.address & 0x0FFF_FFFF, size) else {
        return 0;
    };
    let mut words = [0u32; texture::QUICK_SAMPLES];
    for (out, &position) in words.iter_mut().zip(positions.iter()) {
        match data.get(position) {
            Some(value) => *out = value,
            None => return 0,
        }
    }
    texture::quick_sample(&words)
}

/// Texture data words as the GE reads them: up to VRAM's end, then on from
/// VRAM's start (`memory::vram_wrap`; `tail` empty for data that doesn't run
/// past it). Phantasy Star Portable's UI sheet at 0x041F50C0 runs 20672 bytes
/// past the end: read as one block it was refused at every check
/// (`badread=..@041f50c0+10000` in the capture log).
struct WordsAsRead<'a> {
    head: &'a [u32],
    tail: &'a [u32],
}

impl<'a> WordsAsRead<'a> {
    /// `size` bytes at physical `address`; None if they can't be read.
    fn of<H: Host>(host: &'a H, address: u32, size: u32) -> Option<WordsAsRead<'a>> {
        Some(match crate::memory::vram_wrap(address, size) {
            Some(inside) => WordsAsRead { head: host.psp_words(address, inside)?, tail: host.psp_words(crate::memory::VRAM_START, size - inside)? },
            None => WordsAsRead { head: host.psp_words(address, size)?, tail: &[] },
        })
    }

    fn get(&self, position: usize) -> Option<u32> {
        self.head.get(position).or_else(|| self.tail.get(position.wrapping_sub(self.head.len()))).copied()
    }
}

/// `quick_hash` of the data staged for `texture` (by [`stage`] with
/// `layout`, in `staged`): the sample of the very bytes hashed and decoded,
/// not of PSP memory a moment later. The game runs on while the display
/// copies its textures out; MTX loads the next screen's tiles into the same
/// RAM meanwhile, and a sample read after the copy described other pixels
/// than the cached ones (rider <-> bike select, 2026-11-17: half-loaded
/// tiles kept for VERIFY_INTERVAL frames). Words outside the staged pieces
/// (the gaps of a compact layout, not the texture's texels) are read from
/// PSP memory. 0 if one can't be read.
pub fn staged_quick_hash<H: Host>(host: &H, texture: &TextureDescriptor, layout: &StagedLayout, staged: &[u8]) -> u32 {
    texture::quick_sample_positions(texture).map_or(0, |positions| staged_hash_at(host, texture, layout, staged, &positions))
}

/// `staged_quick_hash` of the texture's top sample positions
/// (`texture::top_sample_positions`; 0 if it has none).
pub fn staged_top_hash<H: Host>(host: &H, texture: &TextureDescriptor, layout: &StagedLayout, staged: &[u8]) -> u32 {
    texture::top_sample_positions(texture).map_or(0, |positions| staged_hash_at(host, texture, layout, staged, &positions))
}

/// `texture::quick_sample` of the staged words at `positions`
/// (`staged_quick_hash`).
fn staged_hash_at<H: Host>(
    host: &H,
    texture: &TextureDescriptor,
    layout: &StagedLayout,
    staged: &[u8],
    positions: &[usize; texture::QUICK_SAMPLES],
) -> u32 {
    let mut words = [0u32; texture::QUICK_SAMPLES];
    for (word, &position) in words.iter_mut().zip(positions.iter()) {
        let offset = 4 * position as u32;
        let (piece, within) =
            if layout.source_step == 0 { (0, offset) } else { (offset / layout.source_step, offset % layout.source_step) };
        let at = (piece * layout.piece_bytes + within) as usize;
        if piece < layout.pieces && within + 4 <= layout.piece_bytes && at + 4 <= staged.len() {
            *word = u32::from_le_bytes([staged[at], staged[at + 1], staged[at + 2], staged[at + 3]]);
        } else {
            match host.psp_words((texture.address & 0x0FFF_FFFF) + offset, 4) {
                Some(read) => *word = read[0],
                None => return 0,
            }
        }
    }
    texture::quick_sample(&words)
}

/// A hash of texture data already computed this frame: the same pixels are
/// often used several times (with different palettes, say).
#[derive(Clone, Copy)]
pub(super) struct FrameHash {
    pub address: u32,
    pub size: u32,
    /// `texture::data_size` of the texture hashed (the quick sample's
    /// positions depend on it).
    pub data_size: u32,
    pub hash: u32,
    /// `staged_quick_hash` of the same staged bytes.
    pub quick: u32,
    /// `staged_top_hash` of the same staged bytes.
    pub top: u32,
}

impl TextureCache {
    /// Hash of `texture`'s data (staged as `layout` says), staging it if it
    /// isn't known yet this frame. Sets `*staged` to the data size when
    /// `staging` now holds this texture (0 if it doesn't), and `*quick` to
    /// the quick sample of the data hashed (`staged_quick_hash`; 0 with
    /// hash 0), `*top` to its top sample (`staged_top_hash`).
    pub(super) fn data_hash<H: Host>(
        &mut self,
        host: &H,
        staging: &mut [u8],
        texture: &TextureDescriptor,
        layout: &StagedLayout,
        staged: &mut u32,
        quick: &mut u32,
        top: &mut u32,
    ) -> u32 {
        *staged = 0;
        *quick = 0;
        *top = 0;
        let data_size = texture::data_size(texture).unwrap_or(0);
        let known = &self.frame_hashes[..self.frame_hash_count];
        if let Some(known) = known
            .iter()
            .find(|known| known.address == texture.address && known.size == layout.size && known.data_size == data_size)
        {
            *quick = known.quick;
            *top = known.top;
            return known.hash;
        }
        let size = stage(host, texture, layout, staging);
        if size == 0 {
            return 0;
        }
        *staged = size;
        let data = &staging[..size as usize];
        let hash = texture::hash_texture(data);
        *quick = staged_quick_hash(host, texture, layout, data);
        *top = staged_top_hash(host, texture, layout, data);
        self.stats.hashed_bytes += size as u64;
        if self.frame_hash_count < FRAME_HASHES {
            self.frame_hashes[self.frame_hash_count] =
                FrameHash { address: texture.address, size, data_size, hash, quick: *quick, top: *top };
            self.frame_hash_count += 1;
        }
        hash
    }
}
