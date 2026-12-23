//! Tests of the texture cache against a fake host: PSP memory in plain
//! vectors, GPU textures as numbers whose "contents" are the hash of the
//! data decoded into them, and a worker that runs when the test says so.
//!
//! Several tests replay bugs fixed before on the Vita; their names say which.

use std::collections::HashMap;
use std::fmt;

use super::gpu::{GpuFormat, GpuTexture, TextureShape};
use super::refresh::{run_refresh, RefreshJob, RefreshOutcome, RefreshResult};
use super::staging::STAGING_SIZE;
use super::*;
use crate::frame::TextureDescriptor;
use crate::texture::{self, format, DecodeError};

const RAM_START: u32 = 0x0880_0000;
const RAM_SIZE: u32 = 4 * 1024 * 1024;
const FREE_MEMORY: u32 = 64 * 1024 * 1024;

struct FakeHost {
    /// PSP RAM and VRAM (the fake has no separate VRAM copy: pending copies
    /// are only simulated by `vram`).
    ram: Vec<u32>,
    vram_words: Vec<u32>,
    vram: VramState,
    /// VRAM addresses whose blocks are copied while a request is pending.
    vram_copied: Vec<u32>,
    next_texture: usize,
    /// Textures made and not freed, with their shape.
    live: HashMap<usize, TextureShape>,
    /// The live textures in the arena: their byte offset there.
    in_arena: HashMap<usize, u32>,
    /// Bytes of the texture arena (0: none, as most tests have it).
    arena_bytes: u32,
    /// What each texture shows: the hash of the data decoded into it.
    contents: HashMap<usize, u32>,
    /// The rows decoded into each texture's level 0 last.
    rows: HashMap<usize, u16>,
    creates: u32,
    /// (texture, level) of every decode, in order.
    decoded_levels: Vec<(usize, u8)>,
    decodes: u32,
    gpu_unswizzles: u32,
    /// Free memory before our textures.
    memory: u32,
    now: u64,
    /// What each decode adds to the clock.
    decode_us: u64,
    captured_frame_number: u32,
    worker: bool,
    job: Option<RefreshJob>,
    result: Option<RefreshResult>,
    log: String,
    /// PSP RAM as the staging copies (`Host::copy`) see it, while the game
    /// writes the real `ram` meanwhile (`None`: they see `ram`). On the
    /// Vita the game runs on while the display copies its textures out:
    /// a copy and a later direct read can see different data.
    copies_see: Option<Vec<u32>>,
    /// `Host::use_copy`.
    copy: crate::texture_copies::TextureCopy,
    /// The bytes staged straight into each texture (`stage_into_texture`).
    texels: HashMap<usize, Vec<u8>>,
    /// How many decodes were stages into the texture.
    stages_into: u32,
    /// The pictures of shown texels written (`Host::write_shown_texels`).
    shown: HashMap<usize, Vec<u8>>,
}

impl FakeHost {
    fn new() -> FakeHost {
        FakeHost {
            ram: vec![0; (RAM_SIZE / 4) as usize],
            vram_words: vec![0; (VRAM_SIZE / 4) as usize],
            vram: VramState::default(),
            vram_copied: Vec::new(),
            next_texture: 1,
            live: HashMap::new(),
            in_arena: HashMap::new(),
            arena_bytes: 0,
            contents: HashMap::new(),
            rows: HashMap::new(),
            creates: 0,
            decoded_levels: Vec::new(),
            decodes: 0,
            gpu_unswizzles: 0,
            memory: FREE_MEMORY,
            now: 1_000_000,
            decode_us: 0,
            captured_frame_number: 0,
            worker: false,
            job: None,
            result: None,
            log: String::new(),
            copies_see: None,
            copy: crate::texture_copies::TextureCopy::NONE,
            texels: HashMap::new(),
            stages_into: 0,
            shown: HashMap::new(),
        }
    }

    fn words(&self, address: u32, size: u32) -> Option<&[u32]> {
        if let Some(place) = self.copy.place(address, size) {
            // Safe: the copy holds them (the tests' copies are word vectors).
            return Some(unsafe { core::slice::from_raw_parts(place as *const u32, size.div_ceil(4) as usize) });
        }
        let (words, start) = if (VRAM_START..VRAM_START + VRAM_SIZE).contains(&address) {
            (&self.vram_words, VRAM_START)
        } else if (RAM_START..RAM_START + RAM_SIZE).contains(&address) {
            (&self.ram, RAM_START)
        } else {
            return None;
        };
        let first = ((address - start) / 4) as usize;
        let count = size.div_ceil(4) as usize;
        words.get(first..first + count)
    }

    /// The game writes `value` to the word at `address`.
    fn write(&mut self, address: u32, value: u32) {
        let address = address & 0x0FFF_FFFF;
        if address >= VRAM_START && address < VRAM_START + VRAM_SIZE {
            self.vram_words[((address - VRAM_START) / 4) as usize] = value;
        } else {
            self.ram[((address - RAM_START) / 4) as usize] = value;
        }
    }

    /// What the texture shows (the hash of what was decoded into it).
    fn shows(&self, lookup: Lookup) -> u32 {
        match lookup {
            Lookup::Ready(texture) => self.contents[&texture.handle],
            other => panic!("no texture: {:?}", other),
        }
    }

    /// The hash of the texture's data as it is in PSP memory now.
    fn data_hash(&self, texture: &TextureDescriptor) -> u32 {
        let layout = StagedLayout::of(texture);
        let mut staged = vec![0u8; STAGING_SIZE];
        let size = stage(self, texture, &layout, &mut staged);
        texture::hash_texture(&staged[..size as usize])
    }

    /// The worker runs its job now.
    fn run_worker(&mut self) {
        let job = self.job.take().expect("no refresh job");
        let mut staging = vec![0u8; STAGING_SIZE];
        self.result = Some(run_refresh(self, &job, &mut staging));
    }
}

impl Host for FakeHost {
    fn texture_arena_bytes(&mut self) -> u32 {
        self.arena_bytes
    }

    fn create_texture(&mut self, shape: &TextureShape, arena_offset: Option<u32>) -> Option<GpuTexture> {
        let texture = self.next_texture;
        self.next_texture += 1;
        self.creates += 1;
        if let Some(offset) = arena_offset {
            assert!(offset + shape.bytes() <= self.arena_bytes, "outside the arena");
            // No other live texture's pages overlap these.
            for (other, other_offset) in &self.in_arena {
                let other_end = other_offset + self.live[other].bytes();
                assert!(offset + shape.bytes() <= *other_offset || other_end <= offset, "overlaps texture {other}");
            }
            self.in_arena.insert(texture, offset);
        }
        self.live.insert(texture, *shape);
        Some(GpuTexture { handle: texture, arena_offset })
    }

    fn free_texture(&mut self, texture: GpuTexture) {
        assert!(self.live.remove(&texture.handle).is_some(), "freed twice: {:?}", texture);
        assert_eq!(self.in_arena.remove(&texture.handle), texture.arena_offset);
    }

    fn decode(
        &mut self,
        texture: GpuTexture,
        gpu_format: GpuFormat,
        as_texture: &TextureDescriptor,
        data: &[u8],
        _palette: &[u32],
        _smooth: bool,
        level: u8,
    ) -> Result<(), DecodeError> {
        let shape = self.live[&texture.handle];
        assert_eq!(shape.format, gpu_format);
        assert!(level < shape.levels.max(1), "a level the texture has");
        let level_size = |size: u16| (size >> level).max(1);
        // Level 0 may be its top rows only (`TOP_ROW_DECODES`).
        let top_rows = level == 0 && as_texture.height as u32 == texture::TOP_SAMPLE_ROWS && shape.height > as_texture.height;
        let height = if top_rows { as_texture.height } else { level_size(shape.height) };
        assert_eq!((level_size(shape.width), height), (as_texture.width, as_texture.height));
        assert!(data.is_empty() || data.len() as u32 == texture::data_size(as_texture).unwrap(), "the rows decoded, no more");
        if level == 0 {
            self.rows.insert(texture.handle, as_texture.height);
        }
        self.decoded_levels.push((texture.handle, level));
        if data.is_empty() {
            return Err(DecodeError::BadAddress);
        }
        self.decodes += 1;
        self.now += self.decode_us;
        self.contents.insert(texture.handle, texture::hash_texture(data));
        Ok(())
    }

    fn stage_into_texture(&mut self, texture: GpuTexture, wanted: &TextureDescriptor, layout: &StagedLayout) -> u32 {
        let shape = self.live[&texture.handle];
        let as_texture = &layout.as_texture;
        assert!(gpu::stages_as_texels(as_texture, shape.format, false), "only bytes a decode would copy");
        // Its rows are the texture's rows: level 0's width, at most its height.
        assert_eq!(as_texture.width, shape.width);
        assert!(as_texture.height <= shape.height);
        assert_eq!(layout.size, as_texture.width as u32 * as_texture.height as u32 * shape.format.texel_bytes());
        let mut texels = vec![0u8; layout.size as usize];
        let size = stage(self, wanted, layout, &mut texels);
        texels.truncate(size as usize);
        self.rows.insert(texture.handle, as_texture.height);
        self.decoded_levels.push((texture.handle, 0));
        self.decodes += 1;
        self.now += self.decode_us;
        self.stages_into += 1;
        if size != 0 {
            self.contents.insert(texture.handle, texture::hash_texture(&texels));
        }
        self.texels.insert(texture.handle, texels);
        size
    }

    fn texture_bytes(&self, texture: GpuTexture, size: u32) -> &[u8] {
        &self.texels[&texture.handle][..size as usize]
    }

    fn write_shown_texels(&mut self, texture: GpuTexture, shape: &TextureShape, picture: &[u8]) {
        assert_eq!(self.live[&texture.handle], *shape);
        assert_eq!(picture.len(), shape.width as usize * shape.height as usize);
        assert!(shape.shown && shape.shown_offset() as usize + picture.len() <= shape.bytes() as usize);
        self.shown.insert(texture.handle, picture.to_vec());
    }

    fn gpu_unswizzle_ready(&mut self, _width: u16, _height: u16) -> bool {
        true
    }

    fn unswizzle_on_gpu(&mut self, wanted: &TextureDescriptor, target: GpuTexture, raw: GpuTexture) -> bool {
        assert!(self.live[&target.handle].render_target && self.live[&raw.handle].render_target);
        // The raw copy holds the PSP's 16-bit texels as they are; the target
        // is what draws sample.
        let raw_shape = self.live[&raw.handle];
        assert!(raw_shape.format.is_16_bit());
        assert_eq!(raw_shape.bytes(), wanted.width as u32 * wanted.height as u32 * 2);
        assert_eq!(self.live[&target.handle].format, GpuFormat::for_texture(wanted, false, false));
        self.gpu_unswizzles += 1;
        let hash = self.data_hash(wanted);
        self.contents.insert(target.handle, hash);
        true
    }

    fn wait_for_gpu(&mut self) {}

    /// Main memory: arena textures don't use any.
    fn free_memory(&self) -> u32 {
        let used: u32 =
            self.live.iter().filter(|(texture, _)| !self.in_arena.contains_key(texture)).map(|(_, shape)| shape.bytes()).sum();
        self.memory.saturating_sub(used)
    }

    fn psp_memory(&self, address: u32, size: u32) -> Option<&[u8]> {
        let words = self.words(address, size)?;
        // Safe: plain words viewed as bytes, within the same allocation.
        let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) };
        Some(&bytes[..size as usize])
    }

    fn psp_words(&self, address: u32, size: u32) -> Option<&[u32]> {
        self.words(address, size)
    }

    fn use_copy(&mut self, copy: crate::texture_copies::TextureCopy) {
        self.copy = copy;
    }

    fn copy(&self, target: &mut [u8], source: &[u8]) {
        let ram_start = self.ram.as_ptr() as usize;
        let offset = (source.as_ptr() as usize).wrapping_sub(ram_start);
        match &self.copies_see {
            Some(seen) if offset < self.ram.len() * 4 => {
                // Safe: plain words viewed as bytes, within the snapshot.
                let bytes = unsafe { core::slice::from_raw_parts(seen.as_ptr() as *const u8, seen.len() * 4) };
                target.copy_from_slice(&bytes[offset..offset + source.len()]);
            }
            _ => target.copy_from_slice(source),
        }
    }

    fn vram(&self) -> VramState {
        self.vram
    }

    fn vram_texture_copied(&self, texture: &TextureDescriptor) -> bool {
        self.vram_copied.contains(&texture.address)
    }

    fn captured_frame_number(&self) -> u32 {
        self.captured_frame_number
    }

    fn has_refresh_worker(&self) -> bool {
        self.worker
    }

    fn start_refresh(&mut self, job: &RefreshJob) {
        assert!(self.job.is_none() && self.result.is_none(), "worker busy");
        self.job = Some(*job);
    }

    fn finished_refresh(&self) -> Option<RefreshResult> {
        self.result
    }

    fn end_refresh(&mut self) {
        self.result = None;
    }

    fn now_us(&self) -> u64 {
        self.now
    }

    fn log(&mut self, text: fmt::Arguments) {
        self.log.push_str(&std::format!("{}", text));
    }
}

/// The most texels the wide mode widens (`WIDE_MAX`, one for all threads) set
/// to `texels` until the guard is dropped.
struct WideMax(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

fn wide_max(texels: u32) -> WideMax {
    static IN_USE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = IN_USE.lock().unwrap_or_else(|failed| failed.into_inner());
    WIDE_MAX.store(texels, Ordering::Relaxed);
    WideMax(guard)
}

impl Drop for WideMax {
    fn drop(&mut self) {
        WIDE_MAX.store(WIDE_MAX_TEXELS, Ordering::Relaxed);
    }
}

/// The cache, its host and the display loop around them.
struct Test {
    cache: Box<TextureCache>,
    host: FakeHost,
    staging: Vec<u8>,
    render_count: u32,
    frame_number: u32,
    smooth: bool,
    /// `FrameStart::wide`.
    wide: bool,
    /// How long ago the display loop started when the frame's textures are
    /// looked up.
    late_us: u64,
}

impl Test {
    fn new() -> Test {
        Test {
            cache: Box::new(TextureCache::new()),
            host: FakeHost::new(),
            staging: vec![0; STAGING_SIZE],
            render_count: 0,
            frame_number: 100,
            smooth: false,
            wide: false,
            late_us: 0,
        }
    }

    /// Draws a frame using `textures`; returns what each one got.
    fn frame(&mut self, textures: &[TextureDescriptor]) -> Vec<Lookup> {
        self.render_count += 1;
        self.frame_number += 1;
        let start = FrameStart {
            frame_number: self.frame_number,
            render_count: self.render_count,
            smooth: self.smooth,
            wide: self.wide,
            trace_address: 0,
            loop_start_us: (self.host.now - self.late_us) as u32,
            render_targets: [0; MAX_RENDER_TARGETS],
        };
        self.cache.begin_frame(&mut self.host, start);
        let lookups: Vec<Lookup> =
            textures.iter().map(|wanted| self.cache.texture_for(&mut self.host, &mut self.staging, &[], wanted)).collect();
        self.cache.end_frame(lookups.contains(&Lookup::Waiting));
        lookups
    }

    /// `frame` for one texture.
    fn use_texture(&mut self, wanted: &TextureDescriptor) -> Lookup {
        self.frame(core::slice::from_ref(wanted))[0]
    }

    /// `use_texture` in a frame whose capture sampled the texture's data
    /// as it is now (`Frame::texture_samples`).
    fn use_texture_captured(&mut self, wanted: &TextureDescriptor) -> Lookup {
        self.cache.lookup_sample = staging::quick_hash(&self.host, wanted);
        let lookup = self.use_texture(wanted);
        self.cache.lookup_sample = 0;
        lookup
    }

    /// Frames that don't use the texture.
    fn idle_frames(&mut self, count: u32) {
        for _ in 0..count {
            self.frame(&[]);
        }
    }
}

fn texture(address: u32, width: u16, height: u16, texture_format: u8) -> TextureDescriptor {
    TextureDescriptor { address, buffer_width: width as u32, width, height, format: texture_format, ..Default::default() }
}

/// 64x64 ABGR8888: 16 KiB, small enough for the display thread's re-checks.
fn small_texture(address: u32) -> TextureDescriptor {
    texture(address, 64, 64, format::ABGR8888)
}

#[test]
fn a_texture_is_decoded_once_and_then_cached() {
    let mut test = Test::new();
    let wanted = small_texture(RAM_START);
    let first = test.use_texture(&wanted);
    assert!(matches!(first, Lookup::Ready(_)));
    for _ in 0..20 {
        assert_eq!(test.use_texture(&wanted), first);
    }
    assert_eq!(test.host.decodes, 1);
    assert_eq!(test.cache.bytes(), 16 * 1024);
}

/// MTX's level-select previews (2026-11-10): with the renderer off we drew
/// no frames, so `render_count` stood still while the game loaded the next
/// track's preview into the same RAM. Switched on again, the old decode
/// still counted as just verified, and the new palettes over the old
/// indices showed noise. Game frames passing without ours (more than a
/// re-check interval) make every texture due for a re-check at once.
#[test]
fn textures_are_rechecked_after_game_frames_we_did_not_draw() {
    let mut test = Test::new();
    let wanted = small_texture(RAM_START);
    let old = test.use_texture(&wanted);
    test.host.write(RAM_START + 100, 0x1234_5678);
    test.frame_number += 3 * VERIFY_INTERVAL;
    let new = test.use_texture(&wanted);
    assert!(matches!(new, Lookup::Ready(_)));
    assert_ne!(new, old, "re-checked and decoded again in the first frame after the gap");
    assert_eq!(test.host.decodes, 2);
    // A savestate load starts the frame numbers again: the same.
    test.host.write(RAM_START + 200, 0x1111_2222);
    test.frame_number = 5;
    assert_ne!(test.use_texture(&wanted), new);
    assert_eq!(test.host.decodes, 3);
    // (Ordinary frames don't re-check early: see the next test.)
}

#[test]
fn a_changed_texture_is_found_at_its_next_recheck_and_decoded_into_a_fresh_texture() {
    let mut test = Test::new();
    let wanted = small_texture(RAM_START);
    let old = test.use_texture(&wanted);
    test.host.write(RAM_START + 100, 0x1234_5678);
    // Within VERIFY_INTERVAL frames the old pixels stay (one word the
    // quick samples don't read; a new picture they find at once, see below).
    for _ in 1..VERIFY_INTERVAL {
        assert_eq!(test.use_texture(&wanted), old);
    }
    let new = test.use_texture(&wanted);
    assert_ne!(new, old, "the GPU may still read the old texture");
    assert_eq!(test.host.shows(new), test.host.data_hash(&wanted));
    assert_eq!(test.host.decodes, 2);
}

/// MTX's menus load the next screen's pictures into the same memory (rider
/// -> bike select: tiles of the old screen; level select: the old preview
/// flashing in). The capture's sample of the frame's texture data
/// (`Frame::texture_samples`) shows the new picture in the first frame that
/// draws it, not up to VERIFY_INTERVAL frames later.
#[test]
fn a_new_picture_in_the_same_memory_shows_in_the_first_frame_drawing_it() {
    let mut test = Test::new();
    let wanted = texture(RAM_START, 64, 64, format::CLUT8);
    let old = test.use_texture_captured(&wanted);
    assert_eq!(test.use_texture_captured(&wanted), old);
    load_new_picture(&mut test, 1);
    let new = test.use_texture_captured(&wanted);
    assert_ne!(new, old, "decoded again at once");
    assert_eq!(test.host.shows(new), test.host.data_hash(&wanted));
    assert_eq!(test.host.decodes, 2);
    // Then cached again: no decode while nothing changes.
    for _ in 0..2 * VERIFY_INTERVAL {
        assert_eq!(test.use_texture_captured(&wanted), new);
    }
    assert_eq!(test.host.decodes, 2);
}

/// The other way round (rider -> bike select: one frame of colourful
/// noise): the game draws the last frame of the old screen, then loads the
/// next screen's pictures into the same memory before the display looks at
/// that frame's textures. The frame was drawn with the old pixels (its
/// capture-time sample says so, and its palette is the old one): the cached
/// texture stays, the new pixels are decoded with the first frame drawing
/// them.
#[test]
fn pixels_written_after_the_frame_was_drawn_wait_for_the_next_frame() {
    let mut test = Test::new();
    let wanted = texture(RAM_START, 64, 64, format::CLUT8);
    let old = test.use_texture_captured(&wanted);
    let captured_before_the_load = staging::quick_hash(&test.host, &wanted);
    load_new_picture(&mut test, 2);
    test.cache.lookup_sample = captured_before_the_load;
    assert_eq!(test.use_texture(&wanted), old, "the frame drew the old pixels");
    assert_ne!(test.use_texture_captured(&wanted), old, "the next frame draws the new ones");
    assert_eq!(test.host.decodes, 2);
}

/// rider -> bike select, first visit ("moved on", 20 textures in
/// one frame): the frame drew picture 1, but by the time the display reads
/// the textures the game has loaded picture 2 there. Whatever we decode is
/// not what the frame showed: noticed (`shows_other_pixels`), so the
/// display leaves the frame out. The next frame, drawn with picture 2, is
/// fine.
#[test]
fn textures_rewritten_after_the_frame_was_drawn_are_noticed() {
    let mut test = Test::new();
    let wanted = texture(RAM_START, 64, 64, format::CLUT8);
    test.use_texture_captured(&wanted);
    load_new_picture(&mut test, 1);
    let drawn_with = staging::quick_hash(&test.host, &wanted);
    load_new_picture(&mut test, 2);
    test.cache.lookup_sample = drawn_with;
    test.use_texture(&wanted);
    assert!(test.cache.shows_other_pixels(&wanted), "the frame can't be drawn as the GE drew it");
    test.cache.lookup_sample = staging::quick_hash(&test.host, &wanted);
    test.use_texture(&wanted);
    assert!(!test.cache.shows_other_pixels(&wanted), "the next frame is");
    test.cache.lookup_sample = 0;
    assert!(!test.cache.shows_other_pixels(&wanted), "no capture sample: nothing to say");
}

/// Level select: the track previews are big direct-colour textures, loaded
/// into the same memory whenever the selection moves; single frames showed
/// another track's preview or a mix. They get the same capture-time check.
#[test]
fn big_textures_rewritten_after_the_frame_was_drawn_are_noticed_too() {
    let mut test = Test::new();
    let wanted = big_texture();
    test.use_texture_captured(&wanted);
    let words = (texture::data_size(&wanted).unwrap() / 4) as u32;
    let fill = |test: &mut Test, value: u32| {
        for word in 0..words {
            test.host.write(RAM_START + 4 * word, value ^ word);
        }
    };
    fill(&mut test, 0x1111_1111);
    let drawn_with = staging::quick_hash(&test.host, &wanted);
    fill(&mut test, 0x2222_2222);
    test.cache.lookup_sample = drawn_with;
    test.use_texture(&wanted);
    assert!(test.cache.shows_other_pixels(&wanted));
    test.cache.lookup_sample = staging::quick_hash(&test.host, &wanted);
    test.use_texture(&wanted);
    assert!(!test.cache.shows_other_pixels(&wanted));
}

/// MTX rider <-> bike select (2026-11-17, "graphics glitch again"): for
/// ~8 frames of the wipe, background tiles showed pieces of other pictures
/// (dirt photos, black triangles); Sony's picture clean, the captured
/// frames identical to the clean ones after them. The game loads the next
/// screen's tiles into the same RAM while the display re-checks them: the
/// staged copy we decoded caught the memory mid-load (picture 2), the
/// cached texture's quick sample was read from PSP memory a moment later
/// (picture 3, loaded meanwhile). The next frames, drawn with picture 3,
/// had capture samples equal to that quick sample, so the half-loaded
/// pixels stayed until the regular re-check VERIFY_INTERVAL frames later.
/// A cached texture's quick sample must describe the very bytes decoded.
#[test]
fn a_decode_racing_with_the_game_loading_new_pixels_is_redone_by_the_next_frame() {
    let mut test = Test::new();
    let wanted = texture(RAM_START, 64, 64, format::CLUT8);
    let old = test.use_texture_captured(&wanted);
    // The frame drew picture 2; the display's copy catches picture 2, the
    // game has loaded picture 3 by the time the copy is done.
    load_new_picture(&mut test, 2);
    let drawn_with = staging::quick_hash(&test.host, &wanted);
    let picture_2 = test.host.data_hash(&wanted);
    test.host.copies_see = Some(test.host.ram.clone());
    load_new_picture(&mut test, 3);
    test.cache.lookup_sample = drawn_with;
    let racing = test.use_texture(&wanted);
    assert_ne!(racing, old);
    assert_eq!(test.host.shows(racing), picture_2, "decoded what the copy saw");
    assert!(!test.cache.shows_other_pixels(&wanted), "which is what the frame drew");
    test.cache.lookup_sample = 0;
    test.host.copies_see = None;
    // The next frame drew picture 3: decoded at once, not VERIFY_INTERVAL
    // frames later.
    let next = test.use_texture_captured(&wanted);
    assert_eq!(test.host.shows(next), test.host.data_hash(&wanted), "picture 3, as the frame drew it");
    assert_eq!(test.host.decodes, 3);
}

/// The same race on the path where the re-check finds the old pixels: the
/// copy still sees picture 1 (its hash is the cached one: kept), the game
/// has written picture 2 when the quick sample is read. The cached texture
/// must not take picture 2's quick sample, or the frames drawn with
/// picture 2 keep showing picture 1 (rider <-> bike select, 2026-11-17).
#[test]
fn a_recheck_racing_with_the_game_loading_new_pixels_keeps_the_old_sample() {
    let mut test = Test::new();
    let wanted = texture(RAM_START, 64, 64, format::CLUT8);
    let old = test.use_texture_captured(&wanted);
    test.host.copies_see = Some(test.host.ram.clone());
    load_new_picture(&mut test, 2);
    // The frame drew picture 2; our copy still sees picture 1.
    assert_eq!(test.use_texture_captured(&wanted), old, "the copy found the cached pixels");
    test.host.copies_see = None;
    let next = test.use_texture_captured(&wanted);
    assert_ne!(next, old);
    assert_eq!(test.host.shows(next), test.host.data_hash(&wanted), "picture 2, as the frame drew it");
    assert_eq!(test.host.decodes, 2);
}

/// Every word of the 64x64 CLUT8 texture at RAM_START rewritten.
fn load_new_picture(test: &mut Test, seed: u32) {
    for word in 0..64 * 64 / 4 {
        test.host.write(RAM_START + 4 * word, 0x0101_0101u32.wrapping_mul(word % 7 + seed));
    }
}

/// World map stutter (2026-10-31): FF1 animates its water by switching
/// palettes, and with the palette in the key every map tile counted as new.
#[test]
fn index_textures_are_the_same_texture_with_another_palette() {
    let mut test = Test::new();
    let mut tile = texture(RAM_START, 32, 32, format::CLUT8);
    tile.palette_hash = 1;
    let first = test.use_texture(&tile);
    tile.palette_hash = 2;
    assert_eq!(test.use_texture(&tile), first);
    assert_eq!(test.host.decodes, 1);

    // CLUT16 is decoded to RGBA with its colours: the palette matters.
    let mut wide = texture(RAM_START + 0x10000, 32, 32, format::CLUT16);
    wide.palette_hash = 1;
    let first = test.use_texture(&wide);
    wide.palette_hash = 2;
    assert_ne!(test.use_texture(&wide), first);

    // So does it for CLUT8 with the smooth filter (decoded to RGBA).
    test.smooth = true;
    tile.palette_hash = 1;
    let smooth = test.use_texture(&tile);
    tile.palette_hash = 2;
    assert_ne!(test.use_texture(&tile), smooth);
}

/// The wide mode (God of War): palette and
/// 8888 textures of power-of-two sizes as `Wide16`, decoded with their
/// palette (so the palette is part of the key); others as before.
#[test]
fn wide_mode_widens_palette_and_8888_textures() {
    let _most = wide_max(8192);
    let mut test = Test::new();
    test.host.arena_bytes = 6 * 1024 * 1024;
    test.wide = true;
    let mut tile = texture(RAM_START, 32, 64, format::CLUT8);
    tile.palette_hash = 1;
    let Lookup::Ready(first) = test.use_texture(&tile) else { panic!() };
    assert_eq!(test.host.live[&first.handle].format, GpuFormat::Wide16);
    assert_eq!(test.host.live[&first.handle].shown_offset(), 32 * 64 * 8);
    assert_eq!(test.host.live[&first.handle].bytes(), 32 * 64 * 8 + 0x1000, "and a page for its picture of shown texels");
    tile.palette_hash = 2;
    let Lookup::Ready(second) = test.use_texture(&tile) else { panic!() };
    assert_ne!(second, first, "another palette: other colours");
    let mut nibbles = texture(RAM_START + 0x10000, 16, 16, format::CLUT4);
    nibbles.palette_hash = 3;
    let Lookup::Ready(nibbles) = test.use_texture(&nibbles) else { panic!() };
    assert_eq!(test.host.live[&nibbles.handle].format, GpuFormat::Wide16);
    let Lookup::Ready(direct) = test.use_texture(&small_texture(RAM_START + 0x20000)) else { panic!() };
    assert_eq!(test.host.live[&direct.handle].format, GpuFormat::Wide16);
    // 16-bit, sizes that aren't powers of two, mip levels: as before.
    let Lookup::Ready(sixteen) = test.use_texture(&texture(RAM_START + 0x30000, 64, 64, format::ABGR4444)) else { panic!() };
    assert_eq!(test.host.live[&sixteen.handle].format, GpuFormat::Abgr4444);
    let Lookup::Ready(odd) = test.use_texture(&texture(RAM_START + 0x40000, 48, 64, format::CLUT8)) else { panic!() };
    assert_eq!(test.host.live[&odd.handle].format, GpuFormat::Palette8);
    let mut levels = texture(RAM_START + 0x50000, 64, 64, format::CLUT8);
    levels.flags = 1 << crate::frame::texture_flags::LEVELS_SHIFT;
    assert!(!gpu::wide_texture(&levels));
    // Bigger than WIDE_MAX: as before.
    let Lookup::Ready(big) = test.use_texture(&texture(RAM_START + 0x60000, 256, 128, format::CLUT8)) else { panic!() };
    assert_eq!(test.host.live[&big.handle].format, GpuFormat::Palette8);
}

/// The GPU crash of 2026-11-26 ("GPU Driver detects GPU Crash", twice at the
/// same scene of the lab test debug/lab/gather74, combination 12): the gather
/// twin of the opaque textured program (nativeres_textured_pspgather_f)
/// drawing a 64 x 64 strided view, no mip levels, of a 128 x 64 block. The
/// texture unit does not apply a strided texture's stride to a gather: it
/// reads other memory. Such a texture must never be gathered, whatever else
/// is true of it.
#[test]
fn gpu_crash_gather_of_a_strided_view() {
    // The crashing input: the view as the lab made it (not marked as a target's).
    assert!(!gpu::gather_texture(64, 64, 0, true, false));
    // As the renderer makes them: views of parts of its targets.
    assert!(!gpu::gather_texture(64, 64, 0, true, true));
    assert!(!gpu::gather_texture(256, 256, 0, true, true));
    // A view of a target is kept off the gather even if it were not strided.
    assert!(!gpu::gather_texture(64, 64, 0, false, true));
}

#[test]
fn gather_textures_are_whole_power_of_two_textures_without_levels() {
    assert!(gpu::gather_texture(64, 64, 0, false, false));
    assert!(gpu::gather_texture(128, 32, 1, false, false));
    assert!(gpu::gather_texture(512, 512, 0, false, false));
    // Sizes that are no powers of two, mip levels.
    assert!(!gpu::gather_texture(48, 64, 0, false, false));
    assert!(!gpu::gather_texture(64, 480, 0, false, false));
    assert!(!gpu::gather_texture(64, 64, 2, false, false));
    assert!(!gpu::gather_texture(64, 64, 7, false, false));
}

/// By default no decoded texture is widened, however small: every one a game
/// of the PSP-depth set can have in that mode is one a gather can read, but
/// for sizes that are no powers of two and mip levels, which take the point
/// samples of a program with the centre texels (vita draw.rs: the GE_WIDE
/// ones, without them, draw copies of our targets only).
#[test]
fn no_decoded_texture_is_wide_by_default() {
    let _most = wide_max(WIDE_MAX_TEXELS);
    let mut test = Test::new();
    test.host.arena_bytes = 6 * 1024 * 1024;
    test.wide = true;
    let formats = [
        (format::CLUT4, GpuFormat::Palette8),
        (format::CLUT8, GpuFormat::Palette8),
        (format::ABGR8888, GpuFormat::Rgba8888),
        (format::BGR5650, GpuFormat::Bgr565),
        (format::ABGR5551, GpuFormat::Abgr1555),
        (format::ABGR4444, GpuFormat::Abgr4444),
    ];
    for (i, (psp, gpu)) in formats.into_iter().enumerate() {
        for (j, side) in [8u16, 32, 64, 128].into_iter().enumerate() {
            let wanted = texture(RAM_START + (i * 4 + j) as u32 * 0x1_0000, side, side, psp);
            let Lookup::Ready(made) = test.use_texture(&wanted) else { panic!() };
            let shape = test.host.live[&made.handle];
            assert_eq!(shape.format, gpu, "{side} texels of format {psp}");
            assert!(gpu::gather_texture(shape.width as u32, shape.height as u32, shape.levels as u32, false, false));
        }
    }
}

/// Wide textures only while the arena keeps WIDE_ARENA_RESERVE free; then
/// the next ones stay palette textures, and without an arena none is wide.
#[test]
fn wide_textures_leave_room_in_the_arena() {
    let _most = wide_max(8192);
    let mut test = Test::new();
    // (Each with its picture of shown texels, a byte a texel.)
    test.host.arena_bytes = WIDE_ARENA_RESERVE + 3 * 64 * 128 * 9;
    test.wide = true;
    let formats: Vec<GpuFormat> = (0..5)
        .map(|i| {
            let Lookup::Ready(made) = test.use_texture(&texture(RAM_START + i * 0x10000, 64, 128, format::CLUT8)) else { panic!() };
            test.host.live[&made.handle].format
        })
        .collect();
    assert_eq!(formats[..3], [GpuFormat::Wide16; 3]);
    assert_eq!(formats[3..], [GpuFormat::Palette8; 2]);

    let mut test = Test::new();
    test.wide = true;
    let Lookup::Ready(made) = test.use_texture(&texture(RAM_START, 64, 64, format::CLUT8)) else { panic!() };
    assert_eq!(test.host.live[&made.handle].format, GpuFormat::Palette8, "no arena: no wide textures");
}

/// The host's reservation in the arena: none before the arena exists, then
/// pages no texture gets, counted out of the wide textures' room.
#[test]
fn host_reservations_come_out_of_the_arena() {
    let mut test = Test::new();
    test.host.arena_bytes = 64 * 4096;
    assert_eq!(test.cache.reserve_arena(4096), None, "no arena before the first frame");
    test.idle_frames(1);
    let reserved = test.cache.reserve_arena(60 * 4096).unwrap();
    assert_eq!(test.cache.reserve_arena(8 * 4096), None, "only 4 pages left");
    // Textures get only the pages outside the reservation.
    let Lookup::Ready(made) = test.use_texture(&texture(RAM_START, 64, 64, format::CLUT8)) else { panic!() };
    let offset = test.host.in_arena[&made.handle];
    let bytes = test.host.live[&made.handle].bytes();
    assert!(offset + bytes <= reserved || offset >= reserved + 60 * 4096, "texture inside the reservation");
}

/// A texture kept as a palette texture for lack of room is widened once
/// the arena has room again, at most WIDE_UPGRADES_PER_FRAME a frame.
#[test]
fn textures_kept_for_lack_of_room_are_widened_later() {
    let _most = wide_max(8192);
    let mut test = Test::new();
    // Room for four wide ones beside the reserve and the palette textures.
    // (Each with its picture of shown texels, a byte a texel.)
    test.host.arena_bytes = WIDE_ARENA_RESERVE + 4 * 64 * 128 * 9 + 48 * 1024;
    test.wide = true;
    let tiles: Vec<TextureDescriptor> = (0..8).map(|i| texture(RAM_START + i * 0x10000, 64, 128, format::CLUT8)).collect();
    let formats = |test: &mut Test, tiles: &[TextureDescriptor]| -> Vec<GpuFormat> {
        test.frame(tiles)
            .iter()
            .map(|lookup| match lookup {
                Lookup::Ready(made) => test.host.live[&made.handle].format,
                _ => panic!(),
            })
            .collect()
    };
    let first = formats(&mut test, &tiles);
    assert_eq!(first[..4], [GpuFormat::Wide16; 4]);
    assert_eq!(first[4..], [GpuFormat::Palette8; 4]);
    // The first half no longer used: once the arena lets them go, the
    // others are widened, at most WIDE_UPGRADES_PER_FRAME a frame, also
    // past the deadline (God of War's loop always is), never waited for.
    test.late_us = TEXTURE_DEADLINE_US as u64 + 1_000;
    let mut wide_before = 0;
    for _ in 0..ARENA_IDLE_FRAMES + RETIRE_FRAMES + 8 {
        let decodes = test.host.decodes;
        let now = formats(&mut test, &tiles[4..]);
        let wide = now.iter().filter(|&&f| f == GpuFormat::Wide16).count();
        assert!(wide - wide_before <= WIDE_UPGRADES_PER_FRAME as usize && (test.host.decodes - decodes) as usize == wide - wide_before);
        wide_before = wide;
    }
    assert_eq!(formats(&mut test, &tiles[4..]), [GpuFormat::Wide16; 4]);
}

/// A wide palette texture is as opaque as its palette table would be on
/// the display side (`find_palettes`): worked out from the palette when
/// decoded, so draws choose the same programs as with the palette texture.
#[test]
fn wide_palette_textures_are_opaque_as_their_palette() {
    let _most = wide_max(8192);
    let mut test = Test::new();
    test.host.arena_bytes = 6 * 1024 * 1024;
    test.wide = true;
    test.frame(&[]);
    let mut tile = texture(RAM_START, 32, 32, format::CLUT4);
    tile.clut_format = 3 | 0xFF << 8; // 8888 entries
    tile.palette_word_count = 16;
    tile.palette_hash = 1;
    let opaque: Vec<u32> = (0..16).map(|i| 0xFF00_0000 | i * 0x0101).collect();
    let Lookup::Ready(made) = test.cache.texture_for(&mut test.host, &mut test.staging, &opaque, &tile) else { panic!() };
    assert_eq!(test.host.live[&made.handle].format, GpuFormat::Wide16);
    assert_eq!(test.cache.last_opaque_rows, texture::ALL_ROWS_OPAQUE);
    let mut see_through = opaque.clone();
    see_through[7] &= 0x00FF_FFFF;
    tile.palette_hash = 2;
    test.cache.texture_for(&mut test.host, &mut test.staging, &see_through, &tile);
    assert_eq!(test.cache.last_opaque_rows, 0);
}

/// A palette with transparent entries: opaque as long as no texel uses one
/// (Need for Speed Underground Rivals' sky), with that palette only, and
/// looked at again when the pixels change.
#[test]
fn a_palette_texture_is_opaque_when_no_texel_uses_a_transparent_entry() {
    let mut test = Test::new();
    let mut sky = texture(RAM_START, 32, 32, format::CLUT8);
    sky.clut_format = 3 | 0xFF << 8; // 8888 entries
    sky.palette_word_count = 256;
    sky.palette_hash = 1;
    for word in 0..32 * 32 / 4 {
        test.host.write(RAM_START + 4 * word, 0x0102_0304);
    }
    let palette = |transparent: usize| (0..256).map(|i| if i == transparent { 0x0000_00FF } else { 0xFF00_0000 | i as u32 }).collect::<Vec<u32>>();
    let mut opaque_rows = |test: &mut Test, sky: &TextureDescriptor, palette: &[u32]| {
        test.frame(&[]);
        let start = FrameStart {
            frame_number: 0,
            render_count: test.cache.render_count,
            smooth: false,
            wide: false,
            trace_address: 0,
            loop_start_us: 0,
            render_targets: [0; MAX_RENDER_TARGETS],
        };
        let levels = crate::frame::TextureLevels::default();
        let lookup = test.cache.look_up_one(&mut test.host, &mut test.staging, palette, &[*sky], sky, &levels, (0, 0), TextureCopy::NONE, 0, &start, None);
        assert!(matches!(lookup, Lookup::Ready(_)));
        test.cache.opaque_rows(0)
    };
    assert_eq!(opaque_rows(&mut test, &sky, &palette(200)), texture::ALL_ROWS_OPAQUE);
    assert_eq!(opaque_rows(&mut test, &sky, &palette(200)), texture::ALL_ROWS_OPAQUE, "from the cache");
    // The same pixels with another palette: not known, whatever it holds.
    sky.palette_hash = 2;
    assert_eq!(opaque_rows(&mut test, &sky, &palette(3)), 0);
    sky.palette_hash = 1;
    assert_eq!(opaque_rows(&mut test, &sky, &palette(200)), texture::ALL_ROWS_OPAQUE);
    // A texel that uses the transparent entry.
    let mut other = TextureDescriptor { address: RAM_START + 0x10000, ..sky };
    other.palette_hash = 3;
    test.host.write(RAM_START + 0x10000 + 1020, 0x00C8_0000); // index 200 in the last row
    assert_eq!(opaque_rows(&mut test, &other, &palette(200)), 0);
}

#[test]
fn switching_the_wide_mode_decodes_again() {
    let _most = wide_max(8192);
    let mut test = Test::new();
    test.host.arena_bytes = 6 * 1024 * 1024;
    let tile = texture(RAM_START, 32, 32, format::CLUT8);
    let Lookup::Ready(narrow) = test.use_texture(&tile) else { panic!() };
    assert_eq!(test.host.live[&narrow.handle].format, GpuFormat::Palette8);
    test.wide = true;
    let Lookup::Ready(wide) = test.use_texture(&tile) else { panic!() };
    assert_eq!(test.host.live[&wide.handle].format, GpuFormat::Wide16);
    test.wide = false;
    let Lookup::Ready(back) = test.use_texture(&tile) else { panic!() };
    assert_eq!(test.host.live[&back.handle].format, GpuFormat::Palette8);
    assert_eq!(test.host.decodes, 3);
}

#[test]
fn a_filter_change_decodes_again() {
    let mut test = Test::new();
    let tile = texture(RAM_START, 32, 32, format::CLUT8);
    test.use_texture(&tile);
    test.smooth = true;
    let Lookup::Ready(smooth) = test.use_texture(&tile) else { panic!() };
    assert_eq!(test.host.live[&smooth.handle].format, GpuFormat::Rgba8888);
    assert_eq!(test.host.decodes, 2);
}

#[test]
fn a_replaced_texture_is_reused_only_once_the_gpu_is_done_with_it() {
    let mut test = Test::new();
    let a = small_texture(RAM_START);
    let b = small_texture(RAM_START + 0x10000);
    let c = small_texture(RAM_START + 0x20000);
    let Lookup::Ready(old) = test.use_texture(&a) else { panic!() };
    test.host.write(RAM_START, 1);
    test.idle_frames(VERIFY_INTERVAL);
    test.use_texture(&a); // re-checked: decoded into a fresh texture, `old` retired
    assert_eq!(test.host.creates, 2);
    // The next frame: `old` may still be on the GPU, so `b` gets a new one.
    let Lookup::Ready(for_b) = test.use_texture(&b) else { panic!() };
    assert_ne!(for_b, old);
    assert_eq!(test.host.creates, 3);
    test.idle_frames(RETIRE_FRAMES);
    let Lookup::Ready(for_c) = test.use_texture(&c) else { panic!() };
    assert_eq!(for_c, old, "same size, retired long enough: reused");
    assert_eq!(test.host.creates, 3);
}

#[test]
fn retired_textures_nobody_reuses_are_freed() {
    let mut test = Test::new();
    let a = small_texture(RAM_START);
    test.use_texture(&a);
    test.host.write(RAM_START, 1);
    test.idle_frames(VERIFY_INTERVAL);
    test.use_texture(&a);
    assert_eq!(test.host.live.len(), 2);
    test.idle_frames(RETIRE_FRAMES + SPARE_FRAMES);
    assert_eq!(test.host.live.len(), 1);
    assert_eq!(test.cache.bytes(), 16 * 1024);
}

/// Over budget, the least recently used textures go first.
#[test]
fn the_budget_evicts_the_least_recently_used() {
    let mut test = Test::new();
    // 512x512 ABGR8888: 1 MiB each, 20 of them (budget 16 MiB).
    let big: Vec<TextureDescriptor> = (0..20u32).map(|i| texture(RAM_START + i * 0x1000, 512, 512, format::ABGR8888)).collect();
    // (They overlap in memory; each one's first word makes it new.)
    for (i, wanted) in big.iter().enumerate() {
        test.host.write(wanted.address, i as u32 + 1);
        test.use_texture(wanted);
        test.idle_frames(RETIRE_FRAMES); // retired ones can be freed
    }
    assert!(test.cache.bytes() <= BUDGET_BYTES, "{} bytes", test.cache.bytes());
    let decodes = test.host.decodes;
    test.use_texture(&big[19]);
    assert_eq!(test.host.decodes, decodes, "the newest is still cached");
    test.use_texture(&big[0]);
    assert_eq!(test.host.decodes, decodes + 1, "the oldest was evicted");
}

/// Prologue lightning (2026-10-31): a VRAM texture unused for a while was
/// drawn from its old copy while the plugin was still copying the new one.
#[test]
fn a_vram_texture_unused_for_a_while_waits_for_its_copy() {
    let mut test = Test::new();
    let bolt = texture(VRAM_START + 0x10_0000, 64, 64, format::CLUT8);
    let old = test.use_texture(&bolt);
    test.idle_frames(VERIFY_INTERVAL + 1);
    // Meanwhile its range was dropped from the requests; the game wrote new
    // pixels and the range is asked for again: the copy is pending.
    test.host.write(bolt.address, 0xABCD);
    test.host.vram.generation += 1;
    assert_eq!(test.use_texture(&bolt), Lookup::Waiting);
    test.host.vram.copied_generation = test.host.vram.generation;
    let new = test.use_texture(&bolt);
    assert_ne!(new, old);
    assert_eq!(test.host.shows(new), test.host.data_hash(&bolt));
}

/// The fog as Final Fantasy's menu closes (filmed 2026-12-20, 1 of 12): its
/// two layers come back each where the other was, beside a tile set that uses
/// the frame's budget up. Both have to be the new ones at once.
#[test]
fn small_vram_textures_coming_back_are_rechecked_past_the_budget() {
    let mut test = Test::new();
    let tiles = texture(VRAM_START + 0x10_0000, 512, 256, format::CLUT8);
    let fog = [0x1D_C800, 0x1D_E800].map(|offset| texture(VRAM_START + offset, 128, 128, format::CLUT4));
    let field = [tiles, fog[0], fog[1]];
    test.host.write(fog[0].address, 0x1111);
    test.host.write(fog[1].address, 0x2222);
    test.frame(&field);
    test.idle_frames(VERIFY_INTERVAL + 1);
    test.host.write(fog[0].address, 0x2222);
    test.host.write(fog[1].address, 0x1111);
    test.host.vram.generation += 1;
    assert_eq!(test.frame(&field)[1..], [Lookup::Waiting; 2]);
    test.host.vram.copied_generation = test.host.vram.generation;
    let lookups = test.frame(&field);
    for (lookup, fog) in lookups[1..].iter().zip(&fog) {
        assert_eq!(test.host.shows(*lookup), test.host.data_hash(fog));
    }
    assert_eq!(test.cache.take_stats().returned_checks, 2);
    // In use again, they keep to the budget and the interval.
    test.frame(&field);
    assert_eq!(test.cache.take_stats().returned_checks, 0);
}

/// Phantasy Star Portable's character creator builds the character anew three
/// times at each step of an option, each time in the next of three places in
/// RAM, and ends in the first one, drawn two frames before. The faces' 64x64
/// index textures differ in 100 to 2000 bytes, never in a word the quick
/// sample reads: the old face was drawn with the new one's palette until the
/// next re-check (filmed 2026-12-22).
#[test]
fn a_texture_rewritten_while_other_places_were_drawn_shows_its_new_pixels() {
    let mut test = Test::new();
    let places = [0x40_0000, 0x40_8500, 0x40_C200].map(|offset| texture(RAM_START + offset / 2, 64, 64, format::CLUT8));
    for _ in 0..3 {
        test.use_texture_captured(&places[0]);
    }
    let face = |test: &mut Test, place: &TextureDescriptor| {
        let sample = quick_hash(&test.host, place);
        for word in 1..27 {
            test.host.write(place.address + 4 * word, 0xB8B9_BAB0 + word);
        }
        assert_eq!(quick_hash(&test.host, place), sample, "a change the sample misses");
    };
    for place in [1, 2, 0] {
        face(&mut test, &places[place]);
        let lookup = test.use_texture_captured(&places[place]);
        assert_eq!(test.host.shows(lookup), test.host.data_hash(&places[place]), "place {place}");
    }
    // Drawn in every frame again, it keeps to the interval (after the one
    // check that finds it no longer changing).
    test.use_texture_captured(&places[0]);
    test.cache.take_stats();
    test.use_texture_captured(&places[0]);
    assert_eq!(test.cache.take_stats().hashed_bytes, 0);
}

/// Textures of a 3D scene come and go all the time: those coming back are
/// re-checked up to `RETURNED_BYTES_PER_FRAME` a frame, not all of them.
#[test]
fn ram_textures_coming_back_are_rechecked_within_their_own_budget() {
    let mut test = Test::new();
    let scene: Vec<_> = (0..24).map(|k| texture(RAM_START + 0x8000 * k, 128, 128, format::CLUT8)).collect();
    test.frame(&scene);
    test.idle_frames(1);
    test.cache.take_stats();
    test.frame(&scene);
    assert_eq!(test.cache.take_stats().hashed_bytes, RETURNED_BYTES_PER_FRAME as u64);
}

/// The same past the deadline: a frame that waited for the plugin's copy
/// looks them up late.
#[test]
fn a_small_vram_texture_coming_back_is_rechecked_past_the_deadline() {
    let mut test = Test::new();
    let fog = texture(VRAM_START + 0x1D_C800, 128, 128, format::CLUT4);
    test.use_texture(&fog);
    test.idle_frames(VERIFY_INTERVAL + 1);
    test.host.write(fog.address, 0xABCD);
    test.late_us = TEXTURE_DEADLINE_US as u64 + 1;
    let lookup = test.use_texture(&fog);
    assert_eq!(test.host.shows(lookup), test.host.data_hash(&fog));
}

#[test]
fn a_vram_texture_used_recently_stays_while_a_copy_is_pending() {
    let mut test = Test::new();
    let tile = texture(VRAM_START, 64, 64, format::CLUT8);
    let old = test.use_texture(&tile);
    test.host.vram.generation += 1;
    for _ in 0..20 {
        assert_eq!(test.use_texture(&tile), old, "no re-check while the copy is pending");
    }
    // New VRAM textures wait for the copy.
    assert_eq!(test.use_texture(&texture(VRAM_START + 0x8000, 64, 64, format::CLUT8)), Lookup::Waiting);
}

/// NFS's race (2026-12-12): other textures' requests were on their way in
/// nearly every frame, and textures whose copy had been there all along
/// waited for them: Sony's picture flickered in.
#[test]
fn a_vram_texture_waits_for_its_own_copy_only() {
    let mut test = Test::new();
    let sign = texture(VRAM_START + 0x10_0000, 64, 64, format::CLUT8);
    let first = test.use_texture(&sign);
    test.idle_frames(VERIFY_INTERVAL + 1);
    test.host.vram.generation += 1; // another texture's request
    assert_eq!(test.use_texture(&sign), Lookup::Waiting, "nothing known about its blocks");
    test.host.vram_copied.push(sign.address);
    assert_eq!(test.use_texture(&sign), first);
    // New pixels are found meanwhile, and a texture first seen now is decoded.
    test.host.write(sign.address, 0xABCD);
    test.idle_frames(VERIFY_INTERVAL + 1);
    let again = test.use_texture(&sign);
    assert_eq!(test.host.shows(again), test.host.data_hash(&sign));
    let new = texture(VRAM_START + 0x8000, 64, 64, format::CLUT8);
    assert_eq!(test.use_texture(&new), Lookup::Waiting);
    test.host.vram_copied.push(new.address);
    assert_ne!(test.use_texture(&new), Lookup::Waiting);
}

/// Menu close (2026-10-30): FF1 loads the field's tiles into VRAM where the
/// menu's graphics were; the plugin reports changed blocks and our VRAM
/// textures are re-checked at once instead of up to 8 frames later.
#[test]
fn changed_vram_blocks_make_vram_textures_recheck_at_once() {
    let mut test = Test::new();
    let tile = texture(VRAM_START, 64, 64, format::CLUT8);
    let in_ram = texture(RAM_START, 64, 64, format::CLUT8);
    test.frame(&[tile, in_ram]);
    test.host.write(tile.address, 7);
    test.host.write(in_ram.address, 7);
    test.host.vram.changes += 3;
    let lookups = test.frame(&[tile, in_ram]);
    assert_eq!(test.host.shows(lookups[0]), test.host.data_hash(&tile), "VRAM texture re-checked");
    assert_ne!(test.host.shows(lookups[1]), test.host.data_hash(&in_ram), "RAM texture waits for its interval");
}

/// Volatile textures (FF1's battle intro): after the data stops changing,
/// the texture must stop being decoded. An unhashed decode used to reset
/// the remembered hash to 0, so the check never found the data unchanged.
#[test]
fn a_volatile_texture_stops_decoding_once_its_data_stays_the_same() {
    let mut test = Test::new();
    let wanted = small_texture(RAM_START);
    for frame in 0..40 {
        test.host.write(RAM_START, frame + 1); // changes every frame
        test.use_texture(&wanted);
    }
    assert!(test.host.decodes > 20, "decoded {} times", test.host.decodes);
    let still = test.host.data_hash(&wanted);
    for _ in 0..12 {
        test.use_texture(&wanted);
    }
    let decodes = test.host.decodes;
    for _ in 0..30 {
        let shown = test.use_texture(&wanted);
        assert_eq!(test.host.shows(shown), still);
    }
    assert_eq!(test.host.decodes, decodes, "still decoding a texture that no longer changes");
}

#[test]
fn rechecks_share_a_budget_per_frame() {
    let mut test = Test::new();
    // 16 textures of 16 KiB: 256 KiB, twice the re-check budget.
    let textures: Vec<TextureDescriptor> = (0..16u32).map(|i| small_texture(RAM_START + i * 0x4000)).collect();
    test.frame(&textures);
    for wanted in &textures {
        test.host.write(wanted.address, 9);
    }
    test.idle_frames(VERIFY_INTERVAL - 1);
    let decodes = test.host.decodes;
    test.frame(&textures);
    // (The idle frames made them due, and textures coming back too.)
    assert_eq!(test.host.decodes - decodes, (VERIFY_BYTES_PER_FRAME + RETURNED_BYTES_PER_FRAME) / (16 * 1024));
    test.frame(&textures);
    assert_eq!(test.host.decodes - decodes, 16, "the rest in the next frame");
}

/// FF1's battle start: ~25 new textures in one frame. Past the deadline new
/// textures wait (the frame isn't drawn), but at most MAX_DEFERRED_FRAMES
/// frames in a row.
#[test]
fn past_the_deadline_new_textures_wait_a_few_frames_at_most() {
    let mut test = Test::new();
    let textures: Vec<_> = (0..MAX_DEFERRED_FRAMES + 3).map(|i| small_texture(RAM_START + 0x1000 * i)).collect();
    test.host.decode_us = TEXTURE_DEADLINE_US as u64 + 1; // one decode uses the time up
    for frame in 0..MAX_DEFERRED_FRAMES {
        let waiting = test.frame(&textures).iter().filter(|&&lookup| lookup == Lookup::Waiting).count();
        assert_eq!(waiting, textures.len() - 1 - frame as usize, "one more each frame");
    }
    assert!(!test.frame(&textures).contains(&Lookup::Waiting), "then all of them");
}

/// NFS's race (2026-12-12): the loop waits for the GPU and gets to the
/// textures 40-90 ms after its start, the refresh long missed. A new
/// texture (~50 us of work) waited for the next frame all the same, and
/// Sony's picture was shown meanwhile.
#[test]
fn texture_work_that_begins_late_has_its_own_time() {
    let mut test = Test::new();
    let textures: Vec<_> = (0..25).map(|i| small_texture(RAM_START + 0x1000 * i)).collect();
    test.late_us = 60_000;
    test.host.decode_us = 1_000;
    assert_ne!(test.use_texture(&textures[0]), Lookup::Waiting);
    // Not without end: FF1's 25 at once still spread over two frames.
    let waiting = test.frame(&textures).iter().filter(|&&lookup| lookup == Lookup::Waiting).count();
    assert_eq!(waiting, 25 - 1 - 13);
    assert!(!test.frame(&textures).contains(&Lookup::Waiting));
}

/// A texture that failed for lack of memory is not tried again every frame,
/// but after RETRY_FAILED_FRAMES (MTX's HUD stayed missing for good when it
/// was never retried); with changed data at once.
#[test]
fn a_texture_that_failed_for_memory_is_retried_later() {
    let mut test = Test::new();
    let wanted = small_texture(RAM_START);
    test.host.memory = 0; // no memory for it
    assert_eq!(test.use_texture(&wanted), Lookup::Unavailable);
    assert!(test.host.log.contains("out of texture memory"));
    test.host.memory = FREE_MEMORY;
    assert_eq!(test.use_texture(&wanted), Lookup::Unavailable, "same data: not retried at once");
    test.idle_frames(RETRY_FAILED_FRAMES);
    assert!(matches!(test.use_texture(&wanted), Lookup::Ready(_)), "tried again later");

    let other = small_texture(RAM_START + 0x1000);
    test.host.memory = 0;
    assert_eq!(test.use_texture(&other), Lookup::Unavailable);
    test.host.memory = FREE_MEMORY;
    test.host.write(RAM_START + 0x1000, 5);
    assert!(matches!(test.use_texture(&other), Lookup::Ready(_)), "changed data: at once");
}

/// A texture with mip levels (menu "NativeRes Distant Textures") becomes
/// one GPU texture with all its levels, each staged from its own address
/// and decoded into its level; its memory counts every level.
#[test]
fn a_texture_with_mip_levels_decodes_every_level() {
    use crate::frame::{texture_flags, TextureLevels};
    let mut test = Test::new();
    let mut wanted = small_texture(RAM_START);
    wanted.flags |= 2 << texture_flags::LEVELS_SHIFT; // levels 0, 1, 2
    let mut levels = TextureLevels::default();
    let mut address = RAM_START;
    for (level, log2) in [6u8, 5, 4].into_iter().enumerate() {
        levels.address[level] = address;
        levels.buffer_width[level] = 1 << log2;
        levels.log2_size[level] = log2 | (log2 << 4);
        address += (1u32 << log2) * (1 << log2) * 4;
    }
    test.cache.lookup_levels = levels;
    let Lookup::Ready(texture) = test.use_texture(&wanted) else { panic!("decoded") };
    assert_eq!(test.host.decoded_levels, [(texture.handle, 0), (texture.handle, 1), (texture.handle, 2)]);
    let shape = test.host.live[&texture.handle];
    assert_eq!(shape.levels, 3);
    assert_eq!(shape.bytes(), ((64 * 64 + 32 * 32 + 16 * 16) * 4u32).div_ceil(0x1000) * 0x1000);
}

/// 256x256 ABGR8888: 256 KiB, big enough for samples and the worker.
fn big_texture() -> TextureDescriptor {
    texture(RAM_START, 256, 256, format::ABGR8888)
}

#[test]
fn a_big_texture_change_shows_in_its_samples_at_the_next_use() {
    let mut test = Test::new();
    test.host.worker = true;
    let rays = big_texture();
    test.use_texture(&rays);
    test.host.write(RAM_START, 0x55); // the first sampled word
    let shown = test.use_texture(&rays);
    assert_eq!(test.host.shows(shown), test.host.data_hash(&rays));
}

/// 512x512 CLUT8: 256 KiB of indices, Kenka Bancho's cloud wipe mask.
fn big_palette_texture() -> TextureDescriptor {
    texture(RAM_START, 512, 512, format::CLUT8)
}

#[test]
fn a_big_palette_texture_change_shows_in_its_samples_at_the_next_use() {
    let mut test = Test::new();
    test.host.worker = true;
    let mask = big_palette_texture();
    test.use_texture_captured(&mask);
    // The first word: sampled by `sample_hash`, not by the capture's
    // quick sample.
    assert!(!texture::quick_sample_positions(&mask).unwrap().contains(&0));
    test.host.write(RAM_START, 0x55);
    let shown = test.use_texture_captured(&mask);
    assert_eq!(test.host.shows(shown), test.host.data_hash(&mask));
}

/// Kenka Bancho's whiteout after the train (2026-11-28): the game rewrites
/// a 512x512 CLUT8 cloud mask (and its palette) every frame. Its index
/// data was checked only by the capture's 8 sampled words, which missed
/// the rewrites: frames 2-13 of the wipe drew the first frame's mask under
/// the current palette, the hole jumped back and forth, until the 8-frame
/// re-check found it.
#[test]
fn a_palette_texture_rewritten_every_frame_is_never_drawn_stale() {
    let mut test = Test::new();
    test.host.worker = true;
    let mask = big_palette_texture();
    test.use_texture_captured(&mask);
    let quick = texture::quick_sample_positions(&mask).unwrap();
    for frame in 1..=12u32 {
        // Words the capture's samples don't read: in each KiB the one
        // `sample_hash` reads (its column moves 68 bytes a KiB).
        for kib in 0..64 {
            let offset = kib * 1024 + (kib * 68) % 1024;
            assert!(!quick.contains(&((offset / 4) as usize)));
            test.host.write(RAM_START + offset, frame * 0x0101_0101 + kib);
        }
        let shown = test.use_texture_captured(&mask);
        assert_eq!(test.host.shows(shown), test.host.data_hash(&mask), "frame {frame} of the wipe");
    }
}

/// Final Fantasy's map tiles (512 x 512 CLUT8 in VRAM), and the battle
/// start's light rays, 128 KiB loaded over them.
fn vram_tiles() -> TextureDescriptor {
    texture(VRAM_START + 0x17_4000, 512, 512, format::CLUT8)
}

fn load_rays(test: &mut Test, seed: u32) {
    for word in 0..128 * 1024 / 4 {
        test.host.write(vram_tiles().address + 4 * word, seed.wrapping_mul(0x9E37_79B9) ^ word.wrapping_mul(0x0101_0107));
    }
}

/// `drawn_sample` of a texture as its data is now.
fn drawn_now(test: &Test, wanted: &TextureDescriptor) -> u32 {
    let size = texture::data_size(wanted).unwrap();
    let words = test.host.psp_words(wanted.address, size).unwrap();
    staging::drawn_sample(wanted, &mut |positions, out| {
        out.iter_mut().zip(positions).for_each(|(word, &position)| *word = words[position]);
        true
    })
}

/// A frame whose capture took `sample` of the texture.
fn use_drawn(test: &mut Test, wanted: &TextureDescriptor, sample: u32) -> Lookup {
    test.cache.lookup_sample = sample;
    let lookup = test.use_texture(wanted);
    test.cache.lookup_sample = 0;
    lookup
}

/// Final Fantasy's battle start (2026-12-19): the last field frame's floor
/// and walls were a frame of noise in 5 of 6 battles. The game loads the
/// rays over the tiles once the GE drew that frame, before the display looks
/// up its textures.
#[test]
fn vram_tiles_rewritten_after_the_frame_was_drawn_stay_as_drawn() {
    let mut test = Test::new();
    let tiles = vram_tiles();
    load_rays(&mut test, 1); // (any first picture)
    let field = test.host.data_hash(&tiles);
    let drawn = drawn_now(&test, &tiles);
    for _ in 0..3 {
        use_drawn(&mut test, &tiles, drawn);
    }
    load_rays(&mut test, 2);
    test.host.vram.changes += 128;
    let last = use_drawn(&mut test, &tiles, drawn);
    assert_eq!(test.host.shows(last), field, "the last field frame, as the GE drew it");
    // A frame drawn with the new pixels shows them at once.
    let drawn = drawn_now(&test, &tiles);
    let next = use_drawn(&mut test, &tiles, drawn);
    assert_eq!(test.host.shows(next), test.host.data_hash(&tiles));
}

/// Kenka Bancho's way (`a_palette_texture_rewritten_every_frame_is_never_drawn_stale`)
/// in VRAM: a texture drawn with new pixels is never kept.
#[test]
fn a_big_vram_texture_rewritten_before_the_frame_is_decoded() {
    let mut test = Test::new();
    let tiles = vram_tiles();
    for frame in 0..6 {
        load_rays(&mut test, frame);
        let drawn = drawn_now(&test, &tiles);
        let shown = use_drawn(&mut test, &tiles, drawn);
        assert_eq!(test.host.shows(shown), test.host.data_hash(&tiles), "frame {frame}");
    }
}

/// Not used lately: its range isn't checked at the enqueue, the capture may
/// have sampled an old copy. Decoded from what is there now.
#[test]
fn a_vram_texture_back_after_a_pause_is_decoded() {
    let mut test = Test::new();
    let tiles = vram_tiles();
    load_rays(&mut test, 1);
    let drawn = drawn_now(&test, &tiles);
    use_drawn(&mut test, &tiles, drawn);
    test.idle_frames(3);
    load_rays(&mut test, 2);
    let shown = use_drawn(&mut test, &tiles, drawn);
    assert_eq!(test.host.shows(shown), test.host.data_hash(&tiles));
}

/// Final Fantasy's field draws its fog and light from small VRAM textures
/// (64x64 and 128x128 CLUT4 at 041dc000 and after it), its menu's four
/// crystals are 256x64 CLUT8 ones at 04174000: when the menu closes, the
/// field's tiles are loaded over them once the GE drew its last frame, which
/// then could show without crystals. All are under `BACKGROUND_MIN_BYTES`.
fn small_vram_textures() -> [TextureDescriptor; 4] {
    KEEP_DRAWN_SMALL.store(true, Ordering::Relaxed); // (off by default)
    [
        texture(VRAM_START + 0x1D_C000, 64, 64, format::CLUT4),
        TextureDescriptor { swizzled: 1, ..texture(VRAM_START + 0x17_4000, 256, 64, format::CLUT8) },
        texture(VRAM_START + 0x15_4000, 16, 1, format::CLUT4), // (two words)
        TextureDescriptor { buffer_width: 512, ..texture(VRAM_START + 0x10_0000, 32, 32, format::CLUT8) }, // a window into a sheet
    ]
}

/// The game loads another picture over all the texture's bytes.
fn load_over(test: &mut Test, wanted: &TextureDescriptor, seed: u32) {
    for word in 0..texture::data_size(wanted).unwrap() / 4 {
        test.host.write(wanted.address + 4 * word, seed.wrapping_mul(0x9E37_79B9) ^ word.wrapping_mul(0x0101_0107));
    }
    test.host.vram.changes += 1;
}

/// As `vram_tiles_rewritten_after_the_frame_was_drawn_stay_as_drawn`, for
/// textures under 64 KiB, which had no capture sample.
#[test]
fn small_vram_textures_rewritten_after_the_frame_was_drawn_stay_as_drawn() {
    for wanted in small_vram_textures() {
        let mut test = Test::new();
        load_over(&mut test, &wanted, 1);
        let (before, drawn) = (test.host.data_hash(&wanted), drawn_now(&test, &wanted));
        for _ in 0..3 {
            use_drawn(&mut test, &wanted, drawn);
        }
        load_over(&mut test, &wanted, 2);
        let last = use_drawn(&mut test, &wanted, drawn);
        assert_eq!(test.host.shows(last), before, "{}x{}: as the GE drew it", wanted.width, wanted.height);
        // Drawn with the new pixels: shown at once.
        let drawn = drawn_now(&test, &wanted);
        let next = use_drawn(&mut test, &wanted, drawn);
        assert_eq!(test.host.shows(next), test.host.data_hash(&wanted));
    }
}

/// Rewritten every frame before the GE draws it: never drawn stale.
#[test]
fn a_small_vram_texture_rewritten_before_the_frame_is_decoded() {
    for wanted in small_vram_textures() {
        let mut test = Test::new();
        for frame in 0..40 {
            load_over(&mut test, &wanted, frame);
            let drawn = drawn_now(&test, &wanted);
            let shown = use_drawn(&mut test, &wanted, drawn);
            assert_eq!(test.host.shows(shown), test.host.data_hash(&wanted), "frame {frame}");
        }
    }
}

/// A change of one word, sampled or not, is drawn at once: the sample only
/// ever keeps a texture whose memory holds other sampled words by now. If a
/// missed change is followed by one the sample sees, the frame between shows
/// the pixels before it (as late as it was early without the sample); the
/// next frame is right again.
#[test]
fn a_change_the_small_sample_misses_is_drawn_at_once() {
    let wanted = small_vram_textures()[0];
    for word in 0..texture::data_size(&wanted).unwrap() / 4 {
        let mut test = Test::new();
        load_over(&mut test, &wanted, 1);
        let drawn = drawn_now(&test, &wanted);
        use_drawn(&mut test, &wanted, drawn);
        test.host.write(wanted.address + 4 * word, 0x5555_0000 + word);
        test.host.vram.changes += 1;
        let drawn = drawn_now(&test, &wanted);
        let shown = use_drawn(&mut test, &wanted, drawn);
        assert_eq!(test.host.shows(shown), test.host.data_hash(&wanted), "word {word}");
        load_over(&mut test, &wanted, 2); // (after this frame was drawn)
        use_drawn(&mut test, &wanted, drawn);
        let drawn = drawn_now(&test, &wanted);
        let next = use_drawn(&mut test, &wanted, drawn);
        assert_eq!(test.host.shows(next), test.host.data_hash(&wanted), "word {word}, the next frame");
    }
}

/// Water moving elsewhere in a tile's sheet doesn't change the tile's sample.
#[test]
fn a_small_sample_reads_only_the_textures_own_texels() {
    let mut test = Test::new();
    let tile = small_vram_textures()[3];
    load_over(&mut test, &tile, 1);
    let drawn = drawn_now(&test, &tile);
    assert_ne!(drawn, 0);
    for row in 0..32 {
        for word in 32 / 4..512 / 4 {
            test.host.write(tile.address + 512 * row + 4 * word, 0xDEAD_BEEF);
        }
    }
    assert_eq!(drawn_now(&test, &tile), drawn);
}

/// The capture's sample and the display's read the same words.
#[test]
fn the_captures_sample_is_the_displays() {
    let mut test = Test::new();
    load_rays(&mut test, 7);
    let tiles = vram_tiles();
    assert_eq!(drawn_now(&test, &tiles), staging::sample_hash(&test.host, &tiles) | 1);
    assert_eq!(staging::drawn_sample(&tiles, &mut |_, _| false), 0, "unreadable: not sampled");
    for small in small_vram_textures() {
        load_over(&mut test, &small, 7);
        let drawn = drawn_now(&test, &small);
        assert_ne!(drawn, 0);
        assert_eq!(drawn, staging::small_vram_sample(&test.host, &small));
        let layout = StagedLayout::of(&small);
        let mut staged = vec![0u8; STAGING_SIZE];
        let size = stage(&test.host, &small, &layout, &mut staged);
        assert_eq!(drawn, staging::staged_small_sample(&layout, &staged[..size as usize]), "of the bytes decoded");
        assert_eq!(staging::drawn_sample(&small, &mut |_, _| false), 0, "unreadable: not sampled");
    }
}

/// FF1 reuses its font texture for the field right after the menu's last
/// frame. A refresh copied after the change must not be swapped in for a
/// frame captured before it (that frame showed garbage instead of text).
#[test]
fn a_refresh_is_only_used_for_frames_after_its_copy() {
    let mut test = Test::new();
    test.host.worker = true;
    let font = big_texture();
    let old = test.use_texture(&font);
    test.host.write(RAM_START + 4, 0x77); // not a sampled word: only the worker sees it
    test.idle_frames(VERIFY_INTERVAL - 1);
    assert_eq!(test.use_texture(&font), old);
    assert!(test.host.job.is_some(), "re-check handed to the worker");
    // The worker copies the data while the capture has finished frame F.
    test.host.captured_frame_number = test.frame_number + 2;
    test.host.run_worker();
    assert_eq!(test.host.result.unwrap().outcome, RefreshOutcome::Decoded);
    // Frames up to F still drew with the old pixels.
    assert_eq!(test.use_texture(&font), old);
    assert_eq!(test.use_texture(&font), old);
    let new = test.use_texture(&font);
    assert_ne!(new, old);
    assert_eq!(test.host.shows(new), test.host.data_hash(&font));
    assert!(test.host.result.is_none(), "the worker is idle again");
}

#[test]
fn an_unchanged_refresh_keeps_the_texture() {
    let mut test = Test::new();
    test.host.worker = true;
    let font = big_texture();
    test.use_texture(&font);
    // The first re-check decodes anyway: a new big texture isn't hashed.
    test.idle_frames(VERIFY_INTERVAL - 1);
    test.use_texture(&font);
    test.host.run_worker();
    assert_eq!(test.host.result.unwrap().outcome, RefreshOutcome::Decoded);
    let hashed = test.use_texture(&font);
    // The next one finds the same data.
    test.idle_frames(VERIFY_INTERVAL - 1);
    test.use_texture(&font);
    test.host.run_worker();
    assert_eq!(test.host.result.unwrap().outcome, RefreshOutcome::Unchanged);
    assert_eq!(test.use_texture(&font), hashed);
    assert!(test.host.result.is_none());
    // The fresh textures went back into the retired list, and are freed later.
    test.idle_frames(RETIRE_FRAMES + SPARE_FRAMES);
    assert_eq!(test.host.live.len(), 1);
}

#[test]
fn a_refresh_for_an_evicted_entry_is_dropped() {
    let mut test = Test::new();
    test.host.worker = true;
    let font = big_texture();
    test.use_texture(&font);
    test.host.write(RAM_START + 4, 0x77);
    test.idle_frames(VERIFY_INTERVAL - 1);
    test.use_texture(&font);
    // Filter switched meanwhile: the entry is evicted and decoded again.
    test.smooth = true;
    let smooth = test.use_texture(&font);
    test.host.run_worker();
    assert_eq!(test.use_texture(&font), smooth);
    assert!(test.host.result.is_none());
}

/// Re-checks the textures due in the next frame, as the display thread does
/// while it waits for it; the bytes hashed.
fn check_ahead(test: &mut Test) -> u32 {
    let mut staging = vec![0u8; STAGING_SIZE];
    core::iter::from_fn(|| test.cache.check_ahead(&mut test.host, &mut staging)).sum()
}

#[test]
fn textures_are_re_checked_between_frames() {
    let mut test = Test::new();
    let wall = texture(RAM_START, 64, 64, format::BGR5650);
    let shown = test.use_texture(&wall);
    let bytes = texture::data_size(&wall).unwrap();
    test.cache.take_stats();
    // Frame by frame with the wait before each: hashed once in
    // VERIFY_INTERVAL frames, in the waits only, at the frame it was due.
    let mut hashed = Vec::new();
    for frame in 1..=3 * VERIFY_INTERVAL {
        if check_ahead(&mut test) == bytes {
            hashed.push(frame);
        }
        assert_eq!(test.use_texture(&wall), shown);
    }
    assert_eq!(hashed, [VERIFY_INTERVAL, 2 * VERIFY_INTERVAL, 3 * VERIFY_INTERVAL]);
    let stats = test.cache.take_stats();
    assert_eq!((stats.checked_ahead, stats.hashed_bytes, stats.decodes), (3, 3 * bytes as u64, 0));
}

#[test]
fn a_change_found_between_frames_is_decoded_by_the_frame() {
    let mut test = Test::new();
    let wall = texture(RAM_START, 64, 64, format::BGR5650);
    test.use_texture(&wall);
    for _ in 1..VERIFY_INTERVAL {
        test.use_texture(&wall);
    }
    test.host.write(RAM_START + 4, 0x1234_5678);
    test.cache.take_stats();
    assert!(check_ahead(&mut test) > 0);
    assert_eq!(test.cache.take_stats().checked_ahead, 0);
    let shown = test.use_texture(&wall);
    assert_eq!(test.host.shows(shown), test.host.data_hash(&wall));
}

#[test]
fn only_due_textures_of_the_last_frame_are_checked_between_frames() {
    let mut test = Test::new();
    test.host.worker = true;
    let wall = texture(RAM_START, 64, 64, format::BGR5650);
    // Never looked up: nothing to check.
    assert_eq!(check_ahead(&mut test), 0);
    test.use_texture(&wall);
    assert_eq!(check_ahead(&mut test), 0);
    // Not drawn by the last frame: its next use re-checks it.
    test.idle_frames(VERIFY_INTERVAL);
    assert_eq!(check_ahead(&mut test), 0);
    // The worker's.
    let font = big_texture();
    for _ in 0..VERIFY_INTERVAL {
        test.use_texture(&font);
    }
    assert_eq!(check_ahead(&mut test), 0);
    // In VRAM with its copy on the way: what is there may be outdated.
    let sign = texture(VRAM_START, 64, 64, format::BGR5650);
    for _ in 0..VERIFY_INTERVAL {
        test.use_texture(&sign);
    }
    let vram = test.host.vram;
    test.host.vram.generation = test.host.vram.copied_generation.wrapping_add(1);
    assert!(test.host.vram.copy_pending());
    assert_eq!(check_ahead(&mut test), 0);
    test.host.vram = vram;
}

#[test]
fn big_swizzled_16_bit_textures_are_unswizzled_on_the_gpu() {
    let mut test = Test::new();
    let mut ground = texture(RAM_START, 512, 256, format::BGR5650);
    ground.swizzled = 1;
    let shown = test.use_texture(&ground);
    assert_eq!(test.host.gpu_unswizzles, 1);
    assert_eq!(test.host.decodes, 0);
    assert_eq!(test.host.shows(shown), test.host.data_hash(&ground));
    // The raw copy for the GPU was retired (render-target textures are
    // kept until memory is short).
    assert_eq!(test.host.live.len(), 2);
    let Lookup::Ready(target) = shown else { panic!() };
    assert!(test.host.live[&target.handle].render_target);
    assert_eq!(test.host.live[&target.handle].format, GpuFormat::Bgr565);
}

/// 16-bit textures stay 16-bit on the GPU: the Vita's texture unit widens
/// their channels as the GE does, also through the linear filter (measured
/// 2026-11-23, see `GpuFormat`); 8888 would only double memory and reads.
/// With the smooth filter they are decoded into 8888 (it changes texels).
#[test]
fn textures_with_16_bit_texels_stay_16_bit() {
    let gpu_format = |psp_format, smooth| GpuFormat::for_texture(&texture(RAM_START, 64, 64, psp_format), smooth, false);
    assert_eq!(gpu_format(format::BGR5650, false), GpuFormat::Bgr565);
    assert_eq!(gpu_format(format::ABGR5551, false), GpuFormat::Abgr1555);
    assert_eq!(gpu_format(format::ABGR4444, false), GpuFormat::Abgr4444);
    assert_eq!(gpu_format(format::BGR5650, true), GpuFormat::Rgba8888);
    // Where an 8888 decode happens (smooth filter), it is the GE's widening.
    for k in 0..32u16 {
        let ge = (k << 3 | k >> 2) as u32;
        assert_eq!(crate::color::rgba_from_5650(k) & 0xFF, ge);
        assert_eq!(crate::color::rgba_from_5551(k << 5) >> 8 & 0xFF, ge);
    }
    for k in 0..64u16 {
        assert_eq!(crate::color::rgba_from_5650(k << 5) >> 8 & 0xFF, (k << 2 | k >> 4) as u32);
    }
}

#[test]
fn a_big_swizzled_5551_texture_is_unswizzled_on_the_gpu() {
    let mut test = Test::new();
    let mut frame_copy = texture(RAM_START, 512, 512, format::ABGR5551);
    frame_copy.swizzled = 1;
    let shown = test.use_texture(&frame_copy);
    assert_eq!((test.host.gpu_unswizzles, test.host.decodes), (1, 0));
    let Lookup::Ready(target) = shown else { panic!() };
    assert_eq!(test.host.live[&target.handle].format, GpuFormat::Abgr1555);
}

/// Final Fantasy's battle start: the game copies each frame into one of
/// three swizzled 512x512 5551 textures and draws the newest twice. With
/// 2 to 4 MiB of main memory free (below MEMORY_RESERVE) the GPU unswizzle's
/// render targets were given up every frame and not made again, so about
/// every second copy was unswizzled by the CPU (5 to 8 ms). They live in the
/// texture arena, which takes no main memory.
#[test]
fn frame_copies_are_unswizzled_on_the_gpu_while_main_memory_is_short() {
    let mut test = Test::new();
    test.host.arena_bytes = 6 * 1024 * 1024;
    test.host.memory = 2 * 1024 * 1024;
    let copies: Vec<TextureDescriptor> = (0..3u32)
        .map(|i| TextureDescriptor { swizzled: 1, ..texture(RAM_START + i * 0x8_0000, 512, 512, format::ABGR5551) })
        .collect();
    for frame in 0..60u32 {
        let copy = &copies[frame as usize % 3];
        test.host.write(copy.address, frame + 1);
        let shown = test.use_texture(copy);
        assert_eq!(test.host.shows(shown), test.host.data_hash(copy), "frame {frame}");
    }
    assert_eq!((test.host.gpu_unswizzles, test.host.decodes), (60, 0));
    assert_eq!(test.cache.take_stats().create_failures, 0);
    // Reused, not made anew: a target and a raw copy per frame in flight.
    assert!(test.host.creates <= 12, "{} textures made", test.host.creates);
}

#[test]
fn the_smooth_filter_keeps_16_bit_textures_off_the_gpu_unswizzle() {
    let mut test = Test::new();
    test.smooth = true;
    let mut frame_copy = texture(RAM_START, 512, 512, format::ABGR5551);
    frame_copy.swizzled = 1;
    test.use_texture(&frame_copy);
    assert_eq!((test.host.gpu_unswizzles, test.host.decodes), (0, 1));
}

#[test]
fn tracing_logs_every_lookup_of_the_texture() {
    let mut test = Test::new();
    let wanted = small_texture(RAM_START);
    test.render_count += 1;
    let start = FrameStart {
        frame_number: 5,
        render_count: test.render_count,
        trace_address: RAM_START,
        loop_start_us: test.host.now as u32,
        ..Default::default()
    };
    test.cache.begin_frame(&mut test.host, start);
    test.cache.texture_for(&mut test.host, &mut test.staging, &[], &wanted);
    assert!(test.host.log.contains("trace 08800000 64x64 fmt 3 frame 5 (captured 0) render 1: new decoded"), "{}", test.host.log);
}

#[test]
fn stats_count_decodes_and_bytes() {
    let mut test = Test::new();
    test.use_texture(&small_texture(RAM_START));
    let stats = test.cache.take_stats();
    assert_eq!((stats.decodes, stats.hashed_bytes, stats.texture_bytes), (1, 16 * 1024, 16 * 1024));
    let stats = test.cache.take_stats();
    assert_eq!((stats.decodes, stats.texture_bytes), (0, 16 * 1024));
}

#[test]
fn a_framebuffer_we_draw_ourselves_comes_from_its_render_target() {
    let mut test = Test::new();
    let mut frame = crate::frame::new_boxed_frame();
    // MTX Mototrax samples the other framebuffer (512x512 ABGR8888 at
    // 0x04088000) while drawing into 0x04000000.
    let framebuffer = texture(VRAM_START + 0x8_8000, 512, 512, format::ABGR8888);
    let start = FrameStart {
        frame_number: 1,
        render_count: 1,
        loop_start_us: test.host.now as u32,
        render_targets: [VRAM_START + 0x8_8000, 0, 0, 0, 0, 0, 0, 0],
        ..Default::default()
    };
    let mut out = [Lookup::Unavailable; MAX_TEXTURES];
    frame.add_texture(framebuffer);
    test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
    assert_eq!(out[0], Lookup::RenderTarget);
    assert_eq!(test.host.decodes, 0, "the framebuffer isn't decoded");

    // The same memory read as palette indices is something else: decoded.
    frame.clear();
    frame.add_texture(texture(VRAM_START + 0x8_8000, 64, 64, format::CLUT8));
    test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
    assert_ne!(out[0], Lookup::RenderTarget);
}

/// God of War's title (2026-11-22) samples the other screen and five
/// off-screen framebuffers we draw ourselves: six render targets. With room
/// for four names, the two smallest bloom levels (0x04162400, 0x04162600)
/// were decoded from VRAM every frame (Sony's pixels, not ours).
#[test]
fn every_target_a_frame_names_comes_from_its_render_target() {
    let mut test = Test::new();
    let mut frame = crate::frame::new_boxed_frame();
    let addresses = [0x0_0000, 0x16_1800, 0x18_1800, 0x16_2000, 0x16_2400, 0x16_2600].map(|offset| VRAM_START + offset);
    let mut start = FrameStart { frame_number: 1, render_count: 1, loop_start_us: test.host.now as u32, ..Default::default() };
    start.render_targets[..addresses.len()].copy_from_slice(&addresses);
    for &address in &addresses {
        frame.add_texture(texture(address, 128, 128, format::ABGR8888));
    }
    let mut out = [Lookup::Unavailable; MAX_TEXTURES];
    test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
    assert_eq!(out[..addresses.len()], [Lookup::RenderTarget; 6]);
    assert_eq!(test.host.decodes, 0, "no framebuffer is decoded");
}

/// God of War's game (2026-11-23): seven 64x64 shadow tiles drawn as
/// framebuffers 0x04161880, 0x04161900, .. inside the 512x64 strip at
/// 0x04161800 (a render target of ours, `offscreen::placement`), and read
/// one by one by the shadows projected onto the ground. They were decoded
/// from VRAM every frame, where the game's bloom chain (0x04162000, 8888)
/// overwrites the strip at the frame's end: now and then a copy had the
/// bloom's pixels and the ground showed them as a coloured grid.
#[test]
fn tiles_of_a_target_come_from_its_render_target() {
    let mut test = Test::new();
    let mut frame = crate::frame::new_boxed_frame();
    let strip = VRAM_START + 0x16_1800;
    let mut start = FrameStart { frame_number: 1, render_count: 1, loop_start_us: test.host.now as u32, ..Default::default() };
    start.render_targets[0] = strip;
    let wide = |address: u32, width: u16| TextureDescriptor { buffer_width: 1024, ..texture(address, width, 64, format::BGR5650) };
    frame.add_texture(wide(strip, 512));
    for x in 1..7u32 {
        frame.add_texture(wide(strip + 2 * 64 * x, 64));
    }
    let mut out = [Lookup::Unavailable; MAX_TEXTURES];
    test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
    assert_eq!(out[..7], [Lookup::RenderTarget; 7]);
    assert_eq!(test.host.decodes, 0, "no tile is decoded from VRAM");
}

/// Respawn stutter (2026-11-10): with ~3 MiB of main memory free in MTX's
/// race, below MEMORY_RESERVE, the cache dropped every texture the last
/// frame didn't use, and each camera cut decoded dozens again (1,696
/// decodes in a 22 s drive). Textures in the arena use no main memory, so
/// they stay cached while unused.
#[test]
fn arena_textures_stay_cached_while_main_memory_is_short() {
    let mut test = Test::new();
    test.host.arena_bytes = 4 * 1024 * 1024;
    test.host.memory = 3 * 1024 * 1024;
    let track: Vec<TextureDescriptor> = (0..40u32).map(|i| small_texture(RAM_START + i * 0x4000)).collect();
    let rider = small_texture(RAM_START + 0x10_0000);
    test.frame(&track);
    assert_eq!(test.host.decodes, 40);
    assert!(test.host.in_arena.len() == 40, "all in the arena");
    // A camera cut: only the rider for a while, then the track again.
    for _ in 0..20 {
        test.use_texture(&rider);
    }
    test.frame(&track);
    assert_eq!(test.host.decodes, 41, "the track's textures were still cached");
    assert_eq!(test.cache.take_stats().evictions, 0);
}

/// The arena full: new textures get memory of their own (as before the
/// arena), and textures unused for ARENA_IDLE_FRAMES leave the arena so
/// that new ones find room again.
#[test]
fn a_full_arena_falls_back_to_own_blocks_and_frees_idle_textures() {
    let mut test = Test::new();
    // 64x64 ABGR8888 = 16 KiB = 4 pages; the arena holds 8 of them.
    test.host.arena_bytes = 8 * 16 * 1024;
    let old: Vec<TextureDescriptor> = (0..8u32).map(|i| small_texture(RAM_START + i * 0x4000)).collect();
    test.frame(&old);
    assert_eq!(test.host.in_arena.len(), 8);
    let new = small_texture(RAM_START + 0x10_0000);
    let Lookup::Ready(texture) = test.use_texture(&new) else { panic!("no texture") };
    assert_eq!(texture.arena_offset, None, "arena full: a block of its own");

    // The old ones unused for long enough: they leave the (short) arena.
    test.idle_frames(ARENA_IDLE_FRAMES + RETIRE_FRAMES + 2);
    assert!(test.cache.take_stats().evictions > 0);
    let newer = small_texture(RAM_START + 0x20_0000);
    let Lookup::Ready(texture) = test.use_texture(&newer) else { panic!("no texture") };
    assert!(texture.arena_offset.is_some(), "room in the arena again");
}

/// NFS UR's attract movie (2026-11-21, black with the renderer on): two
/// 1 MiB video buffers drawn every frame, one of them new each frame, while
/// the title's textures (~2.5 MiB) still filled the 6 MiB arena. Each new
/// movie frame needs a fresh texture while the last frames' ones wait as
/// retired (the GPU may read them): the arena ran full, main memory was
/// short, and as the retired pages counted as free the arena never counted
/// as short, so the title's idle textures never left. A full arena now
/// frees textures no frame used for ARENA_IDLE_FRAMES (the GPU is long done
/// with them) to make room. Scaled: 512 KiB textures, a 3 MiB arena.
#[test]
fn a_movie_finds_arena_room_from_idle_textures() {
    let mut test = Test::new();
    test.host.arena_bytes = 3 * 1024 * 1024;
    test.host.memory = 2 * 1024 * 1024; // no room for blocks of their own
    let unit = |offset: u32| texture(RAM_START + offset, 512, 256, format::ABGR8888);
    let title = [unit(0), unit(0x8_0000)];
    let movie = [unit(0x10_0000), unit(0x18_0000)];
    test.frame(&title);
    assert_eq!(test.host.in_arena.len(), 2);
    for frame in 0..120u32 {
        // The video decoder writes one buffer per frame (the first word is
        // sampled), both are drawn.
        test.host.write(movie[(frame % 2) as usize].address, frame + 1);
        let lookups = test.frame(&movie);
        if frame >= ARENA_IDLE_FRAMES + RETIRE_FRAMES + 2 {
            for (k, lookup) in lookups.iter().enumerate() {
                assert!(matches!(lookup, Lookup::Ready(_)), "movie frame {frame}, buffer {k}: {lookup:?}");
                assert_eq!(test.host.shows(*lookup), test.host.data_hash(&movie[k]), "movie frame {frame}, buffer {k}");
            }
        }
    }
}

/// Freed textures give their arena pages back: churning through far more
/// textures than the arena holds never runs it out of pages, and the
/// arena's count matches the live arena textures.
#[test]
fn arena_pages_come_back() {
    let mut test = Test::new();
    test.host.arena_bytes = 1024 * 1024;
    for round in 0..50u32 {
        // A new 128x128 texture (64 KiB) every frame, each used once.
        let wanted = texture(RAM_START + round * 0x1000, 128, 128, format::ABGR8888);
        test.host.write(wanted.address, round + 1);
        let Lookup::Ready(texture) = test.use_texture(&wanted) else { panic!("no texture in round {round}") };
        assert!(texture.arena_offset.is_some(), "round {round}: in the arena");
        // Unused long enough to leave the arena, and the GPU is done with it.
        test.idle_frames(ARENA_IDLE_FRAMES + RETIRE_FRAMES + 2);
    }
    // Everything unused: freed after the idle and spare times.
    test.idle_frames(ARENA_IDLE_FRAMES + RETIRE_FRAMES + SPARE_FRAMES + 10);
    let used_by_cache = test.cache.bytes();
    let in_arena: u32 = test.host.in_arena.keys().map(|texture| test.host.live[texture].bytes()).sum();
    assert_eq!(test.cache.take_stats().arena_bytes, in_arena);
    assert!(used_by_cache >= in_arena);
}

/// `find`'s hints are only hints: all of them pointing at the wrong slot
/// (as after slots were reused by other textures) still finds every
/// texture, and no texture is taken for another.
#[test]
fn wrong_find_hints_still_find_the_right_texture() {
    let mut test = Test::new();
    let textures: Vec<TextureDescriptor> = (0..20u32).map(|i| small_texture(RAM_START + i * 0x4000)).collect();
    let first: Vec<Lookup> = test.frame(&textures);
    for hint in test.cache.hints.iter_mut() {
        *hint = [7, 7];
    }
    assert_eq!(test.frame(&textures), first);
    assert_eq!(test.host.decodes, 20, "nothing decoded again");
    let new = small_texture(RAM_START + 0x10_0000);
    assert!(!first.contains(&test.use_texture(&new)), "a new texture isn't an old one");
}

/// Slow, not wrong (MTX, 2026-11-10): two textures of every frame in the
/// same hint bucket took each other's hint, so both scanned all 512 entries
/// every frame (16-47 scans per frame). With two hints per bucket, neither
/// scans once both were found.
#[test]
fn two_textures_sharing_a_hint_bucket_do_not_scan_every_frame() {
    let mut test = Test::new();
    let first = small_texture(RAM_START);
    let bucket = test.cache.hint_bucket(&first);
    let second = (1..100_000u32)
        .map(|i| small_texture(RAM_START + i * 0x400))
        .find(|texture| test.cache.hint_bucket(texture) == bucket)
        .expect("a texture in the same bucket");
    let pair = [first, second];
    test.frame(&pair);
    test.frame(&pair);
    let _ = test.cache.take_stats();
    for _ in 0..5 {
        test.frame(&pair);
    }
    let stats = test.cache.take_stats();
    assert_eq!((stats.finds, stats.scans), (10, 0));
}

/// The picture of shown texels (`shown_texels`) of a wide-mode game's
/// textures: made with the decode, from the bytes and the palette decoded,
/// and given out only for draws with that palette.
#[test]
fn textures_with_many_transparent_texels_get_a_picture_of_the_shown_ones() {
    let mut test = Test::new();
    test.host.arena_bytes = 6 * 1024 * 1024;
    test.wide = true;
    let mut frame = crate::frame::new_boxed_frame();
    // 64x64 8888, one texel visible at (9, 5).
    let sprite = small_texture(RAM_START);
    test.host.write(RAM_START + (5 * 64 + 9) * 4, 0x0100_0000);
    // The same size, no texel transparent; 16-bit, all transparent.
    let opaque = small_texture(RAM_START + 0x1_0000);
    for texel in 0..64 * 64 {
        test.host.write(opaque.address + 4 * texel, 0xFF00_0000);
    }
    let short = texture(RAM_START + 0x2_0000, 64, 32, format::ABGR4444);
    for wanted in [sprite, opaque, short] {
        frame.add_texture(wanted);
    }
    let mut look_up = |test: &mut Test, wide: bool| {
        test.render_count += 1;
        let start = FrameStart { frame_number: 1, render_count: test.render_count, loop_start_us: test.host.now as u32, wide, ..Default::default() };
        let mut out = [Lookup::Unavailable; MAX_TEXTURES];
        test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
        out
    };
    let out = look_up(&mut test, true);
    let Lookup::Ready(made) = out[0] else { panic!() };
    assert_eq!(test.cache.shown_texels(0), Some(64 * 64 * 4), "after the texels, which are not widened (`WIDE_MAX_TEXELS`)");
    let picture = &test.host.shown[&made.handle];
    for (at, &byte) in picture.iter().enumerate() {
        let near = (8..=10).contains(&(at % 64)) && (4..=6).contains(&(at / 64));
        assert_eq!(byte, if near { 255 } else { 0 }, "texel {at}");
    }
    assert_eq!(test.cache.shown_texels(1), None, "opaque: nothing to skip");
    assert_eq!(test.cache.shown_texels(2), Some(0x1000), "16-bit texels as they are");
    // Kept with the texture: no decode, the same answer.
    let decodes = test.host.decodes;
    look_up(&mut test, true);
    assert_eq!((test.host.decodes, test.cache.shown_texels(0)), (decodes, Some(64 * 64 * 4)));
    // Other games' textures have none, and no memory for one.
    let Lookup::Ready(plain) = look_up(&mut test, false)[0] else { panic!() };
    assert!(!test.host.live[&plain.handle].shown);
    assert_eq!(test.cache.shown_texels(0), None);
}

/// The picture is made with the texture's palette; in the wide mode another
/// palette is another texture, with its own (also where it isn't widened).
#[test]
fn a_picture_of_shown_texels_goes_with_the_palette() {
    let mut test = Test::new();
    test.wide = true; // (No arena: palette textures stay indices.)
    let mut tile = texture(RAM_START, 64, 64, format::CLUT8);
    for palette_hash in [1, 2] {
        tile.palette_hash = palette_hash;
        test.use_texture(&tile);
        assert_eq!((test.cache.last_shown, test.host.shown.len()), (2, palette_hash as usize), "after the indices and the colour table");
    }
}

/// The texel mask (`TextureCache::texel_mask`) of the texture the last lookup returned.
fn last_mask(test: &Test) -> Option<texture::TexelMask> {
    test.cache.masks.get(test.cache.last_mask as usize).map(|slot| slot.mask)
}

#[test]
fn a_texture_with_transparent_cells_gets_a_texel_mask_made_from_the_pixels_decoded() {
    let mut test = Test::new();
    // 64x64 8888, all alpha 0: every 8x8 cell transparent.
    let wanted = small_texture(RAM_START);
    test.use_texture(&wanted);
    let mask = last_mask(&test).expect("a mask");
    assert_eq!((mask.cell_shift, mask.grid_shift), ([3, 3], [3, 3]));
    assert!(mask.used[..64].iter().all(|&used| used == 0));
    // A texel of alpha 1 at (9, 0): cell 1 shows, after the re-check that decodes it again.
    test.host.write(RAM_START + 9 * 4, 0x0100_0000);
    test.frame_number += 3 * VERIFY_INTERVAL;
    test.use_texture(&wanted);
    let mask = last_mask(&test).expect("a mask");
    assert_eq!(mask.used[1], 1);
    assert_eq!(mask.used.iter().filter(|&&used| used != 0).count(), 1);
    // All opaque: no cell can go, so no mask.
    let opaque = small_texture(RAM_START + 0x10000);
    for texel in 0..64 * 64 {
        test.host.write(RAM_START + 0x10000 + 4 * texel, 0xFF00_0000);
    }
    test.use_texture(&opaque);
    assert_eq!(last_mask(&test), None);
}

#[test]
fn a_texture_used_every_frame_keeps_its_texel_mask_while_others_come_and_go() {
    let mut test = Test::new();
    let streak = small_texture(RAM_START);
    test.use_texture(&streak);
    let kept = last_mask(&test).expect("a mask");
    for k in 1..=20 {
        let other = small_texture(RAM_START + k * 0x4000);
        test.frame(&[other, streak]);
        assert_eq!(last_mask(&test), Some(kept), "after {k} others");
    }
    // The first others lost theirs (16 slots): used once, long ago.
    test.use_texture(&small_texture(RAM_START + 0x4000));
    assert_eq!(last_mask(&test), None);
}

/// Stage C (early frames): textures looked up one at a time while the frame
/// is still recorded (`look_up_one`), the rest once it is complete
/// (`look_up_rest`), give what one `textures_for_frame` gives: the same
/// lookups, opaque rows and masks, every texture looked up once.
#[test]
fn textures_looked_up_early_and_the_rest_later_match_one_pass() {
    let framebuffer = VRAM_START + 0x8_8000;
    let wanted = [
        small_texture(RAM_START),
        texture(framebuffer, 512, 512, format::ABGR8888),
        small_texture(RAM_START + 0x1_0000),
        texture(RAM_START + 0x2_0000, 64, 64, format::BGR5650),
        small_texture(RAM_START + 0x3_0000),
    ];
    let mut frame = crate::frame::new_boxed_frame();
    for texture in wanted {
        frame.add_texture(texture);
    }
    let run = |early: &[usize]| {
        let mut test = Test::new();
        let start = FrameStart {
            frame_number: 1,
            render_count: 1,
            loop_start_us: test.host.now as u32,
            render_targets: [framebuffer, 0, 0, 0, 0, 0, 0, 0],
            ..Default::default()
        };
        let mut out = [Lookup::Unavailable; MAX_TEXTURES];
        if early.is_empty() {
            test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
        } else {
            test.cache.begin_lookups(&mut test.host, start);
            for &index in early {
                let textures = frame.textures();
                out[index] = test.cache.look_up_one(&mut test.host, &mut test.staging, &[], textures, &textures[index], frame.texture_levels(index), (0, 0), TextureCopy::NONE, index, &start, None);
            }
            test.cache.look_up_rest(&mut test.host, &mut test.staging, &frame, &start, &mut out);
        }
        let kinds: Vec<_> = out[..wanted.len()].iter().map(|lookup| core::mem::discriminant(lookup)).collect();
        let rows: Vec<_> = (0..wanted.len()).map(|index| test.cache.opaque_rows(index)).collect();
        let masks: Vec<_> = (0..wanted.len()).map(|index| test.cache.texel_mask(index).is_some()).collect();
        let stats = test.cache.take_stats();
        (kinds, rows, masks, test.host.decodes, stats.finds, stats.decodes)
    };
    let one_pass = run(&[]);
    assert_eq!(one_pass.0[1], core::mem::discriminant(&Lookup::RenderTarget));
    assert_eq!(one_pass.3, 4, "four textures decoded");
    for early in [&[3usize][..], &[4, 0], &[1, 2, 3], &[0, 1, 2, 3, 4]] {
        assert_eq!(run(early), one_pass, "early {early:?}");
    }
}

/// Stage C (early frames): the lookups begin when the early scene opens, and
/// the capture may record the frame for longer than `TEXTURE_DEADLINE_US`
/// after that. The rest of the lookups, at the frame's publish
/// (`resume_lookups`), count the deadline from the publish as any frame's
/// lookups do from their loop's start: a new texture there is decoded, not
/// left for the next frame. Monster Hunter Freedom's dragon fight: one new
/// 128x128 texture among the frame's last draws (~0.2 ms to decode) waited,
/// the frame was shown a refresh later and its ~750 early draws were drawn
/// again (2026-12-17).
#[test]
fn the_rest_of_an_early_frame_has_its_texture_time_from_the_publish() {
    let wanted = [small_texture(RAM_START), small_texture(RAM_START + 0x1_0000)];
    let mut frame = crate::frame::new_boxed_frame();
    for texture in wanted {
        frame.add_texture(texture);
    }
    let run = |resumed: bool| {
        let mut test = Test::new();
        let start = FrameStart { frame_number: 1, render_count: 1, loop_start_us: test.host.now as u32, ..Default::default() };
        let mut out = [Lookup::Unavailable; MAX_TEXTURES];
        test.cache.begin_lookups(&mut test.host, start);
        let textures = frame.textures();
        out[0] = test.cache.look_up_one(&mut test.host, &mut test.staging, &[], textures, &textures[0], frame.texture_levels(0), (0, 0), TextureCopy::NONE, 0, &start, None);
        // The capture records the rest of the frame past the deadline.
        test.host.now += TEXTURE_DEADLINE_US as u64 + 5_000;
        if resumed {
            test.cache.resume_lookups(&test.host, test.host.now as u32);
        }
        test.cache.look_up_rest(&mut test.host, &mut test.staging, &frame, &start, &mut out);
        (out[0] == Lookup::Waiting, out[1] == Lookup::Waiting)
    };
    assert_eq!(run(true), (false, false), "decoded at the publish");
    // Within the early wait the deadline still holds: the early draws stop
    // there, and the publish draws the rest.
    assert_eq!(run(false), (false, true));
}

impl Test {
    /// The display waits for the next frame and looks up `wanted`, a
    /// texture of it the capture has recorded, ahead (`prefetch`), with the
    /// capture's sample of its data as it is now.
    fn prefetch(&mut self, wanted: &TextureDescriptor) -> Prefetched {
        self.prefetch_with_targets(wanted, [0; MAX_RENDER_TARGETS])
    }

    fn prefetch_with_targets(&mut self, wanted: &TextureDescriptor, render_targets: [u32; MAX_RENDER_TARGETS]) -> Prefetched {
        let start = FrameStart {
            frame_number: self.frame_number + 1,
            render_count: self.render_count + 1,
            smooth: self.smooth,
            wide: self.wide,
            trace_address: 0,
            loop_start_us: self.host.now as u32,
            render_targets,
        };
        let sample = staging::quick_hash(&self.host, wanted);
        let levels = crate::frame::TextureLevels { address: [0; 8], buffer_width: [0; 8], log2_size: [0; 8] };
        self.cache.prefetch(&mut self.host, &mut self.staging, &[], core::slice::from_ref(wanted), wanted, &levels, sample, &start)
    }
}

/// KB's train start: its first frame's new textures, decoded while the
/// capture still walked the frame, are ready at the frame's lookups, not
/// decoded again, and not waited for past the deadline.
#[test]
fn a_prefetched_texture_is_ready_for_its_frame_without_another_decode() {
    let mut test = Test::new();
    test.idle_frames(1);
    let wanted = texture(RAM_START, 64, 64, format::CLUT8);
    load_new_picture(&mut test, 3);
    assert_eq!(test.prefetch(&wanted), Prefetched::Decoded);
    assert_eq!(test.host.decodes, 1);
    // The frame's lookups come late: the deadline doesn't matter any more.
    test.late_us = TEXTURE_DEADLINE_US as u64 + 1;
    let lookup = test.use_texture_captured(&wanted);
    assert_eq!(test.host.shows(lookup), test.host.data_hash(&wanted));
    assert_eq!(test.host.decodes, 1, "found in the cache");
    // A second look ahead finds it too.
    assert_eq!(test.prefetch(&wanted), Prefetched::Cached);
    assert_eq!(test.host.decodes, 1);
}

/// The game rewrites a prefetched texture before the GE draws its frame
/// with it: the frame's capture sample differs from the decoded data's,
/// so the frame's lookup decodes it again.
#[test]
fn a_texture_rewritten_after_its_prefetch_is_decoded_again_for_its_frame() {
    let mut test = Test::new();
    test.idle_frames(1);
    let wanted = texture(RAM_START, 64, 64, format::CLUT8);
    load_new_picture(&mut test, 3);
    assert_eq!(test.prefetch(&wanted), Prefetched::Decoded);
    load_new_picture(&mut test, 5);
    let lookup = test.use_texture_captured(&wanted);
    assert_eq!(test.host.shows(lookup), test.host.data_hash(&wanted));
    assert_eq!(test.host.decodes, 2);
}

/// A prefetch leaves the frame state of the lookups alone: game frames we
/// didn't draw still make every cached texture due at the next frame
/// (`textures_are_rechecked_after_game_frames_we_did_not_draw`).
#[test]
fn a_prefetch_keeps_the_recheck_after_game_frames_we_did_not_draw() {
    let mut test = Test::new();
    let old_texture = small_texture(RAM_START);
    let old = test.use_texture(&old_texture);
    test.host.write(RAM_START + 100, 0x1234_5678);
    test.frame_number += 3 * VERIFY_INTERVAL;
    let new_texture = small_texture(RAM_START + 0x10000);
    assert_eq!(test.prefetch(&new_texture), Prefetched::Decoded);
    let lookups = test.frame(&[old_texture, new_texture]);
    assert_ne!(lookups[0], old, "re-checked and decoded again after the gap");
    assert_eq!(test.host.shows(lookups[0]), test.host.data_hash(&old_texture));
    assert_eq!(test.host.decodes, 3, "the old texture twice, the new one once");
}

/// The last frame's lookups hashed the data at an address; the game then
/// loaded other data there (the train's textures where the loading
/// screen's were). The prefetch hashes what it decodes, not the last
/// frame's hash: its re-checks find it unchanged, no second decode.
#[test]
fn a_prefetch_does_not_take_the_last_frames_hash_of_the_same_memory() {
    let mut test = Test::new();
    let before = texture(RAM_START, 64, 64, format::CLUT8);
    load_new_picture(&mut test, 1);
    test.use_texture(&before);
    load_new_picture(&mut test, 2);
    // Another texture over the same bytes (swizzled), new to the cache.
    let after = TextureDescriptor { swizzled: 1, ..before };
    assert_eq!(test.prefetch(&after), Prefetched::Decoded);
    let lookup = test.use_texture_captured(&after);
    assert_eq!(test.host.shows(lookup), test.host.data_hash(&after));
    // Its regular re-checks find the data it was decoded from.
    for _ in 0..2 * VERIFY_INTERVAL {
        assert_eq!(test.use_texture_captured(&after), lookup);
    }
    assert_eq!(test.host.decodes, 2, "the first texture and the prefetch");
}

/// VRAM textures wait for their copy with their frame, render targets are
/// the display's, and a texture in another filter mode would be decoded
/// again by its frame: all left to the frame's lookup. Before the first
/// frame there is no arena yet.
#[test]
fn a_prefetch_leaves_vram_targets_and_other_modes_to_the_frame() {
    let mut test = Test::new();
    let in_ram = small_texture(RAM_START);
    assert_eq!(test.prefetch(&in_ram), Prefetched::Skipped, "no frame begun yet");
    test.idle_frames(1);
    assert_eq!(test.prefetch(&small_texture(VRAM_START)), Prefetched::Skipped);
    let mut targets = [0; MAX_RENDER_TARGETS];
    targets[0] = RAM_START;
    assert_eq!(test.prefetch_with_targets(&in_ram, targets), Prefetched::Skipped);
    test.smooth = true;
    assert_eq!(test.prefetch(&in_ram), Prefetched::Skipped);
    test.smooth = false;
    test.wide = true;
    assert_eq!(test.prefetch(&in_ram), Prefetched::Skipped);
    test.wide = false;
    assert_eq!(test.host.decodes, 0);
    assert_eq!(test.prefetch(&in_ram), Prefetched::Decoded);
}

/// Kenka Bancho's intro movie (2026-12-10): two 512x272 8888 frames back
/// to back in RAM (0x88010 bytes apart), each drawn as a 512x512 texture
/// whose sprites read rows 0-271 (v up to 272/512, nearest, V clamped).
/// While the display decodes frame A, the game writes the next movie frame
/// into B = rows 272.. of A's texture. The whole texture's sample covers B
/// too and said "moved on": 5-14 frames of 30 a second were left out. The
/// top sample (rows 0-271) shows what the frame drew is what we decoded:
/// shown. Still left out: a draw that reads row 272 or below, a rewrite of
/// the drawn rows, and a frame without a top sample (as before).
#[test]
fn a_movie_frame_whose_drawn_rows_are_unchanged_is_shown() {
    use crate::frame::{draw_flags, Draw, FrameVertex};
    let movie = texture(RAM_START, 512, 512, format::ABGR8888);
    let next_frame = RAM_START + 512 * 272 * 4 + 16;
    let fill = |test: &mut Test, start: u32, value: u32| {
        for word in 0..512 * 272 {
            test.host.write(start + 4 * word, value ^ word);
        }
    };
    // A frame drawing the movie texture with corners down to v (texels).
    let frame_drawing = |rows: f32| {
        let mut frame = crate::frame::new_boxed_frame();
        let index = frame.add_texture(movie).unwrap();
        let corner = |x: f32, y: f32| FrameVertex { x, y, u: x / 512.0, v: y * rows / 272.0 / 512.0, w: 1.0, color: !0, ..Default::default() };
        let corners = [corner(0.0, 0.0), corner(480.0, 0.0), corner(0.0, 272.0), corner(480.0, 0.0), corner(480.0, 272.0), corner(0.0, 272.0)];
        let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
        for corner in corners {
            frame.add_corner(first_vertex, corner).unwrap();
        }
        let flags = draw_flags::TEXTURED | draw_flags::CLAMP_U | draw_flags::CLAMP_V | draw_flags::RECTANGLES;
        frame.finish_draw(Draw { first_vertex, first_index, texture: index, flags, ..Default::default() });
        frame
    };
    // Frame A captured (with or without its top sample), then the game
    // writes `rewrite` (its start, value) before the display looks it up.
    let moved_on = |rows: f32, top_sample: bool, rewrite: u32| {
        let mut test = Test::new();
        fill(&mut test, RAM_START, 0x1111_1111);
        fill(&mut test, next_frame, 0x3333_3333);
        let mut frame = frame_drawing(rows);
        frame.texture_samples[0] = staging::quick_hash(&test.host, &movie);
        frame.texture_samples[MAX_TEXTURES] = if top_sample { staging::top_hash(&test.host, &movie) } else { 0 };
        assert_ne!(frame.texture_samples[MAX_TEXTURES], if top_sample { 0 } else { 1 });
        fill(&mut test, rewrite, 0x2222_2222);
        let start = FrameStart { frame_number: 1, render_count: 1, loop_start_us: test.host.now as u32, ..Default::default() };
        let mut out = [Lookup::Unavailable; MAX_TEXTURES];
        test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
        assert!(matches!(out[0], Lookup::Ready(_)));
        test.cache.moved_on(&frame)
    };
    assert_eq!(moved_on(272.0, true, next_frame), 0, "the rows it draws are the ones the GE drew: shown");
    assert_eq!(moved_on(272.0, false, next_frame), 1, "without a top sample: left out, as before");
    assert_eq!(moved_on(272.6, true, next_frame), 1, "a draw that reads row 272: left out");
    assert_eq!(moved_on(272.0, true, RAM_START), 1, "the drawn rows rewritten: left out");
}

/// Kenka Bancho's intro movie: its 512x512 8888 texture changes every game
/// frame, and its draws read rows 0-271 only (the rows below are the next
/// movie frame's buffer). Decoded again, only those rows are staged and
/// decoded (half of the 1 MiB); a frame whose draws read below, and the
/// smooth mode, get it whole. An entry with only its top rows is checked by
/// their sample: a rewrite of them after the capture is "moved on", one of
/// the rows below is not.
#[test]
fn a_changing_movie_is_decoded_down_to_its_drawn_rows() {
    use crate::frame::{draw_flags, Draw, FrameVertex};
    let movie = texture(RAM_START, 512, 512, format::ABGR8888);
    let top = TextureDescriptor { height: 272, ..movie };
    let below = RAM_START + 512 * 272 * 4;
    let fill = |test: &mut Test, start: u32, words: u32, value: u32| {
        for word in 0..words {
            test.host.write(start + 4 * word, value ^ word);
        }
    };
    // A frame drawing the movie texture with corners down to v (texels).
    let frame_drawing = |rows: f32| {
        let mut frame = crate::frame::new_boxed_frame();
        let index = frame.add_texture(movie).unwrap();
        let corner = |x: f32, y: f32| FrameVertex { x, y, u: x / 512.0, v: y * rows / 272.0 / 512.0, w: 1.0, color: !0, ..Default::default() };
        let corners = [corner(0.0, 0.0), corner(480.0, 0.0), corner(0.0, 272.0), corner(480.0, 0.0), corner(480.0, 272.0), corner(0.0, 272.0)];
        let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
        for corner in corners {
            frame.add_corner(first_vertex, corner).unwrap();
        }
        let flags = draw_flags::TEXTURED | draw_flags::CLAMP_U | draw_flags::CLAMP_V | draw_flags::RECTANGLES;
        frame.finish_draw(Draw { first_vertex, first_index, texture: index, flags, ..Default::default() });
        frame
    };
    // One frame drawing down to `rows`, captured as the memory is now; the
    // game then writes `after` (start, words, value) before the display
    // looks it up. The rows decoded into the texture drawn, its contents and
    // whether the frame counts as moved on.
    let draw = |test: &mut Test, rows: f32, after: Option<(u32, u32, u32)>| {
        let mut frame = frame_drawing(rows);
        frame.texture_samples[0] = staging::quick_hash(&test.host, &movie);
        frame.texture_samples[MAX_TEXTURES] = staging::top_hash(&test.host, &movie);
        if let Some((start, words, value)) = after {
            fill(test, start, words, value);
        }
        test.render_count += 1;
        test.frame_number += 1;
        let start = FrameStart {
            frame_number: test.frame_number,
            render_count: test.render_count,
            smooth: test.smooth,
            loop_start_us: test.host.now as u32,
            ..Default::default()
        };
        let mut out = [Lookup::Unavailable; MAX_TEXTURES];
        test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
        let Lookup::Ready(drawn) = out[0] else { panic!("not ready: {:?}", out[0]) };
        (test.host.rows[&drawn.handle], test.host.contents[&drawn.handle], test.cache.moved_on(&frame))
    };
    let mut test = Test::new();
    fill(&mut test, RAM_START, 512 * 512, 0x1111_1111);
    assert_eq!(draw(&mut test, 272.0, None), (512, test.host.data_hash(&movie), 0), "new: whole");
    fill(&mut test, RAM_START, 512 * 272, 0x2222_2222);
    assert_eq!(draw(&mut test, 272.0, None), (272, test.host.data_hash(&top), 0), "changed, its draws read rows 0-271: those only");
    fill(&mut test, RAM_START, 512 * 272, 0x3333_3333);
    let shown = test.host.data_hash(&top);
    assert_eq!(draw(&mut test, 272.0, Some((below, 512 * 240, 0x4444_4444))), (272, shown, 0), "the rows below rewritten after the capture: shown");
    fill(&mut test, RAM_START, 512 * 272, 0x5555_5555);
    let (rows, _, moved_on) = draw(&mut test, 272.0, Some((RAM_START, 512 * 272, 0x6666_6666)));
    assert_eq!((rows, moved_on), (272, 1), "its drawn rows rewritten after the capture: moved on");
    assert_eq!(draw(&mut test, 272.6, None), (512, test.host.data_hash(&movie), 0), "unchanged, but a draw reads row 272: decoded whole now");
    fill(&mut test, RAM_START, 512 * 272, 0x7777_7777);
    assert_eq!(draw(&mut test, 272.0, None).0, 272);
    test.smooth = true;
    fill(&mut test, RAM_START, 512 * 272, 0x8888_8888);
    assert_eq!(draw(&mut test, 272.0, None).0, 512, "smooth mode (filters bilinearly): whole");
    fill(&mut test, RAM_START, 512 * 272, 0x9999_9999);
    assert_eq!(draw(&mut test, 272.0, None).0, 512, "smooth mode, changed: still whole");
}

/// Need for Speed Underground Rivals' intro movie (2026-12-11), as its dump
/// has it: a 3D strip of four screen-aligned quads (w 1) whose bottom edge,
/// v = 272/512 (texture scale 0.53125), lies at y = 273.00128, past the
/// screen; bilinear. The corners' bound reads row 272 (the other movie
/// buffer); the pixel centres inside the scissor (rows 0-271, centres down
/// to 271.75 at 2x, 271.5 at 1x) reach texel 270.75: rows 270 and 271.
#[test]
fn a_strip_past_the_screen_samples_only_the_rows_on_screen() {
    use crate::frame::FrameVertex;
    let corner = |x: f32, y: f32, u: f32, v: f32| FrameVertex { x, y, u, v, w: 1.0, color: !0, ..Default::default() };
    let columns = [(0.0, 0.0), (120.248795, 0.234375), (240.49759, 0.46875), (360.7464, 0.703125), (480.99518, 0.9375)];
    let mut corners = Vec::new();
    for pair in columns.windows(2) {
        let [(x0, u0), (x1, u1)] = [pair[0], pair[1]];
        let (top, bottom) = ((0.0, 0.0), (273.00128, 0.53125));
        let [a, b, c, d] = [corner(x0, top.0, u0, top.1), corner(x0, bottom.0, u0, bottom.1), corner(x1, top.0, u1, top.1), corner(x1, bottom.0, u1, bottom.1)];
        corners.extend([a, b, c, c, b, d]);
    }
    let scissor = [0.0, 0.0, 480.0, 272.0];
    let v = largest_sampled_v_of_triangles(&mut corners.iter().copied(), scissor).unwrap();
    let rows = |v: f32| crate::opaque_source::last_sampled_row(v, 512, true);
    assert_eq!(rows(0.53125), 272, "the corners' bound: row 272");
    assert!((v * 512.0 - 270.75).abs() < 0.01, "texel {}", v * 512.0);
    assert_eq!(rows(v), 271);

    // Perspective: v interpolated with 1/w. A triangle whose far corner
    // (w 4) is at the bottom: the centre half way down samples
    // (0.5 / 1 x 0 + 0.5 / 4 x 1) / (0.5 / 1 + 0.5 / 4) = 0.2, not 0.5.
    let near = |x: f32| FrameVertex { x, y: 0.0, v: 0.0, w: 1.0, ..Default::default() };
    let far = FrameVertex { x: 0.0, y: 200.0, v: 1.0, w: 4.0, ..Default::default() };
    let v = largest_sampled_v_of_triangles(&mut [near(0.0), near(200.0), far].into_iter(), [0.0, 0.0, 480.0, 100.0]).unwrap();
    assert!((v - 0.2).abs() < 0.001, "{v}");
    // Without a pixel centre inside the scissor: nothing sampled.
    let v = largest_sampled_v_of_triangles(&mut [near(0.0), near(200.0), far].into_iter(), [300.0, 0.0, 480.0, 100.0]).unwrap();
    assert_eq!(v, f32::MIN);
    let bad = FrameVertex { w: 0.0, ..far };
    assert_eq!(largest_sampled_v_of_triangles(&mut [near(0.0), near(200.0), bad].into_iter(), [0.0, 0.0, 480.0, 100.0]), None);
}

/// A movie frame drawn like Need for Speed's intro movie (bilinear, V
/// repeating, triangles past the bottom of the screen; 2026-12-11) whose
/// texture changed below its first 272 rows only is shown: 28-60 frames
/// of each 3.5 s were left out before. With V repeating, the filter's tap
/// above row 0 is the texture's last row (on the PSP too, 1/16 of it in
/// the first pixel row): only that row is read below the top rows, and
/// it doesn't count. A draw with a corner above v = 0 reads the bottom
/// rows for real: left out, as is a frame whose drawn rows changed.
#[test]
fn a_repeating_movie_frame_whose_drawn_rows_are_unchanged_is_shown() {
    use crate::frame::{draw_flags, Draw, FrameVertex};
    let movie = texture(RAM_START, 512, 512, format::ABGR8888);
    let next_frame = RAM_START + 512 * 272 * 4 + 0xb0;
    let fill = |test: &mut Test, start: u32, value: u32| {
        for word in 0..512 * 272 {
            test.host.write(start + 4 * word, value ^ word);
        }
    };
    // Triangles over the screen down to y = 273.00128 (v = 272/512 there),
    // their top at v = `top` texels.
    let frame_drawing = |top: f32, flags: u32| {
        let mut frame = crate::frame::new_boxed_frame();
        let index = frame.add_texture(movie).unwrap();
        let corner = |x: f32, y: f32| FrameVertex { x, y, u: x / 512.0, v: (top + y / 273.00128 * (272.0 - top)) / 512.0, w: 1.0, color: !0, ..Default::default() };
        let corners = [corner(0.0, 0.0), corner(0.0, 273.00128), corner(481.0, 0.0), corner(481.0, 0.0), corner(0.0, 273.00128), corner(481.0, 273.00128)];
        let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
        for corner in corners {
            frame.add_corner(first_vertex, corner).unwrap();
        }
        let draw = Draw { first_vertex, first_index, texture: index, flags: draw_flags::TEXTURED | flags, scissor_right: 479, scissor_bottom: 271, ..Default::default() };
        frame.finish_draw(draw);
        frame
    };
    let moved_on = |top: f32, flags: u32, rewrite: u32| {
        let mut test = Test::new();
        fill(&mut test, RAM_START, 0x1111_1111);
        fill(&mut test, next_frame, 0x3333_3333);
        let mut frame = frame_drawing(top, flags);
        frame.texture_samples[0] = staging::quick_hash(&test.host, &movie);
        frame.texture_samples[MAX_TEXTURES] = staging::top_hash(&test.host, &movie);
        fill(&mut test, rewrite, 0x2222_2222);
        let start = FrameStart { frame_number: 1, render_count: 1, loop_start_us: test.host.now as u32, ..Default::default() };
        let mut out = [Lookup::Unavailable; MAX_TEXTURES];
        test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
        assert!(matches!(out[0], Lookup::Ready(_)));
        test.cache.moved_on(&frame)
    };
    let linear = draw_flags::LINEAR_FILTER;
    assert_eq!(moved_on(0.0, linear, next_frame), 0, "rows 0-271 and the wrap's tap above row 0: shown");
    assert_eq!(moved_on(0.0, linear | draw_flags::CLAMP_V, next_frame), 0, "V clamped: shown");
    assert_eq!(moved_on(0.0, 0, next_frame), 0, "nearest: shown");
    assert_eq!(moved_on(-2.0, linear, next_frame), 1, "a corner above v = 0 reads the bottom rows: left out");
    assert_eq!(moved_on(0.0, linear | draw_flags::MIPS, next_frame), 1, "mip levels: left out");
    assert_eq!(moved_on(0.0, linear, RAM_START), 1, "the drawn rows rewritten: left out");
    // A decode down to the top rows leaves the last row as it was: a draw
    // that taps it gets the texture whole (`decodes_top_rows`).
    let frame = frame_drawing(0.0, linear);
    assert!(reads_only_top_rows(&frame, 0, false, WrapTap::Counts) == false);
    assert!(reads_only_top_rows(&frame, 0, false, WrapTap::Ignored));
    let frame = frame_drawing(0.0, linear | draw_flags::CLAMP_V);
    assert!(reads_only_top_rows(&frame, 0, false, WrapTap::Counts));
}

/// Persona 2's movies (2026-12-19): columns over the whole screen, one texel
/// to a pixel, bilinear, the texture's rows from 272 on the other movie
/// buffer. The last pixel row at 2x would mix row 272 in, but such a draw
/// takes the GE's own samples (core texel_grid): the texel, or with it 1/16
/// of the one above. Up to a third of the movie's frames were left out for it.
#[test]
fn a_draw_on_the_texel_grid_reads_no_row_below_its_own() {
    use crate::frame::{draw_flags, Draw, FrameVertex};
    let reads_top_rows = |bottom: f32, v: f32| {
        let mut frame = crate::frame::new_boxed_frame();
        let index = frame.add_texture(texture(RAM_START, 512, 512, format::ABGR8888)).unwrap();
        let corner = |x: f32, y: f32| FrameVertex { x, y, u: x / 512.0, v: y / bottom * v / 512.0, w: 1.0, color: !0, ..Default::default() };
        let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
        for at in [corner(0.0, 0.0), corner(64.0, 0.0), corner(0.0, bottom), corner(0.0, bottom), corner(64.0, 0.0), corner(64.0, bottom)] {
            frame.add_corner(first_vertex, at).unwrap();
        }
        let flags = draw_flags::TEXTURED | draw_flags::LINEAR_FILTER | draw_flags::CLAMP_U | draw_flags::CLAMP_V;
        frame.finish_draw(Draw { first_vertex, first_index, texture: index, flags, scissor_right: 479, scissor_bottom: 271, ..Default::default() });
        reads_only_top_rows(&frame, 0, false, WrapTap::Counts)
    };
    assert!(reads_top_rows(272.0, 272.0), "one texel to a pixel: rows 0-271");
    assert!(!reads_top_rows(271.0, 272.0), "stretched: the filter mixes row 272 in");
    assert!(!reads_top_rows(272.0, 273.0), "row 272 itself");
}

/// Final Fantasy's battle start (2026-12-19): the light rays are drawn over a
/// copy of the last frame, 510 sprites of 16x16 pixels, one texel to a pixel,
/// bilinear, from a 512x512 5551 texture whose rows from 272 on lie in the
/// next copy (0x44040 bytes further), which the game fills meanwhile. 2-3
/// frames of each start were left out for those rows, which no pixel shows.
/// A copy rewritten in its drawn rows still leaves the frame out.
#[test]
fn a_ray_frame_is_shown_while_the_game_fills_the_next_frame_copy() {
    use crate::frame::{draw_flags, Draw, FrameVertex};
    let copy = TextureDescriptor { swizzled: 1, ..texture(RAM_START, 512, 512, format::ABGR5551) };
    let next_copy = RAM_START + 0x44040;
    let fill = |test: &mut Test, start: u32, value: u32| {
        for word in 0..512 * 272 / 2 {
            test.host.write(start + 4 * word, value ^ word);
        }
    };
    let mut frame = crate::frame::new_boxed_frame();
    let index = frame.add_texture(copy).unwrap();
    let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
    let corner = |x: u32, y: u32| FrameVertex { x: x as f32, y: y as f32, u: x as f32 / 512.0, v: y as f32 / 512.0, w: 1.0, color: !0, ..Default::default() };
    for (x, y) in (0..272).step_by(16).flat_map(|y| (0..480).step_by(16).map(move |x| (x, y))) {
        let (right, bottom) = (x + 16, y + 16);
        for at in [corner(x, y), corner(right, y), corner(x, bottom), corner(right, y), corner(right, bottom), corner(x, bottom)] {
            frame.add_corner(first_vertex, at).unwrap();
        }
    }
    let flags = draw_flags::TEXTURED | draw_flags::LINEAR_FILTER | draw_flags::CLAMP_U | draw_flags::CLAMP_V | draw_flags::RECTANGLES;
    frame.finish_draw(Draw { first_vertex, first_index, texture: index, flags, scissor_right: 479, scissor_bottom: 271, ..Default::default() });
    assert_eq!(frame.draws()[0].vertex_count, 510 * 6);
    let mut moved_on = |rewrite: u32| {
        let mut test = Test::new();
        fill(&mut test, RAM_START, 0x1111_1111);
        fill(&mut test, next_copy, 0x3333_3333);
        frame.texture_samples[0] = staging::quick_hash(&test.host, &copy);
        frame.texture_samples[MAX_TEXTURES] = staging::top_hash(&test.host, &copy);
        fill(&mut test, rewrite, 0x2222_2222);
        let start = FrameStart { frame_number: 1, render_count: 1, loop_start_us: test.host.now as u32, ..Default::default() };
        let mut out = [Lookup::Unavailable; MAX_TEXTURES];
        test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
        assert!(matches!(out[0], Lookup::Ready(_)));
        (test.cache.moved_on(&frame), test.cache.take_stats().top_rows_kept)
    };
    assert_eq!(moved_on(next_copy), (0, 1), "the next copy filled: the frame drew none of it, shown");
    assert_eq!(moved_on(RAM_START), (1, 0), "the rows it drew rewritten: left out");
}

/// A decode of a texture's first 272 rows (`TOP_ROW_DECODES`) gives the
/// same texels in those rows as the whole decode, for every format the
/// cache decodes on the CPU, swizzled or not, staged whole or compact (a
/// buffer wider than the texture): its staged bytes are the whole
/// staging's first bytes, and every decoder goes row by row.
#[test]
fn a_top_rows_decode_gives_the_whole_decodes_first_rows() {
    let mut host = FakeHost::new();
    for (k, word) in host.ram.iter_mut().enumerate() {
        *word = (k as u32).wrapping_mul(0x9E37_79B9) ^ (k as u32 >> 7);
    }
    let palette: Vec<u32> = (0..256u32).map(|k| k.wrapping_mul(0x0101_0F07) | 0x0300_0000).collect();
    let formats = [format::ABGR8888, format::BGR5650, format::ABGR5551, format::ABGR4444, format::CLUT8, format::CLUT4];
    for texture_format in formats {
        for swizzled in [0u8, 1] {
            for buffer_width in [512u32, 1024] {
                let whole = TextureDescriptor { buffer_width, swizzled, ..texture(RAM_START, 512, 512, texture_format) };
                let top = TextureDescriptor { height: texture::TOP_SAMPLE_ROWS as u16, ..whole };
                let what = format!("format {texture_format} swizzled {swizzled} buffer {buffer_width}");
                let (whole_layout, top_layout) = (StagedLayout::of(&whole), StagedLayout::of(&top));
                assert_eq!(top_layout.as_texture, TextureDescriptor { height: top.height, ..whole_layout.as_texture }, "{what}");
                let mut staged = vec![0u8; STAGING_SIZE];
                let size = stage(&host, &whole, &whole_layout, &mut staged) as usize;
                let mut staged_top = vec![0u8; STAGING_SIZE];
                let top_size = stage(&host, &top, &top_layout, &mut staged_top) as usize;
                assert!(top_size > 0 && top_size < size, "{what}");
                assert_eq!(staged_top[..top_size], staged[..top_size], "{what}: the whole staging's first bytes");
                // Each decoder the Vita host uses, rows of 512 texels; the
                // first 272 rows' bytes.
                let decode = |data: &[u8], as_texture: &TextureDescriptor| -> Vec<u8> {
                    let (stride, rows) = (512, as_texture.height as usize);
                    let top_rows = texture::TOP_SAMPLE_ROWS as usize;
                    if texture::is_vita_palette_format(texture_format) {
                        let mut out = vec![0u8; stride * rows];
                        texture::decode_palette_indices(data, as_texture, &mut out, stride).unwrap();
                        out.truncate(stride * top_rows);
                        out
                    } else if texture::is_vita_16_bit_format(texture_format) {
                        let mut out = vec![0u8; stride * 2 * rows];
                        texture::decode_16_bit(data, as_texture, &mut out, stride).unwrap();
                        out.truncate(stride * 2 * top_rows);
                        out
                    } else {
                        let mut out = vec![0u32; stride * rows];
                        texture::decode_texture(data, as_texture, &palette, &mut out, stride).unwrap();
                        out[..stride * top_rows].iter().flat_map(|texel| texel.to_le_bytes()).collect()
                    }
                };
                let from_whole = decode(&staged[..size], &whole_layout.as_texture);
                assert_eq!(decode(&staged_top[..top_size], &top_layout.as_texture), from_whole, "{what}");
                // Staged whole for the hash, decoded down to the top rows.
                assert_eq!(decode(&staged[..top_layout.size as usize], &top_layout.as_texture), from_whole, "{what}");
            }
        }
    }
}

/// The top sample's words lie in the first 272 rows, for any row pitch.
#[test]
fn the_top_sample_covers_the_first_272_rows_only() {
    let movie = texture(RAM_START, 512, 512, format::ABGR8888);
    assert_eq!(texture::top_sample_words(&movie), Some(512 * 272));
    let wide = TextureDescriptor { buffer_width: 1024, ..texture(RAM_START, 512, 512, format::BGR5650) };
    assert_eq!(texture::top_sample_words(&wide), Some(1024 * 2 * 272 / 4));
    assert_eq!(texture::top_sample_words(&texture(RAM_START, 512, 272, format::ABGR8888)), None, "not taller: the whole sample is it");
    assert_eq!(texture::top_sample_words(&texture(RAM_START, 256, 512, format::DXT1)), None);
    let positions = texture::top_sample_positions(&movie).unwrap();
    assert!(positions.iter().all(|&position| position < 512 * 272));
}

/// Screen rectangles are sampled at pixel centres only, at scale 1 and 2:
/// the bottom edge's v is never reached, on the grid or off it.
#[test]
fn a_rectangle_is_sampled_at_its_pixel_centres_only() {
    use crate::frame::FrameVertex;
    // One quad, y from `top` to `bottom`, v (texels of 512) along y.
    let quad = |top: f32, bottom: f32, v_top: f32, v_bottom: f32| {
        let corner = |y: f32, v: f32| FrameVertex { y, v: v / 512.0, ..Default::default() };
        let (a, b) = (corner(top, v_top), corner(bottom, v_bottom));
        [a, a, b, a, b, b]
    };
    let largest = |corners: [FrameVertex; 6]| largest_sampled_v_of_quads(corners.iter()).map(|v| v * 512.0);
    assert_eq!(largest(quad(0.0, 272.0, 0.0, 272.0)), Some(271.75), "the movie: the last centre at 2x");
    assert_eq!(largest(quad(0.0, 271.9, 0.0, 271.9)), Some(271.75), "an edge off the grid");
    assert_eq!(largest(quad(0.0, 136.0, 0.0, 272.0)), Some(271.5), "stretched: 2 texels a pixel");
    assert_eq!(largest(quad(0.0, 272.0, 272.0, 0.0)), Some(271.75), "flipped: the top centre");
    assert_eq!(largest(quad(10.1, 10.2, 0.0, 300.0)), None, "no centre: nothing known");
    let skewed = { let mut q = quad(0.0, 272.0, 0.0, 272.0); q[1].v = 0.1; q };
    assert_eq!(largest(skewed), None, "not one v per edge: unknown");
}

/// `gpu::stages_as_texels` says yes only where the Vita host's decode
/// writes the staged bytes as they are, row for row into GXM's rows (the
/// width rounded up to 8 texels): every format, swizzled or not, buffers
/// wider than the texture, widths off the 8-texel grid, IGNORE_ALPHA, the
/// smooth mode. Each layout it accepts is staged straight into the
/// texture (`STAGE_INTO_TEXTURES`), skipping the decode.
#[test]
fn a_texture_staged_into_its_memory_holds_what_its_decode_would() {
    use crate::frame::texture_flags;
    let mut host = FakeHost::new();
    for (k, word) in host.ram.iter_mut().enumerate() {
        *word = (k as u32).wrapping_mul(0x9E37_79B9) ^ (k as u32 >> 5);
    }
    let palette: Vec<u32> = (0..256u32).map(|k| k.wrapping_mul(0x0101_0F07) | 0x0300_0000).collect();
    let formats = [format::ABGR8888, format::BGR5650, format::ABGR5551, format::ABGR4444, format::CLUT8, format::CLUT4];
    let mut accepted = HashMap::new();
    for texture_format in formats {
        for swizzled in [0u8, 1] {
            for (width, height) in [(512u16, 272u16), (64, 32), (24, 8), (20, 8), (4, 8)] {
                for wider in [0u32, 16] {
                    for flags in [0u16, texture_flags::IGNORE_ALPHA] {
                        for smooth in [false, true] {
                            let wanted = TextureDescriptor {
                                buffer_width: width as u32 + wider,
                                swizzled,
                                flags,
                                ..texture(RAM_START, width, height, texture_format)
                            };
                            let layout = StagedLayout::of(&wanted);
                            let gpu_format = GpuFormat::for_texture(&wanted, smooth, false);
                            if !gpu::stages_as_texels(&layout.as_texture, gpu_format, smooth) {
                                continue;
                            }
                            let what = format!("format {texture_format} swizzled {swizzled} {width}x{height} wider {wider} flags {flags} smooth {smooth}");
                            *accepted.entry(texture_format).or_insert(0) += 1;
                            let mut staged = vec![0u8; layout.size as usize];
                            assert_eq!(stage(&host, &wanted, &layout, &mut staged), layout.size, "{what}");
                            // The Vita host's decode (vita/src/textures.rs).
                            let texel_bytes = gpu_format.texel_bytes() as usize;
                            let stride = (width as usize).div_ceil(8) * 8 * texel_bytes;
                            let as_texture = &layout.as_texture;
                            let decoded: Vec<u8> = if gpu_format.is_16_bit() {
                                let mut out = vec![0u8; stride * height as usize];
                                texture::decode_16_bit(&staged, as_texture, &mut out, stride / 2).unwrap();
                                out
                            } else {
                                let mut pixels = vec![0u32; stride / 4 * height as usize];
                                texture::decode_texture(&staged, as_texture, &palette, &mut pixels, stride / 4).unwrap();
                                if smooth {
                                    texture::bleed_transparent_texels(&mut pixels, width as usize, height as usize, stride / 4);
                                }
                                pixels.iter().flat_map(|texel| texel.to_le_bytes()).collect()
                            };
                            assert_eq!(decoded, staged, "{what}: the decode copies the staged bytes");
                        }
                    }
                }
            }
        }
    }
    // Linear, unflagged, in whole 8-texel rows, not smooth: 8888 and the
    // three 16-bit formats, staged whole or compact (2 widths x 2 buffers).
    for texture_format in [format::ABGR8888, format::BGR5650, format::ABGR5551, format::ABGR4444] {
        assert_eq!(accepted.get(&texture_format), Some(&6), "format {texture_format}: (512, 64, 24 wide) x (buffer = width, wider)");
    }
    assert_eq!(accepted.len(), 4, "palette formats never: {accepted:?}");
}

/// Kenka Bancho's intro movie (a changing 512x512 8888 texture) is staged
/// into the texture and shows the bytes of the rows staged, as a decode
/// from the staging buffer would; swizzled or with IGNORE_ALPHA it is
/// decoded as before.
#[test]
fn a_movie_frame_is_staged_straight_into_its_texture() {
    use crate::frame::texture_flags;
    let movie = texture(RAM_START, 512, 512, format::ABGR8888);
    let mut test = Test::new();
    for round in 0..3u32 {
        for word in 0..512 * 512 {
            test.host.write(RAM_START + 4 * word, word.wrapping_mul(0x0101_0101) ^ round);
        }
        let Lookup::Ready(texture) = test.use_texture(&movie) else { panic!("round {round}: not ready") };
        let rows = test.host.rows[&texture.handle];
        let staged = TextureDescriptor { height: rows, ..movie };
        assert_eq!(test.host.contents[&texture.handle], test.host.data_hash(&staged), "round {round}, {rows} rows");
    }
    assert_eq!(test.host.stages_into, 3);
    assert_eq!(test.cache.stats.staged_into_textures, 3);
    for (what, other) in [
        ("swizzled", TextureDescriptor { swizzled: 1, address: RAM_START + 0x10_0000, ..movie }),
        ("IGNORE_ALPHA", TextureDescriptor { flags: texture_flags::IGNORE_ALPHA, address: RAM_START + 0x20_0000, ..movie }),
    ] {
        let before = test.host.stages_into;
        assert!(matches!(test.use_texture(&other), Lookup::Ready(_)), "{what}");
        assert_eq!(test.host.stages_into, before, "{what}: decoded");
    }
}

/// Persona 2's battles (2026-12-19): the running figure's animation step is
/// unpacked into rows 0-79 of one 256x512 CLUT4 sheet for nearly every
/// picture, between the GE sync of one frame and that frame's decode on the
/// display. Frame n drew step n; by its decode the sheet holds step n + 1:
/// the frame was left out, or, once the sheet counted as volatile, shown
/// with the next step's figure. With the capture's copies
/// (`texture_copies`) every frame shows its own step.
#[test]
fn a_sheet_rewritten_before_its_decode_shows_the_step_the_ge_drew() {
    use crate::frame::{draw_flags, Draw, FrameVertex};
    use crate::texture_copies;
    let _lock = texture_copies::TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let sheet = texture(RAM_START, 256, 512, format::CLUT4);
    let top = TextureDescriptor { height: 272, ..sheet };
    // Step `step` of the figure: rows 0-79, 5 words wide (32 to a row).
    let unpack = |host: &mut FakeHost, step: u32| {
        for row in 0..80 {
            for column in 0..5 {
                host.write(RAM_START + 128 * row + 4 * column, (step + 1).wrapping_mul(0x0101_0101) ^ row);
            }
        }
    };
    // Steps `steps` drawn one after the other (a pause where the step stays
    // the same); per frame whether it showed its own step, and how many
    // frames were left out.
    let play = |copies: bool, steps: &[u32]| {
        texture_copies::watch_none();
        texture_copies::ENABLED.store(copies, Ordering::Relaxed);
        let mut test = Test::new();
        for word in 0..256 * 512 / 8 {
            test.host.write(RAM_START + 4 * word, word);
        }
        let mut watcher = texture_copies::Watcher::new();
        let (mut own, mut left_out, mut copied) = (Vec::new(), 0, 0);
        for (n, &step) in steps.iter().enumerate() {
            unpack(&mut test.host, step);
            let mut frame = crate::frame::new_boxed_frame();
            let index = frame.add_texture(sheet).unwrap();
            let corner = |x: f32, y: f32| FrameVertex { x, y, u: x / 256.0, v: y / 512.0, w: 1.0, color: !0, ..Default::default() };
            let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
            for at in [corner(0.0, 0.0), corner(40.0, 0.0), corner(0.0, 80.0), corner(40.0, 0.0), corner(40.0, 80.0), corner(0.0, 80.0)] {
                frame.add_corner(first_vertex, at).unwrap();
            }
            let flags = draw_flags::TEXTURED | draw_flags::CLAMP_U | draw_flags::CLAMP_V | draw_flags::RECTANGLES;
            frame.finish_draw(Draw { first_vertex, first_index, texture: index, flags, ..Default::default() });
            // The capture, while the GE sync holds the game.
            frame.texture_samples[0] = staging::quick_hash(&test.host, &sheet);
            frame.texture_samples[MAX_TEXTURES] = staging::top_hash(&test.host, &sheet);
            let held = test.host.words(RAM_START, 64 * 1024).unwrap().to_vec();
            if let Some(place) = texture_copies::watched(RAM_START) {
                let sample = texture_copies::sample(&sheet, &mut |positions, out| {
                    out.iter_mut().zip(positions).for_each(|(out, &position)| *out = held[position]);
                    true
                });
                if watcher.changed(place, (RAM_START, 64 * 1024), sample.unwrap()) {
                    frame.texture_copies[0] = texture_copies::TextureCopy { address: RAM_START, bytes: 64 * 1024, data: held.as_ptr() as *const u8 };
                    frame.texture_copy_count = 1;
                    copied += 1;
                }
            }
            let wanted = [test.host.data_hash(&sheet), test.host.data_hash(&top)];
            // The game goes on: the next step.
            if let Some(&next) = steps.get(n + 1) {
                unpack(&mut test.host, next);
            }
            test.render_count += 1;
            let start = FrameStart { frame_number: n as u32 + 1, render_count: test.render_count, loop_start_us: test.host.now as u32, ..Default::default() };
            let mut out = [Lookup::Unavailable; MAX_TEXTURES];
            test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
            assert!(test.host.copy.data.is_null(), "back to PSP memory after the lookup");
            let shown = test.cache.moved_on(&frame) == 0;
            left_out += !shown as u32;
            own.push(shown && wanted.contains(&test.host.shows(out[0])));
        }
        texture_copies::ENABLED.store(true, Ordering::Relaxed);
        texture_copies::watch_none();
        (own.iter().filter(|&&own| !own).count(), left_out, copied)
    };
    // Standing for 20 frames, then running: 40 steps, then standing again.
    let steps: Vec<u32> = (0..80).map(|n: u32| n.clamp(20, 60)).collect();
    let (wrong, left_out, _) = play(false, &steps);
    assert!(wrong >= 30 && left_out > 0, "before: {wrong} of 80 frames wrong, {left_out} of them left out");
    assert_eq!(play(true, &steps), (0, 0, 40), "every frame its own step, a copy for each of the 40 changes");
}

/// Final Fantasy's battle textures (2026-12-20, frame 5394 of a render log):
/// up to 16 in RAM, most 256x128 with 4- or 8-bit indices, one 512x512
/// background.
fn battle_textures() -> Vec<TextureDescriptor> {
    let mut address = RAM_START;
    let sizes = [(512, 512, format::CLUT8)].into_iter().chain([(256, 128, format::CLUT4); 8]).chain([(256, 128, format::CLUT8); 7]);
    let make = |(width, height, texture_format): (u16, u16, u8)| {
        let mut wanted = texture(address, width, height, texture_format);
        address += texture::data_size(&wanted).unwrap();
        wanted.clut_format = 3 | 0xFF << 8; // 8888 entries
        (wanted.palette_word_count, wanted.palette_hash) = (if texture_format == format::CLUT4 { 16 } else { 256 }, 7);
        wanted
    };
    sizes.map(make).collect()
}

impl Test {
    /// The display waits for a frame that lists `textures` (as the capture
    /// wrote them) and decodes the new ones, the frame's palette words being
    /// `words` just now.
    fn prefetch_list(&mut self, textures: &[TextureDescriptor], words: &[u32]) -> Vec<Prefetched> {
        let start = FrameStart { render_count: self.render_count + 1, loop_start_us: self.host.now as u32, ..Default::default() };
        let levels = crate::frame::TextureLevels::default();
        let look = |wanted: &TextureDescriptor| self.cache.prefetch_listed(&mut self.host, &mut self.staging, words, textures, wanted, &levels, &start);
        textures.iter().map(look).collect()
    }
}

/// The battle appears: its textures left the arena since the last battle and
/// take more than the deadline, so the frame was held, and lost as the next
/// one was there a refresh later. Decoded in the wait before (the capture
/// had walked the frame ~11 ms before its flip), they are all there, the
/// same pixels.
#[test]
fn a_battles_first_frame_finds_its_textures_decoded_in_the_wait_before() {
    let textures = battle_textures();
    let run = |listed: bool| {
        let mut test = Test::new();
        load_new_picture(&mut test, 3);
        test.idle_frames(1);
        test.host.decode_us = 1_000;
        if listed {
            assert!(test.prefetch_list(&textures, &[]).iter().all(|&result| result == Prefetched::Decoded));
            assert!(test.prefetch_list(&textures, &[]).iter().all(|&result| result == Prefetched::Cached));
        }
        let lookups = test.frame(&textures);
        for (wanted, &lookup) in textures.iter().zip(&lookups).filter(|(_, &lookup)| lookup != Lookup::Waiting) {
            assert_eq!(test.host.shows(lookup), test.host.data_hash(wanted));
        }
        (lookups.iter().filter(|&&lookup| lookup == Lookup::Waiting).count(), test.host.decodes)
    };
    assert_eq!(run(false), (3, 13), "held past the deadline");
    assert_eq!(run(true), (0, 16), "shown, nothing decoded twice");
}

/// The list gives a texture before its palette's words are there for sure.
/// The index texture is the same either way; "opaque with this palette" is
/// only said of the words it was worked out from.
#[test]
fn a_listed_texture_is_called_opaque_only_with_the_palette_seen() {
    let mut sky = texture(RAM_START, 32, 32, format::CLUT8);
    (sky.clut_format, sky.palette_word_count, sky.palette_offset) = (3 | 0xFF << 8, 256, 16);
    sky.palette_hash = 2; // the palette's index while the frame is recorded
    let palette = |transparent: usize| (0..256).map(|i| if i == transparent { 0xFF } else { 0xFF00_0000 | i as u32 }).collect::<Vec<u32>>();
    let opaque_rows = |seen: &[u32], drawn: &[u32]| {
        let mut test = Test::new();
        for word in 0..32 * 32 / 4 {
            test.host.write(RAM_START + 4 * word, 0x0102_0304);
        }
        test.idle_frames(1);
        let seen: Vec<u32> = [0; 16].iter().chain(seen).copied().collect();
        assert_eq!(test.prefetch_list(&[sky], &seen), [Prefetched::Decoded]);
        test.frame(&[]);
        // The finished frame's: the hash of its words.
        let finished = TextureDescriptor { palette_hash: texture::hash_words(drawn), palette_offset: 0, ..sky };
        let start = FrameStart { render_count: test.cache.render_count, ..Default::default() };
        let levels = crate::frame::TextureLevels::default();
        let lookup = test.cache.look_up_one(&mut test.host, &mut test.staging, drawn, &[finished], &finished, &levels, (0, 0), TextureCopy::NONE, 0, &start, None);
        assert!(matches!(lookup, Lookup::Ready(_)));
        assert_eq!(test.host.decodes, 1);
        test.cache.opaque_rows(0)
    };
    assert_eq!(opaque_rows(&palette(200), &palette(200)), texture::ALL_ROWS_OPAQUE, "the words were there");
    assert_eq!(opaque_rows(&palette(200), &palette(3)), 0, "another palette by the frame's end (texels use entry 3)");
    assert_eq!(opaque_rows(&[], &palette(200)), 0, "no words yet: not known");
}

/// Left to the frame: pictures the game makes itself (rewritten nearly
/// every frame), what isn't kept as indices under the smooth filter, VRAM.
#[test]
fn listed_textures_left_to_their_frame() {
    let mut test = Test::new();
    let copy = texture(RAM_START, 512, 512, format::ABGR5551);
    let sheet = texture(RAM_START, 64, 64, format::CLUT8);
    let tiles = texture(VRAM_START, 64, 64, format::CLUT8);
    test.idle_frames(1);
    assert_eq!(test.prefetch_list(&[copy, sheet, tiles], &[]), [Prefetched::Skipped, Prefetched::Decoded, Prefetched::Skipped]);
    test.smooth = true;
    test.idle_frames(1);
    let start = FrameStart { smooth: true, ..Default::default() };
    let levels = crate::frame::TextureLevels::default();
    assert_eq!(test.cache.prefetch_listed(&mut test.host, &mut test.staging, &[], &[sheet], &sheet, &levels, &start), Prefetched::Skipped);
}

/// Final Fantasy's battles load a message window's 64 KiB into VRAM and draw
/// it at once. The frame's plan asks for the copy, which is there ~4 ms
/// later. The frame waits for that (the Vita's `wait_for_copies`) and looks
/// the texture up again: this frame's pixels, the other textures looked up
/// once.
#[test]
fn a_frame_takes_its_new_vram_texture_once_the_copy_is_there() {
    let window = texture(VRAM_START + 0x17_8000, 512, 128, format::CLUT8);
    let wanted = [small_texture(RAM_START), window, small_texture(RAM_START + 0x1_0000)];
    let mut frame = crate::frame::new_boxed_frame();
    for texture in wanted {
        frame.add_texture(texture);
    }
    let mut test = Test::new();
    let mut out = [Lookup::Unavailable; MAX_TEXTURES];
    let start = FrameStart { frame_number: 1, render_count: 1, loop_start_us: test.host.now as u32, ..Default::default() };
    // Published, its plan not yet: the plan on its way counts as a request
    // (`capture::vram_state`). Then the request itself, then the copy.
    test.host.vram.generation = 1;
    test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
    assert!(matches!(out[0], Lookup::Ready(_)) && matches!(out[2], Lookup::Ready(_)));
    assert_eq!(out[1], Lookup::Waiting);
    assert!(misses_vram_copy(&test.host, &window) && !misses_vram_copy(&test.host, &wanted[0]));
    test.host.write(window.address, 0xABCD); // what the copy brings
    test.host.now += 4_000;
    test.host.vram.copied_generation = 1;
    assert!(!misses_vram_copy(&test.host, &window));
    let others = (out[0], out[2]);
    test.cache.resume_lookups(&test.host, start.loop_start_us);
    test.cache.look_up_rest(&mut test.host, &mut test.staging, &frame, &start, &mut out);
    assert_eq!(test.host.shows(out[1]), test.host.data_hash(&window));
    assert_eq!((out[0], out[2]), others);
    assert_eq!((test.host.decodes, test.cache.take_stats().finds), (3, 4), "the others not looked up again");
}

/// Persona 2's movies (2026-12-20): two 512x512 8888 buffers in turn, each
/// one's rows from 272 on the other's first rows, drawn one texel to a pixel
/// in 64-pixel strips. A frame drawing `movie` as the memory is now, and
/// `others` beside it.
fn movie_strips(host: &FakeHost, movie: TextureDescriptor, others: &[TextureDescriptor]) -> Box<Frame> {
    use crate::frame::{draw_flags, Draw, FrameVertex};
    let mut frame = crate::frame::new_boxed_frame();
    let index = frame.add_texture(movie).unwrap();
    for x in (0..480).step_by(64) {
        let corner = |x: u32, y: u32| FrameVertex { x: x as f32, y: y as f32, u: x as f32 / 512.0, v: y as f32 / 512.0, w: 1.0, color: !0, ..Default::default() };
        let (first_vertex, first_index) = (frame.vertices().len() as u32, frame.indices().len() as u32);
        for at in [corner(x, 0), corner(x + 64, 0), corner(x, 272), corner(x, 272), corner(x + 64, 0), corner(x + 64, 272)] {
            frame.add_corner(first_vertex, at).unwrap();
        }
        let flags = draw_flags::TEXTURED | draw_flags::LINEAR_FILTER | draw_flags::CLAMP_U | draw_flags::CLAMP_V;
        frame.finish_draw(Draw { first_vertex, first_index, texture: index, flags, scissor_right: 479, scissor_bottom: 271, ..Default::default() });
    }
    frame.texture_samples[0] = staging::quick_hash(host, &movie);
    frame.texture_samples[MAX_TEXTURES] = staging::top_hash(host, &movie);
    for &other in others {
        frame.add_texture(other).unwrap();
    }
    frame
}

/// For the tests that need `KEEP_TURNS` as it is: one switches it off.
static KEEP_TURNS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Persona 2's ending movie (2026-12-20): a new picture a frame, now and then
/// the last one again, other textures using the arena so that it holds four
/// of the movie's. Five are in use at a time, so every fifth lies in main
/// memory, which is short: it was given up while the other buffer was drawn
/// and decoded whole as a new one in the next frame. The Vita's counters
/// said so: decodes = top row decodes + evictions in each of 31 seconds
/// (874 of 980 top rows only, 106 evictions). Kept, every picture is
/// decoded once, down to its drawn rows, with no more memory.
#[test]
fn a_movies_other_buffer_stays_cached_while_main_memory_is_short() {
    let _lock = KEEP_TURNS_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    // `hold`: how many frames draw each picture; `short`: main memory free
    // without the movie. Per 200 frames after the start: pictures, decodes,
    // top row decodes, evictions; then the most bytes of textures at a time.
    let play = |keep: bool, hold: u32, short: u32| {
        KEEP_TURNS.store(keep, Ordering::Relaxed);
        let mut test = Test::new();
        test.host.arena_bytes = 6 * 1024 * 1024;
        test.host.memory = short;
        let others: Vec<_> = (0..96).map(|i| small_texture(RAM_START + 0x20_0000 + i * 0x100)).collect();
        let (mut pictures, mut buffer, mut most) = (0u32, 0, 0);
        for n in 0..300u32 {
            if n == 100 {
                test.cache.take_stats();
                pictures = 0;
            }
            if n % hold == 0 && n % 14 != 13 {
                pictures += 1;
                buffer ^= 1;
                for word in 0..512 * 272 {
                    test.host.write(RAM_START + buffer * 0x8_8000 + 4 * word, (n + 1) << 20 ^ word);
                }
            }
            let movie = texture(RAM_START + buffer * 0x8_8000, 512, 512, format::ABGR8888);
            let frame = movie_strips(&test.host, movie, &others);
            test.render_count += 1;
            let start = FrameStart { frame_number: test.render_count, render_count: test.render_count, loop_start_us: test.host.now as u32, ..Default::default() };
            let mut out = [Lookup::Unavailable; MAX_TEXTURES];
            test.cache.textures_for_frame(&mut test.host, &mut test.staging, &frame, start, &mut out);
            assert_eq!(test.cache.moved_on(&frame), 0);
            // The picture drawn is this frame's: its top rows, or all.
            let Lookup::Ready(drawn) = out[0] else { panic!("frame {n}: {:?}", out[0]) };
            let shown = TextureDescriptor { height: test.host.rows[&drawn.handle], ..movie };
            assert_eq!(test.host.contents[&drawn.handle], test.host.data_hash(&shown), "frame {n}");
            most = most.max(test.cache.bytes());
        }
        KEEP_TURNS.store(true, Ordering::Relaxed);
        let stats = test.cache.take_stats();
        assert_eq!(stats.create_failures, 0);
        ((pictures, stats.decodes, stats.top_row_decodes, stats.evictions), most)
    };
    let mib = 1024 * 1024;
    let (before, most_before) = play(false, 1, 5 * mib);
    let (after, most_after) = play(true, 1, 5 * mib);
    println!("per 200 frames: pictures, decodes, top rows, evictions: before {before:?}, after {after:?}");
    let (pictures, decodes, top_rows, evictions) = before;
    assert!(decodes == pictures && evictions > pictures / 8 && top_rows + evictions == decodes, "before: {before:?}");
    assert_eq!(after, (pictures, pictures, pictures, 0), "every picture's drawn rows, once");
    assert!(most_after <= most_before, "no more memory: {most_after} and {most_before}");
    // Each picture in two frames (a 60 fps display loop): the other buffer
    // was last used three frames ago when its turn comes.
    let (twice, _) = play(true, 2, 5 * mib);
    assert!(twice.1 == twice.2 && twice.3 == 0, "{twice:?}");
}

/// The other side of it: a picture no frame draws any more leaves main
/// memory a few frames later, a picture less tall than that at once, and
/// with less than `MEMORY_MINIMUM` free both at once, as before.
#[test]
fn a_movie_that_ended_gives_its_main_memory_back() {
    let _lock = KEEP_TURNS_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    // `memory`: free without the movie, from the frame after it on.
    let leaves_after = |height: u16, memory: u32| {
        let mut test = Test::new();
        test.use_texture(&texture(RAM_START, 512, height, format::ABGR8888));
        test.cache.take_stats();
        test.host.memory = memory;
        (1..20).find(|_| {
            test.idle_frames(1);
            test.cache.take_stats().evictions == 1
        })
    };
    let mib = 1024 * 1024;
    assert_eq!(leaves_after(512, 5 * mib), Some(RETIRE_FRAMES + 1));
    assert_eq!(leaves_after(256, 5 * mib), Some(2));
    // (1 MiB of it the movie's own.)
    assert_eq!(leaves_after(512, 3 * mib - 1), Some(2));
    assert_eq!(leaves_after(512, 64 * mib), None, "memory enough: it stays");
}

/// Phantasy Star Portable's "Checking Memory Stick Duo" box at every boot:
/// its frame comes from the game's UI sheet, a 256x256 CLUT8 texture at
/// 0x041F50C0 whose declared rows run 20672 bytes past VRAM's end (the
/// sheet's own pixels end inside VRAM). Read as one block it was refused
/// (`badread=` in the capture log) and the frame was left out. The GE reads
/// on from VRAM's start (`memory::vram_wrap`): the texture is the bytes up
/// to VRAM's end and then those at its start.
#[test]
fn a_vram_texture_running_past_vram_end_reads_on_from_vram_start() {
    let mut test = Test::new();
    let mut sheet = texture(0x041F_50C0, 256, 256, format::CLUT8);
    sheet.swizzled = 1;
    sheet.clut_format = 3 | 0xFF << 8;
    sheet.palette_word_count = 256;
    sheet.palette_hash = 1;
    let size = texture::data_size(&sheet).unwrap();
    assert_eq!(size, 0x1_0000);
    let inside = VRAM_START + VRAM_SIZE - 0x041F_50C0;
    for word in 0..inside / 4 {
        test.host.write(0x041F_50C0 + 4 * word, 0x1000_0000 | word);
    }
    for word in 0..(size - inside) / 4 {
        test.host.write(VRAM_START + 4 * word, 0x2000_0000 | word);
    }
    let palette: Vec<u32> = (0..256).map(|i| 0xFF00_0000 | i).collect();
    let start = FrameStart {
        frame_number: 0,
        render_count: 1,
        smooth: false,
        wide: false,
        trace_address: 0,
        loop_start_us: 0,
        render_targets: [0; MAX_RENDER_TARGETS],
    };
    test.cache.begin_frame(&mut test.host, start);
    let levels = crate::frame::TextureLevels::default();
    let lookup = test.cache.look_up_one(&mut test.host, &mut test.staging, &palette, &[sheet], &sheet, &levels, (0, 0), TextureCopy::NONE, 0, &start, None);
    let mut wrapped = Vec::new();
    for word in 0..inside / 4 {
        wrapped.extend_from_slice(&(0x1000_0000 | word).to_le_bytes());
    }
    for word in 0..(size - inside) / 4 {
        wrapped.extend_from_slice(&(0x2000_0000 | word).to_le_bytes());
    }
    assert!(matches!(lookup, Lookup::Ready(_)), "{:?}", lookup);
    assert_eq!(test.host.shows(lookup), texture::hash_texture(&wrapped));
    // Read from the cache in the next frames, whatever they look up.
    test.cache.end_frame(false);
    assert_eq!(test.use_texture(&sheet), lookup);
    assert_eq!(test.host.decodes, 1);
}

/// The display's check of the UI sheet above against PSP memory as it is now
/// (`staging::quick_hash`, `rewritten_since`) read the texture as one block
/// past VRAM's end: refused every frame (`badread=..@041f50c0+10000` in the
/// capture log), so the check could never tell. It reads on from VRAM's start
/// as the decode does and gives the sample of the wrapped data; so do
/// `sample_hash`, `small_vram_sample` and `stage` (the hashes that verify
/// a cached texture now and then).
#[test]
fn the_quick_hash_of_a_vram_texture_running_past_vram_end_reads_on_from_vram_start() {
    let mut test = Test::new();
    let mut sheet = texture(0x041F_50C0, 256, 256, format::CLUT8);
    sheet.swizzled = 1;
    let size = texture::data_size(&sheet).unwrap();
    let inside = VRAM_START + VRAM_SIZE - 0x041F_50C0;
    let mut wrapped = Vec::new();
    for word in 0..inside / 4 {
        test.host.write(0x041F_50C0 + 4 * word, 0x1000_0000 | word);
        wrapped.push(0x1000_0000 | word);
    }
    for word in 0..(size - inside) / 4 {
        test.host.write(VRAM_START + 4 * word, 0x2000_0000 | word);
        wrapped.push(0x2000_0000 | word);
    }
    let positions = texture::quick_sample_positions(&sheet).unwrap();
    let expected = texture::quick_sample(&positions.map(|position| wrapped[position]));
    assert_ne!(expected, 0);
    assert_eq!(staging::quick_hash(&test.host, &sheet), expected);
    // The other checks against PSP memory as it is now read it the same way.
    assert_ne!(staging::sample_hash(&test.host, &sheet), 0);
    assert_ne!(staging::small_vram_sample(&test.host, &sheet), 0);
    // Staged outside a lookup's copy (the verify hashes): the wrapped bytes.
    let layout = staging::StagedLayout::of(&sheet);
    let mut staged = vec![0u8; layout.size as usize];
    assert_eq!(staging::stage(&test.host, &sheet, &layout, &mut staged), size);
    let bytes: Vec<u8> = wrapped.iter().flat_map(|word| word.to_le_bytes()).collect();
    assert_eq!(staged, bytes);
}
