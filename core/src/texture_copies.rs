//! Copies of textures a game rewrites in place, taken while the GE draws
//! with them.
//!
//! The display decodes a frame's textures when the frame is published, at
//! the game's flip. A game is free to write the next frame's pixels as soon
//! as its GE sync returns, up to a refresh earlier. Persona 2 unpacks the
//! running figure's next animation step into the same 256x512 CLUT4 sheet
//! there (2026-12-19): the decode read the next step's pixels, the capture's
//! sample told (`TextureCache::moved_on`) and the frame was left out, 2-7 of
//! 60; once the sheet counted as volatile the frame was shown with the next
//! step's figure instead.
//!
//! So the display names such a texture (`watch`), and from then on the
//! capture has its bytes copied into the raw arena (`raw_arena`) in every
//! frame that draws it with other pixels than the last one did
//! (`Watcher::changed`), while the GE sync holds the game
//! (`recorder::copy_rewritten_texture`). The display reads the frame's copy
//! (`Frame::texture_copy`) where it would read PSP RAM (`Host::use_copy`).
//! A frame that draws the pixels of the frame before needs none: the cache
//! holds them, and keeps them even if PSP RAM has moved on
//! (`TextureCache::rewritten_since`).
//!
//! Exact by the same check as any decode: the sample of the bytes decoded
//! is compared with the one the capture took of PSP RAM.

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use crate::frame::TextureDescriptor;
use crate::memory::{physical, RAM_END, RAM_START};
use crate::texture;

/// Debug switch `texturecopies` (1, the default; 0: textures are read from
/// PSP RAM at the decode, as before 2026-12-19).
pub static ENABLED: AtomicBool = AtomicBool::new(true);

/// The biggest texture copied: the game is held while the copier reads it
/// (64 KiB ~0.4-0.9 ms).
pub const MAX_BYTES: u32 = 64 * 1024;
/// Copies a frame may hold, and their bytes together: at most that much is
/// added to the GE sync of a frame in which many watched textures change.
pub const MAX_FRAME_COPIES: usize = 4;
pub const MAX_FRAME_BYTES: u32 = 128 * 1024;
/// Textures watched; the next one takes the oldest one's place.
const WATCHED: usize = 8;

/// The textures watched.
struct List {
    /// Their PSP addresses (0: none). Written by the display, read by the capture.
    addresses: [AtomicU32; WATCHED],
    /// The place the next one gets (display thread only).
    next: AtomicU32,
}

impl List {
    const NONE: List = List { addresses: [const { AtomicU32::new(0) }; WATCHED], next: AtomicU32::new(0) };
}

#[cfg(not(test))]
#[inline(always)]
fn list() -> &'static List {
    static LIST: List = List::NONE;
    &LIST
}

/// Each test has its own: every texture lookup may watch its texture, and
/// tests running side by side use the same addresses.
#[cfg(test)]
fn list() -> &'static List {
    thread_local!(static LIST: &'static List = Box::leak(Box::new(List::NONE)));
    LIST.with(|list| *list)
}

/// A copy a frame holds (`Frame::texture_copies`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TextureCopy {
    /// The PSP address (physical) and length of the bytes copied.
    pub address: u32,
    pub bytes: u32,
    /// Where they are: in the raw arena, whose runs stay put while the frame
    /// may be drawn.
    pub data: *const u8,
}

impl TextureCopy {
    pub const NONE: TextureCopy = TextureCopy { address: 0, bytes: 0, data: core::ptr::null() };

    /// Where the copy holds `size` bytes of PSP memory at physical
    /// `address`; `None` if not all of them are in it.
    pub fn place(&self, address: u32, size: u32) -> Option<*const u8> {
        let offset = address.checked_sub(self.address)?;
        // Safe: inside the copy.
        (!self.data.is_null() && offset as u64 + size as u64 <= self.bytes as u64).then(|| unsafe { self.data.add(offset as usize) })
    }
}

/// The PSP address (physical) and length of `texture`'s data if it can be
/// copied: a palette texture in RAM without mip levels, at most `MAX_BYTES`.
/// (Direct colour textures have ways of their own to be read: the refresh
/// worker, the GPU unswizzle, straight into the texture.)
pub fn source(texture: &TextureDescriptor) -> Option<(u32, u32)> {
    let address = physical(texture.address);
    let bytes = texture::data_size(texture)?;
    let fits = texture::is_vita_palette_format(texture.format)
        && crate::frame::texture_level_count(texture) == 1
        && address % 4 == 0
        && (RAM_START..RAM_END).contains(&address)
        && (1..=MAX_BYTES).contains(&bytes);
    fits.then_some((address, bytes))
}

/// Display thread: the game rewrote `texture` before the display had read
/// the pixels the GE drew; the capture copies it from now on.
#[inline(never)]
pub fn watch(texture: &TextureDescriptor) {
    let Some((address, _)) = source(texture).filter(|_| ENABLED.load(Relaxed)) else {
        return;
    };
    let List { addresses, next } = list();
    if addresses.iter().any(|watched| watched.load(Relaxed) == address) {
        return;
    }
    let place = next.load(Relaxed);
    next.store((place + 1) % WATCHED as u32, Relaxed);
    addresses[place as usize].store(address, Relaxed);
}

/// The place of the watched texture at physical `address`, if it is one.
#[inline]
pub fn watched(address: u32) -> Option<usize> {
    // The places fill from the first on: most games watch nothing.
    let addresses = &list().addresses;
    if addresses[0].load(Relaxed) == 0 || !ENABLED.load(Relaxed) {
        return None;
    }
    addresses.iter().position(|watched| watched.load(Relaxed) == address)
}

/// What the watched textures held in the last frame that drew them (capture
/// thread).
pub struct Watcher {
    /// Per watched place: address, length and sample (0: not seen yet).
    seen: [(u32, u32, u32); WATCHED],
}

impl Watcher {
    pub const fn new() -> Watcher {
        Watcher { seen: [(0, 0, 0); WATCHED] }
    }

    /// Whether the texture at watched place `place` holds other pixels than
    /// when it was last asked about (or wasn't asked about yet), by `sample`
    /// (`sample`, never 0).
    pub fn changed(&mut self, place: usize, (address, bytes): (u32, u32), sample: u32) -> bool {
        let now = (address, bytes, sample);
        self.seen.get_mut(place).is_some_and(|seen| core::mem::replace(seen, now) != now)
    }

    /// The change `changed` reported wasn't copied: reported again.
    pub fn forget(&mut self, place: usize) {
        if let Some(seen) = self.seen.get_mut(place) {
            *seen = (0, 0, 0);
        }
    }
}

impl Default for Watcher {
    fn default() -> Self {
        Watcher::new()
    }
}

/// The words of `texture` the display compares (`quick_sample`, its top
/// rows' and, if it is big, `texture_cache::drawn_sample`'s), read by
/// `read(positions, out)` and folded: a change any of them would show is
/// one here. Never 0; `None` if a word can't be read.
pub fn sample(texture: &TextureDescriptor, read: &mut dyn FnMut(&[usize], &mut [u32]) -> bool) -> Option<u32> {
    let mut words = [0u32; texture::QUICK_SAMPLES];
    let mut folded = [0u32; texture::QUICK_SAMPLES];
    for (k, positions) in [texture::quick_sample_positions(texture), texture::top_sample_positions(texture)].iter().enumerate() {
        if let Some(positions) = positions {
            if !read(positions, &mut words) {
                return None;
            }
            folded[k] = texture::quick_sample(&words);
        }
    }
    if crate::texture_cache::is_sampled_at_every_use(texture) {
        folded[2] = crate::texture_cache::drawn_sample(texture, read);
        if folded[2] == 0 {
            return None;
        }
    }
    Some(texture::quick_sample(&folded))
}

/// Tests share `ENABLED`: the one that switches it and those that need it on hold this.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Forgets every watched texture.
#[cfg(test)]
pub(crate) fn watch_none() {
    list().next.store(0, Relaxed);
    list().addresses.iter().for_each(|watched| watched.store(0, Relaxed));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture::format;

    fn sheet() -> TextureDescriptor {
        TextureDescriptor { address: 0x0959_5EC0, buffer_width: 256, width: 256, height: 512, format: format::CLUT4, ..Default::default() }
    }

    #[test]
    fn palette_textures_in_ram_can_be_copied() {
        assert_eq!(source(&sheet()), Some((0x0959_5EC0, 64 * 1024)));
        assert_eq!(source(&TextureDescriptor { address: 0x4959_5EC0, ..sheet() }), Some((0x0959_5EC0, 64 * 1024)), "uncached address");
        assert_eq!(source(&TextureDescriptor { address: 0x0410_0000, ..sheet() }), None, "VRAM");
        assert_eq!(source(&TextureDescriptor { format: format::ABGR8888, ..sheet() }), None, "direct colour");
        assert_eq!(source(&TextureDescriptor { format: format::CLUT8, ..sheet() }), None, "too big");
    }

    #[test]
    fn a_copy_holds_the_bytes_inside_it() {
        let data = [7u8; 64];
        let copy = TextureCopy { address: 0x0890_0000, bytes: 64, data: data.as_ptr() };
        assert_eq!(copy.place(0x0890_0010, 48), Some(data[16..].as_ptr()));
        assert_eq!(copy.place(0x0890_0010, 49), None, "past its end");
        assert_eq!(copy.place(0x088F_FFF0, 16), None, "before it");
        assert_eq!(TextureCopy::NONE.place(0, 0), None);
    }

    #[test]
    fn watched_textures_take_turns_and_changes_are_told_once() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        watch_none();
        let at = |n: u32| TextureDescriptor { address: 0x0900_0000 + 0x10000 * n, ..sheet() };
        watch(&at(0));
        watch(&at(0));
        let place = watched(0x0900_0000).expect("watched");
        assert_eq!(list().addresses.iter().filter(|watched| watched.load(Relaxed) != 0).count(), 1, "once");
        for n in 1..=WATCHED as u32 {
            watch(&at(n));
        }
        assert_eq!(watched(0x0900_0000), None, "its place was taken");
        assert_eq!(watched(0x0901_0000 + 0x10000 * (WATCHED as u32 - 1)), Some(place));

        let mut watcher = Watcher::new();
        let range = (0x0900_0000, 64 * 1024);
        assert!(watcher.changed(0, range, 5), "first seen");
        assert!(!watcher.changed(0, range, 5));
        assert!(watcher.changed(0, range, 9));
        watcher.forget(0);
        assert!(watcher.changed(0, range, 9), "told again");
        watch_none();
    }
}
