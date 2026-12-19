//! What Adrenaline's vita2d leaves allocated of a texture it frees
//! (renderer/vita/src/texture_leftovers.rs watches the calls, this pairs
//! them and says what is left).
//!
//! The vita2d in the v8.0.2 release makes every texture a render target:
//! the picture's block, then a depth buffer's block (4 bytes per sample
//! of the size rounded up to whole 32-pixel tiles), then the GXM render
//! target, in this order on one thread. Its `vita2d_free_texture` frees
//! the picture's block only. Adrenaline's menu makes a texture per
//! savestate (240 x 136) each time it opens and frees them when it
//! closes: 160 KiB of depth buffer plus the target's driver memory stay
//! per savestate, 1,464 KiB per opening with six savestates. With our
//! renderer's memory in use about 5 MiB of main memory are free, so the
//! fourth opening found none ("NativeRes Options" no longer opened, then
//! screenshots and savestates fail; measured 2026-12-19).
//!
//! A texture is paired only by vita2d's own order and sizes, and what it
//! left is handed out only after its picture's block was freed and a wait
//! went by, so a vita2d that frees everything itself (its calls are
//! watched too) leaves nothing for us, and a live texture is never
//! touched.

/// Textures watched at once: Adrenaline's own few plus one per savestate
/// slot (32). With none free a new texture isn't watched (it leaks as
/// before).
pub const SLOTS: usize = 48;

/// GXM's tile size: a depth buffer covers whole tiles.
const TILE: u32 = 32;
const PAGE: u32 = 4096;

/// What a freed texture left: free the target first, then the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leftover {
    /// The depth buffer's block (mapped for the GPU), if vita2d didn't free it.
    pub depth_block: Option<i32>,
    /// That block's size (0 without one).
    pub depth_bytes: u32,
    /// The render target, if vita2d didn't destroy it.
    pub target: Option<usize>,
}

#[derive(Clone, Copy)]
struct Texture {
    used: bool,
    /// Still being made: the depth block or the target may follow.
    making: bool,
    thread: i32,
    picture: i32,
    /// 0: none (not made yet, or freed by vita2d).
    depth: i32,
    depth_bytes: u32,
    target: Option<usize>,
    /// When the picture's block was freed.
    freed_us: Option<u64>,
}

const UNUSED: Texture = Texture { used: false, making: false, thread: 0, picture: 0, depth: 0, depth_bytes: 0, target: None, freed_us: None };

pub struct Leftovers {
    textures: [Texture; SLOTS],
}

impl Default for Leftovers {
    fn default() -> Self {
        Self::new()
    }
}

/// The bytes vita2d asks for as the depth buffer of a `width` x `height`
/// target (4 per sample, whole tiles, whole pages).
pub fn depth_buffer_bytes(width: u32, height: u32) -> u32 {
    let samples = width.next_multiple_of(TILE) * height.next_multiple_of(TILE);
    (4 * samples).next_multiple_of(PAGE)
}

impl Leftovers {
    pub const fn new() -> Self {
        Leftovers { textures: [UNUSED; SLOTS] }
    }

    fn making(&mut self, thread: i32) -> Option<&mut Texture> {
        self.textures.iter_mut().find(|texture| texture.used && texture.making && texture.thread == thread)
    }

    /// `thread` allocated block `uid` of `bytes` under vita2d's name for
    /// its GPU memory; `uncached`: of the type its depth buffers have.
    pub fn block_made(&mut self, thread: i32, uid: i32, bytes: u32, uncached: bool) {
        if let Some(texture) = self.making(thread) {
            if uncached && texture.depth == 0 {
                texture.depth = uid;
                texture.depth_bytes = bytes;
                return;
            }
            // Another picture: the one before had no target, nothing to leave.
            *texture = UNUSED;
        }
        if let Some(free) = self.textures.iter_mut().find(|texture| !texture.used) {
            *free = Texture { used: true, making: true, thread, picture: uid, ..UNUSED };
        }
    }

    /// `thread` created render target `target` of `width` x `height`.
    pub fn target_made(&mut self, thread: i32, target: usize, width: u32, height: u32) {
        if let Some(texture) = self.making(thread) {
            if texture.depth != 0 && texture.depth_bytes == depth_buffer_bytes(width, height) {
                texture.target = Some(target);
                texture.making = false;
            } else {
                // Not vita2d's texture as we know it: not ours to free.
                *texture = UNUSED;
            }
        }
    }

    /// Block `uid` was freed. True if it was a watched texture's picture
    /// (something of it may be left once the wait is over).
    pub fn block_freed(&mut self, uid: i32, now_us: u64) -> bool {
        let mut picture_freed = false;
        for texture in self.textures.iter_mut().filter(|texture| texture.used) {
            if texture.depth == uid {
                texture.depth = 0;
            } else if texture.picture == uid {
                if texture.making {
                    *texture = UNUSED;
                } else if texture.freed_us.is_none() {
                    texture.freed_us = Some(now_us);
                    picture_freed = true;
                }
            }
        }
        picture_freed
    }

    /// Render target `target` was destroyed by its owner.
    pub fn target_destroyed(&mut self, target: usize) {
        for texture in self.textures.iter_mut().filter(|texture| texture.used && texture.target == Some(target)) {
            texture.target = None;
        }
    }

    /// True while a texture's picture is freed and it isn't handed out
    /// (or found empty) by `take` yet.
    pub fn waiting(&self) -> bool {
        self.textures.iter().any(|texture| texture.used && texture.freed_us.is_some())
    }

    /// What one texture left whose picture was freed `wait_us` ago or
    /// longer (the texture is forgotten); None if there is none now.
    pub fn take(&mut self, now_us: u64, wait_us: u64) -> Option<Leftover> {
        for texture in self.textures.iter_mut().filter(|texture| texture.used) {
            let Some(freed_us) = texture.freed_us else { continue };
            if now_us.wrapping_sub(freed_us) < wait_us {
                continue;
            }
            let depth_block = (texture.depth != 0).then_some(texture.depth);
            let left = Leftover { depth_block, depth_bytes: if depth_block.is_some() { texture.depth_bytes } else { 0 }, target: texture.target };
            *texture = UNUSED;
            if left.depth_block.is_some() || left.target.is_some() {
                return Some(left);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WAIT: u64 = 300_000;
    /// The threads of the recording below: Sony's emulator thread that
    /// opens the menu, Adrenaline's display thread that closes it.
    const OPENER: i32 = 0x4001_01AF;
    /// 240 x 136: Adrenaline's savestate thumbnail.
    const PICTURE_BYTES: u32 = 131_072;
    const DEPTH_BYTES: u32 = 163_840;

    /// One opening of Adrenaline v8.0.2's menu with six savestates, as
    /// recorded on the Vita (2026-12-19): the blocks'
    /// uids and the targets, in the order made.
    const MADE: [(i32, i32, usize); 6] = [
        (0x4026_0301, 0x4026_0317, 0x2E),
        (0x4026_03CB, 0x4026_03E3, 0x2F),
        (0x4026_03E9, 0x4026_03FF, 0x30),
        (0x4026_03FD, 0x4027_0313, 0x31),
        (0x4029_026F, 0x4029_026D, 0x32),
        (0x4027_030D, 0x4028_0255, 0x33),
    ];
    /// The order the menu's close freed the pictures in.
    const FREED: [i32; 6] = [0x4026_0301, 0x4026_03CB, 0x4026_03FD, 0x4029_026F, 0x4027_030D, 0x4026_03E9];

    fn menu_opened(leftovers: &mut Leftovers) {
        for (picture, depth, target) in MADE {
            leftovers.block_made(OPENER, picture, PICTURE_BYTES, false);
            leftovers.block_made(OPENER, depth, DEPTH_BYTES, true);
            leftovers.target_made(OPENER, target, 240, 136);
        }
    }

    fn all_left(leftovers: &mut Leftovers, now_us: u64) -> ([Option<Leftover>; 8], usize) {
        let mut left = [None; 8];
        let mut count = 0;
        while let Some(one) = leftovers.take(now_us, WAIT) {
            left[count] = Some(one);
            count += 1;
        }
        (left, count)
    }

    #[test]
    fn depth_buffer_of_a_thumbnail_is_160_kib() {
        assert_eq!(depth_buffer_bytes(240, 136), DEPTH_BYTES);
        assert_eq!(depth_buffer_bytes(960, 544), 4 * 960 * 544);
        assert_eq!(depth_buffer_bytes(480, 272), 4 * 480 * 288);
    }

    /// The leak: the menu's close frees the six pictures and nothing
    /// else, so six depth blocks (960 KiB) and six targets are left.
    #[test]
    fn menu_round_of_8_0_2_leaves_six_depth_blocks_and_targets() {
        let mut leftovers = Leftovers::new();
        menu_opened(&mut leftovers);
        assert!(!leftovers.waiting());
        assert_eq!(leftovers.take(10_000_000, WAIT), None, "live textures are not touched");
        for (index, picture) in FREED.into_iter().enumerate() {
            assert!(leftovers.block_freed(picture, 1_000_000 + index as u64));
        }
        assert!(leftovers.waiting());
        assert_eq!(leftovers.take(1_000_000 + WAIT - 1, WAIT), None, "not before the wait is over");
        let (left, count) = all_left(&mut leftovers, 1_000_010 + WAIT);
        assert_eq!(count, 6);
        for (picture, depth, target) in MADE {
            let _ = picture;
            assert!(left.contains(&Some(Leftover { depth_block: Some(depth), depth_bytes: DEPTH_BYTES, target: Some(target) })));
        }
        assert!(!leftovers.waiting());
        assert_eq!(leftovers.take(u64::MAX / 2, WAIT), None, "handed out once");
    }

    /// A second opening gets new uids and the same target handles again
    /// (ours were destroyed): paired anew.
    #[test]
    fn second_round_is_paired_anew() {
        let mut leftovers = Leftovers::new();
        for round in 0..3u64 {
            menu_opened(&mut leftovers);
            for picture in FREED {
                leftovers.block_freed(picture, round * 10_000_000);
            }
            let (_, count) = all_left(&mut leftovers, round * 10_000_000 + WAIT);
            assert_eq!(count, 6, "round {round}");
        }
    }

    /// A vita2d that frees the depth block and destroys the target itself
    /// (before or after the picture) leaves nothing for us.
    #[test]
    fn a_texture_freed_whole_leaves_nothing() {
        let mut leftovers = Leftovers::new();
        menu_opened(&mut leftovers);
        for (index, (picture, depth, target)) in MADE.into_iter().enumerate() {
            if index % 2 == 0 {
                leftovers.target_destroyed(target);
                leftovers.block_freed(depth, 5);
                leftovers.block_freed(picture, 5);
            } else {
                leftovers.block_freed(picture, 5);
                leftovers.block_freed(depth, 5);
                leftovers.target_destroyed(target);
            }
        }
        assert_eq!(leftovers.take(5 + WAIT, WAIT), None);
        assert!(!leftovers.waiting());
    }

    /// Only the part vita2d left is handed out.
    #[test]
    fn half_freed_texture_leaves_the_other_half() {
        let mut leftovers = Leftovers::new();
        menu_opened(&mut leftovers);
        let (picture, depth, target) = MADE[0];
        leftovers.target_destroyed(target);
        leftovers.block_freed(picture, 0);
        assert_eq!(leftovers.take(WAIT, WAIT), Some(Leftover { depth_block: Some(depth), depth_bytes: DEPTH_BYTES, target: None }));
    }

    /// Textures that aren't render targets (a plain picture, then the
    /// next one) and blocks of other sizes are not ours to free.
    #[test]
    fn plain_textures_and_other_blocks_are_not_paired() {
        let mut leftovers = Leftovers::new();
        // Two plain textures, freed.
        leftovers.block_made(OPENER, 0x100, PICTURE_BYTES, false);
        leftovers.block_made(OPENER, 0x101, PICTURE_BYTES, false);
        assert!(!leftovers.block_freed(0x100, 0));
        assert!(!leftovers.block_freed(0x101, 0));
        // An uncached block of another size than the target's depth buffer.
        leftovers.block_made(OPENER, 0x102, PICTURE_BYTES, false);
        leftovers.block_made(OPENER, 0x103, DEPTH_BYTES + 4096, true);
        leftovers.target_made(OPENER, 7, 240, 136);
        assert!(!leftovers.block_freed(0x102, 0));
        // A target without a depth block before it.
        leftovers.block_made(OPENER, 0x104, PICTURE_BYTES, false);
        leftovers.target_made(OPENER, 8, 240, 136);
        assert!(!leftovers.block_freed(0x104, 0));
        // The depth block of another thread's texture.
        leftovers.block_made(OPENER, 0x105, PICTURE_BYTES, false);
        leftovers.block_made(OPENER + 1, 0x106, DEPTH_BYTES, true);
        leftovers.target_made(OPENER, 9, 240, 136);
        assert!(!leftovers.block_freed(0x105, 0));
        assert_eq!(leftovers.take(WAIT, WAIT), None);
        assert!(!leftovers.waiting());
    }

    /// More textures than slots: the rest isn't watched, nothing breaks,
    /// and the watched ones are still handed out.
    #[test]
    fn full_table_watches_no_more() {
        let mut leftovers = Leftovers::new();
        for index in 0..SLOTS as i32 + 10 {
            leftovers.block_made(OPENER, 0x1000 + index, PICTURE_BYTES, false);
            leftovers.block_made(OPENER, 0x2000 + index, DEPTH_BYTES, true);
            leftovers.target_made(OPENER, 0x3000 + index as usize, 240, 136);
        }
        let mut pictures = 0;
        for index in 0..SLOTS as i32 + 10 {
            pictures += leftovers.block_freed(0x1000 + index, 0) as usize;
        }
        assert_eq!(pictures, SLOTS);
        let mut count = 0;
        while leftovers.take(WAIT, WAIT).is_some() {
            count += 1;
        }
        assert_eq!(count, SLOTS);
    }
}
