//! The vertices of a small raw draw the GPU reads in place from PSP RAM
//! (`draw_flags::RAW_PSP_RAM`), copied out in one burst: that memory is not
//! cached, and the CPU looks at them more than once (whether the draw is on
//! the texel grid, where its corners are placed, whether a pixel of it is
//! magnified).

use crate::frame::{draw_flags, Draw, Frame};
use crate::ge_grid::{ReadVertices, READ_WORDS};
use crate::vertex::VertexFormat;

/// Copied vertices: `bytes` from byte `skipped` after the draw's vertex 0 on.
#[derive(Clone, Copy)]
pub struct Copied<'a> {
    pub bytes: &'a [u8],
    pub skipped: usize,
}

/// Room for one draw's vertices, 2 KiB.
pub struct VertexRoom {
    words: [u32; READ_WORDS],
    /// Where in `words` (bytes) they begin, and how many there are (0: none).
    from: usize,
    count: usize,
    skipped: usize,
}

impl VertexRoom {
    pub const fn new() -> Self {
        VertexRoom { words: [0; READ_WORDS], from: 0, count: 0, skipped: 0 }
    }

    /// Holds none.
    pub fn clear(&mut self) {
        self.count = 0;
    }

    /// Copies the vertices of raw `draw` of at most `most` corners through
    /// `read`. None are held after it: another draw, more vertices than there
    /// is room for, or they can't be read.
    pub fn fill(&mut self, frame: &Frame, draw: &Draw, most: usize, read: ReadVertices) {
        self.clear();
        let raw = draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM;
        if draw.flags & raw != raw || !frame.stored_indices(draw).is_some_and(|stored| stored.len() <= most) {
            return;
        }
        // (By fours: a sprite's corner is its index modulo 4, of two vertices.)
        let sprites = draw.flags & draw_flags::RAW_SPRITES != 0;
        let stride = VertexFormat(draw.vertex_format).layout().size as usize * if sprites { 2 } else { 1 };
        let (mut first, mut last, mut corners) = (u16::MAX, 0, 0);
        for index in frame.draw_indices(draw) {
            (first, last, corners) = (first.min(index), last.max(index), corners + 1);
        }
        if corners == 0 || corners > most {
            return;
        }
        let (skipped, count) = (first as usize * stride, ((last - first) as usize + 1) * stride);
        if count + 3 > 4 * READ_WORDS {
            return;
        }
        if let Some(from) = read(skipped, count, &mut self.words).filter(|from| from + count <= 4 * READ_WORDS) {
            (self.from, self.count, self.skipped) = (from, count, skipped);
        }
    }

    pub fn copied(&self) -> Option<Copied<'_>> {
        // Safe: words as bytes.
        let room = unsafe { core::slice::from_raw_parts(self.words.as_ptr() as *const u8, 4 * READ_WORDS) };
        (self.count != 0).then(|| Copied { bytes: &room[self.from..self.from + self.count], skipped: self.skipped })
    }

    /// As `ReadVertices`, from the vertices held; false: not all of them are.
    pub fn read(&self, offset: usize, bytes: usize, out: &mut [u32; READ_WORDS]) -> bool {
        let held = self.copied().and_then(|copied| {
            let from = offset.checked_sub(copied.skipped)?;
            copied.bytes.get(from..from.checked_add(bytes)?)
        });
        let Some(held) = held else { return false };
        // Safe: at most the room's bytes, as `out` has.
        unsafe { core::ptr::copy_nonoverlapping(held.as_ptr(), out.as_mut_ptr() as *mut u8, held.len()) };
        true
    }
}

impl Default for VertexRoom {
    fn default() -> Self {
        Self::new()
    }
}
