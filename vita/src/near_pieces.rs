//! Raw draws with triangles next to the camera, drawn as the GE draws them
//! (core `near_cut`): the draw without those triangles, and the pieces the
//! GE cuts out of them. A function of the finished frame alone: made by the
//! display thread at the draw, or ahead of it (draw_ahead.rs).

use core::ffi::c_void;

use nativeres_core::frame::{draw_flags, stitched_strip_count, Draw, Frame, FrameVertex};
use nativeres_core::near_cut::{self, KeptStrip, Marks, Part, Reach};
use nativeres_core::vertex::VertexFormat;

use crate::draw::{raw_window, run_triangles, write_runs, VertexWindow};

/// A draw without its triangles next to the camera, and their pieces.
#[derive(Clone, Copy)]
pub struct NearPieces {
    /// Its other triangles: a list, or one strip.
    pub list: *const u16,
    pub count: u32,
    pub strip: bool,
    /// The cut ones' pieces: screen-space corners and a list counting them.
    pub corners: *const FrameVertex,
    pub numbers: *const u16,
    pub corner_count: u32,
}

/// What `find` came across (render statistics `near_*`).
#[derive(Clone, Copy, Default)]
pub struct Counts {
    /// Draws whose vertices were looked through, and their bytes.
    pub asked: u32,
    pub bytes: u32,
    /// Draws with such triangles; the triangles cut and thrown away.
    pub draws: u32,
    pub cut: u32,
    pub gone: u32,
    /// Draws thrown away whole.
    pub whole: u32,
    /// Draws drawn as before: no room or something unreadable; vertices
    /// `near_cut::reach` can't judge.
    pub missed: u32,
    pub unknown: u32,
}

impl Counts {
    pub const NONE: Counts = Counts { asked: 0, bytes: 0, draws: 0, cut: 0, gone: 0, whole: 0, missed: 0, unknown: 0 };

    pub fn add(&mut self, other: &Counts) {
        self.asked += other.asked;
        self.bytes += other.bytes;
        self.draws += other.draws;
        self.cut += other.cut;
        self.gone += other.gone;
        self.whole += other.whole;
        self.missed += other.missed;
        self.unknown += other.unknown;
    }
}

/// The widest vertex span `find` looks through (its marks are on the stack:
/// three bits a vertex).
const MOST_VERTICES: usize = 16_384;
/// Cut triangles whose vertices are copied and cut at once, and the room for them.
const BATCH: usize = 16;
const BATCH_BYTES: usize = 3 * BATCH * 32;
/// Indices of the kept triangles put together before they go to the pool.
const STAGE: usize = 1536;
const STRETCH_BYTES: usize = 2048;

/// A raw draw's vertices for `near_cut::find`: copied out of PSP RAM a
/// stretch at a time, in whole bursts (a short copy's own cost is as much as
/// its reading).
struct Stretches<'a> {
    /// The vertices in PSP RAM, vertex 0 at the start.
    source: &'a [u8],
    stride: usize,
    room: [u32; STRETCH_BYTES / 4],
    /// Bytes read so far.
    bytes: u32,
}

impl near_cut::VertexSource for Stretches<'_> {
    fn most_words(&self) -> usize {
        (STRETCH_BYTES - 4) / (32 * self.stride.max(1))
    }

    fn stretch(&mut self, vertex: u32, count: u32) -> Option<&[u8]> {
        let (start, size) = (vertex as usize * self.stride, count as usize * self.stride);
        // From the word the vertex starts in (the burst copy wants both ends aligned).
        let skip = (self.source.as_ptr() as usize + start) & 3;
        let end = skip + count.next_multiple_of(32) as usize * self.stride;
        if end > STRETCH_BYTES || start + size > self.source.len() {
            return None;
        }
        // Safe: the bytes from `start` lie in `source`; the up to 3 before
        // them are still PSP RAM (its mapping starts at a page); the room
        // holds them.
        unsafe { crate::platform::psp_copy(self.room.as_mut_ptr() as *mut u8, self.source.as_ptr().add(start).sub(skip), (skip + size) as u32) };
        self.bytes += (skip + size) as u32;
        // Safe: words, read as bytes.
        let bytes = unsafe { core::slice::from_raw_parts(self.room.as_ptr() as *const u8, STRETCH_BYTES) };
        Some(&bytes[skip..end])
    }
}

/// `draw` (a raw one, its indices `stored`) without its triangles next to the
/// camera, in memory from `alloc` (size, alignment; null: no room). None: it
/// has none, or is drawn as it is. `uv_scale`: multiplies the pieces' texture
/// coordinates.
pub fn find(
    frame: &Frame,
    draw: &Draw,
    stored: Option<&[u16]>,
    uv_scale: [f32; 2],
    alloc: &mut dyn FnMut(u32, u32) -> *mut c_void,
    counts: &mut Counts,
) -> Option<NearPieces> {
    if !near_cut::raw_draws_on() || draw.flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_SPRITES) != draw_flags::RAW_VERTICES {
        return None;
    }
    let (transform, camera) = frame.raw_transform_of(draw)?;
    match near_cut::reach(VertexFormat(draw.vertex_format), &near_cut::planes(transform, camera)) {
        Reach::Some(reached) => {
            counts.asked += 1;
            cut_out(frame, draw, stored?, uv_scale, &reached, alloc, counts)
        }
        Reach::Nowhere => None,
        Reach::Whole => {
            counts.whole += 1;
            let null = core::ptr::null();
            Some(NearPieces { list: null, count: 0, strip: false, corners: core::ptr::null(), numbers: null, corner_count: 0 })
        }
        Reach::Unknown => {
            counts.unknown += 1;
            None
        }
    }
}

/// `find` for a draw that may have such triangles.
#[inline(never)]
fn cut_out(
    frame: &Frame,
    draw: &Draw,
    stored: &[u16],
    uv_scale: [f32; 2],
    reached: &near_cut::Reached,
    alloc: &mut dyn FnMut(u32, u32) -> *mut c_void,
    counts: &mut Counts,
) -> Option<NearPieces> {
    let format = VertexFormat(draw.vertex_format);
    let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
    let (first, end) = nativeres_core::opaque_source::stored_span(stored, runs)?;
    let (base, region_end) = raw_window(frame, draw)?;
    let stride = format.layout().size as usize;
    if (end - first) as usize > MOST_VERTICES || 32 * stride > STRETCH_BYTES - 4 || base + end as usize * stride > region_end {
        counts.missed += 1;
        return None;
    }
    // Safe: the block the GPU reads the draw's vertices from, from its vertex 0 on.
    let source = unsafe { core::slice::from_raw_parts(base as *const u8, region_end - base) };
    let (mut seen, mut behind, mut off) = ([0u32; MOST_VERTICES / 32], [0u32; MOST_VERTICES / 32], [0u32; MOST_VERTICES / 32]);
    let mut marks = Marks { seen: &mut seen, behind: &mut behind, off: &mut off };
    let any = {
        let mut stretches = Stretches { source, stride, room: [0; STRETCH_BYTES / 4], bytes: 0 };
        let any = near_cut::find(stored, runs, (first, end), &mut marks, reached, format, &mut stretches);
        counts.bytes += stretches.bytes;
        any?
    };
    if !any {
        return None;
    }
    if frame.separate_specular(draw) {
        counts.missed += 1;
        return None;
    }
    let (mut listed, mut cut, mut gone) = (0usize, 0usize, 0usize);
    // Strips stay strips: a third of the indices to write, and fewer vertices
    // for the GPU.
    let strip = runs && stitched_strip_count(stored).is_some();
    let mut length = KeptStrip::new(&mut []);
    near_cut::split(draw, stored, first, &marks, &mut |part| match part {
        Part::Run(run) if strip => length.run(run[2], run[1]),
        Part::Whole(triangle) if strip => length.triangle(triangle),
        Part::Run(run) => listed += 3 * run_triangles(run[0], run[1]) as usize,
        Part::Whole(_) => listed += 3,
        Part::Cut(_) => cut += 1,
        Part::Gone(triangles) => gone += triangles as usize,
    });
    if cut + gone == 0 {
        return None; // vertices past an edge, in no triangle of the draw's
    }
    let kept = if strip { length.length } else { listed };
    // At most two pieces a cut triangle.
    let room = 6 * cut;
    let list = alloc((2 * kept).max(2) as u32, 2) as *mut u16;
    let corners = alloc((room * core::mem::size_of::<FrameVertex>()).max(16) as u32, 16) as *mut FrameVertex;
    let numbers = alloc((2 * room).max(2) as u32, 2) as *mut u16;
    if list.is_null() || corners.is_null() || numbers.is_null() || room > u16::MAX as usize {
        counts.missed += 1;
        return None;
    }
    // Safe: room for `room` of each, and for `kept` indices.
    let (corners_out, numbers_out, out) =
        unsafe { (core::slice::from_raw_parts_mut(corners, room), core::slice::from_raw_parts_mut(numbers, room), core::slice::from_raw_parts_mut(list, kept)) };
    let mut made = 0;
    if cut != 0 {
        let mut window = VertexWindow::new(stride, source, if runs { stored } else { &[] });
        match cut_pieces(frame, draw, stored, first, &marks, &mut window, corners_out) {
            Some(count) => made = count,
            None => {
                counts.missed += 1;
                return None;
            }
        }
        for (number, (slot, corner)) in numbers_out.iter_mut().zip(corners_out.iter_mut()).take(made).enumerate() {
            *slot = number as u16;
            (corner.u, corner.v) = (corner.u * uv_scale[0], corner.v * uv_scale[1]);
        }
    }
    let parts = |part: &mut dyn FnMut(Part)| near_cut::split(draw, stored, first, &marks, part);
    if strip {
        write_strip(parts, out);
    } else {
        write_list(parts, out);
    }
    counts.draws += 1;
    counts.cut += cut as u32;
    counts.gone += gone as u32;
    Some(NearPieces { list, count: kept as u32, strip, corners, numbers, corner_count: made as u32 })
}

/// The pieces of the cut triangles into `out`; how many corners, or None if
/// a vertex can't be read. The triangles' vertices are copied side by side:
/// the corners are worked out from cached memory.
fn cut_pieces(frame: &Frame, draw: &Draw, stored: &[u16], first: u32, marks: &Marks, window: &mut VertexWindow, out: &mut [FrameVertex]) -> Option<usize> {
    let (transform, camera) = frame.raw_transform_of(draw)?;
    let colors = frame.raw_colors_of(draw)?;
    let stride = VertexFormat(draw.vertex_format).layout().size as usize;
    let mut batch = [0u8; BATCH_BYTES];
    // The triangles by the copies' places, a vertex the last triangles had
    // copied once (strips).
    let mut numbered = [0u16; 3 * BATCH];
    let mut copied = [u32::MAX; 3 * BATCH];
    let (mut batched, mut held, mut made) = (0usize, 0usize, 0usize);
    let mut cut_batch = |batch: &[u8], numbered: &[u16]| {
        // (The iterator `Frame::screen_corners` has: no second copy of its code.)
        let indices = Frame::corners_of_stored(&Draw::default(), numbered);
        let pieces = nativeres_core::raw_vertex::RawCorners::new(frame, 0, draw.vertex_format, (*transform, *camera), *colors, &[], indices, false).over(batch);
        for (slot, corner) in out[made..].iter_mut().zip(pieces) {
            *slot = corner;
            made += 1;
        }
    };
    let mut readable = true;
    near_cut::split(draw, stored, first, marks, &mut |part| {
        let Part::Cut(triangle) = part else { return };
        if batched == BATCH || (held + 3) * stride > BATCH_BYTES {
            cut_batch(&batch, &numbered[..3 * batched]);
            (batched, held) = (0, 0);
        }
        for (number, &vertex) in numbered[3 * batched..].iter_mut().zip(&triangle) {
            let recent = held.saturating_sub(4);
            if let Some(k) = copied[recent..held].iter().position(|&known| known == vertex as u32) {
                *number = (recent + k) as u16;
                continue;
            }
            let to = held * stride;
            match window.at(vertex).and_then(|bytes| bytes.get(..stride)) {
                Some(bytes) => batch[to..to + stride].copy_from_slice(bytes),
                None => readable = false,
            }
            (copied[held], *number) = (vertex as u32, held as u16);
            held += 1;
        }
        batched += 1;
    });
    if batched != 0 {
        cut_batch(&batch, &numbered[..3 * batched]);
    }
    readable.then_some(made)
}

/// The triangles of a raw draw of strips the GE keeps, in parts (`split`
/// with its draw), as one strip into `out` (exactly as long). Put together on
/// the stack, copied in bulk: the pool is slow to write index by index.
#[inline(never)]
fn write_strip(split: impl Fn(&mut dyn FnMut(Part)), out: &mut [u16]) {
    let mut stage = [0u16; STAGE];
    let staged = stage.get_mut(..out.len());
    let staging = staged.is_some();
    let mut strip = KeptStrip::new(match staged {
        Some(staged) => staged,
        None => &mut *out,
    });
    split(&mut |part| match part {
        Part::Run(run) => strip.run(run[2], run[1]),
        Part::Whole(triangle) => strip.triangle(triangle),
        _ => {}
    });
    if staging {
        out.copy_from_slice(&stage[..out.len()]);
    }
}

/// `write_strip` for a draw with other runs or plain indices: as a triangle list.
#[inline(never)]
fn write_list(split: impl Fn(&mut dyn FnMut(Part)), out: &mut [u16]) {
    let mut stage = [0u16; STAGE];
    let (mut staged, mut written) = (0, 0);
    split(&mut |part| {
        let (run, triangle) = match part {
            Part::Run(run) => (run, [0; 3]),
            Part::Whole(triangle) => (&[][..], triangle),
            _ => return,
        };
        let corners = if run.is_empty() { 3 } else { 3 * run_triangles(run[0], run[1]) as usize };
        if staged + corners > STAGE {
            out[written..written + staged].copy_from_slice(&stage[..staged]);
            written += staged;
            staged = 0;
        }
        if run.is_empty() {
            stage[staged..staged + 3].copy_from_slice(&triangle);
        } else if corners > STAGE {
            write_runs(run, &mut out[written..written + corners]);
            written += corners;
            return;
        } else {
            write_runs(run, &mut stage[staged..staged + corners]);
        }
        staged += corners;
    });
    out[written..written + staged].copy_from_slice(&stage[..staged]);
}
