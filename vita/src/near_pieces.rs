//! Raw draws with triangles next to the camera, drawn as the GE draws them
//! (core `near_cut`): the draw without those triangles, and the pieces the
//! GE cuts out of them. A function of the finished frame alone: made by the
//! display thread at the draw, or ahead of it (draw_ahead.rs).

use core::ffi::c_void;
use core::mem::{size_of, MaybeUninit};
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

use nativeres_core::frame::{draw_flags, stitched_strip_count, Draw, Frame, FrameVertex, RawCamera};
use nativeres_core::near_boxes::{Box32, Boxes, Found, KeptBoxes, Span, KEEP_BOXES};
use nativeres_core::near_cut::{self, FacingPlanes, FarObjects, KeptStrip, Marks, Part, Reach};
use nativeres_core::vertex::VertexFormat;

use crate::draw::{draw_memo, memos, raw_window, run_triangles, write_runs, VertexWindow};
use crate::heap;

/// The boxes kept of draws' vertices (30 KiB of our heap, made when first
/// asked for: only games whose raw draws are looked through have them), and
/// whether a thread uses them.
static KEPT: AtomicPtr<KeptBoxes> = AtomicPtr::new(null_mut());
static KEPT_IN_USE: AtomicBool = AtomicBool::new(false);
static KEPT_REFUSED: AtomicBool = AtomicBool::new(false);
/// Draws whose marks from kept boxes weren't those of their vertices
/// (`KEEP_BOXES` 2; render statistics `near_wrong`, since the start).
pub static KEPT_WRONG: AtomicU32 = AtomicU32::new(0);
/// Times the other thread had them (render statistics `near_busy`).
pub static KEPT_BUSY: AtomicU32 = AtomicU32::new(0);

/// `work` with the kept boxes; None if there are none, or the other thread
/// (the display thread, the helper of draw_ahead.rs) has them: neither waits
/// for the other, which may not be running.
fn with_kept<R>(work: impl FnOnce(&mut KeptBoxes) -> R) -> Option<R> {
    if KEEP_BOXES.load(Ordering::Relaxed) == 0 || KEPT_REFUSED.load(Ordering::Relaxed) {
        return None;
    }
    if (0..64).all(|_| KEPT_IN_USE.swap(true, Ordering::Acquire)) {
        KEPT_BUSY.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let mut kept = KEPT.load(Ordering::Relaxed);
    if kept.is_null() {
        kept = heap::alloc(size_of::<KeptBoxes>()) as *mut KeptBoxes;
        if kept.is_null() {
            KEPT_REFUSED.store(true, Ordering::Relaxed);
        } else {
            // Safe: ours alone; all zeros are whole numbers, and entries
            // without vertices.
            unsafe { kept.write_bytes(0, 1) };
            KEPT.store(kept, Ordering::Relaxed);
        }
    }
    // Safe: only one thread at a time (`KEPT_IN_USE`).
    let result = unsafe { kept.as_mut() }.map(work);
    KEPT_IN_USE.store(false, Ordering::Release);
    result
}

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
    /// Draws whose vertices' boxes were known from frames before.
    pub kept: u32,
}

impl Counts {
    pub const NONE: Counts = Counts { asked: 0, bytes: 0, draws: 0, cut: 0, gone: 0, whole: 0, missed: 0, unknown: 0, kept: 0 };

    pub fn add(&mut self, other: &Counts) {
        self.asked += other.asked;
        self.bytes += other.bytes;
        self.draws += other.draws;
        self.cut += other.cut;
        self.gone += other.gone;
        self.whole += other.whole;
        self.missed += other.missed;
        self.unknown += other.unknown;
        self.kept += other.kept;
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
/// The most bytes `float_past` copies.
const FACING_BYTES: usize = 32 * near_cut::MOST_FACING_VERTICES as usize;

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

/// A camera's planes over world space (core `near_cut::view_planes`), for the
/// draws after the first that it sees: one per thread.
pub struct View {
    frame: u32,
    camera: usize,
    planes: near_cut::Planes,
    far: FarObjects,
    /// The last object `facing_of` was asked for (`Draw::transform`, 0:
    /// none) and its answer, until `forget`.
    facing_object: u32,
    facing: Option<FacingPlanes>,
}

impl View {
    pub const NONE: View = View { frame: 0, camera: 0, planes: [[0.0; 4]; 5], far: FarObjects::NONE, facing_object: 0, facing: None };

    /// Another frame's objects have the same numbers.
    pub fn forget(&mut self) {
        self.facing_object = 0;
    }

    fn of(&mut self, frame: &Frame, camera: &RawCamera) -> &near_cut::Planes {
        let known = (frame.frame_number, camera as *const RawCamera as usize);
        // (Number 0: a frame still being recorded, as the next one drawn early.)
        if (self.frame, self.camera) != known || frame.frame_number == 0 {
            (self.frame, self.camera) = known;
            self.planes = near_cut::view_planes(camera);
        }
        &self.planes
    }
}

/// The planes of `draw`'s object if it is a small layer facing the screen
/// (`near_cut::asks_facing`), in every game.
fn facing_of<'a>(frame: &Frame, draw: &Draw, view: &'a mut View) -> Option<&'a FacingPlanes> {
    if !near_cut::facing_on() || !near_cut::is_small_float(draw) {
        return None;
    }
    // (A menu's or title's layers are many draws of one object.)
    if view.facing_object != draw.transform {
        let (transform, camera) = frame.raw_transform_of(draw)?;
        let asks = near_cut::asks_facing(draw, transform, camera);
        view.facing = asks.then(|| FacingPlanes::new(&near_cut::planes_of(view.of(frame, camera), transform)));
        view.facing_object = draw.transform;
    }
    view.facing.as_ref()
}

/// Where raw `draw`'s vertices can lie about the camera's planes
/// (`near_cut::reach`), from its object and format alone. None: not a draw
/// `find` looks at.
fn reach_of(frame: &Frame, draw: &Draw, view: &mut View) -> Option<Reach> {
    if !near_cut::raw_draws_on() || draw.flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_SPRITES) != draw_flags::RAW_VERTICES {
        return None;
    }
    let format = VertexFormat(draw.vertex_format);
    let positions = near_cut::ranged_positions(format);
    let remember = draw_memo(memos::NEAR);
    if remember {
        if positions == 0 {
            return Some(Reach::Unknown);
        }
        view.far.of_frame(frame.frame_number);
        if view.far.is_far(draw.transform, positions) {
            return Some(Reach::Nowhere);
        }
    }
    let (transform, camera) = frame.raw_transform_of(draw)?;
    let reach = near_cut::reach(format, &near_cut::planes_of(view.of(frame, camera), transform));
    if remember && matches!(reach, Reach::Nowhere) {
        view.far.note(draw.transform, positions);
    }
    Some(reach)
}

/// False if `find` has nothing to say about `draw`, known without a vertex read.
pub fn may_have(frame: &Frame, draw: &Draw, view: &mut View) -> bool {
    facing_of(frame, draw, view).is_some() || matches!(reach_of(frame, draw, view), Some(Reach::Some(_) | Reach::Whole))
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
    view: &mut View,
    alloc: &mut dyn FnMut(u32, u32) -> *mut c_void,
    counts: &mut Counts,
) -> Option<NearPieces> {
    if let Some(facing) = facing_of(frame, draw, view) {
        counts.asked += 1;
        let stored = stored?;
        // (Nearly all lie on the range: no need of the marks.)
        return if float_past(frame, draw, stored, facing)? { cut_out(frame, draw, stored, uv_scale, &facing.reached, alloc, counts) } else { None };
    }
    match reach_of(frame, draw, view)? {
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

/// `near_cut::find` for `draw`'s vertices `first..end` (`source`: from vertex
/// 0 on), with the boxes kept of them where they lie in PSP RAM.
/// (Not inlined: the boxes, 6 KiB, are on the stack only here.)
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn mark(
    frame: &Frame,
    draw: &Draw,
    stored: &[u16],
    (first, end): (u32, u32),
    source: &[u8],
    marks: &mut Marks,
    reached: &near_cut::Reached,
    counts: &mut Counts,
) -> Option<bool> {
    let format = VertexFormat(draw.vertex_format);
    let stride = format.layout().size as usize;
    let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
    let mut stretches = Stretches { source, stride, room: [0; STRETCH_BYTES / 4], bytes: 0 };
    let mut room = [MaybeUninit::<Box32>::uninit(); MOST_VERTICES / 32];
    let (mut boxes, mut looked_up): (Option<Boxes>, Option<(Span, Found)>) = (None, None);
    if draw.flags & draw_flags::RAW_PSP_RAM != 0 && near_cut::has_boxes(format) && end > first {
        let at = |vertex: u32| source.as_ptr() as usize + vertex as usize * stride;
        let span = Span { address: at(first) as u32, vertices: end - first };
        // Two positions' y, z. Safe: whole vertices of `source` (the caller).
        let samples = [first, end - 1].map(|vertex| unsafe { ((at(vertex) + 8) as *const u32).read_unaligned() });
        let room = &mut room[..span.vertices.div_ceil(32) as usize];
        room.fill(MaybeUninit::new(Box32::UNKNOWN));
        // Safe: just filled in.
        let of = unsafe { core::slice::from_raw_parts_mut(room.as_mut_ptr() as *mut Box32, room.len()) };
        if let Some(found) = with_kept(|kept| kept.look_up(span, frame.frame_number, samples, of)) {
            counts.kept += found.known as u32;
            looked_up = Some((span, found));
            boxes = Some(Boxes { of, filled: false });
        }
    }
    let any = near_cut::find(stored, runs, (first, end), marks, reached, format, &mut stretches, boxes.as_mut());
    counts.bytes += stretches.bytes;
    if let (Some(boxes), Some((span, found)), Some(_)) = (boxes.filter(|boxes| boxes.filled), looked_up, any) {
        with_kept(|kept| kept.keep(span, frame.frame_number, found, boxes.of));
    }
    if KEEP_BOXES.load(Ordering::Relaxed) == 2 && looked_up.is_some_and(|(_, found)| found.known) {
        // Marked again from the vertices themselves.
        let hash = |marks: &Marks| marks.behind.iter().chain(marks.off.iter()).fold(0x811C_9DC5u32, |hash, &word| (hash ^ word).wrapping_mul(0x0100_0193));
        let from_boxes = hash(marks);
        for words in [&mut *marks.seen, &mut *marks.behind, &mut *marks.off] {
            words.fill(0);
        }
        let again = near_cut::find(stored, runs, (first, end), marks, reached, format, &mut stretches, None);
        KEPT_WRONG.fetch_add((again != any || hash(marks) != from_boxes) as u32, Ordering::Relaxed);
        return again;
    }
    any
}

/// Whether a vertex in the span of `draw`'s indices, one of `facing_of`, is
/// past one of the planes. None: too many of them, or out of the draw's
/// memory.
#[inline(never)]
fn float_past(frame: &Frame, draw: &Draw, stored: &[u16], facing: &FacingPlanes) -> Option<bool> {
    let (first, end) = nativeres_core::opaque_source::stored_span(stored, draw.flags & draw_flags::INDEX_RUNS != 0)?;
    let (base, region_end) = raw_window(frame, draw)?;
    let layout = VertexFormat(draw.vertex_format).layout();
    let stride = layout.size as usize;
    let position = base + layout.position_offset as usize;
    // From the first position to the last one's end, copied out of PSP RAM in
    // one go (each load from it costs ~0.5 us, whatever its size).
    let bytes = (end - first - 1) as usize * stride + 12;
    let mut room = [MaybeUninit::<u32>::uninit(); FACING_BYTES / 4];
    if bytes > FACING_BYTES || base + end as usize * stride > region_end || (position | stride) & 3 != 0 {
        return None;
    }
    // Safe: whole vertices of the block the GPU reads, and room for them.
    let copied = unsafe {
        crate::platform::psp_copy(room.as_mut_ptr() as *mut u8, (position + first as usize * stride) as *const u8, bytes as u32);
        core::slice::from_raw_parts(room.as_ptr() as *const u8, bytes)
    };
    Some(facing.any_past(copied, stride))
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
    if !mark(frame, draw, stored, (first, end), source, &mut marks, reached, counts)? {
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
        // Where the GE puts them (core ge_math `corner_position`), as the
        // draw's own corners in its program.
        let centre = nativeres_core::texel_grid::viewport_centre(frame, draw);
        let positions = nativeres_core::ge_math::draw_positions(centre.is_some(), false);
        for (number, (slot, corner)) in numbers_out.iter_mut().zip(corners_out.iter_mut()).take(made).enumerate() {
            *slot = number as u16;
            (corner.u, corner.v) = (corner.u * uv_scale[0], corner.v * uv_scale[1]);
            (corner.x, corner.y) = nativeres_core::ge_math::corner_position(corner.x, corner.y, centre, positions);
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
    const { assert!(3 * BATCH <= nativeres_core::raw_vertex::MOST_CUT_VERTICES) };
    let mut cut_batch = |batch: &[u8], held: usize, numbered: &[u16]| {
        let format = VertexFormat(draw.vertex_format);
        made += nativeres_core::raw_vertex::cut_triangles(frame, format, (transform, camera), colors, (batch, held), numbered, &mut out[made..]);
    };
    let mut readable = true;
    near_cut::split(draw, stored, first, marks, &mut |part| {
        let Part::Cut(triangle) = part else { return };
        if batched == BATCH || (held + 3) * stride > BATCH_BYTES {
            cut_batch(&batch, held, &numbered[..3 * batched]);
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
        cut_batch(&batch, held, &numbered[..3 * batched]);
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
