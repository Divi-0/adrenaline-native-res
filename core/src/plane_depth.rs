//! Draws at one depth: the GE's floored screen z, stored exactly.
//!
//! The GE floors a transformed vertex's screen depth to a whole 16-bit
//! unit (ppsspp-ref GPU/Software/TransformUnit.cpp: `Floor4(scaled[2])` in
//! `PreparePositions4`, the screen position's `u16 z` in `ClipToScreenInternal`),
//! so a draw whose corners lie within one unit has that whole number at
//! every pixel, and so does a through-mode draw at that integer depth: the
//! two tie, and the later one passes an "or equal" test. Phantasy Star
//! Portable draws its dialog boxes as perspective layers at screen depth
//! 38023.15..38023.32 and the names and text over them as through-mode
//! sprites at depth 38023, ">=", depth written: on the GE the text ties
//! with the box (38023 = 38023) and is drawn; with the fraction kept the
//! text lies under the box and fails, every dialog showed its box without
//! a name or a line of text (PPSSPP lists the game under
//! `[VertexDepthRounding]` "to make text show up").
//!
//! The Vita's GPU makes a vertex's depth as offset + scale x (clip z / w)
//! (the viewport's z), in floats: a floored depth sent through clip z and
//! w lands up to a float step off the same depth sent by a through-mode
//! draw (w 1), the division by w rounds. A draw whose corners all floor to
//! one depth (`depths`) therefore takes its depth from the viewport alone:
//! offset `window(depth)`, scale 0 (vita draw.rs `use_draw_viewport`,
//! `use_raw_viewport`), the same float for every such draw at that depth
//! whatever route drew it (CPU corners, GPU-transformed, raw, through mode),
//! and for every pixel, also of triangles the GPU clips. Draws whose
//! corners lie at several depths keep their depth planes as before.

use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::frame::{draw_flags, test_flags, Draw, Frame, FrameVertex, RawCamera, RawTransform};
use crate::near_cut::Viewport;
use crate::raw_blocks;
use crate::transform::ClipVertex;
use crate::vertex::VertexFormat;

/// Draws at one floored depth take it from the viewport (true, default
/// since 2026-12-21), or their corners' float depths as before (false).
/// Debug `zfloor`.
pub static PLANE_DEPTH: AtomicBool = AtomicBool::new(true);

/// Corners a draw whose corners are transformed for the check (a
/// transform's) is checked by, at most: one with more keeps its planes (each
/// corner costs its whole vertex arithmetic). Raw draws facing the screen
/// go to `MOST_VERTICES`, whatever their model zs: `layers` leaves what
/// lies at one depth to `depths`, so no such draw may be missed here (both
/// stop at the first corner at another depth). CPU-made
/// corners are compared as they are, all of them: Phantasy Star Portable's
/// dialog text is 60 sprites, 180 corners, at one depth.
pub const MOST_CORNERS: usize = 96;

/// A corner's depth (`FrameVertex::z`, the PSP depth / 65535) floored to a
/// whole 16-bit unit as the GE does, clamped to 0..65535. `F / 65535.0`
/// gives `F` back for every whole `F` (tested). None for a NaN.
#[inline]
pub fn floored(z: f32) -> Option<u16> {
    let depth = z * 65535.0;
    if depth.is_nan() {
        return None;
    }
    Some(libm_floor(depth.clamp(0.0, 65535.0)) as u16)
}

/// `f32::floor` for values 0..65535 (no_std).
#[inline]
fn libm_floor(value: f32) -> f32 {
    value as u32 as f32
}

/// The window depth the Vita's depth buffer holds for PSP depth `depth`:
/// 0.5 + 0.5 x depth / 65535, what the default viewport (z offset 0.5,
/// scale 0.5) makes of a through-mode corner at that depth.
#[inline]
pub fn window(depth: u16) -> f32 {
    0.5 + 0.5 * (depth as f32 / 65535.0)
}

/// The one floored depth of `corners` (their `FrameVertex::z`), or None if
/// they have several, none, a NaN or more than `most`. Stops at the first
/// that differs.
pub fn of_corners(corners: impl Iterator<Item = f32>, most: usize) -> Option<u16> {
    let mut one = None;
    for (count, z) in corners.enumerate() {
        let depth = floored(z)?;
        if count >= most || one.is_some_and(|one| one != depth) {
            return None;
        }
        one = Some(depth);
    }
    one
}

/// Whether the depths of raw draws are found by looking at their vertices'
/// positions alone (`raw_walk`, `layers_walk`; default), or by making every
/// corner as the vertex programs do, as before (`raw_vertex::RawCorners`):
/// the same answers (replay test plane_depth). Debug `planescan`.
pub static POSITIONS_ONLY: AtomicBool = AtomicBool::new(true);

/// What is known of a draw's depth on the screen (`depths`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depths {
    /// All its corners floor to this one.
    One(u16),
    /// A raw draw facing the screen, not at one depth: its triangles may
    /// each lie at one (`layers`).
    Facing,
    /// Several, or not looked at.
    Several,
}

impl Depths {
    pub fn one(self) -> Option<u16> {
        match self {
            Depths::One(depth) => Some(depth),
            _ => None,
        }
    }
}

/// Copies `size` bytes of memory the CPU reads uncached (PSP RAM) in bursts;
/// target and source start on a word (the Vita's `platform::psp_copy`).
pub type Burst = unsafe fn(target: *mut u8, source: *const u8, size: u32);

/// A draw's vertices, vertex 0 at the start.
#[derive(Clone, Copy)]
pub enum Vertices<'a> {
    /// A raw draw's, as the GPU reads them; `burst`: how to read them where
    /// single loads are slow (`draw_flags::RAW_PSP_RAM`), None: in place.
    Raw { bytes: &'a [u8], burst: Option<Burst> },
    /// Another draw's.
    Corners(&'a [FrameVertex]),
}

impl<'a> Vertices<'a> {
    /// `draw`'s of the finished `frame`. `psp_ram`: those of a raw draw read
    /// in place (`draw_flags::RAW_PSP_RAM`), None: not known.
    pub fn of(frame: &'a Frame, draw: &Draw, psp_ram: Option<&'a [u8]>) -> Option<Self> {
        let first = draw.first_vertex as usize;
        if draw.flags & draw_flags::RAW_VERTICES != 0 {
            let bytes = if draw.flags & draw_flags::RAW_PSP_RAM != 0 { psp_ram? } else { frame.raw_bytes().get(first..)? };
            return Some(Vertices::Raw { bytes, burst: None });
        }
        let corners = if draw.flags & draw_flags::CACHED_VERTICES != 0 {
            frame.cached_vertices().get(first..)?
        } else {
            frame.vertices.get(first..first.checked_add(draw.vertex_count as usize)?)?
        };
        Some(Vertices::Corners(corners))
    }
}

/// Whether `depths` says `Several` to raw `draw` whatever its vertices:
/// skinned, or not facing the screen (`faces`: core `facing::faces_screen`).
pub fn is_several(draw: &Draw, faces: bool) -> bool {
    draw.bones != 0 || !faces
}

/// What `draw`'s corners on the screen say about its depth, if it tests
/// depth (`PLANE_DEPTH` on): CPU-made corners as they are, a transform's
/// corners transformed, raw draws facing the screen (`facing::faces_screen`,
/// no bones) from their positions. Other raw draws never lie at one depth
/// but by chance: not checked. `stored`: the draw's index words
/// (`Frame::stored_indices`).
pub fn depths(frame: &Frame, draw: &Draw, stored: &[u16], vertices: Vertices) -> Depths {
    if !PLANE_DEPTH.load(Ordering::Relaxed) || draw.tests & test_flags::DEPTH_TEST == 0 {
        return Depths::Several;
    }
    let one = match vertices {
        Vertices::Raw { bytes, burst } => {
            let Some((transform, camera)) = frame.raw_transform_of(draw) else {
                return Depths::Several;
            };
            if is_several(draw, crate::facing::faces_screen(transform, camera)) {
                return Depths::Several;
            }
            let quick = if POSITIONS_ONLY.load(Ordering::Relaxed) { raw_walk(draw, stored, (transform, camera), bytes, burst) } else { None };
            match quick.unwrap_or_else(|| raw_plane(frame, draw, stored, (transform, camera), bytes)) {
                Some(depth) => Some(depth),
                None => return Depths::Facing,
            }
        }
        Vertices::Corners(corners) if draw.flags & draw_flags::RAW_VERTICES == 0 => corners_plane(frame, draw, stored, corners),
        Vertices::Corners(_) => None,
    };
    one.map_or(Depths::Several, Depths::One)
}

/// `depths` for corners of ours.
fn corners_plane(frame: &Frame, draw: &Draw, stored: &[u16], vertices: &[FrameVertex]) -> Option<u16> {
    let mut corners = Frame::corners_of_stored(draw, stored);
    if draw.transform != 0 {
        let transform = frame.transform_of(draw);
        let z = |index: u16| vertices.get(index as usize).map_or(f32::NAN, |vertex| transform.map_or(vertex.z, |transform| transform.to_screen(vertex).z));
        return of_corners(corners.map(z), MOST_CORNERS);
    }
    // Every vertex at one z, bit for bit: every corner too, in one pass over
    // the vertices instead of one over the (more) corners. (The cache's
    // window goes on past the draw's.)
    let (first, rest) = vertices.split_first()?;
    let z = first.z.to_bits();
    if draw.flags & draw_flags::CACHED_VERTICES == 0 && rest.iter().all(|vertex| vertex.z.to_bits() == z) {
        return corners.next().and_then(|_| floored(first.z));
    }
    of_corners(corners.map(|index| vertices.get(index as usize).map_or(f32::NAN, |vertex| vertex.z)), usize::MAX)
}

/// The most of a raw draw's vertices copied out of uncached memory at once.
const ROOM_BYTES: usize = 1024;

/// A raw draw's vertex bytes, read in place or, where that is slow, through
/// a copy of the stretch around them.
pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    burst: Option<Burst>,
    /// The stretch copied: `len` bytes from `start`; none is copied past
    /// `end` but for a vertex asked for there.
    room: [MaybeUninit<u32>; ROOM_BYTES / 4],
    start: usize,
    len: usize,
    end: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8], burst: Option<Burst>, end: usize) -> Self {
        Reader { bytes, burst, room: [const { MaybeUninit::uninit() }; ROOM_BYTES / 4], start: 0, len: 0, end }
    }

    /// `size` bytes (a vertex's at most) at `offset`.
    #[inline]
    pub(crate) fn get(&mut self, offset: usize, size: usize) -> Option<&[u8]> {
        let Some(burst) = self.burst else {
            return self.bytes.get(offset..offset + size);
        };
        if offset < self.start || offset + size > self.start + self.len {
            self.fill(burst, offset, size)?;
        }
        // Safe: `fill` wrote the first `len` bytes.
        let room = unsafe { core::slice::from_raw_parts(self.room.as_ptr() as *const u8, self.len) };
        room.get(offset - self.start..offset + size - self.start)
    }

    #[inline(never)]
    fn fill(&mut self, burst: Burst, offset: usize, size: usize) -> Option<()> {
        // From the word it starts in.
        let start = offset.checked_sub((self.bytes.as_ptr() as usize + offset) & 3)?;
        let stop = self.end.max(offset + size).min(start + ROOM_BYTES).min(self.bytes.len());
        if stop < offset + size {
            return None;
        }
        // Safe: inside `bytes`, at most the room's bytes, both on a word.
        unsafe { burst(self.room.as_mut_ptr() as *mut u8, self.bytes.as_ptr().add(start), (stop - start) as u32) };
        (self.start, self.len) = (start, stop - start);
        Some(())
    }
}

/// Where a raw draw's positions lie in its vertices, and the matrices that
/// take them to the screen.
struct Positions<'a> {
    stride: usize,
    /// The position in a vertex, and the bytes of one of its fields.
    at: usize,
    field: usize,
    scale: f32,
    transform: &'a RawTransform,
    camera: &'a RawCamera,
    /// The GE's screen range, for `near_cut::on` (sprites aren't asked for it).
    range: Option<Viewport>,
    /// `draw_flags::RAW_SPRITES`: corner index i is the pair of vertices 2i
    /// and 2i + 1, its depth the second one's (`RawCorners::sprite_corner`).
    sprites: bool,
}

/// A raw draw's corner: its index, its model z as it lies in memory, its depth.
type Seen = (u32, u32, u16);

impl<'a> Positions<'a> {
    /// None for a format without a position field.
    fn new(draw: &Draw, transform: &'a RawTransform, camera: &'a RawCamera) -> Option<Self> {
        let format = VertexFormat(draw.vertex_format);
        let sprites = draw.flags & draw_flags::RAW_SPRITES != 0;
        let field = [0usize, 1, 2, 4][(format.0 >> 7 & 3) as usize];
        let layout = format.layout();
        (field != 0).then(|| Positions {
            stride: layout.size as usize,
            at: layout.position_offset as usize,
            field,
            scale: format.position_scale(),
            transform,
            camera,
            range: (crate::near_cut::on() && !sprites).then(|| Viewport::of_raw(camera)),
            sprites,
        })
    }

    /// A field (s8, s16 or float) as it lies in memory.
    #[inline(always)]
    fn word(&self, bytes: &[u8]) -> u32 {
        match *bytes {
            [a, b, c, d] => u32::from_le_bytes([a, b, c, d]),
            [a, b] => u16::from_le_bytes([a, b]) as u32,
            [a] => a as u32,
            _ => 0,
        }
    }

    /// Corner `index`. None: as `vertex`, or a sprite between two model zs.
    fn see(&self, reader: &mut Reader, index: u16) -> Option<Seen> {
        if self.sprites {
            let (a, b) = (self.vertex(reader, 2 * index as usize)?, self.vertex(reader, 2 * index as usize + 1)?);
            return (a.0 == b.0).then_some((index as u32, b.0, b.1));
        }
        let (z, depth) = self.vertex(reader, index as usize)?;
        Some((index as u32, z, depth))
    }

    /// Vertex `vertex` as the GPU's program and `RawCorners` put it on the
    /// screen (the same operations, `raw_blocks`): its model z in memory, its
    /// depth. None: not simply a corner of its triangles, past the near plane
    /// or off the GE's range (`near_cut::cut`), or unreadable, or a NaN.
    #[inline(never)]
    fn vertex(&self, reader: &mut Reader, vertex: usize) -> Option<(u32, u16)> {
        let bytes = reader.get(vertex * self.stride + self.at, 3 * self.field)?;
        let mut fields = [0u32; 3];
        for (field, bytes) in fields.iter_mut().zip(bytes.chunks_exact(self.field)) {
            *field = self.word(bytes);
        }
        let model = fields.map(|word| {
            let raw = match self.field {
                1 => word as u8 as i8 as f32,
                2 => word as u16 as i16 as f32,
                _ => f32::from_bits(word),
            };
            raw * self.scale
        });
        let ([x, y, z, w], _) = raw_blocks::clip_position(self.transform, self.camera, model);
        let clip = ClipVertex { x, y, z, w, ..ClipVertex::default() };
        if !clip.visible() || self.range.is_some_and(|range| !range.in_range(&clip)) {
            return None;
        }
        Some((fields[2], floored(raw_blocks::clip_to_screen(self.camera, &clip).z)?))
    }

    /// A triangle's vertices; those the last one had are known.
    #[inline]
    fn triangle(&self, reader: &mut Reader, last: &[Seen; 3], indices: [u16; 3]) -> Option<[Seen; 3]> {
        let mut seen = *last;
        for (slot, index) in seen.iter_mut().zip(indices) {
            *slot = match last.iter().find(|known| known.0 == index as u32) {
                Some(&known) => known,
                None => self.see(reader, index)?,
            };
        }
        Some(seen)
    }

    /// Whether the vertices `first..end` have the model z `z`, bit for bit.
    #[inline(never)]
    fn one_z(&self, reader: &mut Reader, (first, end): (u32, u32), z: u32) -> bool {
        let at = self.at + 2 * self.field;
        (first as usize..end as usize).all(|vertex| reader.get(vertex * self.stride + at, self.field).is_some_and(|field| self.word(field) == z))
    }
}

/// No vertex.
const UNSEEN: Seen = (u32::MAX, 0, 0);

/// `raw_plane` from the positions alone (`Some`: its answer), for a draw
/// whose triangles looked at are all drawn whole; None: ask `raw_plane`.
///
/// Most such draws are a few sprites at one model z: their first triangle's
/// depth is the answer once every vertex between the lowest and the highest
/// used has its z. Read from uncached PSP RAM that is one burst, where
/// `raw_plane` loads each corner's z byte by byte and its first vertices
/// word by word (Phantasy Star Portable's character creator: 55 of its 118
/// draws).
#[inline(never)]
pub fn raw_walk(draw: &Draw, stored: &[u16], (transform, camera): (&RawTransform, &RawCamera), bytes: &[u8], burst: Option<Burst>) -> Option<Option<u16>> {
    let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
    let sprites = draw.flags & draw_flags::RAW_SPRITES != 0;
    if crate::ge_math::GE_EXACT_DEPTH.load(Ordering::Relaxed) != 0 {
        return None;
    }
    let positions = Positions::new(draw, transform, camera)?;
    let mut span = crate::opaque_source::stored_span(stored, runs)?;
    if sprites {
        // Their corners' pairs: four a sprite of a run (`stored_span` counts
        // two).
        if runs {
            span.1 = stored.chunks_exact(3).map(|run| run[2] as u32 + 4 * run[1] as u32).max()?;
        }
        span = (2 * span.0, 2 * span.1);
    }
    let mut reader = Reader::new(bytes, burst, span.1 as usize * positions.stride);
    // The first stretch from the lowest vertex on: mostly all there is.
    reader.get(span.0 as usize * positions.stride + positions.at, 3 * positions.field)?;
    let mut corners = Frame::corners_of_stored(draw, stored);
    let mut last = [UNSEEN; 3];
    let (mut z, mut depth, mut one_z) = (0, 0, true);
    let mut count = 0;
    while let Some(a) = corners.next() {
        let indices = [a, corners.next()?, corners.next()?];
        last = positions.triangle(&mut reader, &last, indices)?;
        if count == 0 {
            (_, z, depth) = last[0];
        }
        one_z &= last.iter().all(|seen| seen.1 == z);
        if last.iter().any(|seen| seen.2 != depth) {
            // (One model z at two depths, rounding: only the first
            // triangle's count.)
            return (count == 0 || !one_z).then_some(None);
        }
        if count == 0 && one_z {
            // At most so many corners: 3 a strip's word, 6 a sprite of a run.
            let most = if runs { stored.chunks_exact(3).map(|run| 6 * run[1] as usize).sum() } else { 3 * stored.len() };
            if most <= MOST_VERTICES && positions.one_z(&mut reader, span, z) {
                return Some(Some(depth));
            }
        }
        count += 3;
        if count > MOST_VERTICES {
            return Some(None);
        }
    }
    (count != 0).then_some(Some(depth))
}

/// The one floored depth of a raw draw facing the screen, if it has one:
/// its corners made as the vertex programs make them. `bytes`: its vertices,
/// vertex 0 at the start.
#[cold]
#[inline(never)]
fn raw_plane(frame: &Frame, draw: &Draw, stored: &[u16], (transform, camera): (&RawTransform, &RawCamera), bytes: &[u8]) -> Option<u16> {
    let corners = crate::raw_vertex::RawCorners::new(
        frame,
        0,
        draw.vertex_format,
        (*transform, *camera),
        crate::frame::RawColors::default(),
        &[],
        Frame::corners_of_stored(draw, stored),
        draw.flags & draw_flags::RAW_SPRITES != 0,
    )
    .over(bytes);
    // Facing the screen, every vertex at one model z: one depth, worked
    // out from one triangle, however many there are.
    let most = if one_model_z(draw, stored, bytes) { 3 } else { MOST_VERTICES };
    let taken = if most == 3 { 3 } else { usize::MAX };
    of_corners(corners.take(taken).map(|corner| corner.z), most)
}

/// Vertices `one_model_z` reads, at most.
pub const MOST_VERTICES: usize = 4096;

/// Whether every vertex of raw `draw` (index words `stored`; read from
/// `bytes`, vertex 0 at the start) has one model z, bit for bit (at most
/// `MOST_VERTICES` read). For a draw facing the
/// screen that is one depth for all of them, found without their corners:
/// Phantasy Star Portable's title backdrop, 1218 corners at model z -79, is
/// one draw with the beam and the layers over it at its depth; left with its
/// float depth it lay over their floored one and they failed ">=".
fn one_model_z(draw: &Draw, stored: &[u16], bytes: &[u8]) -> bool {
    let layout = VertexFormat(draw.vertex_format).layout();
    let stride = layout.size as usize;
    // Sprites: corner index i is the pair of vertices 2i (A) and 2i + 1 (B).
    let (step, per_index) = if draw.flags & draw_flags::RAW_SPRITES != 0 { (2 * stride, 2) } else { (stride, 1) };
    // The position's z field as it lies in memory (s8, s16 or float: 1, 2 or
    // 4 bytes after x and y): equal bytes, equal model z. Only those bytes
    // are read (the vertices may be uncached PSP RAM).
    let size = [0usize, 1, 2, 4][(draw.vertex_format >> 7 & 3) as usize];
    let at = layout.position_offset as usize + 2 * size;
    if size == 0 {
        return false;
    }
    let mut first: Option<u32> = None;
    for (count, index) in Frame::corners_of_stored(draw, stored).enumerate() {
        if count >= MOST_VERTICES {
            return false;
        }
        for vertex in 0..per_index {
            let offset = index as usize * step + vertex * stride + at;
            let Some(field) = bytes.get(offset..offset + size) else {
                return false;
            };
            let z = field.iter().rev().fold(0u32, |z, &byte| z << 8 | byte as u32);
            if *first.get_or_insert(z) != z {
                return false;
            }
        }
    }
    first.is_some()
}

/// Triangles a draw is checked by for `layers`, at most.
pub const MOST_TRIANGLES: usize = 128;
/// Runs of one depth a layered draw is drawn in, at most.
pub const MOST_RUNS: usize = 16;

/// Puts triangle `triangle` at `depth` behind `runs[..count]`; how many runs
/// then, None: more than fit.
#[inline]
fn add_to_runs(runs: &mut [(u32, u16); MOST_RUNS], count: usize, triangle: u32, depth: u16) -> Option<usize> {
    if count != 0 && runs[count - 1].1 == depth {
        return Some(count);
    }
    *runs.get_mut(count)? = (triangle, depth);
    Some(count + 1)
}

/// A raw draw facing the screen (`Depths::Facing`) whose layers lie at
/// several depths, each triangle at one (floored): the runs of its triangles
/// (`indices`, the triangle list the GPU draws, relative to the draw's first
/// vertex) at one depth, as (first triangle, depth) in `runs`; returns how
/// many (0: not such a draw, a triangle at several depths, behind the near
/// plane, more than `MOST_TRIANGLES` or `MOST_RUNS`, or one depth only:
/// `depths`). `bytes`: its vertices, vertex 0 at the start. Each
/// run is drawn with its depth from the viewport. The recorder joins the
/// GE's prims into one draw: Phantasy Star Portable's dialog box is 18
/// strips of layers at 38017.75..38023.31, one draw of 92 triangles; the
/// text over it ties with the layers at 38023.
pub fn layers(frame: &Frame, draw: &Draw, bytes: &[u8], indices: &[u16], runs: &mut [(u32, u16); MOST_RUNS]) -> usize {
    if draw.flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM | draw_flags::RAW_SPRITES) != draw_flags::RAW_VERTICES
        || indices.len() % 3 != 0
        || indices.len() / 3 > MOST_TRIANGLES
    {
        return 0;
    }
    let Some((transform, camera)) = frame.raw_transform_of(draw) else {
        return 0;
    };
    let quick = if POSITIONS_ONLY.load(Ordering::Relaxed) { layers_walk(draw, (transform, camera), bytes, indices, runs) } else { None };
    quick.unwrap_or_else(|| layers_of_corners(frame, draw, (transform, camera), bytes, indices, runs))
}

/// `layers` from the positions alone, for triangles all drawn whole; None:
/// ask `layers_of_corners`.
#[inline(never)]
fn layers_walk(draw: &Draw, (transform, camera): (&RawTransform, &RawCamera), bytes: &[u8], indices: &[u16], runs: &mut [(u32, u16); MOST_RUNS]) -> Option<usize> {
    if crate::ge_math::GE_EXACT_DEPTH.load(Ordering::Relaxed) != 0 {
        return None;
    }
    let positions = Positions::new(draw, transform, camera)?;
    let mut reader = Reader::new(bytes, None, 0);
    let mut last = [UNSEEN; 3];
    let mut count = 0;
    for (triangle, corners) in indices.chunks_exact(3).enumerate() {
        last = positions.triangle(&mut reader, &last, [corners[0], corners[1], corners[2]])?;
        let depth = last[0].2;
        if last[1].2 != depth || last[2].2 != depth {
            return Some(0);
        }
        match add_to_runs(runs, count, triangle as u32, depth) {
            Some(runs) => count = runs,
            None => return Some(0),
        }
    }
    Some(if count < 2 { 0 } else { count })
}

/// `layers` from the corners as the vertex programs make them.
#[cold]
#[inline(never)]
fn layers_of_corners(frame: &Frame, draw: &Draw, (transform, camera): (&RawTransform, &RawCamera), bytes: &[u8], indices: &[u16], runs: &mut [(u32, u16); MOST_RUNS]) -> usize {
    // Depth only: no colour rules (no lighting worked out).
    let mut corners = crate::raw_vertex::RawCorners::new(
        frame,
        0,
        draw.vertex_format,
        (*transform, *camera),
        crate::frame::RawColors::default(),
        &[],
        indices.iter().copied(),
        false,
    )
    .over(bytes);
    let mut count = 0;
    let mut triangle = 0u32;
    while let Some(a) = corners.next() {
        let (Some(b), Some(c)) = (corners.next(), corners.next()) else {
            return 0;
        };
        let Some(depth) = of_corners([a.z, b.z, c.z].into_iter(), 3) else {
            return 0;
        };
        match add_to_runs(runs, count, triangle, depth) {
            Some(runs) => count = runs,
            None => return 0,
        }
        triangle += 1;
    }
    // A triangle left out or cut (near plane): the runs would not match the
    // GPU's triangles.
    if corners.left_out || triangle as usize != indices.len() / 3 || count < 2 {
        return 0;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{RawCamera, RawColors, RawTransform};

    #[test]
    fn whole_depths_come_back_whole() {
        for depth in 0..=65535u32 {
            assert_eq!(floored(depth as f32 / 65535.0), Some(depth as u16), "{depth}");
        }
        assert_eq!(floored(-0.25), Some(0));
        assert_eq!(floored(1.5), Some(65535));
        assert_eq!(floored(f32::NAN), None);
    }

    /// Phantasy Star Portable's dialog box (a dump of Laia's first line,
    /// 2026-12-21): a layer at model z -71.03, identity world and view, the
    /// game's perspective projection and viewport z (scale -27635, centre
    /// 37635), screen depth 38023.15; the name and text over it: through-mode
    /// sprites at depth 38023, ">=". On the GE both are 38023 and the text
    /// passes; with the box's fraction kept it lies over the text's depth.
    #[test]
    fn the_dialog_box_and_its_text_tie_at_one_depth() {
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let camera = RawCamera {
            view: identity,
            projection: [[1.3684082, 0.0, 0.0, 0.0], [0.0, 2.414856, 0.0, 0.0], [0.0, 0.0, -3.3333898e-5, -1.0000305], [0.0, 0.0, -1.0, 0.0]],
            viewport: [240.0, 136.0, 240.0, -136.0],
            depth: [37635.0 / 65535.0, -27635.0 / 65535.0, 0.0, 0.0],
            ..RawCamera::default()
        };
        let transform = RawTransform { world: identity, ..RawTransform::default() };
        assert!(crate::facing::faces_screen(&transform, &camera));
        let corner = |x: f32, y: f32| {
            let clip = crate::raw_blocks::clip_vertex(&transform, &camera, &RawColors::default(), &[0.0; 4], [x, y, -71.03], [0.0; 2], None);
            crate::raw_blocks::clip_to_screen(&camera, &clip)
        };
        let box_corners = [corner(-41.892773, -12.54404), corner(41.892773, -12.54404), corner(-44.48809, -25.953186), corner(44.48809, -25.953186)];
        let box_depth = box_corners[0].z * 65535.0;
        assert!(box_depth > 38023.0 && box_depth < 38024.0, "{box_depth}");
        let text_z = 38023.0 / 65535.0;
        // Before: the box's own depth over the text's, ">=" fails.
        assert!(0.5 + 0.5 * box_corners[0].z > 0.5 + 0.5 * text_z);
        // The GE's floor: one depth, one window value, bit for bit.
        assert_eq!(of_corners(box_corners.iter().map(|corner| corner.z), MOST_CORNERS), Some(38023));
        assert_eq!(of_corners([text_z; 4].into_iter(), MOST_CORNERS), Some(38023));
        assert_eq!(window(38023).to_bits(), (0.5f32 + 0.5 * text_z).to_bits());
    }

    /// Phantasy Star Portable's dialog box again: its layers are one draw,
    /// but where the ring of raw vertices starts a new window (every 57
    /// frames) they are two, and one of them holds only layers that floor to
    /// 38023, at several model zs and with more than `MOST_CORNERS` corners.
    /// `depths` called it `Facing`, `layers` found one run and left it to
    /// `depths`: it kept its float depths, and the name and the text were
    /// gone for that frame (2026-12-22).
    #[test]
    fn many_layers_that_floor_to_one_depth_have_it() {
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let camera = RawCamera {
            view: identity,
            projection: [[1.3684082, 0.0, 0.0, 0.0], [0.0, 2.414856, 0.0, 0.0], [0.0, 0.0, -3.3333898e-5, -1.0000305], [0.0, 0.0, -1.0, 0.0]],
            viewport: [240.0, 136.0, 240.0, -136.0],
            depth: [37635.0 / 65535.0, -27635.0 / 65535.0, 0.0, 0.0],
            ..RawCamera::default()
        };
        let transform = RawTransform { world: identity, ..RawTransform::default() };
        let frame = crate::frame::new_boxed_frame();
        for triangles in [1usize, 32, 33, 60, MOST_TRIANGLES, 1000] {
            let corner = |index: usize| [[-41.9f32, -12.5], [41.9, -12.5], [-44.5, -25.9]][index % 3];
            let mut words: Vec<f32> = (0..3 * triangles).flat_map(|index| [corner(index)[0], corner(index)[1], if index / 3 % 2 == 0 { -71.03 } else { -71.01 }]).collect();
            let stored: Vec<u16> = (0..3 * triangles as u16).collect();
            let draw = Draw {
                vertex_format: 3 << 7,
                flags: draw_flags::RAW_VERTICES,
                index_count: stored.len() as u32,
                tests: test_flags::DEPTH_TEST,
                ..Draw::default()
            };
            let mut ask = |words: &[f32]| {
                // Safe: the words' bytes.
                let bytes = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const u8, 4 * words.len()) };
                let was = raw_plane(&frame, &draw, &stored, (&transform, &camera), bytes);
                assert_eq!(raw_walk(&draw, &stored, (&transform, &camera), bytes, None), Some(was), "{triangles} triangles");
                was
            };
            assert_eq!(ask(&words), Some(38023), "{triangles} triangles");
            // The last corner at another depth: not one.
            let last = words.len() - 1;
            words[last] = -75.0;
            assert_eq!(ask(&words), None, "{triangles} triangles");
        }
    }

    #[test]
    fn corners_at_several_depths_have_no_plane() {
        assert_eq!(of_corners([0.25, 0.25, 0.5].into_iter(), MOST_CORNERS), None);
        assert_eq!(of_corners(core::iter::empty(), MOST_CORNERS), None);
        assert_eq!(of_corners([0.25; MOST_CORNERS].into_iter(), MOST_CORNERS), Some(16383));
        assert_eq!(of_corners([0.25; MOST_CORNERS + 1].into_iter(), MOST_CORNERS), None);
        assert_eq!(of_corners([0.25; 180].into_iter(), usize::MAX), Some(16383));
        // Within one unit: one depth, as on the GE.
        assert_eq!(of_corners([38023.15 / 65535.0, 38023.9 / 65535.0].into_iter(), MOST_CORNERS), Some(38023));
    }

    /// `raw_walk` and `layers_walk` answer as the corners made whole do, over
    /// draws of every kind near the edges of what they take: vertices at one
    /// model z and at several, off the screen's range, behind the camera,
    /// not finite; lists, strips and runs, past `MOST_CORNERS`; read in place
    /// and through a copy.
    #[test]
    fn positions_alone_give_the_corners_answers() {
        unsafe fn copy(target: *mut u8, source: *const u8, size: u32) {
            assert!(target as usize & 3 == 0 && source as usize & 3 == 0 && size as usize <= ROOM_BYTES);
            core::ptr::copy_nonoverlapping(source, target, size as usize);
        }
        let mut seed = 0x2545_F491u32;
        let mut random = move |below: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 7) % below
        };
        let frame = crate::frame::new_boxed_frame();
        let (mut planes, mut several, mut layered, mut sprite_planes, mut asked) = (0, 0, 0, 0, 0);
        for round in 0..100_000 {
            // s8, s16 or float positions, some with texture coordinates and colour.
            let kind = 1 + random(3);
            let format = kind << 7 | [0, 7 << 2, 2 | 7 << 2, 3 | 5 << 2][random(4) as usize];
            let positions_only = VertexFormat(format);
            let layout = positions_only.layout();
            let stride = layout.size as usize;
            let most = [6, 40, 300][random(3) as usize];
            let vertices = 3 + random(most) as usize;
            let mut words = vec![0u32; (vertices * stride).div_ceil(4) + 1];
            // Safe: the words' bytes.
            let bytes = unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, 4 * words.len()) };
            let planes_of_z = [1, 1, 2, 4, 4][random(5) as usize];
            for vertex in 0..vertices {
                let at = vertex * stride + layout.position_offset as usize;
                let mut position = [random(200) as f32 - 100.0, random(200) as f32 - 100.0, -71.0 - [0.0, 0.001, 0.4, 5.0][(vertex as u32 / 6 % planes_of_z) as usize]];
                if random(200) == 0 {
                    position[random(3) as usize] = [f32::NAN, f32::INFINITY, 1e30, 40_000.0, -40_000.0, 3.0, -0.0][random(7) as usize];
                }
                for (field, value) in position.into_iter().enumerate() {
                    match kind {
                        1 => bytes[at + field] = value as i32 as u8,
                        2 => bytes[at + 2 * field..][..2].copy_from_slice(&((value * 100.0) as i32 as i16).to_le_bytes()),
                        _ => bytes[at + 4 * field..][..4].copy_from_slice(&value.to_le_bytes()),
                    }
                }
            }
            // (s8 and s16 are fractions: the world matrix makes them as large.)
            let grow = [128.0, 327.68, 1.0][kind as usize - 1];
            let (sin, cos) = [(0.0, 1.0), (0.6, 0.8)][random(2) as usize];
            let transform = RawTransform {
                world: [[grow * cos, -grow * sin, 0.0, random(50) as f32], [grow * sin, grow * cos, 0.0, 0.0], [0.0, 0.0, grow, random(3) as f32 * 30.0]],
                ..RawTransform::default()
            };
            let camera = RawCamera {
                view: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                projection: [[1.3684082, 0.0, 0.0, 0.0], [0.0, 2.414856, 0.0, 0.0], [0.0, 0.0, -1.02, -2.02], [0.0, 0.0, -1.0, 0.0]],
                viewport: [240.0, 136.0, 240.0, -136.0],
                depth: [37635.0 / 65535.0, -27635.0 / 65535.0, 1808.0, 1912.0],
                ..RawCamera::default()
            };
            assert!(crate::facing::faces_screen(&transform, &camera));
            let runs = random(2) == 0;
            let mut stored: Vec<u16> = Vec::new();
            if runs {
                let mut first = random(3) as usize;
                while first + 3 <= vertices && stored.len() < 60 {
                    let count = 3 + random((vertices - first - 2) as u32) as usize;
                    stored.extend([3 + random(3) as u16, count as u16, first as u16]);
                    first += count;
                }
            } else if random(2) == 0 {
                // The vertices in order: each triangle in one layer.
                stored.extend(0..(vertices - vertices % 3) as u16);
            } else {
                stored.extend((0..3 * (1 + random(80))).map(|_| random(vertices as u32) as u16));
            }
            // Sprites: corners of pairs of vertices, four a sprite of a run.
            let sprites = random(4) == 0;
            if sprites && runs {
                let most = (vertices as u32 / 8).max(1);
                stored = vec![6, 1 + random(most) as u16, 0];
            } else if sprites {
                stored.iter_mut().for_each(|index| *index %= vertices as u16 / 2);
            }
            let draw = Draw {
                vertex_format: format,
                flags: draw_flags::RAW_VERTICES | if runs { draw_flags::INDEX_RUNS } else { 0 } | if sprites { draw_flags::RAW_SPRITES } else { 0 },
                index_count: stored.len() as u32,
                tests: test_flags::DEPTH_TEST,
                ..Draw::default()
            };
            let was = raw_plane(&frame, &draw, &stored, (&transform, &camera), bytes);
            for burst in [None, Some(copy as Burst)] {
                if let Some(now) = raw_walk(&draw, &stored, (&transform, &camera), bytes, burst) {
                    assert_eq!(now, was, "round {round}, {draw:?}, {stored:?}");
                    asked += 1;
                    planes += now.is_some() as u32;
                    several += now.is_none() as u32;
                }
            }
            if sprites {
                sprite_planes += raw_walk(&draw, &stored, (&transform, &camera), bytes, None).flatten().is_some() as u32;
                continue; // (no layers)
            }
            let list: Vec<u16> = Frame::corners_of_stored(&draw, &stored).take(3 * MOST_TRIANGLES).collect();
            let (mut was_runs, mut now_runs) = ([(0, 0); MOST_RUNS], [(0, 0); MOST_RUNS]);
            let was = layers_of_corners(&frame, &draw, (&transform, &camera), bytes, &list, &mut was_runs);
            if let Some(now) = layers_walk(&draw, (&transform, &camera), bytes, &list, &mut now_runs) {
                assert_eq!((now, &now_runs[..now]), (was, &was_runs[..was]), "round {round}");
                layered += (now != 0) as u32;
            }
        }
        let counts = [asked, planes, several, layered, sprite_planes];
        assert!(counts.iter().zip([60_000, 10_000, 5_000, 1_000, 1_000]).all(|(&count, least)| count > least), "{counts:?}");
    }
}
