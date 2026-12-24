//! The GE's curved surfaces: BEZIER (0x05) and SPLINE (0x06) draw a grid of
//! 4x4 control points as triangles, cut into PATCH_DIVISION steps per patch.
//!
//! Evaluated as the GE does it, bit exact (ppsspp-ref GPU/Common/SplineCommon.cpp,
//! `TessellateBezierGE` / `TessellateSplineGE`, from the gpu/probe experiments
//! exp48-51, exp139-145): the parameter is k/256, rounded toward the middle of
//! the patch; each control column is evaluated at v first, then the row of
//! those at u, by de Casteljau (Bezier) or de Boor (spline) with the GE's
//! lerp in 16-bit fixed point (`lerp`). Colours take the same lerp on
//! (c << 7) | 0x7F per channel. Without texture coordinates in the vertices
//! the GE generates them: the patch's index plus k/256. Normals (only with
//! lighting, vertex normals or environment mapping) are the cross product of
//! the two tangents the de Casteljau leaves, summed as the matrix unit does.
//!
//! The capture thread queues a curve as one job (`recorder::record_curve`,
//! `CurveJob`) with its control points' memory; the recorder thread reads
//! the control points, has a tile of the grid evaluated at a time (`tiles`,
//! `evaluate`) into a vertex buffer of its own format (`curve_format`) and
//! records it as an indexed triangle list read through `CurveMemory`, like
//! any PRIM (`recorder::record_curve_job`).

use crate::memory::PspMemory;
use crate::vertex::VertexFormat;

/// Curves are drawn (debug `curves`, default on); off: left out, as before
/// 2026-11-28 (the GE's address still moves past their control points).
pub static CURVES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The tessellation a frame may spend on curves, in `Surface::cost` units
/// (debug `curvebudget`, 0 = no limit). A curve that would go past it is
/// left out whole, as all curves were before 2026-11-28; the ones before it
/// in the frame are drawn. The tessellation runs inside the capture's walk:
/// Kenka Bancho's word mini-game swirl (seven splines, 58,170 units a
/// frame) took the walk to ~105 ms, past the plugin's 50 ms GE sync wait,
/// so every frame was dropped as torn and the picture stood still for
/// seconds. ~2.4 us a unit on the Vita (2026-11-28, beam frames at budgets
/// 0 / 6,400 / 12,000). The default keeps the Menchi Beam's frame whole
/// (yard barrier 2,340 + ribbon 15,435 units: capture ~40 ms, the game at
/// ~19 fps while it flies, chosen over leaving the ribbon out). Since the
/// curve work got faster (shared corners, NEON, raw tiles split between
/// the walk and the recorder, 2026-11-29/30) the budget is only a guard
/// against frames that would stand still: 64,000 (2026-12-06) draws the
/// word game's whole swirl (58,170) and Kenka Bancho's MOVES screen floor
/// glow (one 4 x 4 spline at 64 x 64: 43,680 units, walk 4.4 ms, 30 fps;
/// left out at 18,000).
pub static BUDGET: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(DEFAULT_BUDGET);
pub const DEFAULT_BUDGET: u32 = 64_000;

/// A curve tile's vertices are read, lit and transformed once each on the
/// CPU path, however many triangles share them (debug `curvecorners`,
/// default on); off: once per corner, as before 2026-11-29 (a grid vertex
/// is a corner of up to six triangles, ~3-4 corners a vertex). The same
/// per-vertex work either way: the triangles get the same corner values.
pub static SHARED_CORNERS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The most control points a curve may have to be drawn (the GE takes up to
/// 255 x 255). Games use few: Kenka Bancho's yard barrier 4x4 and 4x8.
pub const MAX_POINTS: usize = 256;
/// The most vertices of one tile (one recorded draw).
pub const TILE_VERTICES: usize = 256;
/// The most indices of one tile: 6 per quad, fewer quads than vertices.
pub const TILE_INDICES: usize = 6 * TILE_VERTICES;
/// A spline tile spans at most this many control columns (`tiles`).
const MAX_COLUMNS: usize = 20;
/// Words of one vertex in the curve format, at most (texture coordinates,
/// colour, normal, position).
pub const MAX_VERTEX_WORDS: usize = 9;

/// Where `CurveMemory` serves a tile's vertices and indices: addresses that
/// are no PSP memory, so nothing else is read there.
pub const VERTEX_BASE: u32 = 0x0F00_0000;
pub const INDEX_BASE: u32 = 0x0F80_0000;

/// One control point, as the GE takes it: position and texture coordinates
/// scaled to the GE's numbers (`VertexFormat::position_scale`,
/// `texcoord_scale`), the colour per channel (R, G, B, A).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ControlPoint {
    pub position: [f32; 3],
    pub texcoord: [f32; 2],
    pub color: [u8; 4],
}

impl ControlPoint {
    pub const ZERO: ControlPoint = ControlPoint { position: [0.0; 3], texcoord: [0.0; 2], color: [0; 4] };
}

/// What a curve command draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bezier,
    /// Bit 0: the first edge is open, bit 1: the last edge is open.
    Spline { type_u: u32, type_v: u32 },
}

/// A curve command's grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Surface {
    pub kind: Kind,
    pub points_u: u32,
    pub points_v: u32,
    pub patches_u: u32,
    pub patches_v: u32,
    /// PATCH_DIVISION: steps per patch (at least 1).
    pub tess_u: u32,
    pub tess_v: u32,
}

impl Surface {
    /// The grid of a BEZIER or SPLINE command with data `data` and
    /// PATCH_DIVISION `division` (7 bits per axis, 0 taken as 1, as
    /// PPSSPP's GPUState getPatchDivisionU/V and SurfaceInfo::BaseInit).
    /// `None` when it draws nothing: fewer than 4 points along u or v
    /// (PPSSPP's SubmitCurve: the hardware draws nothing then).
    pub fn of(spline: bool, data: u32, division: u32) -> Option<Surface> {
        let points_u = data & 0xFF;
        let points_v = (data >> 8) & 0xFF;
        if points_u < 4 || points_v < 4 {
            return None;
        }
        let (kind, patches_u, patches_v) = if spline {
            (Kind::Spline { type_u: (data >> 16) & 3, type_v: (data >> 18) & 3 }, points_u - 3, points_v - 3)
        } else {
            (Kind::Bezier, (points_u - 1) / 3, (points_v - 1) / 3)
        };
        Some(Surface {
            kind,
            points_u,
            points_v,
            patches_u,
            patches_v,
            tess_u: (division & 0x7F).max(1),
            tess_v: ((division >> 8) & 0x7F).max(1),
        })
    }

    /// The control points a curve command reads: the GE moves its vertex
    /// (or index) address past them afterwards, like after a PRIM
    /// (PPSSPP's Execute_Bezier / Execute_Spline, AdvanceVerts).
    pub fn point_count(data: u32) -> u32 {
        (data & 0xFF) * ((data >> 8) & 0xFF)
    }

    /// The estimated cost of tessellating the surface (`BUDGET`): the
    /// vertices its tiles evaluate (rows at tile borders twice), 2 units
    /// each for Bezier, 7 for a spline (its parameter takes divisions per
    /// vertex). Vita, 2026-11-28: Kenka Bancho's yard barrier, Bezier,
    /// 1,170 vertices +4.3 ms (3.7 us each); the beam ribbon's splines,
    /// 2,205 vertices ~27 ms (~12.3 us each).
    pub fn cost(&self) -> u32 {
        let vertices: u32 = tiles(self).map(|tile| tile.vertex_count() as u32).sum();
        vertices.saturating_mul(match self.kind {
            Kind::Bezier => 2,
            Kind::Spline { .. } => 7,
        })
    }

    /// Vertex grids: a Bezier surface has one per patch (each patch its own
    /// vertices, PPSSPP's BezierSurface), a spline one for all of it.
    fn grids(&self) -> (u32, u32) {
        match self.kind {
            Kind::Bezier => (self.patches_u, self.patches_v),
            Kind::Spline { .. } => (1, 1),
        }
    }

    /// Quads along u and v of one grid.
    fn quads(&self) -> (u32, u32) {
        match self.kind {
            Kind::Bezier => (self.tess_u, self.tess_v),
            Kind::Spline { .. } => (self.patches_u * self.tess_u, self.patches_v * self.tess_v),
        }
    }

    /// The parameter of vertex `index` along u (`v`: along v) of grid
    /// `grid` (a Bezier patch's number along that axis).
    fn param(&self, along_v: bool, grid: u32, index: u32) -> Param {
        let (tess, patches) = if along_v { (self.tess_v, self.patches_v) } else { (self.tess_u, self.patches_u) };
        match self.kind {
            Kind::Bezier => {
                let k = param256(index, tess);
                Param { first: 3 * grid, alpha: [k; 6], generated: grid as f32 + k as f32 * (1.0 / 256.0) }
            }
            Kind::Spline { type_u, type_v } => spline_param(index, tess, patches, if along_v { type_v } else { type_u }),
        }
    }
}

/// Where a vertex lies along one axis: the first of the 4 control points
/// it is made of, the 6 lerp factors of the de Casteljau / de Boor (all k
/// for Bezier) and the texture coordinate the GE generates there.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Param {
    first: u32,
    alpha: [i32; 6],
    generated: f32,
}

/// What the tessellation takes from the control points (PPSSPP's
/// SubdivisionSurface::Tessellate parameters).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sampled {
    /// Normals: with vertex normals, lighting or environment mapping
    /// (shade mapping uses the normal even with lighting off, exp143).
    pub normals: bool,
    /// The vertices have colours (else the material's colour is used).
    pub colors: bool,
    /// The vertices have texture coordinates (else they are generated).
    pub texcoords: bool,
    /// PATCH_FACING bit 0: the normals point the other way.
    pub facing: bool,
}

impl Sampled {
    fn bits(self) -> u32 {
        self.normals as u32 | (self.colors as u32) << 1 | (self.texcoords as u32) << 2 | (self.facing as u32) << 3
    }

    fn of_bits(bits: u32) -> Sampled {
        Sampled { normals: bits & 1 != 0, colors: bits & 2 != 0, texcoords: bits & 4 != 0, facing: bits & 8 != 0 }
    }
}

/// `CurveRaw::memo_call`'s flag: the tiles are in the room already.
pub(crate) const WRITTEN: u32 = 1;

/// Curves the capture thread tessellates (`SPLIT`) go raw, as the recorder
/// thread's jobs do (`RAW_TILES`), written into their room on that thread
/// (debug `curvewalkraw`, default 1): 0 transformed and lit on the CPU by the
/// recorder thread, tile by tile, as before 2026-12-06; 1 raw with a recorder
/// thread of its own (the Vita); 2 raw always (the replay's
/// `--walk-raw-curves`). Kenka Bancho's word mini-game: its six arcs change
/// every frame (`MEMO` can't copy them); the three the walk tessellated cost
/// the recorder thread, the frame's limit, their CPU transform and
/// lighting (~1,600 instructions a vertex on the replay).
pub static WALK_RAW: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(1);

/// Whether a curve the capture thread tessellates goes raw (`WALK_RAW`).
pub fn walk_raw(consumer_thread: bool) -> bool {
    use core::sync::atomic::Ordering::Relaxed;
    RAW_TILES.load(Relaxed)
        && match WALK_RAW.load(Relaxed) {
            0 => false,
            1 => consumer_thread,
            _ => true,
        }
}

/// Which thread tessellates a curve (debug `curvesplit`): 0 the capture
/// thread (the walk), as before 2026-11-30; 1 the recorder thread when it has
/// nearly caught up with the queue (at most `SPLIT_WAITING` jobs waiting),
/// else the walk: the two share the work of a frame with many curves (Kenka
/// Bancho's Menchi Beam: walk ~29 ms, recorder ~20 ms with all on the walk;
/// all on the recorder makes it the limit, ~39 ms busy); 2 always the
/// recorder thread.
pub static SPLIT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(1);
/// `SPLIT` 1: how many queued jobs the recorder may still have to do for a
/// curve to go to it (debug `curvesplit 1 <jobs>`). Vita, the Menchi Beam
/// frame, with the jobs' tiles drawn raw (`RAW_TILES`, 2026-11-30): every
/// threshold holds the game's 30 fps; 4 jobs walk 21.3 ms, recorder 20.6,
/// frames up to 37.9 / 42.5 ms; 8: walk 15.1, recorder 21.8, frames up to
/// 33.6; 16 (all to the recorder): walk 9.2, recorder 23.6, up to 33.6. The
/// word mini-game (budget 18,000): longest frames 37.6 / 40.3 ms (8), 41.1 /
/// 40.4 (16), 45.0 / 43.2 (4). 8 keeps a busy recorder from taking more.
/// (Before raw tiles: 4 was best, 37.7 ms a beam frame.)
pub static SPLIT_WAITING: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(8);

/// Whether the next curve goes to the recorder thread (`SPLIT`), with
/// `waiting` jobs queued for it; never without a recorder thread of its own
/// (`consumer_thread`: the replay records the queue on its one thread).
pub fn to_recorder(waiting: u32, consumer_thread: bool) -> bool {
    use core::sync::atomic::Ordering::Relaxed;
    match SPLIT.load(Relaxed) {
        0 => false,
        1 => consumer_thread && waiting <= SPLIT_WAITING.load(Relaxed),
        _ => true,
    }
}

/// Curve jobs' tiles drawn raw (on by default; debug `curverawtiles 0`,
/// replay `--no-raw-curve-tiles` turn it off): the capture thread reserves
/// their room in the raw arena and their table entries
/// (`FrameBuilder::curve_room`), the recorder thread writes the tiles there
/// and the GPU transforms and lights them, as a PRIM's raw vertices; off:
/// transformed and lit on the CPU (as the curves the walk tessellates). The
/// two differ by one level in a few pixels (float transform and lighting on
/// the GPU), neither closer to the PSP; raw takes the per-vertex work off the
/// recorder thread.
pub static RAW_TILES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Where a curve job's tiles go raw (`RAW_TILES`): `bytes` of the raw arena
/// at `offset` (inside the window at `window`, from `base`, the arena's
/// first byte) and the draws' table entries. Travels with the job as its
/// second call (`to_call`).
#[derive(Clone, Copy, Debug)]
pub struct CurveRaw {
    pub base: *mut u8,
    pub offset: u32,
    pub window: u32,
    pub transform: u32,
    pub colors: u32,
    pub bones: u32,
    /// The room's id (`CurveMemo::room_id`; 0: none) and the earlier room
    /// whose tiles the job copies (`MEMO`). Travel as the job's third call
    /// (`memo_call`).
    pub room: u32,
    pub source: Option<MemoSource>,
    /// The capture thread wrote the tiles into the room itself (`WALK_RAW`).
    pub written: bool,
    /// The room's arena position (`RawArena::last_position`), for the
    /// capture thread's memo only.
    pub position: u64,
}

impl CurveRaw {
    /// The job's second call: the room's offset and window, the transform
    /// and colour entries; the bones' entry in the colours' high half
    /// (curves have no weights: 0). The base goes to the recorder through the
    /// stream (`DrawStream::set_curve_arena`). `None` if an entry doesn't fit.
    pub(crate) fn to_call(&self) -> Option<crate::recorder::PrimCall> {
        (self.colors < 0x1_0000 && self.bones < 0x1_0000).then_some(crate::recorder::PrimCall {
            primitive_type: self.transform,
            count: self.colors | self.bones << 16,
            vertex_address: self.offset,
            index_address: self.window,
        })
    }

    /// The job's third call: the room's id, the source room's id and byte
    /// offset (id 0: evaluate the tiles), `WRITTEN` if they are written.
    pub(crate) fn memo_call(&self) -> crate::recorder::PrimCall {
        let source = self.source.unwrap_or(MemoSource { offset: 0, room: 0 });
        crate::recorder::PrimCall { primitive_type: self.room, count: source.room, vertex_address: source.offset, index_address: if self.written { WRITTEN } else { 0 } }
    }

    pub(crate) fn from_calls(call: crate::recorder::PrimCall, memo: Option<crate::recorder::PrimCall>, base: *mut u8) -> CurveRaw {
        let memo = memo.unwrap_or(crate::recorder::PrimCall { primitive_type: 0, count: 0, vertex_address: 0, index_address: 0 });
        CurveRaw {
            base,
            offset: call.vertex_address,
            window: call.index_address,
            transform: call.primitive_type,
            colors: call.count & 0xFFFF,
            bones: call.count >> 16,
            room: memo.primitive_type,
            source: (memo.count != 0).then_some(MemoSource { offset: memo.vertex_address, room: memo.count }),
            written: memo.index_address & WRITTEN != 0,
            position: 0,
        }
    }
}

/// A curve job's tiles copied from an earlier job's room when its curve is
/// the same (debug `curvememo`, replay `--no-curve-memo`; default on); off:
/// every curve evaluated anew, as before 2026-12-06. Kenka Bancho's word
/// mini-game draws its 7 x 5 swirl spline (3,900 of the frame's 9,500
/// curve vertices) and the yard barrier's Beziers (each one three times a
/// frame) from control points that stay the same frame after frame: the
/// tessellation is a function of the control points, the command, its
/// PATCH_DIVISION and the vertex format alone (`evaluate`; the transform,
/// lighting and colours are the draws' table entries, made anew), so equal
/// inputs give equal bytes, and copying them gives the same picture.
pub static MEMO: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// The most control points of a curve the memo remembers (the word game's
/// swirl 35, the barrier 16 and 32, the MOVES glow 16).
pub const MEMO_POINTS: usize = 48;
/// Curves the memo remembers (the word game's frame: 13 curves at 8
/// addresses, 3 of them unchanged).
const MEMO_ENTRIES: usize = 8;

/// What the capture thread remembers of a curve it queued with a raw room
/// (`CurveMemo`).
#[derive(Clone, Copy)]
struct MemoEntry {
    /// Control points' address, index address, the job's three words
    /// (`CurveJob`): equal keys and equal points give equal tiles.
    key: [u32; 5],
    points: [ControlPoint; MEMO_POINTS],
    /// The room the recorder thread wrote the curve's tiles to: its arena
    /// position (`RawArena::last_position`), byte offset, length and id
    /// (`CurveRoomId`; 0: no room).
    position: u64,
    offset: u32,
    bytes: u32,
    room: u32,
    /// When it was last looked at (`CurveMemo::clock`), to give the oldest up.
    used: u32,
}

impl MemoEntry {
    const EMPTY: MemoEntry =
        MemoEntry { key: [0; 5], points: [ControlPoint::ZERO; MEMO_POINTS], position: 0, offset: 0, bytes: 0, room: 0, used: 0 };
}

/// An earlier room holding a curve's tiles (`CurveMemo::find`): the job
/// copies them (`recorder::record_curve_job`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoSource {
    pub offset: u32,
    pub room: u32,
}

/// What `CurveMemo::find` says about a curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoFind {
    /// Not remembered, or its control points changed: the usual way.
    New,
    /// The same as last time, but no earlier room to copy from: tessellate
    /// it in a job with a room (`recorder::record_curve`), so the next one
    /// can copy.
    Same,
    /// The same, its tiles still in an earlier room.
    Copy(MemoSource),
}

/// The capture thread's memo of the curves it queued with raw rooms
/// (`MEMO`): the next curve with the same key and control points takes its
/// tiles from the earlier room while the arena still holds it
/// (`RawArena::holds`, checked on this thread, which owns the arena; the
/// protection moves only at the frame's end, after the recorder thread did
/// every job of the frame, `DrawStream::finish`). The recorder copies only
/// from a room it finished writing (`CurveScratch::finished`).
pub struct CurveMemo {
    entries: [MemoEntry; MEMO_ENTRIES],
    clock: u32,
    /// The last room id given out (never 0).
    next_room: u32,
}

impl CurveMemo {
    pub const fn new() -> Self {
        CurveMemo { entries: [MemoEntry::EMPTY; MEMO_ENTRIES], clock: 0, next_room: 0 }
    }

    fn key(job: &CurveJob, vertex_address: u32, index_address: u32) -> [u32; 5] {
        [vertex_address, index_address, job.word, job.division, job.points_format]
    }

    /// Whether `a` and `b` are the same control points, bit for bit (a
    /// float compare would take -0.0 for 0.0).
    fn same_points(a: &[ControlPoint], b: &[ControlPoint]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b).all(|(a, b)| {
                a.color == b.color
                    && a.position.map(f32::to_bits) == b.position.map(f32::to_bits)
                    && a.texcoord.map(f32::to_bits) == b.texcoord.map(f32::to_bits)
            })
    }

    /// Looks the curve up (`points`: its control points as read) and
    /// remembers them; `holds` says whether the arena still holds the
    /// room at a position with that many bytes.
    pub fn find(
        &mut self,
        job: &CurveJob,
        (vertex_address, index_address): (u32, u32),
        points: &[ControlPoint],
        holds: impl Fn(u64, u32) -> bool,
    ) -> MemoFind {
        if points.len() > MEMO_POINTS {
            return MemoFind::New;
        }
        self.clock = self.clock.wrapping_add(1);
        let key = Self::key(job, vertex_address, index_address);
        let count = points.len();
        let found = self.entries.iter().position(|entry| entry.used != 0 && entry.key == key);
        let index = match found {
            Some(index) => index,
            None => {
                // The one looked at longest ago.
                let age = |entry: &MemoEntry| if entry.used == 0 { u32::MAX } else { self.clock.wrapping_sub(entry.used) };
                let index = (0..MEMO_ENTRIES).max_by_key(|&i| age(&self.entries[i])).unwrap_or(0);
                let entry = &mut self.entries[index];
                *entry = MemoEntry { key, used: self.clock, ..MemoEntry::EMPTY };
                entry.points[..count].copy_from_slice(points);
                return MemoFind::New;
            }
        };
        let entry = &mut self.entries[index];
        entry.used = self.clock;
        if !Self::same_points(&entry.points[..count], points) {
            entry.points[..count].copy_from_slice(points);
            entry.room = 0;
            return MemoFind::New;
        }
        if entry.room != 0 && holds(entry.position, entry.bytes) {
            return MemoFind::Copy(MemoSource { offset: entry.offset, room: entry.room });
        }
        entry.room = 0;
        MemoFind::Same
    }

    /// A new room id (`CurveRaw::room`).
    pub fn room_id(&mut self) -> u32 {
        self.next_room = self.next_room.wrapping_add(1).max(1);
        self.next_room
    }

    /// The curve `find` just looked up got room `room` (`bytes` at arena
    /// `position`, byte offset `offset`): the next one copies from there.
    pub fn note_room(&mut self, job: &CurveJob, (vertex_address, index_address): (u32, u32), room: &CurveRaw, bytes: u32) {
        let key = Self::key(job, vertex_address, index_address);
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.used != 0 && entry.key == key) {
            (entry.position, entry.offset, entry.bytes, entry.room) = (room.position, room.offset, bytes, room.room);
        }
    }
}

impl Default for CurveMemo {
    fn default() -> Self {
        CurveMemo::new()
    }
}

/// The bytes of a curve's tiles in `curve_format(sampled)` (`tiles`: rows at
/// tile borders twice).
pub fn tile_bytes(surface: &Surface, sampled: Sampled) -> u32 {
    let vertices: u32 = tiles(surface).map(|tile| tile.vertex_count() as u32).sum();
    vertices.saturating_mul(4 * vertex_words(sampled) as u32)
}

/// A curve as the capture thread queues it for the recorder thread, which
/// reads its control points and tessellates it (`recorder::record_curve_job`):
/// the command (BEZIER or SPLINE, its data), PATCH_DIVISION, what the
/// tessellation takes from the control points, and their vertex format.
/// Three words: it is part of every job in the queue (`JobKind::Curve`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CurveJob {
    /// The command's data (20 bits), bit 20: SPLINE, bits 21-24: `Sampled`.
    word: u32,
    division: u32,
    points_format: u32,
}

impl CurveJob {
    pub fn new(spline: bool, data: u32, division: u32, sampled: Sampled, points_format: VertexFormat) -> CurveJob {
        CurveJob { word: (data & 0xF_FFFF) | (spline as u32) << 20 | sampled.bits() << 21, division, points_format: points_format.0 }
    }

    /// The grid (`Surface::of`; the capture thread checked it draws).
    pub fn surface(&self) -> Option<Surface> {
        Surface::of(self.word & (1 << 20) != 0, self.word & 0xF_FFFF, self.division)
    }

    pub fn sampled(&self) -> Sampled {
        Sampled::of_bits(self.word >> 21)
    }

    /// The control points it reads (`Surface::point_count`).
    pub fn point_count(&self) -> u32 {
        Surface::point_count(self.word & 0xF_FFFF)
    }

    /// The control points' VERTEX_TYPE.
    pub fn points_format(&self) -> VertexFormat {
        VertexFormat(self.points_format)
    }
}

/// The vertex format a tile is recorded in: float texture coordinates
/// (sampled or generated), 8888 colours if the control points have them,
/// float normals if made, float positions, 16-bit indices. No weights and
/// no morphing (`recorder::record_curve` leaves skinned curves out).
pub fn curve_format(sampled: Sampled) -> VertexFormat {
    let color = if sampled.colors { 7 << 2 } else { 0 };
    let normal = if sampled.normals { 3 << 5 } else { 0 };
    VertexFormat(3 | color | normal | (3 << 7) | (2 << 11))
}

/// Words per vertex of `curve_format(sampled)`.
pub fn vertex_words(sampled: Sampled) -> usize {
    2 + sampled.colors as usize + 3 * sampled.normals as usize + 3
}

/// One rectangle of a grid's quads: recorded as one draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    /// The grid (a Bezier patch; 0, 0 for a spline).
    pub grid_u: u32,
    pub grid_v: u32,
    /// Its quads: columns `u0..u1`, rows `v0..v1` (vertices to `u1`, `v1`).
    pub u0: u32,
    pub u1: u32,
    pub v0: u32,
    pub v1: u32,
}

impl Tile {
    pub fn vertex_count(&self) -> usize {
        ((self.u1 - self.u0 + 1) * (self.v1 - self.v0 + 1)) as usize
    }

    pub fn index_count(&self) -> usize {
        (6 * (self.u1 - self.u0) * (self.v1 - self.v0)) as usize
    }
}

/// The tiles of `surface` in the GE's order (PPSSPP's BuildIndex: Bezier
/// patch by patch, u outer, v inner; in a grid row by row), each at most
/// `TILE_VERTICES` vertices: a grid whose rows fit is cut into bands of
/// whole rows, so its triangles keep the GE's order.
pub fn tiles(surface: &Surface) -> impl Iterator<Item = Tile> {
    let surface = *surface;
    let (grids_u, grids_v) = surface.grids();
    let (quads_u, quads_v) = surface.quads();
    // Quads per tile along u: the whole row if two rows of vertices fit; a
    // spline tile spans at most MAX_COLUMNS - 3 segments' control columns.
    let mut step_u = quads_u.min(TILE_VERTICES as u32 / 2 - 1);
    if let Kind::Spline { .. } = surface.kind {
        step_u = step_u.min((MAX_COLUMNS as u32 - 4) * surface.tess_u);
    }
    let step_v = (TILE_VERTICES as u32 / (step_u + 1) - 1).min(quads_v).max(1);
    (0..grids_u).flat_map(move |grid_u| {
        (0..grids_v).flat_map(move |grid_v| {
            (0..quads_v.div_ceil(step_v)).flat_map(move |band| {
                let v0 = band * step_v;
                let v1 = (v0 + step_v).min(quads_v);
                (0..quads_u.div_ceil(step_u)).map(move |piece| {
                    let u0 = piece * step_u;
                    let u1 = (u0 + step_u).min(quads_u);
                    Tile { grid_u, grid_v, u0, u1, v0, v1 }
                })
            })
        })
    })
}

/// The GE's parameter for step `i` of `n`: k/256, rounded toward the
/// middle (PPSSPP's BezierParam256).
pub fn param256(i: u32, n: u32) -> i32 {
    let (i, n) = (i as i32, n as i32);
    if 2 * i <= n {
        256 * i / n
    } else {
        256 - 256 * (n - i) / n
    }
}

/// 2^e as a double (e from -1022 to 1023).
fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// The GE's lerp of a curve (PPSSPP's GEBezierLerp): both operands in
/// 16-bit fixed point at the larger one's exponent, truncated toward zero,
/// then a + floor((b - a) k / 256). At k = 0 or 256 an operand passes
/// unchanged.
pub fn lerp(a: f32, b: f32, k: i32) -> f32 {
    f32::from_bits(lerp_bits(a.to_bits(), b.to_bits(), k))
}

/// `lerp` on the floats' bits, in integers only. The result r x 2^(e - 142)
/// is exact as a float (|r| < 2^16 fits the 24-bit mantissa), so its bits
/// are put together directly; only a result below the normal range (or
/// past it) takes the double, whose rounding decides there.
#[inline]
pub fn lerp_bits(ba: u32, bb: u32, k: i32) -> u32 {
    if k == 0 {
        return ba;
    }
    if k == 256 {
        return bb;
    }
    let (ea, eb) = (((ba >> 23) & 0xFF) as i32, ((bb >> 23) & 0xFF) as i32);
    let e = ea.max(eb);
    if e == 0 {
        return 0;
    }
    let fixed = |bits: u32, exponent: i32| -> i32 {
        if exponent == 0 || e - exponent >= 16 {
            return 0;
        }
        let m = (((bits & 0x007F_FFFF) | 0x0080_0000) >> (e - exponent + 8)) as i32;
        if bits & 0x8000_0000 != 0 {
            -m
        } else {
            m
        }
    };
    let (fa, fb) = (fixed(ba, ea), fixed(bb, eb));
    let r = fa + (((fb - fa) * k) >> 8);
    if r == 0 {
        return 0;
    }
    let magnitude = r.unsigned_abs();
    let msb = 31 - magnitude.leading_zeros() as i32;
    let biased = msb + e - 15;
    if biased <= 0 || biased >= 255 {
        return lerp_result_outside_normal(r, e);
    }
    (r as u32 & 0x8000_0000) | (biased as u32) << 23 | ((magnitude << (23 - msb)) & 0x007F_FFFF)
}

#[cold]
#[inline(never)]
fn lerp_result_outside_normal(r: i32, e: i32) -> u32 {
    // r x 2^(e - 127 - 15): exact in a double, one rounding to float.
    ((r as f64 * pow2(e - 142)) as f32).to_bits()
}

/// The cubic at `alpha` (de Casteljau for Bezier: all six k; de Boor for a
/// spline): the value and the last two points (the tangent's ends).
fn eval(p: [u32; 4], alpha: &[i32; 6]) -> (u32, u32, u32) {
    let l0 = lerp_bits(p[0], p[1], alpha[0]);
    let l1 = lerp_bits(p[1], p[2], alpha[1]);
    let l2 = lerp_bits(p[2], p[3], alpha[2]);
    let m0 = lerp_bits(l0, l1, alpha[3]);
    let m1 = lerp_bits(l1, l2, alpha[4]);
    (lerp_bits(m0, m1, alpha[5]), m0, m1)
}

/// `eval` of a colour channel in 15 bits: integer lerps.
fn eval_color(p: [i32; 4], alpha: &[i32; 6]) -> i32 {
    let lerp = |a: i32, b: i32, k: i32| a + (((b - a) * k) >> 8);
    let l0 = lerp(p[0], p[1], alpha[0]);
    let l1 = lerp(p[1], p[2], alpha[1]);
    let l2 = lerp(p[2], p[3], alpha[2]);
    lerp(lerp(l0, l1, alpha[3]), lerp(l1, l2, alpha[4]), alpha[5])
}

/// A spline's parameter at vertex `index` of an axis (PPSSPP's
/// GESplineParamAt): de Boor at k/256 in segment `seg`; each blending
/// factor (t - K[i]) / span from the nearer of its two knots, in 1/256. A
/// segment's last point is the next one's first (k = 0). An open end
/// repeats its knot four times.
fn spline_param(index: u32, tess: u32, patches: u32, kind: u32) -> Param {
    let mut seg = (index / tess) as i32;
    let mut k = param256(index % tess, tess);
    let patches = patches as i32;
    if seg == patches {
        seg = patches - 1;
        k = 256;
    }
    let knot = |i: i32| -> i32 {
        if i < 3 && kind & 1 != 0 {
            0
        } else if i > patches + 3 && kind & 2 != 0 {
            patches
        } else {
            i - 3
        }
    };
    let l = seg + 3;
    let knots = [l - 2, l - 1, l, l - 1, l, l];
    let levels = [1, 1, 1, 2, 2, 3];
    let mut alpha = [0; 6];
    for n in 0..6 {
        let i = knots[n];
        let span = knot(i + 4 - levels[n]) - knot(i);
        let dl = 256 * (seg - knot(i)) + k;
        let dr = 256 * span - dl;
        alpha[n] = if span == 0 {
            0
        } else if dl <= dr {
            dl / span
        } else {
            256 - dr / span
        };
    }
    Param { first: seg as u32, alpha, generated: seg as f32 + k as f32 * (1.0 / 256.0) }
}

/// One control column evaluated at a v (PPSSPP's GEBezierColumn), as the
/// floats' bits (`lerp_bits`) in the order a row's u evaluation takes them
/// four at a time (`eval4`): position x, y, z and texture u; texture v and
/// the de Casteljau's last two points `ab`, `bc` (the normal's v tangent).
#[derive(Clone, Copy, Default)]
struct Column {
    lanes: [u32; 12],
    /// 15 bits per channel.
    color: [i32; 4],
}

/// `Column::lanes`: where each value is.
const POSITION: usize = 0;
const TEXCOORD_U: usize = 3;
const TEXCOORD_V: usize = 4;
const AB: usize = 5;
const BC: usize = 8;

/// A vertex's evaluation along u (from four columns at a u): what
/// `evaluate` writes out or makes the normal of, as floats' bits.
#[derive(Clone, Copy, Default)]
struct AlongU {
    position: [u32; 3],
    texcoord: [u32; 2],
    /// The u de Casteljau's last two points of the position (tangent u).
    ab_u: [u32; 3],
    bc_u: [u32; 3],
    /// The columns' `ab` and `bc` evaluated along u (tangent v).
    along_ab: [u32; 3],
    along_bc: [u32; 3],
}

/// Evaluates `tile` of `surface` from `points` (row by row, `points_u` per
/// row): its vertices into `vertices` in `curve_format(sampled)`
/// (`vertex_words` words each, row by row, u fastest) and its triangles
/// into `indices` (two per quad, PPSSPP's CopyQuadIndex: top left, bottom
/// left, top right; top right, bottom left, bottom right). Returns the
/// numbers of vertices and indices written.
///
/// On the Vita the evaluations along u run four lanes at a time in NEON
/// (`neon::along_u`, the same integer steps as `lerp_bits`; debug
/// `curveneon`); a tile where a lane needs the double (a result outside
/// the normal floats) is evaluated again without.
pub fn evaluate(
    surface: &Surface,
    points: &[ControlPoint],
    sampled: Sampled,
    tile: &Tile,
    vertices: &mut [u32],
    indices: &mut [u16],
) -> (usize, usize) {
    evaluate_after(surface, points, sampled, tile, None, vertices, indices)
}

/// `evaluate` of the tile after `previous`, whose output `vertices` still
/// holds: when `previous` is the band of the same columns just above
/// (`carries_row`), its last row is this tile's first (`CARRY_ROWS`) and is
/// moved, not evaluated again.
pub fn evaluate_after(
    surface: &Surface,
    points: &[ControlPoint],
    sampled: Sampled,
    tile: &Tile,
    previous: Option<&Tile>,
    vertices: &mut [u32],
    indices: &mut [u16],
) -> (usize, usize) {
    let carried = previous.is_some_and(|previous| carries_row(previous, tile));
    if let (Some(previous), true) = (previous, carried) {
        // Row v0 is `previous`'s last row, the same values (`evaluate_with`
        // makes a row from its v and the tile's columns alone): moved to
        // the front, where a retry without NEON finds it as well.
        let row = (tile.u1 - tile.u0 + 1) as usize * vertex_words(sampled);
        let last = (previous.v1 - previous.v0) as usize * row;
        vertices.copy_within(last..last + row, 0);
    }
    #[cfg(target_arch = "arm")]
    if NEON_EVAL.load(core::sync::atomic::Ordering::Relaxed) {
        if let Some(counts) = evaluate_with::<true>(surface, points, sampled, tile, carried, vertices, indices) {
            return counts;
        }
    }
    evaluate_with::<false>(surface, points, sampled, tile, carried, vertices, indices).unwrap_or((0, 0))
}

/// A tile's first row is its band's border with the band above, evaluated
/// before for the tile above (`tiles`: a grid's bands one after another,
/// rows at their borders twice). Kept instead of evaluated again (debug
/// `curvecarry`, replay `--no-curve-carry`; default on): Kenka Bancho's word
/// game arcs, 6 x 9 splines of 49 x 13 vertices in three bands, evaluate
/// 637 vertices instead of 735.
pub static CARRY_ROWS: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Whether `tile` starts where `previous` ends, over the same columns of the
/// same grid (`evaluate_after`).
pub fn carries_row(previous: &Tile, tile: &Tile) -> bool {
    CARRY_ROWS.load(core::sync::atomic::Ordering::Relaxed)
        && (previous.grid_u, previous.grid_v, previous.u0, previous.u1) == (tile.grid_u, tile.grid_v, tile.u0, tile.u1)
        && previous.v1 == tile.v0
}

/// The evaluations along u in NEON (debug `curveneon`, default on; only on
/// the Vita's ARM): the same bits as without (replay `--no-curve-neon`).
pub static NEON_EVAL: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// `evaluate` with the evaluations along u in NEON (`NEON`) or not; `None`
/// if a NEON lane needed the double.
fn evaluate_with<const NEON: bool>(
    surface: &Surface,
    points: &[ControlPoint],
    sampled: Sampled,
    tile: &Tile,
    carried: bool,
    vertices: &mut [u32],
    indices: &mut [u16],
) -> Option<(usize, usize)> {
    let words = vertex_words(sampled);
    let width = (tile.u1 - tile.u0 + 1) as usize;
    // A carried first row is in place already (`evaluate_after`).
    let mut written = if carried { width } else { 0 };
    // The control columns a vertex row of the tile uses.
    let first_u = surface.param(false, tile.grid_u, tile.u0).first;
    let last_u = surface.param(false, tile.grid_u, tile.u1).first + 3;
    let column_count = ((last_u - first_u + 1) as usize).min(MAX_COLUMNS);
    let mut columns = [Column::default(); MAX_COLUMNS];
    // The u parameters, the same in every row: worked out once per tile
    // (a spline's take divisions). A tile is at most TILE_VERTICES / 2 wide.
    let mut params_u = [Param { first: 0, alpha: [0; 6], generated: 0.0 }; TILE_VERTICES / 2];
    for (param, iu) in params_u.iter_mut().zip(tile.u0..=tile.u1) {
        *param = surface.param(false, tile.grid_u, iu);
    }
    let mut neon_lanes = neon::Lanes::new();
    for iv in tile.v0 + carried as u32..=tile.v1 {
        let pv = surface.param(true, tile.grid_v, iv);
        for (c, column) in columns[..column_count].iter_mut().enumerate() {
            let point = |r: u32| &points[((pv.first + r) * surface.points_u + first_u + c as u32) as usize];
            let rows = [point(0), point(1), point(2), point(3)];
            for j in 0..3 {
                let (value, ab, bc) = eval(rows.map(|p| p.position[j].to_bits()), &pv.alpha);
                column.lanes[POSITION + j] = value;
                column.lanes[AB + j] = ab;
                column.lanes[BC + j] = bc;
            }
            if sampled.texcoords {
                for j in 0..2 {
                    column.lanes[TEXCOORD_U + j] = eval(rows.map(|p| p.texcoord[j].to_bits()), &pv.alpha).0;
                }
            }
            if sampled.colors {
                for j in 0..4 {
                    column.color[j] = eval_color(rows.map(|p| ((p.color[j] as i32) << 7) | 0x7F), &pv.alpha);
                }
            }
        }
        for pu in &params_u[..width] {
            let base = (pu.first - first_u) as usize;
            let cols = &columns[base..base + 4];
            let wanted = (sampled.texcoords || sampled.normals, sampled.normals);
            let along = if NEON { neon_lanes.along_u(cols, &pu.alpha, wanted) } else { along_u(cols, &pu.alpha, wanted) };
            let mut tangent_u = [0.0f32; 3];
            let mut tangent_v = [0.0f32; 3];
            if sampled.normals {
                for j in 0..3 {
                    tangent_u[j] = crate::ge_math::add(f32::from_bits(along.bc_u[j]), -f32::from_bits(along.ab_u[j]));
                    tangent_v[j] = crate::ge_math::add(f32::from_bits(along.along_bc[j]), -f32::from_bits(along.along_ab[j]));
                }
            }
            let out = &mut vertices[written * words..(written + 1) * words];
            let mut at = 0;
            let texcoord = if sampled.texcoords { along.texcoord } else { [pu.generated.to_bits(), pv.generated.to_bits()] };
            out[0] = texcoord[0];
            out[1] = texcoord[1];
            at += 2;
            if sampled.colors {
                let mut color = 0u32;
                for j in 0..4 {
                    let channel = eval_color([cols[0].color[j], cols[1].color[j], cols[2].color[j], cols[3].color[j]], &pu.alpha) >> 7;
                    color |= (channel as u32 & 0xFF) << (8 * j);
                }
                out[at] = color;
                at += 1;
            }
            if sampled.normals {
                // Unnormalized (lighting normalizes it; exp142).
                for j in 0..3 {
                    let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
                    let n = crate::ge_math::product_sum(tangent_u[j1], tangent_v[j2], -tangent_u[j2], tangent_v[j1]);
                    out[at + j] = (if sampled.facing { -n } else { n }).to_bits();
                }
                at += 3;
            }
            out[at..at + 3].copy_from_slice(&along.position);
            written += 1;
        }
    }
    if NEON && neon_lanes.needed_double() {
        return None;
    }
    Some((written, tile_indices(tile, indices)))
}

/// A tile's triangles (`evaluate`'s indices, counted from the tile's first
/// vertex): two per quad, PPSSPP's CopyQuadIndex. Returns how many indices.
pub fn tile_indices(tile: &Tile, indices: &mut [u16]) -> usize {
    let width = (tile.u1 - tile.u0 + 1) as usize;
    let mut count = 0;
    for qv in 0..(tile.v1 - tile.v0) as usize {
        for qu in 0..(tile.u1 - tile.u0) as usize {
            let top = (qv * width + qu) as u16;
            let bottom = top + width as u16;
            indices[count..count + 6].copy_from_slice(&[top, bottom, top + 1, top + 1, bottom, bottom + 1]);
            count += 6;
        }
    }
    count
}

/// A vertex's evaluations along u from its four columns at `alpha`: the
/// position (and its last two de Casteljau points), and when `wanted` says
/// so the texture coordinates (`.0`) and the columns' `ab` / `bc` (`.1`,
/// normals).
fn along_u(cols: &[Column], alpha: &[i32; 6], wanted: (bool, bool)) -> AlongU {
    let lane = |n: usize| [cols[0].lanes[n], cols[1].lanes[n], cols[2].lanes[n], cols[3].lanes[n]];
    let mut along = AlongU::default();
    for j in 0..3 {
        let (value, ab, bc) = eval(lane(POSITION + j), alpha);
        along.position[j] = value;
        along.ab_u[j] = ab;
        along.bc_u[j] = bc;
    }
    if wanted.0 {
        along.texcoord = [eval(lane(TEXCOORD_U), alpha).0, eval(lane(TEXCOORD_V), alpha).0];
    }
    if wanted.1 {
        for j in 0..3 {
            along.along_ab[j] = eval(lane(AB + j), alpha).0;
            along.along_bc[j] = eval(lane(BC + j), alpha).0;
        }
    }
    along
}

/// `along_u` four lanes at a time: `lerp_bits` as NEON integer steps.
#[cfg(target_arch = "arm")]
mod neon {
    use super::{AlongU, Column, BC, POSITION, TEXCOORD_U};
    use core::arch::arm::*;

    /// The lanes that needed the double (`lerp_result_outside_normal`) so
    /// far, all of a tile's evaluations or'ed together.
    pub(super) struct Lanes(uint32x4_t);

    impl Lanes {
        pub(super) fn new() -> Lanes {
            Lanes(unsafe { vdupq_n_u32(0) })
        }

        /// Whether a lane needed the double: the tile is evaluated again
        /// without NEON (one move to a core register per tile).
        pub(super) fn needed_double(&self) -> bool {
            unsafe {
                let halves = vorr_u32(vget_low_u32(self.0), vget_high_u32(self.0));
                vget_lane_u32::<0>(vpmax_u32(halves, halves)) != 0
            }
        }

        /// `super::along_u`: vectors of four lanes in `Column::lanes`' order
        /// (x, y, z, texture u; texture v, ab; bc), the results stored
        /// through memory (one store per vector, no lane moves).
        #[inline(always)]
        pub(super) fn along_u(&mut self, cols: &[Column], alpha: &[i32; 6], wanted: (bool, bool)) -> AlongU {
            let mut out = [0u32; 20];
            unsafe {
                let vector = |at: usize| [0, 1, 2, 3].map(|c| vld1q_u32(cols[c].lanes.as_ptr().add(at)));
                let (value, ab, bc) = eval4(vector(POSITION), alpha, &mut self.0);
                vst1q_u32(out[0..4].as_mut_ptr(), value);
                vst1q_u32(out[4..8].as_mut_ptr(), ab);
                vst1q_u32(out[8..12].as_mut_ptr(), bc);
                if wanted.0 || wanted.1 {
                    // Texture v and the columns' ab.
                    vst1q_u32(out[12..16].as_mut_ptr(), eval4(vector(TEXCOORD_U + 1), alpha, &mut self.0).0);
                }
                if wanted.1 {
                    vst1q_u32(out[16..20].as_mut_ptr(), eval4(vector(BC), alpha, &mut self.0).0);
                }
            }
            AlongU {
                position: [out[0], out[1], out[2]],
                texcoord: [out[3], out[12]],
                ab_u: [out[4], out[5], out[6]],
                bc_u: [out[8], out[9], out[10]],
                along_ab: [out[13], out[14], out[15]],
                along_bc: [out[16], out[17], out[18]],
            }
        }
    }

    /// `super::eval` on four lanes.
    #[inline(always)]
    unsafe fn eval4(p: [uint32x4_t; 4], alpha: &[i32; 6], bad: &mut uint32x4_t) -> (uint32x4_t, uint32x4_t, uint32x4_t) {
        let l0 = lerp4(p[0], p[1], alpha[0], bad);
        let l1 = lerp4(p[1], p[2], alpha[1], bad);
        let l2 = lerp4(p[2], p[3], alpha[2], bad);
        let m0 = lerp4(l0, l1, alpha[3], bad);
        let m1 = lerp4(l1, l2, alpha[4], bad);
        (lerp4(m0, m1, alpha[5], bad), m0, m1)
    }

    /// `super::lerp_bits` on four lanes: both operands in 16-bit fixed point
    /// at the larger exponent, a + floor((b - a) k / 256), the result's bits
    /// put together. A lane whose result is outside the normal floats is
    /// marked in `bad` (its bits here are not the GE's).
    #[inline(always)]
    pub(super) unsafe fn lerp4(a: uint32x4_t, b: uint32x4_t, k: i32, bad: &mut uint32x4_t) -> uint32x4_t {
        if k == 0 {
            return a;
        }
        if k == 256 {
            return b;
        }
        let exponent_mask = vdupq_n_u32(0xFF);
        let ea = vandq_u32(vshrq_n_u32::<23>(a), exponent_mask);
        let eb = vandq_u32(vshrq_n_u32::<23>(b), exponent_mask);
        let e = vmaxq_u32(ea, eb);
        let (fa, fb) = (fixed4(a, ea, e), fixed4(b, eb, e));
        let r = vaddq_s32(fa, vshrq_n_s32::<8>(vmulq_n_s32(vsubq_s32(fb, fa), k)));
        let magnitude = vreinterpretq_u32_s32(vabsq_s32(r));
        let msb = vsubq_s32(vdupq_n_s32(31), vreinterpretq_s32_u32(vclzq_u32(magnitude)));
        let biased = vaddq_s32(msb, vsubq_s32(vreinterpretq_s32_u32(e), vdupq_n_s32(15)));
        let mantissa = vandq_u32(vshlq_u32(magnitude, vsubq_s32(vdupq_n_s32(23), msb)), vdupq_n_u32(0x007F_FFFF));
        let sign = vandq_u32(vreinterpretq_u32_s32(r), vdupq_n_u32(0x8000_0000));
        let bits = vorrq_u32(vorrq_u32(sign, vshlq_n_u32::<23>(vreinterpretq_u32_s32(biased))), mantissa);
        let nonzero = vtstq_u32(magnitude, magnitude);
        let outside = vorrq_u32(vcleq_s32(biased, vdupq_n_s32(0)), vcgeq_s32(biased, vdupq_n_s32(255)));
        *bad = vorrq_u32(*bad, vandq_u32(outside, nonzero));
        vandq_u32(bits, nonzero)
    }

    /// The mantissa of `x` (exponent field `ex`) in 16 bits at exponent `e`,
    /// truncated toward zero, signed; 0 for a zero exponent or 16 and more
    /// steps below `e` (`lerp_bits`' `fixed`).
    #[inline(always)]
    unsafe fn fixed4(x: uint32x4_t, ex: uint32x4_t, e: uint32x4_t) -> int32x4_t {
        let steps = vsubq_u32(e, ex);
        let shift = vreinterpretq_s32_u32(vaddq_u32(steps, vdupq_n_u32(8)));
        let mantissa = vorrq_u32(vandq_u32(x, vdupq_n_u32(0x007F_FFFF)), vdupq_n_u32(0x0080_0000));
        let m = vreinterpretq_s32_u32(vshlq_u32(mantissa, vnegq_s32(shift)));
        let negative = vcltq_s32(vreinterpretq_s32_u32(x), vdupq_n_s32(0));
        let m = vbslq_s32(negative, vnegq_s32(m), m);
        let valid = vandq_u32(vtstq_u32(ex, ex), vcltq_u32(steps, vdupq_n_u32(16)));
        vandq_s32(m, vreinterpretq_s32_u32(valid))
    }

    /// NEON against `lerp_bits` (tests on an ARM machine).
    #[cfg(test)]
    #[allow(dead_code)]
    pub(super) fn lerp4_lanes(a: [u32; 4], b: [u32; 4], k: i32) -> ([u32; 4], bool) {
        unsafe {
            let mut bad = vdupq_n_u32(0);
            let r = lerp4(vld1q_u32(a.as_ptr()), vld1q_u32(b.as_ptr()), k, &mut bad);
            let mut out = [0u32; 4];
            vst1q_u32(out.as_mut_ptr(), r);
            let mut flags = [0u32; 4];
            vst1q_u32(flags.as_mut_ptr(), bad);
            (out, flags.iter().any(|&f| f != 0))
        }
    }
}

/// Without NEON (the PC): the plain evaluation.
#[cfg(not(target_arch = "arm"))]
mod neon {
    use super::{AlongU, Column};

    pub(super) struct Lanes;

    impl Lanes {
        pub(super) fn new() -> Lanes {
            Lanes
        }

        pub(super) fn needed_double(&self) -> bool {
            false
        }

        pub(super) fn along_u(&mut self, cols: &[Column], alpha: &[i32; 6], wanted: (bool, bool)) -> AlongU {
            super::along_u(cols, alpha, wanted)
        }
    }
}

/// PSP memory with a tile's vertices at `VERTEX_BASE` and its indices at
/// `INDEX_BASE` (16-bit, two to a word, the first in the low half);
/// everything else (textures, palettes) read from `inner`.
pub struct CurveMemory<'a, M: PspMemory> {
    pub inner: &'a mut M,
    pub vertices: &'a [u32],
    pub indices: &'a [u32],
}

impl<M: PspMemory> CurveMemory<'_, M> {
    /// The tile's words at `address` (`None`: not the tile's address).
    fn own_words(&self, address: u32) -> Option<&[u32]> {
        let (base, words) = if (VERTEX_BASE..INDEX_BASE).contains(&address) {
            (VERTEX_BASE, self.vertices)
        } else if Self::is_own(address) {
            (INDEX_BASE, self.indices)
        } else {
            return None;
        };
        Some(words.get(((address - base) / 4) as usize..).unwrap_or(&[]))
    }

    /// The word at `address` if it is one of the tile's (`Some(None)`: past
    /// its end).
    fn own(&self, address: u32) -> Option<Option<u32>> {
        self.own_words(address).map(|words| words.first().copied())
    }

    fn is_own(address: u32) -> bool {
        (VERTEX_BASE..INDEX_BASE + 0x0080_0000).contains(&address)
    }
}

impl<M: PspMemory> PspMemory for CurveMemory<'_, M> {
    fn read_u32(&mut self, address: u32) -> Option<u32> {
        match self.own(address) {
            Some(word) => word,
            None => self.inner.read_u32(address),
        }
    }

    fn read_words(&mut self, address: u32, out: &mut [u32]) -> Option<()> {
        if !Self::is_own(address) {
            return self.inner.read_words(address, out);
        }
        for (index, word) in out.iter_mut().enumerate() {
            *word = self.own(address.wrapping_add(4 * index as u32)).flatten()?;
        }
        Some(())
    }

    fn borrow_words(&mut self, address: u32, count: usize) -> Option<&[u32]> {
        if Self::is_own(address) {
            return self.own_words(address)?.get(..count);
        }
        self.inner.borrow_words(address, count)
    }

    fn copied_hash(&mut self, address: u32, count: usize) -> Option<u64> {
        if Self::is_own(address) {
            return None;
        }
        self.inner.copied_hash(address, count)
    }

    fn defer(&mut self, address: u32, bytes: u32) -> bool {
        !Self::is_own(address) && self.inner.defer(address, bytes)
    }

    fn defer_exact(&mut self, address: u32, bytes: u32) -> bool {
        !Self::is_own(address) && self.inner.defer_exact(address, bytes)
    }

    fn defer_from(&mut self, address: u32, bytes: u32, exact: bool) -> Option<u32> {
        if Self::is_own(address) {
            return None;
        }
        self.inner.defer_from(address, bytes, exact)
    }

    fn redirect_source(&mut self, address: u32, bytes: u32, format: VertexFormat) -> Option<u32> {
        if Self::is_own(address) {
            return None;
        }
        self.inner.redirect_source(address, bytes, format)
    }

    fn zero_copy(&self, address: u32, bytes: u32) -> bool {
        !Self::is_own(address) && self.inner.zero_copy(address, bytes)
    }

    fn read_samples(&mut self, address: u32, positions: &[usize], out: &mut [u32]) -> Option<()> {
        if !Self::is_own(address) {
            return self.inner.read_samples(address, positions, out);
        }
        for (word, &position) in out.iter_mut().zip(positions) {
            *word = self.own(address.wrapping_add(4 * position as u32)).flatten()?;
        }
        Some(())
    }
}

/// A curve's working memory (`recorder::record_curve_job`), kept with the
/// draw stream for the recorder thread (too big for its stack). Zero bytes are a
/// valid value (`Capture::init_zeroed`).
pub struct CurveScratch {
    /// The raw arena's first byte (`CurveRaw::base`), as the recorder last
    /// took it from the stream.
    pub arena: *mut u8,
    pub points: [ControlPoint; MAX_POINTS],
    pub vertices: [u32; TILE_VERTICES * MAX_VERTEX_WORDS],
    /// 16-bit indices, two to a word (`indices_mut`).
    pub indices: [u32; TILE_INDICES / 2],
    /// The rooms (`CurveRaw::room`) whose tiles this thread wrote whole,
    /// newest at `finished_at - 1` (`MEMO`: only those are copied).
    pub finished: [u32; FINISHED_ROOMS],
    pub finished_at: usize,
}

/// Rooms `CurveScratch::finished` remembers: more than a frame's curves
/// that the memo can point at (`MEMO_ENTRIES`), over the frames whose rooms
/// the arena still holds.
pub const FINISHED_ROOMS: usize = 64;

impl CurveScratch {
    /// Room `room`'s tiles are all written.
    pub fn note_finished(&mut self, room: u32) {
        if room != 0 {
            self.finished[self.finished_at % FINISHED_ROOMS] = room;
            self.finished_at = self.finished_at.wrapping_add(1);
        }
    }

    /// Whether room `room`'s tiles were all written (and not long ago).
    pub fn is_finished(&self, room: u32) -> bool {
        room != 0 && self.finished.contains(&room)
    }
}

impl CurveScratch {
    pub const fn new() -> Self {
        CurveScratch {
            arena: core::ptr::null_mut(),
            points: [ControlPoint::ZERO; MAX_POINTS],
            vertices: [0; TILE_VERTICES * MAX_VERTEX_WORDS],
            indices: [0; TILE_INDICES / 2],
            finished: [0; FINISHED_ROOMS],
            finished_at: 0,
        }
    }

}

/// Index words as 16-bit indices (little-endian: the first of a word's two
/// in its low half, as the PSP reads them).
pub fn halves(words: &mut [u32]) -> &mut [u16] {
    // Safe: u32 words are two u16s each, suitably aligned.
    unsafe { core::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u16, 2 * words.len()) }
}

impl Default for CurveScratch {
    fn default() -> Self {
        CurveScratch::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(x: f32, y: f32, z: f32) -> ControlPoint {
        ControlPoint { position: [x, y, z], texcoord: [x, y], color: [255, 255, 255, 255] }
    }

    /// `CurveMemo`: the same key and the same control points (bit for bit)
    /// copy from the earlier room while the arena holds it; changed points,
    /// another division or address, an unheld room, or too many points don't.
    #[test]
    fn the_memo_copies_only_the_same_curve_from_a_held_room() {
        let sampled = Sampled { normals: true, colors: false, texcoords: true, facing: true };
        let job = CurveJob::new(true, 0x0507, 0x1410, sampled, VertexFormat(0x11F));
        let at = (0x08AC_82E4, 0);
        let points: Vec<ControlPoint> = (0..35).map(|i| point(i as f32, 0.5 * i as f32, 1.0)).collect();
        let room = |offset: u32, room: u32| CurveRaw {
            base: core::ptr::null_mut(), offset, window: 0, transform: 0, colors: 0, bones: 0, room, source: None, written: false, position: 1000 + offset as u64,
        };
        let held = |_: u64, _: u32| true;
        let mut memo = CurveMemo::new();
        assert_eq!(memo.find(&job, at, &points, held), MemoFind::New);
        // No room noted yet: the same points ask for one.
        assert_eq!(memo.find(&job, at, &points, held), MemoFind::Same);
        let id = memo.room_id();
        memo.note_room(&job, at, &room(64, id), 4096);
        assert_eq!(memo.find(&job, at, &points, held), MemoFind::Copy(MemoSource { offset: 64, room: id }));
        // Where the arena may have written the room again: none.
        assert_eq!(memo.find(&job, at, &points, |position, bytes| position == 1064 && bytes == 4096), MemoFind::Copy(MemoSource { offset: 64, room: id }));
        assert_eq!(memo.find(&job, at, &points, |_, _| false), MemoFind::Same);
        let next = memo.room_id();
        memo.note_room(&job, at, &room(128, next), 4096);
        // -0.0 is not 0.0 for the GE's lerp (its sign): changed points.
        let mut changed = points.clone();
        changed[3].position[2] = -0.0;
        let mut zero = points.clone();
        zero[3].position[2] = 0.0;
        assert_eq!(memo.find(&job, at, &zero, held), MemoFind::New);
        assert_eq!(memo.find(&job, at, &changed, held), MemoFind::New);
        assert_eq!(memo.find(&job, at, &changed, held), MemoFind::Same, "remembered as changed, no room");
        // Another division or address is another curve.
        let finer = CurveJob::new(true, 0x0507, 0x1411, sampled, VertexFormat(0x11F));
        assert_eq!(memo.find(&finer, at, &changed, held), MemoFind::New);
        assert_eq!(memo.find(&job, (0x08AC_8000, 0), &changed, held), MemoFind::New);
        // More points than it keeps: never.
        let many: Vec<ControlPoint> = (0..54).map(|i| point(i as f32, 0.0, 0.0)).collect();
        let arc = CurveJob::new(true, 0x0906, 0x0210, sampled, VertexFormat(0x11F));
        assert_eq!(memo.find(&arc, at, &many, held), MemoFind::New);
        assert_eq!(memo.find(&arc, at, &many, held), MemoFind::New);
        // The oldest entry gives way: nine other curves push the first out.
        let mut memo = CurveMemo::new();
        memo.find(&job, at, &points, held);
        for n in 0..MEMO_ENTRIES as u32 {
            memo.find(&job, (0x0900_0000 + 0x100 * n, 0), &points, held);
        }
        assert_eq!(memo.find(&job, at, &points, held), MemoFind::New);
    }

    /// `CurveScratch::finished`: only rooms written whole, the last
    /// `FINISHED_ROOMS` of them.
    #[test]
    fn only_finished_rooms_are_copied() {
        let mut scratch = CurveScratch::new();
        assert!(!scratch.is_finished(0) && !scratch.is_finished(1));
        scratch.note_finished(0);
        assert!(!scratch.is_finished(0));
        for room in 1..=FINISHED_ROOMS as u32 + 1 {
            scratch.note_finished(room);
        }
        assert!(!scratch.is_finished(1), "pushed out");
        assert!(scratch.is_finished(2) && scratch.is_finished(FINISHED_ROOMS as u32 + 1));
    }

    /// `evaluate_after` (`CARRY_ROWS`): every tile the same vertices as
    /// `evaluate` makes it alone, for a spline cut into bands (the word game's
    /// arcs and swirl) and a Bezier of several patches.
    #[test]
    fn a_carried_row_gives_the_tiles_evaluate_makes() {
        let sampled = Sampled { normals: true, colors: true, texcoords: true, facing: false };
        // The last: two pieces a band (the tile before is the band's other
        // piece), nothing carried.
        for (spline, data, division, carry) in [(true, 0x0906, 0x0210, true), (true, 0x0507, 0x1410, true), (false, 0x0707, 0x0504, false), (true, 0x0414, 0x0306, false)] {
            let surface = Surface::of(spline, data, division).unwrap();
            let count = (surface.points_u * surface.points_v) as usize;
            let points: Vec<ControlPoint> = (0..count)
                .map(|i| {
                    let (u, v) = ((i as u32 % surface.points_u) as f32, (i as u32 / surface.points_u) as f32);
                    ControlPoint { position: [u * 1.25 - 3.0, v * 0.75 + u * u * 0.37, 0.1 * u * v], texcoord: [u / 7.0, v / 5.0], color: [(i * 37) as u8, 200, (i * 11) as u8, 255] }
                })
                .collect();
            let mut carried = [0u32; TILE_VERTICES * MAX_VERTEX_WORDS];
            let mut indices = [0u16; TILE_INDICES];
            let mut previous: Option<Tile> = None;
            let mut carries = 0;
            for tile in tiles(&surface) {
                carries += previous.is_some_and(|previous| carries_row(&previous, &tile)) as u32;
                let (n, _) = evaluate_after(&surface, &points, sampled, &tile, previous.as_ref(), &mut carried, &mut indices);
                let mut alone = [0u32; TILE_VERTICES * MAX_VERTEX_WORDS];
                let (m, _) = evaluate(&surface, &points, sampled, &tile, &mut alone, &mut indices);
                let words = n * vertex_words(sampled);
                assert_eq!((n, &carried[..words]), (m, &alone[..words]), "{data:x} {tile:?}");
                previous = Some(tile);
            }
            assert_eq!(carries > 0, carry, "{data:x}: {carries} rows carried");
            assert_eq!(spline || !carry, true);
        }
    }

    /// `tile_indices` is what `evaluate` writes.
    #[test]
    fn tile_indices_are_evaluates() {
        let surface = Surface::of(true, 0x0507, 0x1410).unwrap();
        let points: Vec<ControlPoint> = (0..35).map(|i| point(i as f32, (i / 7) as f32, 0.0)).collect();
        let sampled = Sampled { normals: false, colors: true, texcoords: true, facing: false };
        for tile in tiles(&surface) {
            let mut vertices = [0u32; TILE_VERTICES * MAX_VERTEX_WORDS];
            let (mut a, mut b) = ([0u16; TILE_INDICES], [0u16; TILE_INDICES]);
            let (count, indices) = evaluate(&surface, &points, sampled, &tile, &mut vertices, &mut a);
            assert_eq!((count, indices), (tile.vertex_count(), tile.index_count()));
            assert_eq!(tile_indices(&tile, &mut b), indices);
            assert_eq!(a[..indices], b[..indices]);
        }
    }

    #[test]
    fn the_parameter_is_rounded_toward_the_middle_of_the_patch() {
        // PPSSPP's BezierParam256: 1/3 is 85 from the start, 2/3 is 171 (256 - 85).
        assert_eq!([0, 1, 2, 3].map(|i| param256(i, 3)), [0, 85, 171, 256]);
        assert_eq!(param256(32, 64), 128);
        assert_eq!(param256(1, 64), 4);
        assert_eq!(param256(63, 64), 252);
    }

    /// The lerp as first written (2026-11-28): the reference for `lerp_bits`.
    fn lerp_reference(a: f32, b: f32, k: i32) -> f32 {
        if k == 0 {
            return a;
        }
        if k == 256 {
            return b;
        }
        let (ba, bb) = (a.to_bits(), b.to_bits());
        let (ea, eb) = (((ba >> 23) & 0xFF) as i32, ((bb >> 23) & 0xFF) as i32);
        let e = ea.max(eb);
        if e == 0 {
            return 0.0;
        }
        let fixed = |bits: u32, exponent: i32| -> i32 {
            if exponent == 0 || e - exponent >= 16 {
                return 0;
            }
            let m = (((bits & 0x007F_FFFF) | 0x0080_0000) >> (e - exponent + 8)) as i32;
            if bits & 0x8000_0000 != 0 { -m } else { m }
        };
        let (fa, fb) = (fixed(ba, ea), fixed(bb, eb));
        let r = fa + (((fb - fa) * k) >> 8);
        (r as f64 * pow2(e - 142)) as f32
    }

    #[test]
    fn the_integer_lerp_gives_the_bits_of_the_double_one() {
        // Random bit patterns (every exponent, NaN, infinity, subnormals,
        // -0.0), operands of nearby exponents, and every k.
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let specials = [0u32, 0x8000_0000, 1, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x7F7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x3F80_0000, 0xBF80_0000, 0x0700_0000, 0x0780_0000, 0x8780_0000];
        let mut checked = 0;
        for round in 0..3_000_000u32 {
            let r = next();
            let a = match round % 4 {
                0 => r as u32,
                1 => specials[(r >> 40) as usize % specials.len()],
                _ => (r as u32 & 0x807F_FFFF) | ((((r >> 32) as u32 % 40) + if round % 8 < 4 { 0 } else { 100 }) << 23),
            };
            let near = (((a >> 23) & 0xFF) as i64 + ((r >> 48) as i64 % 20) - 10).clamp(0, 255) as u32;
            let b = if round % 3 == 0 { (r >> 32) as u32 } else { ((r >> 20) as u32 & 0x807F_FFFF) | (near << 23) };
            let k = (round % 257) as i32;
            for (a, b) in [(a, b), (b, a)] {
                let want = lerp_reference(f32::from_bits(a), f32::from_bits(b), k).to_bits();
                assert_eq!(lerp_bits(a, b, k), want, "{a:08x} {b:08x} {k}");
                checked += 1;
            }
        }
        assert!(checked > 0);
    }

    /// The NEON lerp (`neon::lerp4`, on an ARM machine) against `lerp_bits`
    /// on the same operand pairs as the test above, four lanes at a time:
    /// the same bits, or the lane marked for the double.
    #[cfg(target_arch = "arm")]
    #[test]
    fn the_neon_lerp_gives_the_bits_of_the_integer_one() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let specials = [0u32, 0x8000_0000, 1, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x7F7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0x3F80_0000, 0xBF80_0000, 0x0700_0000, 0x0780_0000, 0x8780_0000];
        let (mut checked, mut doubled) = (0u32, 0u32);
        for round in 0..1_500_000u32 {
            let k = (round % 257) as i32;
            let mut a = [0u32; 4];
            let mut b = [0u32; 4];
            for lane in 0..4 {
                let r = next();
                a[lane] = match (round + lane as u32) % 4 {
                    0 => r as u32,
                    1 => specials[(r >> 40) as usize % specials.len()],
                    _ => (r as u32 & 0x807F_FFFF) | ((((r >> 32) as u32 % 40) + if round % 8 < 4 { 0 } else { 100 }) << 23),
                };
                let near = (((a[lane] >> 23) & 0xFF) as i64 + ((r >> 48) as i64 % 20) - 10).clamp(0, 255) as u32;
                b[lane] = if round % 3 == 0 { (r >> 32) as u32 } else { ((r >> 20) as u32 & 0x807F_FFFF) | (near << 23) };
            }
            for (a, b) in [(a, b), (b, a)] {
                let (got, needs_double) = neon::lerp4_lanes(a, b, k);
                let want = [0, 1, 2, 3].map(|lane| lerp_bits(a[lane], b[lane], k));
                if needs_double {
                    doubled += 1;
                    // Only lanes whose result leaves the normal floats differ.
                    for lane in 0..4 {
                        let normal = matches!(want[lane] >> 23 & 0xFF, 1..=254) || want[lane] & 0x7FFF_FFFF == 0;
                        assert!(got[lane] == want[lane] || !normal, "{:08x} {:08x} {k}", a[lane], b[lane]);
                    }
                } else {
                    assert_eq!(got, want, "{a:08x?} {b:08x?} {k}");
                }
                checked += 1;
            }
        }
        assert!(checked > 0 && doubled > 0, "{checked} {doubled}");
    }

    #[test]
    fn the_curve_lerp_works_in_16_bit_fixed_point_and_truncates() {
        assert_eq!(lerp(0.0, 1.0, 128), 0.5);
        assert_eq!(lerp(3.0, 5.0, 0), 3.0);
        assert_eq!(lerp(3.0, 5.0, 256), 5.0);
        // At the larger exponent (2^0 for 1.5) a tiny operand vanishes:
        // 1.5 + (0 - 1.5) x 64 / 256, with 2^-20 truncated to nothing.
        assert_eq!(lerp(1.5, 1.0 / 1048576.0, 64), 1.125);
        // floor, not round: 1 + floor((2 - 1) x 32768 x 85 / 256) / 32768.
        let r = lerp(1.0, 2.0, 85);
        assert_eq!(r, 1.0 + ((32768 * 85) >> 8) as f32 / 32768.0);
        // Negative steps floor toward minus infinity.
        assert_eq!(lerp(1.0, 0.0, 85), 1.0 - ((32768 * 85 + 255) >> 8) as f32 / 32768.0);
    }

    #[test]
    fn a_bezier_command_with_fewer_than_4_points_draws_nothing() {
        assert_eq!(Surface::of(false, 0x0303, 0x0101), None);
        assert_eq!(Surface::of(false, 0x0404, 0x0101).map(|s| (s.patches_u, s.patches_v)), Some((1, 1)));
        // 4 x 8 points: 1 x 2 patches (the yard barrier's 05000804).
        assert_eq!(Surface::of(false, 0x0804, 0x0140).map(|s| (s.patches_u, s.patches_v, s.tess_u, s.tess_v)), Some((1, 2, 64, 1)));
        // A division of 0 is 1; only 7 bits count.
        assert_eq!(Surface::of(false, 0x0404, 0x80).map(|s| (s.tess_u, s.tess_v)), Some((1, 1)));
        assert_eq!(Surface::point_count(0x0804), 32);
    }

    #[test]
    fn a_bezier_patch_passes_through_its_corners_and_has_one_grid_per_patch() {
        // A flat 4 x 7 grid: two patches along v, the shared row 3.
        let mut points = [ControlPoint::ZERO; 28];
        for v in 0..7 {
            for u in 0..4 {
                points[v * 4 + u] = point(u as f32, v as f32, 0.0);
            }
        }
        let surface = Surface::of(false, 0x0704, 0x0202).unwrap();
        let tiles: Vec<Tile> = tiles(&surface).collect();
        assert_eq!(tiles.len(), 2);
        assert_eq!((tiles[1].grid_u, tiles[1].grid_v), (0, 1));
        let sampled = Sampled { texcoords: true, ..Sampled::default() };
        let mut vertices = [0u32; TILE_VERTICES * MAX_VERTEX_WORDS];
        let mut indices = [0u16; TILE_INDICES];
        let (count, index_count) = evaluate(&surface, &points, sampled, &tiles[1], &mut vertices, &mut indices);
        assert_eq!((count, index_count), (9, 24));
        let at = |n: usize, w: usize| f32::from_bits(vertices[n * vertex_words(sampled) + w]);
        // Vertex 0 (u, v = 0) is control point (0, 3); vertex 8 is (3, 6).
        assert_eq!([at(0, 2), at(0, 3), at(0, 4)], [0.0, 3.0, 0.0]);
        assert_eq!([at(8, 2), at(8, 3), at(8, 4)], [3.0, 6.0, 0.0]);
        // The middle of a straight, evenly spaced line is its middle.
        assert_eq!([at(4, 2), at(4, 3)], [1.5, 4.5]);
        assert_eq!(&indices[..6], &[0, 3, 1, 1, 3, 4]);
    }

    #[test]
    fn without_texture_coordinates_the_ge_generates_the_patch_parameter() {
        let mut points = [ControlPoint::ZERO; 16 * 2];
        for v in 0..4 {
            for u in 0..7 {
                points[v * 7 + u] = point(u as f32, v as f32, 0.0);
            }
        }
        let surface = Surface::of(false, 0x0407, 0x0103).unwrap();
        let sampled = Sampled::default();
        let mut vertices = [0u32; TILE_VERTICES * MAX_VERTEX_WORDS];
        let mut indices = [0u16; TILE_INDICES];
        // The second patch along u: u = 1 + k/256.
        let tile = tiles(&surface).nth(1).unwrap();
        assert_eq!(tile.grid_u, 1);
        let (count, _) = evaluate(&surface, &points, sampled, &tile, &mut vertices, &mut indices);
        assert_eq!(count, 8);
        let uv = |n: usize| [0, 1].map(|w| f32::from_bits(vertices[n * vertex_words(sampled) + w]));
        assert_eq!(uv(0), [1.0, 0.0]);
        assert_eq!(uv(1), [1.0 + 85.0 / 256.0, 0.0]);
        assert_eq!(uv(3), [2.0, 0.0]);
        assert_eq!(uv(7), [2.0, 1.0]);
    }

    #[test]
    fn colours_are_lerped_in_15_bits() {
        // One patch, colour 0 on the left column, 255 on the others; the
        // GE's (c << 7) | 0x7F lerp at k = 128 of 0x007F .. 0x7FFF.
        let mut points = [ControlPoint::ZERO; 16];
        for v in 0..4 {
            for u in 0..4 {
                let c = if u == 0 { 0 } else { 255 };
                points[v * 4 + u] = ControlPoint { position: [u as f32, v as f32, 0.0], texcoord: [0.0; 2], color: [c, c, c, 255] };
            }
        }
        let surface = Surface::of(false, 0x0404, 0x0102).unwrap();
        let sampled = Sampled { colors: true, ..Sampled::default() };
        let mut vertices = [0u32; TILE_VERTICES * MAX_VERTEX_WORDS];
        let mut indices = [0u16; TILE_INDICES];
        let tile = tiles(&surface).next().unwrap();
        evaluate(&surface, &points, sampled, &tile, &mut vertices, &mut indices);
        let lerp = |a: i32, b: i32| a + (((b - a) * 128) >> 8);
        let (lo, hi) = (0x7F, (255 << 7) | 0x7F);
        let a = lerp(lo, hi);
        let expected = (lerp(lerp(a, hi), lerp(hi, hi)) >> 7) as u32;
        let color = vertices[vertex_words(sampled) + 2];
        assert_eq!(color & 0xFF, expected);
        assert_eq!(color >> 24, 255);
    }

    #[test]
    fn an_open_spline_passes_through_its_end_points() {
        // 5 x 4 control points along a line, both ends open (type 3).
        let mut points = [ControlPoint::ZERO; 20];
        for v in 0..4 {
            for u in 0..5 {
                points[v * 5 + u] = point((u * u) as f32, v as f32, 0.0);
            }
        }
        let surface = Surface::of(true, 0x000F_0405, 0x0102).unwrap();
        assert_eq!((surface.patches_u, surface.patches_v), (2, 1));
        let sampled = Sampled::default();
        let mut vertices = [0u32; TILE_VERTICES * MAX_VERTEX_WORDS];
        let mut indices = [0u16; TILE_INDICES];
        let tile = tiles(&surface).next().unwrap();
        let (count, index_count) = evaluate(&surface, &points, sampled, &tile, &mut vertices, &mut indices);
        assert_eq!((count, index_count), (5 * 2, 6 * 4));
        let x = |n: usize| f32::from_bits(vertices[n * vertex_words(sampled) + 2]);
        assert_eq!(x(0), 0.0);
        assert_eq!(x(4), 16.0);
    }

    #[test]
    fn kenka_banchos_curve_frames_fit_the_budget() {
        // Yard barrier (2026-11-28): three 4 x 4 and three 4 x 8 Bezier
        // commands (05000404 / 05000804), PATCH_DIVISION 36000140 (64 x 1).
        let small = Surface::of(false, 0x0404, 0x0140).unwrap();
        let tall = Surface::of(false, 0x0804, 0x0140).unwrap();
        assert_eq!((small.cost(), tall.cost()), (2 * 130, 2 * 260));
        assert!(3 * small.cost() + 3 * tall.cost() <= DEFAULT_BUDGET);
        // Word mini-game swirl: 060c0507 at 36001410 (7 x 5 points, 16 x 20),
        // 20 tiles of 65 x 3 vertices; then 060a0906 at 36000210 (6 x 9, 16 x 2),
        // 3 tiles of 49 x 5.
        let big = Surface::of(true, 0x0c_0507, 0x1410).unwrap();
        let arc = Surface::of(true, 0x0a_0906, 0x0210).unwrap();
        assert_eq!((big.cost(), arc.cost()), (7 * 3900, 7 * 735));
        // The Menchi Beam's frame: the barrier and three of those arcs.
        assert!(3 * small.cost() + 3 * tall.cost() + 3 * arc.cost() <= DEFAULT_BUDGET);
        // The word game: the big spline and its six arcs, all drawn.
        assert_eq!(big.cost() + 6 * arc.cost(), 58_170);
        assert!(big.cost() + 6 * arc.cost() <= DEFAULT_BUDGET);
        // The MOVES screen's floor glow: a SPLINE of 4 x 4 points at
        // PATCH_DIVISION 4040 (64 x 64), 32 tiles: drawn (left out at the old 18,000).
        let glow = Surface::of(true, 0x0404, 0x4040).unwrap();
        assert_eq!(glow.cost(), 43_680);
        assert!(glow.cost() <= DEFAULT_BUDGET && glow.cost() > 18_000);
    }

    #[test]
    fn tiles_cut_long_grids_into_bands_of_whole_rows() {
        // 64 x 40 quads: 65 vertices a row, 3 rows of quads per tile.
        let surface = Surface { kind: Kind::Bezier, points_u: 4, points_v: 4, patches_u: 1, patches_v: 1, tess_u: 64, tess_v: 40 };
        let all: Vec<Tile> = tiles(&surface).collect();
        assert!(all.iter().all(|t| t.vertex_count() <= TILE_VERTICES && t.u0 == 0 && t.u1 == 64));
        assert_eq!(all.iter().map(|t| t.v1 - t.v0).sum::<u32>(), 40);
        // Rows too long for two rows of vertices are cut along u too.
        let wide = Surface { kind: Kind::Spline { type_u: 3, type_v: 3 }, points_u: 40, points_v: 4, patches_u: 37, patches_v: 1, tess_u: 127, tess_v: 1 };
        assert!(tiles(&wide).all(|t| t.vertex_count() <= TILE_VERTICES));
        assert_eq!(tiles(&wide).map(|t| t.u1 - t.u0).sum::<u32>(), 37 * 127);
    }

    #[test]
    fn curve_memory_serves_the_tile_and_passes_the_rest_on() {
        use crate::memory::test_memory::TestMemory;
        let mut inner = TestMemory::default();
        inner.write(0x0880_0000, &[0x1234_5678]);
        let vertices = [7u32, 8, 9];
        let indices = [1u32 | 2 << 16, 3];
        let mut memory = CurveMemory { inner: &mut inner, vertices: &vertices, indices: &indices };
        assert_eq!(memory.read_u32(VERTEX_BASE + 4), Some(8));
        assert_eq!(memory.read_u16(INDEX_BASE + 2), Some(2));
        assert_eq!(memory.read_u16(INDEX_BASE + 4), Some(3));
        assert_eq!(memory.read_u32(0x0880_0000), Some(0x1234_5678));
        let mut out = [0u32; 3];
        assert_eq!(memory.read_words(VERTEX_BASE, &mut out), Some(()));
        assert_eq!(out, [7, 8, 9]);
        assert_eq!(memory.read_words(VERTEX_BASE + 4, &mut out), None);
    }
}
