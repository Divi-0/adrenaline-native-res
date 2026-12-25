//! Whole through-mode PRIMs (2D: positions in screen pixels, texture
//! coordinates in texels) written into the frame at once.
//!
//! Every triangle and rectangle of a 2D draw gets vertices of its own in the
//! frame: the display's 2D rules look at them three by three. The general path
//! (`recorder::record_on_cpu`) reads, decodes and colours vertex by vertex,
//! with the format asked for every field: ~1,300 instructions a vertex. God of
//! War lays its blurs and glows over the picture as ~330 strips with ~3,100
//! vertices a frame, all in one format and one colour. Here a PRIM's vertices
//! are converted in one pass over its bytes and the corners copied from them.
//!
//! The same vertices bit by bit: the same integer fields turned into floats
//! (exact), the same single multiplication and division per field. (Fewer
//! where an untextured strip only cuts a rectangle into pieces: `join_strips`.)

use core::mem::MaybeUninit;
use core::sync::atomic::Ordering;

use crate::command::primitive;
use crate::frame::{strip_triangle, FrameVertex, Geometry};
use crate::join_strips::{self, Corner, Kept, JOIN_STRIPS};
use crate::vertex::{IndexFormat, VertexFormat, VertexLayout};

/// The longest PRIM taken (its vertices are converted on the stack).
pub const MOST_VERTICES: usize = 64;

/// Where the fields of a through-mode format lie: 16-bit positions, 16-bit
/// texture coordinates or none, any colour or none.
#[derive(Clone, Copy, Debug)]
pub struct ThroughFields {
    stride: usize,
    /// Bytes read of the last vertex (`VertexFormat::bytes_used`).
    used: usize,
    texcoord: Option<usize>,
    color: Option<usize>,
    /// `VertexFormat::color_format` (4 5650, 5 5551, 6 4444, 7 8888).
    color_format: usize,
    position: usize,
}

/// What a job's state makes of its vertices: 1 / texture size, the finished
/// colour of those without one of their own, and of a vertex colour.
pub struct ThroughLook<'a> {
    pub texel_scale: (f32, f32),
    pub plain: u32,
    pub color: &'a dyn Fn(u32) -> u32,
    /// Whether the texture coordinates are used.
    pub textured: bool,
}

impl ThroughFields {
    /// `None` for formats left to the general path.
    pub fn of(format: VertexFormat, layout: &VertexLayout) -> Option<Self> {
        let usable = format.is_through()
            && format.index_format() == IndexFormat::None
            && format.morph_count() == 1
            && !format.has_weights()
            && format.position_format() == 2
            && (layout.texcoord_offset.is_none() || format.texcoord_format() == 2);
        usable.then(|| ThroughFields {
            stride: layout.size as usize,
            used: format.bytes_used(layout) as usize,
            texcoord: layout.texcoord_offset.map(|at| at as usize),
            color: layout.color_offset.map(|at| at as usize),
            color_format: format.color_format(),
            position: layout.position_offset as usize,
        })
    }

    /// The bytes `count` vertices take from the first one's start.
    pub fn bytes(&self, count: u32) -> usize {
        (count as usize).saturating_sub(1) * self.stride + self.used
    }

    /// Whether a PRIM is taken: its kind, its length, and an 8888 colour only
    /// where it lies aligned (the general path leaves the others out).
    pub fn takes(&self, primitive_type: u32, count: u32, address: u32) -> bool {
        let kind = (primitive::TRIANGLES..=primitive::RECTANGLES).contains(&primitive_type);
        let aligned = self.color.is_none_or(|at| self.color_format != 7 || (address as usize + at | self.stride) % 4 == 0);
        kind && aligned && corner_count(primitive_type, count) > 0 && count as usize <= MOST_VERTICES
    }

    /// The vertices of a PRIM of `count` in `bytes` that are needed
    /// (`join_strips`); None: all.
    #[inline(never)]
    fn joined(&self, primitive_type: u32, count: usize, bytes: &[u8], textured: bool) -> Option<Kept<MOST_VERTICES>> {
        if textured || !JOIN_STRIPS.load(Ordering::Relaxed) || bytes.len() < self.bytes(count as u32) {
            return None;
        }
        // Safe: as in `convert`; `join_strips` asks for vertices below `count`.
        let short = |at: usize| {
            debug_assert!(at + 2 <= bytes.len());
            unsafe { bytes.as_ptr().add(at).cast::<u16>().read_unaligned() }
        };
        let at = |k: usize| {
            let vertex = k * self.stride;
            let place = vertex + self.position;
            Corner {
                place: [short(place) as i16, short(place + 2) as i16],
                depth: short(place + 4),
                color: self.color.map_or(0, |at| short(vertex + at) as u32 | if self.color_format == 7 { (short(vertex + at + 2) as u32) << 16 } else { 0 }),
            }
        };
        match primitive_type {
            primitive::TRIANGLE_STRIP => join_strips::strip(count, at),
            primitive::RECTANGLES => join_strips::sprites(count, at),
            _ => None,
        }
    }

    /// Converts vertices from `bytes` (vertex 0 at the start) into every
    /// place of `out`: the first ones, or those `numbers` names, in order.
    /// `None` if `bytes` ends too early.
    #[inline(always)]
    fn convert<'o>(&self, bytes: &[u8], numbers: Option<&[u8]>, look: &ThroughLook, out: &'o mut [MaybeUninit<FrameVertex>]) -> Option<&'o [FrameVertex]> {
        let count = numbers.map_or(Some(out.len()), |numbers| numbers.last().map(|&last| last as usize + 1).filter(|_| numbers.len() == out.len()))?;
        // (The last vertex may end before its stride does. `numbers` rise.)
        if bytes.len() < self.bytes(count as u32) {
            return None;
        }
        // Safe: every field ends within its vertex's `used` bytes
        // (`VertexFormat::bytes_used`), all of them inside `bytes` as just checked.
        let short = |vertex: *const u8, at: usize| unsafe { vertex.add(at).cast::<u16>().read_unaligned() };
        // The last colour and depth and what they became: most PRIMs have one.
        let mut colored = (None, look.plain);
        let mut deep = (0u16, 0.0f32);
        let mut vertex = bytes.as_ptr();
        for (k, slot) in out.iter_mut().enumerate() {
            if let Some(numbers) = numbers {
                vertex = bytes.as_ptr().wrapping_add(numbers[k] as usize * self.stride);
            }
            let (x, y, z) = (short(vertex, self.position), short(vertex, self.position + 2), short(vertex, self.position + 4));
            if z != deep.0 {
                deep = (z, z as f32 / 65535.0);
            }
            let (u, v) = self.texcoord.map_or((0, 0), |at| (short(vertex, at), short(vertex, at + 2)));
            if let Some(at) = self.color {
                let color = match self.color_format {
                    4 => crate::color::rgba_from_5650(short(vertex, at)),
                    5 => crate::color::rgba_from_5551(short(vertex, at)),
                    6 => crate::color::rgba_from_4444(short(vertex, at)),
                    _ => short(vertex, at) as u32 | (short(vertex, at + 2) as u32) << 16,
                };
                if colored.0 != Some(color) {
                    colored = (Some(color), (look.color)(color));
                }
            }
            slot.write(FrameVertex {
                x: x as i16 as f32,
                y: y as i16 as f32,
                z: deep.1,
                w: 1.0,
                u: u as f32 * look.texel_scale.0,
                v: v as f32 * look.texel_scale.1,
                color: colored.1,
                fog: 1.0,
            });
            vertex = vertex.wrapping_add(self.stride);
        }
        // Safe: each one written just now.
        Some(unsafe { out.assume_init_ref() })
    }

    /// Writes one PRIM (`takes`) of `count` vertices in `bytes` behind the
    /// frame's last vertex and index, for the draw that starts there. False:
    /// nothing added (no room, or `bytes` ends too early).
    pub fn record(&self, geometry: &mut Geometry, primitive_type: u32, count: u32, bytes: &[u8], look: &ThroughLook) -> bool {
        let mut made = [const { MaybeUninit::uninit() }; MOST_VERTICES];
        let joined = self.joined(primitive_type, count as usize, bytes, look.textured);
        let (count, made) = match &joined {
            Some(kept) => {
                let kept = kept.as_slice();
                join_strips::LEFT_OUT.fetch_add(count - kept.len() as u32, Ordering::Relaxed);
                (kept.len() as u32, made.get_mut(..kept.len()).and_then(|made| self.convert(bytes, Some(kept), look, made)))
            }
            None => (count, made.get_mut(..count as usize).and_then(|made| self.convert(bytes, None, look, made))),
        };
        let Some(made) = made else {
            return false;
        };
        let corners = corner_count(primitive_type, count);
        let Some(out) = geometry.spare_vertices(geometry.vertex_count(), corners) else {
            return false;
        };
        if primitive_type == primitive::RECTANGLES {
            for (corners, pair) in out.chunks_exact_mut(6).zip(made.chunks_exact(2)) {
                // Colour and depth of the second vertex, for the whole of it.
                let b = pair[1];
                let a = FrameVertex { z: b.z, color: b.color, ..pair[0] };
                let top_right = FrameVertex { x: b.x, u: b.u, ..a };
                let bottom_left = FrameVertex { x: a.x, u: a.u, ..b };
                corners.copy_from_slice(&[a, top_right, bottom_left, top_right, b, bottom_left]);
            }
        } else {
            for (corners, t) in out.chunks_exact_mut(3).zip(0u32..) {
                let indices = match primitive_type {
                    primitive::TRIANGLES => [3 * t, 3 * t + 1, 3 * t + 2],
                    primitive::TRIANGLE_STRIP => strip_triangle(t),
                    _ => [0, t + 1, t + 2], // TRIANGLE_FAN
                };
                for (corner, index) in corners.iter_mut().zip(indices) {
                    *corner = made[index as usize];
                }
            }
        }
        let Some(indices) = geometry.reserve_indices(corners as usize) else {
            return false;
        };
        // Each corner a vertex of its own, in order.
        for (index, number) in indices.iter_mut().zip(0u16..) {
            *index = number;
        }
        geometry.commit_vertices(corners);
        true
    }
}

/// The corners a PRIM's whole triangles or rectangles have in the frame.
fn corner_count(primitive_type: u32, count: u32) -> u32 {
    match primitive_type {
        primitive::RECTANGLES => count / 2 * 6,
        primitive::TRIANGLES => count / 3 * 3,
        _ => count.saturating_sub(2) * 3,
    }
}
