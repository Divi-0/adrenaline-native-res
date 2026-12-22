//! What the GPU does with raw PSP vertices (`draw_flags::RAW_VERTICES`,
//! nativeres_raw_v.cg), done on the CPU: for the PC replay, the frame
//! hashes and the tests. Keep both in step.
//!
//! A raw vertex is decoded from its bytes as the fast path decodes it
//! (`VertexFormat::decode_3d`: raw position, raw texture coordinates, the
//! colour widened to 8 bits per channel), then:
//! - position: clip = `rows` x (raw x, y, z, 1) (the rows hold the position
//!   scale and, for single-weight runs, the bone x weight); skinned in the
//!   shader (`Draw::bones`): the weighted sum of the bones applied
//!   to (raw x, y, z, 1) first, as `Transform::skin_raw`;
//! - texture coordinates: raw x (u, v scale) + (u, v offset) (`raw_uv`);
//! - colour: `RawColors::color` (and `lit_color`), what `recorder::Prepared`'s
//!   `base_color` and `frame_color` do;
//! - fog: `fog_row` . (raw x, y, z, 1).
//!
//! Triangles are cut at the PSP's near plane (clip z = -w) like the CPU path
//! cuts them (`near_cut`); the GPU clips at the same plane
//! (its clip volume is -w <= z <= w, measured on the Vita;
//! the shader puts its far plane out of reach).

use core::mem::MaybeUninit;

use crate::frame::{Frame, FrameVertex, GpuLights, GpuTransform, RawCamera, RawColors, RawTransform};
use crate::raw_blocks;
use crate::transform::ClipVertex;
use crate::vertex::{VertexBytes, VertexFormat, VertexLayout};

/// `RawColors::rules[0]`: how a raw vertex is lit.
pub mod lighting {
    /// Not lit: its colour (or `raw_material` without one).
    pub const NONE: f32 = 0.0;
    /// Lit without lights (`recorder::AmbientLighting`), the vertex colour
    /// as material where it has one (MATERIAL_UPDATE bit 0).
    pub const VERTEX_MATERIAL: f32 = 1.0;
    /// Lit without lights, `raw_material` as material.
    pub const MATERIAL: f32 = 2.0;
    /// Lit with directional lights by the GPU: the transform's light set
    /// (`GpuTransform::light_set`, `normal_rows`) lights the vertex colour
    /// (white without one) with the vertex's normal, as nativeres_3d_v.cg
    /// lights GPU-lit vertices (`GpuLights::color`).
    pub const LIGHTS: f32 = 3.0;
}

/// `RawColors::rules[2]`: the texture function "replace" (textured draws).
pub mod replace {
    pub const NONE: f32 = 0.0;
    /// RGB white, the vertex alpha kept (the texture alpha is switched off).
    pub const RGB: f32 = 1.0;
    /// All white (the texture's colour and alpha as they are).
    pub const ALL: f32 = 2.0;
}

/// The colour channels of 0xAABBGGRR as whole numbers 0..255 (R, G, B, A).
pub fn channels(rgba: u32) -> [f32; 4] {
    [0, 8, 16, 24].map(|shift| ((rgba >> shift) & 0xFF) as f32)
}

/// 0..255 channels (R, G, B, A) back to 0xAABBGGRR.
pub fn rgba(channels: [f32; 4]) -> u32 {
    channels.iter().enumerate().fold(0, |rgba, (index, &value)| rgba | (value as u32 & 0xFF) << (8 * index))
}

impl RawColors {
    /// Whether the texture coordinates come from the normal (`texgen_source`).
    #[inline]
    pub fn texgen_from_normal(&self) -> bool {
        self.texgen_source[0] == 2.0
    }

    /// The texture coordinates of a vertex with this model-space normal for
    /// texgen from the normal, as nativeres_raw_normaltexgen_v.cg works them out.
    #[inline]
    fn normal_texcoord(&self, normal: [f32; 3]) -> [f32; 2] {
        let [x, y, z] = crate::lighting::normalize_or_001(normal);
        [&self.texgen, &self.texgen_v].map(|row| x * row[0] + y * row[1] + z * row[2] + row[3])
    }

    /// The colour a raw vertex with colour `vertex` (`None`: none) ends up
    /// with, as the shader works it out (whole numbers, so exactly).
    pub fn color(&self, vertex: Option<u32>) -> u32 {
        let [lit, opaque, replacing, doubled] = self.rules;
        let mut color = match vertex {
            Some(color) => channels(color),
            None => self.material,
        };
        if lit == lighting::LIGHTS {
            // Lit by `lit_color` (needs the normal and the light set); here
            // only the base colour.
            return rgba(color);
        }
        if lit != lighting::NONE {
            // `AmbientLighting::color`: ((2m + 1)(2a + 1)) >> 10, plus the
            // emission, at most 255; m the vertex colour or the material.
            let material = if lit == lighting::VERTEX_MATERIAL && vertex.is_some() { color } else { self.material };
            for channel in 0..4 {
                let product = (2.0 * material[channel] + 1.0) * (2.0 * self.ambient[channel] + 1.0);
                // A whole number below 2^18: the shift is the shader's floor(product / 1024).
                color[channel] = (((product as u32) >> 10) as f32 + self.emissive[channel]).min(255.0);
            }
        }
        if opaque != 0.0 {
            color[3] = 255.0;
        }
        if doubled != 0.0 {
            color[3] = (2.0 * color[3]).min(255.0);
        }
        if replacing == replace::ALL {
            color = [255.0; 4];
        } else if replacing == replace::RGB {
            color[..3].fill(255.0);
        }
        if self.scale[3] != 0.0 {
            // FIX A: `blend::scale_color`, (c * s) / 255 rounded down; the
            // shader's floor((c * s + 0.5) / 255) is that for whole numbers.
            for channel in 0..3 {
                color[channel] = ((color[channel] as u32 * self.scale[channel] as u32) / 255) as f32;
            }
        }
        rgba(color)
    }

    /// The colour of a raw vertex lit by the GPU (`lighting::LIGHTS`): its
    /// base colour (`color`) lit with `lights`, the raw normal and the
    /// transform's normal rows (the normal's scale doesn't matter: the GPU
    /// normalizes), then made opaque if the draw is.
    /// `world_position`: the vertex's, for point lights.
    pub fn lit_color(
        &self,
        lights: &GpuLights,
        normal_rows: &[[f32; 4]; 3],
        vertex: Option<u32>,
        normal: [f32; 3],
        world_position: [f32; 3],
    ) -> u32 {
        self.lit_color_part(lights, normal_rows, vertex, normal, world_position, crate::lighting::LitPart::Whole)
    }

    /// `lit_color`'s `part` (`GpuLights::color_part`); the specular part
    /// keeps its alpha 0.
    pub fn lit_color_part(
        &self,
        lights: &GpuLights,
        normal_rows: &[[f32; 4]; 3],
        vertex: Option<u32>,
        normal: [f32; 3],
        world_position: [f32; 3],
        part: crate::lighting::LitPart,
    ) -> u32 {
        let lit = lights.color_part(self.color(vertex), normal, normal_rows, world_position, part);
        if self.rules[1] != 0.0 && part != crate::lighting::LitPart::Specular {
            lit | 0xFF00_0000
        } else {
            lit
        }
    }
}

impl GpuTransform {
    /// A raw vertex (raw position, texture coordinates, its colour from
    /// `colors`) in clip space, with its texture coordinates, colour and fog,
    /// as raw draws were transformed before `raw_blocks` (the tests compare).
    pub fn raw_clip_vertex(&self, colors: &RawColors, position: [f32; 3], texcoord: [f32; 2], color: Option<u32>) -> ClipVertex {
        let [x, y, z] = position;
        let dot = |r: &[f32; 4]| r[0] * x + r[1] * y + r[2] * z + r[3];
        let [u_scale, v_scale, u_offset, v_offset] = self.raw_uv;
        ClipVertex {
            x: dot(&self.rows[0]),
            y: dot(&self.rows[1]),
            z: dot(&self.rows[2]),
            w: dot(&self.rows[3]),
            u: texcoord[0] * u_scale + u_offset,
            v: texcoord[1] * v_scale + v_offset,
            color: colors.color(color),
            // Cut to 8 bits as the GE does; without fog (row 0, 0, 0, 1) 1 stays.
            fog: match dot(&self.fog_row) {
                fog if self.fog_row != [0.0, 0.0, 0.0, 1.0] => crate::transform::ge_fog_factor(fog),
                fog => fog,
            },
        }
    }

    /// A clip-space vertex in screen space, as `to_screen` turns one.
    pub fn clip_to_screen(&self, clip: &ClipVertex) -> FrameVertex {
        let over_w = 1.0 / clip.w;
        FrameVertex {
            x: self.viewport[0] + self.viewport[2] * clip.x * over_w,
            y: self.viewport[1] + self.viewport[3] * clip.y * over_w,
            z: (self.depth[0] + self.depth[1] * clip.z * over_w).clamp(0.0, 1.0),
            w: clip.w,
            u: clip.u,
            v: clip.v,
            color: clip.color,
            fog: clip.fog,
        }
    }
}

/// What `decode_raw` reads of a raw vertex.
pub struct RawFields {
    pub position: [f32; 3],
    pub texcoord: [f32; 2],
    pub color: Option<u32>,
    /// (0, 0, 1) without one.
    pub normal: [f32; 3],
    /// Scaled (128 = 1.0 for 8-bit weights); only the format's count set.
    pub weights: [f32; crate::vertex::MAX_WEIGHTS],
}

/// The raw fields of the vertex at byte `offset` of `bytes` (`format`'s
/// layout); `None` if it runs past the end.
pub fn decode_raw(bytes: &[u8], offset: usize, format: VertexFormat, layout: &VertexLayout) -> Option<RawFields> {
    let vertex = bytes.get(offset..offset + format.bytes_used(layout) as usize)?;
    // Into words for the decoders (the arena doesn't align vertices); a
    // vertex has at most 68 bytes.
    let mut words = [0u32; 18];
    let whole = vertex.chunks_exact(4);
    let rest = whole.remainder();
    let mut slots = words.iter_mut();
    for (chunk, word) in whole.zip(slots.by_ref()) {
        *word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    if let Some(word) = slots.next() {
        *word = rest.iter().rev().fold(0, |word, &byte| word << 8 | byte as u32);
    }
    let vertex_bytes = VertexBytes::new(&words, 0);
    let raw = format.decode_3d(&vertex_bytes, layout)?;
    let normal = if layout.normal_offset.is_some() { format.decode_normal(&vertex_bytes, layout)? } else { [0.0, 0.0, 1.0] };
    Some(RawFields { position: raw.position, texcoord: raw.texcoord, color: raw.color, normal, weights: raw.weights })
}

/// A skinned raw vertex's position and normal (`Draw::bones`):
/// the weighted sums of `bones` (12 floats each, as rows) applied to (raw x,
/// y, z, 1) and to the normal, as the shader adds them up.
pub fn skin(bones: &[f32], fields: &RawFields) -> ([f32; 3], [f32; 3]) {
    let [x, y, z] = fields.position;
    let [nx, ny, nz] = fields.normal;
    let mut position = [0.0; 3];
    let mut normal = [0.0; 3];
    for (bone, &weight) in bones.chunks_exact(12).zip(&fields.weights) {
        for row in 0..3 {
            let r = &bone[4 * row..4 * row + 4];
            position[row] += weight * (r[0] * x + r[1] * y + r[2] * z + r[3]);
            normal[row] += weight * (r[0] * nx + r[1] * ny + r[2] * nz);
        }
    }
    (position, normal)
}

/// The pieces the near plane leaves of raw triangles (`near_cut::cut`), in
/// screen space, into `out` (from its start; those that fit): what
/// `RawCorners` gives for them, for a caller that knows its vertices and has
/// them side by side. `bytes`: `vertices` of them, unskinned; `triangles`:
/// three of their numbers each. How many corners.
/// (Each vertex transformed once, the draw's blocks read where they lie: the
/// iterator's copies of them cost more than the triangles of most draws.)
#[inline(never)]
pub fn cut_triangles(
    frame: &Frame,
    format: VertexFormat,
    (transform, camera): (&RawTransform, &RawCamera),
    colors: &RawColors,
    (bytes, vertices): (&[u8], usize),
    triangles: &[u16],
    out: &mut [FrameVertex],
) -> usize {
    let layout = format.layout();
    let uv = raw_blocks::raw_uv_of(camera, format, colors);
    let lights = (colors.rules[0] == lighting::LIGHTS)
        .then(|| frame.light_sets[..frame.light_set_count as usize].get((transform.light_set as usize).checked_sub(1)?))
        .flatten()
        .map(|lights| (lights, raw_blocks::normal_rows(transform, lights)));
    let mut clip = [const { MaybeUninit::<ClipVertex>::uninit() }; MOST_CUT_VERTICES];
    let vertices = vertices.min(MOST_CUT_VERTICES);
    for (k, slot) in clip[..vertices].iter_mut().enumerate() {
        let Some(fields) = decode_raw(bytes, k * layout.size as usize, format, &layout) else { return 0 }; // can't happen
        let (model, normal) = raw_blocks::model_space(format, &[], fields.position, &[], fields.normal);
        let mut vertex = raw_blocks::clip_vertex(transform, camera, colors, &uv, model, fields.texcoord, fields.color);
        if colors.texgen_from_normal() {
            [vertex.u, vertex.v] = colors.normal_texcoord(normal);
        }
        if let Some((lights, normal_rows)) = &lights {
            let world = transform.world.map(|row| row[0] * model[0] + row[1] * model[1] + row[2] * model[2] + row[3]);
            vertex.color = colors.lit_color_part(lights, normal_rows, fields.color, normal, world, crate::lighting::LitPart::Whole);
        }
        slot.write(vertex);
    }
    // Safe: the first `vertices` were just written.
    let clip = unsafe { core::slice::from_raw_parts(clip.as_ptr() as *const ClipVertex, vertices) };
    let viewport = crate::near_cut::Viewport::of_raw(camera);
    let mut pieces = [ClipVertex::default(); 6];
    let mut made = 0;
    for triangle in triangles.chunks_exact(3) {
        let (Some(&a), Some(&b), Some(&c)) = (clip.get(triangle[0] as usize), clip.get(triangle[1] as usize), clip.get(triangle[2] as usize)) else { continue };
        let count = crate::near_cut::cut(&[a, b, c], &viewport, &mut pieces);
        for (slot, corner) in out[made..].iter_mut().zip(&pieces[..count]) {
            *slot = raw_blocks::clip_to_screen(camera, corner);
            made += 1;
        }
    }
    made
}

/// The most vertices `cut_triangles` takes at once.
pub const MOST_CUT_VERTICES: usize = 48;

/// A raw draw's triangle corners in screen space (three per triangle), its
/// triangles cut at the near plane (`Frame::screen_corners`), worked out as
/// the vertex programs do it (`raw_blocks`).
pub struct RawCorners<'a, I: Iterator<Item = u16>> {
    indices: I,
    bytes: &'a [u8],
    window: usize,
    /// Bytes after vertex 0 missing at the start of `bytes` (`over_from`).
    skipped: usize,
    stride: usize,
    format: VertexFormat,
    layout: VertexLayout,
    transform: RawTransform,
    camera: RawCamera,
    /// `raw_blocks::raw_uv`.
    uv: [f32; 4],
    colors: RawColors,
    /// The light set of a draw lit by the GPU (`lighting::LIGHTS`) and the
    /// rows taking its normals to world space (`raw_blocks::normal_rows`).
    lights: Option<(GpuLights, [[f32; 4]; 3])>,
    /// The bones of a skinned draw (12 floats each; empty: not).
    bones: &'a [f32],
    /// Raw sprites (`draw_flags::RAW_SPRITES`): index k is pair k, corner k % 4.
    sprites: bool,
    /// The part of a GPU-lit colour the corners carry (`with_part`).
    part: crate::lighting::LitPart,
    /// Corners of the last triangle (0, 3 or 6 after cutting), and the next.
    pending: [FrameVertex; 6],
    pending_count: usize,
    next: usize,
    /// The last triangle's vertices with their indices: a strip's next one has
    /// two of them.
    last: [(u32, ClipVertex); 3],
    /// A triangle so far, or a piece of one, was left out though a corner of
    /// it lies in front of the camera (`near_cut`; unreadable ones too): the
    /// GPU may draw it all the same.
    pub left_out: bool,
    /// How far on the screen (PSP pixels: left, top, right, bottom) the GPU
    /// may draw what was left out: the box of those triangles cut at the
    /// near plane alone, as the GPU cuts them (`transform::clip_triangle`),
    /// without the GE's range. Empty (inverted) while nothing was left out;
    /// infinite where an unreadable triangle was.
    pub left_out_box: [f32; 4],
}

/// `RawCorners::left_out_box` before anything is left out.
const NO_BOX: [f32; 4] = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
/// ... and once anything may be anywhere.
const ANY_BOX: [f32; 4] = [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::INFINITY];

impl<'a, I: Iterator<Item = u16>> RawCorners<'a, I> {
    // One copy for the replay's, the checks' and the near plane's corners.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        frame: &'a Frame,
        window: u32,
        vertex_format: u32,
        (transform, camera): (RawTransform, RawCamera),
        colors: RawColors,
        bones: &'a [f32],
        indices: I,
        sprites: bool,
    ) -> Self {
        let format = VertexFormat(vertex_format);
        let layout = format.layout();
        let lights = (colors.rules[0] == lighting::LIGHTS)
            .then(|| frame.light_sets[..frame.light_set_count as usize].get((transform.light_set as usize).checked_sub(1)?).copied())
            .flatten()
            .map(|lights| (lights, raw_blocks::normal_rows(&transform, &lights)));
        RawCorners {
            colors,
            lights,
            bones,
            indices,
            bytes: frame.raw_bytes(),
            window: window as usize,
            skipped: 0,
            stride: layout.size as usize,
            format,
            layout,
            transform,
            camera,
            uv: raw_blocks::raw_uv_of(&camera, format, &colors),
            sprites,
            part: crate::lighting::LitPart::Whole,
            pending: [FrameVertex::default(); 6],
            pending_count: 0,
            next: 0,
            last: [(u32::MAX, ClipVertex::default()); 3],
            left_out: false,
            left_out_box: NO_BOX,
        }
    }

    /// Widens `left_out_box` by what the GPU may draw of `triangle`: its part
    /// in front of the near plane (z = -w, the GPU's plane too), on the
    /// screen. A corner of that part with w <= 0 has no place: anywhere.
    #[cold]
    #[inline(never)]
    fn bound_left_out(&mut self, triangle: &[ClipVertex; 3]) {
        let mut part = [triangle[0]; 4];
        let count = crate::transform::clip_triangle(triangle, &mut part);
        for corner in &part[..count] {
            let screen = raw_blocks::clip_to_screen(&self.camera, corner);
            if !(corner.w > 0.0 && screen.x.is_finite() && screen.y.is_finite()) {
                self.left_out_box = ANY_BOX;
                return;
            }
            let edges = &mut self.left_out_box;
            *edges = [edges[0].min(screen.x), edges[1].min(screen.y), edges[2].max(screen.x), edges[3].max(screen.y)];
        }
    }

    /// The vertices read from `bytes` (vertex 0 at the start) instead of
    /// the frame's raw arena: copies of those the GPU reads from PSP RAM.
    pub fn over(self, bytes: &'a [u8]) -> Self {
        self.over_from(bytes, 0)
    }

    /// `over` with a copy of the vertices from byte `skipped` after vertex 0
    /// on, before which no index of the draw reads.
    pub fn over_from(mut self, bytes: &'a [u8], skipped: usize) -> Self {
        (self.bytes, self.window, self.skipped) = (bytes, 0, skipped);
        self
    }

    /// The corners with `part` of a GPU-lit colour as their colour (the
    /// same corners, cut the same way: only the colour differs).
    pub fn with_part(mut self, part: crate::lighting::LitPart) -> Self {
        self.part = part;
        self
    }

    /// The raw texture coordinates the program reads.
    fn texcoord(&self, fields: &RawFields) -> [f32; 2] {
        fields.texcoord
    }

    fn clip_vertex(&self, index: u16) -> Option<ClipVertex> {
        let offset = (self.window + index as usize * self.stride).checked_sub(self.skipped)?;
        let fields = decode_raw(self.bytes, offset, self.format, &self.layout)?;
        let (model, normal) = raw_blocks::model_space(self.format, self.bones, fields.position, &fields.weights, fields.normal);
        let mut vertex = raw_blocks::clip_vertex(&self.transform, &self.camera, &self.colors, &self.uv, model, self.texcoord(&fields), fields.color);
        if self.colors.texgen_from_normal() {
            [vertex.u, vertex.v] = self.colors.normal_texcoord(normal);
        }
        if let Some((lights, normal_rows)) = &self.lights {
            // World space as the program's: uWorld's rows times (model, 1).
            let world = self.transform.world.map(|row| row[0] * model[0] + row[1] * model[1] + row[2] * model[2] + row[3]);
            vertex.color = self.colors.lit_color_part(lights, normal_rows, fields.color, normal, world, self.part);
        }
        Some(vertex)
    }

    /// The GE's own screen depth of vertex `index` (`ge_math::screen_z`),
    /// unskinned positions only; the camera's depth scale and centre back
    /// to float24 values (they were divided by 65535).
    fn exact_z(&self, index: u16) -> Option<f32> {
        let offset = (self.window + index as usize * self.stride).checked_sub(self.skipped)?;
        let fields = decode_raw(self.bytes, offset, self.format, &self.layout)?;
        let (model, _) = raw_blocks::model_space(self.format, self.bones, fields.position, &fields.weights, fields.normal);
        let float24 = |value: f32| f32::from_bits((value.to_bits() + 0x80) & 0xFFFF_FF00);
        let (center, scale) = (float24(self.camera.depth[0] * 65535.0), float24(self.camera.depth[1] * 65535.0));
        crate::ge_math::screen_z(model, &self.transform.world, &self.camera.view, &self.camera.projection, scale, center)
    }

    /// Corner `index % 4` of a raw sprite on the screen, as
    /// nativeres_raw_sprite_v.cg makes it (and the CPU path,
    /// `recorder::record_vertices_now`): x and u from B for corners 1 and 3,
    /// y and v from B for corners 2 and 3, the fog of the corner's y vertex,
    /// colour and depth from B, flat (w 1). `None` if a corner is behind
    /// the near plane (the sprite is left out) or unreadable.
    fn sprite_corner(&self, index: u16) -> Option<FrameVertex> {
        let offset = (self.window + 2 * index as usize * self.stride).checked_sub(self.skipped)?;
        let corner = |offset: usize| -> Option<FrameVertex> {
            let fields = decode_raw(self.bytes, offset, self.format, &self.layout)?;
            let (model, _) = raw_blocks::model_space(self.format, &[], fields.position, &[], fields.normal);
            let clip = raw_blocks::clip_vertex(&self.transform, &self.camera, &self.colors, &self.uv, model, self.texcoord(&fields), fields.color);
            (clip.z >= -clip.w && clip.w > 0.0).then(|| raw_blocks::clip_to_screen(&self.camera, &clip))
        };
        let (a, b) = (corner(offset)?, corner(offset + self.stride)?);
        let (x_from, y_from) = if index % 4 & 1 != 0 { (b, a) } else { (a, a) };
        let y_from = if index % 4 & 2 != 0 { b } else { y_from };
        Some(FrameVertex { x: x_from.x, u: x_from.u, y: y_from.y, v: y_from.v, fog: y_from.fog, z: b.z, w: 1.0, color: b.color })
    }
}

impl<I: Iterator<Item = u16>> Iterator for RawCorners<'_, I> {
    type Item = FrameVertex;

    fn next(&mut self) -> Option<FrameVertex> {
        while self.next == self.pending_count {
            let (a, b, c) = (self.indices.next()?, self.indices.next()?, self.indices.next()?);
            let (a_index, b_index, c_index) = (a, b, c);
            self.next = 0;
            self.pending_count = 0;
            if self.sprites {
                if let (Some(a), Some(b), Some(c)) = (self.sprite_corner(a), self.sprite_corner(b), self.sprite_corner(c)) {
                    self.pending[..3].copy_from_slice(&[a, b, c]);
                    self.pending_count = 3;
                }
                continue;
            }
            let vertex = |index: u16| match self.last.iter().find(|(known, _)| *known == index as u32) {
                Some((_, vertex)) => Some(*vertex),
                None => self.clip_vertex(index),
            };
            let (Some(a), Some(b), Some(c)) = (vertex(a), vertex(b), vertex(c)) else {
                self.left_out = true;
                self.left_out_box = ANY_BOX;
                continue; // unreadable: left out
            };
            self.last = [(a_index as u32, a), (b_index as u32, b), (c_index as u32, c)];
            let in_front = a.visible() as usize + b.visible() as usize + c.visible() as usize;
            let uncut = in_front == 3;
            let mut cut = [a; 6];
            let count = crate::near_cut::cut(&[a, b, c], &crate::near_cut::Viewport::of_raw(&self.camera), &mut cut);
            if count < [0, 3, 6, 3][in_front] {
                self.left_out = true;
                self.bound_left_out(&[a, b, c]);
            }
            for (slot, corner) in self.pending.iter_mut().zip(&cut[..count]) {
                *slot = raw_blocks::clip_to_screen(&self.camera, corner);
            }
            // Debugging (the replay): the GE's own depth for unclipped triangles.
            if uncut && crate::ge_math::GE_EXACT_DEPTH.load(core::sync::atomic::Ordering::Relaxed) != 0 {
                for (slot, index) in [a_index, b_index, c_index].into_iter().enumerate() {
                    if let Some(z) = self.exact_z(index) {
                        self.pending[slot].z = z / 65535.0;
                    }
                }
            }
            self.pending_count = count;
        }
        let corner = self.pending[self.next];
        self.next += 1;
        Some(corner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::{rgba_from_4444, rgba_from_5551, rgba_from_5650};

    fn transform() -> RawColors {
        RawColors { material: [10.0, 20.0, 30.0, 40.0], ..RawColors::default() }
    }

    /// `cut_triangles` gives `RawCorners`' corners, bit for bit: triangles on
    /// both sides of the near plane, fogged, the colour as it is or lit.
    #[test]
    fn triangles_cut_side_by_side_are_the_iterator_s() {
        let mut frame = crate::frame::new_boxed_frame();
        frame.light_sets[0] = GpuLights {
            to_light: [[0.6, 0.0, 0.8, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0; 4], [0.0; 4]],
            half: [[0.3, 0.1, 0.9, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]],
            diffuse: [[0.9, 0.5, 0.2, 0.0], [0.1, 0.3, 0.6, 0.0], [0.0; 4], [0.0; 4]],
            specular: [[0.5, 0.5, 0.5, 1.0], [0.0; 4], [0.0; 4], [0.0; 4]],
            ambient: [0.2, 0.2, 0.3, 1.0],
            emissive: [0.0, 0.1, 0.0, 8.0],
            material_ambient: [1.0, 0.8, 0.6, 1.0],
            material_diffuse: [0.7, 0.9, 1.0, 0.0],
            material_specular: [1.0, 1.0, 1.0, 0.0],
            ..GpuLights::default()
        };
        frame.light_set_count = 1;
        let camera = RawCamera {
            view: [[1.0, 0.0, 0.1, 0.2], [0.0, 1.0, 0.0, -0.1], [-0.1, 0.0, 1.0, 0.0]],
            projection: [[1.3, 0.0, 0.0, 0.0], [0.0, 2.1, 0.0, 0.0], [0.0, 0.0, -1.01, -0.4], [0.0, 0.0, -1.0, 0.0]],
            viewport: [240.0, 136.0, 240.0, -136.0],
            depth: [0.5, -0.5, 1808.0, 1912.0],
            fog: [1.0, 3.0, 0.21, 0.0],
            texture: [1.5, 0.75, 0.25, -0.5],
        };
        let mut seed = 77u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 16
        };
        let mut made = [0usize; 2];
        for round in 0..400 {
            let lit = round % 2 == 1;
            let transform = RawTransform { world: [[2.0, 0.1, 0.0, 0.1], [0.0, 1.5, 0.2, 0.0], [0.1, 0.0, 2.5, -0.5]], light_set: lit as u16, ..Default::default() };
            let format = VertexFormat(if lit { 0x142 } else { 0x112 });
            let stride = format.layout().size as usize;
            let mut colors = transform_colors(lit);
            colors.scale = [0.0; 4];
            if round % 8 == 5 {
                // Texgen from the normal.
                (colors.texgen, colors.texgen_v) = ([0.4, -0.3, 0.1, 0.5], [0.02, 0.5, -0.2, -0.15]);
                colors.texgen_source = [2.0, 0.0, 0.0, 0.0];
            }
            let bytes: Vec<u8> = (0..MOST_CUT_VERTICES * stride).map(|_| next() as u8).collect();
            let triangles: Vec<u16> = (0..48).map(|_| (next() % MOST_CUT_VERTICES as u32) as u16).collect();
            let mut out = [FrameVertex::default(); 96];
            let count = cut_triangles(&frame, format, (&transform, &camera), &colors, (&bytes, MOST_CUT_VERTICES), &triangles, &mut out);
            let expected: Vec<FrameVertex> =
                RawCorners::new(&frame, 0, format.0, (transform, camera), colors, &[], triangles.iter().copied(), false).over(&bytes).collect();
            let bits = |v: &FrameVertex| [v.x, v.y, v.z, v.w, v.u, v.v, f32::from_bits(v.color), v.fog].map(f32::to_bits);
            assert_eq!(out[..count].iter().map(bits).collect::<Vec<_>>(), expected.iter().map(bits).collect::<Vec<_>>(), "round {round}");
            made[lit as usize] += count;
        }
        assert!(made[0] > 2000 && made[1] > 2000, "{made:?}");
    }

    fn transform_colors(lit: bool) -> RawColors {
        RawColors { rules: [if lit { lighting::LIGHTS } else { lighting::NONE }, 0.0, 0.0, 0.0], ..transform() }
    }

    #[test]
    fn raw_colours_follow_the_recorder() {
        let mut t = transform();
        assert_eq!(t.color(Some(0x8040_2010)), 0x8040_2010);
        assert_eq!(t.color(None), rgba([10.0, 20.0, 30.0, 40.0]));
        t.rules = [0.0, 1.0, 0.0, 0.0];
        assert_eq!(t.color(Some(0x8040_2010)), 0xFF40_2010);
        t.rules = [0.0, 0.0, replace::RGB, 0.0];
        assert_eq!(t.color(Some(0x8040_2010)), 0x80FF_FFFF);
        t.rules = [0.0, 0.0, replace::ALL, 0.0];
        assert_eq!(t.color(Some(0x8020_4060)), 0xFFFF_FFFF);
        // Doubled source alpha: the alpha doubled, at most 255, before replace.
        t.rules = [0.0, 0.0, replace::NONE, 1.0];
        assert_eq!(t.color(Some(0x5020_4060)), 0xA020_4060);
        assert_eq!(t.color(Some(0x9020_4060)), 0xFF20_4060);
        t.rules = [0.0, 0.0, replace::RGB, 1.0];
        assert_eq!(t.color(Some(0x5020_4060)), 0xA0FF_FFFF);
        assert_eq!(t.color(Some(0x8040_2010)), 0xFFFF_FFFF);
    }

    #[test]
    fn ambient_lighting_matches_the_recorders_integer_formula() {
        // ((2m + 1)(2a + 1)) >> 10 + emissive, as AmbientLighting::color.
        let mut t = transform();
        t.ambient = [255.0, 128.0, 7.0, 200.0];
        t.emissive = [3.0, 250.0, 0.0, 0.0];
        t.rules = [lighting::VERTEX_MATERIAL, 0.0, 0.0, 0.0];
        let vertex = 0x9080_7060u32;
        let expected: [u32; 4] = core::array::from_fn(|channel| {
            let m = (vertex >> (8 * channel)) & 0xFF;
            let a = [255u32, 128, 7, 200][channel];
            let e = [3u32, 250, 0, 0][channel];
            ((((2 * m + 1) * (2 * a + 1)) >> 10) + e).min(255)
        });
        let expected = expected.iter().enumerate().fold(0, |out, (c, &v)| out | v << (8 * c));
        assert_eq!(t.color(Some(vertex)), expected);
        // MATERIAL: the vertex colour is ignored.
        t.rules[0] = lighting::MATERIAL;
        assert_eq!(t.color(Some(vertex)), t.color(None));
    }

    #[test]
    fn fix_a_scales_like_the_recorder_and_the_shader() {
        // RawColors::scale is blend::scale_color, last; the shader computes
        // floor((c * s + 0.5) * (1 / 255)) in floats: the same for all c, s.
        let mut t = transform();
        for scale in [0x00C8_C8C8u32, 0x0080_4020, 0x00FF_FFFF, 0x0001_00FE] {
            let [r, g, b, _] = channels(scale);
            t.scale = [r, g, b, 1.0];
            for vertex in [0x8040_2010u32, 0xFFFF_FFFF, 0x0000_0000, 0x7F01_FE80] {
                assert_eq!(t.color(Some(vertex)), crate::blend::scale_color(vertex, scale));
            }
        }
        for c in 0..=255u32 {
            for s in 0..=255u32 {
                let shader = (((c * s) as f32 + 0.5) * (1.0f32 / 255.0)).floor() as u32;
                assert_eq!(shader, c * s / 255, "c {c} s {s}");
            }
        }
        // After replace: RGB white times FIX A.
        t.scale = [200.0, 100.0, 0.0, 1.0];
        t.rules = [0.0, 0.0, replace::RGB, 0.0];
        assert_eq!(t.color(Some(0x8040_2010)), 0x8000_64C8);
    }

    #[test]
    fn sixteen_bit_colours_decode_like_the_fast_path() {
        // The decoders widen like color.rs; raw_color passes them on unchanged.
        let t = transform();
        for raw in [0x0000u16, 0xF00F, 0x1234, 0xFFFF, 0x8001] {
            assert_eq!(t.color(Some(rgba_from_4444(raw))), rgba_from_4444(raw));
            assert_eq!(t.color(Some(rgba_from_5551(raw))), rgba_from_5551(raw));
            assert_eq!(t.color(Some(rgba_from_5650(raw))), rgba_from_5650(raw));
        }
    }
}
