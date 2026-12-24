//! The raw programs' vertex uniforms written straight into a reserved buffer
//! (draw.rs `use_raw_transform`; `memos::UNIFORMS`): every uniform's place
//! looked up once per program (`RawSlots`) instead of at every write. Of a
//! God of War fight's ~900 draws nearly every one has an object, bones or
//! lights of its own, and with them all of its ~200 floats to write.

use nativeres_core::frame::{GpuLights, RawCamera, RawColors, RawTransform, DIRECTIONAL_LIGHT_FLOATS};

use crate::programs::{RawSet, RawUniforms};
use crate::uniforms::{Direct, Slot};

/// The rows of a bone matrix.
pub const BONE_FLOATS: usize = 12;

/// Where a raw program has its uniforms (names as `RawUniforms`, `RawSet`).
#[derive(Clone, Copy)]
pub struct RawSlots {
    wvp: Slot,
    world: Slot,
    view: Slot,
    projection: Slot,
    fog: Slot,
    viewport: Slot,
    uv_scale: Slot,
    format: Slot,
    raw_uv: Slot,
    material: Slot,
    ambient: Slot,
    emissive: Slot,
    colors: Slot,
    scale: Slot,
    texgen_v: Slot,
    lights: Slot,
    skin: Slot,
    bones: Slot,
    /// The bones the program takes.
    bone_count: usize,
    point_lights: bool,
}

impl RawSlots {
    /// None: a uniform of `set` that only the library writes.
    pub fn of(set: &RawSet) -> Option<RawSlots> {
        let RawUniforms { wvp, world, view, projection, fog, viewport, uv_scale, format, raw_uv, material, ambient, emissive, colors } = set.uniforms;
        Some(RawSlots {
            wvp: Slot::of(wvp)?,
            world: Slot::of(world)?,
            view: Slot::of(view)?,
            projection: Slot::of(projection)?,
            fog: Slot::of(fog)?,
            viewport: Slot::of(viewport)?,
            uv_scale: Slot::of(uv_scale)?,
            format: Slot::of(format)?,
            raw_uv: Slot::of(raw_uv)?,
            material: Slot::of(material)?,
            ambient: Slot::of(ambient)?,
            emissive: Slot::of(emissive)?,
            colors: Slot::of(colors)?,
            scale: Slot::of(set.scale)?,
            texgen_v: Slot::of(set.texgen_v)?,
            lights: Slot::of(set.lights)?,
            skin: Slot::of(set.skin)?,
            bones: Slot::of(set.bones)?,
            bone_count: set.variant.bones() as usize,
            point_lights: set.variant.point_lights(),
        })
    }

    /// The most bone floats the program takes.
    pub fn bone_floats(&self) -> usize {
        self.bone_count * BONE_FLOATS
    }
}

/// What a raw draw's vertex uniforms are made of (`draw.rs use_raw_transform`).
pub struct RawValues<'a> {
    pub matrix: &'a [f32; 16],
    pub transform: &'a RawTransform,
    pub camera: &'a RawCamera,
    pub colors: &'a RawColors,
    pub uv_scale: [f32; 2],
    pub format: [f32; 4],
    pub raw_uv: [f32; 4],
    pub texgen_v: [f32; 4],
    /// Of a draw lit by the GPU.
    pub lights: Option<&'a GpuLights>,
    /// The matrices of a skinned draw's bones, at most the program's (empty:
    /// not skinned), and what makes its weights 0..1.
    pub bones: &'a [f32],
    pub weight_scale: f32,
}

/// All of `values` into `buffer`, one of the program `slots` is of.
#[inline(never)]
pub fn write(buffer: Direct, slots: &RawSlots, values: &RawValues) {
    let (camera, colors) = (values.camera, values.colors);
    slots.wvp.put(buffer, values.matrix);
    slots.world.put(buffer, flat(&values.transform.world));
    slots.view.put(buffer, flat(&camera.view));
    slots.projection.put(buffer, flat16(&camera.projection));
    slots.fog.put(buffer, &camera.fog);
    slots.viewport.put(buffer, &camera.viewport);
    slots.uv_scale.put(buffer, &values.uv_scale);
    slots.format.put(buffer, &values.format);
    slots.raw_uv.put(buffer, &values.raw_uv);
    slots.material.put(buffer, &colors.material);
    slots.ambient.put(buffer, &colors.ambient);
    slots.emissive.put(buffer, &colors.emissive);
    slots.colors.put(buffer, &colors.rules);
    slots.scale.put(buffer, &colors.scale);
    slots.texgen_v.put(buffer, &values.texgen_v);
    if let Some(lights) = values.lights {
        // Safe: a struct of `f32`s only.
        let floats = unsafe { &*(lights as *const GpuLights as *const [f32; LIGHT_FLOATS]) };
        let count = if slots.point_lights { LIGHT_FLOATS } else { DIRECTIONAL_LIGHT_FLOATS as usize };
        slots.lights.put_padded(buffer, &floats[..count], count);
    }
    // uSkin and uBones (nativeres_raw_v.cg): the programs with four or eight
    // bones skin where uSkin.x is 1, the bones the format lacks zeros; the
    // one-bone programs get bone 0 and add uSkin.z to the weight, so formats
    // without weights get weight 1 and the identity.
    let all = slots.bone_floats();
    if !values.bones.is_empty() {
        slots.skin.put(buffer, &[1.0, values.weight_scale, 0.0, 0.0]);
        slots.bones.put_padded(buffer, values.bones, all);
    } else if slots.bone_count > 1 {
        slots.skin.put(buffer, &[0.0; 4]);
        slots.bones.put_padded(buffer, &[], all);
    } else {
        slots.skin.put(buffer, &[0.0, 0.0, 1.0, 0.0]);
        slots.bones.put(buffer, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    }
}

/// The floats of a light set (all of them for the point-light programs).
const LIGHT_FLOATS: usize = core::mem::size_of::<GpuLights>() / 4;

fn flat(rows: &[[f32; 4]; 3]) -> &[f32; 12] {
    // Safe: the same twelve floats.
    unsafe { &*(rows as *const [[f32; 4]; 3] as *const [f32; 12]) }
}

fn flat16(rows: &[[f32; 4]; 4]) -> &[f32; 16] {
    // Safe: the same sixteen floats.
    unsafe { &*(rows as *const [[f32; 4]; 4] as *const [f32; 16]) }
}
