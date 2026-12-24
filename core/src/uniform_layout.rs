//! Where a GXM program's uniform lies in its default uniform buffer, read
//! from the parameter's entry in the program (the GXP file format), so a
//! uniform can be written there directly instead of through
//! `sceGxmSetUniformDataF` (~0.25 us a call on the Vita; MHF's quest field
//! makes ~7,600 such calls a frame).
//!
//! A parameter entry is 16 bytes: the name's offset (i32), a halfword of
//! four 4-bit fields (category, type, component count, container index),
//! the semantic and its index (two bytes), the array size (u32) and the
//! resource index (u32: for a default uniform, its first 32-bit word in the
//! buffer). Only the plain case is taken: a float (F32) uniform of the
//! default buffer whose floats lie one after the other (a single vector, or
//! an array of four-component vectors: GXM pads shorter vectors of an
//! array). The Vita side checks every such parameter once against what
//! `sceGxmSetUniformDataF` writes (`nativeres_vita::uniforms`); this only
//! reads the entry.

/// SCE_GXM_PARAMETER_CATEGORY_UNIFORM.
pub const CATEGORY_UNIFORM: u16 = 1;
/// SCE_GXM_PARAMETER_TYPE_F32.
pub const TYPE_F32: u16 = 0;
/// SCE_GXM_DEFAULT_UNIFORM_BUFFER_CONTAINER_INDEX.
pub const DEFAULT_CONTAINER: u16 = 14;
/// The most floats a direct write covers (the raw programs' lights and
/// bones are the longest: 88 and 96).
pub const MOST_FLOATS: u32 = 256;
/// Direct writes only inside the first `BUFFER_WORDS` words of the buffer
/// (what the Vita side's check can hold on its stack).
pub const BUFFER_WORDS: u32 = 1024;

/// The fields of a parameter's halfword at byte 4.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Fields {
    pub category: u16,
    pub kind: u16,
    pub components: u16,
    pub container: u16,
}

pub const fn fields(bits: u16) -> Fields {
    Fields { category: bits & 0xF, kind: (bits >> 4) & 0xF, components: (bits >> 8) & 0xF, container: bits >> 12 }
}

/// For a parameter entry's halfword at byte 4, array size and resource
/// index: the first float and the number of floats of a uniform written
/// directly, or None (the library call).
#[inline]
pub const fn direct(bits: u16, array: u32, index: u32) -> Option<(usize, usize)> {
    let f = fields(bits);
    if f.category != CATEGORY_UNIFORM || f.kind != TYPE_F32 || f.container != DEFAULT_CONTAINER {
        return None;
    }
    if f.components == 0 || !(f.components == 4 || array == 1) || array == 0 || array > MOST_FLOATS {
        return None;
    }
    let total = f.components as u32 * array;
    if total > MOST_FLOATS || index > BUFFER_WORDS - total {
        return None;
    }
    Some((index as usize, total as usize))
}

/// One parameter of a program as GXM describes it, to compare two programs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Parameter<'a> {
    /// None: the entry GXM adds for a uniform buffer of its own (`uGeGrid :
    /// BUFFER[0]`), which has no name.
    pub name: Option<&'a [u8]>,
    pub category: u32,
    pub components: u32,
    pub container: u32,
    pub array: u32,
    pub index: u32,
}

/// Whether `twin` reads every one of its parameters where `base` has it:
/// uniforms set through the parameters of `base` land where `twin` reads
/// them. `base` may have more (the snap twins leave out the centre texels'
/// buffer). None: a parameter that couldn't be read.
pub fn reads_parameters_of<'a>(
    twin: impl Iterator<Item = Option<Parameter<'a>>>,
    base: impl Iterator<Item = Option<Parameter<'a>>> + Clone,
) -> bool {
    let mut twin = twin;
    twin.all(|wanted| wanted.is_some_and(|wanted| base.clone().any(|known| known == Some(wanted))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parameter_elsewhere_or_unknown_is_refused() {
        let at = |index| Some(Parameter { name: Some(&b"uTexSize"[..]), category: 1, components: 4, container: 14, array: 1, index });
        let reads = |twin: &[Option<Parameter<'static>>], base: &[Option<Parameter<'static>>]| reads_parameters_of(twin.iter().copied(), base.iter().copied());
        assert!(reads(&[at(0)], &[at(4), at(0)]));
        assert!(!reads(&[at(4)], &[at(0)]));
        assert!(!reads(&[at(0)], &[]));
        assert!(!reads(&[None], &[None]));
    }

    const fn bits(category: u16, kind: u16, components: u16, container: u16) -> u16 {
        category | kind << 4 | components << 8 | container << 12
    }

    #[test]
    fn fields_come_from_the_four_nibbles() {
        assert_eq!(fields(0xE401), Fields { category: 1, kind: 0, components: 4, container: 14 });
        assert_eq!(fields(0x0000), Fields { category: 0, kind: 0, components: 0, container: 0 });
    }

    #[test]
    fn plain_float_uniforms_are_direct() {
        // float4x4 wvp at word 0: four float4 rows.
        assert_eq!(direct(bits(1, 0, 4, 14), 4, 0), Some((0, 16)));
        // float4 uFog at word 52.
        assert_eq!(direct(bits(1, 0, 4, 14), 1, 52), Some((52, 4)));
        // float2 uUvScale, float uDepthFar: single vectors.
        assert_eq!(direct(bits(1, 0, 2, 14), 1, 7), Some((7, 2)));
        assert_eq!(direct(bits(1, 0, 1, 14), 1, 9), Some((9, 1)));
        // float4 uBones[24].
        assert_eq!(direct(bits(1, 0, 4, 14), 24, 100), Some((100, 96)));
    }

    #[test]
    fn everything_else_takes_the_library_call() {
        // Not a uniform (an attribute), a half or fixed type, another container.
        assert_eq!(direct(bits(0, 0, 4, 14), 1, 0), None);
        assert_eq!(direct(bits(1, 1, 4, 14), 1, 0), None);
        assert_eq!(direct(bits(1, 0, 4, 0), 1, 0), None);
        // Arrays of shorter vectors are padded by GXM.
        assert_eq!(direct(bits(1, 0, 3, 14), 2, 0), None);
        assert_eq!(direct(bits(1, 0, 2, 14), 4, 0), None);
        // No components, no elements.
        assert_eq!(direct(bits(1, 0, 0, 14), 1, 0), None);
        assert_eq!(direct(bits(1, 0, 4, 14), 0, 0), None);
    }

    #[test]
    fn the_write_stays_inside_the_checked_words() {
        assert_eq!(direct(bits(1, 0, 4, 14), 65, 0), None); // 260 floats
        assert_eq!(direct(bits(1, 0, 4, 14), 64, 0), Some((0, 256)));
        assert_eq!(direct(bits(1, 0, 4, 14), 1, BUFFER_WORDS - 4), Some((BUFFER_WORDS as usize - 4, 4)));
        assert_eq!(direct(bits(1, 0, 4, 14), 1, BUFFER_WORDS - 3), None);
        assert_eq!(direct(bits(1, 0, 4, 14), 1, u32::MAX), None);
    }
}
