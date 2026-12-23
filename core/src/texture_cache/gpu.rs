//! GPU textures as the cache sees them: opaque handles made by the host,
//! the Vita formats we decode into, and what they cost in memory.

use crate::frame::{texture_flags, texture_level_count, TextureDescriptor};
use crate::texture::{self, format};

use super::BACKGROUND_MIN_BYTES;

/// A texture the host made with `Host::create_texture`. The cache only
/// stores and compares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTexture {
    /// The host's handle (on the Vita: a `vita2d_texture` pointer).
    pub handle: usize,
    /// Where its memory is: at this byte offset in the texture arena
    /// (`arena`), or None: a memory block of its own.
    pub arena_offset: Option<u32>,
}

/// The Vita texture formats PSP textures are decoded into. Mostly RGBA
/// (4 bytes per texel), except where the Vita GPU can show the PSP's data
/// more directly:
/// - 4- and 8-bit palette formats: an 8-bit palette texture plus a
///   256-colour table, a quarter of the memory, decoding only copies
///   indices (the table is chosen per draw, see the palette tables);
/// - 16-bit formats: the Vita has the same bit layouts, half the memory,
///   decoding only unswizzles. Exact: the Vita's texture unit widens 4-,
///   5- and 6-bit channels as the GE does (k << 3 | k >> 2 for 5 bits,
///   k << 2 | k >> 4 for 6), for single texels and through its linear
///   filter alike: on the Vita, 0 differences against the GE's widening and
///   against the same texture as 8888 (debug "expandtest", "filtertest",
///   2026-11-23; a model sampling k / 31 instead was ~35 % of texels off).
///
/// The smooth filter needs RGBA: it changes individual texels (see
/// `texture::bleed_transparent_texels`).
///
/// `Wide16`: RGBA with 16 bits a
/// channel, k x 257 (the same k / 255 when sampled), for the programs that
/// filter as the GE from two LINEAR reads (GE_WIDE:
/// the texture unit lerps 16-bit channels exactly enough, 8-bit
/// ones it rounds). 8 bytes a texel. The copies of our targets (vita
/// wide_targets.rs); decoded textures in the cache's wide mode
/// (`FrameStart::wide`) only up to `WIDE_MAX` texels, none by default.
///
/// The numbers are what the C side's `NativeResCreateTexture` expects.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFormat {
    /// SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR
    Rgba8888 = 0,
    /// SCE_GXM_TEXTURE_FORMAT_P8_ABGR
    Palette8 = 1,
    /// SCE_GXM_TEXTURE_FORMAT_U5U6U5_BGR (PSP BGR5650)
    Bgr565 = 2,
    /// SCE_GXM_TEXTURE_FORMAT_U1U5U5U5_ABGR (PSP ABGR5551)
    Abgr1555 = 3,
    /// SCE_GXM_TEXTURE_FORMAT_U4U4U4U4_ABGR (PSP ABGR4444)
    Abgr4444 = 4,
    /// SCE_GXM_TEXTURE_FORMAT_U16U16U16U16_ABGR: RGBA, each channel k x 257
    /// (`wide_texture`).
    Wide16 = 5,
}

impl GpuFormat {
    /// The format a PSP texture is decoded into, with or without the smooth
    /// texture filter, in the cache's wide mode or not (`wide_texture`).
    pub fn for_texture(texture: &TextureDescriptor, smooth: bool, wide: bool) -> GpuFormat {
        if smooth {
            return GpuFormat::Rgba8888;
        }
        if wide && wide_texture(texture) {
            return GpuFormat::Wide16;
        }
        match texture.format {
            format::CLUT4 | format::CLUT8 => GpuFormat::Palette8,
            format::BGR5650 => GpuFormat::Bgr565,
            format::ABGR5551 => GpuFormat::Abgr1555,
            format::ABGR4444 => GpuFormat::Abgr4444,
            _ => GpuFormat::Rgba8888,
        }
    }

    /// The Vita format with the same bit layout as a PSP 16-bit texture
    /// (its data as it is: what the GPU unswizzle reads, the same as
    /// `for_texture` without the smooth filter); None for the other formats.
    pub fn raw_16_bit(texture: &TextureDescriptor) -> Option<GpuFormat> {
        match texture.format {
            format::BGR5650 => Some(GpuFormat::Bgr565),
            format::ABGR5551 => Some(GpuFormat::Abgr1555),
            format::ABGR4444 => Some(GpuFormat::Abgr4444),
            _ => None,
        }
    }

    pub fn is_16_bit(self) -> bool {
        matches!(self, GpuFormat::Bgr565 | GpuFormat::Abgr1555 | GpuFormat::Abgr4444)
    }

    /// Bytes per texel.
    pub fn texel_bytes(self) -> u32 {
        match self {
            GpuFormat::Palette8 => 1,
            format if format.is_16_bit() => 2,
            GpuFormat::Wide16 => 8,
            _ => 4,
        }
    }
}

/// True if decoding `as_texture` (as staged: `StagedLayout::as_texture`)
/// into a texture of `gpu_format` writes its staged bytes as they are, so
/// they can be staged straight into the texture's memory with no decode
/// pass (`STAGE_INTO_TEXTURES`):
///
/// - 8888 texels into RGBA (`decode_texture` copies each word; the PSP's
///   byte order is GXM's U8U8U8U8_ABGR), 16-bit texels into the Vita
///   format of the same bit layout (`decode_16_bit` copies each row);
/// - not swizzled (the decoders reorder 16-byte x 8-row blocks);
/// - no IGNORE_ALPHA flag (the decoders set the alpha bits);
/// - not the smooth mode (RGBA for every format, transparent texels bled);
/// - rows back to back: buffer width = width, and a width of whole 8
///   texels, so GXM's rows (the width rounded up to 8 texels) are the
///   PSP's rows.
pub fn stages_as_texels(as_texture: &TextureDescriptor, gpu_format: GpuFormat, smooth: bool) -> bool {
    let same_layout = match gpu_format {
        GpuFormat::Rgba8888 => as_texture.format == format::ABGR8888,
        format => GpuFormat::raw_16_bit(as_texture) == Some(format),
    };
    same_layout
        && !smooth
        && as_texture.swizzled == 0
        && as_texture.flags & texture_flags::IGNORE_ALPHA == 0
        && as_texture.width % 8 == 0
        && as_texture.buffer_width == as_texture.width as u32
}

/// True if `texture` is decoded as `GpuFormat::Wide16` in the cache's wide
/// mode: the formats whose colours the RGBA decode gives exactly as the
/// other ways do (palette and 8888 texels: `decode_texture` and the palette
/// tables share `PaletteColors`, 8888 is copied), of power-of-two sizes (the
/// GE_WIDE programs' coordinates are exact only then; PSP textures always
/// are), without mip levels (the GPU would pick a level for its LINEAR
/// reads). 16-bit ones stay as they are (God of War has few).
pub fn wide_texture(texture: &TextureDescriptor) -> bool {
    matches!(texture.format, format::CLUT4 | format::CLUT8 | format::ABGR8888)
        && texture.width.is_power_of_two()
        && texture.height.is_power_of_two()
        && texture_level_count(texture) == 1
}

/// True if a GE-filtered draw may take the four texels of its texture from
/// one gather (the GE_GATHER programs' `tex2D_gather4`)
/// instead of four point samples:
///
/// - never a strided texture (the views of parts of our targets,
///   `sceGxmTextureInitLinearStrided`): the texture unit does not apply the
///   stride to a gather. It returns texels from other places (measured: the
///   columns scattered over the whole picture), and the gather twin of the
///   opaque textured program drawing a 64 x 64 strided view of a 128 x 64
///   block crashed the GPU ("GPU Driver detects GPU Crash", 2026-11-26,
///   twice at the same scene): the reads leave the mapped memory;
/// - never a view of one of our targets at all (`from_target`): those are
///   the strided ones today, and their parts have wide copies;
/// - sizes that are powers of two (the twin's grouped size x 16 is the four
///   point samples' product only then; PSP textures always are);
/// - no mip levels (the unit would gather from the level it picks; `levels`
///   as GXM counts them: 0 or 1 without any).
pub fn gather_texture(width: u32, height: u32, levels: u32, strided: bool, from_target: bool) -> bool {
    !strided && !from_target && width.is_power_of_two() && height.is_power_of_two() && levels <= 1
}

/// What a GPU texture is made as. Retired textures are only reused for a
/// texture of exactly the same shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureShape {
    pub width: u16,
    pub height: u16,
    pub format: GpuFormat,
    /// Made for the GPU to draw into (see [`can_unswizzle_on_gpu`]): its
    /// memory is GPU-writable and it has a colour surface. The CPU never
    /// writes such textures.
    pub render_target: bool,
    /// Mip levels, level 0 included (1: none; `texture_flags::LEVELS_SHIFT`):
    /// laid out as `texture::mip_level_offset` says.
    pub levels: u8,
    /// With room for its picture of shown texels after everything else
    /// (`shown_texels`; `shown_offset`).
    pub shown: bool,
}

impl TextureShape {
    /// A texture for `texture`'s size in `format`.
    pub fn new(texture: &TextureDescriptor, format: GpuFormat, render_target: bool) -> TextureShape {
        TextureShape { width: texture.width, height: texture.height, format, render_target, levels: texture_level_count(texture) as u8, shown: false }
    }

    /// The memory the host allocates for it: rows padded to 8 texels, whole
    /// 4 KiB pages, plus a page for the colour table of palette textures,
    /// plus the pages of the picture of shown texels.
    pub fn bytes(&self) -> u32 {
        let shown = if self.shown { (self.width as u32 * self.height as u32 + 0xFFF) & !0xFFF } else { 0 };
        self.shown_offset() + shown
    }

    /// Where the picture of shown texels starts (`shown`), and the texture's
    /// own memory ends.
    pub fn shown_offset(&self) -> u32 {
        let texel_bytes = self.format.texel_bytes();
        // All levels: the offset a level after the last would have.
        let texels = texture::mip_level_offset(self.width as u32, self.height as u32, texel_bytes, self.levels.max(1) as u32);
        let pages = (texels + 0xFFF) & !0xFFF;
        if self.format == GpuFormat::Palette8 {
            pages + 0x1000
        } else {
            pages
        }
    }
}

/// Size of the render targets for PSP framebuffers (the Vita screen). The
/// GPU unswizzle draws into textures no bigger than that, because it shares
/// their depth surface.
pub const TARGET_WIDTH: u32 = 960;
pub const TARGET_HEIGHT: u32 = 544;

/// The GPU unswizzle reads the swizzled data in slices of 8 x 4096 texels
/// (SLICE_BYTES in nativeres_render.c, which must match).
pub const GPU_UNSWIZZLE_SLICE_BYTES: u32 = 8 * 4096 * 2;

/// True if the GPU can unswizzle this texture into its texture (instead of
/// the CPU, ~6 ms for 512 KiB): swizzled 16-bit textures of at least
/// `BACKGROUND_MIN_BYTES` whose data is whole slices, with rows as wide as
/// the texture (no spare buffer width), that fit the shared depth surface.
/// Texels made opaque on decoding (`IGNORE_ALPHA`) and the smooth filter
/// (it changes texels) stay with the CPU.
pub fn can_unswizzle_on_gpu(texture: &TextureDescriptor, smooth: bool) -> bool {
    let (width, height) = (texture.width as u32, texture.height as u32);
    let bytes = width * height * 2;
    !smooth
        && GpuFormat::raw_16_bit(texture).is_some()
        && texture.swizzled != 0
        && texture.buffer_width == width
        && texture.flags & texture_flags::IGNORE_ALPHA == 0
        && width % 32 == 0
        && height % 8 == 0
        && width <= TARGET_WIDTH
        && height <= TARGET_HEIGHT
        && bytes >= BACKGROUND_MIN_BYTES
        && bytes % GPU_UNSWIZZLE_SLICE_BYTES == 0
        && texture::data_size(texture) == Some(bytes)
        && texture_level_count(texture) == 1
        && !super::wraps_vram_end(texture) // read through the lookup's copy
}
