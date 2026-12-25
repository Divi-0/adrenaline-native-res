//! Our GPU programs, embedded as compiled GXP binaries.
//!
//! The sources are `vita/shaders/*.cg` (Cg, the only language the Vita's
//! GPU takes); the NativeRes Shader Compiler app (shadercompiler/)
//! compiles them on the Vita, and the .gxp files go next to them. A changed
//! .gxp is picked up by the next build (`include_bytes!` tracks the file).
//!
//! Each program is a static named like its file (programs.rs registers them).
//!
//! The twins with the centre texels (nativeres_x_magnified_f,
//! core ge_grid.rs) are embedded as what differs from their plain programs and
//! from one of them (scripts/pack-magnified-twins.py), each unpacked when a draw first needs
//! it (`magnified_twin`).

use core::ffi::c_void;
use core::sync::atomic::{AtomicU32, Ordering};

use crate::{render_log, sys, SingleThreaded};

include!("../shaders/programs_pack.rs");

/// A program in the pack (`PACKED_PROGRAMS`, generated).
struct PackedProgram {
    /// The programs it is deflated with as the dictionary, the second behind
    /// the first: numbers in the pack, or behind PACKED_COUNT in
    /// EMBEDDED_WORDS (NO_WORDS: none). A twin's second one is its plain
    /// program.
    words: [u16; 2],
    /// Its size.
    bytes: u16,
    /// Where its deflated bytes end in the pack (they start where those of
    /// the program before end).
    end: u32,
}

const NO_WORDS: u16 = 0xFFFF;

/// The programs, deflated one by one (raw streams).
static PACK: &[u8] = include_bytes!("../shaders/programs.pak");

/// Programs unpacked so far (null: not yet; `NOT_MADE`: it failed, not tried
/// again), and the room for more: GXM keeps pointers into them, they are never
/// freed. Display thread only.
struct Unpacked {
    made: [*const u8; PACKED_COUNT],
    room: *mut u8,
    left: usize,
}

static UNPACKED: SingleThreaded<Unpacked> =
    SingleThreaded::new(Unpacked { made: [core::ptr::null(); PACKED_COUNT], room: core::ptr::null_mut(), left: 0 });

/// `Unpacked::made` of a program that couldn't be made: no memory, or an
/// entry of the pack that is not whole.
const NOT_MADE: *const u8 = 1 as *const u8;

/// The programs unpacked so far: their bytes, how many, how many failed, and
/// the longest time one took and those of a burst together (less than 10 ms
/// apart: a scene's first frame), in us. Debug renderstats `unpacked=`.
pub static UNPACKED_BYTES: AtomicU32 = AtomicU32::new(0);
pub static UNPACKED_COUNT: AtomicU32 = AtomicU32::new(0);
pub static UNPACK_FAILURES: AtomicU32 = AtomicU32::new(0);
pub static UNPACK_LONGEST_US: AtomicU32 = AtomicU32::new(0);
pub static UNPACK_BURST_US: AtomicU32 = AtomicU32::new(0);
/// The burst so far, and when it last unpacked one.
static BURST: SingleThreaded<(u32, u64)> = SingleThreaded::new((0, 0));

/// Memory taken at a time for unpacked programs (~1 KB a fragment program,
/// ~3.5 KB a vertex program).
const UNPACKED_ROOM_BYTES: usize = 16 * 1024;
/// Such blocks counted in the memory plan (a game with more takes more; the
/// most seen: God of War and Monster Hunter Freedom, 64 KB).
const PLANNED_ROOMS: usize = 4;

/// Memory plan (tools/memcheck.py): the unpacked programs.
#[no_mangle]
#[used]
pub static nativeres_plan_fixed_unpacked_programs: u32 = PLANNED_ROOMS as u32 * sys::pages(UNPACKED_ROOM_BYTES);

/// The program with number `words` (`PackedProgram::words`), if it is there.
fn words_start(words: u16) -> *const u8 {
    let place = words as usize;
    if place < PACKED_COUNT {
        // Safe: display thread only.
        unsafe { UNPACKED.get() }.made[place]
    } else {
        EMBEDDED_WORDS.get(place - PACKED_COUNT).map_or(core::ptr::null(), |program| program.as_ptr())
    }
}

/// The same as bytes, unpacked if need be; empty for NO_WORDS.
fn words_of(words: u16) -> Option<&'static [u8]> {
    let place = words as usize;
    if words == NO_WORDS {
        Some(&[])
    } else if place < PACKED_COUNT {
        let start = unpacked(place)?;
        // Safe: a whole program, unpacked and never freed.
        Some(unsafe { core::slice::from_raw_parts(start, PACKED_PROGRAMS[place].bytes as usize) })
    } else {
        EMBEDDED_WORDS.get(place - PACKED_COUNT).copied()
    }
}

fn magnified_place(program: *const crate::gxm::Program) -> Option<usize> {
    (MAGNIFIED_START..GETEXEL_START).find(|&place| words_start(PACKED_PROGRAMS[place].words[1]) == program as *const u8 && !program.is_null())
}

/// Whether program `program` has a twin with the centre
/// texels.
pub fn has_magnified_twin(program: *const crate::gxm::Program) -> bool {
    magnified_place(program).is_some()
}

/// The twin with the centre texels of program `program`,
/// unpacked on first use (display thread); None if it has none or there is
/// no memory.
pub fn magnified_twin(program: *const crate::gxm::Program) -> Option<*const crate::gxm::Program> {
    unpacked(magnified_place(program)?).map(|start| start as *const crate::gxm::Program)
}

/// The twin with the GE's bilinear filter (GE_SHORT) of program `program`, `magnified`: with the centre texels too; as
/// `magnified_twin`.
pub fn getexel_twin(program: *const crate::gxm::Program, magnified: bool) -> Option<*const crate::gxm::Program> {
    const TWINS: usize = (PACKED_COUNT - GETEXEL_START) / 2;
    let place = (GETEXEL_START..GETEXEL_START + TWINS).find(|&place| words_start(PACKED_PROGRAMS[place].words[1]) == program as *const u8 && !program.is_null())?;
    unpacked(place + if magnified { TWINS } else { 0 }).map(|start| start as *const crate::gxm::Program)
}

/// The packed program at `place` of the table, unpacked on first use (display
/// thread only: programs are made there); None if there is no memory.
fn unpacked(place: usize) -> Option<*const u8> {
    // Safe: display thread only.
    let made = unsafe { UNPACKED.get() }.made[place];
    if !made.is_null() {
        return (made != NOT_MADE).then_some(made);
    }
    let start = sys::now_us();
    let program = unpack(place);
    let end = sys::now_us();
    let us = (end - start) as u32;
    // Safe: display thread only.
    let burst = unsafe { BURST.get() };
    *burst = (us + if start - burst.1 < 10_000 { burst.0 } else { 0 }, end);
    UNPACK_LONGEST_US.fetch_max(us, Ordering::Relaxed);
    UNPACK_BURST_US.fetch_max(burst.0, Ordering::Relaxed);
    if program.is_none() {
        render_log::line(format_args!("program {place}: not unpacked\n"));
        UNPACK_FAILURES.fetch_add(1, Ordering::Relaxed);
        // Safe: display thread only.
        unsafe { UNPACKED.get() }.made[place] = NOT_MADE;
    }
    program
}

#[cold]
#[inline(never)]
fn unpack(place: usize) -> Option<*const u8> {
    use miniz_oxide::inflate::core::{decompress, inflate_flags, DecompressorOxide};
    let program = &PACKED_PROGRAMS[place];
    let (first, second) = (words_of(program.words[0])?, words_of(program.words[1])?);
    let start = if place == 0 { 0 } else { PACKED_PROGRAMS[place - 1].end as usize };
    let packed = PACK.get(start..program.end as usize)?;
    let (words, bytes) = (first.len() + second.len(), program.bytes as usize);
    let block = |name: &'static [u8], bytes: usize| -> Option<(sys::SceUID, *mut u8)> {
        let mut place: *mut c_void = core::ptr::null_mut();
        // Safe: plain system calls; the block is ours.
        unsafe {
            let uid = sys::alloc_block(name.as_ptr(), sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, sys::pages(bytes), core::ptr::null_mut());
            (uid >= 0 && sys::sceKernelGetMemBlockBase(uid, &mut place) >= 0).then_some((uid, place as *mut u8))
        }
    };
    // Safe: display thread only; the calls above are done with it.
    let programs = unsafe { UNPACKED.get() };
    let needed = bytes.next_multiple_of(16);
    if programs.left < needed {
        let (_, room) = block(b"NativeResPrograms\0", UNPACKED_ROOM_BYTES.max(needed))?;
        (programs.room, programs.left) = (room, UNPACKED_ROOM_BYTES.max(needed));
    }
    // The inflater's state, the dictionary, then the program behind it: in a
    // block of their own for this once (no room for them on the stack).
    let state_bytes = core::mem::size_of::<DecompressorOxide>().next_multiple_of(16);
    let (work, base) = block(b"NativeResInflate\0", state_bytes + words + bytes)?;
    // Safe: the two blocks just made have room for what is written.
    unsafe {
        let state = base as *mut DecompressorOxide;
        state.write(DecompressorOxide::new());
        let output = core::slice::from_raw_parts_mut(base.add(state_bytes), words + bytes);
        output[..first.len()].copy_from_slice(first);
        output[first.len()..words].copy_from_slice(second);
        let (_, _, written) = decompress(&mut *state, packed, output, words, inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF);
        let whole = written == bytes;
        if whole {
            core::ptr::copy_nonoverlapping(output.as_ptr().add(words), programs.room, bytes);
            programs.made[place] = programs.room;
            programs.room = programs.room.add(needed);
            programs.left -= needed;
            UNPACKED_BYTES.fetch_add(needed as u32, Ordering::Relaxed);
            UNPACKED_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        sys::free_block(work);
        whole.then_some(programs.made[place])
    }
}

/// A program carried in the pack, by its place there: `start` unpacks it on
/// first use (display thread), null if there is no memory for it
/// (basic_programs `register` refuses that).
pub struct Packed(u16);

impl Program for Packed {
    fn start(&self) -> *const u8 {
        unpacked(self.0 as usize).unwrap_or(core::ptr::null())
    }
}

/// A compiled program. GXM needs programs 16-byte aligned.
#[repr(C, align(16))]
pub struct Gxp<const BYTES: usize>(pub [u8; BYTES]);

impl<const BYTES: usize> Gxp<BYTES> {
    /// Its size; 0: an empty file stands for a program not compiled yet.
    pub const fn bytes(&self) -> usize {
        BYTES
    }
}

/// Something basic_programs::gxp can hand to GXM.
pub trait Program {
    /// The GXP's first byte.
    fn start(&self) -> *const u8;
}

impl<const BYTES: usize> Program for Gxp<BYTES> {
    fn start(&self) -> *const u8 {
        self.0.as_ptr()
    }
}

/// Embeds `shaders/<name>.gxp` as the static `<name>`.
macro_rules! embed_gxp {
    ($name:ident) => {
        #[allow(non_upper_case_globals)]
        pub static $name: Gxp<{ include_bytes!(concat!("../shaders/", stringify!($name), ".gxp")).len() }> =
            Gxp(*include_bytes!(concat!("../shaders/", stringify!($name), ".gxp")));
    };
}

/// `embed_gxp` for a program carried in the pack (scripts/pack-programs.py).
macro_rules! embed_packed {
    ($name:ident) => {
        #[allow(non_upper_case_globals)]
        pub static $name: Packed = Packed(packed_place::$name);
    };
}

// Through-mode (2D) and CPU-transformed draws: position with w, texture
// coordinates, colour and fog per vertex.
embed_gxp!(nativeres_textured_v);
embed_gxp!(nativeres_textured_f);
// The same without fog and specular (most 2D draws): a third of the work.
embed_gxp!(nativeres_textured_flat_f);
// The flat one for the GE's source factor 2 x source alpha.
embed_gxp!(nativeres_textured_double_f);
// The flat one for draws of one vertex colour: half the work again.
embed_gxp!(nativeres_textured_const_f);
// The same with the PSP's alpha test (discard).
embed_gxp!(nativeres_textured_test_f);
// With the GE's alpha-test mask.
embed_packed!(nativeres_textured_testmask_f);
// Grey FIX B blending through the alpha, without and with the alpha test.
embed_gxp!(nativeres_textured_fix_f);
embed_gxp!(nativeres_textured_test_fix_f);
// One stencil value as the alpha, without blending.
embed_packed!(nativeres_textured_stencil_f);
// Both with the GE's bilinear filter, for draws reading our targets.
embed_packed!(nativeres_textured_ge_f);
embed_packed!(nativeres_textured_fix_ge_f);
// SLOPE_LOD siblings of the textured, BLEND_FIX, alpha-test and flat
// programs (setting `slopemip`): the GE's slope level mode per pixel.
embed_packed!(nativeres_textured_slope_f);
embed_packed!(nativeres_textured_fix_slope_f);
embed_packed!(nativeres_textured_test_slope_f);
embed_packed!(nativeres_textured_test_fix_slope_f);
embed_packed!(nativeres_textured_test_snap_f);
embed_packed!(nativeres_textured_test_fix_snap_f);
embed_packed!(nativeres_textured_read_normalwidekeepsnap_f);
embed_packed!(nativeres_textured_read_normalwidekeeptestsnap_f);
embed_packed!(nativeres_textured_read_normalwidekeepnofogsnap_f);
embed_packed!(nativeres_textured_read_normalwidekeepnofogtestsnap_f);
embed_gxp!(nativeres_textured_read_addwidekeepsnap_f);
embed_packed!(nativeres_textured_read_addwidekeeptestsnap_f);
embed_packed!(nativeres_textured_read_addwidekeepnofogsnap_f);
embed_packed!(nativeres_textured_read_addwidekeepnofogtestsnap_f);
embed_packed!(nativeres_textured_read_fixbwidekeepsnap_f);
// 8-bit targets: the normal and additive blends that write the draw's
// stencil value (READ_STENCIL), without and with the alpha test.
embed_packed!(nativeres_textured_read_normalwidestencil_f);
embed_packed!(nativeres_textured_read_normalwidestenciltest_f);
embed_packed!(nativeres_textured_read_addwidestencil_f);
embed_packed!(nativeres_textured_read_addwidestenciltest_f);
// ... and without the fog step (draws whose fog changes nothing, core fog_proof.rs).
embed_packed!(nativeres_textured_read_normalwidestencilnofog_f);
embed_packed!(nativeres_textured_read_normalwidestencilnofogtest_f);
embed_packed!(nativeres_textured_read_addwidestencilnofog_f);
embed_packed!(nativeres_textured_read_addwidestencilnofogtest_f);
// The stencil tested and written (core frame.rs `wide_stencil_mark_variant`).
embed_packed!(nativeres_textured_read_normalwidemark_f);
embed_packed!(nativeres_textured_read_addwidemarknofog_f);
// The 8-bit targets' normal blend with the stencil test, the stencil kept
// (core frame.rs `wide_stencil_test_variant`).
embed_packed!(nativeres_textured_read_normalwidestest_f);
embed_packed!(nativeres_textured_read_normalwidestesttest_f);
embed_packed!(nativeres_textured_read_normalwidestestnofog_f);
embed_packed!(nativeres_textured_read_normalwidestestnofogtest_f);
embed_packed!(nativeres_textured_read_snap_f);
// ... and of the 5551 normal and off ways (frame-read programs below).
embed_packed!(nativeres_textured_read_normalsnap_f);
embed_packed!(nativeres_textured_read_normaltestsnap_f);
embed_packed!(nativeres_textured_read_normalkeepsnap_f);
embed_packed!(nativeres_textured_read_normalkeeptestsnap_f);
embed_packed!(nativeres_textured_read_normaldithersnap_f);
embed_packed!(nativeres_textured_read_normaltestdithersnap_f);
embed_packed!(nativeres_textured_read_normalkeepdithersnap_f);
embed_gxp!(nativeres_textured_read_normalkeeptestdithersnap_f);
embed_packed!(nativeres_textured_read_offsnap_f);
embed_packed!(nativeres_textured_read_offtestsnap_f);
embed_packed!(nativeres_textured_read_offdithersnap_f);
embed_packed!(nativeres_textured_read_offtestdithersnap_f);
// ... and of the fogless 565 normal and off ways, for draws sampled at the
// PSP pixel's centre only (SNAP_CENTRE).
embed_packed!(nativeres_textured_read_normal565nofogcentre_f);
embed_packed!(nativeres_textured_read_normal565nofogdithercentre_f);
embed_packed!(nativeres_textured_read_normal565nofogtestcentre_f);
embed_packed!(nativeres_textured_read_off565nofogcentre_f);
embed_packed!(nativeres_textured_read_off565nofogdithercentre_f);
embed_packed!(nativeres_textured_read_off565nofogtestcentre_f);
// ... and the shorter ones of the 5551 ways Phantasy Star Portable's upright
// layers take, fogless (SNAP_SHORT; programs.rs `short_snap_program`).
embed_packed!(nativeres_textured_read_normaltestcentreshort_f);
embed_packed!(nativeres_textured_read_normaltestdithercentreshort_f);
embed_packed!(nativeres_textured_read_addtestcentreshort_f);
embed_packed!(nativeres_textured_read_addtestdithercentreshort_f);
embed_packed!(nativeres_textured_read_offsnapshort_f);
embed_packed!(nativeres_textured_flat_slope_f);
// Draws into the PSP's 16-bit framebuffers: frame-read programs that blend
// themselves and cut the colour as the GE does (textured and untextured).
embed_packed!(nativeres_textured_read_f);
embed_packed!(nativeres_color_read_f);
// Their fast variants for 5551 targets (one blend each; the keep ones
// leave the target's alpha; "off" reads no frame).
// Their fast variants for 565 targets (green cut to 6 bits, READ_565).
// (textured, without fog: NO_FOG)
embed_packed!(nativeres_textured_read_normal565nofog_f);
embed_packed!(nativeres_textured_read_normal565nofogtest_f);
embed_packed!(nativeres_textured_read_normal565nofogdither_f);
embed_packed!(nativeres_textured_read_normal565nofogtestdither_f);
embed_packed!(nativeres_textured_read_add565nofog_f);
embed_packed!(nativeres_textured_read_add565nofogtest_f);
embed_packed!(nativeres_textured_read_add565nofogdither_f);
embed_packed!(nativeres_textured_read_add565nofogtestdither_f);
embed_packed!(nativeres_textured_read_off565nofog_f);
embed_packed!(nativeres_textured_read_off565nofogtest_f);
embed_packed!(nativeres_textured_read_off565nofogdither_f);
embed_packed!(nativeres_textured_read_off565nofogtestdither_f);
embed_packed!(nativeres_color_read_normal565_f);
embed_packed!(nativeres_color_read_normal565dither_f);
embed_packed!(nativeres_color_read_add565_f);
embed_packed!(nativeres_color_read_add565dither_f);
embed_packed!(nativeres_color_read_off565_f);
embed_packed!(nativeres_color_read_off565dither_f);
embed_packed!(nativeres_color_read_invisible565_f);
embed_packed!(nativeres_color_read_invisible565dither_f);
// One, one, add, textured 565 undithered without fog (ReadWay::One).
embed_packed!(nativeres_textured_read_one565nofog_f);
// The larger of colour and target, for the same draws (ReadWay::Max).
embed_packed!(nativeres_textured_read_max565nofog_f);
// The normal and off ways with the separate specular colour
// (ReadWay::NormalSpecular, OffSpecular).
embed_packed!(nativeres_textured_read_normalspec565nofog_f);
embed_packed!(nativeres_textured_read_normalspec565nofogtest_f);
embed_packed!(nativeres_textured_read_offspec565nofog_f);
embed_packed!(nativeres_textured_read_offspec565nofogtest_f);
// One, one, reverse subtract, untextured 565 undithered (ReadWay::Subtract).
embed_packed!(nativeres_color_read_subtract565_f);
embed_packed!(nativeres_textured_read_normal565_f);
embed_packed!(nativeres_textured_read_normal565test_f);
embed_packed!(nativeres_textured_read_normal565dither_f);
embed_packed!(nativeres_textured_read_normal565testdither_f);
embed_packed!(nativeres_textured_read_add565_f);
embed_packed!(nativeres_textured_read_add565test_f);
embed_gxp!(nativeres_textured_read_add565dither_f);
embed_gxp!(nativeres_textured_read_add565testdither_f);
embed_packed!(nativeres_textured_read_off565_f);
embed_packed!(nativeres_textured_read_off565test_f);
embed_packed!(nativeres_textured_read_off565dither_f);
embed_packed!(nativeres_textured_read_off565testdither_f);
embed_packed!(nativeres_textured_read_normal_f);
embed_packed!(nativeres_textured_read_normalkeep_f);
embed_packed!(nativeres_textured_read_add_f);
embed_packed!(nativeres_textured_read_addkeep_f);
embed_packed!(nativeres_textured_read_off_f);
// With the alpha test.
embed_packed!(nativeres_textured_read_normaltest_f);
embed_gxp!(nativeres_textured_read_normalkeeptest_f);
embed_packed!(nativeres_textured_read_addtest_f);
embed_packed!(nativeres_textured_read_addkeeptest_f);
embed_packed!(nativeres_textured_read_offtest_f);
embed_packed!(nativeres_color_read_normal_f);
embed_gxp!(nativeres_color_read_normalkeep_f);
embed_packed!(nativeres_color_read_add_f);
embed_packed!(nativeres_color_read_addkeep_f);
embed_packed!(nativeres_color_read_off_f);
// With the GE's dither (READ_DITHER).
embed_packed!(nativeres_textured_read_normaldither_f);
embed_packed!(nativeres_textured_read_normalkeepdither_f);
embed_packed!(nativeres_textured_read_adddither_f);
embed_packed!(nativeres_textured_read_addkeepdither_f);
embed_packed!(nativeres_textured_read_offdither_f);
embed_packed!(nativeres_textured_read_normaltestdither_f);
embed_packed!(nativeres_textured_read_normalkeeptestdither_f);
embed_packed!(nativeres_textured_read_addtestdither_f);
embed_packed!(nativeres_textured_read_addkeeptestdither_f);
embed_packed!(nativeres_textured_read_offtestdither_f);
embed_gxp!(nativeres_color_read_normaldither_f);
embed_packed!(nativeres_color_read_normalkeepdither_f);
embed_packed!(nativeres_color_read_adddither_f);
embed_packed!(nativeres_color_read_addkeepdither_f);
embed_packed!(nativeres_color_read_offdither_f);
// Untextured normal blends of alpha 0 (core frame.rs `ReadWay::Invisible`):
// the target dithered and cut again, alpha written or kept, undithered and
// dithered.
embed_packed!(nativeres_color_read_invisible_f);
embed_packed!(nativeres_color_read_invisiblekeep_f);
embed_packed!(nativeres_color_read_invisibledither_f);
embed_packed!(nativeres_color_read_invisiblekeepdither_f);
// Untextured dithered 5551 normal blends of a white source with low alphas
// (core frame.rs `ReadWay::NormalWhite`).
embed_packed!(nativeres_color_read_normalwhitedither_f);
embed_packed!(nativeres_color_read_normalwhitekeepdither_f);
// Textured 5551 draws without fog (core frame.rs `SHORT_5551`).
embed_packed!(nativeres_textured_read_normalnofog_f);
embed_packed!(nativeres_textured_read_offnofog_f);
embed_packed!(nativeres_textured_read_offnofogdither_f);
embed_packed!(nativeres_textured_read_normalnofogtest_f);
embed_packed!(nativeres_textured_read_normalnofogtestdither_f);
embed_packed!(nativeres_textured_read_addnofogtest_f);
embed_packed!(nativeres_textured_read_addnofogtestdither_f);
embed_packed!(nativeres_textured_read_addwhitedither_f);
// 8-bit targets (core frame.rs `wide_variant`): the GE's normal / additive
// blend without a cut, the target's alpha kept.
embed_packed!(nativeres_textured_read_normalwidekeep_f);
embed_gxp!(nativeres_textured_read_normalwidekeeptest_f);
embed_packed!(nativeres_textured_read_normalwidekeepnofog_f);
embed_packed!(nativeres_textured_read_normalwidekeepnofogtest_f);
embed_packed!(nativeres_color_read_normalwidekeep_f);
// Its sibling for triangles of one color each (ReadWay::NormalFlat).
embed_gxp!(nativeres_color_read_normalflatwidekeep_f);
embed_packed!(nativeres_textured_read_addwidekeep_f);
embed_packed!(nativeres_textured_read_addwidekeeptest_f);
embed_packed!(nativeres_textured_read_addwidekeepnofog_f);
embed_packed!(nativeres_textured_read_addwidekeepnofogtest_f);
embed_packed!(nativeres_color_read_addwidekeep_f);
// FIX B onto 8-bit targets with the stencil test (ReadWay::FixB).
embed_packed!(nativeres_textured_read_fixbwidekeep_f);
// Decoded vertices in model space: the GPU transforms and lights them.
embed_gxp!(nativeres_3d_v);
// Raw PSP vertices, read by the GPU as the game wrote them: with up to
// eight bones and lights, one and up to four bones without lights, one bone
// with lights, up to four bones with lights, the last two for flat light
// sets (programs.rs `RawVariant::Lit1Flat`), and sprites (two corners per
// rectangle).
embed_gxp!(nativeres_raw_v);
embed_packed!(nativeres_raw_plain_v);
embed_packed!(nativeres_raw_plain4_v);
embed_packed!(nativeres_raw_lit1_v);
embed_packed!(nativeres_raw_lit4_v);
embed_packed!(nativeres_raw_lit1flat_v);
embed_packed!(nativeres_raw_lit4flat_v);
// The lit ones for light sets with point lights (generic colour only).
embed_packed!(nativeres_raw_lit1point_v);
embed_packed!(nativeres_raw_lit4point_v);
// Texture coordinates from the normal (programs.rs `RawVariant::NormalTexgen`).
embed_packed!(nativeres_raw_normaltexgen_v);
// Each of those six with the vertex colour format fixed (programs.rs
// `RawColor`): without colour (the material), 5650, 5551, 4444, 8888.
embed_packed!(nativeres_raw_plain_none_v);
embed_packed!(nativeres_raw_plain_5650_v);
embed_packed!(nativeres_raw_plain_5551_v);
embed_packed!(nativeres_raw_plain_4444_v);
embed_packed!(nativeres_raw_plain_8888_v);
embed_packed!(nativeres_raw_plain4_none_v);
embed_gxp!(nativeres_raw_plain4_5650_v);
embed_packed!(nativeres_raw_plain4_5551_v);
embed_packed!(nativeres_raw_plain4_4444_v);
embed_packed!(nativeres_raw_plain4_8888_v);
embed_packed!(nativeres_raw_lit1_none_v);
embed_packed!(nativeres_raw_lit1_5650_v);
embed_packed!(nativeres_raw_lit1_5551_v);
embed_packed!(nativeres_raw_lit1_4444_v);
embed_packed!(nativeres_raw_lit1_8888_v);
embed_packed!(nativeres_raw_lit4_none_v);
embed_packed!(nativeres_raw_lit4_5650_v);
embed_packed!(nativeres_raw_lit4_5551_v);
embed_packed!(nativeres_raw_lit4_4444_v);
embed_packed!(nativeres_raw_lit4_8888_v);
embed_packed!(nativeres_raw_lit1flat_none_v);
embed_gxp!(nativeres_raw_lit1flat_5650_v);
embed_packed!(nativeres_raw_lit1flat_5551_v);
embed_packed!(nativeres_raw_lit1flat_4444_v);
embed_packed!(nativeres_raw_lit1flat_8888_v);
embed_packed!(nativeres_raw_lit4flat_none_v);
embed_gxp!(nativeres_raw_lit4flat_5650_v);
embed_packed!(nativeres_raw_lit4flat_5551_v);
embed_packed!(nativeres_raw_lit4flat_4444_v);
embed_packed!(nativeres_raw_lit4flat_8888_v);
embed_packed!(nativeres_raw_sprite_v);
// Raw sprites added onto 565 targets (ReadWay::SpriteAdd): the vertex program
// that works out the fragment program's factors, and that one (alpha-tested).
embed_packed!(nativeres_raw_sprite_factors_v);
embed_packed!(nativeres_sprite_add565test_f);
// The basic programs (basic_programs.rs): untextured draws and clears;
// full-screen quads and textured draws without our textured program.
embed_packed!(nativeres_color_v);
embed_gxp!(nativeres_color_f);
// The color handed on: opaque draws of one color per triangle (core flat_color).
embed_gxp!(nativeres_color_plain_f);
embed_packed!(nativeres_texture_v);
embed_gxp!(nativeres_texture_tint_f);
// The screen's depth into an off-screen scene that shares it (targets.rs
// `fill_screen_depth`).
embed_packed!(nativeres_depthfill_f);
