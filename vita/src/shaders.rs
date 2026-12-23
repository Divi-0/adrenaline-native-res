//! Our GPU programs, embedded as compiled GXP binaries.
//!
//! The sources are `vita/shaders/*.cg` (Cg, the only language the Vita's
//! GPU takes); the NativeRes Shader Compiler app (shadercompiler/)
//! compiles them on the Vita, and the .gxp files go next to them. A changed
//! .gxp is picked up by the next build (`include_bytes!` tracks the file).
//!
//! Each program is a static named like its file (programs.rs registers them).
//! The programs the PSP's whole-unit depth changes come as twins (`Twin`):
//! the normal one and the `_pspdepth_` one, which writes the PSP depth;
//! which of the two a game gets goes by
//! its title ID (core game_quirks.rs). draw.rs keeps one program set per
//! kind (programs are registered once and never released) and switches
//! between them when the game changes (`Draws::choose_programs`).
//!
//! The PSP-depth twins are embedded zlib-compressed as one pack
//! (scripts/pack-depth-twins.py) and unpacked only when a game needs them
//! (`load_depth_pack`): ~64 KB instead of ~250 KB in every other game.
//!
//! The normal set's twins with the centre texels (nativeres_x_magnified_f,
//! core ge_grid.rs) are embedded as what differs from their plain programs and
//! from one of them (scripts/pack-magnified-twins.py), each unpacked when a draw first needs
//! it (`magnified_twin`).

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::{render_log, sys, SingleThreaded};

include!("../shaders/psp_depth_pack.rs");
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

/// Whether the normal set's program `program` has a twin with the centre
/// texels.
pub fn has_magnified_twin(program: *const crate::gxm::Program) -> bool {
    magnified_place(program).is_some()
}

/// The twin with the centre texels of the normal set's program `program`,
/// unpacked on first use (display thread); None if it has none or there is
/// no memory.
pub fn magnified_twin(program: *const crate::gxm::Program) -> Option<*const crate::gxm::Program> {
    unpacked(magnified_place(program)?).map(|start| start as *const crate::gxm::Program)
}

/// The twin with the GE's bilinear filter (GE_SHORT) of the normal set's
/// program `program`, `magnified`: with the centre texels too; as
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

/// A program and its PSP-depth twin (scripts/shader-variants.sh `twins`):
/// the twin by name from the unpacked depth pack (`load_depth_pack`, which made sure
/// every twin is there before `set_psp_depth` turns them on).
#[repr(C)]
pub struct Twin<B: Program> {
    pub base: B,
    /// The twin's name (its stem, e.g. b"nativeres_raw_pspdepth_v").
    pub depth: &'static [u8],
}

impl<B: Program> Program for Twin<B> {
    fn start(&self) -> *const u8 {
        if psp_depth() {
            depth_program(self.depth).unwrap_or(self.base.start())
        } else {
            self.base.start()
        }
    }
}

/// The PSP-depth twins' pack, zlib-compressed.
static DEPTH_PACK_PACKED: &[u8] = include_bytes!("../shaders/pspdepth.pak.z");
const DEPTH_PACK_NAME_BYTES: usize = 64;
const DEPTH_PACK_ENTRY_BYTES: usize = DEPTH_PACK_NAME_BYTES + 8;

/// Memory plan (tools/memcheck.py): the unpacked pack (and the inflater's
/// state), for PSP-depth games only.
#[no_mangle]
#[used]
pub static nativeres_plan_optin_psp_depth_pack: u32 = sys::pages(DEPTH_PACK_BLOCK_BYTES);

/// The unpacked pack, then the inflater's state (in the same block, freed
/// with it: no room for it on the stack).
const DEPTH_PACK_STATE_OFFSET: usize = DEPTH_PACK_BYTES.next_multiple_of(16);
const DEPTH_PACK_BLOCK_BYTES: usize = DEPTH_PACK_STATE_OFFSET + core::mem::size_of::<miniz_oxide::inflate::core::DecompressorOxide>();

/// The depth pack once unpacked and checked (never freed: GXM keeps
/// pointers into it); None before (or if it couldn't be read).
static DEPTH_PACK: SingleThreaded<Option<&'static [u8]>> = SingleThreaded::new(None);

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn fnv1a(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811C_9DC5u32, |hash, &byte| (hash ^ byte as u32).wrapping_mul(0x0100_0193))
}

/// The twin `name` in the loaded pack.
fn depth_program(name: &[u8]) -> Option<*const u8> {
    // Safe: display thread only (programs are made there).
    let pack = unsafe { *DEPTH_PACK.get() }?;
    (0..DEPTH_PACK_COUNT).find_map(|i| {
        let entry = 16 + i * DEPTH_PACK_ENTRY_BYTES;
        let stored = &pack[entry..entry + DEPTH_PACK_NAME_BYTES];
        let length = stored.iter().position(|&byte| byte == 0).unwrap_or(DEPTH_PACK_NAME_BYTES);
        (&stored[..length] == name).then(|| pack[word(pack, entry + DEPTH_PACK_NAME_BYTES) as usize..].as_ptr())
    })
}

/// The GE_WIDE twin (nativeres_x_pspwide_f) of the pack's program
/// `program` (a nativeres_x_pspdepth_f: GE_FILTER fragment programs only),
/// for drawing wide textures (core `GpuFormat::Wide16`);
/// None for any other program, or before the pack is loaded.
pub fn wide_twin(program: *const crate::gxm::Program) -> Option<*const crate::gxm::Program> {
    filter_twin(program, b"_pspwide_")
}

/// The GE_GATHER twin (nativeres_x_pspgather_f) of the pack's program
/// `program`, as `wide_twin`: the GE's filter from one gather of the texture
/// as it is.
pub fn gather_twin(program: *const crate::gxm::Program) -> Option<*const crate::gxm::Program> {
    filter_twin(program, b"_pspgather_")
}

/// The SKIP_CLEAR twin of the pack's program `program` (a
/// nativeres_x_pspgather_f whose stem is marked SKIP in
/// psp_depth_twins.txt): nativeres_x_pspgatherskip_f, the same program that
/// first ends the fragments whose texels are all transparent (core
/// shown_texels). None for any other program. (The GE_WIDE ones draw copies
/// of our targets, which have no such picture.)
pub fn skip_twin(program: *const crate::gxm::Program) -> Option<*const crate::gxm::Program> {
    renamed_twin(program, b"_pspgather_", b"_pspgatherskip_")
}

/// The twin WITHOUT the PSP depth of the pack's program `program` (a
/// nativeres_x_pspdepth_f, _pspwide_f or _pspgather_f whose stem is marked
/// NO_DEPTH, or NO_DEPTH_GATHER for the last, in psp_depth_twins.txt):
/// nativeres_x_nodepth_f, _nodepthwide_f, _nodepthgather_f, the same program
/// without the depth output, for draws without depth test. None for any other
/// program.
pub fn nodepth_twin(program: *const crate::gxm::Program) -> Option<*const crate::gxm::Program> {
    const FORMS: [(&[u8], &[u8]); 3] =
        [(b"_pspdepth_", b"_nodepth_"), (b"_pspwide_", b"_nodepthwide_"), (b"_pspgather_", b"_nodepthgather_")];
    FORMS.iter().find_map(|(from, to)| renamed_twin(program, from, to))
}

/// The TEXEL_SNAP twin WITHOUT the PSP depth of the pack's program `program`
/// (a nativeres_x_pspdepth_f whose stem is marked SNAP in
/// psp_depth_twins.txt): nativeres_x_nodepthsnap_f, the same uniforms (the
/// GE filter's uTexSize carries the triangle's offset), for draws on the
/// texel grid without depth test. None for any other program.
pub fn snap_twin(program: *const crate::gxm::Program) -> Option<*const crate::gxm::Program> {
    renamed_twin(program, b"_pspdepth_", b"_nodepthsnap_")
}

/// The pack's program named as `program` (a nativeres_x_pspdepth_f) with
/// `twin` in place of "_pspdepth_".
fn filter_twin(program: *const crate::gxm::Program, twin: &[u8]) -> Option<*const crate::gxm::Program> {
    renamed_twin(program, b"_pspdepth_", twin)
}

/// The pack's program named as `program` with `twin` in place of `part`
/// (None if `program` is not in the pack, its name has no `part`, or the
/// pack has no program of the new name).
fn renamed_twin(program: *const crate::gxm::Program, part: &[u8], twin: &[u8]) -> Option<*const crate::gxm::Program> {
    // Safe: display thread only (programs are made there).
    let pack = unsafe { *DEPTH_PACK.get() }?;
    let name = (0..DEPTH_PACK_COUNT).find_map(|i| {
        let entry = 16 + i * DEPTH_PACK_ENTRY_BYTES;
        let at = word(pack, entry + DEPTH_PACK_NAME_BYTES) as usize;
        (pack[at..].as_ptr() as *const crate::gxm::Program == program).then(|| {
            let stored = &pack[entry..entry + DEPTH_PACK_NAME_BYTES];
            &stored[..stored.iter().position(|&byte| byte == 0).unwrap_or(DEPTH_PACK_NAME_BYTES)]
        })
    })?;
    let at = name.windows(part.len()).position(|window| window == part)?;
    let mut twin_name = [0u8; DEPTH_PACK_NAME_BYTES];
    let length = name.len() - part.len() + twin.len();
    if length > twin_name.len() {
        return None;
    }
    twin_name[..at].copy_from_slice(&name[..at]);
    twin_name[at..at + twin.len()].copy_from_slice(twin);
    twin_name[at + twin.len()..length].copy_from_slice(&name[at + part.len()..]);
    depth_program(&twin_name[..length]).map(|start| start as *const crate::gxm::Program)
}

/// True once the loaded pack has the GE_WIDE twins (pspdepth.pak.z built
/// with them).
pub fn has_wide_twins() -> bool {
    depth_program(b"nativeres_textured_pspwide_f").is_some()
}

/// Unpacks the pack (display thread, once: the first PSP-depth game) and
/// checks it (size, hash). False if that fails (no memory): the float
/// programs stay then.
pub fn load_depth_pack() -> bool {
    // Safe: display thread only.
    let slot = unsafe { DEPTH_PACK.get() };
    if slot.is_some() {
        return true;
    }
    let bytes = DEPTH_PACK_BYTES;
    // Safe: plain system calls; the block is ours, freed if the file is wrong.
    unsafe {
        let block = sys::alloc_block(
            b"NativeResDepthPack\0".as_ptr(),
            sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW,
            sys::pages(DEPTH_PACK_BLOCK_BYTES),
            core::ptr::null_mut(),
        );
        if block < 0 {
            render_log::line(format_args!("depth pack: no memory ({bytes} bytes)\n"));
            return false;
        }
        let mut base: *mut c_void = core::ptr::null_mut();
        sys::sceKernelGetMemBlockBase(block, &mut base);
        use miniz_oxide::inflate::core::{decompress, inflate_flags, DecompressorOxide};
        let state = (base as *mut u8).add(DEPTH_PACK_STATE_OFFSET) as *mut DecompressorOxide;
        state.write(DecompressorOxide::new());
        let output = core::slice::from_raw_parts_mut(base as *mut u8, bytes);
        let flags = inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER | inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
        let (_, _, read) = decompress(&mut *state, DEPTH_PACK_PACKED, output, 0, flags);
        let pack = core::slice::from_raw_parts(base as *const u8, bytes);
        let fits = read == bytes
            && &pack[..4] == b"NRDP"
            && word(pack, 4) == 1
            && word(pack, 8) as usize == DEPTH_PACK_COUNT
            && word(pack, 12) == DEPTH_PACK_HASH
            && fnv1a(&pack[16..]) == DEPTH_PACK_HASH;
        if !fits {
            render_log::line(format_args!("depth pack: unpacked {read} of {bytes} bytes or wrong hash\n"));
            sys::free_block(block);
            return false;
        }
        *slot = Some(pack);
        render_log::line(format_args!("depth pack: {DEPTH_PACK_COUNT} programs, {bytes} bytes\n"));
        true
    }
}

/// Whether the program set in use is the PSP-depth one (`Twin` hands out
/// that twin). Changed only by the display thread, together with the set
/// (draw.rs `Draws::choose_programs`), so a set never mixes the two kinds.
static PSP_DEPTH: AtomicBool = AtomicBool::new(false);

/// Whether the programs in use write the PSP's whole-unit depth.
pub fn psp_depth() -> bool {
    PSP_DEPTH.load(Ordering::Relaxed)
}

/// draw.rs `Draws::choose_programs`, display thread only, with the set
/// switched: from now on `Twin`s hand out that kind.
pub fn set_psp_depth(on: bool) {
    PSP_DEPTH.store(on, Ordering::Relaxed);
}

/// Whether the running game wants the PSP-depth programs (core
/// `game_quirks::psp_depth`), and its title ID: the one our PSP plugin read
/// from the disc (capture::GAME_TITLE), else Adrenaline's (empty for games
/// started by title ID). The PSP's own menu and a game whose ID isn't known
/// (yet): no.
pub fn game_wants_psp_depth() -> (bool, [u8; crate::adrenaline::TITLE_ID_BYTES]) {
    if crate::adrenaline::xmb() {
        return (false, [0; crate::adrenaline::TITLE_ID_BYTES]);
    }
    let words = [crate::capture::GAME_TITLE[0].load(Ordering::Relaxed), crate::capture::GAME_TITLE[1].load(Ordering::Relaxed)];
    let title = match nativeres_core::event_ring::unpack_title_id(words) {
        Some(disc) => {
            let mut title = [0u8; crate::adrenaline::TITLE_ID_BYTES];
            title[..disc.len()].copy_from_slice(&disc);
            title
        }
        None => crate::adrenaline::title_id(),
    };
    (nativeres_core::game_quirks::psp_depth(&title), title)
}

/// A title ID as text.
pub fn title_text(title: &[u8]) -> &str {
    let length = title.iter().position(|&byte| byte == 0).unwrap_or(title.len());
    core::str::from_utf8(&title[..length]).unwrap_or("?")
}

/// Embeds `shaders/<name>.gxp` as the static `<name>`.
macro_rules! embed_gxp {
    ($name:ident) => {
        #[allow(non_upper_case_globals)]
        pub static $name: Gxp<{ include_bytes!(concat!("../shaders/", stringify!($name), ".gxp")).len() }> =
            Gxp(*include_bytes!(concat!("../shaders/", stringify!($name), ".gxp")));
    };
}

/// Embeds `shaders/<name>.gxp` as the `Twin` static `<name>`, its PSP-depth
/// twin `<depth>` named (from the depth pack).
macro_rules! embed_twin {
    ($name:ident, $depth:ident) => {
        #[allow(non_upper_case_globals)]
        pub static $name: Twin<Gxp<{ include_bytes!(concat!("../shaders/", stringify!($name), ".gxp")).len() }>> = Twin {
            base: Gxp(*include_bytes!(concat!("../shaders/", stringify!($name), ".gxp"))),
            depth: stringify!($depth).as_bytes(),
        };
    };
}

/// `embed_gxp` for a program carried in the pack (scripts/pack-programs.py).
macro_rules! embed_packed {
    ($name:ident) => {
        #[allow(non_upper_case_globals)]
        pub static $name: Packed = Packed(packed_place::$name);
    };
}

/// `embed_twin` for a program carried in the pack.
macro_rules! embed_packed_twin {
    ($name:ident, $depth:ident) => {
        #[allow(non_upper_case_globals)]
        pub static $name: Twin<Packed> = Twin { base: Packed(packed_place::$name), depth: stringify!($depth).as_bytes() };
    };
}

// Through-mode (2D) and CPU-transformed draws: position with w, texture
// coordinates, colour and fog per vertex.
embed_twin!(nativeres_textured_v, nativeres_textured_pspdepth_v);
embed_twin!(nativeres_textured_f, nativeres_textured_pspdepth_f);
// The same without fog and specular (most 2D draws): a third of the work.
embed_twin!(nativeres_textured_flat_f, nativeres_textured_flat_pspdepth_f);
// The flat one for the GE's source factor 2 x source alpha (no PSP-depth twin).
embed_gxp!(nativeres_textured_double_f);
// The flat one for draws of one vertex colour that need no PSP depth: half the work again.
embed_twin!(nativeres_textured_const_f, nativeres_textured_const_pspdepth_f);
// Without the specular part (used in the PSP-depth set only).
embed_twin!(nativeres_textured_nospec_f, nativeres_textured_nospec_pspdepth_f);
// The same with the PSP's alpha test (discard).
embed_twin!(nativeres_textured_test_f, nativeres_textured_test_pspdepth_f);
// With the GE's alpha-test mask (used in the PSP-depth set only).
embed_twin!(nativeres_textured_testmask_f, nativeres_textured_testmask_pspdepth_f);
// Grey FIX B blending through the alpha, without and with the alpha test.
embed_twin!(nativeres_textured_fix_f, nativeres_textured_fix_pspdepth_f);
embed_twin!(nativeres_textured_test_fix_f, nativeres_textured_test_fix_pspdepth_f);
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
embed_packed_twin!(nativeres_textured_read_normalwidestencilnofog_f, nativeres_textured_read_normalwidestencilnofog_pspdepth_f);
embed_packed!(nativeres_textured_read_normalwidestencilnofogtest_f);
embed_packed_twin!(nativeres_textured_read_addwidestencilnofog_f, nativeres_textured_read_addwidestencilnofog_pspdepth_f);
embed_packed!(nativeres_textured_read_addwidestencilnofogtest_f);
// The stencil tested and written, used in the PSP-depth set only (programs.rs
// `read_gxp`): in place of their normal programs, which stay out of the plugin,
// the ones that write without a test.
#[allow(non_upper_case_globals)]
pub static nativeres_textured_read_normalwidemark_f: Twin<Packed> =
    Twin { base: Packed(packed_place::nativeres_textured_read_normalwidestencil_f), depth: b"nativeres_textured_read_normalwidemark_pspdepth_f" };
#[allow(non_upper_case_globals)]
pub static nativeres_textured_read_addwidemarknofog_f: Twin<Packed> =
    Twin { base: Packed(packed_place::nativeres_textured_read_addwidestencil_f), depth: b"nativeres_textured_read_addwidemarknofog_pspdepth_f" };
// The 8-bit targets' normal blend with the stencil test, the stencil kept
// (core frame.rs `wide_stencil_test_variant`; no PSP-depth twins).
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
embed_packed_twin!(nativeres_textured_read_f, nativeres_textured_read_pspdepth_f);
embed_packed!(nativeres_color_read_f);
// Their fast variants for 5551 targets (one blend each; the keep ones
// leave the target's alpha; "off" reads no frame).
// Their fast variants for 565 targets (green cut to 6 bits, READ_565).
// (textured, without fog: NO_FOG)
embed_packed_twin!(nativeres_textured_read_normal565nofog_f, nativeres_textured_read_normal565nofog_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normal565nofogtest_f, nativeres_textured_read_normal565nofogtest_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normal565nofogdither_f, nativeres_textured_read_normal565nofogdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normal565nofogtestdither_f, nativeres_textured_read_normal565nofogtestdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_add565nofog_f, nativeres_textured_read_add565nofog_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_add565nofogtest_f, nativeres_textured_read_add565nofogtest_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_add565nofogdither_f, nativeres_textured_read_add565nofogdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_add565nofogtestdither_f, nativeres_textured_read_add565nofogtestdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_off565nofog_f, nativeres_textured_read_off565nofog_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_off565nofogtest_f, nativeres_textured_read_off565nofogtest_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_off565nofogdither_f, nativeres_textured_read_off565nofogdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_off565nofogtestdither_f, nativeres_textured_read_off565nofogtestdither_pspdepth_f);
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
embed_packed_twin!(nativeres_textured_read_normal565_f, nativeres_textured_read_normal565_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normal565test_f, nativeres_textured_read_normal565test_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normal565dither_f, nativeres_textured_read_normal565dither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normal565testdither_f, nativeres_textured_read_normal565testdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_add565_f, nativeres_textured_read_add565_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_add565test_f, nativeres_textured_read_add565test_pspdepth_f);
embed_twin!(nativeres_textured_read_add565dither_f, nativeres_textured_read_add565dither_pspdepth_f);
embed_twin!(nativeres_textured_read_add565testdither_f, nativeres_textured_read_add565testdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_off565_f, nativeres_textured_read_off565_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_off565test_f, nativeres_textured_read_off565test_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_off565dither_f, nativeres_textured_read_off565dither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_off565testdither_f, nativeres_textured_read_off565testdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normal_f, nativeres_textured_read_normal_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normalkeep_f, nativeres_textured_read_normalkeep_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_add_f, nativeres_textured_read_add_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_addkeep_f, nativeres_textured_read_addkeep_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_off_f, nativeres_textured_read_off_pspdepth_f);
// With the alpha test.
embed_packed_twin!(nativeres_textured_read_normaltest_f, nativeres_textured_read_normaltest_pspdepth_f);
embed_twin!(nativeres_textured_read_normalkeeptest_f, nativeres_textured_read_normalkeeptest_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_addtest_f, nativeres_textured_read_addtest_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_addkeeptest_f, nativeres_textured_read_addkeeptest_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_offtest_f, nativeres_textured_read_offtest_pspdepth_f);
embed_packed!(nativeres_color_read_normal_f);
embed_gxp!(nativeres_color_read_normalkeep_f);
embed_packed!(nativeres_color_read_add_f);
embed_packed!(nativeres_color_read_addkeep_f);
embed_packed!(nativeres_color_read_off_f);
// With the GE's dither (READ_DITHER).
embed_packed_twin!(nativeres_textured_read_normaldither_f, nativeres_textured_read_normaldither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normalkeepdither_f, nativeres_textured_read_normalkeepdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_adddither_f, nativeres_textured_read_adddither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_addkeepdither_f, nativeres_textured_read_addkeepdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_offdither_f, nativeres_textured_read_offdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normaltestdither_f, nativeres_textured_read_normaltestdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normalkeeptestdither_f, nativeres_textured_read_normalkeeptestdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_addtestdither_f, nativeres_textured_read_addtestdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_addkeeptestdither_f, nativeres_textured_read_addkeeptestdither_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_offtestdither_f, nativeres_textured_read_offtestdither_pspdepth_f);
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
embed_packed_twin!(nativeres_textured_read_normalwidekeep_f, nativeres_textured_read_normalwidekeep_pspdepth_f);
embed_twin!(nativeres_textured_read_normalwidekeeptest_f, nativeres_textured_read_normalwidekeeptest_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normalwidekeepnofog_f, nativeres_textured_read_normalwidekeepnofog_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_normalwidekeepnofogtest_f, nativeres_textured_read_normalwidekeepnofogtest_pspdepth_f);
embed_packed!(nativeres_color_read_normalwidekeep_f);
// Its sibling for triangles of one color each (ReadWay::NormalFlat).
embed_gxp!(nativeres_color_read_normalflatwidekeep_f);
embed_packed_twin!(nativeres_textured_read_addwidekeep_f, nativeres_textured_read_addwidekeep_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_addwidekeeptest_f, nativeres_textured_read_addwidekeeptest_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_addwidekeepnofog_f, nativeres_textured_read_addwidekeepnofog_pspdepth_f);
embed_packed_twin!(nativeres_textured_read_addwidekeepnofogtest_f, nativeres_textured_read_addwidekeepnofogtest_pspdepth_f);
embed_packed!(nativeres_color_read_addwidekeep_f);
// FIX B onto 8-bit targets with the stencil test (ReadWay::FixB).
embed_packed_twin!(nativeres_textured_read_fixbwidekeep_f, nativeres_textured_read_fixbwidekeep_pspdepth_f);
// Decoded vertices in model space: the GPU transforms and lights them.
embed_twin!(nativeres_3d_v, nativeres_3d_pspdepth_v);
// Raw PSP vertices, read by the GPU as the game wrote them: with up to
// eight bones and lights, one and up to four bones without lights, one bone
// with lights, up to four bones with lights, the last two for flat light
// sets (programs.rs `RawVariant::Lit1Flat`), and sprites (two corners per
// rectangle).
embed_twin!(nativeres_raw_v, nativeres_raw_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain_v, nativeres_raw_plain_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain4_v, nativeres_raw_plain4_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1_v, nativeres_raw_lit1_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4_v, nativeres_raw_lit4_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1flat_v, nativeres_raw_lit1flat_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4flat_v, nativeres_raw_lit4flat_pspdepth_v);
// The lit ones for light sets with point lights (generic colour only).
embed_packed_twin!(nativeres_raw_lit1point_v, nativeres_raw_lit1point_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4point_v, nativeres_raw_lit4point_pspdepth_v);
// Texture coordinates from the normal (programs.rs `RawVariant::NormalTexgen`); no PSP-depth twin.
embed_packed!(nativeres_raw_normaltexgen_v);
// Each of those six with the vertex colour format fixed (programs.rs
// `RawColor`): without colour (the material), 5650, 5551, 4444, 8888.
embed_packed_twin!(nativeres_raw_plain_none_v, nativeres_raw_plain_none_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain_5650_v, nativeres_raw_plain_5650_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain_5551_v, nativeres_raw_plain_5551_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain_4444_v, nativeres_raw_plain_4444_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain_8888_v, nativeres_raw_plain_8888_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain4_none_v, nativeres_raw_plain4_none_pspdepth_v);
embed_twin!(nativeres_raw_plain4_5650_v, nativeres_raw_plain4_5650_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain4_5551_v, nativeres_raw_plain4_5551_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain4_4444_v, nativeres_raw_plain4_4444_pspdepth_v);
embed_packed_twin!(nativeres_raw_plain4_8888_v, nativeres_raw_plain4_8888_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1_none_v, nativeres_raw_lit1_none_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1_5650_v, nativeres_raw_lit1_5650_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1_5551_v, nativeres_raw_lit1_5551_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1_4444_v, nativeres_raw_lit1_4444_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1_8888_v, nativeres_raw_lit1_8888_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4_none_v, nativeres_raw_lit4_none_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4_5650_v, nativeres_raw_lit4_5650_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4_5551_v, nativeres_raw_lit4_5551_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4_4444_v, nativeres_raw_lit4_4444_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4_8888_v, nativeres_raw_lit4_8888_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1flat_none_v, nativeres_raw_lit1flat_none_pspdepth_v);
embed_twin!(nativeres_raw_lit1flat_5650_v, nativeres_raw_lit1flat_5650_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1flat_5551_v, nativeres_raw_lit1flat_5551_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1flat_4444_v, nativeres_raw_lit1flat_4444_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit1flat_8888_v, nativeres_raw_lit1flat_8888_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4flat_none_v, nativeres_raw_lit4flat_none_pspdepth_v);
embed_twin!(nativeres_raw_lit4flat_5650_v, nativeres_raw_lit4flat_5650_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4flat_5551_v, nativeres_raw_lit4flat_5551_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4flat_4444_v, nativeres_raw_lit4flat_4444_pspdepth_v);
embed_packed_twin!(nativeres_raw_lit4flat_8888_v, nativeres_raw_lit4flat_8888_pspdepth_v);
embed_packed_twin!(nativeres_raw_sprite_v, nativeres_raw_sprite_pspdepth_v);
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
// Wide copies of off-screen targets (wide_targets.rs).
embed_packed!(nativeres_widecopy_f);
// The screen's depth into an off-screen scene that shares it (targets.rs
// `fill_screen_depth`).
embed_packed!(nativeres_depthfill_f);
