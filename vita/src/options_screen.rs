//! "NativeRes Options", our own menu (core options_menu decides what it
//! does; this draws it, reads the pad and applies the changes).
//!
//! - Opened from Adrenaline's Settings ("NativeRes Options", menu.rs):
//!   Adrenaline's menu closes, ours opens, the game stays paused (the
//!   pause changes hands, `PauseOwner`). Two rows: "Enabled" (the
//!   renderer) and "2D Graphics" (Sharp or Soft; Enter opens the chooser).
//! - The chooser opens by itself after our first frame of a PSP game
//!   while the look was never chosen (Adrenaline's settings byte 0: a new
//!   install, or "Reset Adrenaline Settings"); we pause the game for it.
//!   It shows Kenka Bancho's HUD drawn both ways, zoomed 2x.
//! - Every change applies at once (the renderer switch, the core's texel
//!   grid) and is saved into Adrenaline's settings file when the menu
//!   closes (options.rs, off the display thread): one setting for all games.
//!
//! Drawn on the display thread at the end of the display's scene
//! (display_hooks.rs `end_scene_hooked`), with the basic programs: boxes
//! with the colour program, the pictures and the text with the texture-tint
//! program. The text is the Vita's system font (libpgf, the one
//! Adrenaline's menu draws with), drawn into an atlas when the menu opens;
//! the button signs and the pictures come from vita/assets/options-ui.bin
//! (scripts/pack-options-ui.py). All of it lives in one GPU block while the
//! menu is open, freed a few passes after it closes.

use core::ffi::c_void;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicBool, Ordering::Relaxed};

use nativeres_core::options_menu::{self, buttons, text, ui_pack, Change, Glyph, Glyphs, Look, Menu, PauseOwner, Request, Row, Screen, Settings, Shelves, Verdict};

use crate::basic_programs::{self, ColorVertex, TextureVertex, ORTHO};
use crate::gpu_memory::{self, GpuBlock};
use crate::{adrenaline, gxm, menu, options, render_log, sys, user_log, SingleThreaded};

// ------------------------------------------------------------ shared state

/// The menu is open (read by other threads: the PSP's buttons, the
/// filter Adrenaline draws with).
static OPEN: AtomicBool = AtomicBool::new(false);
/// Adrenaline's menu took our pause (PS button): close ours, no resume.
static CLOSE_REQUESTED: AtomicBool = AtomicBool::new(false);
/// Who holds the game's pause while the menu is open.
static PAUSE: PauseOwner = PauseOwner::new();
/// Adrenaline's menu holds a pause (its menu is open in a game).
static ADRENALINE_PAUSED: AtomicBool = AtomicBool::new(false);
/// A change waits to be saved into Adrenaline's settings file.
static SAVE_PENDING: AtomicBool = AtomicBool::new(false);
/// The first-start chooser was considered for this game.
static FIRST_START_DONE: AtomicBool = AtomicBool::new(false);

/// Whether our menu is open.
pub fn is_open() -> bool {
    OPEN.load(Relaxed)
}

/// A change to save (options.rs' thread, which writes the file).
pub fn take_save_request() -> bool {
    SAVE_PENDING.swap(false, Relaxed)
}

/// The game was left (the XMB runs): the next game may show the chooser.
pub fn left_game() {
    FIRST_START_DONE.store(false, Relaxed);
}

/// Adrenaline is about to send `command` (`adrenaline::PSP_CMD_*`) to the
/// PSP side (display_hooks.rs' sceCompatInterrupt hook): false if it must
/// not go out (a pause changing hands).
pub fn adrenaline_request(command: i32) -> bool {
    let request = match command {
        adrenaline::PSP_CMD_PAUSE_WORLD => Request::PauseWorld,
        adrenaline::PSP_CMD_RESUME_WORLD => Request::ResumeWorld,
        _ => Request::Other,
    };
    match PAUSE.adrenaline_request(request) {
        Verdict::PassOn => {
            match request {
                Request::PauseWorld => ADRENALINE_PAUSED.store(true, Relaxed),
                Request::ResumeWorld => ADRENALINE_PAUSED.store(false, Relaxed),
                Request::Other => {}
            }
            true
        }
        Verdict::Swallow => {
            ADRENALINE_PAUSED.store(false, Relaxed);
            false
        }
        Verdict::SwallowAndClose => {
            ADRENALINE_PAUSED.store(true, Relaxed);
            CLOSE_REQUESTED.store(true, Relaxed);
            render_log::line(format_args!("options menu: Adrenaline's menu took the pause\n"));
            false
        }
    }
}

// ------------------------------------------------------------ memory

/// The menu's art (core options_menu `ui_pack`).
static UI_PACK: &[u8] = include_bytes!("../assets/options-ui.bin");

const ATLAS_WIDTH: usize = 256;
const ATLAS_HEIGHT: usize = 192;
const ATLAS_BYTES: usize = ATLAS_WIDTH * ATLAS_HEIGHT;
/// Room for each picture (RGBA); the pack's are 176 x 96.
const PICTURE_BYTES: usize = 72 * 1024;
/// Text quads and boxes per pass.
const MAX_QUADS: usize = 384;
const MAX_RECTS: usize = 48;
const MAX_RUNS: usize = 24;
const RECT_BYTES: usize = MAX_RECTS * 4 * core::mem::size_of::<ColorVertex>();
const PICTURE_QUAD_BYTES: usize = 256;
const TEXT_BYTES: usize = MAX_QUADS * 4 * core::mem::size_of::<TextureVertex>();
/// One pass's vertices; two of them, used in turn (the GPU may still read
/// the last pass's).
const VERTEX_BYTES: usize = RECT_BYTES + PICTURE_QUAD_BYTES + TEXT_BYTES;
const INDEX_BYTES: usize = MAX_QUADS * 6 * 2;

const PICTURES_OFFSET: usize = ATLAS_BYTES;
const INDICES_OFFSET: usize = PICTURES_OFFSET + 2 * PICTURE_BYTES;
const VERTICES_OFFSET: usize = INDICES_OFFSET + INDEX_BYTES;
const BLOCK_BYTES: usize = VERTICES_OFFSET + 2 * VERTEX_BYTES;

const _: () = assert!(MAX_RECTS <= MAX_QUADS && PICTURES_OFFSET % 16 == 0 && INDICES_OFFSET % 16 == 0 && VERTICES_OFFSET % 16 == 0);
const _: () = assert!(RECT_BYTES % 16 == 0 && VERTEX_BYTES % 16 == 0);

/// The unpacked pack, then the inflater's state (a cached block, freed once
/// the art is in the GPU block).
const UNPACK_STATE_OFFSET: usize = 112 * 1024;
const UNPACK_BLOCK_BYTES: usize = UNPACK_STATE_OFFSET + core::mem::size_of::<miniz_oxide::inflate::core::DecompressorOxide>();

/// Memory plan (tools/memcheck.py): only while the menu is open (the game
/// paused), freed after; "debug" is memcheck's kind for such passing
/// blocks. libpgf's own memory while the atlas is drawn comes on top
/// (`FontArena`, logged).
#[no_mangle]
#[used]
pub static nativeres_plan_debug_options_menu: u32 = sys::pages(BLOCK_BYTES);
#[no_mangle]
#[used]
pub static nativeres_plan_debug_options_menu_unpack: u32 = sys::pages(UNPACK_BLOCK_BYTES);

/// The menu's GPU block and what is in it.
struct Resources {
    block: GpuBlock,
    atlas: gxm::Texture,
    /// Sharp, Soft.
    pictures: [gxm::Texture; 2],
    picture_size: (f32, f32),
    glyphs: Glyphs,
}

impl Resources {
    fn at(&self, offset: usize) -> *mut u8 {
        // Safe: inside the block (offsets below BLOCK_BYTES).
        unsafe { self.block.base.add(offset) }
    }

    fn indices(&self) -> *const u16 {
        self.at(INDICES_OFFSET) as *const u16
    }

    fn vertices(&self, flip: usize) -> *mut u8 {
        self.at(VERTICES_OFFSET + flip * VERTEX_BYTES)
    }
}

fn texture(data: *const u8, format: u32, width: usize, height: usize) -> gxm::Texture {
    let mut texture = gxm::Texture { control_words: [0; 4] };
    // Safe: a linear texture over our block's memory.
    unsafe {
        gxm::sceGxmTextureInitLinear(&mut texture, data as *const c_void, format, width as u32, height as u32, 0);
        gxm::sceGxmTextureSetMinFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
        gxm::sceGxmTextureSetMagFilter(&mut texture, gxm::TEXTURE_FILTER_POINT);
    }
    texture
}

/// SCE_GXM_TEXTURE_FORMAT_U8_R111: one byte, read as alpha over white
/// (vita2d's font atlas format).
const TEXTURE_FORMAT_U8_R111: u32 = 0x0000_7000;

/// Makes the GPU block: the atlas (system font + the pack's signs), the
/// pictures, the quad indices. None (logged) if anything is missing.
fn make_resources() -> Option<Resources> {
    let Some(block) = gpu_memory::for_gpu(b"NativeResOptions\0", sys::pages(BLOCK_BYTES)) else {
        render_log::line(format_args!("options menu: no memory ({} bytes)\n", BLOCK_BYTES));
        return None;
    };
    let mut resources = Resources {
        block,
        atlas: gxm::Texture { control_words: [0; 4] },
        pictures: [gxm::Texture { control_words: [0; 4] }; 2],
        picture_size: (0.0, 0.0),
        glyphs: Glyphs::new(),
    };
    // Safe: our block, BLOCK_BYTES long; the GPU doesn't use it yet.
    let made = unsafe {
        core::ptr::write_bytes(resources.block.base, 0, ATLAS_BYTES);
        let atlas = core::slice::from_raw_parts_mut(resources.block.base, ATLAS_BYTES);
        let mut shelves = Shelves::new(ATLAS_WIDTH as u16, ATLAS_HEIGHT as u16);
        let font = system_font(atlas, &mut shelves, &mut resources.glyphs);
        let art = unpack_art(&mut resources, &mut shelves);
        let indices = resources.at(INDICES_OFFSET) as *mut u16;
        for quad in 0..MAX_QUADS {
            let first = (quad * 4) as u16;
            for (slot, corner) in [0u16, 1, 2, 1, 3, 2].into_iter().enumerate() {
                indices.add(quad * 6 + slot).write(first + corner);
            }
        }
        font && art
    };
    if !made {
        free_resources(resources);
        return None;
    }
    resources.atlas = texture(resources.block.base, TEXTURE_FORMAT_U8_R111, ATLAS_WIDTH, ATLAS_HEIGHT);
    Some(resources)
}

fn free_resources(resources: Resources) {
    // Safe: our block, mapped for the GPU by gpu_memory; the GPU is done
    // with it (freed passes after the last draw).
    unsafe {
        gxm::sceGxmUnmapMemory(resources.block.base as *mut c_void);
        sys::free_block(resources.block.uid);
    }
}

/// The pack's signs into the atlas and its pictures into their textures.
///
/// # Safety
/// `resources`' block is ours and not read by the GPU yet.
unsafe fn unpack_art(resources: &mut Resources, shelves: &mut Shelves) -> bool {
    use miniz_oxide::inflate::core::{decompress, inflate_flags, DecompressorOxide};
    let Some((size, stream)) = ui_pack::packed(UI_PACK) else {
        return false;
    };
    if size > UNPACK_STATE_OFFSET {
        render_log::line(format_args!("options menu: pack of {} bytes too big\n", size));
        return false;
    }
    let scratch = sys::alloc_block(
        b"NativeResOptionsUnpack\0".as_ptr(),
        sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW,
        sys::pages(UNPACK_BLOCK_BYTES),
        null_mut(),
    );
    if scratch < 0 {
        render_log::line(format_args!("options menu: no memory to unpack ({:08x})\n", scratch));
        return false;
    }
    let mut base: *mut c_void = null_mut();
    sys::sceKernelGetMemBlockBase(scratch, &mut base);
    let base = base as *mut u8;
    let state = base.add(UNPACK_STATE_OFFSET) as *mut DecompressorOxide;
    state.write(DecompressorOxide::new());
    let output = core::slice::from_raw_parts_mut(base, size);
    let flags = inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER | inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
    let (_, _, written) = decompress(&mut *state, stream, output, 0, flags);
    let unpacked = core::slice::from_raw_parts(base as *const u8, size);
    let done = match ui_pack::UiPack::parse(unpacked) {
        Some(pack) if written == size => copy_art(resources, shelves, &pack),
        _ => {
            render_log::line(format_args!("options menu: pack unpacked {} of {} bytes or not a pack\n", written, size));
            false
        }
    };
    sys::free_block(scratch);
    done
}

/// # Safety
/// As `unpack_art`.
unsafe fn copy_art(resources: &mut Resources, shelves: &mut Shelves, pack: &ui_pack::UiPack) -> bool {
    let atlas = resources.block.base;
    for (code, glyph) in pack.symbols() {
        let Some((x, y)) = shelves.place(glyph.width, glyph.height) else {
            render_log::line(format_args!("options menu: atlas full\n"));
            return false;
        };
        for row in 0..glyph.height as usize {
            let from = (glyph.y as usize + row) * pack.symbol_width as usize + glyph.x as usize;
            let to = (y as usize + row) * ATLAS_WIDTH + x as usize;
            core::ptr::copy_nonoverlapping(pack.symbol_atlas.as_ptr().add(from), atlas.add(to), glyph.width as usize);
        }
        resources.glyphs.insert(code, Glyph { x, y, ..glyph });
    }
    let (width, height) = (pack.picture_width as usize, pack.picture_height as usize);
    if width * height * 4 > PICTURE_BYTES || width % 8 != 0 {
        render_log::line(format_args!("options menu: pictures of {}x{} don't fit\n", width, height));
        return false;
    }
    for picture in 0..2 {
        let pixels = resources.at(PICTURES_OFFSET + picture * PICTURE_BYTES) as *mut u32;
        for index in 0..width * height {
            let byte = |channel: usize| -> u32 {
                let at = index * 3 + channel;
                (if picture == 0 { pack.sharp[at] } else { pack.soft(at) }) as u32
            };
            pixels.add(index).write(0xFF00_0000 | byte(2) << 16 | byte(1) << 8 | byte(0));
        }
        resources.pictures[picture] = texture(pixels as *const u8, gxm::TEXTURE_FORMAT_U8U8U8U8_ABGR, width, height);
    }
    resources.picture_size = (width as f32, height as f32);
    true
}

// ------------------------------------------------------------ the system font

/// libpgf's memory while the atlas is drawn: blocks of ours, all freed
/// when the font is closed (its free calls do nothing).
struct FontArena {
    blocks: [sys::SceUID; 16],
    count: usize,
    base: *mut u8,
    used: usize,
    capacity: usize,
    total: usize,
}

static FONT_ARENA: SingleThreaded<FontArena> =
    SingleThreaded::new(FontArena { blocks: [0; 16], count: 0, base: null_mut(), used: 0, capacity: 0, total: 0 });

const FONT_CHUNK_BYTES: usize = 64 * 1024;

/// libpgf's allocFunc (display thread, inside our calls).
unsafe extern "C" fn font_alloc(_user: *mut c_void, size: u32) -> *mut c_void {
    let arena = FONT_ARENA.get();
    let size = (size as usize).next_multiple_of(8);
    if arena.used + size > arena.capacity {
        if arena.count == arena.blocks.len() {
            return null_mut();
        }
        let bytes = sys::pages(size.max(FONT_CHUNK_BYTES));
        let uid = sys::alloc_block(b"NativeResOptionsFont\0".as_ptr(), sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW, bytes, null_mut());
        if uid < 0 {
            return null_mut();
        }
        let mut base: *mut c_void = null_mut();
        sys::sceKernelGetMemBlockBase(uid, &mut base);
        arena.blocks[arena.count] = uid;
        arena.count += 1;
        arena.base = base as *mut u8;
        arena.used = 0;
        arena.capacity = bytes as usize;
        arena.total += bytes as usize;
    }
    let at = arena.base.add(arena.used);
    arena.used += size;
    at as *mut c_void
}

unsafe extern "C" fn font_free(_user: *mut c_void, _at: *mut c_void) {}

/// Frees the arena (after the font and its library are closed).
fn release_font_arena() -> usize {
    // Safe: display thread only, libpgf done.
    let arena = unsafe { FONT_ARENA.get() };
    for &uid in &arena.blocks[..arena.count] {
        // Safe: our blocks, no longer used by libpgf.
        unsafe { sys::free_block(uid) };
    }
    let total = arena.total;
    *arena = FontArena { blocks: [0; 16], count: 0, base: null_mut(), used: 0, capacity: 0, total: 0 };
    total
}

/// ASCII 32..126 of the system font (as vita2d_load_default_pgf picks it:
/// 10 x 10 points, the default language) into `atlas`. False (logged) if
/// libpgf isn't there or fails.
///
/// # Safety
/// `atlas` is the GPU block's atlas, not read by the GPU yet.
unsafe fn system_font(atlas: &mut [u8], shelves: &mut Shelves, glyphs: &mut Glyphs) -> bool {
    if sys::import_filled(sys::sceSysmoduleLoadModule as *const u32) {
        sys::sceSysmoduleLoadModule(sys::SCE_SYSMODULE_PGF);
    }
    if !sys::import_filled(sys::sceFontNewLib as *const u32) {
        render_log::line(format_args!("options menu: libpgf not loaded\n"));
        return false;
    }
    let mut params = sys::SceFontNewLibParams {
        user_data: null_mut(),
        num_fonts: 1,
        cache_data: null_mut(),
        alloc: Some(font_alloc),
        free: Some(font_free),
        callbacks: [null_mut(); 6],
    };
    let mut error = 0u32;
    let library = sys::sceFontNewLib(&mut params, &mut error);
    if error != 0 || library.is_null() {
        render_log::line(format_args!("options menu: sceFontNewLib {:08x}\n", error));
        release_font_arena();
        return false;
    }
    let mut style: sys::SceFontStyle = core::mem::zeroed();
    style.font_h = 10.0;
    style.font_v = 10.0;
    let index = sys::sceFontFindOptimumFont(library, &mut style, &mut error);
    let font = if error == 0 { sys::sceFontOpen(library, index, 0, &mut error) } else { null_mut() };
    let mut drawn = error == 0 && !font.is_null();
    if drawn {
        for code in 32u8..127 {
            let mut info = sys::SceFontCharInfo::default();
            if sys::sceFontGetCharInfo(font, code as u32, &mut info) < 0 {
                continue;
            }
            let (width, height) = (info.bitmap_width as u16, info.bitmap_height as u16);
            let advance = (info.sfp26_advance_h >> 6).max(0) as u16;
            let mut glyph = Glyph { x: 0, y: 0, width: 0, height: 0, left: 0, top: 0, advance };
            if width > 0 && height > 0 {
                let Some((x, y)) = shelves.place(width, height) else {
                    render_log::line(format_args!("options menu: atlas full at {}\n", code));
                    drawn = false;
                    break;
                };
                let mut image = sys::SceFontGlyphImage {
                    pixel_format: sys::SCE_FONT_PIXELFORMAT_8,
                    x_pos64: (x as i32) << 6,
                    y_pos64: (y as i32) << 6,
                    buf_width: ATLAS_WIDTH as u16,
                    buf_height: ATLAS_HEIGHT as u16,
                    bytes_per_line: ATLAS_WIDTH as u16,
                    pad: 0,
                    buffer: atlas.as_mut_ptr() as u32,
                };
                sys::sceFontGetCharGlyphImage(font, code as u32, &mut image);
                glyph = Glyph { x, y, width, height, left: info.bitmap_left as i16, top: info.bitmap_top as i16, advance };
            }
            glyphs.insert(code, glyph);
        }
        sys::sceFontClose(font);
    } else {
        render_log::line(format_args!("options menu: system font not opened ({:08x}, index {})\n", error, index));
    }
    sys::sceFontDoneLib(library);
    let bytes = release_font_arena();
    render_log::line(format_args!("options menu: system font drawn: {} (libpgf used {} bytes)\n", drawn as i32, bytes));
    drawn
}

// ------------------------------------------------------------ the display thread's state

struct State {
    menu: Menu,
    resources: Option<Resources>,
    /// The Vita's buttons down last pass. The menu acts on a button's
    /// release, as Adrenaline's does: the button that closes it is up
    /// before the game runs again, so the game never sees it.
    held: u32,
    /// Buttons already down when the menu opened: not a choice of ours
    /// (pressed through a game's boot), ignored until released once.
    blocked: u32,
    /// Circle is the enter button (Japan's setting), read once.
    enter_circle: Option<bool>,
    /// Passes left before the closed menu's block is freed.
    free_after: u32,
    flip: usize,
    last_tick_us: u64,
    changed: bool,
}

static STATE: SingleThreaded<State> = SingleThreaded::new(State {
    menu: Menu::new(),
    resources: None,
    held: 0,
    blocked: 0,
    enter_circle: None,
    free_after: 0,
    flip: 0,
    last_tick_us: 0,
    changed: false,
});

/// Passes the GPU may still read the block after the menu closes (the
/// display queue's depth and some).
const FREE_AFTER_PASSES: u32 = 8;

fn state() -> &'static mut State {
    // Safe: only the display thread calls in here (the hooks and the
    // menu's callback all run on it).
    unsafe { STATE.get() }
}

fn settings() -> Settings {
    Settings {
        renderer_on: adrenaline::renderer_switch().unwrap_or(true),
        look: adrenaline::look_byte().and_then(Look::from_saved),
    }
}

/// The Vita's buttons now (0 if the pad can't be read), plus an
/// extension's injected PSP buttons (the d-pad, cross and circle have the
/// same bits on both): a development build drives the menu from the PC.
fn vita_buttons() -> u32 {
    let injected = crate::ext::injected_buttons();
    if !sys::import_filled(sys::sceCtrlPeekBufferPositive as *const u32) {
        return injected;
    }
    let mut data = sys::SceCtrlData { time_stamp: 0, buttons: 0, rest: [0; 52] };
    // Safe: one SceCtrlData of ours (larger than the call writes).
    let read = unsafe { sys::sceCtrlPeekBufferPositive(0, &mut data, 1) };
    injected | if read >= 1 { data.buttons } else { 0 }
}

fn enter_is_circle(state: &mut State) -> bool {
    *state.enter_circle.get_or_insert_with(|| {
        let mut value = 1;
        if sys::import_filled(sys::sceAppUtilSystemParamGetInt as *const u32) {
            // Safe: one int of ours.
            unsafe { sys::sceAppUtilSystemParamGetInt(sys::SCE_SYSTEM_PARAM_ID_ENTER_BUTTON, &mut value) };
        }
        value == sys::SCE_SYSTEM_PARAM_ENTER_BUTTON_CIRCLE
    })
}

/// The menu's buttons in `vita` (the Vita's).
fn menu_buttons(vita: u32, enter_circle: bool) -> u32 {
    let (enter, cancel) = if enter_circle { (sys::SCE_CTRL_CIRCLE, sys::SCE_CTRL_CROSS) } else { (sys::SCE_CTRL_CROSS, sys::SCE_CTRL_CIRCLE) };
    [
        (sys::SCE_CTRL_UP, buttons::UP),
        (sys::SCE_CTRL_DOWN, buttons::DOWN),
        (sys::SCE_CTRL_LEFT, buttons::LEFT),
        (sys::SCE_CTRL_RIGHT, buttons::RIGHT),
        (enter, buttons::ENTER),
        (cancel, buttons::CANCEL),
    ]
    .into_iter()
    .filter(|&(bit, _)| vita & bit != 0)
    .fold(0, |all, (_, button)| all | button)
}

/// Makes sure the block exists (a closed menu's may still be there).
fn ready(state: &mut State) -> bool {
    state.free_after = 0;
    if state.resources.is_none() {
        state.resources = make_resources();
    }
    state.resources.is_some()
}

/// Opens the menu (`how` picks the screen); the pause is already taken.
fn open(state: &mut State, how: impl FnOnce(&mut Menu)) {
    state.held = vita_buttons();
    state.blocked = state.held;
    enter_is_circle(state);
    how(&mut state.menu);
    OPEN.store(true, Relaxed);
    // The loop must draw while we are open (Graphics Filtering "Original"
    // with the renderer off draws nothing).
    menu::sync();
}

fn close(state: &mut State) {
    state.menu.close();
    OPEN.store(false, Relaxed);
    if PAUSE.release() {
        adrenaline::send_request(adrenaline::PSP_CMD_RESUME_WORLD);
    }
    if core::mem::replace(&mut state.changed, false) {
        SAVE_PENDING.store(true, Relaxed);
    }
    state.free_after = FREE_AFTER_PASSES;
    menu::sync();
}

/// Our entry in Adrenaline's Settings (menu.rs; its display thread, inside
/// its menu's button handling): Adrenaline's menu closes with the game
/// kept paused, ours opens.
pub fn open_from_settings() {
    PAUSE.set_taking_over(true);
    let exited = menu::exit_adrenaline_menu();
    PAUSE.set_taking_over(false);
    if !exited {
        return;
    }
    let state = state();
    if !ready(state) {
        user_log::line(format_args!("WARNING: \"NativeRes Options\" can't open (no memory or no system font)"));
        if PAUSE.release() {
            adrenaline::send_request(adrenaline::PSP_CMD_RESUME_WORLD);
        }
        return;
    }
    open(state, Menu::open_options);
}

/// After our frame of a game was shown (display thread, BeginScene): the
/// chooser, once, while the look was never chosen.
pub fn first_start(savestate_screen: bool) {
    if FIRST_START_DONE.load(Relaxed) || is_open() || savestate_screen || ADRENALINE_PAUSED.load(Relaxed) {
        return;
    }
    let Some(look) = adrenaline::look_byte() else { return };
    if Look::from_saved(look).is_some() || !crate::display_hooks::pause_hand_over() {
        FIRST_START_DONE.store(true, Relaxed);
        return;
    }
    // A PSP game (not the XMB, not a PS1 game), and no request of
    // Adrenaline's still waiting (ours would overwrite it).
    if !adrenaline::psp_game() || adrenaline::pending_request() != 0 {
        return;
    }
    FIRST_START_DONE.store(true, Relaxed);
    let state = state();
    if !ready(state) {
        user_log::line(format_args!("WARNING: the 2D graphics chooser can't open (no memory or no system font)"));
        return;
    }
    PAUSE.paused_by_us();
    adrenaline::send_request(adrenaline::PSP_CMD_PAUSE_WORLD);
    open(state, |menu| menu.open_first_start(None));
    render_log::line(format_args!("options menu: first start, the 2D graphics chooser\n"));
}

fn apply(state: &mut State, change: Change) {
    match change {
        Change::None => {}
        Change::Renderer(on) => {
            options::set_renderer(on);
            state.changed = true;
        }
        Change::Look(look) => {
            adrenaline::set_look_byte(look.saved());
            nativeres_core::texel_grid::TEXEL_GRID.store(look.texel_grid(), Relaxed);
            state.changed = true;
        }
    }
}

/// Display thread, at the end of each display scene: buttons, then the
/// menu over the picture; frees a closed menu's block later.
pub fn display_pass() {
    let state = state();
    if CLOSE_REQUESTED.swap(false, Relaxed) && state.menu.is_open() {
        close(state);
    }
    if state.menu.is_open() {
        let down = vita_buttons();
        let released = state.held & !down & !state.blocked;
        state.blocked &= down;
        state.held = down;
        let enter_circle = enter_is_circle(state);
        let change = state.menu.press(menu_buttons(released, enter_circle), &settings());
        apply(state, change);
        if !state.menu.is_open() {
            close(state);
        }
    }
    if state.menu.is_open() {
        let now = sys::now_us();
        if now.wrapping_sub(state.last_tick_us) > 1_000_000 {
            state.last_tick_us = now;
            // Safe: a plain system call (no standby while the menu waits).
            unsafe { sys::sceKernelPowerTick(sys::SCE_KERNEL_POWER_TICK_DISABLE_AUTO_SUSPEND) };
        }
        draw(state);
    } else if state.free_after > 0 {
        state.free_after -= 1;
        if state.free_after == 0 {
            if let Some(resources) = state.resources.take() {
                free_resources(resources);
            }
        }
    }
}

// ------------------------------------------------------------ drawing

/// Adrenaline's menu colours (menu.h, 0xAABBGGRR).
const WHITE: u32 = 0xFFFF_FFFF;
const GREEN: u32 = 0xFF00_FF00;
const ORANGE: u32 = 0xFF00_7FFF;
const LITEGRAY: u32 = 0xFFBF_BFBF;
const GRAY: u32 = 0xFF7F_7F7F;
const DARKGRAY: u32 = 0xFF3F_3F3F;
const WINDOW: u32 = 0xAF00_0000;
const TITLE_BAR: u32 = 0x7F7F_7F7F;
const FOCUS: u32 = 0x8FFF_1F7F;
const HIGHLIGHT: u32 = 0xFFFF_1F7F;
const DIM: u32 = 0xD800_0000;

/// Adrenaline's menu window (menu.h WINDOW_*) and its lines (FONT_Y_LINE).
const WINDOW_X: f32 = 60.0;
const WINDOW_Y: f32 = 34.0;
const WINDOW_WIDTH: f32 = 840.0;
const WINDOW_HEIGHT: f32 = 476.0;
const CENTER: f32 = 480.0;

fn line(index: f32) -> f32 {
    40.0 + index * options_menu::LINE_STEP
}

/// A line of text put together from pieces (hints with button signs).
struct Text<const N: usize> {
    bytes: [u8; N],
    length: usize,
}

impl<const N: usize> Text<N> {
    fn new() -> Self {
        Text { bytes: [0; N], length: 0 }
    }

    fn push(mut self, piece: &[u8]) -> Self {
        for &byte in piece {
            if self.length < N {
                self.bytes[self.length] = byte;
                self.length += 1;
            }
        }
        self
    }

    fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.length]
    }
}

/// One pass's geometry, written into the block's vertex buffer.
struct Ui<'a> {
    glyphs: &'a Glyphs,
    rects: *mut ColorVertex,
    rect_count: usize,
    picture_quads: *mut TextureVertex,
    picture_list: [usize; 2],
    picture_count: usize,
    text: *mut TextureVertex,
    quad_count: usize,
    runs: [(u32, usize, usize); MAX_RUNS],
    run_count: usize,
}

impl<'a> Ui<'a> {
    fn new(resources: &'a Resources, flip: usize) -> Self {
        let base = resources.vertices(flip);
        // Safe: the three areas of one pass's vertex buffer.
        unsafe {
            Ui {
                glyphs: &resources.glyphs,
                rects: base as *mut ColorVertex,
                rect_count: 0,
                picture_quads: base.add(RECT_BYTES) as *mut TextureVertex,
                picture_list: [0; 2],
                picture_count: 0,
                text: base.add(RECT_BYTES + PICTURE_QUAD_BYTES) as *mut TextureVertex,
                quad_count: 0,
                runs: [(0, 0, 0); MAX_RUNS],
                run_count: 0,
            }
        }
    }

    fn rect(&mut self, x: f32, y: f32, width: f32, height: f32, color: u32) {
        if self.rect_count == MAX_RECTS {
            return;
        }
        let corners = [(x, y), (x + width, y), (x, y + height), (x + width, y + height)];
        for (index, (x, y)) in corners.into_iter().enumerate() {
            // Safe: inside the rect area (MAX_RECTS quads).
            unsafe { self.rects.add(self.rect_count * 4 + index).write(ColorVertex { x, y, z: 0.5, color }) };
        }
        self.rect_count += 1;
    }

    /// A frame `thickness` wide around (x, y, width, height), outside it.
    fn frame(&mut self, x: f32, y: f32, width: f32, height: f32, thickness: f32, color: u32) {
        self.rect(x - thickness, y - thickness, width + 2.0 * thickness, thickness, color);
        self.rect(x - thickness, y + height, width + 2.0 * thickness, thickness, color);
        self.rect(x - thickness, y, thickness, height, color);
        self.rect(x + width, y, thickness, height, color);
    }

    fn picture(&mut self, which: usize, x: f32, y: f32, width: f32, height: f32) {
        if self.picture_count == 2 {
            return;
        }
        let corners = [(x, y, 0.0, 0.0), (x + width, y, 1.0, 0.0), (x, y + height, 0.0, 1.0), (x + width, y + height, 1.0, 1.0)];
        for (index, (x, y, u, v)) in corners.into_iter().enumerate() {
            // Safe: inside the picture area (two quads).
            unsafe { self.picture_quads.add(self.picture_count * 4 + index).write(TextureVertex { x, y, z: 0.5, w: 1.0, u, v }) };
        }
        self.picture_list[self.picture_count] = which;
        self.picture_count += 1;
    }

    fn width(&self, text: &[u8]) -> f32 {
        self.glyphs.text_width(text) as f32
    }

    fn text(&mut self, text: &[u8], x: f32, y: f32, color: u32) {
        let start = self.quad_count;
        let (atlas_width, atlas_height) = (ATLAS_WIDTH as f32, ATLAS_HEIGHT as f32);
        let (text_vertices, mut count) = (self.text, self.quad_count);
        // Whole pixels (texels land on pixels); all positions are positive.
        let (x, y) = ((x + 0.5) as i32 as f32, (y + 0.5) as i32 as f32);
        self.glyphs.layout(text, x, y, |glyph, left, top| {
            if count == MAX_QUADS {
                return;
            }
            let (u0, v0) = (glyph.x as f32 / atlas_width, glyph.y as f32 / atlas_height);
            let (u1, v1) = ((glyph.x + glyph.width) as f32 / atlas_width, (glyph.y + glyph.height) as f32 / atlas_height);
            let (right, bottom) = (left + glyph.width as f32, top + glyph.height as f32);
            let corners = [(left, top, u0, v0), (right, top, u1, v0), (left, bottom, u0, v1), (right, bottom, u1, v1)];
            for (index, (x, y, u, v)) in corners.into_iter().enumerate() {
                // Safe: inside the text area (MAX_QUADS quads).
                unsafe { text_vertices.add(count * 4 + index).write(TextureVertex { x, y, z: 0.5, w: 1.0, u, v }) };
            }
            count += 1;
        });
        self.quad_count = count;
        let quads = count - start;
        if quads == 0 {
            return;
        }
        // Runs of one colour are drawn together.
        if self.run_count > 0 && self.runs[self.run_count - 1].0 == color {
            self.runs[self.run_count - 1].2 += quads;
        } else if self.run_count < MAX_RUNS {
            self.runs[self.run_count] = (color, start, quads);
            self.run_count += 1;
        }
    }

    fn text_centered(&mut self, text: &[u8], center: f32, y: f32, color: u32) {
        let width = self.width(text);
        self.text(text, center - width / 2.0, y, color);
    }

    fn text_right(&mut self, text: &[u8], right: f32, y: f32, color: u32) {
        let width = self.width(text);
        self.text(text, right - width, y, color);
    }

    /// Draws it all: boxes, pictures, text.
    ///
    /// # Safety
    /// Display thread, inside the display's scene.
    unsafe fn submit(&self, resources: &Resources) {
        let Some(basic) = basic_programs::get() else { return };
        let context = gxm::context();
        let indices = resources.indices() as *const c_void;
        if self.rect_count > 0 {
            gxm::sceGxmSetVertexProgram(context, basic.color_vertex);
            gxm::sceGxmSetFragmentProgram(context, basic.color_fragment);
            let mut vertex_uniforms = null_mut();
            gxm::sceGxmReserveVertexDefaultUniformBuffer(context, &mut vertex_uniforms);
            gxm::sceGxmSetUniformDataF(vertex_uniforms, basic.color_wvp, 0, 16, ORTHO.as_ptr());
            gxm::sceGxmSetVertexStream(context, 0, self.rects as *const c_void);
            gxm::sceGxmDraw(context, gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices, (self.rect_count * 6) as u32);
        }
        if !basic_programs::use_texture_programs(basic.texture_tint_fragment) {
            return;
        }
        for (slot, &which) in self.picture_list[..self.picture_count].iter().enumerate() {
            gxm::sceGxmSetFragmentTexture(context, 0, &resources.pictures[which]);
            gxm::sceGxmSetVertexStream(context, 0, self.picture_quads.add(slot * 4) as *const c_void);
            gxm::sceGxmDraw(context, gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices, 6);
        }
        gxm::sceGxmSetFragmentTexture(context, 0, &resources.atlas);
        for &(color, start, quads) in &self.runs[..self.run_count] {
            let tint = [
                (color & 0xFF) as f32 / 255.0,
                (color >> 8 & 0xFF) as f32 / 255.0,
                (color >> 16 & 0xFF) as f32 / 255.0,
                (color >> 24) as f32 / 255.0,
            ];
            let mut fragment_uniforms = null_mut();
            gxm::sceGxmReserveFragmentDefaultUniformBuffer(context, &mut fragment_uniforms);
            gxm::sceGxmSetUniformDataF(fragment_uniforms, basic.tint_color, 0, 4, tint.as_ptr());
            gxm::sceGxmSetVertexStream(context, 0, self.text.add(start * 4) as *const c_void);
            gxm::sceGxmDraw(context, gxm::PRIMITIVE_TRIANGLES, gxm::INDEX_FORMAT_U16, indices, (quads * 6) as u32);
        }
    }
}

fn draw(state: &mut State) {
    let enter_circle = enter_is_circle(state);
    state.flip ^= 1;
    let Some(resources) = state.resources.as_ref() else { return };
    let mut ui = Ui::new(resources, state.flip);
    let (enter, cancel) = if enter_circle { (ui_pack::CIRCLE, ui_pack::CROSS) } else { (ui_pack::CROSS, ui_pack::CIRCLE) };
    let settings = settings();
    match state.menu.screen() {
        Screen::Closed => return,
        Screen::Options { row } => options_screen(&mut ui, row, &settings, enter, cancel),
        Screen::Chooser { focus, from_options } => {
            chooser_screen(&mut ui, resources.picture_size, focus, from_options, enter, cancel)
        }
    }
    // Safe: display thread, inside the display's scene (end_scene_hooked).
    unsafe { ui.submit(resources) };
}

/// Adrenaline's menu window with our two rows.
fn options_screen(ui: &mut Ui, focused: Row, settings: &Settings, enter: u8, cancel: u8) {
    ui.rect(WINDOW_X, WINDOW_Y, WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW);
    ui.rect(WINDOW_X, WINDOW_Y, WINDOW_WIDTH, 38.0, TITLE_BAR);
    ui.text_centered(text::OPTIONS_TITLE, CENTER, line(0.0), WHITE);
    for (index, row) in Row::ALL.into_iter().enumerate() {
        let y = line(2.0 + index as f32);
        if row == focused {
            ui.rect(WINDOW_X, y + 3.0, WINDOW_WIDTH, options_menu::LINE_STEP, FOCUS);
        }
        let value_x = CENTER + 10.0;
        match row {
            Row::Enabled => {
                ui.text_right(text::ENABLED, CENTER - 10.0, y, WHITE);
                // The checkbox: a frame, filled when on.
                let (box_x, box_y, size) = (value_x + 2.0, y + 7.0, 14.0);
                ui.frame(box_x, box_y, size, size, 2.0, WHITE);
                if settings.renderer_on {
                    ui.rect(box_x + 3.0, box_y + 3.0, size - 6.0, size - 6.0, GREEN);
                }
                let label: &[u8] = if settings.renderer_on { b"On" } else { b"Off" };
                ui.text(label, box_x + size + 10.0, y, GREEN);
            }
            Row::Look => {
                ui.text_right(text::LOOK, CENTER - 10.0, y, WHITE);
                let look = settings.look.unwrap_or(Look::DEFAULT);
                let value = if look == Look::Sharp { text::SHARP } else { text::SOFT };
                ui.text(value, value_x, y, GREEN);
                let width = ui.width(value);
                ui.text(&[ui_pack::RIGHT_ARROW], value_x + width + 10.0, y, GRAY);
            }
        }
    }
    let help = if focused == Row::Enabled { text::ENABLED_HELP } else { text::LOOK_HELP };
    ui.text_centered(help, CENTER, line(17.0) + 10.0, ORANGE);
    let hints = Text::<64>::new()
        .push(&[ui_pack::UP_DOWN])
        .push(text::HINT_MOVE)
        .push(b"      ")
        .push(&[enter])
        .push(text::HINT_CHANGE)
        .push(b"      ")
        .push(&[cancel])
        .push(text::HINT_BACK);
    ui.text_centered(hints.as_bytes(), CENTER, line(19.0), LITEGRAY);
}

/// The two pictures side by side, Sharp left, Soft right.
fn chooser_screen(ui: &mut Ui, (picture_width, picture_height): (f32, f32), focus: Look, from_options: bool, enter: u8, cancel: u8) {
    ui.rect(0.0, 0.0, 960.0, 544.0, DIM);
    ui.text_centered(text::CHOOSER_TITLE, CENTER, line(0.0), WHITE);
    ui.text_centered(text::CHOOSER_LINE, CENTER, line(1.0) + 8.0, LITEGRAY);
    let (width, height) = (picture_width * 2.0, picture_height * 2.0);
    let (gap, top) = (48.0, 120.0);
    let choices = [(Look::Sharp, CENTER - gap / 2.0 - width, text::SHARP, text::SHARP_NOTE), (Look::Soft, CENTER + gap / 2.0, text::SOFT, text::SOFT_NOTE)];
    for (index, (look, x, name, note)) in choices.into_iter().enumerate() {
        let focused = look == focus;
        if focused {
            ui.frame(x, top, width, height, 5.0, HIGHLIGHT);
        } else {
            ui.frame(x, top, width, height, 2.0, DARKGRAY);
        }
        ui.picture(index, x, top, width, height);
        let center = x + width / 2.0;
        ui.text_centered(name, center, top + height + 12.0, if focused { WHITE } else { GRAY });
        ui.text_centered(note, center, top + height + 12.0 + options_menu::LINE_STEP, if focused { LITEGRAY } else { GRAY });
    }
    ui.text_centered(text::ZOOM_NOTE, CENTER, top + height + 12.0 + 3.0 * options_menu::LINE_STEP, GRAY);
    let mut hints = Text::<64>::new()
        .push(&[ui_pack::LEFT_ARROW, ui_pack::RIGHT_ARROW])
        .push(text::HINT_CHOOSE)
        .push(b"      ")
        .push(&[enter])
        .push(text::HINT_CONFIRM);
    if from_options {
        hints = hints.push(b"      ").push(&[cancel]).push(text::HINT_BACK);
    }
    ui.text_centered(hints.as_bytes(), CENTER, line(19.0), LITEGRAY);
}
