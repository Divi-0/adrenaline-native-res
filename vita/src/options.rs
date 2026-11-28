//! Our own settings: distant textures, texture filter, the game's fps
//! label and the ARM clock. Read once from
//! ux0:data/nativeres/config.txt (nativeres_core::options; we never write
//! it), changed later only at run time (the setters below); nothing is
//! saved.
//!
//! The renderer's on/off switch and the 2D graphics look (the core's texel
//! grid) are our menu's, "NativeRes Options" (options_screen.rs), kept in
//! two bytes of Adrenaline's settings and saved with them: one setting for
//! all games. With the renderer on, the display loop draws whatever
//! Graphics Filtering is selected (menu.c); the selected filter is never
//! changed (user, 2026-11-14).

use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU8, Ordering::Relaxed};

use nativeres_core::options::{start_skip, Options};
use nativeres_core::options_menu::Look;

use crate::adrenaline::CONFIG_BYTES;
use crate::{adrenaline, frame_loop, menu, render_log, sys};

/// Where we read our settings from.
const PATH: &[u8] = b"ux0:data/nativeres/config.txt\0";
/// The file is a few lines; anything past this is ignored.
const MAX_BYTES: usize = 1024;

/// The renderer paused while Adrenaline saves or loads a state
/// (`set_paused`), whatever the switch says.
static PAUSED: AtomicBool = AtomicBool::new(false);

/// Distant textures (`mip=`, the fork's menu entry): 0
/// sharp, 1 blurry like the PSP, 2 mipmapped.
pub static MIP_MODE: AtomicU8 = AtomicU8::new(0);

/// `startskip=` (nativeres_core::options::start_skip), read by
/// `read_start_skip` before the hooks are set.
static START_SKIP: AtomicU32 = AtomicU32::new(0);

/// Reads `startskip=` from the settings file (the plugin's start thread,
/// before anything else): the parts to leave out.
pub fn read_start_skip() -> u32 {
    let mut buffer = [0u8; MAX_BYTES];
    let skip = Options::parse(read_file(&mut buffer)).start_skip;
    START_SKIP.store(skip, Relaxed);
    skip
}

/// True if `part` (a start_skip bit) was left out.
pub fn skipped(part: u32) -> bool {
    START_SKIP.load(Relaxed) & part != 0
}

/// The ARM clock our thread keeps (`armclock=`).
static ARM_CLOCK: AtomicI32 = AtomicI32::new(444);

/// 1 if the renderer is on: "NativeRes Options" > "Enabled" (on until
/// Adrenaline's settings are found) and not paused.
pub fn renderer_enabled() -> i32 {
    (!PAUSED.load(Relaxed) && adrenaline::renderer_switch().unwrap_or(true)) as i32
}

/// Sets "Enabled" (not saved).
pub fn set_renderer(on: bool) {
    adrenaline::set_renderer_switch(on);
}

/// Pauses the renderer (savestates) or lets it go on.
pub fn set_paused(paused: bool) {
    PAUSED.store(paused, Relaxed);
}

pub fn mip_mode() -> u8 {
    MIP_MODE.load(Relaxed)
}

pub fn set_mip_mode(mode: u8) {
    MIP_MODE.store(mode, Relaxed);
}

/// The ARM clock (MHz) kept from now on; set at once.
pub fn keep_arm_clock(mhz: i32) -> i32 {
    ARM_CLOCK.store(mhz, Relaxed);
    // Safe: a plain system call.
    unsafe { sys::scePowerSetArmClockFrequency(mhz) }
}

/// The settings file's text, or nothing if there is none.
fn read_file(buffer: &mut [u8; MAX_BYTES]) -> &[u8] {
    // Safe: a NUL-terminated path; reads into our buffer only.
    unsafe {
        let fd = sys::sceIoOpen(PATH.as_ptr(), sys::SCE_O_RDONLY, 0);
        if fd < 0 {
            return &[];
        }
        let read = sys::sceIoRead(fd, buffer.as_mut_ptr().cast(), MAX_BYTES as u32);
        sys::sceIoClose(fd);
        &buffer[..read.clamp(0, MAX_BYTES as i32) as usize]
    }
}

/// Reads the settings file and applies it (at the start, before the first
/// frame is drawn).
fn load() {
    let mut buffer = [0u8; MAX_BYTES];
    let text = read_file(&mut buffer);
    let options = Options::parse(text);
    render_log::line(format_args!(
        "options: {} ({} bytes): mip={} slopemip={} smooth={} gamefps={} armclock={} startskip={}\n",
        if text.is_empty() { "defaults, no ux0:data/nativeres/config.txt" } else { "config.txt" },
        text.len(),
        options.mip,
        options.slope_mip as i32,
        options.smooth as i32,
        options.game_fps as i32,
        options.arm_clock,
        options.start_skip
    ));
    set_mip_mode(options.mip);
    // `slopemip=1`: the GE's slope level mode as the PSP has it (off by
    // default); the capture reads it (core texture::SLOPE_MIP).
    nativeres_core::texture::SLOPE_MIP.store(options.slope_mip, Relaxed);
    frame_loop::SMOOTH_TEXTURES.store(options.smooth as u8, Relaxed);
    crate::display_hooks::timings::set_game_fps_label(options.game_fps);
    keep_arm_clock(options.arm_clock);
}

/// Our settings thread: applies the file, puts "NativeRes Options" into
/// Adrenaline's menu and keeps Graphics Filtering in line (menu.rs, every
/// 50 ms), and keeps the ARM clock, also every 50 ms: the system lowers it
/// again after standby and at every PSP reboot (a game's start drops it to
/// 333 MHz; checked every 10 s until 2026-11-20, the game then loaded at
/// 333 MHz for up to 10 s).
unsafe extern "C" fn options_thread(_args: u32, _argp: *mut core::ffi::c_void) -> i32 {
    load();
    let mut menu_installed = false;
    // The 2D graphics look last put into the core (none yet).
    let mut applied_look: Option<u8> = None;
    // Menu tries left before the user log says the entry wasn't found.
    let mut menu_tries_left = 200;
    loop {
        if skipped(start_skip::MENU) {
            // Left out (`startskip=`).
        } else if menu_installed {
            menu::sync();
            menu::hand_back_display();
        } else {
            menu_installed = menu::try_install();
            if menu_installed {
                if menu::installed() {
                    crate::user_log::line(format_args!("OK: \"NativeRes Options\" added to Adrenaline's Settings"));
                } else {
                    crate::user_log::line(format_args!("WARNING: no room for \"NativeRes Options\" in Adrenaline's Settings"));
                }
            } else if menu_tries_left > 0 {
                menu_tries_left -= 1;
                if menu_tries_left == 0 {
                    crate::user_log::line(format_args!(
                        "WARNING: Adrenaline's Settings menu not found after 10 s: no \"NativeRes Options\" entry (Adrenaline version?)"
                    ));
                }
            }
        }
        // The saved 2D graphics look into the core's texel grid when the
        // byte changes (at the start, our menu, "Reset Adrenaline
        // Settings"); the debug `texelgrid` switch holds in between.
        if let Some(byte) = adrenaline::look_byte() {
            if applied_look != Some(byte) {
                applied_look = Some(byte);
                let look = Look::from_saved(byte).unwrap_or(Look::DEFAULT);
                nativeres_core::texel_grid::TEXEL_GRID.store(look.texel_grid(), Relaxed);
            }
        }
        // Our menu closed with a change: Adrenaline's settings file, as
        // Adrenaline saves it (the Graphics Filtering chosen in its menu).
        if crate::options_screen::take_save_request() {
            if let Some(settings) = menu::settings_for_file() {
                let written = adrenaline::save_settings(&settings);
                render_log::line(format_args!("options: Adrenaline's settings saved ({})\n", written));
                if written != CONFIG_BYTES as i32 {
                    crate::user_log::line(format_args!("WARNING: Adrenaline's settings not saved ({:08x})", written as u32));
                }
            }
        }
        // Lines other threads kept (the capture's at a game's start): the
        // file is written here, off the capture and display loops.
        crate::user_log::save();
        crate::blocks::note_free_user_memory();
        let mhz = ARM_CLOCK.load(Relaxed);
        if sys::scePowerGetArmClockFrequency() != mhz {
            sys::scePowerSetArmClockFrequency(mhz);
        }
        sys::sceKernelDelayThread(50 * 1000);
    }
}

/// Starts the settings thread (with the capture, at Adrenaline's start).
pub fn start() {
    // Safe: plain system calls; the entry function matches `ThreadEntry`.
    unsafe {
        let thread = sys::sceKernelCreateThread(
            b"NativeResOptions\0".as_ptr(),
            options_thread,
            0x1000_0100,
            0x2000,
            0,
            0,
            core::ptr::null_mut(),
        );
        sys::note_thread(thread);
        if thread >= 0 {
            sys::sceKernelStartThread(thread, 0, core::ptr::null_mut());
        }
    }
}
