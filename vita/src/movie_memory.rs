//! The CDRAM a PSP game's movie needs (`gpu_memory::CDRAM_RESERVE`), lent to
//! the split depth (targets.rs `SplitDepth`) or to a screen target
//! (`targets::SCREEN_CDRAM`) while no movie starts.
//!
//! Sony's emulator takes it inside sceAvcdecCreateDecoder, one block of 2
//! MiB, gives it back when the movie ends, and always asks
//! sceAvcdecQueryDecoderMemSize first, ~50 ms before (measured with Need for
//! Speed's two intro movies, 2026-12-13). Both are ScePspemu's imports: our
//! hooks call the loan back (core `loan`), and the decoder is only made once
//! the display thread has given it back at the start of one of its passes
//! (`display_pass`). Without both hooks nothing is lent.

use core::ffi::c_void;
use core::sync::atomic::{AtomicU32, Ordering};

use nativeres_core::loan::Loan;

use crate::gpu_memory::{self, GpuBlock};
use crate::taihen::Hook;
use crate::{render_log, sys, targets};

// Library and function NIDs: vitasdk's db/360.
const SCE_VIDEODEC_NID: u32 = 0x163C_3727;
const QUERY_DECODER_MEM_SIZE_NID: u32 = 0x97E9_5EDB;
const CREATE_DECODER_NID: u32 = 0xE82B_B69B;

static QUERY_SIZE: Hook = Hook::new();
static CREATE_DECODER: Hook = Hook::new();
static LOAN: Loan = Loan::new();

/// Debug `lendcdram` (1, the default): the reserve is lent. 0: given back at
/// the next pass, and kept. 2: lent at every pass, whatever is drawn (a
/// movie's start then always finds it lent: the test of calling it back).
pub static LENDING: AtomicU32 = AtomicU32::new(1);
/// Loans called back by a movie so far, and how long the last one waited.
pub static CALLED_BACK: AtomicU32 = AtomicU32::new(0);
pub static LAST_WAIT_US: AtomicU32 = AtomicU32::new(0);

/// CDRAM that stays free when the depth is lent some.
pub const ALWAYS_FREE: u32 = 512 * 1024;
/// The longest a decoder waits for the display thread. A pass takes at most
/// a few GPU frames; a display thread that stands still longer holds the
/// movie no further (it then finds what is free).
const LONGEST_WAIT_US: u64 = 1_000_000;

type QueryDecoderMemSize = unsafe extern "C" fn(u32, *const c_void, *mut c_void) -> i32;
type CreateDecoder = unsafe extern "C" fn(u32, *mut c_void, *const c_void) -> i32;

/// A decoder is about to be made: the display thread has the time of this
/// call to give the loan back.
unsafe extern "C" fn query_size_hooked(codec: u32, query: *const c_void, info: *mut c_void) -> i32 {
    LOAN.call();
    let next: QueryDecoderMemSize = core::mem::transmute(QUERY_SIZE.next());
    next(codec, query, info)
}

unsafe extern "C" fn create_decoder_hooked(codec: u32, decoder: *mut c_void, query: *const c_void) -> i32 {
    LOAN.call();
    if LOAN.is_lent() {
        let start = sys::now_us();
        while LOAN.is_lent() && sys::now_us() - start < LONGEST_WAIT_US {
            sys::sceKernelDelayThread(500);
        }
        let waited = (sys::now_us() - start) as u32;
        LAST_WAIT_US.store(waited, Ordering::Relaxed);
        render_log::line(format_args!("movie: waited {} us for the lent CDRAM{}\n", waited, if LOAN.is_lent() { ", in vain" } else { "" }));
    }
    let next: CreateDecoder = core::mem::transmute(CREATE_DECODER.next());
    let result = next(codec, decoder, query);
    LOAN.release();
    result
}

/// Sets the hooks: (name, taiHEN's id) each.
pub fn install() -> [(&'static str, i32); 2] {
    const PSPEMU: &[u8] = b"ScePspemu\0";
    // Safe: the hook functions have the hooked functions' signatures and
    // pass the calls on.
    unsafe {
        [
            (
                "ScePspemu sceAvcdecQueryDecoderMemSize",
                QUERY_SIZE.hook_import(PSPEMU, SCE_VIDEODEC_NID, QUERY_DECODER_MEM_SIZE_NID, query_size_hooked as *const c_void),
            ),
            (
                "ScePspemu sceAvcdecCreateDecoder",
                CREATE_DECODER.hook_import(PSPEMU, SCE_VIDEODEC_NID, CREATE_DECODER_NID, create_decoder_hooked as *const c_void),
            ),
        ]
    }
}

/// Display thread: CDRAM out of the movies' reserve; None while a movie
/// needs it, without our hooks or if less than `keep` would stay free. Given
/// back with `give_back`.
pub fn borrow_cdram(name: &'static [u8], bytes: u32, keep: u32) -> Option<GpuBlock> {
    if LENDING.load(Ordering::Relaxed) == 0 || QUERY_SIZE.id() < 0 || CREATE_DECODER.id() < 0 {
        return None;
    }
    LOAN.borrow(|| gpu_memory::for_gpu_cdram_keeping(name, bytes, keep))
}

/// Display thread: the borrowed block is freed.
pub fn give_back() {
    LOAN.give_back();
}

/// Display thread, at the start of each pass, no scene of ours open: a loan
/// called back is given back.
pub fn display_pass(targets: &mut targets::Targets) {
    let called_back = LOAN.is_called_back();
    let lending = LENDING.load(Ordering::Relaxed);
    if called_back || (LOAN.is_lent() && lending == 0) {
        CALLED_BACK.fetch_add(called_back as u32, Ordering::Relaxed);
        targets.release_screen_cdram();
        targets::release_split_depth();
    } else if lending == 2 {
        targets::Targets::can_carry();
    }
}

/// Display thread, the game was quit: the next one starts with the reserve
/// whole.
pub fn leave_game(targets: &mut targets::Targets) {
    if LOAN.is_lent() {
        targets.release_screen_cdram();
        targets::release_split_depth();
    }
}
