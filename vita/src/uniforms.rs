//! Uniform writes straight into a reserved default uniform buffer, in place
//! of `sceGxmSetUniformDataF` (debug `uniformdirect`, on by default): the
//! floats go to the words the parameter's entry names (core
//! `uniform_layout`). Exact: every parameter that would be written this way
//! is checked once, when it is looked up (`basic_programs::parameter`),
//! against what the library writes into a scratch buffer, the whole uniform
//! and a part of it; the first that differs turns the direct writes off for
//! good (render log line) and all uniforms take the library call again.

use core::ffi::c_void;
use core::sync::atomic::{AtomicU8, Ordering};

use nativeres_core::uniform_layout::{self, BUFFER_WORDS, CATEGORY_UNIFORM};

use crate::gxm::{self, ProgramParameter};
use crate::render_log;

/// 1: direct writes (default), 0: the library call for every uniform. A
/// failed check (`check`) sets it to 0 and `FAILED`.
pub static UNIFORM_DIRECT: AtomicU8 = AtomicU8::new(1);
/// A parameter's check failed: direct writes stay off.
static FAILED: AtomicU8 = AtomicU8::new(0);

/// Debug `uniformdirect 0|1` (1 is refused after a failed check).
pub fn set_direct(on: bool) -> bool {
    if on && FAILED.load(Ordering::Relaxed) != 0 {
        return false;
    }
    UNIFORM_DIRECT.store(on as u8, Ordering::Relaxed);
    true
}

/// The first float and the number of floats of `parameter` in its program's
/// default uniform buffer, if it is written directly.
#[inline]
fn place(parameter: *const ProgramParameter) -> Option<(usize, usize)> {
    let entry = parameter as *const u8;
    // Safe: a parameter of a checked program: its 16-byte entry.
    let (bits, array, index) = unsafe {
        (
            (entry.add(4) as *const u16).read_unaligned(),
            (entry.add(8) as *const u32).read_unaligned(),
            (entry.add(12) as *const u32).read_unaligned(),
        )
    };
    uniform_layout::direct(bits, array, index)
}

/// Sets `count` floats from `data` into uniform buffer `buffer` (as
/// `sceGxmSetUniformDataF` with component offset 0). `parameter` not null.
/// A null `buffer` (its reserve failed: GXM's ring was full) goes to the
/// library, which refuses it, as before: never a store through it.
#[inline]
pub fn set(buffer: *mut c_void, parameter: *const ProgramParameter, count: u32, data: *const f32) {
    if UNIFORM_DIRECT.load(Ordering::Relaxed) != 0 && !buffer.is_null() {
        if let Some((first, total)) = place(parameter) {
            if count as usize <= total {
                let to = (buffer as *mut f32).wrapping_add(first);
                // Safe: `check` saw the library write these floats here, in a
                // buffer reserved for the program the parameter belongs to;
                // `count` floats readable at `data`.
                unsafe {
                    match count {
                        4 => (to as *mut [u32; 4]).write_unaligned((data as *const [u32; 4]).read_unaligned()),
                        _ => core::ptr::copy_nonoverlapping(data, to, count as usize),
                    }
                }
                return;
            }
        }
    }
    // Safe: a reserved buffer, a parameter of the program in use, `count`
    // floats readable at `data`.
    unsafe { gxm::sceGxmSetUniformDataF(buffer, parameter, 0, count, data) };
}

/// A program's default uniform buffer that is written directly.
#[derive(Clone, Copy)]
pub struct Direct(*mut f32);

/// `buffer` for direct writes (`Slot::put`), if they are on and there is one.
#[inline]
pub fn direct(buffer: *mut c_void) -> Option<Direct> {
    (UNIFORM_DIRECT.load(Ordering::Relaxed) != 0 && !buffer.is_null()).then_some(Direct(buffer as *mut f32))
}

/// Where a uniform lies in its program's default buffer, looked up once
/// (`set` reads the parameter's entry again for every write).
#[derive(Clone, Copy)]
pub struct Slot {
    first: u16,
    /// Its floats (0: a uniform the program doesn't have, never written).
    count: u16,
}

impl Slot {
    pub const NONE: Slot = Slot { first: 0, count: 0 };

    /// The slot of `parameter` (null: `NONE`). None: one `set` leaves to the
    /// library.
    pub fn of(parameter: *const ProgramParameter) -> Option<Slot> {
        if parameter.is_null() {
            return Some(Slot::NONE);
        }
        place(parameter).map(|(first, count)| Slot { first: first as u16, count: count as u16 })
    }

    /// The uniform is `data` in `buffer`, one of the program the slot is of.
    #[inline(always)]
    pub fn put<const N: usize>(self, buffer: Direct, data: &[f32; N]) {
        debug_assert!(self.count == 0 || N <= self.count as usize);
        if self.count != 0 {
            // Safe: as in `set`.
            unsafe { (buffer.0.add(self.first as usize) as *mut [f32; N]).write(*data) };
        }
    }

    /// The uniform is `data` in `buffer`, then zeros up to `floats`.
    #[inline]
    pub fn put_padded(self, buffer: Direct, data: &[f32], floats: usize) {
        debug_assert!(data.len() <= floats && floats <= self.count as usize);
        if self.count != 0 {
            // Safe: as in `set`.
            unsafe {
                let to = buffer.0.add(self.first as usize);
                core::ptr::copy_nonoverlapping(data.as_ptr(), to, data.len());
                core::ptr::write_bytes(to.add(data.len()), 0, floats - data.len());
            }
        }
    }
}

/// A word no check pattern has (a large normal float).
const SENTINEL: u32 = 0x7E7E_7E7E;

/// Checks a just looked-up `parameter` (null: nothing): if it is one that
/// `set` writes directly, the library must write the same words. Not hot
/// (once per parameter, when a program is made); 5 KiB of stack.
pub fn check(parameter: *const ProgramParameter) {
    if parameter.is_null() || FAILED.load(Ordering::Relaxed) != 0 {
        return;
    }
    // Safe: plain getters on a parameter of a checked program.
    let category = unsafe { gxm::sceGxmProgramParameterGetCategory(parameter) };
    if category != CATEGORY_UNIFORM as u32 {
        return;
    }
    let Some((first, total)) = place(parameter) else {
        return; // the library call, always
    };
    // The entry as read must be what the library's getters say.
    // Safe: as above.
    let getters = unsafe {
        (
            gxm::sceGxmProgramParameterGetResourceIndex(parameter) as usize,
            gxm::sceGxmProgramParameterGetComponentCount(parameter) * gxm::sceGxmProgramParameterGetArraySize(parameter),
            gxm::sceGxmProgramParameterGetContainerIndex(parameter),
        )
    };
    let mut ok = getters == (first, total as u32, uniform_layout::DEFAULT_CONTAINER as u32);
    // The whole uniform, then its first half (a shorter write, as the
    // directional lights into a set of point lights).
    let mut pattern = [0f32; uniform_layout::MOST_FLOATS as usize];
    for (n, value) in pattern.iter_mut().enumerate() {
        *value = 1000.0 + n as f32;
    }
    for count in [total, total.div_ceil(2)] {
        if !ok {
            break;
        }
        let mut scratch = [SENTINEL; BUFFER_WORDS as usize];
        // Safe: the scratch holds the parameter's words (`place` keeps them
        // inside BUFFER_WORDS); `count` floats of the pattern.
        let result = unsafe { gxm::sceGxmSetUniformDataF(scratch.as_mut_ptr() as *mut c_void, parameter, 0, count as u32, pattern.as_ptr()) };
        ok = result >= 0
            && scratch.iter().enumerate().all(|(word, &value)| {
                let written = word >= first && word < first + count;
                value == if written { pattern[word - first].to_bits() } else { SENTINEL }
            });
    }
    if !ok {
        FAILED.store(1, Ordering::Relaxed);
        UNIFORM_DIRECT.store(0, Ordering::Relaxed);
        render_log::line(format_args!(
            "uniforms: direct writes off: parameter at {:08x} (first {first}, {total} floats) not as the library writes it
",
            parameter as u32
        ));
    }
}
