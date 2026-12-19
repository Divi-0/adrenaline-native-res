//! Frees what Adrenaline's vita2d leaves of the textures it frees
//! (nativeres_core::texture_leftovers has the why and the pairing).
//!
//! Adrenaline v8.0.2's menu makes a texture per savestate each time it
//! opens; closing it frees their pictures but neither their depth buffers
//! (160 KiB each) nor their render targets: 1,464 KiB less main memory
//! per opening with six savestates, and with our renderer's memory in use
//! only about 5 MiB are free ("NativeRes Options" stopped opening after
//! three openings, 2026-12-19).
//!
//! We watch AdrenalineUser's calls that make and free a texture's parts
//! (its imports of sceKernelAllocMemBlock / sceKernelFreeMemBlock and
//! sceGxmCreateRenderTarget / sceGxmDestroyRenderTarget) and, a moment
//! after a texture's picture was freed, destroy the target and free the
//! depth buffer if they are still there. Nothing draws into them: they
//! are parts of a texture that no longer exists.

use core::ffi::c_void;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use nativeres_core::texture_leftovers::Leftovers;

use crate::blocks::SpinLocked;
use crate::taihen::Hook;
use crate::{gxm, render_log, sys};

const ADRENALINE_USER: &[u8] = b"AdrenalineUser\0";
const SCE_SYSMEM_NID: u32 = 0x37FE_725A;
const ALLOC_MEM_BLOCK_NID: u32 = 0xB9D5_EBDE;
const FREE_MEM_BLOCK_NID: u32 = 0xA91E_15EE;
const SCE_GXM_NID: u32 = 0xF76B_66BD;
const CREATE_RENDER_TARGET_NID: u32 = 0x207A_F96B;
const DESTROY_RENDER_TARGET_NID: u32 = 0x0B94_C50A;

/// vita2d's name for every block of GPU memory it allocates (`gpu_alloc`).
const VITA2D_BLOCK_NAME: &[u8] = b"gpu_mem\0";
/// From the picture's free to ours: vita2d's own frees of the same
/// texture (a version that has them) are long done, and so is the last
/// scene that could have used the texture.
const WAIT_US: u64 = 300_000;

static ALLOC: Hook = Hook::new();
static FREE: Hook = Hook::new();
static CREATE_TARGET: Hook = Hook::new();
static DESTROY_TARGET: Hook = Hook::new();

/// Textures are made by the thread that opens the menu and freed by the
/// display thread.
static LEFTOVERS: SpinLocked<Leftovers> = SpinLocked::new(Leftovers::new());
/// A freed texture may have something left (`display_pass` looks).
static WAITING: AtomicBool = AtomicBool::new(false);
/// What the batch being freed came to, for its one log line.
static BATCH_TEXTURES: AtomicU32 = AtomicU32::new(0);
static BATCH_BYTES: AtomicU32 = AtomicU32::new(0);

type AllocMemBlock = unsafe extern "C" fn(*const u8, u32, u32, *mut c_void) -> i32;
type FreeMemBlock = unsafe extern "C" fn(i32) -> i32;
type CreateRenderTarget = unsafe extern "C" fn(*const gxm::RenderTargetParams, *mut *mut gxm::RenderTarget) -> i32;
type DestroyRenderTarget = unsafe extern "C" fn(*mut gxm::RenderTarget) -> i32;

/// True if the NUL-terminated `name` is vita2d's block name.
unsafe fn is_vita2d_block(name: *const u8) -> bool {
    !name.is_null() && VITA2D_BLOCK_NAME.iter().enumerate().all(|(index, &byte)| name.add(index).read() == byte)
}

unsafe extern "C" fn alloc_hooked(name: *const u8, block_type: u32, bytes: u32, options: *mut c_void) -> i32 {
    let next: AllocMemBlock = core::mem::transmute(ALLOC.next());
    let uid = next(name, block_type, bytes, options);
    if uid >= 0 && is_vita2d_block(name) {
        let thread = sys::sceKernelGetThreadId();
        let uncached = block_type == sys::SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE;
        LEFTOVERS.with(|leftovers| leftovers.block_made(thread, uid, bytes, uncached));
    }
    uid
}

unsafe extern "C" fn free_hooked(uid: i32) -> i32 {
    let next: FreeMemBlock = core::mem::transmute(FREE.next());
    let result = next(uid);
    if result >= 0 && LEFTOVERS.with(|leftovers| leftovers.block_freed(uid, sys::now_us())) {
        WAITING.store(true, Relaxed);
    }
    result
}

unsafe extern "C" fn create_target_hooked(params: *const gxm::RenderTargetParams, target: *mut *mut gxm::RenderTarget) -> i32 {
    let next: CreateRenderTarget = core::mem::transmute(CREATE_TARGET.next());
    let result = next(params, target);
    if result >= 0 && !params.is_null() && !target.is_null() {
        let thread = sys::sceKernelGetThreadId();
        let (width, height) = ((*params).width as u32, (*params).height as u32);
        let made = *target as usize;
        LEFTOVERS.with(|leftovers| leftovers.target_made(thread, made, width, height));
    }
    result
}

unsafe extern "C" fn destroy_target_hooked(target: *mut gxm::RenderTarget) -> i32 {
    let next: DestroyRenderTarget = core::mem::transmute(DESTROY_TARGET.next());
    let result = next(target);
    if result >= 0 {
        LEFTOVERS.with(|leftovers| leftovers.target_destroyed(target as usize));
    }
    result
}

/// Sets the hooks: (name, taiHEN's id) each. Without them the leak stays
/// as it is in Adrenaline alone; all else works.
pub fn install() -> [(&'static str, i32); 4] {
    // Safe: the hook functions have the hooked functions' signatures and
    // pass the calls on.
    unsafe {
        [
            ("sceKernelAllocMemBlock", ALLOC.hook_import(ADRENALINE_USER, SCE_SYSMEM_NID, ALLOC_MEM_BLOCK_NID, alloc_hooked as *const c_void)),
            ("sceKernelFreeMemBlock", FREE.hook_import(ADRENALINE_USER, SCE_SYSMEM_NID, FREE_MEM_BLOCK_NID, free_hooked as *const c_void)),
            (
                "sceGxmCreateRenderTarget",
                CREATE_TARGET.hook_import(ADRENALINE_USER, SCE_GXM_NID, CREATE_RENDER_TARGET_NID, create_target_hooked as *const c_void),
            ),
            (
                "sceGxmDestroyRenderTarget",
                DESTROY_TARGET.hook_import(ADRENALINE_USER, SCE_GXM_NID, DESTROY_RENDER_TARGET_NID, destroy_target_hooked as *const c_void),
            ),
        ]
    }
}

/// Display thread, once per pass of Adrenaline's loop: frees what one
/// freed texture left, once its wait is over.
pub fn display_pass() {
    if !WAITING.load(Relaxed) {
        return;
    }
    let (left, waiting) = LEFTOVERS.with(|leftovers| {
        let left = leftovers.take(sys::now_us(), WAIT_US);
        (left, leftovers.waiting())
    });
    if let Some(left) = left {
        // Safe: parts of a texture vita2d freed (its picture's block is
        // gone) and left behind; no scene uses them.
        unsafe {
            if let Some(target) = left.target {
                gxm::sceGxmDestroyRenderTarget(target as *mut gxm::RenderTarget);
            }
            if let Some(uid) = left.depth_block {
                let mut base: *mut c_void = core::ptr::null_mut();
                if sys::sceKernelGetMemBlockBase(uid, &mut base) >= 0 {
                    gxm::sceGxmUnmapMemory(base);
                    sys::sceKernelFreeMemBlock(uid);
                }
            }
        }
        BATCH_TEXTURES.fetch_add(1, Relaxed);
        BATCH_BYTES.fetch_add(left.depth_bytes, Relaxed);
    }
    if !waiting {
        WAITING.store(false, Relaxed);
        let textures = BATCH_TEXTURES.swap(0, Relaxed);
        let bytes = BATCH_BYTES.swap(0, Relaxed);
        if textures != 0 {
            render_log::line(format_args!(
                "vita2d: {} freed textures had their render targets and depth buffers left ({} KiB), freed\n",
                textures,
                bytes / 1024
            ));
        }
    }
}
