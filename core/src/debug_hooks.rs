//! Debug hooks: named points in the renderer where a debugging tool built on
//! top of it (the development plugin) can run its own code, like an event
//! handler: it registers a function for a point (`set`), and the renderer
//! calls it whenever it reaches that point (`call`, `span`).
//!
//! Only with the `debug-hooks` feature. Without it (the release plugin)
//! `call`/`span` are empty inline functions: nothing of this is in the
//! binary, not even a check. With it, a point costs one load while nothing is
//! registered: keep points coarse (per job, copy, frame, wait).
//!
//! What `a` and `b` mean, per point:
//!
//! | Point | where | a | b | returns |
//! |---|---|---|---|---|
//! | `Render` | display thread, a frame drawn (`frame_loop`) | start us | end us | - |
//! | `Copy` | copier, a job's memory copied (`copy_thread`) | start us | end us | - |
//! | `PoolWait` | display thread waits for the GPU (`frame_pool`) | `BEGIN`/`END` | 0 / begin's value | begin: a token |
//! | `Texture` | texture worker refreshes a texture (`textures`) | `BEGIN`/`END` | 0 / begin's value | begin: a token |
//! | `PartStart` | a measuring part of `cycles` starts | part | - | the value `PartEnd` gets |
//! | `PartEnd` | that part ends | part | `PartStart`'s value (0: started before the hook) | - |
//! | `Draw` | display thread, a textured frame draw just issued (`draw.rs`, after its `sceGxmDraw`) | index address | index count \| primitive type (bits 24..31) | - |
//! | `FragmentMade` | a fragment program was made (`basic_programs::fragment_program`) | the program | address of three words: its patcher id, its blend info (or null), the vertex program's GXP it is linked to | - |
//! | `FragmentSet` | display thread, a frame draw is about to set its fragment program (`draw.rs`) | the program | 0 | 0, or another fragment program to set in its place |
//! | `VertexMade` | a vertex program was made (`basic_programs::vertex_program`) | the program | address of five words: its patcher id, its attributes (address, count), its streams (address, count) | - |
//! | `VertexSet` | display thread, a frame draw is about to set its vertex program (`draw.rs`) | the program | 0 | 0, or another vertex program to set in its place |
//! | `VertexUniforms` | display thread, a default uniform buffer was reserved for the vertex program that is set (`draw.rs`); the renderer writes all of that program's uniforms right after | the buffer | 0 | - |
//! | `DepthState` | display thread, a frame draw's scissor, depth test and culling were just set (`draw::draw_state`); a tool may change the GXM depth state for it | address of the `Draw` | 0 | - |
//! | `RingEvent` | capture thread, an event read from the PSP plugin's ring, before it is handled | its type (`event_ring::EVENT_*`) \| for a flip, the number the frame it ends gets (`Frame::frame_number`) << 8 | its PSP time (`RawEvent::psp_time_us`) | - |
//! | `LcdSync` | display thread, Sony's own `sceCompatLCDCSync` (the rest of the LCD-sync wait after our sleep, `display_hooks`) | `BEGIN`/`END` | 0 / begin's value | begin: a token |
//! | `LcdSleep` | display thread, our sleep toward the LCD refresh just ended (`display_hooks`, before `LcdSync`) | the time it was to end | the time it began | - |
//! | `DrawAdded` | capture thread (its own raw draws, `frame_builder`) or recorder thread (the frame's), a new draw appended to a draw list (`frame::Geometry`; not when merged into the one before) | the list's draw count after it | the list's draws array (its address) | - |
//! | `EarlyCheckpoint` | capture thread, a checkpoint of the frame being recorded published for the display (`early_frame::EarlyBoard::checkpoint`, only while `early_frame::ENABLED`) | the board's generation | checkpoints published this frame | - |
//! | `FrameEnd` | capture thread, a step of a frame's end, flip read to publish: 0 `finish_recording` begins, 1 the stream finished, 8 the builder's direct indices copied into the frame, 2 the builder's `finish_frame` done, 3 palette hashes resolved, 4 before the ring write, 5 after it, 6 `finish_recording` done, 7 just before `frames::publish`, 9 an event's handling begins (`capture.rs`) | the step | step 8: the direct indices copied, else 0 | - |
//! | `SceneKick` | display thread, the frame's draws just before they are handed to the GPU (`frame_loop`, `display_hooks`): the first scene of a split ended, a mid-scene flush, the frame's last scene ended | 0 the first scene's `sceGxmEndScene`, 1 a `sceGxmMidSceneFlush`, 2 the last scene's `sceGxmEndScene`, 3 the display's scene (`display_hooks`, the pass that shows a frame; used only where vita2d passes no notifications), 4 a scene before the last of a frame drawn in several (`draw_runs`) | for 2: the frame pool's fragment notification value (its segment), else 0 | 0, or the address of two `gxm::Notification`s (vertex, fragment) passed to the call (a flush takes only the vertex one, the last scene only the vertex one: its fragment one is the frame pool's) |
//! | `GpuDrain` | display thread, a `sceGxmFinish` (all queued GPU work drained) just returned (`gxm::finish`) | the caller, a [`drain`] site | the process time (us) before the call, 0 if the hook was set during it | - |
//! | `Viewport` | display thread, a frame's draws are about to set the GXM viewport (`draw::set_viewport`); a tool may change its values | address of the six floats (x offset, x scale, y offset, y scale, z offset, z scale) | 0 | - |
//! | `DrawJoined` | capture thread, a memo draw joined to the draw before (`frame::Geometry::finish_raw_memo_draw`); also the memo cleared (`index_memo::IndexMemo::clear`) | the joined draw's first corner in the index memo; `u32::MAX`: the memo was cleared (its places are used anew) | the joining part's first corner \| the words between them (0, or a strip bridge) << 24 | - |
//! | `DrawIssue` | display thread, a textured frame draw about to be issued (`draw.rs`, before its `sceGxmDraw`) | address of six words: the index address, the index count, the primitive type, `Draw::first_index`, the vertex stream (stream 0, set), `Draw::vertex_format` | 0 | 0, or not 0 if the tool issued the draw itself (the renderer then doesn't) |
//! | `GpuLab` | display thread, a frame's draws done, its target scene still open (`draw::draw_tests`): a tool may draw test geometry with GXM itself (then `draw::forget_gxm_state`) | the target's width | its height | - |
//! | `PoolBlock` | display thread, the frame pool's memory block is about to be made (`frame_pool`; again every `BLOCK_RETRY_SEGMENTS` until it is) | its bytes | 0 | 0, or not 0: this try fails |
//! | `TextureSet` | display thread, a frame draw is about to set its texture (`draw.rs`, its programs set) | address of the `gxm::Texture` | 0 | 0, or the address of another one to set in its place |
//! | `DrawStep` | display thread, a step of drawing a frame begins and the one before it ends ([`step`]) | the step, a [`steps`] value | for `steps::DRAW` the draw's index, else 0 | - |
//!
//! Times are the process time in us (low 32 bits). A hook on `PartStart` /
//! `PartEnd` takes over the `cycles` parts that are measured
//! (`cycles::MEASURED`) from the cycle counting.

/// The points (see the table above).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Point {
    Render,
    Copy,
    PoolWait,
    Texture,
    PartStart,
    PartEnd,
    Draw,
    FragmentMade,
    FragmentSet,
    VertexMade,
    VertexSet,
    VertexUniforms,
    DepthState,
    RingEvent,
    LcdSync,
    LcdSleep,
    DrawAdded,
    EarlyCheckpoint,
    FrameEnd,
    SceneKick,
    GpuDrain,
    Viewport,
    DrawJoined,
    DrawIssue,
    GpuLab,
    PoolBlock,
    DrawStep,
    TextureSet,
}

pub const POINTS: usize = 28;

/// The steps of drawing a frame, `a` of [`Point::DrawStep`]: each lasts until
/// the next one begins, on the display thread.
pub mod steps {
    /// Outside `frame_loop::render_frame`.
    pub const OUTSIDE: u32 = 0;
    /// Waiting for a frame to be recorded, or for the GPU.
    pub const WAIT: u32 = 1;
    /// A frame begins: its textures, targets, palettes.
    pub const FRAME: u32 = 2;
    /// Between the scenes' draws: scenes begun and ended.
    pub const SCENE: u32 = 3;
    /// A draw begins (`b`: its index in the frame): what the loop asks of it.
    pub const DRAW: u32 = 4;
    /// Its scissor, depth test and culling.
    pub const STATE: u32 = 5;
    /// The black texels of an off-screen target it reads.
    pub const BLACK: u32 = 6;
    /// Whether it is on the texel grid.
    pub const GRID: u32 = 7;
    /// The centre texels and the GE's filter.
    pub const FILTER: u32 = 8;
    pub const INDICES: u32 = 9;
    /// Triangles next to the camera.
    pub const NEAR: u32 = 10;
    /// Triangles of alpha 0.
    pub const ZERO_ALPHA: u32 = 11;
    /// Its kind looked up.
    pub const KIND: u32 = 12;
    /// Everything decided anew: a draw of no known kind.
    pub const DECIDE: u32 = 13;
    pub const PROGRAMS: u32 = 14;
    /// GXM's room for the vertex uniforms.
    pub const RESERVE: u32 = 15;
    pub const VERTEX_UNIFORMS: u32 = 16;
    pub const FRAGMENT_UNIFORMS: u32 = 17;
    pub const TEXTURE: u32 = 18;
    /// The vertex stream and sceGxmDraw.
    pub const ISSUE: u32 = 19;
    /// What it leaves in its target.
    pub const CONTENTS: u32 = 20;
    /// An untextured draw, whole.
    pub const COLORED: u32 = 21;
    /// Whether it lies at one depth.
    pub const PLANE: u32 = 22;
    /// In `DECIDE`: whether its source is opaque, its alpha test needed.
    pub const OPAQUE: u32 = 23;
    /// Whether its fog changes anything.
    pub const FOG: u32 = 24;
    /// Its programs chosen, after those two.
    pub const CHOOSE: u32 = 25;
    /// Its screen-space vertices copied for the GPU, triangles of black texels left out.
    pub const VERTICES: u32 = 26;
    pub const NAMES: [&str; 27] = [
        "outside", "wait", "frame", "scene", "draw", "state", "black", "grid", "filter", "indices", "near", "zero_alpha", "kind", "decide",
        "programs", "reserve", "vertex_uniforms", "fragment_uniforms", "texture", "issue", "contents", "colored", "plane", "opaque", "fog", "choose", "vertices",
    ];
}

/// Step `step` ([`steps`]) of drawing a frame begins. There are ~12 a draw, so
/// without a hook this is one load.
#[inline(always)]
pub fn step(step: u32, draw: u32) {
    if hooked(Point::DrawStep) {
        call(Point::DrawStep, step, draw);
    }
}

/// The callers of `sceGxmFinish`, `a` of [`Point::GpuDrain`].
pub mod drain {
    /// Debug `scenefinish 1`: after every scene of our frames.
    pub const SCENE_FINISH: u32 = 0;
    /// Debug `gputime 2`: before a frame's scene.
    pub const MEASURE_BEFORE: u32 = 1;
    /// Debug `gputime`: after a frame's scene.
    pub const MEASURE_AFTER: u32 = 2;
    /// The frame pool lost track of the GPU (`frame_pool`).
    pub const FRAME_POOL: u32 = 3;
    /// A render target freed to be made at another size (`targets` destroy).
    pub const TARGET_DESTROY: u32 = 4;
    /// A render target destroyed at once, not retired (`targets`).
    pub const TARGET_RETIRE: u32 = 5;
    /// The split depth's CDRAM given back (`targets`).
    pub const SPLIT_DEPTH: u32 = 6;
    /// A target seeded with Sony's picture (`targets`).
    pub const SEED_FROM_SONY: u32 = 7;
    /// The texture cache's retired list full (`textures`).
    pub const TEXTURE_RETIRED: u32 = 8;
    /// Debug unswizzle checks (`unswizzle`).
    pub const UNSWIZZLE_CHECK: u32 = 9;
    pub const SITES: usize = 10;
}

/// `a` of a `span` point at its begin and end.
pub const BEGIN: u32 = 0;
pub const END: u32 = 1;

/// A registered hook: the point, `a`, `b` (see the table) -> a value.
pub type Hook = fn(point: Point, a: u32, b: u32) -> u32;

/// Whether this build has the hooks at all.
pub const ENABLED: bool = cfg!(feature = "debug-hooks");

#[cfg(feature = "debug-hooks")]
static HOOKS: [core::sync::atomic::AtomicPtr<()>; POINTS] = [const { core::sync::atomic::AtomicPtr::new(core::ptr::null_mut()) }; POINTS];

/// Registers `hook` for `point` (`None`: removes it). Without the feature
/// nothing is ever called.
pub fn set(point: Point, hook: Option<Hook>) {
    #[cfg(feature = "debug-hooks")]
    HOOKS[point as usize].store(hook.map_or(core::ptr::null_mut(), |hook| hook as *mut ()), core::sync::atomic::Ordering::Release);
    #[cfg(not(feature = "debug-hooks"))]
    let _ = (point, hook);
}

/// Whether a hook is registered for `point`.
#[inline(always)]
pub fn hooked(point: Point) -> bool {
    #[cfg(feature = "debug-hooks")]
    return !HOOKS[point as usize].load(core::sync::atomic::Ordering::Relaxed).is_null();
    #[cfg(not(feature = "debug-hooks"))]
    {
        let _ = point;
        false
    }
}

/// Reaching `point`: calls its hook if one is registered (else 0).
#[inline(always)]
pub fn call(point: Point, a: u32, b: u32) -> u32 {
    #[cfg(feature = "debug-hooks")]
    {
        let hook = HOOKS[point as usize].load(core::sync::atomic::Ordering::Acquire);
        if !hook.is_null() {
            return call_registered(hook, point, a, b);
        }
    }
    #[cfg(not(feature = "debug-hooks"))]
    let _ = (point, a, b);
    0
}

/// The call itself, kept out of the inlined check.
#[cfg(feature = "debug-hooks")]
#[cold]
#[inline(never)]
fn call_registered(hook: *mut (), point: Point, a: u32, b: u32) -> u32 {
    // Safe: only `set` stores here, from a `Hook`.
    let hook: Hook = unsafe { core::mem::transmute(hook) };
    hook(point, a, b)
}

/// A `span` point: its hook is called with `BEGIN` now and with `END` (and
/// the begin's value) when the guard is dropped.
#[inline(always)]
pub fn span(point: Point) -> Span {
    #[cfg(feature = "debug-hooks")]
    if hooked(point) {
        return Span { point, token: call(point, BEGIN, 0), on: true };
    }
    Span { point, token: 0, on: false }
}

/// See [`span`].
pub struct Span {
    point: Point,
    token: u32,
    on: bool,
}

impl Drop for Span {
    #[inline(always)]
    fn drop(&mut self) {
        if ENABLED && self.on {
            call(self.point, END, self.token);
        }
    }
}

#[cfg(all(test, feature = "debug-hooks", feature = "instrument"))]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static CALLS: Mutex<Vec<(Point, u32, u32)>> = Mutex::new(Vec::new());

    fn record(point: Point, a: u32, b: u32) -> u32 {
        CALLS.lock().unwrap().push((point, a, b));
        if point == Point::PartStart {
            return 500 + a;
        }
        if a == BEGIN { 77 } else { 0 }
    }

    fn taken() -> Vec<(Point, u32, u32)> {
        core::mem::take(&mut *CALLS.lock().unwrap())
    }

    /// One test: the hooks are global.
    #[test]
    fn registered_hooks_run_where_the_renderer_reaches_their_point() {
        use crate::cycles;
        use core::sync::atomic::Ordering;
        // Nothing registered: nothing called, spans inert.
        call(Point::Copy, 1, 2);
        drop(span(Point::PoolWait));
        assert!(taken().is_empty());

        // A plain point gets its two values; a span gets BEGIN, then END
        // with the begin's value.
        set(Point::Copy, Some(record));
        set(Point::PoolWait, Some(record));
        call(Point::Copy, 1, 2);
        drop(span(Point::PoolWait));
        assert_eq!(taken(), vec![(Point::Copy, 1, 2), (Point::PoolWait, BEGIN, 0), (Point::PoolWait, END, 77)]);
        // Other points stay quiet.
        call(Point::Render, 1, 2);
        assert!(taken().is_empty());

        // Hooks on the parts take over measured cycles parts: PartEnd gets
        // PartStart's value, and nothing is counted as cycles.
        cycles::MEASURED.store(1 << cycles::JOBS, Ordering::Relaxed);
        set(Point::PartStart, Some(record));
        set(Point::PartEnd, Some(record));
        cycles::add(cycles::JOBS, cycles::start(cycles::JOBS));
        let jobs = cycles::JOBS as u32;
        assert_eq!(taken(), vec![(Point::PartStart, jobs, 0), (Point::PartEnd, jobs, 500 + jobs)]);
        assert_eq!(cycles::ENTRIES[cycles::JOBS].load(Ordering::Relaxed), 0);
        // A part that started before the hook: PartEnd with 0 (the hook
        // decides; the timeline drops it).
        set(Point::PartStart, None);
        let before = cycles::start(cycles::JOBS);
        set(Point::PartStart, Some(record));
        cycles::add(cycles::JOBS, before);
        assert_eq!(taken(), vec![(Point::PartEnd, jobs, before)]);
        cycles::MEASURED.store(0, Ordering::Relaxed);
        cycles::clear();

        for point in [Point::Copy, Point::PoolWait, Point::PartStart, Point::PartEnd] {
            set(point, None);
        }
        call(Point::Copy, 1, 2);
        assert!(taken().is_empty());
    }
}
