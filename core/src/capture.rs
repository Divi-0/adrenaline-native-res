//! Follows the game's GE calls (as reported by the PSP plugin) and walks the
//! submitted display lists in the order the GE would execute them.
//!
//! The GE runs one list at a time, in queue order. A list that has reached
//! its stall address blocks the lists behind it until the game moves the
//! stall address, so we only ever walk the list at the front of the queue.

use crate::called_lists::CalledList;
use crate::command::{op, Command};
use crate::display_list::{walk, CommandVisitor, DisplayList, WalkResult};
use crate::draw_stream::DrawStream;
use crate::frame::Frame;
use crate::frame_builder::FrameBuilder;
use crate::ge_context::ContextTable;
use crate::ge_state::GeState;
use crate::ge_writes::{GeWrites, Overlaid};
use crate::memory::{physical, PspMemory};
use crate::prim_batch::PrimBatch;
use crate::recorder::{DrawStateCache, LoadedPalette, Recorder};
use crate::snapshot::{Reader, Writer, SNAPSHOT_VERSION};
use crate::stats::{DisplayedFramebuffer, FrameStats};

/// How many lists can be queued at once. The PSP allows 64.
const QUEUE_CAPACITY: usize = 64;

/// Safety limit for one walk, to survive endless loops in a list.
const MAX_COMMANDS_PER_WALK: u32 = 500_000;

/// Debug switch `resample` (1, the default): at a flip that walks on in a
/// list the GE paused, the frame's textures count as not sampled yet, so a
/// texture drawn again after the resume is sampled again
/// (`Frame::texture_samples`): its sample is then the data the frame's last
/// draws with it used, which the display's decode is checked against
/// (texture_cache `shows_other_pixels`). The game runs while the GE waits
/// and may rewrite it meanwhile (Kenka Bancho's fight afterimage: the trail
/// copied into the RAM texture the overlay after the resume adds). 0: the
/// first draw's sample, as before 2026-12-09.
pub static RESAMPLE_AFTER_RESUME: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Debug switch `pausewalk` (1, the default): a walk that reaches a GE PAUSE
/// (`WalkResult::Paused`) walks on at once, in the same frame, and the flip
/// samples the frame's textures again (`RESAMPLE_AFTER_RESUME`). The GE
/// draws the list's rest only after sceGeContinue, after the flip, but the
/// game holds the list's memory unchanged only until then: Kenka Bancho
/// writes its list for two frames later into the same memory right after
/// the flip (2026-12-09, measured per 1 KiB block between the plugin's events), and the plugin holds the game
/// only at its GE sync, which comes before the flip and waits for this
/// walk. Walked at the flip, the rest raced the game's writer: its new
/// head's PAUSE read as a second one, lavender frames. 0: the walk waits at
/// the pause and the flip walks on (as from 2026-12-05 to 2026-12-09). A
/// game that wrote the commands after the pause point while the GE waits
/// would need the flip's way.
pub static WALK_ON_AT_PAUSE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// A physical address in VRAM or one of its mirrors.
fn is_vram(address: u32) -> bool {
    (0x0400_0000..0x0480_0000).contains(&physical(address))
}

/// What the game did, as recorded by the PSP plugin.
/// The ring's event types (`event_ring::EVENT_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// sceGeListEnQueue. `id` is negative if the call failed. `context`:
    /// where the GE saves its state for the list's run (0 = none).
    ListEnqueued { list: u32, stall: u32, id: i32, context: u32 },
    /// sceGeListEnQueueHead: like `ListEnqueued`, but runs first.
    ListEnqueuedAtHead { list: u32, stall: u32, id: i32, context: u32 },
    /// sceGeSaveContext / sceGeRestoreContext (`ge_context`); `ok`: the
    /// call succeeded (it fails while lists run).
    ContextSaved { address: u32, ok: bool },
    ContextRestored { address: u32, ok: bool },
    /// sceGeListUpdateStallAddr.
    StallUpdated { id: i32, stall: u32 },
    /// sceDisplaySetFrameBuf: the frame is finished.
    FramebufferShown { address: u32, stride: u32, pixel_format: u32 },
    /// The GE's own registers and matrices, read by the plugin because we
    /// asked (`event_ring::EVENT_GE_STATE`): the block's address; `ok`: all
    /// reads succeeded.
    GeStateTaken { address: u32, ok: bool, psp_us: u32 },
    /// A short list the game calls from its own stack, sent by the plugin
    /// before the event that lets the GE run the call (`called_lists`).
    ListCalled(CalledList),
}

use crate::event_ring::{
    EVENT_CALLED_LIST, EVENT_FRAMEBUFFER_FLIP, EVENT_GE_RESTORE_CONTEXT, EVENT_GE_SAVE_CONTEXT, EVENT_GE_STATE, EVENT_LIST_ENQUEUE,
    EVENT_LIST_ENQUEUE_HEAD, EVENT_STALL_UPDATE, GE_STATE_WORDS,
};

impl Event {
    /// From an event as the PSP plugin writes it into the ring.
    pub fn from_ring(event_type: u32, args: [u32; 4]) -> Option<Event> {
        Some(match event_type {
            EVENT_LIST_ENQUEUE => Event::ListEnqueued { list: args[0], stall: args[1], id: args[2] as i32, context: args[3] },
            EVENT_LIST_ENQUEUE_HEAD => {
                Event::ListEnqueuedAtHead { list: args[0], stall: args[1], id: args[2] as i32, context: args[3] }
            }
            EVENT_GE_SAVE_CONTEXT => Event::ContextSaved { address: args[0], ok: args[1] as i32 >= 0 },
            EVENT_GE_RESTORE_CONTEXT => Event::ContextRestored { address: args[0], ok: args[1] as i32 >= 0 },
            EVENT_STALL_UPDATE => Event::StallUpdated { id: args[0] as i32, stall: args[1] },
            EVENT_GE_STATE => Event::GeStateTaken { address: args[0], ok: args[2] == 0, psp_us: args[3] },
            EVENT_CALLED_LIST => Event::ListCalled(CalledList { address: physical(args[0]), words: [args[1], args[2], args[3]] }),
            EVENT_FRAMEBUFFER_FLIP => {
                Event::FramebufferShown { address: args[0], stride: args[1], pixel_format: args[2] }
            }
            _ => return None,
        })
    }
}

pub struct Capture {
    /// Lists in execution order; `queue[0]` is the one the GE is running.
    queue: [DisplayList; QUEUE_CAPACITY],
    queue_len: usize,
    ge: GeState,
    palette: LoadedPalette,
    /// The last draw's state, for the next draw (see `recorder`).
    draw_states: DrawStateCache,
    /// Draws waiting for their vertices to be recorded (see `draw_stream`).
    stream: DrawStream,
    /// What block transfers wrote this frame; the walk reads memory
    /// through it (see `ge_writes`).
    ge_writes: GeWrites,
    current_frame: FrameStats,
    frames_completed: u32,
    /// SCREEN_OFFSET_X at the last frame's end (`FrameStats::screen_offset_x_changed`).
    last_screen_offset_x: u32,
    /// The depth the last frame left everywhere in the depth buffer
    /// (`depth_carry::end_depth`); NaN: unknown.
    depth_carry: f32,
    /// The framebuffer the last flip showed (physical; 0: none yet this
    /// session): on the screen while the next frame is drawn
    /// (`drawn_while_shown`).
    flip_before: u32,
    /// The last frames' glow sprites, for those the display doesn't draw.
    feedback: crate::feedback::History,
    /// A new session started and the GE's own state hasn't come yet
    /// (`start_session`, `Event::GeStateTaken`).
    waiting_for_ge_state: bool,
    /// A walk stopping at a VRAM address keeps its list queued there
    /// (`vram_wait`) instead of dropping it: the Vita side gets the block
    /// copied and resumes the walk (`resume_after_vram`) or gives up
    /// (`give_up_vram`). Off in the PC replay (nothing would copy).
    pub vram_waits: bool,
    /// The VRAM address the front list's walk stopped at, waiting.
    vram_wait: Option<u32>,
    /// Only follow the lists, without statistics or recording draws. For
    /// timing the walk on its own (`bench`); wrong for anything else.
    pub walk_only: bool,
    /// GE states saved by lists with a context and sceGeSaveContext.
    contexts: ContextTable,
    /// Writes the draws the GPU takes raw on this thread (`frame_builder`).
    builder: FrameBuilder,
    /// Where curves are tessellated (`recorder::record_curve`).
    curves: crate::patch::CurveScratch,
    /// Curves whose tiles the next same one copies (`patch::MEMO`).
    curve_memo: crate::patch::CurveMemo,
    /// Lists called again in a walk (`list_memo`; `None`: every call walked).
    lists: Option<&'static mut crate::list_memo::ListMemo>,
    /// `WALK_ON_AT_PAUSE` for this capture (tests); None: the switch.
    pub walk_on_at_pause: Option<bool>,
    /// The frame walked on at a PAUSE: its flip samples the textures again.
    sample_at_flip: bool,
}

impl Capture {
    pub const fn new() -> Capture {
        Capture {
            queue: [DisplayList::EMPTY; QUEUE_CAPACITY],
            queue_len: 0,
            ge: GeState::new(),
            palette: LoadedPalette::new(),
            draw_states: DrawStateCache::new(),
            stream: DrawStream::new(),
            ge_writes: GeWrites::new(),
            current_frame: FrameStats::new(),
            frames_completed: 0,
            last_screen_offset_x: 0,
            depth_carry: f32::NAN,
            flip_before: 0,
            feedback: crate::feedback::History::new(),
            waiting_for_ge_state: false,
            vram_waits: false,
            vram_wait: None,
            walk_only: false,
            contexts: ContextTable::new(),
            builder: FrameBuilder::new(),
            curves: crate::patch::CurveScratch::new(),
            curve_memo: crate::patch::CurveMemo::new(),
            lists: None,
            walk_on_at_pause: None,
            sample_at_flip: false,
        }
    }

    /// Forgets everything, e.g. when a new game starts.
    ///
    /// Done field by field on purpose: `*self = Capture::new()` would build a
    /// ~36 KiB temporary on the stack first, which overflowed the Vita
    /// capture thread's stack. Queue slots past `queue_len` are never read,
    /// so they don't need clearing.
    pub fn reset(&mut self) {
        self.forget(true);
    }

    /// A new session of the PSP plugin: forgets the lists, frames and
    /// palettes as `reset` does, but keeps the GE registers and matrices.
    ///
    /// A new session is either a game (re)start or an Adrenaline savestate
    /// load: the state restores the plugin's RAM with it, so the session
    /// number jumps too. After a load, Sony's GE has the registers of the
    /// moment the state was made, and the game never sends registers it sets
    /// once at boot again: Monster Hunter Freedom's scissor came out as
    /// 0,0-0,0 after a load (GeState::new), every draw clipped away, a black
    /// picture (2026-11-18). The registers we had are the closest we know.
    /// A game that really starts sets all its state again anyway.
    ///
    /// The GE's own state is asked for meanwhile (the Vita side writes the
    /// request into the ring) and replaces ours when it comes
    /// (`Event::GeStateTaken`); until then `waiting_for_ge_state`.
    pub fn start_session(&mut self) {
        self.forget(false);
        self.waiting_for_ge_state = true;
    }

    /// Since `start_session` or `expect_ge_state`, the GE's own state
    /// hasn't come yet: frames walked meanwhile may use wrong registers.
    pub fn waiting_for_ge_state(&self) -> bool {
        self.waiting_for_ge_state
    }

    /// The Vita side asked the plugin for the GE's state (`repairs_needed`).

    pub fn expect_ge_state(&mut self) {
        self.waiting_for_ge_state = true;
    }

    /// Takes over the GE's own state from the plugin's block at `address`.
    fn take_ge_state(&mut self, address: u32, memory: &mut impl PspMemory) {
        self.waiting_for_ge_state = false;
        let mut block = [0u32; GE_STATE_WORDS];
        if memory.read_words(address, &mut block).is_none() {
            self.current_frame.bad_addresses += 1;
            return;
        }
        let (registers, matrices) = self.ge.take_hardware_state(&block);
        self.current_frame.ge_states += 1;
        self.current_frame.ge_state_register_differences += registers;
        self.current_frame.ge_state_matrix_differences += matrices;
    }

    fn forget(&mut self, registers_too: bool) {
        self.queue_len = 0;
        if registers_too {
            self.ge = GeState::new();
        }
        self.palette.clear(); // in place: LoadedPalette holds 2 KiB of words
        self.draw_states.forget();
        self.stream.clear();
        self.restart_builder(true);
        self.ge_writes.clear();
        self.current_frame = FrameStats::new();
        self.frames_completed = 0;
        self.contexts.clear();
        self.waiting_for_ge_state = false;
        self.vram_wait = None;
        self.depth_carry = f32::NAN;
        self.flip_before = 0;
        self.feedback.forget();
        self.sample_at_flip = false;
    }

    /// The PSP put back the GE state saved at `address` (`ge_context`).
    fn restore_context(&mut self, address: u32) {
        if !self.contexts.restore(address, &mut self.ge) {
            self.current_frame.contexts_missing += 1;
            return;
        }
        self.current_frame.contexts_restored += 1;
    }

    /// Makes a `Capture` in zeroed memory at `place`, without building one
    /// on the stack first (it is ~0.5 MiB; a second capture, e.g. for
    /// timing a dumped frame, lives in a memory block of its own): what `reset`
    /// doesn't set is valid as zero bytes (counters, flags, null pointers as
    /// `None`; ring contents are written before they are read).
    ///
    /// # Safety
    /// `place` must point to `size_of::<Capture>()` zeroed, writable bytes,
    /// suitably aligned, used by nobody else.
    pub unsafe fn init_zeroed(place: *mut Capture) {
        // Not all-zero valid: zero bytes needn't mean `None` for its raw
        // arena (the layout of `Option<RawArena>` is the compiler's choice;
        // 2026-11-16 a zeroed one read as an empty arena: every raw run
        // "didn't fit"). Small, so written whole.
        core::ptr::addr_of_mut!((*place).builder).write(FrameBuilder::new());
        // Zero bytes needn't be `None` either (Option<bool>: `Some(false)`).
        core::ptr::addr_of_mut!((*place).walk_on_at_pause).write(None);
        (*place).reset();
    }

    /// Saves what carries over from one frame to the next (GE registers,
    /// loaded palette, queued lists). Statistics are not saved.
    pub fn save_state(&self, out: &mut Writer) {
        out.u32(SNAPSHOT_VERSION);
        self.ge.save(out);
        self.palette.save_state(out);
        out.u32(self.queue_len as u32);
        for list in &self.queue[..self.queue_len] {
            list.save(out);
        }
        out.u32(self.depth_carry.to_bits());
        out.u32(self.flip_before);
    }

    /// The framebuffer the flip before the next frame showed, for a dump of
    /// a version without it (PC replay `REPLAY_FLIP_BEFORE`).
    pub fn set_flip_before(&mut self, address: u32) {
        self.flip_before = physical(address);
    }

    /// Restores a state saved by `save_state`. `None` if the data is
    /// incomplete or from another version.
    pub fn load_state(&mut self, input: &mut Reader) -> Option<()> {
        let version = input.u32()?;
        if !(1..=SNAPSHOT_VERSION).contains(&version) {
            return None;
        }
        self.reset();
        self.ge.load(input, version)?;
        self.palette.load_state(input, version)?;
        let queue_len = input.u32()? as usize;
        if queue_len > QUEUE_CAPACITY {
            return None;
        }
        for index in 0..queue_len {
            self.queue[index] = DisplayList::load(input, version, self.ge.offset)?;
        }
        self.queue_len = queue_len;
        if version >= 9 {
            self.depth_carry = f32::from_bits(input.u32()?);
        }
        if version >= 10 {
            self.flip_before = input.u32()?;
        }
        Some(())
    }

    /// Whether textured 3D draws are left to the GPU's transform where the
    /// fast path takes them (their vertices then stay in model space, see
    /// `frame::GpuTransform`). Off by default; the display side must
    /// support it.
    pub fn set_gpu_transform(&mut self, on: bool) {
        self.draw_states.gpu_transform = on;
    }

    pub fn gpu_transform(&self) -> bool {
        self.draw_states.gpu_transform
    }

    /// Gives the capture a vertex cache (decoded 3D vertices kept across
    /// frames, see `vertex_cache`); `None`: none. Only runs for the GPU
    /// transform use it.
    pub fn set_vertex_cache(&mut self, cache: Option<&'static mut crate::vertex_cache::VertexCache>) {
        // The builder gives the old cache's raw arena back first.
        self.restart_builder(false);
        self.stream.set_vertex_cache(cache);
        self.restart_builder(true);
    }

    /// Starts the capture thread's builder (`frame_builder`) anew, writing
    /// raw draws if `wanted` (and it can): between frames only.
    fn restart_builder(&mut self, wanted: bool) {
        let active = self.builder.begin_frame(wanted, self.stream.vertex_cache_mut());
        self.stream.set_raw_tables_with_consumer(!active);
        self.builder.begin_early(&mut self.stream);
    }

    /// Gives the capture its memo of lists called again (`list_memo`);
    /// returns the one it had.
    pub fn set_list_memo(&mut self, lists: Option<&'static mut crate::list_memo::ListMemo>) -> Option<&'static mut crate::list_memo::ListMemo> {
        core::mem::replace(&mut self.lists, lists)
    }

    /// Whether it has one.
    pub fn has_list_memo(&self) -> bool {
        self.lists.is_some()
    }

    /// Gives the capture thread's builder the board its frames' progress is
    /// published on for the display (`early_frame`; `None`: none).
    pub fn set_early_board(&mut self, board: Option<&'static crate::early_frame::EarlyBoard>) {
        self.builder.set_board(board);
    }

    /// Room for the words of palettes read at the enqueue
    /// (`early_palettes::STILL_EARLY`; without it none are).
    pub fn set_still_palette_room(&mut self, room: &'static mut [u32; crate::early_palettes::STILL_WORDS]) {
        self.palette.early.set_still_room(room);
    }

    /// Gives the capture thread's builder its index memo (`index_memo`;
    /// `None`: none, every indexed draw converts its indices).
    pub fn set_index_memo(&mut self, memo: Option<&'static mut crate::index_memo::IndexMemo>) {
        self.builder.set_index_memo(memo);
    }

    /// Gives the capture thread's builder its lists (`frame_builder`;
    /// `None`: none, every draw goes through the job queue).
    pub fn set_direct_lists(&mut self, lists: Option<&'static mut crate::frame_builder::DirectLists>) {
        self.restart_builder(false);
        self.builder.set_lists(lists);
        self.restart_builder(true);
    }


    /// The draw stream's consumer from now on runs in another thread
    /// (`DrawStream::set_hooks`); `None`: the capture records the vertices
    /// itself.
    pub fn set_stream_hooks(&mut self, hooks: Option<&'static crate::draw_stream::StreamHooks>) {
        self.stream.set_hooks(hooks);
    }

    /// See `DrawStream::set_reader`: the consumer thread copies the vertex
    /// memory itself.
    pub fn set_stream_reader(&mut self, reader: Option<crate::draw_stream::DeferredReader>) {
        self.stream.set_reader(reader);
    }

    /// See `DrawStream::set_copier`: a copier thread copies the vertex
    /// memory as the draws are queued (with a reader, `set_stream_reader`).
    pub fn set_stream_copier(&mut self, copier: Option<&'static crate::draw_stream::CopierHooks>) {
        self.stream.set_copier(copier);
    }

    /// The draw stream, for its consumer thread.
    pub fn stream(&self) -> &DrawStream {
        &self.stream
    }

    /// The draw stream's address without a reference to the capture (for
    /// a thread other than the capture's).
    ///
    /// # Safety
    /// `capture` must point to a `Capture`.
    pub unsafe fn stream_of(capture: *const Capture) -> *const DrawStream {
        core::ptr::addr_of!((*capture).stream)
    }

    pub fn frames_completed(&self) -> u32 {
        self.frames_completed
    }

    /// Reports ring events that were lost before we could read them.
    pub fn note_dropped_events(&mut self, count: u32) {
        self.current_frame.dropped_events += count;
    }

    /// Processes one event. Returns the finished frame's statistics when the
    /// event ends a frame.
    ///
    /// When `frame` is given, 2D draws are recorded into it for the Vita
    /// renderer; when the event ends a frame, `frame` is complete and the
    /// caller should pass a cleared one next time.
    pub fn handle(&mut self, event: Event, memory: &mut impl PspMemory, frame: Option<&mut Frame>) -> Option<FrameStats> {
        self.handle_traced(event, memory, frame, &mut NoTrace)
    }

    /// Like `handle`, but `tracer` also sees every command the GE executes,
    /// with the GE state after it. Used by the PC replay to explain a frame.
    pub fn handle_traced(
        &mut self,
        event: Event,
        memory: &mut impl PspMemory,
        mut frame: Option<&mut Frame>,
        tracer: &mut impl CommandVisitor,
    ) -> Option<FrameStats> {
        match event {
            Event::ListEnqueued { list, stall, id, context } => {
                if id >= 0 {
                    self.read_early_palettes(memory);
                    self.enqueue(DisplayList::with_context(id, list, stall, context), false);
                }
            }
            Event::ListEnqueuedAtHead { list, stall, id, context } => {
                if id >= 0 {
                    self.read_early_palettes(memory);
                    self.enqueue(DisplayList::with_context(id, list, stall, context), true);
                }
            }
            Event::ContextSaved { address, ok } => {
                if ok {
                    self.contexts.save(address, &self.ge);
                    self.current_frame.contexts_saved += 1;
                }
            }
            Event::ContextRestored { address, ok } => {
                if ok {
                    self.restore_context(address);
                }
            }
            Event::GeStateTaken { address, ok, psp_us } => {
                self.current_frame.ge_state_psp_us += psp_us;
                if ok {
                    self.take_ge_state(address, memory);
                } else {
                    self.waiting_for_ge_state = false;
                }
            }
            // Nothing new may run yet: the list's own event follows.
            Event::ListCalled(list) => {
                self.ge_writes.keep_called_list(list);
                return None;
            }
            Event::StallUpdated { id, stall } => {
                self.current_frame.stall_updates += 1;
                self.palette.early.forget_still();
                if let Some(list) = self.queue[..self.queue_len].iter_mut().find(|list| list.id == id) {
                    list.set_stall(stall);
                }
            }
            Event::FramebufferShown { address, stride, pixel_format } => {
                let displayed = DisplayedFramebuffer { address, stride, pixel_format };
                if self.front_paused() {
                    // The GE waits at a PAUSE in the front list; the game goes
                    // on with sceGeContinue (not hooked), and on the PSP the
                    // draws after the pause go into the buffer just shown:
                    // Kenka Bancho's fight afterimage draws its trail, pauses,
                    // flips, continues and draws the scene into that buffer
                    // (2026-12-05). Its list holds those draws already, so
                    // they are walked now, into this frame. A list that pauses
                    // again waits for the next flip.
                    self.queue[0].resume();
                    self.palette.early.forget_still();
                    self.current_frame.flips_resumed += 1;
                    if RESAMPLE_AFTER_RESUME.load(core::sync::atomic::Ordering::Relaxed) {
                        self.sample_textures_again(frame.as_deref_mut());
                    }
                    self.run_queue(memory, frame.as_deref_mut(), tracer);
                } else if core::mem::take(&mut self.sample_at_flip) && RESAMPLE_AFTER_RESUME.load(core::sync::atomic::Ordering::Relaxed) {
                    self.sample_textures_at_flip(memory, frame.as_deref_mut());
                }
                return Some(self.end_frame(displayed, frame));
            }
        }
        self.run_queue(memory, frame, tracer);
        None
    }

    /// The queued lists, the GE's current one first (PC replay's
    /// `REPLAY_QUEUE`).
    pub fn queued_lists(&self) -> &[DisplayList] {
        &self.queue[..self.queue_len]
    }

    /// A flip walks on in a paused list (`RESAMPLE_AFTER_RESUME`): the
    /// frame's textures count as not sampled yet, so those the rest of the
    /// list draws with are sampled again, as the game left them while the GE
    /// waited. Their earlier sample tasks are finished first: one the copier
    /// still held would write the old sample over the new one (each sample
    /// entry has one writer at a time, `Catalog::texture_sample_place`). The
    /// tasks were handed over before the pause, a flip ago: done by now.
    fn sample_textures_again(&mut self, frame: Option<&mut Frame>) {
        let Some(frame) = frame else { return };
        if frame.texture_sampled.iter().all(|&bits| bits == 0) {
            return;
        }
        self.stream.wait_for_tasks();
        frame.texture_sampled = [0; crate::frame::MAX_TEXTURES / 32];
        // (Copies taken with the old samples.)
        frame.texture_copy_count = 0;
    }

    /// A walk that reaches a PAUSE walks on (`WALK_ON_AT_PAUSE`).
    fn walks_on_at_pause(&self) -> bool {
        self.walk_on_at_pause.unwrap_or_else(|| WALK_ON_AT_PAUSE.load(core::sync::atomic::Ordering::Relaxed))
    }

    /// The frame walked on at a PAUSE: every texture it draws with is
    /// sampled again now, at its flip, as the game left it while the GE
    /// waited (`RESAMPLE_AFTER_RESUME`, the trail copy of Kenka Bancho's
    /// afterimage). As in `sample_textures_again`, the earlier sample tasks
    /// are finished first.
    fn sample_textures_at_flip(&mut self, memory: &mut impl PspMemory, frame: Option<&mut Frame>) {
        let Some(frame) = frame else { return };
        if frame.texture_sampled.iter().all(|&bits| bits == 0) {
            return;
        }
        self.stream.wait_for_tasks();
        frame.texture_sampled = [0; crate::frame::MAX_TEXTURES / 32];
        // (Copies taken with the old samples.)
        frame.texture_copy_count = 0;
        let frame: *mut Frame = frame;
        // Safe: only the producer (this thread) uses the catalog.
        let mut catalog = unsafe { Frame::catalog_raw(frame) };
        let overlaid = &mut Overlaid { writes: &mut self.ge_writes, inner: &mut *memory };
        for index in 0..catalog.textures().len() as u32 {
            crate::recorder::sample_texture_at(&mut catalog, &mut self.current_frame, overlaid, &mut self.stream, index);
        }
    }

    /// The front list waits at a PAUSE for sceGeContinue.
    fn front_paused(&self) -> bool {
        self.queue_len > 0 && self.queue[0].paused
    }

    /// The frame's first list: the palettes the game rewrites every frame
    /// are read now, before the walk (`early_palettes`).
    fn read_early_palettes(&mut self, memory: &mut impl PspMemory) {
        if self.current_frame.lists_enqueued == 0 && !self.walk_only {
            self.palette.early.read_now(memory);
        } else {
            self.palette.early.forget_still();
        }
    }

    fn enqueue(&mut self, list: DisplayList, at_head: bool) {
        self.current_frame.lists_enqueued += 1;

        // The GE reuses a queue id once its list is done. If we still hold a
        // list with this id, we missed its end; drop it.
        if let Some(index) = self.queue[..self.queue_len].iter().position(|queued| queued.id == list.id) {
            self.remove(index);
            self.current_frame.lists_abandoned += 1;
        }

        if self.queue_len == QUEUE_CAPACITY {
            self.current_frame.queue_overflows += 1;
            return;
        }

        let position = if at_head { 0 } else { self.queue_len };
        self.queue.copy_within(position..self.queue_len, position + 1);
        self.queue[position] = list;
        self.queue_len += 1;
    }

    fn remove(&mut self, index: usize) {
        self.queue.copy_within(index + 1..self.queue_len, index);
        self.queue_len -= 1;
    }

    /// Walks the front list as far as possible, then the next ones.
    fn run_queue(&mut self, memory: &mut impl PspMemory, mut frame: Option<&mut Frame>, tracer: &mut impl CommandVisitor) {
        while self.queue_len > 0 {
            // A list with a context: the GE saves its state when the list
            // starts and restores it when it finishes (`ge_context`).
            let context = self.queue[0].context;
            if context != 0 && !self.queue[0].context_saved {
                self.contexts.save(context, &self.ge);
                self.queue[0].context_saved = true;
                self.current_frame.contexts_saved += 1;
            }
            // The walk, the recorder and the draw stream's copies of vertices
            // all see what block transfers wrote this frame.
            let overlaid = &mut Overlaid { writes: &mut self.ge_writes, inner: &mut *memory };
            let mut commands = 0;
            let result = if self.walk_only {
                walk(&mut self.queue[0], &mut self.ge, overlaid, &mut NoTrace, MAX_COMMANDS_PER_WALK, &mut commands)
            } else {
                // What it remembers holds for one walk (`list_memo`).
                let mut lists = self.lists.as_deref_mut().filter(|_| crate::list_memo::wanted() && self.builder.is_active());
                if let Some(lists) = lists.as_deref_mut() {
                    lists.clear();
                }
                let recorder = Recorder {
                    lists,
                    stats: &mut self.current_frame,
                    frame: frame.as_deref_mut(),
                    palette: &mut self.palette,
                    draw_states: &mut self.draw_states,
                    stream: &mut self.stream,
                    builder: Some(&mut self.builder),
                    curves: Some(&mut self.curves),
                    curve_memo: Some(&mut self.curve_memo),
                };
                let mut visitors = Both(recorder, &mut *tracer);
                walk(&mut self.queue[0], &mut self.ge, overlaid, &mut visitors, MAX_COMMANDS_PER_WALK, &mut commands)
            };
            crate::phase::enter(crate::phase::OTHER);
            self.current_frame.commands += commands;
            match result {
                // A PAUSE: the GE waits here for sceGeContinue, after the
                // flip. Its rest is walked now, while the game can't touch
                // the list yet (`WALK_ON_AT_PAUSE`), into this frame as on
                // the PSP; the flip samples the textures again.
                WalkResult::Paused if self.walks_on_at_pause() => {
                    self.queue[0].resume();
                    self.current_frame.flips_resumed += 1;
                    self.sample_at_flip = true;
                    continue;
                }
                // Paused the flip's way: the next flip walks on; the lists
                // after it wait too.
                WalkResult::Stalled | WalkResult::Paused => return,
                WalkResult::Finished => {
                    self.current_frame.lists_finished += 1;
                    if context != 0 {
                        self.restore_context(context);
                    }
                }
                // The frame is torn (the gate never shows it): the rest of
                // this list and the lists after it are left, not walked
                // through what the game may be rewriting.
                WalkResult::GameWentOn => self.current_frame.lists_left_moved_on += 1,
                WalkResult::TooManyCommands => {
                    self.current_frame.endless_lists += 1;
                    self.current_frame.last_endless_pc = self.queue[0].pc;
                }
                WalkResult::BadAddress(address) => {
                    if self.vram_waits && !self.walk_only && is_vram(address) {
                        // Maybe a block not copied yet: the list stays at
                        // its pc (the command not read), see `vram_wait`.
                        self.vram_wait = Some(address);
                        return;
                    }
                    self.current_frame.bad_addresses += 1;
                    self.current_frame.last_bad_address = address;
                }
            }
            self.remove(0);
        }
    }

    /// The front list's walk stopped at this VRAM address and waits there
    /// (`vram_waits`); no event may be handled until `resume_after_vram`
    /// or `give_up_vram`.
    pub fn waiting_for_vram(&self) -> Option<u32> {
        self.vram_wait
    }

    /// The block the walk waited for is copied: the walk goes on from where
    /// it stopped (it may stop at another one).
    pub fn resume_after_vram(&mut self, memory: &mut impl PspMemory, frame: Option<&mut Frame>, waited_us: u32) {
        self.vram_wait = None;
        self.current_frame.vram_waits += 1;
        self.current_frame.vram_wait_us += waited_us;
        self.run_queue(memory, frame, &mut NoTrace);
    }

    /// No copy came (or none was possible): the list ends at the address,
    /// as a bad address, and the next one is walked.
    pub fn give_up_vram(&mut self, memory: &mut impl PspMemory, frame: Option<&mut Frame>, waited_us: u32) {
        let Some(address) = self.vram_wait.take() else {
            return;
        };
        self.current_frame.vram_wait_us += waited_us;
        self.current_frame.bad_addresses += 1;
        self.current_frame.last_bad_address = address;
        self.remove(0);
        self.run_queue(memory, frame, &mut NoTrace);
    }

    fn end_frame(&mut self, displayed: DisplayedFramebuffer, mut frame: Option<&mut Frame>) -> FrameStats {
        let mut stats = self.current_frame;
        self.finish_recording(&mut stats, displayed, frame.as_deref_mut());
        if let Some(frame) = frame {
            self.feedback.frame_done(frame);
        }
        self.current_frame = stats;
        // The real GE has done this frame's transfers by now.
        self.current_frame.transfers_skipped = self.ge_writes.transfers_skipped;
        self.ge_writes.clear();
        self.flip_before = physical(displayed.address);
        let mut finished = self.current_frame;
        finished.displayed = Some(displayed);
        finished.lists_pending = self.queue_len as u32;
        self.note_screen_offset_x(&mut finished);
        self.current_frame = FrameStats::new();
        self.frames_completed += 1;
        finished
    }

    /// SCREEN_OFFSET_X into the frame's stats when it changed since the
    /// last frame's end (`FrameStats::screen_offset_x_changed`; once per
    /// frame, not in the walk).
    fn note_screen_offset_x(&mut self, finished: &mut FrameStats) {
        let offset_x = self.ge.register(op::SCREEN_OFFSET_X);
        if offset_x != self.last_screen_offset_x {
            finished.screen_offset_x_changed = offset_x.max(1);
            self.last_screen_offset_x = offset_x;
        }
    }

    /// Stage C: the vertex bases and the index memo the next frame's end
    /// will note in it (`finish_recording`), for the display drawing it early.
    pub fn early_frame_bases(&mut self) -> crate::early_frame::FrameBases {
        let mut bases = crate::early_frame::FrameBases::NONE;
        (bases.memo_indices, bases.memo_indices_len) = self.builder.memo_indices();
        if let Some(cache) = self.stream.vertex_cache_mut() {
            bases.vertex_cache = cache.arena().as_ptr();
            bases.vertex_cache_len = cache.arena().len() as u32;
            if let Some(raw) = cache.raw.as_ref().or(self.builder.raw_arena()) {
                bases.raw_vertices = raw.bytes().as_ptr();
                bases.raw_vertices_len = raw.bytes().len() as u32;
            }
        }
        bases
    }

    /// The recording's part of a frame's end: the draws still waiting for
    /// their vertices, the frame's fields, what doesn't carry over.
    fn finish_recording(&mut self, stats: &mut FrameStats, displayed: DisplayedFramebuffer, mut frame: Option<&mut Frame>) {
        // The frame's draws still waiting for their vertices.
        match frame.as_deref_mut() {
            Some(frame) => {
                crate::debug_hooks::call(crate::debug_hooks::Point::FrameEnd, 0, 0);
                self.stream.finish(stats);
                crate::debug_hooks::call(crate::debug_hooks::Point::FrameEnd, 1, 0);
                // Stage C: the display stops drawing this frame early
                // before anything below changes it in place.
                self.builder.close_early();
                // The capture thread's raw draws and the recorder's, in
                // list order (`frame_builder`).
                self.builder.finish_frame(frame, &self.stream);
                crate::debug_hooks::call(crate::debug_hooks::Point::FrameEnd, 2, 0);
                stats.direct = self.builder.stats;
                frame.merge_overflow();
                // Every palette's words are stored now.
                let count = frame.palettes().len();
                self.palette.early.note_frame(frame.palettes(), &frame.palette_hashes[..count]);
                frame.resolve_palette_hashes();
                // A run the game copies to RAM with its CPU: drawn into a
                // framebuffer at the copy (Kenka Bancho's afterimage trail).
                // The depth buffer as the frame before left it, and as this
                // one leaves it for the next.
                frame.start_depth = if crate::depth_carry::enabled() { self.depth_carry } else { f32::NAN };
                stats.depth_start = !frame.start_depth.is_nan() as u32;
                self.depth_carry =
                    crate::depth_carry::end_depth(frame.draws(), &frame.vertices[..frame.vertex_count as usize], self.depth_carry);
                let copied = crate::copy_back::apply(frame, crate::copy_back::enabled());
                stats.copy_back = copied as u32;
                crate::debug_hooks::call(crate::debug_hooks::Point::FrameEnd, 3, 0);
            }
            None => self.stream.clear(),
        }
        if let Some(frame) = frame {
            frame.frame_number = self.frames_completed;
            let flip = physical(displayed.address);
            frame.shown_framebuffer = crate::drawn_while_shown::picture_framebuffer(flip, self.flip_before, stats.render_targets.as_slice());
            stats.drawn_while_shown = (frame.shown_framebuffer != flip) as u32;
            // Draws taking the index memo's corners in place read them there,
            // which stay put while this frame may be read (`index_memo`).
            (frame.memo_indices, frame.memo_indices_len) = self.builder.memo_indices();
            self.builder.memo_frame_done(self.frames_completed, crate::raw_arena::protection(self.frames_completed));
            // The recorded frame's cached draws read the cache's arena; its
            // runs stay there while this frame may be shown.
            if let Some(cache) = self.stream.vertex_cache_mut() {
                frame.vertex_cache = cache.arena().as_ptr();
                frame.vertex_cache_len = cache.arena().len() as u32;
                // Its raw draws read the raw arena (`raw_arena`) likewise:
                // the vertex cache's, or the builder's while it holds it.
                if let Some(raw) = cache.raw.as_ref().or(self.builder.raw_arena()) {
                    frame.raw_vertices = raw.bytes().as_ptr();
                    frame.raw_vertices_len = raw.bytes().len() as u32;
                }
                // Its index runs as triangle lists, so the display doesn't
                // build them (~1 ms of its CPU per race frame, measured).
                let ring = match cache.index_ring.as_mut() {
                    Some(ring) => Some(ring),
                    None => self.builder.ring_mut(),
                };
                if let Some(ring) = ring {
                    crate::debug_hooks::call(crate::debug_hooks::Point::FrameEnd, 4, 0);
                    frame.write_ring_indices(ring);
                    crate::debug_hooks::call(crate::debug_hooks::Point::FrameEnd, 5, 0);
                }
                // The runs stay put while the display or the GPU may read
                // them (`raw_arena::protection`).
                let protection = crate::raw_arena::protection(self.frames_completed);
                stats.cache = cache.next_frame_with(protection);
                if let Some(raw) = self.builder.next_frame(protection) {
                    stats.cache.note_raw(raw);
                }
            }
        }
        // The next frame starts empty; nothing in it to reuse. The builder
        // writes the raw draws of the next frame.
        self.restart_builder(true);
        self.draw_states.forget();
        self.palette.next_frame();
        crate::raw_arena::light_frames::frame_end();
        crate::debug_hooks::call(crate::debug_hooks::Point::FrameEnd, 6, 0);
    }
}

/// A tracer that ignores everything (plain `Capture::handle`).
struct NoTrace;

impl CommandVisitor for NoTrace {
    fn visit<M: PspMemory>(&mut self, _command: Command, _ge: &GeState, _memory: &mut M) {}

    #[inline]
    fn wants(&self, _opcode: u8) -> bool {
        false
    }

    #[inline]
    fn batches_prims(&self) -> bool {
        true
    }

    #[inline(always)]
    fn sees_nothing(&self) -> bool {
        true
    }
}

/// Hands every command to two visitors, the first one first.
struct Both<A, B>(A, B);

impl<A: CommandVisitor, B: CommandVisitor> CommandVisitor for Both<A, B> {
    fn visit<M: PspMemory>(&mut self, command: Command, ge: &GeState, memory: &mut M) {
        if self.0.wants(command.opcode()) {
            self.0.visit(command, ge, memory);
        }
        if self.1.wants(command.opcode()) {
            self.1.visit(command, ge, memory);
        }
    }

    #[inline]
    fn wants(&self, opcode: u8) -> bool {
        self.0.wants(opcode) || self.1.wants(opcode)
    }

    #[inline]
    fn batches_prims(&self) -> bool {
        self.0.batches_prims() && self.1.batches_prims()
    }

    fn visit_prims<M: PspMemory>(&mut self, prims: &[Command], ge: &GeState, memory: &mut M) {
        if self.0.wants(op::PRIM) {
            self.0.visit_prims(prims, ge, memory);
        }
        if self.1.wants(op::PRIM) {
            self.1.visit_prims(prims, ge, memory);
        }
    }

    fn visit_batch<M: PspMemory>(&mut self, batch: &PrimBatch, ge: &GeState, memory: &mut M) {
        if self.0.wants(op::PRIM) {
            self.0.visit_batch(batch, ge, memory);
        }
        if self.1.wants(op::PRIM) {
            self.1.visit_batch(batch, ge, memory);
        }
    }

    /// A list may only be skipped if the second visitor misses nothing.
    #[inline(always)]
    fn enter_list<M: PspMemory>(&mut self, target: u32, ge: &mut GeState, memory: &mut M) -> bool {
        self.1.sees_nothing() && self.0.enter_list(target, ge, memory)
    }

    #[inline(always)]
    fn list_returned(&mut self, pc: u32, ge: &mut GeState) {
        self.0.list_returned(pc, ge);
    }
}

impl<T: CommandVisitor> CommandVisitor for &mut T {
    fn visit<M: PspMemory>(&mut self, command: Command, ge: &GeState, memory: &mut M) {
        (**self).visit(command, ge, memory);
    }

    #[inline]
    fn wants(&self, opcode: u8) -> bool {
        (**self).wants(opcode)
    }

    #[inline]
    fn batches_prims(&self) -> bool {
        (**self).batches_prims()
    }

    fn visit_prims<M: PspMemory>(&mut self, prims: &[Command], ge: &GeState, memory: &mut M) {
        (**self).visit_prims(prims, ge, memory);
    }

    fn visit_batch<M: PspMemory>(&mut self, batch: &PrimBatch, ge: &GeState, memory: &mut M) {
        (**self).visit_batch(batch, ge, memory);
    }

    #[inline(always)]
    fn sees_nothing(&self) -> bool {
        (**self).sees_nothing()
    }
}

impl Default for Capture {
    fn default() -> Self {
        Capture::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::op;
    use crate::memory::test_memory::TestMemory;

    fn cmd(opcode: u8, data: u32) -> u32 {
        ((opcode as u32) << 24) | data
    }

    fn shown() -> Event {
        Event::FramebufferShown { address: 0x0400_0000, stride: 512, pixel_format: 3 }
    }

    #[test]
    fn counts_draws_of_a_stalled_list_as_it_grows() {
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        memory.write(list, &[cmd(op::PRIM, 6), cmd(op::PRIM, 4), cmd(op::FINISH, 0), cmd(op::END, 0)]);

        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: list + 4, id: 1, context: 0 }, &mut memory, None);
        capture.handle(Event::StallUpdated { id: 1, stall: list + 16 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).expect("frame ends on flip");

        assert_eq!(stats.draws, 2);
        assert_eq!(stats.vertices, 10);
        assert_eq!(stats.lists_finished, 1);
        assert_eq!(stats.lists_pending, 0);
        assert_eq!(stats.stall_updates, 1);
    }

    /// Phantasy Star Portable's title -> menu (2026-12-21) in small: the game
    /// writes its list at the same VRAM address every frame, after the
    /// enqueue, and releases it with stall updates. The walk reads the PSP
    /// plugin's copy of VRAM, taken whole at the enqueue (the title's longer
    /// list still); with `follow_stalls` the plugin also copies what each
    /// stall update releases (`psp_copy::StallCopies`). Returns the menu
    /// frame's statistics.
    fn menu_after_title(follow_stalls: bool) -> FrameStats {
        use crate::psp_copy::StallCopies;
        const LIST: u32 = 0x4413_0000;
        let title = [cmd(op::PRIM, 3), cmd(op::PRIM, 3), cmd(op::PRIM, 3), cmd(op::PRIM, 3), cmd(op::FINISH, 0), cmd(op::END, 0)];
        let menu = [cmd(op::PRIM, 6), cmd(op::PRIM, 6), cmd(op::FINISH, 0), cmd(op::END, 0)];
        // The game's VRAM and our copy of it, as words from LIST on.
        let mut vram = [0u32; 8];
        let mut copy = TestMemory::default();
        let copy_range = |vram: &[u32; 8], copy: &mut TestMemory, (offset, size): (u32, u32)| {
            let first = ((offset - (LIST & 0x0FFF_FFFF - 0x0400_0000)) / 4) as usize;
            copy.write(0x0400_0000 + offset, &vram[first..first + size as usize / 4]);
        };
        let whole = (LIST & 0x0FFF_FFFF) - 0x0400_0000;
        let mut capture = Capture::new();
        let mut stalls = StallCopies::new();

        // The title frame, the same list as the frame before (in the copy).
        vram[..title.len()].copy_from_slice(&title);
        copy_range(&vram, &mut copy, (whole, 32));
        capture.handle(Event::ListEnqueued { list: LIST, stall: LIST, id: 7, context: 0 }, &mut copy, None);
        stalls.enqueued(7, LIST, LIST);
        if let Some(range) = stalls.stall_moved(7, LIST + 24).filter(|_| follow_stalls) {
            copy_range(&vram, &mut copy, range);
        }
        capture.handle(Event::StallUpdated { id: 7, stall: LIST + 24 }, &mut copy, None);
        let stats = capture.handle(shown(), &mut copy, None).unwrap();
        assert_eq!((stats.lists_finished, stats.lists_pending), (1, 0), "the title's frame");

        // The menu's: enqueued (the whole copy: the title's list), written and released in steps.
        copy_range(&vram, &mut copy, (whole, 32));
        capture.handle(Event::ListEnqueued { list: LIST, stall: LIST, id: 8, context: 0 }, &mut copy, None);
        stalls.enqueued(8, LIST, LIST);
        for (written, stall) in [(2, LIST + 8), (4, LIST + 16)] {
            vram[..written].copy_from_slice(&menu[..written]);
            if let Some(range) = stalls.stall_moved(8, stall).filter(|_| follow_stalls) {
                copy_range(&vram, &mut copy, range);
            }
            capture.handle(Event::StallUpdated { id: 8, stall }, &mut copy, None);
        }
        capture.handle(shown(), &mut copy, None).unwrap()
    }

    #[test]
    fn a_vram_list_shorter_than_the_frame_befores_is_read_as_released() {
        let stale = menu_after_title(false);
        assert_eq!((stale.lists_finished, stale.lists_pending), (0, 1), "the fault: the title's commands where the menu's END is");
        let menu = menu_after_title(true);
        assert_eq!((menu.lists_finished, menu.lists_pending, menu.draws), (1, 0, 2));
    }

    /// Phantasy Star Portable's character creator (2026-12-22) in small: the
    /// menu's text is a PRIM whose vertices lie in the list itself, in VRAM,
    /// behind a JUMP. The game releases the PRIM first and writes the
    /// vertices after (its GE is still busy with the commands before), the
    /// next stall update releases FINISH/END. Another row marked: the text's
    /// place in the list moves. Returns the first vertex word each frame's
    /// walk read, for a frame of each layout; `hold`: the updates go out as
    /// the plugin sends them (`psp_copy::StallHold`), else each at once.
    fn text_written_after_its_release(hold: bool) -> [u32; 2] {
        use crate::psp_copy::{StallCopies, StallHold, StallUpdate};
        struct Vertices(u32);
        impl CommandVisitor for Vertices {
            fn visit<M: PspMemory>(&mut self, command: Command, ge: &GeState, memory: &mut M) {
                if command.opcode() == op::PRIM {
                    self.0 = memory.read_u32(ge.vertex_address).unwrap();
                }
            }
        }
        const LIST: u32 = 0x4413_0000;
        const WHOLE: (u32, u32) = (0x13_0000, 64);
        let mut vram = [0u32; 16];
        let mut copy = TestMemory::default();
        let copy_range = |vram: &[u32; 16], copy: &mut TestMemory, (offset, size): (u32, u32)| {
            let first = ((offset - WHOLE.0) / 4) as usize;
            copy.write(0x0400_0000 + offset, &vram[first..first + size as usize / 4]);
        };
        let (mut capture, mut stalls, mut held) = (Capture::new(), StallCopies::new(), StallHold::new());
        [(0u32, 0x1111_1111u32), (1, 0x2222_2222)].map(|(shift, text)| {
            let id = 7 + shift as i32;
            let mut seen = Vertices(0);
            // The enqueue's whole copy: the frame before's list.
            copy_range(&vram, &mut copy, WHOLE);
            capture.handle(Event::ListEnqueued { list: LIST, stall: LIST, id, context: 0 }, &mut copy, None);
            stalls.enqueued(id, LIST, LIST);
            // NOPs up to the text, JUMP over its vertex, the vertex, PRIM; FINISH, END.
            let (first, vertex) = (shift as usize, LIST + 4 * (shift + 4));
            let commands = [cmd(op::BASE, 0x04_0000), cmd(op::VERTEX_ADDRESS, vertex & 0xFF_FFFF), cmd(op::BASE, 0x04_0000), cmd(op::JUMP, (vertex + 4) & 0xFF_FFFF)];
            vram[..first].fill(cmd(op::NOP, 0));
            vram[first..first + 4].copy_from_slice(&commands);
            vram[first + 5] = cmd(op::PRIM, 1);
            let mut send = |vram: &[u32; 16], update: StallUpdate, seen: &mut Vertices| {
                if let Some(range) = update.range {
                    copy_range(vram, &mut copy, range);
                }
                capture.handle_traced(Event::StallUpdated { id, stall: update.args[1] }, &mut copy, None, seen);
            };
            for (words, last) in [(first + 6, false), (first + 8, true)] {
                if last {
                    vram[first + 6..first + 8].copy_from_slice(&[cmd(op::FINISH, 0), cmd(op::END, 0)]);
                }
                let stall = LIST + 4 * words as u32;
                let update = StallUpdate { args: [id as u32, stall, 0, 0], range: stalls.stall_moved(id, stall) };
                let now = if hold { held.moved(update, vram[words - 1]) } else { [None, Some(update)] };
                now.into_iter().flatten().for_each(|update| send(&vram, update, &mut seen));
                // Written once the PRIM is out.
                vram[first + 4] = text;
            }
            assert!(!held.is_holding(), "the update that ends the list went out at once");
            capture.handle(shown(), &mut copy, None).unwrap();
            seen.0
        })
    }

    #[test]
    fn vertices_written_after_their_stall_update_are_read_as_the_ge_reads_them() {
        let at_once = text_written_after_its_release(false);
        assert_ne!(at_once, [0x1111_1111, 0x2222_2222], "the fault: the walk was there before the vertices");
        assert_eq!(text_written_after_its_release(true), [0x1111_1111, 0x2222_2222]);
    }

    /// NFS Underground Rivals (2026-12-12): the frame's list calls a list of
    /// two words on the game's stack. By the time the capture walked it, the
    /// stack held floats and heap pointers, and the walk ran through them
    /// (500,000 commands, no draw, the picture held: ~3 % of a race's
    /// frames). The stack's words are those of such a frame.
    #[test]
    fn a_list_called_from_the_stack_runs_as_the_plugin_sent_it() {
        const DEPTH_CLAMP: u8 = 0x1C;
        let mut memory = TestMemory::default();
        let (list, stack) = (0x08B3_1080, 0x09F7_F294);
        memory.write(list, &[cmd(op::BASE, 0x09_0000), cmd(op::CALL, 0xF7_F294), cmd(op::PRIM, 3), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        // What the game's later calls left there: no RET, then a jump into a
        // linked list of the heap.
        memory.write(stack, &[0x441C_BE99, 0x441C_BE99, 0x441C_C0F1, 0x4BB4_F09E, 0x088F_A96C]);
        memory.write(0x098F_A96C, &[0x0000_0102, 0x088F_A96C]);
        let run = |sent: bool, memory: &mut TestMemory| {
            let mut capture = Capture::new();
            capture.handle(Event::ListEnqueued { list, stall: list, id: 1, context: 0 }, memory, None);
            if sent {
                let event = Event::from_ring(EVENT_CALLED_LIST, [stack, cmd(DEPTH_CLAMP, 1), cmd(op::RET, 0), 0]).unwrap();
                capture.handle(event, memory, None);
            }
            capture.handle(Event::StallUpdated { id: 1, stall: 0 }, memory, None);
            let clamp = capture.ge.register(DEPTH_CLAMP) & 1;
            (capture.handle(shown(), memory, None).expect("a frame"), clamp, capture)
        };
        let (stats, _, _) = run(false, &mut memory);
        assert_eq!((stats.draws, stats.lists_finished, stats.endless_lists), (0, 0, 1), "what an older plugin leaves");
        let (stats, clamp, mut capture) = run(true, &mut memory);
        assert_eq!((stats.draws, stats.lists_finished, stats.endless_lists, stats.bad_addresses), (1, 1, 0, 0));
        assert_eq!(clamp, 1);

        // The words are the frame's own: the next one reads memory again.
        memory.write(stack, &[cmd(DEPTH_CLAMP, 0), cmd(op::RET, 0)]);
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);
        assert_eq!(capture.ge.register(DEPTH_CLAMP) & 1, 0);
    }

    #[test]
    fn second_list_waits_for_the_first() {
        let mut memory = TestMemory::default();
        let first = 0x0890_0000;
        let second = 0x0891_0000;
        memory.write(first, &[cmd(op::PRIM, 3), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        memory.write(second, &[cmd(op::PRIM, 3), cmd(op::FINISH, 0), cmd(op::END, 0)]);

        let mut capture = Capture::new();
        // First list is stalled at its start, so nothing may run yet.
        capture.handle(Event::ListEnqueued { list: first, stall: first, id: 1, context: 0 }, &mut memory, None);
        capture.handle(Event::ListEnqueued { list: second, stall: 0, id: 2, context: 0 }, &mut memory, None);
        assert_eq!(capture.current_frame.draws, 0);

        capture.handle(Event::StallUpdated { id: 1, stall: 0 }, &mut memory, None);
        assert_eq!(capture.current_frame.draws, 2);
        assert_eq!(capture.current_frame.lists_finished, 2);
    }

    /// Kenka Bancho's fight afterimage (2026-12-05, from its capture log
    /// and dumps): the frame's list draws the trail, pauses (SIGNAL PAUSE,
    /// FINISH), the game flips, then sceGeContinue lets the same list draw
    /// the scene into the buffer it flipped to. A list queued meanwhile waits
    /// behind the paused one. The flip walks on in the paused list (its draws
    /// are in memory already), so the frame it ends holds the scene. The
    /// flip's way (`pausewalk 0`).
    #[test]
    fn a_flip_walks_on_in_a_list_paused_by_a_pause_signal() {
        let mut memory = TestMemory::default();
        let first = 0x0890_0000;
        let second = 0x0891_0000;
        memory.write(
            first,
            &[
                cmd(op::PRIM, 3),
                cmd(op::SIGNAL, 0x03_0000),
                cmd(op::END, 0),
                cmd(op::FINISH, 0),
                cmd(op::END, 0),
                cmd(op::PRIM, 3),
                cmd(op::PRIM, 3),
                cmd(op::FINISH, 0),
                cmd(op::END, 0),
            ],
        );
        memory.write(second, &[cmd(op::PRIM, 3), cmd(op::FINISH, 0), cmd(op::END, 0)]);

        let mut capture = Capture::new();
        capture.walk_on_at_pause = Some(false);
        capture.handle(Event::ListEnqueued { list: first, stall: 0, id: 1, context: 0 }, &mut memory, None);
        capture.handle(Event::ListEnqueued { list: second, stall: 0, id: 2, context: 0 }, &mut memory, None);
        assert_eq!(capture.current_frame.draws, 1, "the GE waits at the pause, the second list behind it");
        assert_eq!(capture.current_frame.lists_finished, 0);

        let flip = Event::FramebufferShown { address: 0x0408_8000, stride: 512, pixel_format: 3 };
        let stats = capture.handle(flip, &mut memory, None).expect("frame ends on flip");
        assert_eq!(stats.draws, 4);
        assert_eq!(stats.displayed.map(|shown| shown.address), Some(0x0408_8000));
        assert_eq!((stats.flips_resumed, stats.lists_finished, stats.lists_pending), (1, 2, 0));
    }

    /// Kenka Bancho's fight (2026-12-09): right after a
    /// frame's flip the game writes its list for two frames later into the
    /// same memory, while nothing holds it (the plugin holds the game only
    /// at its GE sync, before the flip). A walk of the paused list's rest at
    /// the flip read that new list where the old one's commands were: its
    /// head's PAUSE as a second one (the frame lost its scene, the next
    /// frames drew only lavender clears). Here the game's next list lies over
    /// the paused one before the flip is handled: the frame must still hold
    /// the paused list's own rest.
    #[test]
    fn a_paused_list_is_walked_before_the_game_rewrites_it() {
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let pause = [cmd(op::SIGNAL, 0x03_0000), cmd(op::END, 0), cmd(op::FINISH, 0), cmd(op::END, 0)];
        let mut words = vec![cmd(op::PRIM, 3)];
        words.extend_from_slice(&pause);
        words.extend_from_slice(&[cmd(op::PRIM, 4), cmd(op::PRIM, 4), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        memory.write(list, &words);
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);

        // The game's next list in the same place, its head longer.
        let mut next = vec![cmd(op::PRIM, 5); 5];
        next.extend_from_slice(&pause);
        next.extend_from_slice(&[cmd(op::PRIM, 6), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        memory.write(list, &next);

        let stats = capture.handle(shown(), &mut memory, None).expect("frame ends on flip");
        assert_eq!((stats.draws, stats.vertices), (3, 3 + 4 + 4), "the head and the list's own rest");
        assert_eq!((stats.flips_resumed, stats.lists_finished, stats.lists_pending), (1, 1, 0));
    }

    /// A list that pauses again after the flip walked on waits for the next
    /// flip (`pausewalk 0`).
    #[test]
    fn a_second_pause_waits_for_the_next_flip() {
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let pause = [cmd(op::SIGNAL, 0x03_0000), cmd(op::END, 0), cmd(op::FINISH, 0), cmd(op::END, 0)];
        let mut words = vec![cmd(op::PRIM, 3)];
        words.extend_from_slice(&pause);
        words.push(cmd(op::PRIM, 3));
        words.extend_from_slice(&pause);
        words.extend_from_slice(&[cmd(op::PRIM, 3), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        memory.write(list, &words);
        let mut capture = Capture::new();
        capture.walk_on_at_pause = Some(false);
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).expect("frame ends on flip");
        assert_eq!((stats.draws, stats.lists_pending), (2, 1));
        let stats = capture.handle(shown(), &mut memory, None).expect("frame ends on flip");
        assert_eq!((stats.draws, stats.lists_finished, stats.lists_pending), (1, 1, 0));
    }

    /// Phantasy Star Portable's title (2026-12-20): the game flips to a
    /// buffer, then draws into it (`drawn_while_shown`); the flip that ends
    /// the frame shows the other one, which holds the frame before.
    #[test]
    fn a_frame_drawn_into_the_buffer_on_the_screen_shows_that_buffer() {
        use crate::frame::new_boxed_frame;

        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let through_s16_color = (1 << 23) | (7 << 2) | (2 << 7);
        for (index, framebuffer) in [0x04_4000u32, 0].into_iter().enumerate() {
            let at = list + 0x100 * index as u32;
            memory.write(
                at,
                &[
                    cmd(op::BASE, 0x08_0000),
                    cmd(op::VERTEX_TYPE, through_s16_color),
                    cmd(op::VERTEX_ADDRESS, 0x91_0000),
                    cmd(op::FRAMEBUFFER_POINTER, framebuffer),
                    cmd(op::PRIM, (6 << 16) | 2),
                    cmd(op::FINISH, 0),
                    cmd(op::END, 0),
                ],
            );
        }
        memory.write(0x0891_0000, &[0xFFFF_FFFF, 0, 0, 0xFFFF_FFFF, 0x0010_0010, 0]);
        let flip = |address: u32| Event::FramebufferShown { address, stride: 512, pixel_format: 1 };

        let mut frame = new_boxed_frame();
        let mut capture = Capture::new();
        capture.handle(flip(0x0404_4000), &mut memory, Some(&mut frame));
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
        capture.handle(flip(0x0400_0000), &mut memory, Some(&mut frame)).unwrap();
        assert_eq!(frame.draws()[0].framebuffer, 0x0404_4000);
        assert_eq!(frame.shown_framebuffer, 0x0404_4000, "the frame's own drawing, on the screen while it was drawn");

        capture.handle(Event::ListEnqueued { list: list + 0x100, stall: 0, id: 1, context: 0 }, &mut memory, Some(&mut frame));
        capture.handle(flip(0x0404_4000), &mut memory, Some(&mut frame)).unwrap();
        assert_eq!(frame.shown_framebuffer, 0x0400_0000);

        // The flip before is part of the state a dump's frame starts from.
        let mut bytes = vec![0u8; 64 * 1024];
        let mut writer = Writer::new(&mut bytes);
        capture.save_state(&mut writer);
        let len = writer.len();
        let mut restored = Capture::new();
        restored.load_state(&mut Reader::new(&bytes[..len])).unwrap();
        restored.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
        restored.handle(flip(0x0400_0000), &mut memory, Some(&mut frame)).unwrap();
        assert_eq!(frame.shown_framebuffer, 0x0404_4000);
    }

    #[test]
    fn records_a_2d_frame_from_a_display_list() {
        use crate::frame::new_boxed_frame;

        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let vertices = 0x0891_0000;
        // Two rectangles from one vertex buffer: the second PRIM continues
        // where the first stopped (vertex address auto-advance).
        let through_s16_color = (1 << 23) | (7 << 2) | (2 << 7); // 12-byte vertices
        memory.write(
            list,
            &[
                cmd(op::BASE, 0x08_0000),
                cmd(op::VERTEX_TYPE, through_s16_color),
                cmd(op::VERTEX_ADDRESS, 0x91_0000),
                cmd(op::FRAMEBUFFER_POINTER, 0x08_8000),
                cmd(op::PRIM, (6 << 16) | 2),
                cmd(op::PRIM, (6 << 16) | 2),
                cmd(op::FINISH, 0),
                cmd(op::END, 0),
            ],
        );
        for i in 0..4u32 {
            memory.write(vertices + 12 * i, &[0xFFFF_FFFF, i, 0]);
        }

        let mut frame = new_boxed_frame();
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
        let stats = capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap();

        assert_eq!(stats.draws, 2);
        assert_eq!(frame.vertices().len(), 12);
        // Same state, consecutive vertices: merged into one draw.
        assert_eq!(frame.draws().len(), 1);
        assert_eq!(frame.draws()[0].framebuffer, 0x0408_8000);
        // The second rectangle used vertices 2 and 3.
        assert_eq!(frame.vertices()[6].x, 2.0);
        assert_eq!(frame.shown_framebuffer, 0x0400_0000);
    }

    /// A 3D list with identity matrices and the viewport 100 + 10 x clip,
    /// float positions (`(3 << 7)` plus `format`), drawing into 0x04088000.
    fn list_3d(format: u32) -> Vec<u32> {
        let float = |value: f32| value.to_bits() >> 8;
        let mut words = vec![cmd(op::BASE, 0x08_0000), cmd(op::VERTEX_TYPE, (3 << 7) | format), cmd(op::FRAMEBUFFER_POINTER, 0x08_8000)];
        words.push(cmd(op::PROJECTION_MATRIX_NUMBER, 0));
        for value in [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0] {
            words.push(cmd(op::PROJECTION_MATRIX_DATA, float(value)));
        }
        for (number, data) in [(op::WORLD_MATRIX_NUMBER, op::WORLD_MATRIX_DATA), (op::VIEW_MATRIX_NUMBER, op::VIEW_MATRIX_DATA)] {
            words.push(cmd(number, 0));
            for value in [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] {
                words.push(cmd(data, float(value)));
            }
        }
        for (opcode, value) in [(op::VIEWPORT_X_SCALE, 10.0), (op::VIEWPORT_Y_SCALE, 10.0), (op::VIEWPORT_X_CENTER, 100.0), (op::VIEWPORT_Y_CENTER, 100.0)] {
            words.push(cmd(opcode, float(value)));
        }
        words
    }

    /// Writes a flat 4 x 4 grid of float control points (x = u / 3,
    /// y = v / 3, z = 0) at `address`, with `color` (8888) before each
    /// position if given; returns the address after them.
    fn control_grid(memory: &mut TestMemory, address: u32, color: Option<u32>) -> u32 {
        let mut words = Vec::new();
        for v in 0..4 {
            for u in 0..4 {
                words.extend(color);
                words.extend([u as f32 / 3.0, v as f32 / 3.0, 0.0f32].map(f32::to_bits));
            }
        }
        memory.write(address, &words);
        address + 4 * words.len() as u32
    }

    /// Kenka Bancho's yard barrier (2026-11-28) is six BEZIER commands:
    /// drawn as the GE tessellates them (`patch`), not left out. One 4 x 4
    /// patch cut 2 x 2: 9 vertices, 8 triangles.
    #[test]
    fn a_bezier_patch_is_drawn_as_triangles() {
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        control_grid(&mut memory, 0x0891_0000, Some(0xFF20_4060));
        let mut words = list_3d(7 << 2);
        words.extend([
            cmd(op::VERTEX_ADDRESS, 0x91_0000),
            cmd(op::PATCH_DIVISION, 0x0202),
            cmd(op::BEZIER, 0x0404),
            cmd(op::FINISH, 0),
            cmd(op::END, 0),
        ]);
        memory.write(list, &words);
        let mut frame = crate::frame::new_boxed_frame();
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
        let stats = capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap();

        assert_eq!(stats.curves, 1);
        assert_eq!(stats.curve_draws, 1);
        let indices: u32 = frame.draws().iter().map(|draw| draw.index_count).sum();
        assert_eq!(indices, 24);
        // The corners: control points (0, 0) and (1, 1) on screen at 100 + 10 x.
        let xs: Vec<f32> = frame.vertices().iter().map(|vertex| vertex.x).collect();
        assert!(xs.contains(&100.0) && xs.contains(&110.0), "{xs:?}");
        // The control points' colour, made opaque or kept, is the vertices'.
        assert!(frame.vertices().iter().all(|vertex| vertex.color & 0x00FF_FFFF == 0x0020_4060));
    }

    /// Kenka Bancho's word mini-game (2026-11-28): its swirl's splines took
    /// the walk to ~105 ms a frame, every frame was dropped as torn and the
    /// picture stood still. A curve that would take the frame's tessellation
    /// past `patch::BUDGET` is left out whole; the curves before and after
    /// it that fit are drawn, and the GE's address still moves past its
    /// control points (the PRIM behind it reads its own triangle).
    #[test]
    fn a_curve_past_the_frames_budget_is_left_out_and_the_rest_drawn() {
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let after = control_grid(&mut memory, 0x0891_0000, None);
        let triangle: Vec<u32> = [[0.5f32, 0.0, 0.0], [0.75, 0.0, 0.0], [0.5, 0.25, 0.0]].iter().flatten().map(|v| v.to_bits()).collect();
        memory.write(after, &triangle);
        let mut words = list_3d(0);
        words.extend([
            cmd(op::VERTEX_ADDRESS, 0x91_0000),
            cmd(op::PATCH_DIVISION, 0x0202),
            cmd(op::BEZIER, 0x0404),
            // 128 x 128 vertices in 127 tiles of 128 x 2: 65,024 units.
            cmd(op::VERTEX_ADDRESS, 0x91_0000),
            cmd(op::PATCH_DIVISION, 0x7F7F),
            cmd(op::BEZIER, 0x0404),
            cmd(op::PRIM, (3 << 16) | 3),
            cmd(op::VERTEX_ADDRESS, 0x91_0000),
            cmd(op::PATCH_DIVISION, 0x0202),
            cmd(op::BEZIER, 0x0404),
            cmd(op::FINISH, 0),
            cmd(op::END, 0),
        ]);
        memory.write(list, &words);
        let mut frame = crate::frame::new_boxed_frame();
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
        let stats = capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap();

        assert!(crate::patch::DEFAULT_BUDGET < 65_024);
        assert_eq!(stats.curves, 3);
        assert_eq!(stats.curves_over_budget, 1, "the big curve is left out");
        assert_eq!(stats.curve_draws, 2, "the small ones are drawn");
        assert_eq!(stats.curve_cost, 2 * 18);
        let xs: Vec<f32> = frame.vertices().iter().map(|vertex| vertex.x).collect();
        assert!(xs.contains(&107.5), "the PRIM read the triangle behind the control points: {xs:?}");
    }

    /// After a curve the GE's vertex address is past its control points,
    /// as after a PRIM (PPSSPP's Execute_Bezier: AdvanceVerts): a PRIM
    /// right after it reads the vertices that follow them.
    #[test]
    fn a_curve_moves_the_vertex_address_past_its_control_points() {
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let after = control_grid(&mut memory, 0x0891_0000, None);
        // A triangle right behind the control points, at x 0.5 .. 0.75.
        let triangle: Vec<u32> = [[0.5f32, 0.0, 0.0], [0.75, 0.0, 0.0], [0.5, 0.25, 0.0]].iter().flatten().map(|v| v.to_bits()).collect();
        memory.write(after, &triangle);
        let mut words = list_3d(0);
        words.extend([
            cmd(op::VERTEX_ADDRESS, 0x91_0000),
            cmd(op::PATCH_DIVISION, 0x0101),
            cmd(op::BEZIER, 0x0404),
            cmd(op::PRIM, (3 << 16) | 3),
            cmd(op::FINISH, 0),
            cmd(op::END, 0),
        ]);
        memory.write(list, &words);
        let mut frame = crate::frame::new_boxed_frame();
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
        capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap();

        let xs: Vec<f32> = frame.vertices().iter().map(|vertex| vertex.x).collect();
        assert!(xs.contains(&107.5), "the PRIM read the triangle behind the control points: {xs:?}");
    }

    /// Monster Hunter Freedom: one triangle (a 3-index strip) per PRIM, all
    /// from one vertex buffer. The PRIMs that follow each other are one job
    /// that copies only the vertices they use (lowest..highest index), and
    /// draw what the PRIMs one by one draw. Vertices 0-4 aren't readable
    /// here: a copy from vertex 0 (as before) would lose every triangle.
    #[test]
    fn indexed_prims_of_one_buffer_are_one_job_over_the_used_vertices() {
        let through_s16_color_u8_index = (1 << 23) | (7 << 2) | (2 << 7) | (1 << 11); // 12-byte vertices
        let vertices = 0x0891_0000;
        let indices = 0x0892_0000;
        let mut memory = TestMemory::default();
        for i in 5..14u32 {
            memory.write(vertices + 12 * i, &[0xFF00_0000 | i, (i << 16) | (10 * i), 0]);
        }
        memory.write(indices, &[u32::from_le_bytes([5, 6, 7, 11]), u32::from_le_bytes([12, 13, 8, 9]), u32::from_le_bytes([10, 0, 0, 0])]);
        let record = |memory: &mut TestMemory, separated: bool| {
            let list = 0x0890_0000;
            let mut words = vec![
                cmd(op::BASE, 0x08_0000),
                cmd(op::VERTEX_TYPE, through_s16_color_u8_index),
                cmd(op::VERTEX_ADDRESS, 0x91_0000),
                cmd(op::INDEX_ADDRESS, 0x92_0000),
                cmd(op::FRAMEBUFFER_POINTER, 0x08_8000),
            ];
            for _ in 0..3 {
                words.push(cmd(op::PRIM, (4 << 16) | 3));
                if separated {
                    words.push(cmd(op::NOP, 0));
                }
            }
            words.extend([cmd(op::FINISH, 0), cmd(op::END, 0)]);
            memory.write(list, &words);
            let mut frame = crate::frame::new_boxed_frame();
            let mut capture = Capture::new();
            capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, memory, Some(&mut frame));
            let stats = capture.handle(shown(), memory, Some(&mut frame)).unwrap();
            (stats.draws, stats.unreadable_draws, frame.vertices().to_vec(), frame.draws().len())
        };
        let batched = record(&mut memory, false);
        let one_by_one = record(&mut memory, true);
        assert_eq!(batched.0, 3);
        assert_eq!(batched.1, 0, "no triangle lost");
        assert_eq!(batched.2.len(), 9);
        assert_eq!(batched.2, one_by_one.2);
        assert_eq!(batched.3, one_by_one.3);
        // The second triangle is vertices 11, 12, 13.
        assert_eq!(batched.2[3].x, 110.0);
    }

    #[test]
    fn a_new_session_keeps_registers_set_once() {
        // MHF sets its scissor once at boot. After an Adrenaline savestate
        // load (a new plugin session) the game never sends it again: with
        // the registers forgotten, every draw was clipped to 0,0-0,0 and our
        // picture went black (2026-11-18).
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let scissor_end = (271 << 10) | 479;
        memory.write(list, &[cmd(op::SCISSOR_1, 0), cmd(op::SCISSOR_2, scissor_end), cmd(op::PRIM, 3)]);
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: list + 12, id: 1, context: 0 }, &mut memory, None);
        assert_eq!(capture.ge.register(op::SCISSOR_2), scissor_end);

        capture.start_session();
        assert_eq!(capture.queue_len, 0, "the lists are forgotten");
        assert_eq!(capture.ge.register(op::SCISSOR_2), scissor_end, "the registers are kept");

        capture.reset();
        assert_eq!(capture.ge.register(op::SCISSOR_2), 0, "reset still forgets everything");
    }

    #[test]
    fn the_ges_own_state_replaces_ours_after_a_new_session() {
        // After a savestate load the registers we kept are the pre-load
        // area's (MHF: the village's fog colour in the river field, the
        // distance hazed over, 2026-11-18). The plugin's block of the GE's
        // own registers and matrices replaces them.
        use crate::event_ring::{GE_STATE_PROJECTION, GE_STATE_REGISTERS, GE_STATE_WORLD};
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        memory.write(list, &[cmd(op::FOG_COLOR, 0x7F604F), cmd(op::PRIM, 3)]);
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: list + 8, id: 1, context: 0 }, &mut memory, None);
        capture.start_session();
        assert!(capture.waiting_for_ge_state());

        let block_address = 0x0880_4000; // the plugin's buffer (kernel RAM)
        let mut block = [0u32; GE_STATE_WORDS];
        // As sceGeGetCmd gives them: with the opcode in the top byte.
        block[GE_STATE_REGISTERS + op::FOG_COLOR as usize] = cmd(op::FOG_COLOR, 0x606050);
        block[GE_STATE_REGISTERS + op::SCISSOR_2 as usize] = cmd(op::SCISSOR_2, (271 << 10) | 479);
        block[GE_STATE_REGISTERS + op::PRIM as usize] = cmd(op::PRIM, 0x123); // acts: left alone
        for scale in [op::TEXTURE_SCALE_U, op::TEXTURE_SCALE_V] {
            block[GE_STATE_REGISTERS + scale as usize] = cmd(scale, 0x3F_8000); // 1.0, as ours
        }
        block[GE_STATE_WORLD] = 1.0f32.to_bits() >> 8; // 24-bit floats
        block[GE_STATE_PROJECTION + 15] = 2.0f32.to_bits() >> 8;
        memory.write(block_address, &block);
        let matrices_before = capture.ge.matrix_generation();
        capture.handle(Event::GeStateTaken { address: block_address, ok: true, psp_us: 0 }, &mut memory, None);

        assert!(!capture.waiting_for_ge_state());
        assert_eq!(capture.ge.register(op::FOG_COLOR), 0x606050);
        assert_eq!(capture.ge.register(op::SCISSOR_2), (271 << 10) | 479);
        assert_eq!(capture.ge.register(op::PRIM), 3, "a drawing command's register isn't taken over");
        assert_eq!(capture.ge.matrices.world[0], 1.0);
        assert_eq!(capture.ge.matrices.projection[15], 2.0);
        assert_ne!(capture.ge.matrix_generation(), matrices_before, "transforms are worked out again");
        let stats = capture.current_frame;
        assert_eq!(stats.ge_states, 1);
        assert_eq!(stats.ge_state_register_differences, 2, "fog colour and scissor differed");
        assert_eq!(stats.ge_state_matrix_differences, 2);
    }

    #[test]
    fn a_walk_stopped_early_misses_a_register_until_the_ges_state_comes() {
        // MHF's river field turned upside down for good (2026-11-18): the
        // walk stopped at a bad address (a VRAM sub-list not copied) and
        // missed the command that set the viewport back after a pass with a
        // flipped one; the game never sends it again. The frame says so
        // (`walk_stopped_early`) and the GE's own state puts it right.
        use crate::event_ring::GE_STATE_REGISTERS;
        let flipped = 0x42_4140; // +48.3 as a 24-bit float
        let normal = 0xC3_0800; // -136
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        // The flipped pass, then a jump into memory we can't read: the
        // reset that follows there is the GE's alone.
        memory.write(list, &[cmd(op::VIEWPORT_Y_SCALE, flipped), cmd(op::JUMP, 0x30_0000)]);
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).expect("a frame");
        assert!(stats.walk_stopped_early());
        assert_eq!(capture.ge.register(op::VIEWPORT_Y_SCALE), flipped);

        capture.expect_ge_state();
        let block_address = 0x0880_4000;
        let mut block = [0u32; GE_STATE_WORDS];
        block[GE_STATE_REGISTERS + op::VIEWPORT_Y_SCALE as usize] = cmd(op::VIEWPORT_Y_SCALE, normal);
        for scale in [op::TEXTURE_SCALE_U, op::TEXTURE_SCALE_V] {
            block[GE_STATE_REGISTERS + scale as usize] = cmd(scale, 0x3F_8000);
        }
        memory.write(block_address, &block);
        capture.handle(Event::GeStateTaken { address: block_address, ok: true, psp_us: 40 }, &mut memory, None);
        assert!(!capture.waiting_for_ge_state());
        assert_eq!(capture.ge.register(op::VIEWPORT_Y_SCALE), normal);
        assert_eq!(capture.current_frame.ge_state_register_differences, 1);
        assert_eq!(capture.current_frame.ge_state_psp_us, 40);
    }

    /// A list that CALLs a sublist in VRAM (as MHF's models do), which
    /// sets FOG_COLOR; the sublist isn't in memory yet.
    fn list_calling_into_vram(memory: &mut TestMemory) -> (u32, u32) {
        let list = 0x0890_0000;
        let sublist = 0x0410_0000;
        memory.write(list, &[cmd(op::BASE, 0x04_0000), cmd(op::CALL, 0x10_0000), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        (list, sublist)
    }

    #[test]
    fn a_walk_waits_at_a_vram_block_and_goes_on_once_it_is_copied() {
        // MHF's field: new content CALLs a sublist in a VRAM block never
        // requested; the walk stopped there (bad address) for this frame
        // and the next, and missed the rest of the list (2026-11-18).
        let mut memory = TestMemory::default();
        let (list, sublist) = list_calling_into_vram(&mut memory);
        let mut capture = Capture::new();
        capture.vram_waits = true;
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);
        assert_eq!(capture.waiting_for_vram(), Some(sublist));
        assert_eq!(capture.queue_len, 1, "the list stays queued where it stopped");

        // The plugin copied the block.
        memory.write(sublist, &[cmd(op::FOG_COLOR, 0x606050), cmd(op::RET, 0)]);
        capture.resume_after_vram(&mut memory, None, 1200);
        assert_eq!(capture.waiting_for_vram(), None);
        assert_eq!(capture.ge.register(op::FOG_COLOR), 0x606050);
        let stats = capture.handle(shown(), &mut memory, None).expect("a frame");
        assert_eq!((stats.bad_addresses, stats.lists_finished), (0, 1));
        assert_eq!((stats.vram_waits, stats.vram_wait_us), (1, 1200));
    }

    #[test]
    fn a_walk_that_waited_in_vain_ends_at_the_block_as_before() {
        let mut memory = TestMemory::default();
        let (list, sublist) = list_calling_into_vram(&mut memory);
        let mut capture = Capture::new();
        capture.vram_waits = true;
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);
        capture.give_up_vram(&mut memory, None, 40_000);
        assert_eq!(capture.queue_len, 0);
        let stats = capture.handle(shown(), &mut memory, None).expect("a frame");
        assert_eq!((stats.bad_addresses, stats.last_bad_address), (1, sublist));
        assert_eq!((stats.vram_waits, stats.vram_wait_us), (0, 40_000));
        assert!(stats.walk_stopped_early(), "the GE's state is asked for then");
    }

    #[test]
    fn without_vram_waits_a_walk_stops_at_the_block() {
        // The PC replay and plugins that can't copy at the GE sync.
        let mut memory = TestMemory::default();
        let (list, _) = list_calling_into_vram(&mut memory);
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);
        assert_eq!(capture.waiting_for_vram(), None);
        assert_eq!(capture.queue_len, 0);
    }

    /// Memory whose game goes on (the plugin stopped holding it in its GE
    /// sync) after `checks_left` of the walk's checks.
    #[derive(Default)]
    struct GameGoesOn {
        inner: TestMemory,
        checks_left: u32,
        checks: u32,
    }

    impl PspMemory for GameGoesOn {
        fn read_u32(&mut self, address: u32) -> Option<u32> {
            self.inner.read_u32(address)
        }
        fn walk_should_stop(&mut self) -> bool {
            self.checks += 1;
            self.checks > self.checks_left
        }
    }

    /// Kenka Bancho's word game (2026-12-06): the walk waited for the
    /// recorder past the plugin's 50 ms GE sync wait, the game went on and
    /// rewrote its list, and the walk ran on through the new words (a loop,
    /// 500,000 commands, 0.3-2 s, garbage targets): the frame was dropped as
    /// torn anyway, the picture held meanwhile. The walk stops once the game
    /// went on, and the frame's lists are left.
    #[test]
    fn a_walk_stops_once_the_game_went_on() {
        let mut memory = GameGoesOn { checks_left: 3, ..GameGoesOn::default() };
        let list = 0x0890_0000;
        let other = 0x0891_0000;
        memory.inner.write(
            list,
            &[cmd(op::BASE, 0x08_0000), cmd(op::FOG_COLOR, 0x10), cmd(op::JUMP, 0x90_0004), cmd(op::FINISH, 0), cmd(op::END, 0)],
        );
        memory.inner.write(other, &[cmd(op::FOG_COLOR, 0x20), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);
        assert_eq!(capture.queue_len, 0, "the list is left");
        capture.handle(Event::ListEnqueued { list: other, stall: 0, id: 2, context: 0 }, &mut memory, None);
        assert_eq!(capture.ge.register(op::FOG_COLOR), 0x10, "nothing of the frame is walked once the game went on");
        let stats = capture.handle(shown(), &mut memory, None).expect("a frame");
        assert_eq!(stats.endless_lists, 0, "not a runaway walk");
        let bound = 4 * crate::display_list::STOP_CHECK_ROUNDS * 2;
        assert!(stats.commands <= bound, "{} commands, at most {bound}", stats.commands);
        assert_eq!(stats.lists_left_moved_on, 2);
        assert_eq!(stats.lists_finished, 0);
        assert!(stats.walk_stopped_early(), "the GE's own state is asked for then");
    }

    /// Kenka Bancho's first street fight (2026-12-08): a walk resumed at a
    /// flip read a list the game had rewritten, as commands: PRIMs of up to
    /// 65,535 garbage vertices each through the CPU paths (792,682 vertices,
    /// 162,637 commands), 1.23 s of one frame with the picture held. The
    /// plugin had counted its sync timeout, but the walk asked only every
    /// `STOP_CHECK_ROUNDS` rounds, and 16 such rounds take seconds. A batch of
    /// PRIMs with many vertices asks first.
    #[test]
    fn a_walk_asks_before_prims_with_many_vertices() {
        let mut memory = GameGoesOn { checks_left: 1, ..GameGoesOn::default() };
        let list = 0x0890_0000;
        let mut words = vec![cmd(op::BASE, 0x08_0000)];
        for round in 0..40 {
            words.push(cmd(op::PRIM, (3 << 16) | 0xFFFF));
            words.push(cmd(op::FOG_COLOR, round));
        }
        words.extend([cmd(op::FINISH, 0), cmd(op::END, 0)]);
        memory.inner.write(list, &words);
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).expect("a frame");
        assert_eq!(stats.lists_left_moved_on, 1);
        assert!(stats.commands <= 2, "{} commands: PRIMs walked after the game went on", stats.commands);
    }

    #[test]
    fn state_survives_save_and_load() {
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        memory.write(list, &[cmd(op::BASE, 0x08_0000), cmd(op::PRIM, 3)]);

        let mut capture = Capture::new();
        // Stalls after the PRIM, so the list stays queued with BASE set.
        capture.handle(Event::ListEnqueued { list, stall: list + 8, id: 3, context: 0 }, &mut memory, None);

        let mut bytes = vec![0u8; 64 * 1024];
        let mut writer = Writer::new(&mut bytes);
        capture.save_state(&mut writer);
        assert!(!writer.overflowed());
        let len = writer.len();

        let mut restored = Capture::new();
        restored.load_state(&mut Reader::new(&bytes[..len])).unwrap();
        assert_eq!(restored.queue_len, 1);
        assert_eq!(restored.queue[0].id, 3);
        assert_eq!(restored.queue[0].pc, list + 8);
        assert_eq!(restored.ge.register(op::BASE), 0x08_0000);
        assert!(restored.depth_carry.is_nan(), "nothing carried yet");

        // The depth the last frame left (depth_carry) comes back with it,
        // so a dump's frame starts where the frame before left the depth.
        capture.depth_carry = 0.25;
        let mut writer = Writer::new(&mut bytes);
        capture.save_state(&mut writer);
        let len = writer.len();
        let mut restored = Capture::new();
        restored.load_state(&mut Reader::new(&bytes[..len])).unwrap();
        assert_eq!(restored.depth_carry, 0.25);
    }

    #[test]
    fn a_call_after_a_block_transfer_reads_the_transferred_commands() {
        // As MTX's riders: a transfer copies commands from RAM into VRAM,
        // then the list CALLs them there.
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let source = 0x08A0_0000;
        let destination = 0x0415_4480;
        memory.write(source, &[cmd(op::PRIM, 5), cmd(op::RET, 0), 0, 0]);
        // What VRAM held before: a different draw.
        memory.write(destination, &[cmd(op::PRIM, 1), cmd(op::RET, 0), 0, 0]);
        let stride = 16; // pixels
        memory.write(
            list,
            &[
                cmd(op::TRANSFER_SOURCE, source & 0xFF_FFF0),
                cmd(op::TRANSFER_SOURCE_WIDTH, ((source >> 8) & 0xFF_0000) | stride),
                cmd(op::TRANSFER_DESTINATION, destination & 0xFF_FFF0),
                cmd(op::TRANSFER_DESTINATION_WIDTH, ((destination >> 8) & 0xFF_0000) | stride),
                cmd(op::TRANSFER_SOURCE_POSITION, 0),
                cmd(op::TRANSFER_DESTINATION_POSITION, 0),
                cmd(op::TRANSFER_SIZE, 3), // 4 x 1 pixels
                cmd(op::TRANSFER_START, 1), // 32-bit pixels: 16 bytes
                cmd(op::BASE, 0x04_0000),
                cmd(op::CALL, destination & 0xFF_FFFF),
                cmd(op::FINISH, 0),
                cmd(op::END, 0),
            ],
        );

        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).unwrap();
        assert_eq!((stats.block_transfers, stats.draws, stats.vertices), (1, 1, 5));
        assert_eq!(stats.transfers_skipped, 0);
        // PSP memory itself is untouched, and the frame end forgot the copy.
        assert_eq!(memory.read_u32(destination), Some(cmd(op::PRIM, 1)));
        assert!(capture.ge_writes.is_empty());
    }

    #[test]
    fn a_capture_made_in_zeroed_memory_records_what_a_new_one_records() {
        use crate::frame::new_boxed_frame;
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let vertices = 0x0891_0000;
        let through_s16_color = (1 << 23) | (7 << 2) | (2 << 7);
        memory.write(
            list,
            &[
                cmd(op::BASE, 0x08_0000),
                cmd(op::VERTEX_TYPE, through_s16_color),
                cmd(op::VERTEX_ADDRESS, 0x91_0000),
                cmd(op::FRAMEBUFFER_POINTER, 0x08_8000),
                cmd(op::PRIM, (6 << 16) | 2),
                cmd(op::FINISH, 0),
                cmd(op::END, 0),
            ],
        );
        for i in 0..2u32 {
            memory.write(vertices + 12 * i, &[0xFFFF_FFFF, i, 0]);
        }
        let layout = std::alloc::Layout::new::<Capture>();
        let mut results = Vec::new();
        for zeroed in [false, true] {
            // Safe: a zeroed block of a Capture's layout, ours alone.
            let mut capture: Box<Capture> = if zeroed {
                unsafe {
                    let place = std::alloc::alloc_zeroed(layout) as *mut Capture;
                    Capture::init_zeroed(place);
                    Box::from_raw(place)
                }
            } else {
                Box::new(Capture::new())
            };
            let mut frame = new_boxed_frame();
            capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
            let stats = capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap();
            results.push((stats.draws, frame.description_hash(), frame.vertex_hash()));
        }
        assert_eq!(results[0].0, 1);
        assert_eq!(results[0], results[1]);
    }

    /// 2026-11-16 (performance refactor step 2, first Vita run): the Vita
    /// makes the capture in zeroed memory, where the builder's
    /// `Option<RawArena>` read as an empty arena instead of none. The builder
    /// kept it (it held "an arena" already) and every raw run of the MTX
    /// title went to the CPU as "arena full". A zeroed capture must hold no
    /// arena and take the vertex cache's real one.
    #[test]
    fn a_zeroed_capture_takes_the_vertex_caches_raw_arena() {
        let layout = std::alloc::Layout::new::<Capture>();
        // Safe: a zeroed block of a Capture's layout, ours alone.
        let mut capture: Box<Capture> = unsafe {
            let place = std::alloc::alloc_zeroed(layout) as *mut Capture;
            Capture::init_zeroed(place);
            Box::from_raw(place)
        };
        assert!(capture.builder.raw_arena().is_none(), "no arena before the vertex cache brings one");
        crate::raw_arena::ENABLED.store(true, core::sync::atomic::Ordering::Relaxed);
        let arena = Box::leak(vec![crate::frame::FrameVertex::default(); 16].into_boxed_slice());
        let cache = Box::leak(Box::new(crate::vertex_cache::VertexCache::new(arena)));
        cache.set_raw_arena(Box::leak(vec![0u8; crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice()));
        capture.set_vertex_cache(Some(cache));
        capture.set_direct_lists(Some(crate::frame_builder::DirectLists::boxed()));
        let raw = capture.builder.raw_arena().expect("the builder holds the cache's arena");
        assert_eq!(raw.bytes().len(), crate::raw_arena::WINDOW_BYTES as usize);
    }

    /// What a frame draws, whichever draws were joined and wherever its
    /// vertices were copied to: per run of vertices its draw's state, world
    /// matrix, primitive type, count and first position.
    fn runs_of(frame: &Frame) -> Vec<String> {
        let mut runs = Vec::new();
        for draw in &frame.draws[..frame.draw_count as usize] {
            let world = frame.raw_transforms[draw.transform as usize - 1].world;
            let state = crate::frame::Draw { first_vertex: 0, vertex_count: 0, first_index: 0, index_count: 0, transform: 0, ..*draw };
            let stride = crate::vertex::VertexFormat(draw.vertex_format).layout().size;
            for run in frame.indices[draw.first_index as usize..][..draw.index_count as usize].chunks_exact(3) {
                // Safe: the arena the capture copied this run's vertices into.
                let vertex = unsafe { core::slice::from_raw_parts(frame.raw_vertices.add((draw.first_vertex + run[2] as u32 * stride) as usize), stride as usize) };
                runs.push(format!("{state:?} {world:?} {} x {} {vertex:?}", run[0], run[1]));
            }
        }
        runs
    }

    /// A list called again in the walk is taken from its first call
    /// (`list_memo`): the frame and the GE's state come out as if it had been
    /// walked; with another world matrix too. Where a register it doesn't set
    /// changed, or memory may have (a transfer), it is walked.
    #[test]
    fn a_list_called_again_gives_what_walking_it_gives() {
        crate::raw_arena::ENABLED.store(true, core::sync::atomic::Ordering::Relaxed);
        crate::list_memo::WANTED.store(true, core::sync::atomic::Ordering::Relaxed);
        let float = |value: f32| value.to_bits() >> 8;
        let (main, model, other) = (0x0890_0000, 0x0891_0000, 0x0892_0000);
        // Textured strips of float positions with 16-bit texture coordinates.
        let format = 2 | 3 << 7;
        let mut memory = TestMemory::default();
        for vertex in 0..24u32 {
            memory.write(0x08A0_0000 + 16 * vertex, &[vertex, (vertex as f32).to_bits(), 2f32.to_bits(), (-3f32).to_bits()]);
        }
        let part = |texture: u32, vertices: u32| {
            [
                cmd(op::BASE, 0x08_0000),
                cmd(op::VERTEX_TYPE, format),
                cmd(op::VERTEX_ADDRESS, vertices),
                cmd(op::TEXTURE_MAP_ENABLE, 1),
                cmd(op::TEXTURE_FORMAT, 3),
                cmd(op::TEXTURE_SIZE_0, 4 | 4 << 8),
                cmd(op::TEXTURE_ADDRESS_0, texture),
                cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0010),
                cmd(op::PRIM, 4 << 16 | 4),
            ]
        };
        memory.write(model, &[&part(0xB0_0000, 0xA0_0000)[..], &part(0xB1_0000, 0xA0_0040)[..], &[cmd(op::RET, 0)]].concat());
        memory.write(other, &[&part(0xB2_0000, 0xA0_0080)[..], &[cmd(op::RET, 0)]].concat());
        let call = |list: u32| [cmd(op::BASE, 0x08_0000), cmd(op::CALL, list & 0xFF_FFFF)];
        let moved = |x: f32| [cmd(op::WORLD_MATRIX_NUMBER, 9), cmd(op::WORLD_MATRIX_DATA, float(x))];
        let transfer = [
            cmd(op::TRANSFER_SOURCE, 0xC0_0000),
            cmd(op::TRANSFER_SOURCE_WIDTH, 0x08_0010),
            cmd(op::TRANSFER_DESTINATION, 0xC1_0000),
            cmd(op::TRANSFER_DESTINATION_WIDTH, 0x08_0010),
            cmd(op::TRANSFER_SIZE, 3),
            cmd(op::TRANSFER_START, 1),
        ];
        memory.write(0x08C0_0000, &[0; 4]);
        let end = [cmd(op::FINISH, 0), cmd(op::END, 0)];
        // Each case: what follows the model's first call, and how many calls
        // are taken from it, how many of them moved, how many walked again.
        let cases: [(&str, Vec<u32>, (u32, u32, u32)); 8] = [
            ("right after it", call(model).to_vec(), (1, 0, 0)),
            ("after another list", [call(other), call(model), call(other)].concat(), (2, 0, 0)),
            ("elsewhere", [moved(5.0), call(model), moved(6.0), call(model), moved(0.0), call(model)].concat(), (3, 2, 0)),
            ("another blend mode", [vec![cmd(op::ALPHA_BLEND_ENABLE, 1)], call(model).to_vec(), call(model).to_vec()].concat(), (1, 0, 1)),
            ("a register it sets itself", [vec![cmd(op::TEXTURE_ADDRESS_0, 0xB5_0000)], call(model).to_vec()].concat(), (1, 0, 0)),
            ("another view", [vec![cmd(op::VIEW_MATRIX_NUMBER, 9), cmd(op::VIEW_MATRIX_DATA, float(2.0))], call(model).to_vec()].concat(), (0, 0, 1)),
            ("after a transfer", [&transfer[..], &call(model)[..]].concat(), (0, 0, 0)),
            ("a draw of the caller goes on", [call(model).to_vec(), vec![cmd(op::PRIM, 4 << 16 | 4)]].concat(), (1, 0, 0)),
        ];
        for (name, rest, expected) in cases {
            memory.write(main, &[&list_3d(format)[..], &call(model)[..], &rest[..], &end[..]].concat());
            let mut outcomes = Vec::new();
            for with_memo in [false, true] {
                let mut capture = Box::new(Capture::new());
                capture.set_gpu_transform(true);
                let arena = Box::leak(vec![crate::frame::FrameVertex::default(); 16].into_boxed_slice());
                let cache = Box::leak(Box::new(crate::vertex_cache::VertexCache::new(arena)));
                cache.set_raw_arena(Box::leak(vec![0u8; crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice()));
                capture.set_vertex_cache(Some(cache));
                capture.set_direct_lists(Some(crate::frame_builder::DirectLists::boxed()));
                capture.set_list_memo(with_memo.then(crate::list_memo::ListMemo::boxed));
                let mut frame = crate::frame::new_boxed_frame();
                capture.handle(Event::ListEnqueued { list: main, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
                let state: Vec<u32> = (0x10..=0xEFu8).filter(|opcode| !matches!(opcode, 0x3A..=0x41)).map(|opcode| capture.ge.register(opcode)).collect();
                let (vertex_address, palette) = (capture.ge.vertex_address, capture.palette.key());
                let stats = capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap();
                let lists = stats.lists;
                assert!(stats.direct.prims > 0, "{name}: drawn raw");
                outcomes.push(((runs_of(&frame), stats.draws, stats.vertices, stats.direct.prims, state, vertex_address, palette), (lists.repeated, lists.moved, lists.missed)));
            }
            assert_eq!(outcomes[0].0, outcomes[1].0, "{name}");
            assert_eq!((outcomes[0].1, outcomes[1].1), ((0, 0, 0), expected), "{name}");
        }
    }

    #[test]
    fn a_whole_tracks_lists_are_remembered_to_its_second_pass() {
        // NFS's Nexus East (2026-12-16) draws 155 lists, most of them twice:
        // with room for 112 the memo started over in the middle of the first
        // pass, and the second one walked 129 lists again.
        crate::raw_arena::ENABLED.store(true, core::sync::atomic::Ordering::Relaxed);
        crate::list_memo::WANTED.store(true, core::sync::atomic::Ordering::Relaxed);
        const LISTS: u32 = 155;
        let format = 2 | 3 << 7;
        let mut memory = TestMemory::default();
        for vertex in 0..4u32 {
            memory.write(0x08A0_0000 + 16 * vertex, &[vertex, (vertex as f32).to_bits(), 2f32.to_bits(), (-3f32).to_bits()]);
        }
        let model = |number: u32| 0x0891_0000 + 64 * number;
        for number in 0..LISTS {
            // A textured strip: what goes to the GPU raw is remembered.
            let list = [
                cmd(op::BASE, 0x08_0000),
                cmd(op::VERTEX_TYPE, format),
                cmd(op::VERTEX_ADDRESS, 0xA0_0000),
                cmd(op::TEXTURE_MAP_ENABLE, 1),
                cmd(op::TEXTURE_FORMAT, 3),
                cmd(op::TEXTURE_SIZE_0, 4 | 4 << 8),
                cmd(op::TEXTURE_ADDRESS_0, 0xB0_0000),
                cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0010),
                cmd(op::PRIM, 4 << 16 | 4),
                cmd(op::RET, 0),
            ];
            memory.write(model(number), &list);
        }
        let pass: Vec<u32> = (0..LISTS).flat_map(|number| [cmd(op::BASE, 0x08_0000), cmd(op::CALL, model(number) & 0xFF_FFFF)]).collect();
        let main = 0x0890_0000;
        memory.write(main, &[&list_3d(format)[..], &pass[..], &pass[..], &[cmd(op::FINISH, 0), cmd(op::END, 0)]].concat());
        let mut capture = Box::new(Capture::new());
        capture.set_gpu_transform(true);
        let arena = Box::leak(vec![crate::frame::FrameVertex::default(); 16].into_boxed_slice());
        let cache = Box::leak(Box::new(crate::vertex_cache::VertexCache::new(arena)));
        cache.set_raw_arena(Box::leak(vec![0u8; crate::raw_arena::WINDOW_BYTES as usize].into_boxed_slice()));
        capture.set_vertex_cache(Some(cache));
        capture.set_direct_lists(Some(crate::frame_builder::DirectLists::boxed()));
        capture.set_list_memo(Some(crate::list_memo::ListMemo::boxed()));
        let mut frame = crate::frame::new_boxed_frame();
        capture.handle(Event::ListEnqueued { list: main, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
        let lists = capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap().lists;
        assert_eq!((lists.repeated, lists.missed, lists.restarts), (LISTS, 0, 0));
    }

    #[test]
    fn a_transfer_in_a_sub_list_that_rewrites_the_caller_is_seen_after_ret() {
        // The walk keeps the caller's command window during a CALL; a block
        // transfer in the sub-list rewrites the caller's next commands, which
        // must be read again after the RET.
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let sub = 0x0891_0000;
        let source = 0x08A0_0000;
        let destination = list + 16;
        memory.write(source, &[cmd(op::PRIM, 5), cmd(op::FINISH, 0), cmd(op::END, 0), 0]);
        memory.write(
            list,
            &[
                cmd(op::BASE, 0x08_0000),
                cmd(op::CALL, sub & 0xFF_FFFF),
                cmd(op::NOP, 0),
                cmd(op::NOP, 0),
                cmd(op::NOP, 0), // list + 16: replaced by the transfer
                cmd(op::FINISH, 0),
                cmd(op::END, 0),
            ],
        );
        let stride = 16;
        memory.write(
            sub,
            &[
                cmd(op::TRANSFER_SOURCE, source & 0xFF_FFF0),
                cmd(op::TRANSFER_SOURCE_WIDTH, ((source >> 8) & 0xFF_0000) | stride),
                cmd(op::TRANSFER_DESTINATION, destination & 0xFF_FFF0),
                cmd(op::TRANSFER_DESTINATION_WIDTH, ((destination >> 8) & 0xFF_0000) | stride),
                cmd(op::TRANSFER_SOURCE_POSITION, 0),
                cmd(op::TRANSFER_DESTINATION_POSITION, 0),
                cmd(op::TRANSFER_SIZE, 3), // 4 x 1 pixels
                cmd(op::TRANSFER_START, 1), // 32-bit pixels: 16 bytes
                cmd(op::RET, 0),
            ],
        );
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).unwrap();
        assert_eq!((stats.block_transfers, stats.draws, stats.vertices), (1, 1, 5));
    }

    #[test]
    fn big_uploads_into_one_vram_area_are_followed_in_order() {
        // God of War: Chains of Olympus streams ~530 KB of sub-lists and
        // vertices per frame through one VRAM area (0x041CC95C): a block
        // transfer from RAM (512-byte rows, up to 467 of them), then a CALL
        // into the area, then the next upload over it (2026-11-22). Each CALL
        // must see the upload right before it, however big.
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let (first, second) = (0x0970_0000, 0x0972_0000);
        let area = 0x041C_C95C;
        let rows = 80; // 40 KiB, more than the 32 blocks copies may take
        memory.write(first, &[cmd(op::PRIM, (3 << 16) | 5), cmd(op::RET, 0)]);
        memory.write(first + 8, &vec![0; (rows * 512 / 4 - 2) as usize]);
        memory.write(second, &[cmd(op::PRIM, (3 << 16) | 7), cmd(op::RET, 0)]);
        memory.write(second + 8, &vec![0; (rows * 512 / 4 - 2) as usize]);
        let upload = |source: u32| {
            [
                cmd(op::TRANSFER_SOURCE, source & 0xFF_FFF0),
                cmd(op::TRANSFER_SOURCE_WIDTH, ((source >> 8) & 0xFF_0000) | 128),
                cmd(op::TRANSFER_DESTINATION, area & 0xFF_FFF0),
                cmd(op::TRANSFER_DESTINATION_WIDTH, ((area >> 8) & 0xFF_0000) | 128),
                cmd(op::TRANSFER_SOURCE_POSITION, 0),
                cmd(op::TRANSFER_DESTINATION_POSITION, (area & 0xF) / 4), // x in 32-bit pixels
                cmd(op::TRANSFER_SIZE, ((rows - 1) << 10) | 127), // 128 x rows pixels
                cmd(op::TRANSFER_START, 1),
            ]
        };
        let mut commands = vec![cmd(op::BASE, 0x04_0000)];
        commands.extend(upload(first));
        commands.push(cmd(op::CALL, area & 0xFF_FFFF));
        commands.extend(upload(second));
        commands.push(cmd(op::CALL, area & 0xFF_FFFF));
        commands.extend([cmd(op::FINISH, 0), cmd(op::END, 0)]);
        memory.write(list, &commands);

        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).unwrap();
        assert_eq!(stats.transfers_skipped, 0);
        assert_eq!((stats.block_transfers, stats.draws, stats.vertices), (2, 2, 12));
    }

    #[test]
    fn gameplay_uploads_past_the_titles_count_are_followed() {
        // God of War in the game (2026-11-22): 351 uploads per frame, most of
        // them 512-byte rows into one scratch area (0x0418A000) the next CALL
        // runs, object after object. After the 192nd the redirects ran out,
        // the uploads were skipped and the CALLs walked stale VRAM: vertex
        // floats as commands, 1.1M "vertices", ~120 ms walks.
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        let area = 0x0418_A000;
        let uploads = 400u32;
        // Row counts (512 bytes each) as in the frame's first uploads.
        let row_counts = [38u32, 8, 5, 17, 4, 2, 105, 1, 43, 127];
        let mut commands = vec![cmd(op::BASE, 0x04_0000)];
        let mut vertices = 0;
        let mut next_source = 0x0900_0000;
        for index in 0..uploads {
            // Each object's sub-list in RAM: one PRIM with its own count.
            let rows = row_counts[index as usize % row_counts.len()];
            let source = next_source;
            next_source += rows * 512;
            let count = 3 + index % 5;
            vertices += count;
            memory.write(source, &[cmd(op::PRIM, (3 << 16) | count), cmd(op::RET, 0)]);
            memory.write(source + 8, &vec![0; (rows * 512 / 4 - 2) as usize]);
            commands.extend([
                cmd(op::TRANSFER_SOURCE, source & 0xFF_FFF0),
                cmd(op::TRANSFER_SOURCE_WIDTH, ((source >> 8) & 0xFF_0000) | 128),
                cmd(op::TRANSFER_DESTINATION, area & 0xFF_FFF0),
                cmd(op::TRANSFER_DESTINATION_WIDTH, ((area >> 8) & 0xFF_0000) | 128),
                cmd(op::TRANSFER_SOURCE_POSITION, 0),
                cmd(op::TRANSFER_DESTINATION_POSITION, 0),
                cmd(op::TRANSFER_SIZE, ((rows - 1) << 10) | 127),
                cmd(op::TRANSFER_START, 1),
                cmd(op::CALL, area & 0xFF_FFFF),
            ]);
        }
        commands.extend([cmd(op::FINISH, 0), cmd(op::END, 0)]);
        memory.write(list, &commands);

        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).unwrap();
        assert_eq!(stats.transfers_skipped, 0);
        assert_eq!((stats.block_transfers, stats.draws, stats.vertices), (uploads, uploads, vertices));
    }

    #[test]
    fn a_transfer_too_big_to_follow_is_skipped_whole() {
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        memory.write(
            list,
            &[
                cmd(op::TRANSFER_SOURCE, 0x00_0000),
                cmd(op::TRANSFER_SOURCE_WIDTH, 0x09_0000 | 512),
                cmd(op::TRANSFER_DESTINATION, 0x00_0000),
                cmd(op::TRANSFER_DESTINATION_WIDTH, 0x04_0000 | 512),
                cmd(op::TRANSFER_SIZE, (271 << 10) | 479), // a whole 480x272 screen
                cmd(op::TRANSFER_START, 1),
                cmd(op::FINISH, 0),
                cmd(op::END, 0),
            ],
        );
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, None);
        assert!(capture.ge_writes.is_empty());
        let stats = capture.handle(shown(), &mut memory, None).unwrap();
        assert_eq!(stats.transfers_skipped, 1);
    }

    #[test]
    fn reused_id_replaces_unfinished_list() {
        let mut memory = TestMemory::default();
        let list = 0x0890_0000;
        memory.write(list, &[cmd(op::PRIM, 3), cmd(op::FINISH, 0), cmd(op::END, 0)]);

        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list, stall: list, id: 1, context: 0 }, &mut memory, None);
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 1, context: 0 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).unwrap();
        assert_eq!(stats.lists_abandoned, 1);
        assert_eq!(stats.draws, 1);
    }

    /// Monster Hunter Freedom after the name keyboard: the game's fog
    /// parameters were set once; a list run with a context (or between
    /// sceGeSaveContext and sceGeRestoreContext) zeroed them, and the PSP
    /// put them back. Without that the hunter was fully fogged (black).
    #[test]
    fn a_list_with_a_context_leaves_the_state_as_it_was() {
        let mut memory = TestMemory::default();
        let setup = 0x0890_0000;
        let utility = 0x0891_0000;
        let game = 0x0892_0000;
        memory.write(setup, &[cmd(op::FOG_END, 0x44_8000), cmd(op::FOG_SCALE, 0x3A_1000), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        memory.write(utility, &[cmd(op::FOG_END, 0), cmd(op::FOG_SCALE, 0), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        memory.write(game, &[cmd(op::PRIM, 3), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        let mut capture = Capture::new();
        capture.handle(Event::ListEnqueued { list: setup, stall: 0, id: 0, context: 0 }, &mut memory, None);
        capture.handle(Event::ListEnqueued { list: utility, stall: 0, id: 1, context: 0x0990_0000 }, &mut memory, None);
        assert_eq!(capture.ge.register(op::FOG_END), 0x44_8000);
        assert_eq!(capture.ge.register(op::FOG_SCALE), 0x3A_1000);

        // The same by sceGeSaveContext / sceGeRestoreContext.
        capture.handle(Event::ContextSaved { address: 0x0990_1000, ok: true }, &mut memory, None);
        capture.handle(Event::ListEnqueued { list: utility, stall: 0, id: 2, context: 0 }, &mut memory, None);
        assert_eq!(capture.ge.register(op::FOG_END), 0);
        capture.handle(Event::ContextRestored { address: 0x0990_1000, ok: true }, &mut memory, None);
        assert_eq!(capture.ge.register(op::FOG_END), 0x44_8000);

        capture.handle(Event::ListEnqueued { list: game, stall: 0, id: 3, context: 0 }, &mut memory, None);
        let stats = capture.handle(shown(), &mut memory, None).unwrap();
        assert_eq!((stats.contexts_saved, stats.contexts_restored, stats.contexts_missing), (2, 2, 0));
    }

    /// A list with a context that stalls keeps its changes until it
    /// finishes, and saves the state only once (at its first walk).
    #[test]
    fn a_stalled_list_with_a_context_restores_at_its_finish() {
        let mut memory = TestMemory::default();
        let list = 0x0891_0000;
        memory.write(list, &[cmd(op::FOG_END, 0x11_0000), cmd(op::FOG_SCALE, 0), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        let mut capture = Capture::new();
        capture.ge.set_register(Command(((op::FOG_END as u32) << 24) | 0x44_8000));
        capture.handle(Event::ListEnqueued { list, stall: list + 4, id: 1, context: 0x0990_0000 }, &mut memory, None);
        assert_eq!(capture.ge.register(op::FOG_END), 0x11_0000);
        capture.handle(Event::StallUpdated { id: 1, stall: list + 8 }, &mut memory, None);
        capture.handle(Event::StallUpdated { id: 1, stall: 0 }, &mut memory, None);
        assert_eq!(capture.ge.register(op::FOG_END), 0x44_8000);
        let stats = capture.handle(shown(), &mut memory, None).unwrap();
        assert_eq!((stats.contexts_saved, stats.contexts_restored), (1, 1));
    }

    /// PSP memory the game writes to when the walk reads the word at `at`.
    struct GameWritesDuringWalk {
        memory: TestMemory,
        at: u32,
        writes: Vec<(u32, Vec<u32>)>,
    }
    impl PspMemory for GameWritesDuringWalk {
        fn read_u32(&mut self, address: u32) -> Option<u32> {
            if physical(address) == physical(self.at) {
                for (to, words) in self.writes.drain(..) {
                    self.memory.write(to, &words);
                }
            }
            self.memory.read_u32(address)
        }
    }

    const PALETTE_LIST: u32 = 0x0890_0000;
    const PALETTE: u32 = 0x0880_0000;

    /// A list that loads the palette at `PALETTE` and draws a CLUT8 sprite
    /// with it; `at` is its PRIM, word 32.
    fn palette_memory() -> GameWritesDuringWalk {
        let list = PALETTE_LIST;
        let mut words = vec![
            cmd(op::BASE, 0x08_0000),
            cmd(op::VERTEX_TYPE, (1 << 23) | (2 << 7) | (7 << 2) | 2), // through, s16, 8888, u16 texture
            cmd(op::VERTEX_ADDRESS, 0x91_0000),
            cmd(op::FRAMEBUFFER_POINTER, 0x08_8000),
            cmd(op::TEXTURE_MAP_ENABLE, 1),
            cmd(op::TEXTURE_FORMAT, 5), // CLUT8
            cmd(op::TEXTURE_SIZE_0, 4 | (4 << 8)),
            cmd(op::TEXTURE_ADDRESS_0, 0x95_0000),
            cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0010),
            cmd(op::CLUT_ADDRESS, 0x80_0000),
            cmd(op::CLUT_ADDRESS_UPPER, 0x08_0000),
            cmd(op::CLUT_FORMAT, 0x00_FF03),
            cmd(op::CLUT_LOAD, 1),
        ];
        words.resize(32, cmd(op::NOP, 0)); // the PRIM in a later cache line of the list
        words.extend([cmd(op::PRIM, (6 << 16) | 2), cmd(op::FINISH, 0), cmd(op::END, 0)]);
        let mut memory = GameWritesDuringWalk { memory: TestMemory::default(), at: list + 4 * 32, writes: Vec::new() };
        memory.memory.write(list, &words);
        memory.memory.write(0x0891_0000, &[0, 0xFFFF_FFFF, 0, 0, 16 | (16 << 16), 0xFFFF_FFFF, 16 | (16 << 16), 0]);
        memory.memory.write(0x0895_0000, &[0; 64]);
        memory
    }

    /// One frame of that list, all of it there at the enqueue (`stall` 0) or
    /// in parts: its palette's words as recorded.
    fn record_palette(capture: &mut Capture, memory: &mut GameWritesDuringWalk) -> Vec<u32> {
        let mut frame = crate::frame::new_boxed_frame();
        capture.handle(Event::ListEnqueued { list: PALETTE_LIST, stall: 0, id: 0, context: 0 }, memory, Some(&mut frame));
        capture.handle(shown(), memory, Some(&mut frame)).unwrap();
        assert_eq!(frame.palettes().len(), 1);
        frame.palette_words[..8].to_vec()
    }

    /// The game rewrites a palette while its list is walked (Kenka Bancho's
    /// cloud wipe: the next frame's ramp, 2-4.5 ms after the enqueue, our
    /// walk takes ~10 ms). The GE drew with the words of the enqueue's time;
    /// so must we, once the palette is known to change every frame.
    #[test]
    fn a_palette_rewritten_during_the_walk_keeps_the_words_of_the_enqueue() {
        let mut memory = palette_memory();
        let mut capture = Box::new(Capture::new());
        for (n, value) in [(1u32, 0x1111_1111u32), (2, 0x2222_2222)] {
            memory.memory.write(PALETTE, &[value; 8]);
            assert_eq!(record_palette(&mut capture, &mut memory), [value; 8], "frame {n}");
        }
        // Frame 3: the game writes frame 4's palette when the walk reaches the PRIM.
        memory.memory.write(PALETTE, &[0x3333_3333; 8]);
        memory.writes.push((PALETTE, vec![0x4444_4444; 8]));
        assert_eq!(record_palette(&mut capture, &mut memory), [0x3333_3333; 8], "the enqueue's words, not the next frame's");
    }

    /// Final Fantasy's menu closes: the last menu frame's list still draws
    /// the crystals, whose palettes never changed before, and the game frees
    /// the menu's memory and loads the field over it while our walk is on its
    /// way. Sony's emulator drew them with the words of the enqueue.
    #[test]
    fn a_still_palette_freed_during_the_walk_keeps_the_words_of_the_enqueue() {
        let mut memory = palette_memory();
        let mut capture = Box::new(Capture::new());
        capture.set_still_palette_room(Box::leak(Box::new([0; crate::early_palettes::STILL_WORDS])));
        memory.memory.write(PALETTE, &[0x1111_1111; 8]);
        for _ in 0..3 {
            assert_eq!(record_palette(&mut capture, &mut memory), [0x1111_1111; 8]);
        }
        memory.writes.push((PALETTE, vec![0x4444_4444; 8]));
        assert_eq!(record_palette(&mut capture, &mut memory), [0x1111_1111; 8], "the enqueue's words, not the field's");
    }

    /// A list that comes in parts: what the game writes before it gives the
    /// GE the next part is meant for that part. The words read when the first
    /// part came are too old then.
    #[test]
    fn a_still_palette_written_before_the_lists_next_part_is_read_again() {
        let mut memory = palette_memory();
        let mut capture = Box::new(Capture::new());
        capture.set_still_palette_room(Box::leak(Box::new([0; crate::early_palettes::STILL_WORDS])));
        memory.memory.write(PALETTE, &[0x1111_1111; 8]);
        for _ in 0..3 {
            record_palette(&mut capture, &mut memory);
        }
        let mut frame = crate::frame::new_boxed_frame();
        capture.handle(Event::ListEnqueued { list: PALETTE_LIST, stall: PALETTE_LIST + 16, id: 0, context: 0 }, &mut memory, Some(&mut frame));
        memory.memory.write(PALETTE, &[0x2222_2222; 8]);
        capture.handle(Event::StallUpdated { id: 0, stall: 0 }, &mut memory, Some(&mut frame));
        capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap();
        assert_eq!(frame.palette_words[..8], [0x2222_2222; 8]);
    }

    /// Kenka Bancho's fight afterimage (2026-12-09): before its PAUSE the
    /// list draws the trail with the RAM copy of the last frame's trail;
    /// while the GE waits the game copies the new trail into that same RAM
    /// texture, flips, and after sceGeContinue the list adds it over the
    /// scene. The texture's capture sample must be the data the frame's
    /// draws after the resume used: with the first draw's, every decode the
    /// display made (after the game's copy) "moved on" from the frame, and
    /// two frames in three were not shown (afterimage at ~10 fps).
    #[test]
    fn a_texture_drawn_again_after_a_pause_is_sampled_again() {
        let list = 0x0890_0000;
        let texture = 0x0895_0000;
        let textured = [
            cmd(op::BASE, 0x08_0000),
            cmd(op::VERTEX_TYPE, (1 << 23) | (2 << 7) | (7 << 2) | 2), // through, s16, 8888, u16 texture
            cmd(op::VERTEX_ADDRESS, 0x91_0000),
            cmd(op::FRAMEBUFFER_POINTER, 0x08_8000),
            cmd(op::TEXTURE_MAP_ENABLE, 1),
            cmd(op::TEXTURE_FORMAT, 3), // 8888
            cmd(op::TEXTURE_SIZE_0, 4 | (4 << 8)),
            cmd(op::TEXTURE_ADDRESS_0, 0x95_0000),
            cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0010),
            cmd(op::PRIM, (6 << 16) | 2),
            cmd(op::SIGNAL, 0x03_0000),
            cmd(op::END, 0),
            cmd(op::FINISH, 0),
            cmd(op::END, 0),
            cmd(op::PRIM, (6 << 16) | 2),
            cmd(op::FINISH, 0),
            cmd(op::END, 0),
        ];
        let sample_of = |words: &[u32]| {
            let positions = crate::texture::quick_sample_positions_in(words.len());
            crate::texture::quick_sample(&positions.map(|position| words[position]))
        };
        let old: Vec<u32> = (0..256u32).map(|n| n.wrapping_mul(0x9E37_79B9) | 1).collect();
        let new: Vec<u32> = old.iter().map(|word| !word).collect();
        assert_ne!(sample_of(&old), sample_of(&new));
        let record = |resample: bool| {
            let mut memory = TestMemory::default();
            memory.write(list, &textured);
            let corner = |at: u32| [0, 0xFFFF_FFFF, at | (at << 16), 0];
            for (n, at) in [0u32, 16, 0, 16].into_iter().enumerate() {
                memory.write(0x0891_0000 + 16 * n as u32, &corner(at));
            }
            memory.write(texture, &old);
            RESAMPLE_AFTER_RESUME.store(resample, core::sync::atomic::Ordering::Relaxed);
            let mut capture = Box::new(Capture::new());
            capture.walk_on_at_pause = Some(false); // the flip's way
            let mut frame = crate::frame::new_boxed_frame();
            capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
            assert_eq!(capture.current_frame.draws, 1, "the GE waits at the pause");
            memory.write(texture, &new); // the game's copy while the GE waits
            let stats = capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap();
            RESAMPLE_AFTER_RESUME.store(true, core::sync::atomic::Ordering::Relaxed);
            assert_eq!((stats.draws, stats.flips_resumed), (2, 1));
            assert_eq!(frame.textures().len(), 1);
            frame.texture_sample(0)
        };
        assert_eq!(record(true), sample_of(&new), "the data the draw after the resume used");
        assert_eq!(record(false), sample_of(&old), "switched off: the first draw's, as before");
    }

    /// The list walked on at its PAUSE (`walks_on_at_pause`): its draws
    /// after the pause are recorded before the game's copy into the RAM
    /// texture, but the GE draws them after it (sceGeContinue, after the
    /// flip). The flip samples the frame's textures again, so the sample is
    /// the copy the display decodes.
    #[test]
    fn a_list_walked_on_at_its_pause_samples_its_textures_at_the_flip() {
        let list = 0x0890_0000;
        let texture = 0x0895_0000;
        let textured = [
            cmd(op::BASE, 0x08_0000),
            cmd(op::VERTEX_TYPE, (1 << 23) | (2 << 7) | (7 << 2) | 2), // through, s16, 8888, u16 texture
            cmd(op::VERTEX_ADDRESS, 0x91_0000),
            cmd(op::FRAMEBUFFER_POINTER, 0x08_8000),
            cmd(op::TEXTURE_MAP_ENABLE, 1),
            cmd(op::TEXTURE_FORMAT, 3), // 8888
            cmd(op::TEXTURE_SIZE_0, 4 | (4 << 8)),
            cmd(op::TEXTURE_ADDRESS_0, 0x95_0000),
            cmd(op::TEXTURE_BUFFER_WIDTH_0, 0x08_0010),
            cmd(op::PRIM, (6 << 16) | 2),
            cmd(op::SIGNAL, 0x03_0000),
            cmd(op::END, 0),
            cmd(op::FINISH, 0),
            cmd(op::END, 0),
            cmd(op::PRIM, (6 << 16) | 2),
            cmd(op::FINISH, 0),
            cmd(op::END, 0),
        ];
        let sample_of = |words: &[u32]| {
            let positions = crate::texture::quick_sample_positions_in(words.len());
            crate::texture::quick_sample(&positions.map(|position| words[position]))
        };
        let old: Vec<u32> = (0..256u32).map(|n| n.wrapping_mul(0x9E37_79B9) | 1).collect();
        let new: Vec<u32> = old.iter().map(|word| !word).collect();
        let mut memory = TestMemory::default();
        memory.write(list, &textured);
        let corner = |at: u32| [0, 0xFFFF_FFFF, at | (at << 16), 0];
        for (n, at) in [0u32, 16, 0, 16].into_iter().enumerate() {
            memory.write(0x0891_0000 + 16 * n as u32, &corner(at));
        }
        memory.write(texture, &old);
        let mut capture = Box::new(Capture::new());
        let mut frame = crate::frame::new_boxed_frame();
        capture.handle(Event::ListEnqueued { list, stall: 0, id: 0, context: 0 }, &mut memory, Some(&mut frame));
        assert_eq!(capture.current_frame.draws, 2, "walked on at the pause");
        memory.write(texture, &new); // the game's copy while the GE waits
        let stats = capture.handle(shown(), &mut memory, Some(&mut frame)).unwrap();
        assert_eq!((stats.draws, stats.flips_resumed, stats.lists_finished), (2, 1, 1));
        assert_eq!(frame.textures().len(), 1);
        assert_eq!(frame.texture_sample(0), sample_of(&new), "the copy the draw after the pause reads on the GE");
    }
}
