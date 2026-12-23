//! Stage C of the latency plan: a frame drawn while the capture still
//! records it.
//!
//! The display thread sleeps in the LCD-sync hook toward the next PSP
//! refresh (display_hooks.rs `lcdc_sync_hooked`) and draws a frame the
//! moment it is published (`RENDER_AT_PUBLISH`). By then the capture has
//! long made most of its draws: Monster Hunter Freedom's quest has ~3/4 of
//! them final, with their copies done, when the pass that shows the
//! previous frame leaves the display idle (core `early_frame`).
//! So the wait draws them as they become ready, in a scene opened
//! early (`wait_drawing_early`), and the publish only adds the rest
//! (`finish_early`): the GPU gets the frame earlier, the picture is the same.
//!
//! Exact by construction, within guards: the early draws are the frame's
//! first draws in its final order, each final and with everything it reads
//! in place (core `early_frame`), drawn by the same draw functions with the
//! values the frame's end would give them (draw.rs `EarlyFrameEnd`, the
//! index lists from the capture's lists, textures looked up per texture
//! with their palette hash resolved, `textures::texture_early`). Hiding is
//! off for them: a hidden draw is one a later draw paints over completely,
//! so drawing it changes nothing. A frame takes this way only when the last
//! frame was drawn into the shown framebuffer's target alone, its first
//! draw paints the whole target (so a scene given up leaves nothing the
//! full redraw keeps), and it draws into the other framebuffer; at the
//! publish everything is checked again, else the early scene is ended and
//! the frame drawn in full (`abandon_early`).
//!
//! The early scene is the first scene of a split frame (frame_loop
//! `SCENE_SPLIT`): it ends as soon as the GPU has finished every earlier
//! frame (`split_early_if_idle`), so its fragments run while the capture
//! still walks the frame, and the rest goes into the second scene (the depth
//! across in the split's surfaces, as any split). MHF's quest: 3.0 -> 2.0
//! refreshes behind Sony's picture. Debug `earlydraw 0|1`
//! (on by default; needs the capture's board, core `early_frame::ENABLED`).

use core::ptr::null;
use core::sync::atomic::{AtomicU32, Ordering};

use nativeres_core::blend::{self, BLEND_ENABLED};
use nativeres_core::early_frame::{self, EarlyBoard, EarlyCursor, EarlyRun, FrameBases, Poll};
use nativeres_core::frame::{draw_flags, memo_place, memo_ring_entry, resolved_palette_hash, Draw, Frame, MAX_FRAME_PALETTES, MAX_INDICES, MAX_TEXTURES, MEMO_INDICES};
use nativeres_core::hidden_draws;
use nativeres_core::offscreen;

use super::{
    is_ge_framebuffer, now, FrameInfo, FrameLoop, Outcome, ReadPart, ALPHA_MASK, DRAWN_DRAW_COUNT, DRAW_ONLY_COUNT, GPU_DRAW, HIDE_DRAWS,
    LOOP_START_US, MEASURE_GPU, MID_FLUSH_MIN_DRAWS, MID_FLUSH_PARTS, SCENE_SPLIT, SMOOTH_TEXTURES, TRACE_TEXTURE, WIDE_TEXTURES,
};
use super::{kick_fragment, scene_kick, KICK_FIRST};
use crate::draw::{self, DrawIndices, EarlyFrameEnd, REDRAW_SKIP};
use crate::frames::wait_for_frame;
use crate::render_stats::stats;
use crate::targets::{self, Targets};
use crate::{frame_pool, gxm, options, palettes, textures};
use nativeres_core::texture_cache::Prefetched;

/// Debug `earlydraw`: 1 = frames are drawn while the capture records them
/// where they qualify (default); 0 = off.
pub static EARLY_DRAW: AtomicU32 = AtomicU32::new(1);

/// Debug `texprefetch`: 1 = while the display waits with no early scene
/// open, the new textures of the frame being recorded are decoded as the
/// capture's board makes their draws ready (`prefetch_step`, default); 0 =
/// off (decoded at the frame's lookups).
pub static TEXTURE_PREFETCH: AtomicU32 = AtomicU32::new(1);

/// Debug `listprefetch`: 1 = a frame the recorder makes alone (Final
/// Fantasy: no draw of it is ready before its end) has its new textures
/// decoded in the same waits by its list of textures
/// (`EarlyCursor::listed_textures`, default); 0 = all at its lookups.
/// Final Fantasy's battles bring 10-16 new textures in their first frame,
/// ~10 ms of work with ~7 ms idle before it: past the deadline, a frame lost.
pub static LIST_PREFETCH: AtomicU32 = AtomicU32::new(1);

/// Debug `texahead`: 1 = in the same waits, the textures the next frame would
/// re-check are re-checked (`textures::check_ahead`, default): in Need for
/// Speed's race ~1 ms less between a frame's publish and its picture; 0 = all at
/// the frame's lookups.
pub static CHECK_AHEAD: AtomicU32 = AtomicU32::new(1);
/// Not begun later than this before the wait's end (a 64 KiB texture takes
/// ~0.8 ms; the pass after the wait has this much slack).
const CHECK_AHEAD_BEFORE_US: u64 = 1_000;

/// Debug `earlyrecheck`: 1 = an early scene opens only if the frame's end
/// hasn't begun while its start waited for the GPU (`start_early`, default);
/// 0 = opened all the same (before 2026-12-18).
pub static EARLY_RECHECK: AtomicU32 = AtomicU32::new(1);

/// How long a wait with an early scene open is held past its refresh (once):
/// one PSP refresh. The pass it skips would only show the last frame again
/// (at 30 fps the frame being recorded is published just after it, MHF's
/// quest), and the late-render path sends the pass for the new frame at once.
const HELD_REFRESH_US: u64 = 16_683;
/// The fewest early draws ended as a first scene (fewer: the automatic
/// split in the rest).
const EARLY_SPLIT_MIN_DRAWS: u32 = 64;

/// The early scene's place in a split frame.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitState {
    /// One scene (no split surfaces, or `SCENE_SPLIT` off).
    Whole,
    /// The first scene of a split, still open.
    First,
    /// The first scene ended, the second open.
    Second,
}

/// How long the wait sleeps between looks for more ready draws.
const EARLY_POLL_US: u32 = 300;
/// Draws between looks at the clock while drawing early.
const CLOCK_EVERY: u32 = 16;
/// An early scene opens only in a wait that lasts this long past the
/// frame's expected publish (`publish_expected_before`).
const PUBLISH_SLACK_US: u32 = 1_000;
/// Publish periods longer than this (a paused or loading game) predict
/// nothing.
const MAX_PERIOD_US: u32 = 100_000;

/// Why an early scene was given up (render statistics `early_abandons`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Abandon {
    /// The wait ended (the next refresh) before the frame was published.
    Deadline,
    /// The pass didn't draw the frame (renderer off, paused, CPU picture).
    NotDrawn,
    /// Another frame was published than the one begun early.
    OtherFrame,
    /// The finished frame isn't one this way draws (off-screen runs,
    /// sampled targets, another framebuffer, other vertex bases).
    DoesNotFit,
    /// Its textures wait or were rewritten (the frame isn't shown now).
    Textures,
}

/// An early scene (`FrameLoop::early`).
pub struct EarlyScene {
    cursor: EarlyCursor,
    /// A run the cursor handed out and not drawn yet.
    pending: Option<EarlyRun>,
    /// The frame slot, the frame's number to be, its vertex bases.
    frame: *const Frame,
    frame_number: u32,
    bases: FrameBases,
    /// The framebuffer it draws into and our target of it.
    framebuffer: u32,
    target: usize,
    /// Draws drawn (the first `drawn` of the final frame).
    drawn: u32,
    /// Drawing stopped at a draw it can't draw early: the rest at the publish.
    stopped: bool,
    /// A draw read the target's alpha (`draw_draws`' `alpha_read`).
    alpha_read: bool,
    /// Its place in a split frame.
    split: SplitState,
    /// The display's time drawing early draws (their loop).
    draw_us: u64,
    /// Textures looked up (one bit per index).
    looked_up: [u32; MAX_TEXTURES / 32],
    /// Draws until the next mid-scene flush (`MID_FLUSH_PARTS`).
    part_left: u32,
    part_draws: u32,
}

/// The textures of the frame the capture records, looked up ahead
/// (`FrameLoop::prefetch`).
pub struct Prefetch {
    cursor: EarlyCursor,
    /// A run the cursor handed out whose draws aren't all looked at yet.
    pending: Option<EarlyRun>,
    /// Texture indices looked up (one bit per index).
    looked_up: [u32; MAX_TEXTURES / 32],
    /// Textures of the frame's list looked at (`EarlyCursor::listed_textures`).
    listed: u32,
    /// The frame's end began (or its data couldn't be read): nothing more.
    stopped: bool,
}

/// Display thread, in the LCD-sync hook's sleep toward the next refresh:
/// `wait_for_frame(timeout_us)`, drawing the frame being recorded meanwhile
/// as far as it is ready (`EARLY_DRAW`). 1 if a new frame was published.
/// A scene still open when the time is up is given up.
///
/// With no early scene open, the frame's new textures are decoded meanwhile
/// (`TEXTURE_PREFETCH`, `prefetch_step`).
pub fn wait_drawing_early(timeout_us: u32) -> i32 {
    let early_draw = EARLY_DRAW.load(Ordering::Relaxed) != 0;
    let prefetch = TEXTURE_PREFETCH.load(Ordering::Relaxed) != 0;
    if !(early_draw || prefetch) || !early_frame::ENABLED.load(Ordering::Relaxed) {
        return wait_for_frame(timeout_us);
    }
    // Safe: the display thread, as `render_frame`; the references end here.
    let (state, targets) = unsafe { (super::FRAME_LOOP.get(), targets::targets()) };
    let mut deadline = now() + timeout_us as u64;
    let mut held = false;
    // The scene opens for a frame expected to be published in this wait or
    // in the next (the wait is then held over its refresh, below). One
    // expected later is begun in a later wait: a scene given up costs its
    // draws and a render count (the next start's fence then waits for a
    // frame still on the GPU).
    let period = crate::frames::PUBLISH_PERIOD_US.load(Ordering::Relaxed) as u64;
    let may_start = publish_expected_before(deadline) || publish_expected_before(deadline + period / 2);
    loop {
        if wait_for_frame(0) == 1 {
            return 1;
        }
        if early_draw {
            state.early_step(targets, deadline, may_start);
        }
        if prefetch && state.early.is_none() {
            state.prefetch_step(targets, deadline);
        }
        if state.early.is_none() && CHECK_AHEAD.load(Ordering::Relaxed) != 0 && options::renderer_enabled() != 0 && GPU_DRAW.load(Ordering::Relaxed) != 0 {
            let start = now();
            while now() + CHECK_AHEAD_BEFORE_US < deadline && !crate::frames::has_new_frame() && textures::check_ahead() {}
            stats().check_ahead_us += now() - start;
        }
        let time = now();
        if time >= deadline {
            // An early scene with draws in it stays open over this refresh
            // (once, `HELD_REFRESH_US`).
            if !held && state.early.as_ref().is_some_and(|early| early.drawn > 0) {
                held = true;
                deadline += HELD_REFRESH_US;
                stats().early_held += 1;
                continue;
            }
            state.abandon_early(targets, Abandon::Deadline);
            return 0;
        }
        if wait_for_frame(((deadline - time) as u32).min(EARLY_POLL_US)) == 1 {
            return 1;
        }
    }
}

/// `prefetch_step` for a frame without ready draws: decodes the new ones of
/// its first `count` textures, until `deadline` or a publish.
#[inline(never)]
fn prefetch_listed(board: &EarlyBoard, prefetch: &mut Prefetch, count: u32, info: &FrameInfo, deadline: u64) {
    let (frame, _, _) = board.frame();
    if frame.is_null() || info.wide {
        return;
    }
    // Safe: the slot the board named for the cursor's frame (it listed
    // textures); only those are read, and the palette words as they are
    // (`TextureCache::prefetch_listed`).
    let frame = unsafe { &*frame };
    let count = (count as usize).min(MAX_TEXTURES);
    let mut decoded = false;
    while (prefetch.listed as usize) < count {
        let t = prefetch.listed as usize;
        // A decode, or every `CLOCK_EVERY` textures: the publish (or the
        // refresh) isn't kept waiting.
        if (decoded || t % CLOCK_EVERY as usize == 0) && (now() >= deadline || crate::frames::has_new_frame()) {
            return;
        }
        let (texture, levels) = (frame.textures[t], *frame.texture_levels(t));
        // Read before the frame's end began (it resolves descriptors in
        // place, and the slot is another frame's later).
        if !prefetch.cursor.still_open(board) {
            prefetch.stopped = true;
            return;
        }
        prefetch.listed += 1;
        prefetch.looked_up[t / 32] |= 1 << (t % 32);
        let result = textures::prefetch_listed(&frame.palette_words, &frame.textures[..count], &texture, &levels, info);
        decoded = result == Prefetched::Decoded;
        let stats = stats();
        match result {
            Prefetched::Decoded => {
                stats.prefetch_decodes += 1;
                stats.prefetch_listed += 1;
            }
            Prefetched::Cached => stats.prefetch_cached += 1,
            Prefetched::Skipped | Prefetched::Failed => stats.prefetch_skipped += 1,
        }
    }
}

/// `start_early` said no, for reason `k` (renderstats `early_refused`, in
/// the order of its checks).
fn refuse(k: usize) -> bool {
    stats().early_refused[k.min(7)] += 1;
    false
}

/// The indices of direct draw `draw` (the capture's own list): in the
/// capture's index list, or for a draw with `MEMO_INDICES` the index memo's
/// corners, read in place with the ring entry the frame's end gives it
/// (`memo_ring_entry`; marked as one strip for a `MEMO_STRIP` draw). The memo's corners are only appended, written before
/// the checkpoint that published the draw, and kept while a frame that took
/// them in place may still be drawn (core `index_memo`). None if they lie
/// outside.
fn direct_indices<'a>(board: &'a EarlyBoard, draw: &Draw, bases: &FrameBases) -> Option<DrawIndices<'a>> {
    let count = draw.index_count as usize;
    if draw.first_index & MEMO_INDICES != 0 {
        let at = memo_place(draw.first_index) as usize;
        if bases.memo_indices.is_null() || at.checked_add(count)? > bases.memo_indices_len as usize {
            return None;
        }
        // Safe: inside the memo's corners (checked above).
        let stored = unsafe { core::slice::from_raw_parts(bases.memo_indices.add(at), count) };
        return Some(DrawIndices::with_ring_entry(stored, memo_ring_entry(draw)));
    }
    let at = draw.first_index as usize;
    // Safe: inside the capture's index list (MAX_INDICES long).
    (at.checked_add(count)? <= MAX_INDICES).then(|| DrawIndices::new(unsafe { core::slice::from_raw_parts(board.direct_indices().add(at), count) }))
}

/// The next frame is expected to be published (the last publish plus the
/// last publish period) at least `PUBLISH_SLACK_US` before `deadline`.
fn publish_expected_before(deadline: u64) -> bool {
    let period = crate::frames::PUBLISH_PERIOD_US.load(Ordering::Relaxed);
    let last = crate::frames::LAST_PUBLISHED_US.load(Ordering::Relaxed);
    if period == 0 || period > MAX_PERIOD_US {
        return false;
    }
    // (Low 32 bits of the clock, as `LAST_PUBLISHED_US`.)
    let left = (deadline as u32).wrapping_sub(last.wrapping_add(period).wrapping_add(PUBLISH_SLACK_US));
    (left as i32) >= 0
}

impl FrameLoop {
    /// Opens the early scene if `may_start` and the frame being recorded
    /// qualifies, then draws its ready draws until `deadline`.
    fn early_step(&mut self, targets: &mut Targets, deadline: u64, may_start: bool) {
        let Some(board) = crate::capture::early_board() else {
            return;
        };
        if self.early.is_none() && !(may_start && self.start_early(targets, board)) {
            return;
        }
        let Some(mut early) = self.early.take() else {
            return;
        };
        let step_start = now();
        // Safe: the slot the board named (`start_early`); see `start_early`
        // for what of it is read.
        let frame = unsafe { &*early.frame };
        // (The helper would read that frame's end from where we put it.)
        crate::draw_ahead::let_go();
        draw::set_early_frame_end(Some(EarlyFrameEnd { bases: early.bases, shown_framebuffer: early.framebuffer }));
        let mut since_clock = 0;
        while !early.stopped {
            let run = match early.pending.take() {
                Some(run) => run,
                None => match early.cursor.poll(board) {
                    Poll::Run(run) => run,
                    // The next draw isn't ready yet: look again later.
                    Poll::Wait(_) => break,
                    // The frame ended (its publish comes next) or the board
                    // moved on: the rest at the publish, if it is ours.
                    Poll::Gone => {
                        early.stopped = true;
                        break;
                    }
                },
            };
            let (first, end) = match run {
                EarlyRun::Direct(ref range) | EarlyRun::Recorded(ref range) => (range.start, range.end),
            };
            for k in first..end {
                // The board's lists: a direct draw in the capture's own
                // list, a recorded one in the frame (its list grows only,
                // until the frame's end moves its draws: a copy, checked
                // below).
                let (draw, stored) = match run {
                    // Safe: below the checkpoint's direct draw count.
                    EarlyRun::Direct(_) => {
                        let draw = unsafe { *board.direct_draws().add(k as usize) };
                        (draw, direct_indices(board, &draw, &early.bases))
                    }
                    EarlyRun::Recorded(_) => {
                        let Some(&draw) = frame.draws.get(k as usize) else {
                            early.stopped = true;
                            break;
                        };
                        let at = draw.first_index as usize;
                        (draw, at.checked_add(draw.index_count as usize).and_then(|end| frame.indices.get(at..end)).map(DrawIndices::new))
                    }
                };
                // Its copy is this frame's only if the frame's end (which
                // moves the recorder's draws, `finish_frame`) hadn't begun:
                // else the rest at the publish.
                if !early.cursor.still_open(board) {
                    early.stopped = true;
                    break;
                }
                let Some(stored) = stored else {
                    early.stopped = true;
                    break;
                };
                if !self.draw_early(frame, &draw, stored, &mut early) {
                    early.stopped = true;
                    break;
                }
                early.drawn += 1;
                stats().early_draws += 1;
                since_clock += 1;
                if since_clock == CLOCK_EVERY && k + 1 < end {
                    since_clock = 0;
                    self.split_early_if_idle(targets, &mut early);
                    if now() >= deadline || crate::frames::has_new_frame() {
                        early.pending = Some(match run {
                            EarlyRun::Direct(_) => EarlyRun::Direct(k + 1..end),
                            EarlyRun::Recorded(_) => EarlyRun::Recorded(k + 1..end),
                        });
                        break;
                    }
                }
            }
            if early.pending.is_some() {
                break;
            }
        }
        self.split_early_if_idle(targets, &mut early);
        draw::set_early_frame_end(None);
        if early.stopped && early.split == SplitState::First && early.drawn >= EARLY_SPLIT_MIN_DRAWS {
            self.end_early_first_scene(targets, &mut early);
        }
        early.draw_us += now() - step_start;
        self.early = Some(early);
    }

    /// Decodes the new textures of the frame being recorded whose draws the
    /// board says are ready (core `TextureCache::prefetch`), until
    /// `deadline` or a publish: its lookups then find them in the cache. The
    /// display has nothing else to do in the wait, and the frame's own
    /// lookups would decode the same textures on this thread, so the frame
    /// starts sooner (KB's train: its first frame's ~32 new textures
    /// passed the texture deadline twice while the capture walked the frame
    /// for 37 ms). Read as `texture_early` reads them: the descriptors
    /// (palette hashes resolved) of draws whose copies are done, trusted
    /// only while the frame's end hasn't begun.
    fn prefetch_step(&mut self, targets: &Targets, deadline: u64) {
        let Some(board) = crate::capture::early_board() else {
            return;
        };
        // A frame waiting to be drawn looks its textures up itself.
        if self.frame_pending || options::renderer_enabled() == 0 || GPU_DRAW.load(Ordering::Relaxed) == 0 || !textures::ready() {
            return;
        }
        // A cursor for the frame the board holds now.
        if !self.prefetch.as_ref().is_some_and(|prefetch| prefetch.cursor.current(board)) {
            self.prefetch = EarlyCursor::start(board).map(|cursor| Prefetch { cursor, pending: None, looked_up: [0; MAX_TEXTURES / 32], listed: 0, stopped: false });
        }
        let Some(mut prefetch) = self.prefetch.take() else {
            return;
        };
        if prefetch.stopped {
            self.prefetch = Some(prefetch);
            return;
        }
        let start = now();
        // The coming frame's, as `draw_frame` will give them; made once a
        // run of ready draws comes (most looks find none).
        let mut info: Option<FrameInfo> = None;
        let mut since_clock = 0;
        let listed = if LIST_PREFETCH.load(Ordering::Relaxed) != 0 { prefetch.cursor.listed_textures(board) } else { 0 };
        if listed > prefetch.listed {
            let info = info.get_or_insert_with(|| self.prefetch_info(targets, start));
            prefetch_listed(board, &mut prefetch, listed, info, deadline);
        }
        'runs: loop {
            let run = match prefetch.pending.take() {
                Some(run) => run,
                None => match prefetch.cursor.poll(board) {
                    Poll::Run(run) => run,
                    Poll::Wait(_) => break,
                    Poll::Gone => {
                        prefetch.stopped = true;
                        break;
                    }
                },
            };
            let (frame, _, _) = board.frame();
            if frame.is_null() {
                prefetch.stopped = true;
                break;
            }
            let info = info.get_or_insert_with(|| self.prefetch_info(targets, start));
            // The cache prefetches nothing in the wide mode (God of War's
            // PSP-depth set).
            if info.wide {
                prefetch.stopped = true;
                break;
            }
            // Safe: the slot the board named for the cursor's frame (it gave
            // a run of it); only what its checkpoint made final is read, as
            // in `start_early`.
            let frame = unsafe { &*frame };
            let (first, end) = match run {
                EarlyRun::Direct(ref range) | EarlyRun::Recorded(ref range) => (range.start, range.end),
            };
            for k in first..end {
                // A decode, or every `CLOCK_EVERY` draws: the publish (or the
                // refresh) isn't kept waiting.
                since_clock += 1;
                if since_clock >= CLOCK_EVERY && k > first {
                    since_clock = 0;
                    if now() >= deadline || crate::frames::has_new_frame() {
                        prefetch.pending = Some(match run {
                            EarlyRun::Direct(_) => EarlyRun::Direct(k..end),
                            EarlyRun::Recorded(_) => EarlyRun::Recorded(k..end),
                        });
                        break 'runs;
                    }
                }
                let draw = match run {
                    // Safe: below the checkpoint's direct draw count.
                    EarlyRun::Direct(_) => unsafe { *board.direct_draws().add(k as usize) },
                    EarlyRun::Recorded(_) => match frame.draws.get(k as usize) {
                        Some(&draw) => draw,
                        None => {
                            prefetch.stopped = true;
                            break 'runs;
                        }
                    },
                };
                let t = draw.texture as usize;
                if draw.flags & draw_flags::TEXTURED == 0 || t >= MAX_TEXTURES || prefetch.looked_up[t / 32] & (1 << (t % 32)) != 0 {
                    continue;
                }
                let textures = frame.textures();
                let Some(descriptor) = textures.get(t) else {
                    continue;
                };
                let palette_count = (frame.palette_count as usize).min(MAX_FRAME_PALETTES);
                let resolved = resolved_palette_hash(descriptor, &frame.palette_hashes[..palette_count]);
                // The draw and descriptor read before the frame's end began
                // (it moves draws and resolves descriptors in place).
                if !prefetch.cursor.still_open(board) {
                    prefetch.stopped = true;
                    break 'runs;
                }
                prefetch.looked_up[t / 32] |= 1 << (t % 32);
                let words = palettes::frame_palette_words(frame);
                let result = textures::prefetch(words, textures, &resolved, frame.texture_levels(t), frame.texture_sample(t), info);
                let stats = stats();
                match result {
                    Prefetched::Decoded => stats.prefetch_decodes += 1,
                    Prefetched::Cached => stats.prefetch_cached += 1,
                    Prefetched::Skipped | Prefetched::Failed => stats.prefetch_skipped += 1,
                }
                if result == Prefetched::Decoded && (now() >= deadline || crate::frames::has_new_frame()) {
                    if k + 1 < end {
                        prefetch.pending = Some(match run {
                            EarlyRun::Direct(_) => EarlyRun::Direct(k + 1..end),
                            EarlyRun::Recorded(_) => EarlyRun::Recorded(k + 1..end),
                        });
                    }
                    break 'runs;
                }
            }
        }
        stats().prefetch_us += now() - start;
        self.prefetch = Some(prefetch);
    }

    /// `prefetch_step`'s frame information for the coming frame.
    fn prefetch_info(&self, targets: &Targets, start: u64) -> FrameInfo {
        let mut info = FrameInfo {
            render_count: self.render_count.wrapping_add(1),
            smooth: SMOOTH_TEXTURES.load(Ordering::Relaxed) != 0,
            wide: WIDE_TEXTURES.load(Ordering::Relaxed) != 0 && crate::shaders::psp_depth() && crate::shaders::has_wide_twins(),
            trace_address: TRACE_TEXTURE.load(Ordering::Relaxed),
            loop_start_us: start as u32,
            render_targets: [0; super::MAX_RENDER_TARGETS],
        };
        // Every target is one (a texture there is left to the frame).
        let all_targets = targets.targets.iter().chain(targets.offscreen.iter()).filter(|t| t.exists() && t.psp_address != 0);
        for (slot, t) in info.render_targets.iter_mut().zip(all_targets) {
            *slot = t.psp_address;
        }
        info
    }

    /// The first scene ends at the first look (every `CLOCK_EVERY` draws,
    /// and when the ready draws run out) at which the GPU has finished every
    /// earlier frame and at least a quarter of the last frame's draws are
    /// drawn: its fragments start while the walk still runs (the main loop's
    /// split rule, `split_window`).
    fn split_early_if_idle(&mut self, targets: &mut Targets, early: &mut EarlyScene) {
        if early.split == SplitState::First
            && early.drawn >= EARLY_SPLIT_MIN_DRAWS.max(DRAWN_DRAW_COUNT.load(Ordering::Relaxed) / 4)
            && frame_pool::gpu_idle()
        {
            self.end_early_first_scene(targets, early);
        }
    }

    /// The early scene ends here as a split's first scene (its fragments go
    /// to the GPU now) and the second opens for the rest, as `draw_draws`
    /// splits a frame: at GPU idle, or where early drawing stopped before
    /// the publish.
    fn end_early_first_scene(&mut self, targets: &mut Targets, early: &mut EarlyScene) {
        draw::end_draws();
        // Safe: the display thread's context, inside the early (first)
        // scene; the frame pool's segment closes with the second.
        let kick = scene_kick(KICK_FIRST, 0);
        let result = unsafe { gxm::sceGxmEndScene(gxm::context(), kick, kick_fragment(kick)) };
        if result < 0 {
            crate::render_log::line(format_args!("sceGxmEndScene (early first scene) failed: {:08x}
", result));
        }
        targets.begin_split_scene(early.target, true, None);
        early.split = SplitState::Second;
        let stats = stats();
        stats.split_scenes += 1;
        stats.early_splits += 1;
    }

    /// Opens an early scene for the frame the board shows, if it qualifies
    /// (module documentation). True if opened.
    fn start_early(&mut self, targets: &mut Targets, board: &EarlyBoard) -> bool {
        let wide = WIDE_TEXTURES.load(Ordering::Relaxed) != 0 && crate::shaders::psp_depth() && crate::shaders::has_wide_twins();
        if !self.last_simple
            || self.frame_pending
            || wide
            || options::renderer_enabled() == 0
            || GPU_DRAW.load(Ordering::Relaxed) == 0
            || DRAW_ONLY_COUNT.load(Ordering::Relaxed) != 0
            || REDRAW_SKIP.load(Ordering::Relaxed) != 0
            || MEASURE_GPU.load(Ordering::Relaxed) == 2
            || targets::linear_indices().is_null()
            || !textures::ready()
        {
            return refuse(0);
        }
        let Some(mut cursor) = EarlyCursor::start(board) else {
            return refuse(1);
        };
        draw::begin_frame_ties();
        // Its draw 0 must be ready: a recorded draw painting the whole
        // screen (the clear).
        let Poll::Run(run) = cursor.poll(board) else {
            return refuse(2);
        };
        let (frame, frame_number, bases) = board.frame();
        let EarlyRun::Recorded(ref range) = run else {
            return refuse(3);
        };
        if frame.is_null() || range.start != 0 || !cursor.current(board) {
            return refuse(4);
        }
        // Safe: the slot the capture records into (named on the board
        // before the checkpoint the cursor read). Only what the board says
        // is final is read from it: its draws, their indices, vertices and
        // tables, the textures and palettes they use (written before their
        // checkpoint). The counts it grows may be read while they change.
        let frame_ref = unsafe { &*frame };
        let Some(first) = frame_ref.draws.first() else {
            return refuse(5);
        };
        let at = first.first_vertex as usize;
        let paints_all = at
            .checked_add(first.vertex_count as usize)
            .and_then(|end| frame_ref.vertices.get(at..end))
            .is_some_and(|vertices| hidden_draws::maybe_occluder(first, vertices));
        let framebuffer = first.framebuffer;
        let shown = targets.shown.map_or(0, |shown| targets.targets[shown].psp_address);
        if !paints_all || !is_ge_framebuffer(framebuffer) || framebuffer == shown {
            return refuse(6);
        }
        let render_count = self.render_count.wrapping_add(1);
        let Some(target) = targets.target_for(framebuffer, render_count) else {
            return refuse(7);
        };
        // As `render_frame` and `draw_frame` begin a frame.
        frame_pool::fence_frame(render_count);
        // The fence waits for the GPU's frame before last: in a GPU-bound
        // scene for a long time (MHF's dragon landing in its dust cloud,
        // 18-26 ms), in which the capture may end the frame. A scene opened
        // then draws nothing (its first draw finds the board closed) and is
        // given up at the deadline with its render count used: the frame's
        // own render then waits for one GPU frame more, and the display fell
        // a frame behind (the dust's three early scenes given up empty were
        // its three PSP frames never shown, 2026-12-18). Not opened then:
        // the frame's render finds the fence met.
        if EARLY_RECHECK.load(Ordering::Relaxed) != 0 && !cursor.still_open(board) {
            stats().early_closed += 1;
            return false;
        }
        self.render_count = render_count;
        let start = now();
        LOOP_START_US.store(start as u32, Ordering::Relaxed);
        self.display_use.drawing(render_count, frame_number);
        crate::draw::opaque_memo_render_started();
        // Every target is a target: a texture there stops early drawing.
        let mut info = FrameInfo {
            render_count,
            smooth: SMOOTH_TEXTURES.load(Ordering::Relaxed) != 0,
            wide: false,
            trace_address: TRACE_TEXTURE.load(Ordering::Relaxed),
            loop_start_us: start as u32,
            render_targets: [0; super::MAX_RENDER_TARGETS],
        };
        let all_targets = targets.targets.iter().chain(targets.offscreen.iter()).filter(|t| t.exists() && t.psp_address != 0);
        for (slot, t) in info.render_targets.iter_mut().zip(all_targets) {
            *slot = t.psp_address;
        }
        if !textures::begin_early(frame_number, &info) {
            return false; // (can't happen: `ready` above)
        }
        self.wide_frame = false;
        self.screen_from_target = false;
        self.stencil_tiles = None;
        let alpha_mask = ALPHA_MASK.load(Ordering::Relaxed);
        let keep_target_alpha = alpha_mask == 2 || (alpha_mask == 1 && blend::keep_target_alpha(self.target_alpha_read, render_count));
        draw::set_keep_target_alpha(keep_target_alpha, keep_target_alpha);
        self.contents.iter_mut().for_each(nativeres_core::black_texels::TargetContents::forget);
        self.scene_offscreen = None;
        targets.targets[target].last_used = render_count;
        // A first scene of a split (the surfaces made on the first
        // `can_split`), else the frame's only scene.
        let split = if SCENE_SPLIT.load(Ordering::Relaxed) != 0 && Targets::can_split() {
            targets.targets[target].ensure_scenes(2, render_count);
            // Early: the frame's start depth isn't known yet (the frame's
            // end gives it; `early_frame_fits` takes only frames without).
            targets.begin_split_scene(target, false, None);
            SplitState::First
        } else {
            targets.begin_scene(target, None);
            SplitState::Whole
        };
        let parts = MID_FLUSH_PARTS.load(Ordering::Relaxed);
        // The parts' size from the last frame's draws (this one's count
        // isn't known yet).
        let part_draws = if parts > 1 { DRAWN_DRAW_COUNT.load(Ordering::Relaxed).div_ceil(parts).max(MID_FLUSH_MIN_DRAWS) } else { u32::MAX };
        stats().begin_us += now() - start;
        self.early = Some(EarlyScene {
            cursor,
            pending: Some(run),
            frame,
            frame_number,
            bases,
            framebuffer,
            target,
            drawn: 0,
            stopped: false,
            alpha_read: false,
            split,
            draw_us: 0,
            looked_up: [0; MAX_TEXTURES / 32],
            part_left: part_draws,
            part_draws,
        });
        true
    }

    /// One early draw, as `draw_draws` draws it (without hiding). False if
    /// it can't be drawn early (another framebuffer, a dithered draw, its
    /// texture not ready or a target's): nothing drawn then.
    fn draw_early(&mut self, frame: &Frame, draw: &Draw, indices: DrawIndices, early: &mut EarlyScene) -> bool {
        if draw.framebuffer != early.framebuffer {
            return false;
        }
        // (A full table's last dither matrix changes until the frame's end.)
        if draw.flags & draw_flags::DITHER != 0 {
            return false;
        }
        let textured = draw.flags & draw_flags::TEXTURED != 0;
        let t = draw.texture as usize;
        if textured && !self.texture_early(frame, t, early) {
            return false;
        }
        if early.part_left == 0 {
            early.part_left = early.part_draws;
            // Safe: the display thread's context, inside the scene (as `draw_draws`).
            let result = unsafe { gxm::sceGxmMidSceneFlush(gxm::context(), gxm::MIDSCENE_PRESERVE_DEFAULT_UNIFORM_BUFFERS, core::ptr::null_mut(), null()) };
            if result >= 0 {
                stats().mid_flushes += 1;
            }
        }
        early.part_left -= 1;
        if (draw.blend & BLEND_ENABLED != 0 && blend::reads_destination_alpha(draw.blend))
            || frame.stencil_state_of(draw).is_some_and(|state| state.asks_for_exact_blends())
        {
            early.alpha_read = true;
        }
        // Kept from the first stencil test on: the clears and marks before
        // it write the alpha alone, whether it is kept or not.
        if frame.tests_stencil_in(draw) && ALPHA_MASK.load(Ordering::Relaxed) != 0 {
            draw::keep_target_alpha_from_here();
        }
        draw::draw_state(frame.vertices(), draw, indices);
        draw::draw_plane(frame, draw, indices);
        if HIDE_DRAWS.load(Ordering::Relaxed) == 1 && hidden_draws::colourless_depth_only(draw) {
            stats().depth_only_draws += 1;
            draw::draw_depth_only(frame, draw, indices);
        } else if textured {
            // Safe: a texture from the cache, alive this frame.
            if let Some(texture) = unsafe { self.textures[t].as_ref() } {
                draw::draw_textured(frame, draw, indices, texture, self.palettes[t], self.uv_scales[t], self.opaque_rows[t], self.lowest_alpha[t], self.cutout[t], false, None);
            }
        } else if draw.flags & draw_flags::RAW_VERTICES != 0 {
            draw::draw_raw_colored(frame, draw, indices);
        } else {
            draw::draw_colored(frame, draw, indices, None);
        }
        true
    }

    /// Texture `t` of the early frame looked up (once): true if it is ready
    /// (from the cache: a target's stops early drawing).
    fn texture_early(&mut self, frame: &Frame, t: usize, early: &mut EarlyScene) -> bool {
        if t >= MAX_TEXTURES {
            return false;
        }
        if early.looked_up[t / 32] & (1 << (t % 32)) != 0 {
            return !self.textures[t].is_null();
        }
        let textures = frame.textures();
        let Some(descriptor) = textures.get(t) else {
            return false;
        };
        let palette_count = (frame.palette_count as usize).min(MAX_FRAME_PALETTES);
        let resolved = resolved_palette_hash(descriptor, &frame.palette_hashes[..palette_count]);
        // The frame's end resolves the descriptors in place (index -> hash):
        // read before it began, or not at all (a hash read as an index gave
        // hash 0, and the palette table kept under it served another
        // palette's textures: the MHF cliff's colours).
        if !crate::capture::early_board().is_some_and(|board| early.cursor.still_open(board)) {
            return false;
        }
        let words = palettes::frame_palette_words(frame);
        let lookup = textures::texture_early(words, textures, &resolved, frame.texture_levels(t), (frame.texture_sample(t), frame.texture_top_sample(t)), frame.texture_copy(descriptor), t);
        early.looked_up[t / 32] |= 1 << (t % 32);
        self.textures[t] = textures::object_of(&lookup);
        self.waiting[t] = 0;
        self.uv_scales[t] = [1.0, 1.0];
        self.from_targets[t] = false;
        self.screen_views[t] = null();
        self.screen_keys[t] = None;
        self.screen_read[t] = false;
        self.screen_lit[t] = None;
        self.read_parts[t] = ReadPart::NONE;
        if self.textures[t].is_null() {
            return false;
        }
        self.find_palette(words, &resolved, t, self.render_count);
        true
    }

    /// Ends the open early scene, if any, with what was drawn: its target
    /// then holds no frame (the frame is drawn in full if it comes).
    pub(super) fn abandon_early(&mut self, targets: &mut Targets, why: Abandon) {
        let Some(early) = self.early.take() else {
            return;
        };
        draw::set_early_frame_end(None);
        draw::end_draws();
        // Safe: the display thread's context, inside the early scene.
        let result = unsafe { gxm::sceGxmEndScene(gxm::context(), null(), frame_pool::close_segment(self.render_count)) };
        super::finish_scene_if_wanted();
        if result < 0 {
            frame_pool::scene_failed();
        }
        targets.targets[early.target].frame_number = 0;
        stats().early_abandons += 1;
        crate::render_log::line(format_args!("early frame {}: given up ({:?}) after {} draws\n", early.frame_number, why, early.drawn));
    }

    /// `draw_frame` for a frame begun early: the rest of its draws into the
    /// open scene. None if no early scene was open for it (one open for
    /// another frame, or for this one when it doesn't fit, is given up: the
    /// caller draws it in full).
    pub(super) fn finish_early(&mut self, targets: &mut Targets, frame: &Frame) -> Option<Outcome> {
        let early = self.early.as_ref()?;
        let ours = core::ptr::eq(early.frame, frame) && early.frame_number == frame.frame_number;
        if !ours {
            self.abandon_early(targets, Abandon::OtherFrame);
            return None;
        }
        if !self.early_frame_fits(targets, frame) {
            self.abandon_early(targets, Abandon::DoesNotFit);
            return None;
        }
        let early = self.early.take()?;
        let render_count = self.render_count;
        let start = now();
        DRAWN_DRAW_COUNT.store(frame.draw_count, Ordering::Relaxed);
        super::ext::frame_draw_started(frame);
        crate::capture::note_drawn_hash(frame);
        crate::capture::note_parts_before_draw(frame);
        // (Bookkeeping only: `early_frame_fits` ruled out sampled targets.)
        self.prepare_sampled_targets(targets, frame);
        targets.publish_addresses();
        let lookup_start = now();
        let info = FrameInfo {
            render_count,
            smooth: SMOOTH_TEXTURES.load(Ordering::Relaxed) != 0,
            wide: false,
            trace_address: TRACE_TEXTURE.load(Ordering::Relaxed),
            // The rest's texture work counts from the publish
            // (`TextureCache::resume_lookups`): the early scene began a wait ago.
            loop_start_us: start as u32,
            render_targets: [0; super::MAX_RENDER_TARGETS],
        };
        textures::for_frame(frame, &info, &mut self.textures, &mut self.waiting, true);
        let palette_start = now();
        {
            let parts = textures::frame_times();
            let stats = stats();
            stats.lookup_us += palette_start - lookup_start;
            stats.begin_tex_us += parts.trim_us;
            stats.hash_tex_us += parts.hash_us;
        }
        self.use_targets_as_textures(targets, frame, render_count);
        self.find_palettes(frame, render_count);
        crate::capture::note_inputs_before_draw(frame.frame_number, self.input_hash(frame));
        let textures_us = now() - start;
        {
            let stats = stats();
            stats.palette_us += now() - palette_start;
            stats.textures_us += textures_us;
        }
        let target_textures = self.from_targets[..frame.textures().len()].contains(&true);
        let other_target = targets.target_for(frame.shown_framebuffer, render_count) != Some(early.target);
        if target_textures || other_target {
            self.early = Some(early);
            self.abandon_early(targets, Abandon::DoesNotFit);
            return Some(self.draw_frame_full(targets, frame));
        }
        if self.waits_for_textures(frame, render_count, textures_us) {
            self.early = Some(early);
            self.abandon_early(targets, Abandon::Textures);
            stats().fallback_frames += 1;
            return Some(Outcome::NotYet);
        }
        self.find_hidden(frame);
        self.sky = Default::default(); // (its first draws are drawn already)
        let moved_on = textures::moved_on(frame);
        if moved_on != 0 && self.moved_on_held < super::MAX_MOVED_ON_HELD {
            self.moved_on_held += 1;
            stats().moved_on_frames += 1;
            self.early = Some(early);
            self.abandon_early(targets, Abandon::Textures);
            return Some(Outcome::LeftOut);
        }
        self.moved_on_held = 0;
        let target = early.target;
        targets.targets[target].last_used = render_count;
        super::ext::frame_drawn(frame);
        self.find_screen_lit(targets, frame);
        // A first scene still open: the automatic split in the rest (the
        // window as for the whole frame, from the first draw not drawn).
        let window = match early.split {
            SplitState::First => self.split_window(frame, target).and_then(|mut window| {
                window.first = window.first.max(early.drawn as usize);
                (window.first <= window.last).then_some(window)
            }),
            _ => None,
        };
        let loop_start = now();
        let was_split = self.draw_draws(frame, early.drawn as usize..frame.draws().len(), frame.shown_framebuffer, Some(targets), window);
        if window.is_some() && !was_split {
            stats().split_missed += 1;
        }
        if early.alpha_read {
            self.target_alpha_read = render_count;
        }
        let end_result = self.end_frame_scene(loop_start);
        // The whole frame's loop, for the next split's estimate (`split_window`).
        self.last_loop_us += early.draw_us;
        self.last_simple = true;
        stats().early_frames += 1;
        Some(self.frame_drawn(targets, frame, target, end_result, start, textures_us))
    }

    /// The finished `frame` (begun early) is one the early way draws: into
    /// the framebuffer it began with, nothing sampled from other targets,
    /// no off-screen runs, the vertex bases it began with, our targets not
    /// outdated (`prepare_sampled_targets` would clear them).
    fn early_frame_fits(&self, targets: &Targets, frame: &Frame) -> bool {
        let Some(early) = self.early.as_ref() else {
            return false;
        };
        let idle_us = now().wrapping_sub(self.last_drawn_us);
        let other = if frame.shown_framebuffer != self.shown_history[0] { self.shown_history[0] } else { self.shown_history[1] };
        frame.shown_framebuffer == early.framebuffer
            && frame.start_depth.is_nan()
            && FrameBases::of(frame) == early.bases
            && !nativeres_core::frame::targets_outdated(self.last_drawn_frame, frame.frame_number, idle_us)
            && (other == 0 || !frame.samples_framebuffer(other))
            && !offscreen::sampled(frame.draws(), frame.textures(), frame.shown_framebuffer).iter().any(|&sampled| sampled != 0)
            && !offscreen::screen_read_only_by_other_runs(frame.draws(), frame.textures(), frame.shown_framebuffer)
            && !offscreen::runs(frame.draws()).any(|(framebuffer, _)| framebuffer != frame.shown_framebuffer)
            && targets.find(frame.shown_framebuffer) == Some(early.target)
    }
}
