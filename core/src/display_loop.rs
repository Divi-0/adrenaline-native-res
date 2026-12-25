//! When Adrenaline's display loop (Adrenaline/user/menu.c) copies Sony's
//! picture of the PSP screen, and a timing model of what that copy shows.
//!
//! For frames the GE didn't draw (MTX's intro movie, loading screens) the
//! screen shows Sony's picture (`SCE_PSPEMU_FRAMEBUFFER`), which the loop
//! copies with one DMA and draws. Sony rewrites that picture top to bottom
//! across the whole PSP frame, starting at the LCD sync: measured during
//! MTX's intro movie (2026-11-10), rows 0-31 changed
//! 0-3 ms after the sync, rows 240-271 14-17 ms after it. A copy at time `t`
//! after the sync therefore holds the new picture above the row being
//! written at `t` and the old one below it: a seam at that row.
//!
//! Copied after `NativeResRenderFrame` (which may wait up to 5 ms for a
//! frame of ours, `FRAME_WAIT_US`, and is preempted by the capture threads),
//! the copy came 1-7 ms after the sync in more than half the loops
//! (during the movie: 179 of 359 loops 5-7 ms after it): a seam ~90 rows down, the picture split
//! horizontally in its top section. Copied right after the sync (as the stock loop does), it came
//! within 1 ms (360 of 360 copies): a seam in the top 17 rows at most.

/// One PSP frame (59.94 Hz), the period of Sony's top-to-bottom rewrite.
pub const PSP_FRAME_US: u32 = 16_683;

/// Rows of the PSP screen.
pub const PSP_ROWS: u32 = 272;

/// How long after the LCD sync the loop's early copy has started
/// (measured: all copies in the 0-1 ms bucket).
pub const EARLY_COPY_US: u32 = 1_000;

/// A seam above this row is hidden at the screen's top edge (the first
/// ~6 %: the game's own picture has it there too, and the webcam tear count
/// of the early copy matched Sony's own presentation).
pub const HIDDEN_SEAM_ROWS: u32 = 17;

/// Where the loop copies Sony's picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyPoint {
    /// Right after the LCD sync, before `NativeResRenderFrame`.
    AfterSync,
    /// Only once `NativeResRenderFrame` said the loop shows Sony's picture
    /// (needed then; when our frame is shown, no copy at all).
    AfterRender,
}

/// Where to copy: right after the sync while the screen shows Sony's
/// picture (it was shown in the loop before: CPU-drawn pictures come in
/// runs) or may show it next (the last pass held our last picture while
/// the frame's textures were not ready: past `MAX_HELD_FRAMES` the loop
/// falls back to Sony's picture), otherwise only if `NativeResRenderFrame`
/// falls back to it.
pub fn sony_copy_point(showed_sony_picture_last: bool, held_for_textures_last: bool) -> CopyPoint {
    if showed_sony_picture_last || held_for_textures_last {
        CopyPoint::AfterSync
    } else {
        CopyPoint::AfterRender
    }
}

/// Whether a pass whose frame waits for its textures shows our last picture
/// again (`age`: PSP frames between that picture and the frame), rather
/// than Sony's picture of the frame. Up to `max_age` frames old ours is
/// shown; older, Sony's, but only if this pass copied it right after the
/// sync (`sony_copy_point`): copied now, after our render step, it can show
/// a seam far down the screen. Then ours is held once more, and the next
/// pass (after a held one) copies early.
pub fn holds_last_picture(age: u32, max_age: u32, sony_copied_early: bool) -> bool {
    age <= max_age || !sony_copied_early
}

/// The row a copy starting `copy_at_us` after the LCD sync splits Sony's
/// picture at (0: no seam; `PSP_ROWS`: the whole old picture, no seam
/// either).
pub fn seam_row(copy_at_us: u32) -> u32 {
    let into_frame = copy_at_us % PSP_FRAME_US;
    (into_frame as u64 * PSP_ROWS as u64 / PSP_FRAME_US as u64) as u32
}

/// Whether a copy starting `copy_at_us` after the sync shows no visible
/// seam (above `HIDDEN_SEAM_ROWS`, or none).
pub fn copy_is_clean(copy_at_us: u32) -> bool {
    let row = seam_row(copy_at_us);
    row < HIDDEN_SEAM_ROWS || row >= PSP_ROWS
}

/// When a copy at `point` starts, given when `NativeResRenderFrame` returned
/// (`render_end_us` after the sync).
pub fn copy_time_us(point: CopyPoint, render_end_us: u32) -> u32 {
    match point {
        CopyPoint::AfterSync => EARLY_COPY_US,
        CopyPoint::AfterRender => render_end_us,
    }
}

/// Past this many refreshes without an LCD sync the loop was paused.
pub const LONG_PASS_STEPS: u64 = 60;

/// What a pass that missed its refresh does until the next one, by the time
/// since the last LCD sync (`after_sync`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AfterSync {
    /// Draws a frame as soon as it is published, and goes to its pass at
    /// once for a newer one.
    Late,
    /// Sleeps toward the next refresh; a published frame waits for it.
    Long,
    /// The loop was paused: Sony's sync waits.
    Paused,
}

/// `late_steps`: up to how many refreshes after the sync a pass is `Late`.
///
/// Only when a frame is drawn depends on it, not which one is shown: a frame
/// drawn early is shown by the next pass, and its flip waits for the display
/// queue's vblank (no tear).
pub fn after_sync(since_sync_us: u64, late_steps: u32) -> AfterSync {
    let within = |steps: u64| since_sync_us < steps * PSP_FRAME_US as u64;
    if within((late_steps as u64).min(LONG_PASS_STEPS)) {
        AfterSync::Late
    } else if within(LONG_PASS_STEPS) {
        AfterSync::Long
    } else {
        AfterSync::Paused
    }
}

/// A period longer than this is a pause or a load, not the game's pace.
pub const LONGEST_PERIOD_US: u32 = 100_000;
/// How long past its expected time the next frame is still waited for
/// (publishes come within ~3 ms of their average in God of War's fight).
pub const FRESHER_SLACK_US: u32 = 3_000;

/// The running average of a frame period or render time: an eighth of each
/// new `sample`; starts anew after a pause (0: none yet).
pub fn average_period(average: u32, sample: u32) -> u32 {
    match (average, sample) {
        (_, 0) | (_, LONGEST_PERIOD_US..) => 0,
        (0, _) => sample,
        _ => average - average / 8 + sample / 8,
    }
}

/// A published frame waits to be drawn, `age_us` old: how long to wait for
/// the next one and draw that instead, or None to draw this one now.
///
/// Where a render takes longer than the game's frame the display thread
/// draws without a break, each frame a little older than the last (God of
/// War's fight: 43 against 40 ms), until one is left out and it starts
/// afresh. Just before that it would draw a frame nearly a whole period old
/// with the next due in a moment. That next one is up to `within_us` away:
/// waiting so long shows a picture almost a period newer, and leaves out the
/// frame that was about to be left out anyway. Where renders keep up
/// (`frame_us` under `period_us`) every frame is shown, and none is waited
/// for: it would cost one.
///
/// `period_us`: the average time between two publishes, 0 = not known.
/// `frame_us`: how long the loop takes a frame (`loop_time`).
pub fn wait_for_fresher(age_us: u32, period_us: u32, frame_us: u32, within_us: u32) -> Option<u32> {
    if within_us == 0 || period_us == 0 || frame_us < period_us || age_us > period_us + FRESHER_SLACK_US {
        return None;
    }
    let due = period_us.saturating_sub(age_us);
    (due <= within_us).then(|| period_us + FRESHER_SLACK_US - age_us)
}

/// What Adrenaline's shared words say about the PSP screen, read every pass
/// of the display loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdrenalineScreen {
    /// A PS1 game runs (`SceAdrenaline::pops_mode`).
    pub pops_mode: bool,
    /// Homebrew draws at the Vita's resolution itself (DRAW_NATIVE).
    pub draw_native: bool,
    /// A savestate is taken or loaded ("Please wait...").
    pub savestate_screen: bool,
    /// The PSP's HOME menu ("Quit the game?") is open
    /// (`SceAdrenaline::draw_psp_screen_in_pops`: set by Adrenaline's
    /// PAUSE_POPS, which its impose patch sends for every game when the
    /// popup opens, cleared by RESUME_POPS when it closes).
    pub home_menu: bool,
    /// The PSP runs its XMB, no game (`SceAdrenaline::app_type` is
    /// PSP_INIT_KEYCONFIG_VSH: set at every PSP boot, so after "Quit the
    /// game?" > Yes).
    pub xmb: bool,
}

/// Whether the loop may show our picture: none of the above. The HOME menu
/// is drawn by the PSP's kernel (impose), never through the game's display
/// lists we capture: with our picture shown it stayed invisible
/// (2026-11-18), so Sony's picture is shown while it is open. In the XMB
/// no game draws: our last frame of the quit game stayed frozen on the
/// screen (2026-11-18).
pub fn ours_to_draw(screen: AdrenalineScreen) -> bool {
    !(screen.pops_mode || screen.draw_native || screen.savestate_screen || screen.home_menu || screen.xmb)
}

/// Whether a frame taken from the frame handover (`triple_buffer`) belongs
/// to a game the user quit. Forgetting our render targets in the XMB was
/// not enough: the handover still held the quit game's last frame, and
/// with nothing of ours shown the next game's start drew it again ("the
/// newest frame we have", for a paused game), its textures read from
/// memory the next game had overwritten: Monster Hunter's frozen, garbled
/// frame over MTX's boot (2026-11-19).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AfterQuit {
    /// The XMB was seen and no frame was published since.
    quit: bool,
}

impl AfterQuit {
    pub const fn new() -> Self {
        AfterQuit { quit: false }
    }

    /// The PSP runs its XMB: every frame the display holds is the quit
    /// game's. The caller takes the waiting frame first (one published
    /// while the HOME menu was open, never taken), so the next new one is
    /// the next game's.
    pub fn quit(&mut self) {
        self.quit = true;
    }

    /// A frame was taken (`is_new`: published since the last take): may it
    /// be shown? After a quit only from the first new one on.
    pub fn may_show(&mut self, is_new: bool) -> bool {
        if is_new {
            self.quit = false;
        }
        !self.quit
    }
}

/// When Sony's picture must be put back on the display. With Graphics
/// Filtering Original, Adrenaline's loop draws nothing and the screen shows
/// Sony's picture once Adrenaline's menu exit has put it on the display.
/// Switched to Original outside the menu (our renderer off: SELECT), that
/// never happened and vita2d's last buffer (our picture, with the label)
/// stayed on the screen while the game ran on: the game
/// looked frozen (2026-11-23). vita2d's buffers reach the display at the display queue's
/// flips, which trail the loop by up to ~110 ms: put back any earlier, a
/// late flip covered Sony's picture again. So: once a poll (every 50 ms)
/// sees no new flip after vita2d's buffers were shown, while Original is
/// drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SonyHandBack {
    /// vita2d's flips counted at the last poll.
    last_flips: u32,
    /// vita2d's buffers were on the display since Sony's picture last was.
    loop_shown: bool,
}

impl SonyHandBack {
    pub const fn new() -> Self {
        SonyHandBack { last_flips: 0, loop_shown: false }
    }

    /// `flips`: vita2d's buffers put on the display so far; `original`:
    /// Adrenaline draws nothing (Original, PSP game, not pops / native).
    /// True: put Sony's picture on the display now.
    pub fn poll(&mut self, flips: u32, original: bool) -> bool {
        if flips != self.last_flips {
            self.last_flips = flips;
            self.loop_shown = true;
            return false;
        }
        if !original || !self.loop_shown {
            return false;
        }
        self.loop_shown = false;
        true
    }
}

/// A sample of the CPU-picture check differs when its R + G + B differ by
/// more than this (0..765): far above what upscaling and filtering change.
pub const CPU_PICTURE_DIFFERENCE: u32 = 96;

/// A sample also differs when ours is black (R + G + B below
/// `CPU_PICTURE_OURS_BLACK`) and Sony's is not (at least
/// `CPU_PICTURE_SONY_LIT`): a dark picture missing from our target. MTX's
/// boot loading screen is dimmed art (R + G + B ~25..120) that stays under
/// CPU_PICTURE_DIFFERENCE against black in most cells. Above dithered black
/// (a few levels per channel), and only against our black: dark against our
/// own dark picture is still judged by CPU_PICTURE_DIFFERENCE.
pub const CPU_PICTURE_OURS_BLACK: u32 = 16;
pub const CPU_PICTURE_SONY_LIT: u32 = 32;

/// Whether a frame with few draws shows a picture the CPU wrote (loading
/// screens, movies): the screen cells no draw touches, Sony's picture
/// (`sony`) against ours (`ours`; `None` when our target holds nothing yet,
/// new or cleared: black). Then the display shows Sony's picture for it
/// (nativeres_render.c ShowsCpuWrittenPicture).
///
/// MTX's boot loading screen (2026-11-11): the game writes the picture once
/// into both framebuffers and draws only the progress bar, alternating
/// between them. With "our target holds nothing" counting as "don't know",
/// every frame into the still empty target was drawn by us: black with the
/// bar, every other frame (flicker). An empty target is black, which is
/// what we would show.
///
/// 2026-11-18: that picture is dark, so a dark sample over our black counts
/// as different too (`CPU_PICTURE_OURS_BLACK`).
pub fn shows_cpu_written_picture(sony: &[u32], ours: Option<&[u32]>) -> bool {
    const BLACK: u32 = 0xFF00_0000;
    let difference = |a: u32, b: u32| (0..3).map(|channel| ((a >> (8 * channel)) & 0xFF).abs_diff((b >> (8 * channel)) & 0xFF)).sum::<u32>();
    let differs = |sony: u32, ours: u32| {
        difference(sony, ours) > CPU_PICTURE_DIFFERENCE
            || (difference(ours, BLACK) < CPU_PICTURE_OURS_BLACK && difference(sony, BLACK) >= CPU_PICTURE_SONY_LIT)
    };
    let differing = sony
        .iter()
        .enumerate()
        .filter(|&(index, &pixel)| differs(pixel, ours.map_or(BLACK, |ours| ours.get(index).copied().unwrap_or(BLACK))))
        .count();
    sony.len() >= 8 && 2 * differing >= sony.len()
}

#[cfg(test)]
mod sony_hand_back_tests {
    use super::SonyHandBack;

    /// SELECT in GoW with Original (2026-11-23): our picture flipped every
    /// frame, then the renderer went off. Sony's picture goes back once the
    /// flips have stopped, and only once.
    #[test]
    fn sonys_picture_goes_back_once_the_flips_stop() {
        let mut hand_back = SonyHandBack::new();
        assert!(!hand_back.poll(3, false), "ours shown, renderer on");
        assert!(!hand_back.poll(6, true), "switched off, the last flips still come");
        assert!(hand_back.poll(6, true), "quiet: Sony's picture back");
        assert!(!hand_back.poll(6, true), "once");
    }

    /// The display queue's late flip (two came 36 and 110 ms after the
    /// loop stopped, 2026-11-23): it covers Sony's picture, so it goes back
    /// again after it.
    #[test]
    fn a_late_flip_puts_sonys_picture_back_again() {
        let mut hand_back = SonyHandBack::new();
        hand_back.poll(10, true);
        assert!(hand_back.poll(10, true));
        assert!(!hand_back.poll(11, true), "the late flip");
        assert!(hand_back.poll(11, true), "again after it");
    }

    /// Adrenaline's menu open over Original: its loop flips every frame,
    /// nothing is put on the display until it closes.
    #[test]
    fn nothing_while_the_loop_keeps_flipping() {
        let mut hand_back = SonyHandBack::new();
        for flips in 1..20 {
            assert!(!hand_back.poll(flips * 3, true));
        }
    }

    /// Renderer on (Bilinear drawn): never, even with a still picture of
    /// ours (no flips while nothing changes is not "Original").
    #[test]
    fn never_while_a_filter_draws() {
        let mut hand_back = SonyHandBack::new();
        hand_back.poll(5, false);
        for _ in 0..5 {
            assert!(!hand_back.poll(5, false));
        }
        assert!(hand_back.poll(5, true), "then switched off: back");
    }

    /// Original from the start: Sony's picture is on the display already.
    #[test]
    fn nothing_when_vita2d_never_flipped() {
        let mut hand_back = SonyHandBack::new();
        for _ in 0..5 {
            assert!(!hand_back.poll(0, true));
        }
    }
}

/// `loop_time`'s `over_percent`.
pub const GPU_PACE_OVER_PERCENT: u32 = 5;

/// How long the display loop takes a frame, for `wait_for_fresher`: a render,
/// or, with the GPU a whole frame behind (`fresher_within`), the time from
/// one drawn frame to the next. Phantasy Star Portable's fight: renders of
/// 20 ms, but a frame drawn every 85, the GPU's pace, of a game that
/// publishes every 33.
///
/// The latter only from `over_percent` over the game's period: a game that
/// holds its frame rate is drawn once a period, and a moment's wait for the
/// GPU must not cost it a frame. Not much over: God of War's fight with
/// renders of 39 ms, a frame drawn every 42.7 and published every 40.6
/// (5 %) grew old in the GPU's queue at 25.
pub fn loop_time(render_us: u32, drawn_every_us: u32, period_us: u32, gpu_behind: bool, over_percent: u32) -> u32 {
    if gpu_behind && drawn_every_us > period_us + period_us / 100 * over_percent {
        render_us.max(drawn_every_us)
    } else {
        render_us
    }
}

/// How far off the next frame may be (`wait_for_fresher`'s `within_us`): with
/// the GPU a whole frame behind (`gpu_behind`: this render had to wait for
/// the GPU's frame before last) as far as `behind_us`. The GPU has the last
/// frame still to draw then, so it loses no time to the wait, and what is
/// drawn now is shown a frame's GPU time later than usual.
pub fn fresher_within(usual_us: u32, behind_us: u32, gpu_behind: bool) -> u32 {
    if gpu_behind && usual_us != 0 {
        usual_us.max(behind_us)
    } else {
        usual_us
    }
}

#[cfg(test)]
mod fresher_tests {
    use super::*;

    const PERIOD: u32 = 40_500;
    const RENDER: u32 = 43_000;

    #[test]
    fn a_frame_about_to_be_replaced_waits_for_the_next() {
        assert_eq!(wait_for_fresher(35_000, PERIOD, RENDER, 8_000), Some(5_500 + FRESHER_SLACK_US));
        assert_eq!(wait_for_fresher(32_500, PERIOD, RENDER, 8_000), Some(8_000 + FRESHER_SLACK_US));
        assert_eq!(wait_for_fresher(32_499, PERIOD, RENDER, 8_000), None, "too far off");
        assert_eq!(wait_for_fresher(500, PERIOD, RENDER, 8_000), None, "fresh");
    }

    #[test]
    fn a_late_publish_is_waited_for_no_longer_than_the_slack() {
        assert_eq!(wait_for_fresher(PERIOD + 1_000, PERIOD, RENDER, 8_000), Some(2_000));
        assert_eq!(wait_for_fresher(PERIOD + FRESHER_SLACK_US + 1, PERIOD, RENDER, 8_000), None);
        assert_eq!(wait_for_fresher(u32::MAX, PERIOD, RENDER, 8_000), None, "a game that stands still");
    }

    /// 60 and 30 fps games whose renders keep up show every frame.
    #[test]
    fn a_game_that_keeps_up_never_waits() {
        for (period, render) in [(16_683, 15_000), (33_367, 18_000), (33_367, 33_366)] {
            for age in (0..period + 5_000).step_by(97) {
                assert_eq!(wait_for_fresher(age, period, render, 8_000), None);
            }
        }
        assert_eq!(wait_for_fresher(35_000, 0, RENDER, 8_000), None, "no period yet");
        assert_eq!(wait_for_fresher(35_000, PERIOD, RENDER, 0), None, "switched off");
    }

    #[test]
    fn a_gpu_a_frame_behind_leaves_more_time_to_wait() {
        assert_eq!(fresher_within(8_000, 20_000, false), 8_000);
        assert_eq!(fresher_within(8_000, 20_000, true), 20_000);
        assert_eq!(fresher_within(8_000, 0, true), 8_000, "never less than usual");
        assert_eq!(fresher_within(0, 20_000, true), 0, "switched off");
        let within = fresher_within(8_000, 20_000, true);
        assert_eq!(wait_for_fresher(25_000, PERIOD, RENDER, within), Some(15_500 + FRESHER_SLACK_US));
        assert_eq!(wait_for_fresher(25_000, PERIOD, RENDER, 8_000), None);
        assert_eq!(wait_for_fresher(25_000, PERIOD, PERIOD - 1, within), None, "renders keep up: every frame is shown");
    }

    /// Phantasy Star Portable's fight: short renders, a frame every 85 ms
    /// because of the GPU, a publish every 33.
    #[test]
    fn a_loop_held_by_the_gpu_leaves_frames_out_too() {
        let (period, render) = (33_400, 20_000);
        let within = fresher_within(8_000, 20_000, true);
        let loop_time = |render, every, period, behind| loop_time(render, every, period, behind, GPU_PACE_OVER_PERCENT);
        assert_eq!(loop_time(render, 85_000, period, true), 85_000);
        assert_eq!(wait_for_fresher(20_000, period, loop_time(render, 85_000, period, true), within), Some(13_400 + FRESHER_SLACK_US));
        // The GPU has caught up, or was behind for a moment only: every frame is shown.
        assert_eq!(loop_time(render, 85_000, period, false), render);
        assert_eq!(loop_time(render, period, period, true), render);
        assert_eq!(loop_time(render, 34_800, period, true), render);
        assert_eq!(wait_for_fresher(20_000, period, loop_time(render, period, period, true), within), None);
        // Renders longer than that stay what counts.
        assert_eq!(loop_time(43_000, 42_000, 33_000, true), 43_000);
    }

    /// The loop with a GPU behind it: frames of `render` and `gpu(n)` us, a publish every `period`. How many frames were drawn and
    /// left out by the rule, and the mean time from a publish to the GPU's end, over 300 frames. (The GPU begins a frame up to
    /// 12 ms before its render ends, with the split's first scene, as measured in God of War's fight.)
    fn with_a_gpu(period: u64, render: u64, gpu: impl Fn(u64) -> u64) -> (u64, u64, u64) {
        let (mut now, mut last, mut left_out, mut ages) = (0u64, u64::MAX, 0, 0);
        let (mut done, mut start_before) = ([0u64; 2], 0u64);
        let (mut render_average, mut every) = (0u32, 0u32);
        const FRAMES: u64 = 300;
        for n in 0..FRAMES {
            // (`fence_frame`: the GPU has finished the frame before last.)
            let behind = done[0] > now;
            now = now.max(done[0]);
            let mut frame = now / period;
            if frame == last {
                frame += 1;
                now = frame * period;
            }
            let loop_us = loop_time(render_average, every, period as u32, behind, GPU_PACE_OVER_PERCENT);
            if wait_for_fresher((now - frame * period) as u32, period as u32, loop_us, fresher_within(12_000, 24_000, behind)).is_some() {
                frame += 1;
                now = frame * period;
                left_out += 1;
            }
            every = average_period(every, (now - start_before) as u32);
            start_before = now;
            now += render;
            render_average = average_period(render_average, render as u32);
            done = [done[1], done[1].max(now - render.min(12_000)) + gpu(n)];
            ages += done[1] - frame * period;
            last = frame;
        }
        (now / FRAMES, left_out, ages / FRAMES)
    }

    /// God of War's fight with a render just under the game's frame and a
    /// GPU just over it: frames grew old in the GPU's queue, 117 ms from
    /// publish to screen where 100 were possible.
    #[test]
    fn a_gpu_a_little_slower_than_the_game_leaves_frames_out_too() {
        assert_eq!(loop_time(39_000, 42_700, 40_600, true, GPU_PACE_OVER_PERCENT), 42_700);
        let (time, left_out, age) = with_a_gpu(40_600, 39_000, |_| 43_500);
        assert!((43_400..44_200).contains(&time), "{time} us a frame");
        assert!(left_out > 5, "{left_out} left out");
        assert!(age < 105_000, "{age} us old");
    }

    /// A game that holds its frame rate, with one GPU frame twice as long:
    /// a frame or two go, then every one is shown again.
    #[test]
    fn a_hiccup_of_the_gpu_costs_a_frame_or_two() {
        for (period, render, gpu) in [(33_367, 18_000, 32_000), (33_367, 16_000, 17_000), (16_683, 9_000, 16_000)] {
            let (time, left_out, _) = with_a_gpu(period, render, |n| if n == 100 { 2 * period } else { gpu });
            assert!(left_out <= 2, "{left_out} left out, period {period}");
            assert!(time <= period + 2 * period / 300 + 100, "{time} us a frame, period {period}");
        }
    }

    #[test]
    fn the_average_follows_the_pace_and_forgets_a_pause() {
        let mut average = average_period(0, 40_000);
        assert_eq!(average, 40_000);
        for _ in 0..60 {
            average = average_period(average, 33_000);
        }
        assert!((33_000..33_100).contains(&average), "{average}");
        assert_eq!(average_period(average, LONGEST_PERIOD_US), 0);
        assert_eq!(average_period(average, 0), 0);
    }

    /// God of War's fight: a frame every 40.5 ms, 43 ms a render, one after
    /// another. The frames drawn get newer by more than the time it costs.
    #[test]
    fn frames_get_newer_for_little_time() {
        let run = |within: u32| {
            let (mut now, mut last, mut drawn, mut ages) = (0u64, u64::MAX, 0u64, 0u64);
            while drawn < 1_000 {
                let mut frame = now / PERIOD as u64;
                if frame == last {
                    now = (frame + 1) * PERIOD as u64;
                    frame += 1;
                }
                if let Some(_wait) = wait_for_fresher((now - frame * PERIOD as u64) as u32, PERIOD, RENDER, within) {
                    frame += 1;
                    now = frame * PERIOD as u64;
                }
                ages += now - frame * PERIOD as u64;
                last = frame;
                now += RENDER as u64;
                drawn += 1;
            }
            (now / drawn, ages / drawn)
        };
        let ((time_off, age_off), (time_on, age_on)) = (run(0), run(8_000));
        // A frame gets 2.5 ms older each time: at least 13 renders from a
        // fresh one to the next wait, which takes 8 ms at most.
        assert!(time_on - time_off <= 8_000 / 13, "{time_off} {time_on} us a frame");
        assert!(age_off - age_on > 3_000, "{age_off} {age_on} us old");
    }
}

#[cfg(test)]
mod after_sync_tests {
    use super::*;

    /// A render of 54 ms after a pass without a sync of its own (17 ms).
    const FIGHT_US: u64 = 71_000;

    #[test]
    fn a_long_render_kept_the_next_frame_waiting_at_four_refreshes() {
        assert_eq!(after_sync(FIGHT_US, 4), AfterSync::Long);
        assert_eq!(after_sync(FIGHT_US, 60), AfterSync::Late);
    }

    #[test]
    fn passes_within_four_refreshes_are_late_with_both_bounds() {
        for us in (0..4 * PSP_FRAME_US as u64).step_by(97) {
            assert_eq!(after_sync(us, 4), AfterSync::Late);
            assert_eq!(after_sync(us, 60), AfterSync::Late);
        }
    }

    #[test]
    fn after_a_pause_sonys_sync_waits_whatever_the_bound() {
        let pause = LONG_PASS_STEPS * PSP_FRAME_US as u64;
        for steps in [1, 4, 60, 1000] {
            assert_eq!(after_sync(pause, steps), AfterSync::Paused);
            assert_ne!(after_sync(pause - 1, steps), AfterSync::Paused);
        }
    }
}

#[cfg(test)]
mod tests {
    /// The boot loading screen: Sony shows the picture (here grey), ours
    /// has only the bar, in a target that holds nothing yet (black) or
    /// already shows our previous black frame: Sony's picture both times.
    #[test]
    fn a_cpu_picture_is_found_also_into_an_empty_target() {
        use super::shows_cpu_written_picture;
        let sony = [0xFF80_8080u32; 100];
        assert!(shows_cpu_written_picture(&sony, None), "empty target: compared with black");
        assert!(shows_cpu_written_picture(&sony, Some(&[0xFF00_0000; 100])));
        assert!(!shows_cpu_written_picture(&sony, Some(&[0xFF80_8080; 100])), "ours shows the same");
        assert!(!shows_cpu_written_picture(&[0xFF00_0000; 100], None), "Sony's is black too");
        assert!(!shows_cpu_written_picture(&sony[..4], None), "too few samples");
    }

    /// MTX's boot loading screen (2026-11-18): the game draws the picture
    /// (dimmed art + white text) once, while our renderer was still starting
    /// (its texture waited a frame, then the bar-only frames superseded it),
    /// so our targets hold only the bar. In Sony's picture 75 of the 120
    /// free cells were dark (R + G + B 2..96, the art dimmed), 45 brighter:
    /// against black, under half differed by more than CPU_PICTURE_DIFFERENCE
    /// and the screen stayed black with the bar. Dark against our black
    /// counts as different; dark against our own dark picture doesn't.
    #[test]
    fn a_dark_cpu_picture_is_found_over_an_empty_target() {
        use super::shows_cpu_written_picture;
        // 75 dimmed-art cells (R + G + B = 34 .. 92), 45 bright text cells.
        let mut sony = [0u32; 120];
        for (index, pixel) in sony.iter_mut().enumerate() {
            let level = if index < 75 { 12 + (index as u32 % 20) } else { 110 };
            *pixel = 0xFF00_0000 | (level - 4) << 16 | level << 8 | (level + 4);
        }
        assert!(shows_cpu_written_picture(&sony, None), "empty target: the dark picture is missing from ours");
        assert!(shows_cpu_written_picture(&sony, Some(&[0xFF00_0000; 120])), "ours black with the bar");
        assert!(!shows_cpu_written_picture(&sony, Some(&sony)), "ours shows the same dark picture");
        let ours_slightly_darker: [u32; 120] = core::array::from_fn(|index| {
            let level = (sony[index] >> 8 & 0xFF) * 3 / 4;
            0xFF00_0000 | level << 16 | level << 8 | level
        });
        assert!(!shows_cpu_written_picture(&sony, Some(&ours_slightly_darker)), "filtering differences, not a missing picture");
        let near_black = [0xFF03_0303u32; 120];
        assert!(!shows_cpu_written_picture(&near_black, None), "Sony's near black (dither) over our black");
    }

    use super::*;

    /// PS button in a PSP game, renderer on (2026-11-18): the HOME menu
    /// didn't show, our picture covered Sony's. With the menu open only
    /// Sony's picture is shown; closed, ours again.
    #[test]
    fn the_home_menu_shows_sonys_picture() {
        let game = AdrenalineScreen::default();
        assert!(ours_to_draw(game));
        assert!(!ours_to_draw(AdrenalineScreen { home_menu: true, ..game }));
        assert!(!ours_to_draw(AdrenalineScreen { pops_mode: true, ..game }));
        assert!(!ours_to_draw(AdrenalineScreen { draw_native: true, ..game }));
        assert!(!ours_to_draw(AdrenalineScreen { savestate_screen: true, ..game }));
    }

    /// "Quit the game?" > Yes, renderer on (2026-11-18): the PSP went back
    /// to the XMB, no more frames came, and our last one stayed on the
    /// screen. In the XMB, Sony's picture.
    #[test]
    fn the_xmb_after_quitting_shows_sonys_picture() {
        assert!(!ours_to_draw(AdrenalineScreen { xmb: true, ..AdrenalineScreen::default() }));
    }

    /// Monster Hunter quit from the HOME menu, then MTX started
    /// (2026-11-19): MHF's last frame, still in the handover, was drawn over
    /// MTX's boot. Also the frame the game published while the HOME menu
    /// was open (the display took none then): taken at the quit, never
    /// shown. The next game's first frame is.
    #[test]
    fn the_quit_games_last_frame_is_not_shown_in_the_next_game() {
        use crate::triple_buffer::TripleBuffer;
        let buffer = TripleBuffer::new();
        let (mut producer, mut consumer) = TripleBuffer::sides();
        let mut after_quit = AfterQuit::new();
        buffer.publish(&mut producer, 1);
        let (_, is_new) = buffer.take(&mut consumer).unwrap();
        assert!(after_quit.may_show(is_new), "MHF running");
        // HOME menu open: the game publishes one more, the display takes none.
        buffer.publish(&mut producer, 2);
        // "Quit the game?" > Yes: the XMB.
        let _ = buffer.take(&mut consumer);
        after_quit.quit();
        // MTX boots: no frame of its own yet, the handover gives MHF's.
        let (_, is_new) = buffer.take(&mut consumer).unwrap();
        assert!(!is_new);
        assert!(!after_quit.may_show(is_new), "MHF's frame over MTX's boot");
        // MTX's first frame.
        buffer.publish(&mut producer, 3);
        let (_, is_new) = buffer.take(&mut consumer).unwrap();
        assert!(after_quit.may_show(is_new), "MTX's own frame");
        let (_, is_new) = buffer.take(&mut consumer).unwrap();
        assert!(after_quit.may_show(is_new), "held while MTX pauses");
    }

    /// Measured during MTX's intro movie, renderer on (2026-11-10): how
    /// long after the LCD sync `NativeResRenderFrame` returned in loops that
    /// showed Sony's picture, by 1 ms bucket. Where the copy used to be.
    const RENDER_END_HISTOGRAM: [(u32, u32); 6] = [(0, 147), (1, 28), (2, 2), (4, 3), (5, 10), (6, 169)];

    /// The torn intro movie: copied after `NativeResRenderFrame`, most loops
    /// split the picture far below the top edge.
    #[test]
    fn copying_after_our_render_step_tore_the_movie() {
        let loops: u32 = RENDER_END_HISTOGRAM.iter().map(|&(_, count)| count).sum();
        let torn: u32 = RENDER_END_HISTOGRAM
            .iter()
            .filter(|&&(bucket_ms, _)| !copy_is_clean(copy_time_us(CopyPoint::AfterRender, bucket_ms * 1000 + 500)))
            .map(|&(_, count)| count)
            .sum();
        assert!(torn * 2 > loops, "{torn} of {loops} loops torn");
        // 6 ms after the sync: ~a third of the way down ("the top section").
        assert_eq!(seam_row(6_500), 105);
    }

    /// The fix: while Sony's picture is shown, the copy comes right after
    /// the sync, whatever our render step does, and its seam stays hidden.
    #[test]
    fn the_early_copy_is_clean_however_long_our_render_step_takes() {
        assert_eq!(sony_copy_point(true, false), CopyPoint::AfterSync);
        for (bucket_ms, _) in RENDER_END_HISTOGRAM {
            assert!(copy_is_clean(copy_time_us(CopyPoint::AfterSync, bucket_ms * 1000 + 500)));
        }
        assert!(seam_row(EARLY_COPY_US) < HIDDEN_SEAM_ROWS);
    }

    /// While our frames are shown, nothing is copied early (the copy would
    /// be wasted: 557 KiB of DMA per refresh); the first picture of a run of
    /// Sony's is copied late (one possibly torn picture at the run's start).
    #[test]
    fn our_frames_need_no_early_copy() {
        assert_eq!(sony_copy_point(false, false), CopyPoint::AfterRender);
    }

    /// Kenka Bancho's train (2026-11-28): its first frame waited for
    /// textures, our last picture was held for 9 passes, then Sony's was
    /// shown for 3; the first of them, copied late, could show a seam (a tear
    /// seen once at the train's start). After a held pass the copy is early,
    /// so a fallback that follows shows a clean picture.
    #[test]
    fn a_pass_held_for_textures_copies_sonys_picture_early() {
        assert_eq!(sony_copy_point(false, true), CopyPoint::AfterSync);
        assert!(copy_is_clean(copy_time_us(sony_copy_point(false, true), 7_000)));
        assert!(!copy_is_clean(copy_time_us(sony_copy_point(false, false), 7_000)), "the late copy tore");
    }

    /// Kenka Bancho's train start, after the early copy above (2026-11-28,
    /// `sonywrites` x3): 3 passes waited for textures, 3 early copies and
    /// still one at 13 ms. The first waiting pass came right after one of
    /// our frames (no early copy) and its frame was more than
    /// `MAX_HELD_FRAMES` ahead of our shown picture, so it fell back to
    /// Sony's picture at once, copied after our render step. Now such a pass
    /// holds our picture once more; the next one copies early and falls back
    /// cleanly.
    #[test]
    fn a_fallback_to_sonys_picture_waits_for_an_early_copy() {
        const MAX_AGE: u32 = 2;
        const RENDER_END_US: u32 = 13_000;
        // The train: our frame shown, then three passes whose frame waits for
        // textures with our picture too old, then our frame again.
        let passes: [Option<u32>; 5] = [None, Some(5), Some(5), Some(6), None];
        let (mut showed_sony, mut held) = (false, false);
        let mut sony_passes = 0;
        for (n, &waiting) in passes.iter().enumerate() {
            let point = sony_copy_point(showed_sony, held);
            let copied_early = point == CopyPoint::AfterSync;
            let shows_ours = match waiting {
                None => true,
                Some(age) => holds_last_picture(age, MAX_AGE, copied_early),
            };
            if !shows_ours {
                sony_passes += 1;
                assert!(copy_is_clean(copy_time_us(point, RENDER_END_US)), "pass {n}: Sony's picture copied late, torn");
            }
            showed_sony = !shows_ours;
            held = waiting.is_some();
        }
        assert_eq!(sony_passes, 2, "Sony's picture from the second waiting pass on");
        // A held picture young enough is shown again whatever the copy.
        assert!(holds_last_picture(2, MAX_AGE, true));
        assert!(holds_last_picture(1, MAX_AGE, false));
        // Too old and copied early: Sony's.
        assert!(!holds_last_picture(3, MAX_AGE, true));
    }

    /// The model's measured shape: top rows rewritten 0-3 ms after the sync,
    /// bottom rows (240-271) 14-17 ms after it.
    #[test]
    fn the_seam_follows_the_rewrite_down_the_screen() {
        assert!(seam_row(1_500) < 32);
        assert!((220..272).contains(&seam_row(15_000)));
        assert_eq!(seam_row(0), 0);
        assert_eq!(seam_row(PSP_FRAME_US), 0, "a whole frame later: the next rewrite's start");
    }
}
