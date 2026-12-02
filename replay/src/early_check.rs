//! `REPLAY_EARLY=1` (build with `--features early-check`): checks Stage C's
//! early draws (core `early_frame`). At every checkpoint the capture
//! publishes, a cursor takes the draws that are ready; once the frame is
//! finished, each of them must be the final frame's draw at the same place
//! (a direct draw's `first_index` aside, which the frame's end moves: its
//! indices are compared by content). Prints what it found.
//!
//! `REPLAY_EARLY=2`: as on the Vita, the jobs are recorded (and with
//! `--copier` the copies made) as soon as they are published, by "threads"
//! that run at once in the capture's (without that the replay records the
//! jobs only when the capture waits for them, and the first fallback segment
//! holds every draw after it back).

#[cfg(feature = "early-check")]
mod check {
    use nativeres_core::capture::Capture;
    use nativeres_core::debug_hooks::{self, Point};
    use nativeres_core::draw_stream::{DrawStream, StreamHooks};
    use nativeres_core::early_frame::{self, EarlyBoard, EarlyCursor, EarlyRun, Poll, Stall};
    use nativeres_core::frame::{Draw, Frame};
    use std::sync::Mutex;

    static BOARD: EarlyBoard = EarlyBoard::new();

    /// A draw handed out early: its place in the final frame, the draw and
    /// its indices as they were then.
    struct Seen {
        place: u32,
        draw: Draw,
        indices: Vec<u16>,
        direct: bool,
    }

    struct State {
        frame: usize,
        cursor: Option<EarlyCursor>,
        seen: Vec<Seen>,
        frames: u32,
        checkpoints: u32,
        draws_seen: u64,
        draws_total: u64,
        direct_seen: u64,
        recorded_seen: u64,
        differences: Vec<String>,
        /// The last stall of each frame's cursor, by `Stall`.
        stalls: [u32; Stall::COUNT],
        last_stall: Option<Stall>,
    }

    static STATE: Mutex<State> = Mutex::new(State {
        frame: 0,
        cursor: None,
        seen: Vec::new(),
        frames: 0,
        checkpoints: 0,
        draws_seen: 0,
        draws_total: 0,
        direct_seen: 0,
        recorded_seen: 0,
        differences: Vec::new(),
        stalls: [0; Stall::COUNT],
        last_stall: None,
    });

    fn on() -> bool {
        std::env::var("REPLAY_EARLY").is_ok_and(|value| value != "0")
    }

    fn instant() -> bool {
        std::env::var("REPLAY_EARLY").is_ok_and(|value| value == "2")
    }

    /// The capture's stream, for the instant "threads".
    static STREAM: std::sync::atomic::AtomicPtr<DrawStream> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

    fn stream() -> Option<&'static DrawStream> {
        // Safe: the capture's stream, set by `install`; the capture lives
        // for the whole run.
        unsafe { STREAM.load(std::sync::atomic::Ordering::Relaxed).as_ref() }
    }

    /// The copier, woken: copies everything published now.
    pub fn copier_wake() {
        if let Some(stream) = stream().filter(|_| instant()) {
            stream.copy_published();
        }
    }

    /// The recorder, woken (or waited for): the copies, then every
    /// published job recorded now.
    fn record_now() {
        if let Some(stream) = stream() {
            stream.copy_published();
            stream.record_published();
        }
    }

    static RECORDER: StreamHooks = StreamHooks { wake_consumer: record_now, wait: record_now };

    pub fn install(capture: &mut Capture, frame: &Frame) {
        if !on() {
            return;
        }
        early_frame::ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
        capture.set_early_board(Some(&BOARD));
        if instant() {
            STREAM.store(capture.stream() as *const DrawStream as *mut DrawStream, std::sync::atomic::Ordering::Relaxed);
            capture.set_stream_hooks(Some(&RECORDER));
        }
        STATE.lock().unwrap().frame = frame as *const Frame as usize;
        debug_hooks::set(Point::EarlyCheckpoint, Some(checkpoint));
    }

    /// The slice `first..first + count` of `base`, copied.
    ///
    /// # Safety
    /// `base` must hold that many `u16`s.
    unsafe fn copied(base: *const u16, first: u32, count: u32) -> Vec<u16> {
        std::slice::from_raw_parts(base.add(first as usize), count as usize).to_vec()
    }

    fn checkpoint(_point: Point, _generation: u32, _published: u32) -> u32 {
        let mut state = STATE.lock().unwrap();
        state.checkpoints += 1;
        if !state.cursor.as_ref().is_some_and(|cursor| cursor.current(&BOARD)) {
            state.cursor = EarlyCursor::start(&BOARD);
            state.seen.clear();
        }
        let frame = state.frame as *const Frame;
        loop {
            let Some(cursor) = state.cursor.as_mut() else {
                return 0;
            };
            let place = cursor.drawn;
            let run = match cursor.poll(&BOARD) {
                Poll::Run(run) => run,
                Poll::Wait(stall) => {
                    state.last_stall = Some(stall);
                    return 0;
                }
                Poll::Gone => {
                    state.cursor = None;
                    return 0;
                }
            };
            // Safe: the replay's own frame and the capture's lists, written
            // up to these draws (the cursor's promise); one thread.
            unsafe {
                match run {
                    EarlyRun::Direct(range) => {
                        for (n, k) in range.enumerate() {
                            let draw = *BOARD.direct_draws().add(k as usize);
                            let indices = copied(BOARD.direct_indices(), draw.first_index, draw.index_count);
                            state.seen.push(Seen { place: place + n as u32, draw, indices, direct: true });
                        }
                    }
                    EarlyRun::Recorded(range) => {
                        for (n, k) in range.enumerate() {
                            let draw = (*frame).draws[k as usize];
                            let indices = copied((*frame).indices.as_ptr(), draw.first_index, draw.index_count);
                            state.seen.push(Seen { place: place + n as u32, draw, indices, direct: false });
                        }
                    }
                }
            }
        }
    }

    /// A frame was finished into `frame`: its early draws checked.
    pub fn frame_done(frame: &Frame) {
        if !on() {
            return;
        }
        let mut state = STATE.lock().unwrap();
        let seen = std::mem::take(&mut state.seen);
        state.cursor = None;
        if let Some(stall) = state.last_stall.take() {
            state.stalls[stall as usize] += 1;
        }
        state.frames += 1;
        state.draws_total += frame.draw_count as u64;
        state.draws_seen += seen.len() as u64;
        let frame_number = state.frames;
        for early in &seen {
            if early.direct {
                state.direct_seen += 1;
            } else {
                state.recorded_seen += 1;
            }
            let Some(last) = frame.draws().get(early.place as usize) else {
                state.differences.push(format!("frame {frame_number}: early draw {} past the frame's {} draws", early.place, frame.draw_count));
                continue;
            };
            let same_draw = Draw { first_index: last.first_index, ..early.draw } == *last;
            let indices = frame.indices.get(last.first_index as usize..(last.first_index + last.index_count) as usize).unwrap_or(&[]);
            if !same_draw || indices != early.indices.as_slice() {
                state.differences.push(format!(
                    "frame {frame_number}: draw {} ({}) differs: {}{}",
                    early.place,
                    if early.direct { "direct" } else { "recorded" },
                    if same_draw { "" } else { "state " },
                    if indices == early.indices.as_slice() { "" } else { "indices" }
                ));
            }
        }
    }

    pub fn report() {
        if !on() {
            return;
        }
        let state = STATE.lock().unwrap();
        println!(
            "early draws: {} frames, {} checkpoints, {} of {} draws handed out before the frame's end ({} direct, {} recorded), {} differ",
            state.frames,
            state.checkpoints,
            state.draws_seen,
            state.draws_total,
            state.direct_seen,
            state.recorded_seen,
            state.differences.len()
        );
        let names = ["no checkpoint", "inputs", "order end", "newest", "segment open", "segment jobs", "segment start"];
        let stalls: Vec<String> = names.iter().zip(state.stalls).filter(|(_, n)| *n > 0).map(|(name, n)| format!("{name} {n}")).collect();
        println!("  frames' last stall: {}", stalls.join(", "));
        for line in state.differences.iter().take(20) {
            println!("  {line}");
        }
    }
}

#[cfg(feature = "early-check")]
pub use check::{copier_wake, frame_done, install, report};

#[cfg(not(feature = "early-check"))]
pub fn install(_capture: &mut nativeres_core::capture::Capture, _frame: &nativeres_core::frame::Frame) {}
#[cfg(not(feature = "early-check"))]
pub fn frame_done(_frame: &nativeres_core::frame::Frame) {}
#[cfg(not(feature = "early-check"))]
pub fn report() {}
#[cfg(not(feature = "early-check"))]
pub fn copier_wake() {}
