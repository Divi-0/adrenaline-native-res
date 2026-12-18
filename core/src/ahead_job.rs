//! The one job of the thread that works ahead of the display thread
//! (vita draw_ahead.rs): which recorded frame it may read, and whose the
//! results are.
//!
//! Three threads meet here. The helper reads a finished frame. The display
//! thread takes frames and draws them with what the helper found. The capture
//! thread publishes frames (`triple_buffer`), and may get back the one before
//! if the display thread hasn't taken it: to be filled anew, so the helper
//! must be out of it first.
//!
//! When a frame is drawn the display thread arms the job: from then on the
//! helper works on the next frame, at once if it is published already, else as
//! soon as it is. Where drawing a frame takes longer than the game's frame the
//! next one mostly waits already, and the display thread itself sleeps until
//! the next refresh: that time was lost to the helper, which began only when
//! the display thread took the frame.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

/// Nothing to do: before a job, or it is done (`frame`: of which).
const IDLE: u32 = 0;
/// To work on the next frame published.
const ARMED: u32 = 1;
const POSTED: u32 = 2;
const WORKING: u32 = 3;

pub struct AheadJob {
    /// Held by whoever changes the job (not by the helper at work).
    lock: AtomicBool,
    state: AtomicU32,
    stop: AtomicBool,
    /// The frame worked on or done (its address; 0: none), and the memory the
    /// results are in.
    frame: AtomicUsize,
    block: AtomicUsize,
    /// The display thread draws `frame` with the results.
    taken: AtomicBool,
}

/// What `AheadJob::take` found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// The helper is at the frame already, or done with it.
    Begun,
    /// It is to begin now: wake it.
    Posted,
    /// No memory for the results.
    Nothing,
}

impl Default for AheadJob {
    fn default() -> Self {
        Self::new()
    }
}

impl AheadJob {
    pub const fn new() -> Self {
        AheadJob {
            lock: AtomicBool::new(false),
            state: AtomicU32::new(IDLE),
            stop: AtomicBool::new(false),
            frame: AtomicUsize::new(0),
            block: AtomicUsize::new(0),
            taken: AtomicBool::new(false),
        }
    }

    fn locked<R>(&self, wait: &impl Fn(), work: impl FnOnce() -> R) -> R {
        while self.lock.swap(true, Ordering::Acquire) {
            wait();
        }
        let result = work();
        self.lock.store(false, Ordering::Release);
        result
    }

    /// The helper out of its frame, or not into it: it stops after what it is
    /// at. No frame's results are there any more. (Under the lock.)
    fn end(&self, wait: &impl Fn()) {
        self.stop.store(true, Ordering::Relaxed);
        let not_begun = [POSTED, ARMED].iter().any(|&state| self.state.compare_exchange(state, IDLE, Ordering::AcqRel, Ordering::Acquire).is_ok());
        while !not_begun && self.state.load(Ordering::Acquire) == WORKING {
            wait();
        }
        self.frame.store(0, Ordering::Relaxed);
    }

    /// (Under the lock, the helper idle.) `forget`: the last results'
    /// places, before the helper writes new ones.
    fn post(&self, frame: usize, forget: &impl Fn()) {
        forget();
        self.frame.store(frame, Ordering::Relaxed);
        self.stop.store(false, Ordering::Relaxed);
        self.state.store(POSTED, Ordering::Release);
    }

    /// Display thread, about to draw `frame`: with the results of the job
    /// armed for it, or of a new one in memory from `block` (0: none).
    pub fn take(&self, frame: usize, block: impl FnOnce() -> usize, forget: &impl Fn(), wait: &impl Fn()) -> Taken {
        self.locked(wait, || {
            if self.frame.load(Ordering::Relaxed) == frame && !self.taken.load(Ordering::Relaxed) {
                self.taken.store(true, Ordering::Relaxed);
                return Taken::Begun;
            }
            self.end(wait);
            forget();
            let block = block();
            if block == 0 {
                return Taken::Nothing;
            }
            self.block.store(block, Ordering::Relaxed);
            self.taken.store(true, Ordering::Relaxed);
            self.post(frame, forget);
            Taken::Posted
        })
    }

    /// Display thread: the frame is drawn (or won't be): its results are
    /// forgotten. Also an armed job's whose memory goes.
    pub fn finish(&self, forget: &impl Fn(), wait: &impl Fn()) {
        self.locked(wait, || {
            self.end(wait);
            forget();
            self.taken.store(false, Ordering::Relaxed);
        });
    }

    /// Display thread, between two frames: the next frame's results go to
    /// `block`. `newest`: the published frame not taken yet (0: none). True:
    /// wake the helper.
    pub fn arm(&self, block: usize, newest: impl FnOnce() -> usize, forget: &impl Fn(), wait: &impl Fn()) -> bool {
        self.locked(wait, || {
            self.end(wait);
            self.taken.store(false, Ordering::Relaxed);
            self.block.store(block, Ordering::Relaxed);
            // (Under the lock: no publish takes it back meanwhile.)
            let newest = newest();
            if newest != 0 {
                self.post(newest, forget);
            } else {
                self.state.store(ARMED, Ordering::Release);
            }
            newest != 0
        })
    }

    /// Capture thread: publishes a frame with `swap`, which gives its address
    /// and that of the frame to fill next: the helper is out of that one when
    /// this returns. (That address; true: wake the helper, for the published
    /// one.)
    pub fn publish(&self, swap: impl FnOnce() -> (usize, usize), forget: &impl Fn(), wait: &impl Fn()) -> (usize, bool) {
        self.locked(wait, || {
            let (published, to_fill) = swap();
            if self.frame.load(Ordering::Relaxed) == to_fill && to_fill != 0 {
                // A frame the display thread never took: the next one in its
                // place, in the same memory.
                self.end(wait);
                self.state.store(ARMED, Ordering::Release);
            }
            let wake = self.state.load(Ordering::Acquire) == ARMED;
            if wake {
                self.post(published, forget);
            }
            (to_fill, wake)
        })
    }

    /// The helper, woken: `work` (frame, block) if there is a job.
    pub fn run(&self, work: impl FnOnce(usize, usize)) {
        if self.state.compare_exchange(POSTED, WORKING, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            work(self.frame.load(Ordering::Relaxed), self.block.load(Ordering::Relaxed));
            self.state.store(IDLE, Ordering::Release);
        }
    }

    /// The helper at work: to stop.
    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// Display thread: the memory of the results of the frame it took.
    pub fn block(&self) -> usize {
        self.block.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::triple_buffer::{TripleBuffer, SLOTS};
    use std::sync::atomic::AtomicU32 as Number;
    use std::sync::Arc;

    const FORGET: fn() = || ();
    const WAIT: fn() = || std::thread::yield_now();

    #[test]
    fn an_armed_job_is_the_next_frame_s() {
        let job = AheadJob::new();
        let seen = |job: &AheadJob| {
            let mut seen = None;
            job.run(|frame, block| seen = Some((frame, block)));
            seen
        };
        // Armed before the publish, and after it.
        assert!(!job.arm(70, || 0, &FORGET, &WAIT));
        assert_eq!(seen(&job), None);
        assert_eq!(job.publish(|| (1, 2), &FORGET, &WAIT), (2, true));
        assert_eq!(seen(&job), Some((1, 70)));
        assert_eq!(job.take(1, || unreachable!(), &FORGET, &WAIT), Taken::Begun);
        assert_eq!(job.publish(|| (2, 3), &FORGET, &WAIT), (3, false), "frame 1 is being drawn");
        job.finish(&FORGET, &WAIT);
        assert!(job.arm(71, || 2, &FORGET, &WAIT));
        // Replaced before it was taken: the newer one, the old one free.
        assert_eq!(job.publish(|| (3, 2), &FORGET, &WAIT), (2, true));
        assert_eq!(seen(&job), Some((3, 71)));
        // The frame before is drawn again: a job of its own.
        assert_eq!(job.take(1, || 72, &FORGET, &WAIT), Taken::Posted);
        assert_eq!((seen(&job), job.block()), (Some((1, 72)), 72));
        assert_eq!(job.take(1, || 73, &FORGET, &WAIT), Taken::Posted, "taken once");
        assert_eq!(job.take(4, || 0, &FORGET, &WAIT), Taken::Nothing);
        assert_eq!(seen(&job), None);
    }

    /// The three threads at full speed: the helper never reads a frame being
    /// filled, the display thread never gets another frame's results.
    #[test]
    fn nobody_reads_a_frame_being_filled() {
        const FRAMES: u32 = 40_000;
        struct Shared {
            job: AheadJob,
            buffer: TripleBuffer,
            /// Per slot: its frame's number; 0 while it is filled.
            frames: [Number; SLOTS],
            /// What the helper found: the frame's number (0: nothing yet).
            result: Number,
            /// How often the display thread found the job begun and a result,
            /// and the helper read a frame to its end.
            begun: Number,
            found: Number,
            read: Number,
            over: AtomicBool,
        }
        let shared = Arc::new(Shared {
            job: AheadJob::new(),
            buffer: TripleBuffer::new(),
            frames: Default::default(),
            result: Number::new(0),
            begun: Number::new(0),
            found: Number::new(0),
            read: Number::new(0),
            over: AtomicBool::new(false),
        });
        // Slot k's "address" is k + 1.
        let (mut producer, mut consumer) = TripleBuffer::sides();
        let helper = {
            let shared = shared.clone();
            std::thread::spawn(move || {
                while !shared.over.load(Ordering::Relaxed) {
                    shared.job.run(|frame, _| {
                        let number = shared.frames[frame - 1].load(Ordering::SeqCst);
                        assert_ne!(number, 0, "being filled");
                        for _ in 0..50 {
                            if shared.job.is_stopped() {
                                return;
                            }
                            assert_eq!(shared.frames[frame - 1].load(Ordering::SeqCst), number, "filled anew under the helper");
                        }
                        shared.result.store(number, Ordering::SeqCst);
                        shared.read.fetch_add(1, Ordering::Relaxed);
                    });
                }
            })
        };
        let display = {
            let shared = shared.clone();
            std::thread::spawn(move || {
                let forget = || shared.result.store(0, Ordering::SeqCst);
                while !shared.over.load(Ordering::Relaxed) {
                    let Some((slot, _)) = shared.buffer.take(&mut consumer) else { continue };
                    let begun = shared.job.take(slot + 1, || 9, &forget, &WAIT) == Taken::Begun;
                    shared.begun.fetch_add(begun as u32, Ordering::Relaxed);
                    let number = shared.frames[slot].load(Ordering::SeqCst);
                    for _ in 0..20 {
                        let result = shared.result.load(Ordering::SeqCst);
                        assert!(result == 0 || result == number, "frame {number}, results of {result}");
                        shared.found.fetch_add((result != 0) as u32, Ordering::Relaxed);
                    }
                    shared.job.finish(&forget, &WAIT);
                    shared.job.arm(9, || shared.buffer.newest().map_or(0, |slot| slot + 1), &forget, &WAIT);
                    std::thread::yield_now();
                }
            })
        };
        // On a busy machine the other two threads hardly get a turn in that many
        // frames: more of them, until each was seen at work.
        let counts = || [&shared.begun, &shared.found, &shared.read].map(|count| count.load(Ordering::Relaxed));
        let all_worked = || counts().iter().all(|&count| count > 20);
        let start = std::time::Instant::now();
        let mut number = 0;
        while number < FRAMES || (!all_worked() && start.elapsed().as_secs() < 60) {
            number += 1;
            let filled = producer.building();
            shared.frames[filled].store(number, Ordering::SeqCst);
            let swap = || {
                let next = shared.buffer.publish(&mut producer, number);
                (filled + 1, next + 1)
            };
            let (to_fill, _) = shared.job.publish(swap, &|| shared.result.store(0, Ordering::SeqCst), &WAIT);
            assert_eq!(to_fill, producer.building() + 1);
            shared.frames[to_fill - 1].store(0, Ordering::SeqCst);
            if number % 8 == 0 {
                std::thread::yield_now();
            }
        }
        shared.over.store(true, Ordering::Relaxed);
        display.join().unwrap();
        helper.join().unwrap();
        assert!(all_worked(), "begun, found, read: {:?}", counts());
    }
}
