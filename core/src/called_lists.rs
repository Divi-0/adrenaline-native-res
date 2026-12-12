//! Short display lists the game calls from its own stack.
//!
//! A game may build a list of a command or two in a local variable and CALL
//! it from the frame's list (sceGuStart(GU_CALL, local), sceGuCallList).
//! The variable's stack is free again once the function returns, right after
//! the list was handed to the GE. The PSP's GE reads the words within
//! microseconds; our walk follows the list whenever the capture thread gets
//! to it, up to a frame later, and then found the game's later stack there.
//! Need for Speed Underground Rivals does this in every frame of its title,
//! menu and races (depth clamp on, RET, at 0x09F7F294, the 28th
//! command): ~3 % of the race's frames ran off through leftover floats and
//! pointers for 500,000 commands (~61 ms, nothing drawn, the picture held).
//!
//! So the PSP plugin looks for such calls itself ([`ListScan`]), in the
//! game's thread, when the game lets the GE run the commands (the variable
//! is still live), and sends the words along (`EVENT_CALLED_LIST`) before
//! the list's own event. The walk takes them at the CALL instead of what
//! the stack holds by then ([`crate::ge_writes::Overlaid`]).

use crate::command::{op, Command};
use core::sync::atomic::{AtomicBool, Ordering};

/// Debug switch `calledlists` (1, the default): the walk takes the words the
/// plugin sent. 0: it reads them from the stack, as before 2026-12-12.
pub static CALLED_LISTS: AtomicBool = AtomicBool::new(true);

pub fn enabled() -> bool {
    CALLED_LISTS.load(Ordering::Relaxed)
}

/// The most words of a called list sent, its RET included (what fits an
/// event next to the address).
pub const CALLED_WORDS: usize = 3;

/// How many commands of a list the plugin follows at most: it runs in the
/// game's thread and reads uncached memory. NFS's call is the 28th.
pub const SCAN_COMMANDS: u32 = 64;

/// How many calls deep the plugin follows a list.
const SCAN_DEPTH: usize = 4;

/// User memory the plugin may read (physical), as its other reads of the
/// game's pointers.
fn is_user_memory(address: u32) -> bool {
    address % 4 == 0 && (0x0880_0000..0x0A00_0000).contains(&address)
}

/// A called list: its physical address and its words up to the RET (zeros
/// after it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CalledList {
    pub address: u32,
    pub words: [u32; CALLED_WORDS],
}

/// Where the plugin is in the list it follows (the newest one enqueued).
/// Nothing here may panic or index with a bounds check: it runs on the PSP.
#[derive(Clone, Copy)]
pub struct ListScan {
    queue: i32,
    pc: u32,
    base: u32,
    offset: u32,
    /// Commands it may still follow; 0 = done.
    left: u32,
    depth: usize,
    /// Return address and offset of each CALL.
    returns: [(u32, u32); SCAN_DEPTH],
}

impl ListScan {
    pub const fn new() -> ListScan {
        ListScan { queue: 0, pc: 0, base: 0, offset: 0, left: 0, depth: 0, returns: [(0, 0); SCAN_DEPTH] }
    }

    /// A list just enqueued as `queue` at `list`.
    pub fn start(&mut self, queue: i32, list: u32) {
        let left = if queue < 0 { 0 } else { SCAN_COMMANDS };
        *self = ListScan { queue, pc: list & 0x0FFF_FFFC, left, ..ListScan::new() };
    }

    /// The GE may now run list `queue` up to `stall` (0 = to its end):
    /// follows it there and gives `found` each called list that lies in
    /// `stack` (the calling thread's, physical start and end) and ends
    /// within `CALLED_WORDS`. `read`: a word of user memory as the GE sees it.
    pub fn run(&mut self, queue: i32, stall: u32, stack: (u32, u32), read: impl Fn(u32) -> u32, mut found: impl FnMut(CalledList)) {
        if queue != self.queue {
            return;
        }
        let stall = stall & 0x0FFF_FFFC;
        while self.left > 0 {
            if stall != 0 && self.pc == stall {
                return; // on from here at the next stall update
            }
            if !is_user_memory(self.pc) {
                break;
            }
            self.left -= 1;
            let command = Command(read(self.pc));
            let target = || {
                let base = (self.base & 0x000F_0000) << 8;
                (base | (command.data() & !3)).wrapping_add(self.offset) & 0x0FFF_FFFF
            };
            let mut next = self.pc.wrapping_add(4);
            match command.opcode() {
                op::BASE => self.base = command.data(),
                op::OFFSET_ADDRESS => self.offset = command.data() << 8,
                op::ORIGIN => self.offset = self.pc,
                op::JUMP => next = target(),
                op::CALL => {
                    let target = target();
                    if target >= stack.0 && target < stack.1 && is_user_memory(target) {
                        if let Some(list) = called_list(target, &read) {
                            found(list);
                        }
                    }
                    let Some(slot) = self.returns.get_mut(self.depth) else { break };
                    *slot = (next, self.offset);
                    self.depth += 1;
                    next = target;
                }
                op::RET => {
                    let Some(&(address, offset)) = self.returns.get(self.depth.wrapping_sub(1)) else { break };
                    self.depth -= 1;
                    self.offset = offset;
                    next = address;
                }
                // The list's end, or a signal that may go anywhere.
                op::END | op::FINISH | op::SIGNAL => break,
                _ => {}
            }
            self.pc = next;
        }
        self.left = 0;
    }
}

impl Default for ListScan {
    fn default() -> Self {
        ListScan::new()
    }
}

/// The list at `address` if it ends with a RET within `CALLED_WORDS`.
fn called_list(address: u32, read: &impl Fn(u32) -> u32) -> Option<CalledList> {
    let mut list = CalledList { address, ..CalledList::default() };
    let mut at = address;
    for word in list.words.iter_mut() {
        if !is_user_memory(at) {
            return None;
        }
        *word = read(at);
        if Command(*word).opcode() == op::RET {
            return Some(list);
        }
        at += 4;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const STACK: (u32, u32) = (0x09F4_0000, 0x09F8_0000);

    /// NFS's race frame (2026-12-12, dump f05): the enqueued list, the frame's
    /// list up to the call into the stack, the two called lists.
    fn nfs() -> HashMap<u32, u32> {
        let mut words = HashMap::new();
        let mut put = |address: u32, list: &[u32]| {
            for (index, &word) in list.iter().enumerate() {
                words.insert(address + 4 * index as u32, word);
            }
        };
        put(0x08B3_1080, &[0, 0, 0x1008_0000, 0x0ACE_B7C0, 0x0F00_0000, 0x0C00_0000]);
        let mut frame = [0u32; 23];
        frame[14] = 0x1008_0000;
        frame[15] = 0x0AAE_6800;
        frame[20] = 0x1009_0000;
        frame[21] = 0x0AF7_F294;
        frame[22] = 0x1F00_0000;
        put(0x08CE_B7C0, &frame);
        put(0x08AE_6800, &[0x1D00_0001, 0x0B00_0000]);
        put(0x09F7_F294, &[0x1C00_0001, 0x0B00_0000, 0x4090_0002]);
        words
    }

    fn run(scan: &mut ListScan, words: &HashMap<u32, u32>, queue: i32, stall: u32) -> Vec<CalledList> {
        let mut found = Vec::new();
        scan.run(queue, stall, STACK, |address| words.get(&address).copied().unwrap_or(0), |list| found.push(list));
        found
    }

    #[test]
    fn a_call_into_the_callers_stack_is_found_when_the_list_is_released() {
        let words = nfs();
        let mut scan = ListScan::new();
        scan.start(7, 0x48B3_1080); // uncached pointer, as the game passes it
        assert_eq!(run(&mut scan, &words, 7, 0x48B3_1080), [], "stalled at its start");
        assert_eq!(run(&mut scan, &words, 9, 0), [], "another list");
        let found = run(&mut scan, &words, 7, 0x48B3_1090);
        assert_eq!(found, [CalledList { address: 0x09F7_F294, words: [0x1C00_0001, 0x0B00_0000, 0] }]);
        assert_eq!(run(&mut scan, &words, 7, 0x48B3_1098), [], "sent once");
    }

    #[test]
    fn lists_in_the_games_own_buffers_are_not_sent() {
        // Their memory keeps until the GE is done; only the stack's doesn't.
        let mut words = nfs();
        words.insert(0x08CE_B7C0 + 4 * 20, 0x1008_0000);
        words.insert(0x08CE_B7C0 + 4 * 21, 0x0AAE_6800);
        let mut scan = ListScan::new();
        scan.start(7, 0x08B3_1080);
        assert_eq!(run(&mut scan, &words, 7, 0), []);
    }

    #[test]
    fn a_longer_list_on_the_stack_is_not_sent() {
        let mut words = nfs();
        for index in 0..CALLED_WORDS as u32 {
            words.insert(0x09F7_F294 + 4 * index, 0x1C00_0001);
        }
        let mut scan = ListScan::new();
        scan.start(7, 0x08B3_1080);
        assert_eq!(run(&mut scan, &words, 7, 0), []);
    }

    #[test]
    fn the_scan_ends_whatever_the_list_holds() {
        // A jump onto itself, a RET without a CALL, calls without end.
        for list in [&[0x1008_0000u32, 0x0890_0004][..], &[0x0B00_0000], &[0x1008_0000, 0x0A90_0004]] {
            let words: HashMap<u32, u32> =
                list.iter().enumerate().map(|(index, &word)| (0x0890_0000 + 4 * index as u32, word)).collect();
            let mut scan = ListScan::new();
            scan.start(1, 0x0890_0000);
            assert_eq!(run(&mut scan, &words, 1, 0), []);
            assert_eq!(scan.left, 0);
        }
        let mut scan = ListScan::new();
        scan.start(-1, 0x0890_0000); // the enqueue failed
        assert_eq!(scan.left, 0);
    }
}
