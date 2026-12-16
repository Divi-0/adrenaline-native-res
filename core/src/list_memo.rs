//! Lists the game calls again within one walk, taken from their first call.
//!
//! Need for Speed Underground Rivals draws its track from ~90 short lists
//! (one model each: per PRIM ~95 commands that set the whole material) and
//! calls most of them two or three times a frame: at the race start 252 of
//! 340 such calls, more than half of the frame's 64,000 commands. Nothing but
//! the world matrix ever differs between two calls of a list (seven dumps,
//! 2026-12-15), so the second call gives the first one's draws again, with
//! another transform where the object stands elsewhere.
//!
//! What a list's draws and the GE's state after it come from:
//! - its words. An entry holds for one `walk` at most and no longer than to
//!   the next block transfer (`clear`): within a walk the game has no sign
//!   that the GE is past the first call, so it can't have rewritten the list;
//! - the registers it doesn't set before its first PRIM, the matrices, the
//!   loaded palette and the offset: compared at the second call (`repeat`);
//! - its vertices: the first call's copies, in the raw arena for the whole
//!   frame.
//!
//! Which registers a list sets before its first PRIM (`Reads::scan`) is
//! looked up in its words at the second call, so a list called once costs
//! only its entry. Only plain lists are taken (registers, addresses, palette
//! loads, PRIMs, RET): no calls, jumps, matrices, curves or transfers; and
//! only those whose PRIMs the capture thread all wrote itself
//! (`frame_builder`).
//!
//! An entry keeps the registers as they were after the first call as their
//! differences from one set all entries share (`reference`): a whole set is
//! 1 KiB, the differences are the textures' ~15 registers.
//!
//! Only in games that do this (`game_quirks::repeated_lists`).

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::command::{op, Command};
use crate::frame_builder::{FrameBuilder, ListDraws, ListMark};
use crate::ge_state::GeState;
use crate::memory::PspMemory;

/// 0: every call walked; 1: repeated lists taken from their first call; 2:
/// check mode: walked all the same and compared with the first call
/// (`ListStats::differed`). Debug `listmemo`.
pub static MODE: AtomicU32 = AtomicU32::new(1);

/// Whether the game's lists are remembered at all
/// (`game_quirks::repeated_lists`).
pub static WANTED: AtomicBool = AtomicBool::new(false);

pub fn wanted() -> bool {
    WANTED.load(Ordering::Relaxed) && MODE.load(Ordering::Relaxed) != 0
}

/// Lists remembered at a time. NFS's race has 88 to 105 a frame at the start
/// and 142 to 155 in its heaviest places (Nexus East), where a list comes
/// again up to 115 others later. A full memo starts over, so one too small
/// takes hardly any list of the world's second pass from its first.
const ENTRIES: usize = 192;
/// Registers an entry may differ in from the shared set.
const DIFFERENCES: usize = 26;
/// The longest list taken, in words.
const MAX_WORDS: u32 = 4096;
/// `ListMemo::slots`: no entry.
const NONE: u8 = u8::MAX;
/// Twice and more the entries: a list not there is found missing soon.
const SLOTS: usize = 512;

/// Counted per frame for the capture log (`FrameStats::lists`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListStats {
    /// Calls taken from an earlier one, those of them with another world
    /// matrix, and their PRIMs.
    pub repeated: u32,
    pub moved: u32,
    pub prims: u32,
    /// Calls of a remembered list walked again: its state differed, or it is
    /// no list to take.
    pub missed: u32,
    /// Times every entry was forgotten for another shared state.
    pub restarts: u32,
    /// Check mode: calls that came out otherwise than their first.
    pub differed: u32,
}

impl ListStats {
    pub const EMPTY: ListStats = ListStats { repeated: 0, moved: 0, prims: 0, missed: 0, restarts: 0, differed: 0 };
}

/// A set of opcodes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Opcodes([u32; 8]);

impl Opcodes {
    const EMPTY: Opcodes = Opcodes([0; 8]);

    #[inline(always)]
    fn insert(&mut self, opcode: u8) {
        self.0[opcode as usize / 32] |= 1 << (opcode % 32);
    }

    #[inline(always)]
    fn has(&self, opcode: u8) -> bool {
        self.0[opcode as usize / 32] & 1 << (opcode % 32) != 0
    }

    #[inline(always)]
    fn remove(&mut self, opcode: u8) {
        self.0[opcode as usize / 32] &= !(1 << (opcode % 32));
    }

    fn is_empty(&self) -> bool {
        self.0.iter().all(|&bits| bits == 0)
    }

    /// Calls `each` with every opcode of the set.
    #[inline(always)]
    fn for_each(&self, mut each: impl FnMut(u8)) {
        for (index, &bits) in self.0.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                each((32 * index) as u8 + bits.trailing_zeros() as u8);
                bits &= bits - 1;
            }
        }
    }

    fn count(&self) -> u32 {
        self.0.iter().map(|bits| bits.count_ones()).sum()
    }

    fn without(self, other: Opcodes) -> Opcodes {
        Opcodes(core::array::from_fn(|index| self.0[index] & !other.0[index]))
    }
}

/// Commands whose register holds no state a draw is made from: what they do
/// is compared apart (addresses, offset, matrices) or done by the command
/// itself. After a list taken from its first call they stay as they were.
const fn holds_no_state(opcode: u8) -> bool {
    matches!(
        opcode,
        0x00..=0x0F
            | op::OFFSET_ADDRESS
            | op::ORIGIN
            | op::BONE_MATRIX_NUMBER
            | op::BONE_MATRIX_DATA
            | 0x3A..=0x41 // world, view, projection, texgen matrices
            | 0xCB // texture flush
            | 0xCC // texture sync
            | 0xF0..=0xFF
    )
}

/// Commands a remembered list may hold besides its RET.
const fn may_hold(opcode: u8) -> bool {
    match opcode {
        0x00 | op::VERTEX_ADDRESS | op::INDEX_ADDRESS | op::PRIM | 0xCB | 0xCC => true,
        op::TRANSFER_START => false,
        _ => !holds_no_state(opcode),
    }
}

/// The opcodes whose registers hold state (`holds_no_state`), a byte for
/// eight registers: bit n for the n-th.
static HOLD_STATE: [u8; 32] = {
    let mut table = [0; 32];
    let mut opcode = 0;
    while opcode < 256 {
        if !holds_no_state(opcode as u8) {
            table[opcode / 8] |= 1 << (opcode % 8);
        }
        opcode += 1;
    }
    table
};

/// What a list's words say about where its draws' state comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reads {
    NotScanned,
    /// No list to take (`may_hold`), or it sets registers its first draw
    /// took from the caller.
    Unfit,
    /// The opcodes it sets before anything in it reads them.
    Scanned { set_first: Opcodes },
}

impl core::fmt::Debug for Opcodes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries((0..=255u8).filter(|&opcode| self.has(opcode))).finish()
    }
}

/// A list's words followed one by one, up to its first PRIM (`Reads::scan`).
struct Scan {
    set: Opcodes,
    /// Set, but read before: the first call took the caller's.
    read_first: Opcodes,
    drawn: bool,
}

impl Scan {
    /// Takes the next word; false: no list to take.
    fn take(&mut self, word: u32) -> bool {
        let opcode = Command(word).opcode();
        match opcode {
            op::VERTEX_ADDRESS | op::INDEX_ADDRESS if !self.set.has(op::BASE) => self.read_first.insert(op::BASE),
            op::CLUT_LOAD => {
                for address in [op::CLUT_ADDRESS, op::CLUT_ADDRESS_UPPER] {
                    if !self.set.has(address) {
                        self.read_first.insert(address);
                    }
                }
            }
            op::PRIM => self.drawn = true,
            _ => {}
        }
        self.set.insert(opcode);
        may_hold(opcode)
    }
}

impl Reads {
    /// Follows the list's words from `start` to its RET at `end`.
    fn scan(memory: &mut impl PspMemory, start: u32, end: u32) -> Reads {
        let mut scan = Scan { set: Opcodes::EMPTY, read_first: Opcodes::EMPTY, drawn: false };
        // After the first PRIM: 1 for every opcode the list set before it
        // (or that sets nothing). The PRIMs then on read what the list set,
        // the same at every call, if it sets nothing new.
        let mut known = [0u8; 256];
        let mut at = start;
        while at < end {
            // Read as the walk reads it: a block's words at once, else (no
            // block cache) one by one.
            let block_rest = crate::block_cache::BLOCK_SIZE - at % crate::block_cache::BLOCK_SIZE;
            let mut count = (block_rest.min(end - at) / 4) as usize;
            let mut one = [0u32];
            let words = match memory.borrow_words(at, count) {
                Some(words) => words,
                None => {
                    let Some(word) = memory.read_u32(at) else {
                        return Reads::Unfit;
                    };
                    one[0] = word;
                    count = 1;
                    &one
                }
            };
            let mut rest = words;
            while let Some((&word, after)) = rest.split_first().filter(|_| !scan.drawn) {
                if !scan.take(word) {
                    return Reads::Unfit;
                }
                rest = after;
                if scan.drawn {
                    scan.set.for_each(|opcode| known[opcode as usize] = 1);
                    for opcode in [0x00, 0xCB, 0xCC] {
                        known[opcode] = 1;
                    }
                }
            }
            if rest.iter().fold(1, |all, &word| all & known[Command(word).opcode() as usize]) == 0 {
                return Reads::Unfit;
            }
            at += 4 * count as u32;
        }
        if !scan.drawn || !scan.set.has(op::VERTEX_ADDRESS) {
            return Reads::Unfit;
        }
        Reads::Scanned { set_first: scan.set.without(scan.read_first) }
    }
}

/// A list's first call.
#[derive(Clone, Copy)]
struct Entry {
    /// Where the list starts and its RET lies.
    start: u32,
    end: u32,
    /// The offset it was called with.
    offset: u32,
    /// Where the next draw would read after it; the index address only if
    /// the list moved it.
    vertex_address: u32,
    index_address: u32,
    index_moved: bool,
    /// Registers after it that differ from `ListMemo::reference`, as commands.
    difference_count: u8,
    differences: [u32; DIFFERENCES],
    world: [f32; 12],
    /// The palette loaded after it.
    palette: (u32, u32),
    draws: ListDraws,
    prims: u32,
    vertices: u32,
    reads: Reads,
}

impl Entry {
    fn differences(&self) -> &[u32] {
        &self.differences[..(self.difference_count as usize).min(DIFFERENCES)]
    }

    const EMPTY: Entry = Entry {
        start: 0,
        end: 0,
        offset: 0,
        vertex_address: 0,
        index_address: 0,
        index_moved: false,
        difference_count: 0,
        differences: [0; DIFFERENCES],
        world: [0.0; 12],
        palette: (0, 0),
        draws: ListDraws::EMPTY,
        prims: 0,
        vertices: 0,
        reads: Reads::NotScanned,
    };
}

/// The list being walked, if it may become an entry.
#[derive(Clone, Copy)]
struct Open {
    start: u32,
    mark: ListMark,
    /// `FrameStats::draws`, `vertices` before it.
    prims: u32,
    vertices: u32,
    index_address: u32,
    /// Check mode: the entry it should come out as.
    expected: Option<u8>,
}

/// What `enter` and `returned` work with, the recorder's.
pub struct Walked<'a> {
    pub ge: &'a mut GeState,
    pub builder: &'a mut FrameBuilder,
    pub stream: &'a mut crate::draw_stream::DrawStream,
    pub frame: *mut crate::frame::Frame,
    pub palette: &'a mut crate::recorder::LoadedPalette,
    pub stats: &'a mut crate::stats::FrameStats,
}

/// The lists of the walk so far (~50 KiB; made once outside the capture).
pub struct ListMemo {
    /// The registers entries are kept as differences from, and the view,
    /// projection and texgen matrices and the bones' change number all
    /// entries had.
    reference: [u32; 256],
    view: [f32; 12],
    projection: [f32; 16],
    texgen: [f32; 12],
    bones: u32,
    /// Entries in use; 0: `reference` holds nothing either.
    count: usize,
    open: Option<Open>,
    /// Entry numbers by address (`slot_of`), open addressing.
    slots: [u8; SLOTS],
    entries: [Entry; ENTRIES],
}

#[inline]
fn slot_of(address: u32) -> usize {
    // Lists start at multiples of 64 bytes.
    ((address >> 6) ^ (address >> 14)) as usize % SLOTS
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// The state registers (`holds_no_state`) that are others in `a` than in `b`.
#[inline(always)]
fn differing(a: &[u32; 256], b: &[u32; 256]) -> Opcodes {
    let mut differing = Opcodes::EMPTY;
    for (block, (a, b)) in a.chunks_exact(8).zip(b.chunks_exact(8)).enumerate() {
        // Eight at a time: nearly all are the same.
        if a.iter().zip(b).fold(0, |bits, (a, b)| bits | (a ^ b)) == 0 {
            continue;
        }
        let mut bits = 0;
        for (offset, (a, b)) in a.iter().zip(b).enumerate() {
            bits |= ((a != b) as u32) << offset;
        }
        differing.0[block / 4] |= (bits & HOLD_STATE[block] as u32) << (8 * (block % 4));
    }
    differing
}

impl ListMemo {
    /// Makes an empty memo at `place`.
    ///
    /// # Safety
    /// `place` must point to `size_of::<ListMemo>()` zeroed, writable,
    /// aligned bytes, used by nobody else.
    pub unsafe fn init_zeroed(place: *mut ListMemo) {
        // Entries past `count` are never read. Not made as a whole: it would
        // be built on the stack first.
        unsafe {
            core::ptr::addr_of_mut!((*place).count).write(0);
            core::ptr::addr_of_mut!((*place).open).write(None);
            core::ptr::addr_of_mut!((*place).slots).write([NONE; SLOTS]);
            for index in 0..ENTRIES {
                core::ptr::addr_of_mut!((*place).entries[index]).write(Entry::EMPTY);
            }
        }
    }

    /// A memo on the heap, never freed (tests).
    #[cfg(test)]
    pub fn boxed() -> &'static mut ListMemo {
        let layout = std::alloc::Layout::new::<ListMemo>();
        // Safe: zeroed memory of the right size, made by `init_zeroed`.
        unsafe {
            let place = std::alloc::alloc_zeroed(layout) as *mut ListMemo;
            ListMemo::init_zeroed(place);
            &mut *place
        }
    }

    /// Forgets every list: a new walk, or memory may have changed.
    pub fn clear(&mut self) {
        self.open = None;
        if self.count > 0 {
            self.count = 0;
            self.slots = [NONE; SLOTS];
        }
    }

    fn find(&self, address: u32) -> Option<usize> {
        let mut slot = slot_of(address);
        while self.slots[slot] != NONE {
            let index = self.slots[slot] as usize;
            if self.entries[index].start == address {
                return Some(index);
            }
            slot = (slot + 1) % SLOTS;
        }
        None
    }

    /// The state registers that are others in `registers` than they were
    /// after entry `index`'s call. (Both are kept as what differs from
    /// `reference`: what differs there in neither is the same.)
    fn changed_since(&self, index: usize, registers: &[u32; 256]) -> Opcodes {
        let mut changed = differing(registers, &self.reference);
        for &difference in self.entries[index].differences() {
            let opcode = Command(difference).opcode();
            if registers[opcode as usize] == Command(difference).data() {
                changed.remove(opcode);
            } else {
                changed.insert(opcode);
            }
        }
        changed
    }

    /// Whether the view, projection, texgen and bone matrices are the ones
    /// all entries had.
    fn same_camera(&self, ge: &GeState) -> bool {
        self.bones == ge.bone_generation()
            && same_bits(&self.view, &ge.matrices.view)
            && same_bits(&self.projection, &ge.matrices.projection)
            && same_bits(&self.texgen, &ge.matrices.texgen)
    }

    /// The list at `start` (physical) is called: true if its draws were
    /// taken from an earlier call and the GE's state is as after it, so the
    /// walk goes on behind the CALL. Else the list is to be walked.
    pub fn enter(&mut self, start: u32, walked: &mut Walked, memory: &mut impl PspMemory) -> bool {
        // (A list that calls another one is never remembered.)
        self.open = None;
        let check = MODE.load(Ordering::Relaxed) == 2;
        let mut expected = None;
        if let Some(index) = self.find(start) {
            match self.repeat(index, check, walked, memory) {
                Some(moved) => {
                    let lists = &mut walked.stats.lists;
                    lists.repeated += 1;
                    lists.moved += moved as u32;
                    lists.prims += self.entries[index].prims;
                    if !check {
                        return true;
                    }
                    expected = Some(index as u8);
                }
                None => walked.stats.lists.missed += 1,
            }
        }
        if let Some(mark) = walked.builder.list_mark() {
            self.open = Some(Open {
                start,
                mark,
                prims: walked.stats.draws,
                vertices: walked.stats.vertices,
                index_address: walked.ge.index_address,
                expected,
            });
        }
        false
    }

    /// Repeats entry `index` if the state it depends on is the same:
    /// whether the world matrix was another. `None`: it is to be walked
    /// (nothing changed). `check`: nothing is changed in either case.
    fn repeat(&mut self, index: usize, check: bool, walked: &mut Walked, memory: &mut impl PspMemory) -> Option<bool> {
        let entry = &mut self.entries[index];
        if entry.reads == Reads::NotScanned {
            entry.reads = Reads::scan(memory, entry.start, entry.end);
        }
        let Reads::Scanned { set_first } = entry.reads else {
            return None;
        };
        let entry = &self.entries[index];
        let ge = &*walked.ge;
        if entry.offset != ge.offset || !self.same_camera(ge) || !(set_first.has(op::CLUT_LOAD) || entry.palette == walked.palette.key()) {
            return None;
        }
        // Registers that are others now than after the first call: the list
        // must set them before it reads them. (One it never sets is the same
        // after it as before.)
        let changed = self.changed_since(index, ge.registers());
        if !changed.without(set_first).is_empty() {
            return None;
        }
        let moved = !same_bits(&entry.world, &ge.matrices.world);
        let world = moved.then(|| crate::transform::rows_of_4x3(&ge.matrices.world));
        if check {
            return Some(moved);
        }
        if !walked.builder.repeat_draws(walked.frame, walked.stream, &entry.draws, world, entry.prims) {
            return None;
        }
        // From here on the state after the list.
        let ge = &mut *walked.ge;
        let reference = &self.reference;
        let mut back = changed;
        for &difference in entry.differences() {
            if back.has(Command(difference).opcode()) {
                back.remove(Command(difference).opcode());
                ge.set_register(Command(difference));
            }
        }
        back.for_each(|opcode| ge.set_register(Command((opcode as u32) << 24 | reference[opcode as usize])));
        ge.vertex_address = entry.vertex_address;
        if entry.index_moved {
            ge.index_address = entry.index_address;
        }
        walked.palette.load_again(entry.palette);
        walked.stats.draws += entry.prims;
        walked.stats.vertices += entry.vertices;
        Some(moved)
    }

    /// The RET at `end` (physical) was just run. The list that ends is
    /// remembered if it is the one `enter` saw last.
    pub fn returned(&mut self, end: u32, walked: &mut Walked) {
        let Some(open) = self.open.take() else {
            return;
        };
        let prims = walked.stats.draws - open.prims;
        if prims == 0 || end <= open.start || end - open.start > 4 * MAX_WORDS {
            return;
        }
        let Some(draws) = walked.builder.list_draws(&open.mark, prims) else {
            return;
        };
        if let Some(expected) = open.expected {
            walked.stats.lists.differed += !self.came_out_as(expected as usize, &draws, walked) as u32;
        }
        let ge = &*walked.ge;
        let known = self.find(open.start);
        let shared = (self.count > 0 && self.same_camera(ge)).then(|| differing(ge.registers(), &self.reference));
        let shared = shared.filter(|differences| differences.count() as usize <= DIFFERENCES);
        let (index, differences) = match (shared, known) {
            (Some(differences), Some(index)) => (index, differences),
            (Some(differences), None) if self.count < ENTRIES => (self.add_slot(open.start), differences),
            // Another camera or too many other registers: this list's state
            // is what the next ones are compared with. A full memo starts
            // over the same way.
            _ => {
                walked.stats.lists.restarts += (self.count > 0) as u32;
                self.clear();
                self.reference = *ge.registers();
                self.view = ge.matrices.view;
                self.projection = ge.matrices.projection;
                self.texgen = ge.matrices.texgen;
                self.bones = ge.bone_generation();
                (self.add_slot(open.start), Opcodes::EMPTY)
            }
        };
        let entry = &mut self.entries[index];
        // Scanned once, its words are the same for the whole walk.
        if known != Some(index) || entry.end != end {
            entry.reads = Reads::NotScanned;
        }
        // Field by field, in place: an entry is ~250 bytes.
        entry.start = open.start;
        entry.end = end;
        entry.offset = ge.offset;
        entry.vertex_address = ge.vertex_address;
        entry.index_address = ge.index_address;
        entry.index_moved = ge.index_address != open.index_address;
        let mut count = 0;
        differences.for_each(|opcode| {
            if let Some(difference) = entry.differences.get_mut(count) {
                *difference = (opcode as u32) << 24 | ge.register(opcode);
                count += 1;
            }
        });
        entry.difference_count = count as u8;
        entry.world = ge.matrices.world;
        entry.palette = walked.palette.key();
        entry.draws = draws;
        entry.prims = prims;
        entry.vertices = walked.stats.vertices - open.vertices;
    }

    /// A new entry's number, its address noted (the caller checked the room).
    fn add_slot(&mut self, address: u32) -> usize {
        let index = self.count;
        self.count += 1;
        let mut slot = slot_of(address);
        while self.slots[slot] != NONE {
            slot = (slot + 1) % SLOTS;
        }
        self.slots[slot] = index as u8;
        // `find` reads it before `returned` writes the whole entry.
        self.entries[index].start = address;
        index
    }

    /// Check mode: whether the list just walked left the state and the draws
    /// that entry `index` would have given.
    fn came_out_as(&self, index: usize, draws: &ListDraws, walked: &Walked) -> bool {
        let entry = &self.entries[index];
        let ge = &*walked.ge;
        self.changed_since(index, ge.registers()).is_empty()
            && ge.vertex_address == entry.vertex_address
            && (!entry.index_moved || ge.index_address == entry.index_address)
            && walked.palette.key() == entry.palette
            && walked.builder.same_list_draws(walked.frame, &entry.draws, draws, &ge.matrices.world)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::test_memory::TestMemory;

    fn word(opcode: u8, data: u32) -> u32 {
        (opcode as u32) << 24 | data
    }

    fn scan(words: &[u32]) -> Reads {
        const START: u32 = 0x0890_0000;
        let mut memory = TestMemory::default();
        for (index, &word) in words.iter().enumerate() {
            memory.write(START + 4 * index as u32, &[word]);
        }
        Reads::scan(&mut memory, START, START + 4 * words.len() as u32)
    }

    fn set_first(words: &[u32]) -> Option<Opcodes> {
        match scan(words) {
            Reads::Scanned { set_first } => Some(set_first),
            _ => None,
        }
    }

    #[test]
    fn a_register_counts_as_the_lists_own_only_if_set_before_it_is_read() {
        let base = word(op::BASE, 0x08_0000);
        let vertices = word(op::VERTEX_ADDRESS, 0x1000);
        let prim = word(op::PRIM, 4 << 16 | 4);
        let own = set_first(&[base, vertices, word(op::ALPHA_TEST, 5), prim]).expect("a plain list");
        assert!(own.has(op::BASE) && own.has(op::ALPHA_TEST) && !own.has(op::BLEND_MODE));
        // The address was made with the caller's BASE.
        let own = set_first(&[vertices, base, prim]).expect("a plain list");
        assert!(!own.has(op::BASE));
        // So is the palette's with the caller's address.
        let load = word(op::CLUT_LOAD, 2);
        let own = set_first(&[base, vertices, load, word(op::CLUT_ADDRESS, 0x40), prim]).expect("a plain list");
        assert!(!own.has(op::CLUT_ADDRESS) && own.has(op::CLUT_LOAD));
        let own = set_first(&[base, vertices, word(op::CLUT_ADDRESS, 0x40), word(op::CLUT_ADDRESS_UPPER, 0), load, prim]).expect("a plain list");
        assert!(own.has(op::CLUT_ADDRESS) && own.has(op::CLUT_ADDRESS_UPPER));
    }

    #[test]
    fn lists_that_do_more_than_set_and_draw_are_not_taken() {
        let base = word(op::BASE, 0x08_0000);
        let vertices = word(op::VERTEX_ADDRESS, 0x1000);
        let prim = word(op::PRIM, 4 << 16 | 4);
        assert!(set_first(&[base, vertices, prim, vertices, prim]).is_some());
        assert_eq!(scan(&[base, vertices]), Reads::Unfit, "draws nothing");
        assert_eq!(scan(&[base, prim]), Reads::Unfit, "goes on in the caller's vertices");
        assert_eq!(scan(&[base, vertices, prim, word(op::ALPHA_TEST, 5), prim]), Reads::Unfit, "its first PRIM took the caller's alpha test");
        for other in [op::CALL, op::JUMP, op::SIGNAL, op::WORLD_MATRIX_DATA, op::BONE_MATRIX_DATA, op::BEZIER, op::SPLINE, op::TRANSFER_START, op::ORIGIN, op::OFFSET_ADDRESS] {
            assert_eq!(scan(&[base, vertices, word(other, 0), prim]), Reads::Unfit, "opcode {other:02x}");
            assert_eq!(scan(&[base, vertices, prim, word(other, 0)]), Reads::Unfit, "opcode {other:02x} after the draw");
        }
    }
}
