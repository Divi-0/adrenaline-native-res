//! PSP memory read in blocks through a small cache.
//!
//! The Vita maps PSP RAM uncached, so reading it word by word is very slow
//! (the capture thread needed ~15 ms per frame for Final Fantasy's menu).
//! Instead each block is copied once into a cache of normal memory and read
//! from there, a line (`LINE_SIZE`) at a time as it is needed: copying from
//! uncached PSP RAM costs per byte (~9 us per KiB on the Vita, 2026-11-05),
//! so how much a frame copies matters.
//!
//! The cached blocks live in a `BlockStore`, apart from the `BlockCache`
//! that reads through it: a cache is made for every capture event (with the
//! source of that moment) and empties the store, the store itself is kept
//! (the capture thread's is ~130 KiB, more than its stack: on the Vita it
//! lies in the capture's phycont block).
//!
//! Blocks whose source can tell that they did not change (the PSP
//! plugin's VRAM copy, stamped per 1 KiB block when it writes changed bytes:
//! `BlockSource::kept_unchanged`) stay in the store from one cache to the
//! next: MHF's quest reads its model sub-lists and index buffers, ~128 KiB a
//! frame, from VRAM that never changes, and copying them out of uncached PSP
//! memory again every frame cost the walk ~1.1 ms.
//!
//! The cache lives here rather than in the Vita crate so the PC replay tool
//! runs the very same code: `replay --bench` then measures the capture as
//! the Vita runs it and counts the block copies it would make.

use crate::memory::{self, KeptFill, PspMemory};

/// Bytes per block. Frame dumps record memory in blocks of this size too.
pub const BLOCK_SIZE: u32 = 1024;
pub const BLOCK_WORDS: usize = BLOCK_SIZE as usize / 4;

/// Blocks in the capture thread's store. MHF's intro frame reads ~250 KiB
/// of display lists and indices, scattered over VRAM and RAM, much of it
/// more than once (sub-lists called again, index buffers of models drawn
/// several times): with 16 blocks the capture thread copied 409 KiB per
/// frame out of uncached memory, with 128 blocks 266 KiB (256: 253 KiB;
/// PC replay of tests/dumps/mhf_ULES00318/intro.bin with the copier, 2026-11-19).
/// 512 since blocks are kept from frame to frame (`BlockSource::
/// kept_unchanged`): MHF's quest reads ~280 VRAM blocks a frame (sub-lists
/// and index buffers). The store shares the capture's phycont block, which
/// had the room (the Vita crate's `CAPTURE_BLOCK_BYTES`, whole MiB).
pub const CAPTURE_BLOCKS: usize = 512;

/// Blocks in a store that lives on a thread's stack or in the module's data
/// (main memory, which is short).
pub const SMALL_BLOCKS: usize = 16;

/// Slots per set: a block can only be in one of the `WAYS` slots of its set
/// (picked by its address), so finding it compares four addresses however
/// big the store is.
const WAYS: usize = 4;

/// A cached block is filled a line at a time, as it is read: copying from
/// uncached PSP RAM costs per byte (~9 us per KiB on the Vita), and of the
/// blocks MTX's race reads (lists, small sub-lists scattered over memory,
/// index buffers) at most 60% of the lines are read.
pub const LINE_SIZE: u32 = 256;
pub const LINE_WORDS: usize = LINE_SIZE as usize / 4;
const LINES_PER_BLOCK: usize = (BLOCK_SIZE / LINE_SIZE) as usize;
const ALL_LINES: u8 = (1 << LINES_PER_BLOCK) - 1;

/// `read_words` reads a piece of an uncached block of at least this many
/// bytes straight from the source, without caching the whole block:
/// palettes and vertex buffers are read once, and a whole 1 KiB block from
/// uncached PSP RAM costs ~8 us on the Vita whatever part of it is needed
/// (MTX's race: ~580 palette loads of ~360 bytes each copied whole blocks).
/// Smaller reads (FF1's rectangles, a few words each, many per block) still
/// go through the cache.
pub const DIRECT_READ_MIN_BYTES: usize = 256;

/// Where the cache gets blocks from.
pub trait BlockSource {
    /// Copies the block at physical, block-aligned `address` into `out`.
    /// False if that memory isn't mapped; `out` must then be left as it is
    /// (it may hold another cached block).
    fn copy_block(&mut self, address: u32, out: &mut [u32; BLOCK_WORDS]) -> bool;

    /// `PspMemory::walk_should_stop`, for the cache's walk. Default: never.
    #[inline]
    fn walk_should_stop(&mut self) -> bool {
        false
    }

    /// `PspMemory::walk_should_stop_now`, for the cache's walk. Default:
    /// `walk_should_stop`.
    #[inline]
    fn walk_should_stop_now(&mut self) -> bool {
        self.walk_should_stop()
    }

    /// Copies `out.len()` words at physical, word-aligned `address` (all in
    /// one block) straight into `out`, if this source can (see
    /// `DIRECT_READ_MIN_BYTES`; also used for single lines). False: the
    /// whole block is copied with `copy_block` instead (e.g. while a dump
    /// runs: the dump records whole blocks).
    fn copy_words(&mut self, _address: u32, _out: &mut [u32]) -> bool {
        false
    }

    /// `PspMemory::defer` for this source. Default: false.
    fn defer(&mut self, _address: u32, _bytes: u32) -> bool {
        false
    }

    /// `PspMemory::defer_exact` for this source. Default: `defer`.
    fn defer_exact(&mut self, address: u32, bytes: u32) -> bool {
        self.defer(address, bytes)
    }
    /// The words at physical, word-aligned `address + 4 * positions[i]`
    /// into `out[i]`, read straight from the source (`PspMemory::read_samples`;
    /// the palette store's samples), if this source can. False: they are
    /// read through the cache instead. Default: each word with `copy_words`
    /// (the dumps; the Vita reads them with single loads).
    fn read_samples(&mut self, address: u32, positions: &[usize], out: &mut [u32]) -> bool {
        positions
            .iter()
            .zip(out.iter_mut())
            .all(|(&position, word)| self.copy_words(address + 4 * position as u32, core::slice::from_mut(word)))
    }

    /// Whether this source keeps blocks at all (the methods below): sources
    /// that don't get none of the code for it (main memory is short).
    const KEEPS: bool = false;

    /// Whether blocks may stay in the store for later caches, asked when a
    /// cache starts: `Some(clocks)`, the source's change clocks now (noted
    /// for the blocks filled from here on, before any of their bytes is
    /// read), or None: nothing is kept, every block is read again (the
    /// default: dumps, the replay).
    fn keep_clocks(&mut self) -> Option<KeepClocks> {
        None
    }

    /// Whether the block at `address` is one that can be kept (asked only
    /// while `keep_clocks` gave clocks). Default: none.
    fn may_keep(&self, _address: u32) -> bool {
        false
    }

    /// A kept block's first use in a cache: true if the block at `address`,
    /// whose bytes were read after its clocks showed `filled`, still holds
    /// the same bytes in the source and may be read now (as a read from the
    /// source now would be allowed). False: it is read again.
    fn kept_unchanged(&mut self, _address: u32, _filled: KeepClocks) -> bool {
        false
    }

    /// Check mode: compare each kept block found unchanged with a fresh
    /// read of its lines (`kept_checked` gets the answer).
    fn check_kept(&self) -> bool {
        false
    }

    /// Check mode's answer for one kept block: whether its lines differed
    /// from the source's (they are then replaced by the fresh ones).
    fn kept_checked(&mut self, _address: u32, _filled: KeepClocks, _differed: bool) {}
}

/// A source's change clocks (`BlockSource::keep_clocks`): `epoch` changes
/// when the source may have changed without stamping (everything kept is
/// dropped); `copy` and `added` are the clocks its stamps count in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeepClocks {
    pub epoch: u32,
    pub copy: u16,
    pub added: u16,
}

/// No block starts here (blocks are `BLOCK_SIZE`-aligned): a slot holding
/// nothing.
const EMPTY: u32 = u32::MAX;

/// The blocks' words, on cache-line boundaries (64 bytes): a line copied in
/// or out touches no more cache lines than it needs, however the fields
/// before it change.
#[repr(C, align(64))]
struct Blocks<const BLOCKS: usize>([[u32; BLOCK_WORDS]; BLOCKS]);

/// The blocks a `BlockCache` holds: `BLOCKS` slots in sets of `WAYS`, the
/// set picked by the block's address, the least recently used slot of the
/// set replaced. Kept from one cache to the next; each cache empties it
/// first, all but the blocks its source lets it keep (`may_keep`). All
/// zeros (zeroed memory) is a store too.
pub struct BlockStore<const BLOCKS: usize> {
    /// The block address each slot holds, or `EMPTY`.
    addresses: [u32; BLOCKS],
    /// Which lines (`LINE_SIZE`) of each slot's block are filled.
    lines: [u8; BLOCKS],
    /// When each slot was last used (`clock`): the set's oldest is replaced.
    last_used: [u32; BLOCKS],
    clock: u32,
    /// Slots that stay for the next cache (`BlockSource::may_keep`).
    keepable: [bool; BLOCKS],
    /// The source's clocks before each slot's first line was read.
    filled: [KeepClocks; BLOCKS],
    /// The cache (`generation`) that last checked or filled each slot: a
    /// kept slot from an older one is checked at its first use.
    checked: [u32; BLOCKS],
    generation: u32,
    /// Each slot's fill number (`PspMemory::kept_fill`): new whenever its
    /// lines are emptied to be read again (a new block, a kept block found
    /// changed or corrected), 0 while the slot is empty (0 matches
    /// nothing); `fill_count` counts them.
    fills: [u32; BLOCKS],
    fill_count: u32,
    /// Whether the last cache kept blocks, and its clocks (a new epoch or a
    /// copy clock that went back, i.e. a savestate load, drops every kept
    /// block).
    keeping: bool,
    keep_clocks: KeepClocks,
    blocks: Blocks<BLOCKS>,
}

impl<const BLOCKS: usize> BlockStore<BLOCKS> {
    /// Sets of `WAYS` slots; a power of two, so the set is a mask of the
    /// block number.
    const SETS: usize = {
        assert!(BLOCKS >= WAYS && BLOCKS % WAYS == 0 && (BLOCKS / WAYS).is_power_of_two());
        BLOCKS / WAYS
    };

    pub const fn new() -> Self {
        BlockStore {
            addresses: [EMPTY; BLOCKS],
            lines: [0; BLOCKS],
            last_used: [0; BLOCKS],
            clock: 0,
            keepable: [false; BLOCKS],
            filled: [KeepClocks { epoch: 0, copy: 0, added: 0 }; BLOCKS],
            checked: [0; BLOCKS],
            generation: 0,
            fills: [0; BLOCKS],
            fill_count: 0,
            keeping: false,
            keep_clocks: KeepClocks { epoch: 0, copy: 0, added: 0 },
            blocks: Blocks([[0; BLOCK_WORDS]; BLOCKS]),
        }
    }

    /// Starts a new cache: holds nothing any more but the keepable blocks,
    /// and those only if `keep` gives clocks of the last cache's epoch whose
    /// copy clock didn't go back. The block data stays as it is (never read
    /// before its lines are filled again or a kept block is checked).
    #[inline(never)]
    fn forget(&mut self, keep: Option<KeepClocks>) {
        // Never 0: the slots of a zeroed store don't count as checked.
        self.generation = self.generation.wrapping_add(1).max(1);
        let goes_on = match keep {
            Some(now) => self.keeping && now.epoch == self.keep_clocks.epoch && now.copy.wrapping_sub(self.keep_clocks.copy) < 0x8000,
            None => false,
        };
        if goes_on {
            for slot in 0..BLOCKS {
                if !self.keepable[slot] {
                    self.addresses[slot] = EMPTY;
                    self.lines[slot] = 0;
                    self.fills[slot] = 0;
                }
            }
        } else {
            self.addresses = [EMPTY; BLOCKS];
            self.lines = [0; BLOCKS];
            self.keepable = [false; BLOCKS];
            self.fills = [0; BLOCKS];
        }
        self.keeping = keep.is_some();
        if let Some(now) = keep {
            self.keep_clocks = now;
        }
    }

    /// The first slot of the set the block at `block_address` belongs to.
    #[inline(always)]
    fn set_of(block_address: u32) -> usize {
        ((block_address / BLOCK_SIZE) as usize & (Self::SETS - 1)) * WAYS
    }

    /// Gives `slot` a new fill number: its lines are read anew from here on.
    #[inline(always)]
    fn new_fill(&mut self, slot: usize) {
        self.fill_count = self.fill_count.wrapping_add(1).max(1);
        self.fills[slot] = self.fill_count;
    }

    /// The slot holding the block at `block_address`, if any.
    #[inline(always)]
    fn find(&self, block_address: u32) -> Option<usize> {
        let set = Self::set_of(block_address);
        (set..set + WAYS).find(|&slot| self.addresses[slot] == block_address)
    }
}

impl<const BLOCKS: usize> Default for BlockStore<BLOCKS> {
    fn default() -> Self {
        BlockStore::new()
    }
}

/// PSP memory read through a `BlockStore`. A new cache (the store emptied)
/// is used for every capture event, so data the game wrote in the meantime
/// is picked up.
///
/// Main RAM and VRAM are readable; everything else reads as `None`.
pub struct BlockCache<'s, S: BlockSource, const BLOCKS: usize> {
    store: &'s mut BlockStore<BLOCKS>,
    /// The slot read last, checked first (most reads hit the same block).
    last: usize,
    /// Whole blocks copied from the source so far.
    pub copies: u32,
    /// Single lines copied from the source so far.
    pub line_copies: u32,
    /// Fill whole blocks at once instead of lines (for comparing).
    pub whole_blocks: bool,
    /// Pieces of blocks read straight from the source (`read_words`).
    pub direct_reads: u32,
    /// Kept blocks found unchanged at their first use / read again.
    pub kept_hits: u32,
    pub kept_stale: u32,
    pub source: S,
}

impl<'s, S: BlockSource, const BLOCKS: usize> BlockCache<'s, S, BLOCKS> {
    /// A cache reading `source` through `store`, which it empties first.
    pub fn new(store: &'s mut BlockStore<BLOCKS>, mut source: S) -> Self {
        store.forget(if S::KEEPS { source.keep_clocks() } else { None });
        BlockCache { store, last: 0, copies: 0, line_copies: 0, whole_blocks: false, direct_reads: 0, kept_hits: 0, kept_stale: 0, source }
    }

    /// Empties the cache (for reading memory that may have changed), as
    /// `new` does: for a cache kept across many short uses.
    pub fn forget(&mut self) {
        self.store.forget(if S::KEEPS { self.source.keep_clocks() } else { None });
        self.last = 0;
    }

    /// A slot found holding its block: a block kept from an earlier cache
    /// is checked at its first use in this one (`kept_unchanged`) and read
    /// again (lines emptied, clocks of now) if it may have changed.
    #[inline(always)]
    fn checked(&mut self, slot: usize) {
        if S::KEEPS && self.store.checked[slot] != self.store.generation {
            self.check_kept(slot);
        }
    }

    #[cold]
    #[inline(never)]
    fn check_kept(&mut self, slot: usize) {
        let store = &mut *self.store;
        store.checked[slot] = store.generation;
        let address = store.addresses[slot];
        if self.source.kept_unchanged(address, store.filled[slot]) {
            self.kept_hits += 1;
            if self.source.check_kept() {
                let mut fresh = [0u32; LINE_WORDS];
                let mut differed = false;
                for line in 0..LINES_PER_BLOCK {
                    if store.lines[slot] & (1 << line) == 0 || !self.source.copy_words(address + line as u32 * LINE_SIZE, &mut fresh) {
                        continue;
                    }
                    let words = &mut store.blocks.0[slot][line * LINE_WORDS..(line + 1) * LINE_WORDS];
                    if fresh[..] != words[..] {
                        differed = true;
                        words.copy_from_slice(&fresh);
                    }
                }
                self.source.kept_checked(address, store.filled[slot], differed);
                if differed {
                    store.new_fill(slot);
                }
            }
        } else {
            self.kept_stale += 1;
            store.lines[slot] = 0;
            store.filled[slot] = store.keep_clocks;
            store.new_fill(slot);
        }
    }

    /// Whether the block at `block_address` stays in the store for later
    /// caches (then it is read through the store, never straight).
    #[inline]
    fn keeps(&self, block_address: u32) -> bool {
        S::KEEPS && self.store.keeping && self.source.may_keep(block_address)
    }

    /// Reads every filled line again from the source and compares
    /// (debug `readwatch`: did the game, or the plugin's VRAM copy, change
    /// what the walk read while the walk ran?). Returns (changed lines,
    /// lines checked, the first changed line's address).
    pub fn changed_lines(&mut self) -> (u32, u32, u32) {
        let (mut changed, mut checked, mut first) = (0, 0, 0);
        let mut fresh = [0u32; LINE_WORDS];
        for slot in 0..BLOCKS {
            let address = self.store.addresses[slot];
            if address == EMPTY {
                continue;
            }
            for line in 0..LINES_PER_BLOCK {
                if self.store.lines[slot] & (1 << line) == 0 {
                    continue;
                }
                let line_address = address + line as u32 * LINE_SIZE;
                if !self.source.copy_words(line_address, &mut fresh) {
                    continue;
                }
                checked += 1;
                if fresh[..] != self.store.blocks.0[slot][line * LINE_WORDS..(line + 1) * LINE_WORDS] {
                    if changed == 0 {
                        first = line_address;
                    }
                    changed += 1;
                }
            }
        }
        (changed, checked, first)
    }

    /// The cache slot holding the block at `block_address`, loading it if
    /// needed. `None` if the block isn't readable.
    #[inline]
    fn slot_for(&mut self, block_address: u32) -> Option<usize> {
        let last = self.last;
        if self.store.addresses[last] == block_address && (!S::KEEPS || self.store.checked[last] == self.store.generation) {
            return Some(last);
        }
        self.slot_for_other(block_address)
    }

    /// The slot already holding the block at `block_address`, if any.
    fn cached_slot(&self, block_address: u32) -> Option<usize> {
        if self.store.addresses[self.last] == block_address {
            return Some(self.last);
        }
        self.store.find(block_address)
    }

    #[inline(never)]
    fn slot_for_other(&mut self, block_address: u32) -> Option<usize> {
        self.store.clock = self.store.clock.wrapping_add(1);
        if let Some(slot) = self.store.find(block_address) {
            self.checked(slot);
            self.last = slot;
            self.store.last_used[slot] = self.store.clock;
            return Some(slot);
        }
        let keepable = self.keeps(block_address);
        let store = &mut *self.store;

        // RAM and VRAM start and end on block boundaries, so checking the
        // whole block here covers every word read from it.
        if !memory::is_readable(block_address, BLOCK_SIZE) {
            return None;
        }

        // An empty slot of the set, else the one used longest ago.
        let set = BlockStore::<BLOCKS>::set_of(block_address);
        let slot = (set..set + WAYS)
            .find(|&slot| store.addresses[slot] == EMPTY)
            .unwrap_or_else(|| (set..set + WAYS).min_by_key(|&slot| store.last_used[slot]).unwrap_or(set));
        // Filled line by line as it is read (`fill`).
        store.lines[slot] = 0;
        store.last_used[slot] = store.clock;
        store.addresses[slot] = block_address;
        if S::KEEPS {
            store.keepable[slot] = keepable;
            store.filled[slot] = store.keep_clocks;
            store.checked[slot] = store.generation;
            // Numbers only for blocks that can be kept (`kept_fill` answers
            // no other): the count then moves only when a kept block is read.
            if keepable {
                store.new_fill(slot);
            } else {
                store.fills[slot] = 0;
            }
        }
        self.last = slot;
        Some(slot)
    }

    /// Makes sure the words `first..first + count` (count >= 1) of the block
    /// in `slot` are filled. `None` if they can't be read.
    #[inline]
    fn fill(&mut self, slot: usize, first: usize, count: usize) -> Option<()> {
        let first_line = first / LINE_WORDS;
        let last_line = (first + count.max(1) - 1) / LINE_WORDS;
        let needed = (ALL_LINES >> (LINES_PER_BLOCK - 1 - last_line)) & (ALL_LINES << first_line);
        if self.store.lines[slot] & needed == needed {
            return Some(());
        }
        self.fill_lines(slot, needed)
    }

    /// Copies the lines in `needed` that `slot` doesn't have yet, each run
    /// of neighbouring lines at once; the whole block if the source can't
    /// copy parts of it.
    fn fill_lines(&mut self, slot: usize, needed: u8) -> Option<()> {
        let previous = crate::phase::enter(crate::phase::COPY);
        let started = crate::cycles::start(crate::cycles::LINES);
        let filled = self.fill_lines_now(slot, needed);
        crate::cycles::add(crate::cycles::LINES, started);
        crate::phase::leave(previous);
        filled
    }

    fn fill_lines_now(&mut self, slot: usize, needed: u8) -> Option<()> {
        let store = &mut *self.store;
        let block_address = store.addresses[slot];
        let missing = if self.whole_blocks { ALL_LINES & !store.lines[slot] } else { needed & !store.lines[slot] };
        let mut line = 0;
        while line < LINES_PER_BLOCK {
            if missing & (1 << line) == 0 {
                line += 1;
                continue;
            }
            let mut end = line + 1;
            while end < LINES_PER_BLOCK && missing & (1 << end) != 0 {
                end += 1;
            }
            let words = &mut store.blocks.0[slot][line * LINE_WORDS..end * LINE_WORDS];
            if !self.source.copy_words(block_address + line as u32 * LINE_SIZE, words) {
                if !self.source.copy_block(block_address, &mut store.blocks.0[slot]) {
                    return None;
                }
                self.copies += 1;
                store.lines[slot] = ALL_LINES;
                return Some(());
            }
            self.line_copies += 1;
            for filled in line..end {
                store.lines[slot] |= 1 << filled;
            }
            line = end;
        }
        Some(())
    }
}

/// The address the capture reads: cache bits stripped and VRAM mirrors
/// folded into VRAM (`memory::fold_vram_mirror`). MTX Mototrax's title menu
/// reads display lists and vertices through the mirrors (0x04452758,
/// 0x042d098a): taken as they were, they were unreadable (lists cut short,
/// draws left out of a frame that was still shown: flicker) and never
/// requested from the plugin's VRAM copy.
fn capture_address(address: u32) -> u32 {
    memory::fold_vram_mirror(memory::physical(address))
}

impl<S: BlockSource, const BLOCKS: usize> PspMemory for BlockCache<'_, S, BLOCKS> {
    const KEEPS_BLOCKS: bool = S::KEEPS;

    fn read_u32(&mut self, address: u32) -> Option<u32> {
        let address = capture_address(address);
        if address % 4 != 0 {
            return None;
        }
        let block_address = address & !(BLOCK_SIZE - 1);
        let slot = self.slot_for(block_address)?;
        let index = ((address - block_address) / 4) as usize;
        self.fill(slot, index, 1)?;
        Some(self.store.blocks.0[slot][index])
    }

    /// Lends the words straight from the cached block when they all lie in
    /// one block.
    fn borrow_words(&mut self, address: u32, count: usize) -> Option<&[u32]> {
        let address = capture_address(address);
        let block_address = address & !(BLOCK_SIZE - 1);
        let first = ((address - block_address) / 4) as usize;
        if address % 4 != 0 || first + count > BLOCK_WORDS {
            return None;
        }
        let slot = self.slot_for(block_address)?;
        if count > 0 {
            self.fill(slot, first, count)?;
        }
        Some(&self.store.blocks.0[slot][first..first + count])
    }

    fn defer(&mut self, address: u32, bytes: u32) -> bool {
        let address = capture_address(address);
        address % 4 == 0 && memory::is_readable(address, bytes) && self.source.defer(address, bytes)
    }

    fn defer_exact(&mut self, address: u32, bytes: u32) -> bool {
        let address = capture_address(address);
        address % 4 == 0 && memory::is_readable(address, bytes) && self.source.defer_exact(address, bytes)
    }

    #[inline]
    fn walk_should_stop(&mut self) -> bool {
        self.source.walk_should_stop()
    }

    #[inline]
    fn walk_should_stop_now(&mut self) -> bool {
        self.source.walk_should_stop_now()
    }

    /// The fill numbers of the (at most two) kept blocks holding the bytes,
    /// each found in the store, checked in this cache (`checked`: a kept
    /// block that may have changed is emptied and gets a new number then)
    /// and with the lines of the bytes filled. A slot keeps its number only
    /// while its lines hold the same bytes, so equal numbers mean the bytes
    /// read then are the bytes now.
    fn kept_fill(&mut self, address: u32, bytes: u32) -> Option<KeptFill> {
        if !S::KEEPS {
            return None;
        }
        let address = capture_address(address);
        if address % 4 != 0 || bytes == 0 || !memory::is_readable(address, bytes) {
            return None;
        }
        let end = address + bytes;
        let first_block = address & !(BLOCK_SIZE - 1);
        let last_block = (end - 1) & !(BLOCK_SIZE - 1);
        if last_block - first_block > BLOCK_SIZE {
            return None;
        }
        let mut kept = KeptFill::default();
        let mut block = first_block;
        for (fill, kept_slot) in kept.fills.iter_mut().zip(kept.slots.iter_mut()) {
            if !self.keeps(block) {
                return None;
            }
            let slot = self.cached_slot(block)?;
            self.checked(slot);
            let first = ((address.max(block) - block) / 4) as usize;
            let count = ((end.min(block + BLOCK_SIZE) - block) / 4) as usize - first;
            let first_line = first / LINE_WORDS;
            let last_line = (first + count - 1) / LINE_WORDS;
            let needed = (ALL_LINES >> (LINES_PER_BLOCK - 1 - last_line)) & (ALL_LINES << first_line);
            if !self.store.keepable[slot] || self.store.lines[slot] & needed != needed {
                return None;
            }
            // Used as a read would use it (the set's oldest slot goes first).
            self.store.clock = self.store.clock.wrapping_add(1);
            self.store.last_used[slot] = self.store.clock;
            self.last = slot;
            *fill = self.store.fills[slot];
            *kept_slot = slot as u16;
            if block == last_block {
                break;
            }
            block += BLOCK_SIZE;
        }
        Some(kept)
    }

    /// Each slot still at its fill number: checked first if this cache has
    /// not yet (a kept block that may have changed gets a new number then).
    /// A slot emptied or filled anew has another number, so its block and
    /// lines are the ones `kept_fill` saw.
    #[inline]
    fn still_kept(&mut self, _address: u32, _bytes: u32, kept: &KeptFill) -> bool {
        if !S::KEEPS {
            return false;
        }
        let blocks = if kept.fills[1] == 0 { 1 } else { 2 };
        for (&fill, &slot) in kept.fills[..blocks].iter().zip(&kept.slots[..blocks]) {
            let slot = slot as usize;
            if slot >= BLOCKS || fill == 0 || self.store.fills[slot] != fill {
                return false;
            }
            self.checked(slot);
            if self.store.fills[slot] != fill {
                return false;
            }
            self.store.clock = self.store.clock.wrapping_add(1);
            self.store.last_used[slot] = self.store.clock;
            self.last = slot;
        }
        true
    }

    /// Straight from the source where it can (single words from uncached
    /// PSP RAM, ~0.15 us each, where the cache would copy a 256-byte line
    /// per sample, ~1.75 us), else through the cache.
    fn read_samples(&mut self, address: u32, positions: &[usize], out: &mut [u32]) -> Option<()> {
        let address = capture_address(address);
        let last = positions.iter().copied().max().unwrap_or(0) as u32;
        if address % 4 == 0
            && memory::is_readable(address, 4 * (last + 1))
            && self.source.read_samples(address, positions, out)
        {
            return Some(());
        }
        for (word, &position) in out.iter_mut().zip(positions) {
            *word = self.read_u32(address.wrapping_add(4 * position as u32))?;
        }
        Some(())
    }

    /// One block lookup per block touched instead of one per word.
    fn read_words(&mut self, address: u32, out: &mut [u32]) -> Option<()> {
        let mut address = capture_address(address);
        if address % 4 != 0 || !memory::is_readable(address, 4 * out.len() as u32) {
            return None;
        }
        let mut done = 0;
        while done < out.len() {
            let block_address = address & !(BLOCK_SIZE - 1);
            let first = ((address - block_address) / 4) as usize;
            let count = (BLOCK_WORDS - first).min(out.len() - done);
            let piece = &mut out[done..done + count];
            // Kept blocks are read through the store: the next frame finds
            // them there (MHF's index buffers, read in ~115-byte pieces).
            let direct = 4 * count >= DIRECT_READ_MIN_BYTES && !self.keeps(block_address) && self.cached_slot(block_address).is_none();
            if direct && self.source.copy_words(address, piece) {
                self.direct_reads += 1;
            } else {
                let slot = self.slot_for(block_address)?;
                self.fill(slot, first, count)?;
                piece.copy_from_slice(&self.store.blocks.0[slot][first..first + count]);
            }
            done += count;
            address += 4 * count as u32;
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The capture thread's size, as live.
    type Store = BlockStore<CAPTURE_BLOCKS>;

    /// Every block holds its own address in every word; blocks at
    /// `unmapped` don't exist.
    struct FakeSource {
        unmapped: u32,
    }

    impl BlockSource for FakeSource {
        fn copy_block(&mut self, address: u32, out: &mut [u32; BLOCK_WORDS]) -> bool {
            if address == self.unmapped {
                return false;
            }
            out.fill(address);
            true
        }
    }

    const RAM: u32 = 0x0880_0000;

    #[test]
    fn reads_go_through_the_cache() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, FakeSource { unmapped: 0 });
        assert_eq!(cache.read_u32(RAM + 8), Some(RAM));
        assert_eq!(cache.read_u32(0x4880_0010), Some(RAM)); // mirror of the same block
        assert_eq!(cache.copies, 1);
        assert_eq!(cache.read_u32(RAM + 2), None); // unaligned
        assert_eq!(cache.read_u32(0x0100_0000), None); // not RAM or VRAM
    }

    /// MTX's title menu reads a list at 0x04452758 and vertices at
    /// 0x042d098a: VRAM mirrors, read (and requested from the plugin's
    /// VRAM copy) as VRAM itself. They counted as unreadable: a list cut
    /// short (bad_addr) and 15 draws left out of a shown frame.
    #[test]
    fn vram_mirrors_are_read_as_vram() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, DirectSource);
        assert_eq!(cache.read_u32(0x0445_2758), Some(0x0405_2758));
        let mut words = [0; 4];
        cache.read_words(0x042d_0988, &mut words).unwrap();
        assert_eq!(words[0], 0x040d_0988);
        assert_eq!(cache.borrow_words(0x0465_2758, 1).map(|words| words[0]), Some(0x0405_2758));
    }

    #[test]
    fn read_words_spans_blocks() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, FakeSource { unmapped: 0 });
        let mut words = [0; 4];
        cache.read_words(RAM + BLOCK_SIZE - 8, &mut words).unwrap();
        assert_eq!(words, [RAM, RAM, RAM + BLOCK_SIZE, RAM + BLOCK_SIZE]);
        assert_eq!(cache.copies, 2);
    }

    /// A source that can also copy parts of blocks (words hold their own
    /// address).
    struct DirectSource;

    impl BlockSource for DirectSource {
        fn copy_block(&mut self, address: u32, out: &mut [u32; BLOCK_WORDS]) -> bool {
            self.copy_words(address, out)
        }

        fn copy_words(&mut self, address: u32, out: &mut [u32]) -> bool {
            for (index, word) in out.iter_mut().enumerate() {
                *word = address + 4 * index as u32;
            }
            true
        }
    }

    #[test]
    fn big_reads_of_uncached_blocks_go_straight_to_the_source() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, DirectSource);
        // 128 words from 256 bytes before a block end into the next block:
        // both pieces (256 bytes each) are read directly.
        let start = RAM + BLOCK_SIZE - 256;
        let mut words = vec![0; 128];
        cache.read_words(start, &mut words).unwrap();
        assert!(words.iter().enumerate().all(|(index, &word)| word == start + 4 * index as u32));
        assert_eq!((cache.copies, cache.direct_reads), (0, 2));
        // Small reads, and reads of cached blocks, use the cache (filled a
        // line at a time from a source that can copy parts of blocks).
        cache.read_words(RAM + 8, &mut [0; 4]).unwrap();
        assert_eq!((cache.copies, cache.line_copies, cache.direct_reads), (0, 1, 2));
        cache.read_words(RAM, &mut words).unwrap();
        assert_eq!(words[5], RAM + 20);
        assert_eq!(words[127], RAM + 4 * 127, "the second line, filled now");
        assert_eq!((cache.copies, cache.line_copies, cache.direct_reads), (0, 2, 2));
    }

    #[test]
    fn blocks_are_filled_a_line_at_a_time() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, DirectSource);
        assert_eq!(cache.read_u32(RAM + 4), Some(RAM + 4));
        assert_eq!(cache.read_u32(RAM + 200), Some(RAM + 200), "same line");
        assert_eq!(cache.line_copies, 1);
        // Lines 2 and 3 (missing next to each other): one copy.
        assert_eq!(cache.borrow_words(RAM + 2 * LINE_SIZE + 8, 100).map(|words| words[0]), Some(RAM + 2 * LINE_SIZE + 8));
        assert_eq!(cache.line_copies, 2);
        // Line 1 between them, then everything is there.
        assert_eq!(cache.read_u32(RAM + LINE_SIZE), Some(RAM + LINE_SIZE));
        assert_eq!(cache.borrow_words(RAM, BLOCK_WORDS).map(|words| words[BLOCK_WORDS - 1]), Some(RAM + BLOCK_SIZE - 4));
        assert_eq!((cache.line_copies, cache.copies), (3, 0));
    }

    #[test]
    fn a_source_without_part_copies_fills_the_whole_block() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, FakeSource { unmapped: 0 });
        assert_eq!(cache.read_u32(RAM + 3 * LINE_SIZE), Some(RAM));
        assert_eq!(cache.read_u32(RAM), Some(RAM));
        assert_eq!((cache.copies, cache.line_copies), (1, 0));
    }

    #[test]
    fn unmapped_blocks_are_unreadable_and_not_cached() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, FakeSource { unmapped: RAM });
        assert_eq!(cache.read_u32(RAM), None);
        assert_eq!(cache.read_u32(RAM + BLOCK_SIZE), Some(RAM + BLOCK_SIZE));
        assert_eq!(cache.copies, 1);
    }

    #[test]
    fn alternating_blocks_stay_cached() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, FakeSource { unmapped: 0 });
        for _ in 0..4 {
            assert_eq!(cache.read_u32(RAM), Some(RAM));
            assert_eq!(cache.read_u32(RAM + 5 * BLOCK_SIZE), Some(RAM + 5 * BLOCK_SIZE));
            assert_eq!(cache.read_u32(RAM + 9 * BLOCK_SIZE), Some(RAM + 9 * BLOCK_SIZE));
        }
        assert_eq!(cache.copies, 3);
    }

    /// Blocks `SETS` blocks apart share a set: with all its `WAYS` slots
    /// taken, the one used longest ago makes room.
    #[test]
    fn least_recently_used_block_of_the_set_is_replaced() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, FakeSource { unmapped: 0 });
        let apart = Store::SETS as u32 * BLOCK_SIZE;
        for way in 0..WAYS as u32 {
            cache.read_u32(RAM + way * apart);
        }
        cache.read_u32(RAM); // block 0 is now the most recently used
        cache.read_u32(RAM + 100 * apart); // replaces block 1 of the set
        assert_eq!(cache.copies, WAYS as u32 + 1);
        cache.read_u32(RAM);
        cache.read_u32(RAM + 2 * apart);
        assert_eq!(cache.copies, WAYS as u32 + 1);
        cache.read_u32(RAM + apart);
        assert_eq!(cache.copies, WAYS as u32 + 2);
    }

    /// The whole store is used: as many neighbouring blocks as it has slots
    /// stay cached together.
    #[test]
    fn every_slot_holds_a_block() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, FakeSource { unmapped: 0 });
        for _ in 0..3 {
            for block in 0..CAPTURE_BLOCKS as u32 {
                assert_eq!(cache.read_u32(RAM + block * BLOCK_SIZE), Some(RAM + block * BLOCK_SIZE));
            }
        }
        assert_eq!(cache.copies, CAPTURE_BLOCKS as u32);
    }

    /// A new cache over a used store reads everything again: the game may
    /// have rewritten the memory since.
    #[test]
    fn a_new_cache_starts_empty() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, DirectSource);
        assert_eq!(cache.read_u32(RAM + 8), Some(RAM + 8));
        let mut cache = BlockCache::new(&mut store, FakeSource { unmapped: 0 });
        assert_eq!(cache.read_u32(RAM + 8), Some(RAM), "read from the new source");
        assert_eq!(cache.copies, 1);
        cache.forget();
        cache.source.unmapped = RAM;
        assert_eq!(cache.read_u32(RAM + 8), None, "forgotten, so read again");
    }

    /// A zeroed store (as the Vita makes it in zeroed memory) works once a
    /// cache has emptied it: no slot claims block 0 or any other.
    #[test]
    fn a_zeroed_store_is_a_store() {
        let mut store: Box<Store> = Box::new(unsafe { core::mem::zeroed() });
        let mut cache = BlockCache::new(&mut *store, FakeSource { unmapped: 0 });
        assert_eq!(cache.read_u32(0), None);
        assert_eq!(cache.read_u32(RAM), Some(RAM));
        assert_eq!(cache.copies, 1);
    }

    /// A source whose words are their address plus `delta`.
    struct ShiftingSource {
        delta: u32,
    }

    impl BlockSource for ShiftingSource {
        fn copy_block(&mut self, address: u32, out: &mut [u32; BLOCK_WORDS]) -> bool {
            self.copy_words(address, out)
        }

        fn copy_words(&mut self, address: u32, out: &mut [u32]) -> bool {
            for (index, word) in out.iter_mut().enumerate() {
                *word = address + 4 * index as u32 + self.delta;
            }
            true
        }
    }

    /// `readwatch`: the filled lines are read again; lines whose memory
    /// changed since are counted, the first one's address given.
    #[test]
    fn changed_lines_are_found() {
        let mut store = Store::new();
        let mut cache = BlockCache::new(&mut store, ShiftingSource { delta: 0 });
        cache.read_u32(RAM + 8);
        cache.read_u32(RAM + 5 * BLOCK_SIZE + 2 * LINE_SIZE);
        assert_eq!(cache.changed_lines(), (0, 2, 0));
        cache.source.delta = 1;
        assert_eq!(cache.changed_lines(), (2, 2, RAM));
    }

    /// The small stores work the same way.
    #[test]
    fn small_stores_cache_too() {
        let mut store = BlockStore::<SMALL_BLOCKS>::new();
        let mut cache = BlockCache::new(&mut store, FakeSource { unmapped: 0 });
        for _ in 0..2 {
            for block in 0..SMALL_BLOCKS as u32 {
                cache.read_u32(RAM + block * BLOCK_SIZE);
            }
        }
        assert_eq!(cache.copies, SMALL_BLOCKS as u32);
    }

    const VRAM: u32 = memory::VRAM_START + 0x1_0400;

    /// Words are their address + `delta`; VRAM blocks can be kept, their
    /// change stamps set by the test (`changed`), the copy clock and epoch
    /// too; counts the line copies.
    struct KeepingSource {
        delta: u32,
        keep: Option<KeepClocks>,
        changed: bool,
        check: bool,
        asked: u32,
        reads: u32,
        differed: u32,
    }

    impl KeepingSource {
        fn new() -> Self {
            KeepingSource { delta: 0, keep: Some(KeepClocks::default()), changed: false, check: false, asked: 0, reads: 0, differed: 0 }
        }
    }

    impl BlockSource for KeepingSource {
        const KEEPS: bool = true;

        fn copy_block(&mut self, address: u32, out: &mut [u32; BLOCK_WORDS]) -> bool {
            self.copy_words(address, out)
        }

        fn copy_words(&mut self, address: u32, out: &mut [u32]) -> bool {
            self.reads += 1;
            for (index, word) in out.iter_mut().enumerate() {
                *word = address + 4 * index as u32 + self.delta;
            }
            true
        }

        fn keep_clocks(&mut self) -> Option<KeepClocks> {
            self.keep
        }

        fn may_keep(&self, address: u32) -> bool {
            (memory::VRAM_START..memory::VRAM_END).contains(&address)
        }

        fn kept_unchanged(&mut self, _address: u32, _filled: KeepClocks) -> bool {
            self.asked += 1;
            !self.changed
        }

        fn check_kept(&self) -> bool {
            self.check
        }

        fn kept_checked(&mut self, _address: u32, _filled: KeepClocks, differed: bool) {
            self.differed += differed as u32;
        }
    }

    /// One cache's reads of a VRAM index buffer (two lines, read as words)
    /// and a RAM list line; the words read.
    fn read_frame(store: &mut Store, source: KeepingSource) -> (KeepingSource, [u32; 3], u32, u32) {
        let mut cache = BlockCache::new(store, source);
        let mut indices = [0u32; 80];
        cache.read_words(VRAM, &mut indices).unwrap();
        let list = cache.read_u32(RAM + 4).unwrap();
        let words = [indices[0], indices[79], list];
        let (hits, stale) = (cache.kept_hits, cache.kept_stale);
        (cache.source, words, hits, stale)
    }

    /// MHF's quest: unchanged VRAM blocks are read once, later frames find
    /// them in the store; RAM blocks are read again by every cache.
    #[test]
    fn unchanged_vram_blocks_are_kept() {
        let mut store = Box::new(Store::new());
        let (source, words, ..) = read_frame(&mut store, KeepingSource::new());
        assert_eq!(words, [VRAM, VRAM + 4 * 79, RAM + 4]);
        // Kept blocks go through the store (their two lines in one copy).
        assert_eq!(source.reads, 1 + 1);
        let (source, words, hits, stale) = read_frame(&mut store, KeepingSource { reads: 0, ..source });
        assert_eq!(words, [VRAM, VRAM + 4 * 79, RAM + 4]);
        assert_eq!((source.reads, source.asked, hits, stale), (1, 1, 1, 0), "only the RAM line read again, the kept block checked once");
    }

    /// A kept block whose stamps show a write is read again, with the new
    /// bytes; so is everything after a new epoch, a clock that went back
    /// (savestate) or a cache that keeps nothing (a dump runs).
    #[test]
    fn changed_or_unkept_blocks_are_read_again() {
        let mut store = Box::new(Store::new());
        let (source, ..) = read_frame(&mut store, KeepingSource::new());
        let (source, words, hits, stale) = read_frame(&mut store, KeepingSource { delta: 1, changed: true, reads: 0, ..source });
        assert_eq!(words, [VRAM + 1, VRAM + 4 * 79 + 1, RAM + 5]);
        assert_eq!((source.reads, hits, stale), (2, 0, 1));

        for keep in [
            Some(KeepClocks { epoch: 1, copy: 0, added: 0 }),
            Some(KeepClocks { epoch: 0, copy: 0xFFF0, added: 0 }),
            None,
        ] {
            let (source, ..) = read_frame(&mut store, KeepingSource::new());
            let (source, words, hits, _) = read_frame(&mut store, KeepingSource { delta: 2, keep, reads: 0, asked: 0, ..source });
            assert_eq!(words, [VRAM + 2, VRAM + 4 * 79 + 2, RAM + 6], "{keep:?}");
            assert_eq!((source.asked, hits), (0, 0), "{keep:?}: nothing kept to ask about");
            // Back to the default clocks: the next round starts afresh.
            read_frame(&mut store, KeepingSource { keep: None, ..KeepingSource::new() });
        }
    }

    /// Check mode: a kept block that differs from the source is counted
    /// and replaced by the source's bytes.
    #[test]
    fn check_mode_finds_kept_blocks_that_differ() {
        let mut store = Box::new(Store::new());
        let (source, ..) = read_frame(&mut store, KeepingSource { check: true, ..KeepingSource::new() });
        let (source, words, hits, _) = read_frame(&mut store, KeepingSource { differed: 0, ..source });
        assert_eq!((source.differed, hits, words[0]), (0, 1, VRAM));
        // Changed without a stamp (what check mode is there to catch).
        let (source, words, ..) = read_frame(&mut store, KeepingSource { delta: 3, ..source });
        assert_eq!((source.differed, words[0], words[1]), (1, VRAM + 3, VRAM + 4 * 79 + 3));
    }

    /// The index memo's question (`PspMemory::kept_fill`): the same fill
    /// numbers while a kept block holds the same bytes, new ones once it is
    /// read anew (changed, corrected in check mode, or not kept at all);
    /// none for bytes not read yet, not in kept blocks, or over three blocks.
    #[test]
    fn kept_fill_numbers_change_with_the_bytes() {
        let fills = |store: &mut Store, source: KeepingSource, address: u32, bytes: u32| {
            let mut cache = BlockCache::new(store, source);
            let mut words = [0u32; 80];
            cache.read_words(VRAM, &mut words).unwrap();
            let fill = cache.kept_fill(address, bytes);
            (cache.source, fill)
        };
        let mut store = Box::new(Store::new());
        let (source, first) = fills(&mut store, KeepingSource::new(), VRAM, 320);
        let first = first.expect("read, kept");
        assert_ne!(first.fills[0], 0);
        assert_eq!(first.fills[1], 0, "one block");
        let (source, again) = fills(&mut store, KeepingSource { reads: 0, ..source }, VRAM + 4, 100);
        assert_eq!(again, Some(first), "the next frame, the same bytes");
        // Lines not read (the block's last line), RAM, unaligned, three blocks.
        let mut cache = BlockCache::new(&mut store, KeepingSource { reads: 0, ..source });
        assert_eq!(cache.kept_fill(VRAM + 0x300, 16), None, "a line not read in this fill");
        assert_eq!(cache.kept_fill(RAM, 16), None, "RAM is not kept");
        assert_eq!(cache.kept_fill(VRAM + 2, 16), None);
        assert_eq!(cache.kept_fill(VRAM, 2 * BLOCK_SIZE + 4), None);
        // Across two blocks: both read.
        let mut words = [0u32; 8];
        cache.read_words(VRAM + BLOCK_SIZE - 16, &mut words).unwrap();
        let pair = cache.kept_fill(VRAM + BLOCK_SIZE - 16, 32).expect("both kept");
        assert_eq!((pair.fills[0], pair.slots[0]), (first.fills[0], first.slots[0]));
        assert!(pair.fills[1] != 0 && pair.fills[1] != first.fills[0]);
        let source = cache.source;
        // Changed: read anew, a new number.
        let (source, changed) = fills(&mut store, KeepingSource { delta: 1, changed: true, ..source }, VRAM, 320);
        assert!(changed.is_some() && changed != Some(first));
        // Check mode corrects a block that changed without a stamp: new number.
        let (source, before) = fills(&mut store, KeepingSource { check: true, changed: false, ..source }, VRAM, 320);
        let (source, corrected) = fills(&mut store, KeepingSource { delta: 2, ..source }, VRAM, 320);
        assert_eq!(source.differed, 1);
        assert!(corrected.is_some() && corrected != before);
        // Nothing kept (a dump runs): none.
        let (_, unkept) = fills(&mut store, KeepingSource { keep: None, check: false, ..source }, VRAM, 320);
        assert_eq!(unkept, None);
    }

    /// `still_kept`: true while the slots keep their numbers, false once a
    /// block is read anew (changed) or dropped (nothing kept for a frame),
    /// without reading the bytes itself.
    #[test]
    fn still_kept_follows_the_fill_numbers() {
        let mut store = Box::new(Store::new());
        let mut cache = BlockCache::new(&mut *store, KeepingSource::new());
        let mut words = [0u32; 80];
        cache.read_words(VRAM, &mut words).unwrap();
        let kept = cache.kept_fill(VRAM, 320).expect("kept");
        let source = cache.source;
        let still = |store: &mut Store, source: KeepingSource| {
            let mut cache = BlockCache::new(store, source);
            let still = cache.still_kept(VRAM, 320, &kept);
            (cache.source, still)
        };
        let (source, same) = still(&mut store, KeepingSource { reads: 0, ..source });
        assert!(same, "the next frame, unchanged");
        assert_eq!(source.reads, 0, "nothing read");
        assert_eq!(source.asked, 1, "checked once in that frame");
        let (source, changed) = still(&mut store, KeepingSource { delta: 1, changed: true, ..source });
        assert!(!changed, "changed: emptied, a new number");
        let mut cache = BlockCache::new(&mut *store, KeepingSource { changed: false, ..source });
        cache.read_words(VRAM, &mut words).unwrap();
        let kept = cache.kept_fill(VRAM, 320).expect("read again");
        assert!(cache.still_kept(VRAM, 320, &kept));
        let source = cache.source;
        let mut dropped = BlockCache::new(&mut *store, KeepingSource { keep: None, ..source });
        assert!(!dropped.still_kept(VRAM, 320, &kept), "nothing kept");
        let source = dropped.source;
        let mut back = BlockCache::new(&mut *store, KeepingSource { keep: KeepingSource::new().keep, ..source });
        assert!(!back.still_kept(VRAM, 320, &kept), "dropped once: never the same number again");
    }
}
