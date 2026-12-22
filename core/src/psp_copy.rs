//! The PSP plugin's decisions (renderer/psp), as plain functions so they
//! are tested here on the PC: which VRAM it copies and when, the GE sync
//! wait, the copy-method choice, the GE probe's lists, and the line in
//! Adrenaline's plugins.txt that loads it (written by the Vita side). The
//! plugin only adds the memory accesses (protocol: [`crate::psp_link`]).

use crate::vram_requests::{VramRange, MAX_RANGES, VRAM_SIZE};

/// The change check compares this many words of every block of this size
/// with the copy. Reads of VRAM and of the (uncached) copy are slow, ~3 us
/// per block, and the check of the recent ranges runs in the game's thread.
/// A reload rewrites whole blocks, so 2 words find it; the rolling refresh
/// catches the rest.
pub const CHECK_BLOCK_BYTES: u32 = 1024;
pub const CHECK_WORDS_PER_BLOCK: u32 = 2;
/// Reading VRAM is slow in the emulator (~30 us per KiB): per frame the copy
/// thread refreshes at most this many bytes, cycling through all ranges,
/// for changes the samples miss.
pub const REFRESH_BYTES_PER_FRAME: u32 = 4 * 1024;
/// At a list's enqueue the recent ranges are copied whole, not checked by
/// samples, while they fit this many bytes (the Vita side's default for
/// `VramRequestTable::whole_bytes`; 0 = samples only, as before 2026-11-17).
/// MTX keeps the vertices of its menu's 20 background tiles in VRAM and
/// animates their positions during the rider <-> bike wipe; the samples (2
/// words per KiB) hit the tiles' constant UVs and colours, so the copy kept
/// old positions and the Vita drew the tiles where the game had moved them
/// away from, over leftover texture memory (photo-like tiles for ~8 frames,
/// until the rolling refresh came by). The plugin's memcpy copies VRAM at
/// ~6.8 us per KiB (MTX menu: ~116 KiB, ~0.9 ms per enqueue).
pub const WHOLE_AT_ENQUEUE_BYTES: u32 = 256 * 1024;

/// What a VRAM copy of `size` bytes at `offset` really copies: the offset
/// aligned down to a word, the size rounded up to one; None when that is
/// empty or leaves VRAM.
pub fn copy_span(offset: u32, size: u32) -> Option<(u32, u32)> {
    let offset = offset & !3;
    let size = size.checked_add(3)? & !3;
    (offset < VRAM_SIZE && size != 0 && size <= VRAM_SIZE - offset).then_some((offset, size))
}

/// Copies are made in pieces of at most this many bytes, each with
/// interrupts off (`copy_pieces`). A copy the game's thread could interrupt
/// held the VRAM words its loop had just read: the game moved data in VRAM,
/// its enqueue-time copy wrote the new bytes, and when the copy thread went
/// on (the game waiting for the Vita's walk) it stored the old ones over
/// them. MHF (2026-11-20): one 64-byte line of the hunter's vertices with
/// old bytes until the next enqueue, a one-frame streak (the bytes at
/// 0x040ED680 were those the game had moved to 0x040EB680, or zeros).
/// ~7 us per KiB with memcpy: 4 KiB keeps interrupts off for ~30 us.
pub const COPY_PIECE_BYTES: u32 = 4 * 1024;

/// `size` bytes at `offset` as pieces (offset, size) of at most
/// [`COPY_PIECE_BYTES`], in order, covering them exactly.
pub fn copy_pieces(offset: u32, size: u32) -> impl Iterator<Item = (u32, u32)> {
    let end = offset.saturating_add(size);
    (offset..end).step_by(COPY_PIECE_BYTES as usize).map(move |at| (at, (end - at).min(COPY_PIECE_BYTES)))
}

/// The PSP's data cache line: cache maintenance works on whole lines.
pub const CACHE_LINE_BYTES: u32 = 64;

/// The whole cache lines covering `size` bytes at `address` (start and size
/// multiples of [`CACHE_LINE_BYTES`]), for the cached copy methods' cache
/// maintenance before they read VRAM through the cache.
///
/// sceKernelDcacheInvalidateRange refuses a range that is not line-aligned
/// (as PPSSPP has it: SCE_KERNEL_ERROR_CACHE_ALIGNMENT) and does nothing,
/// and the copies are only word-aligned (`copy_span`): lines of VRAM cached
/// by an earlier copy could stay and be read again after the game rewrote
/// VRAM. So the plugin writes the covering lines back and invalidates them
/// (sceKernelDcacheWritebackInvalidateRange; a plain invalidate of the
/// wider range would drop the game's own unwritten bytes next to ours), and
/// writes the copy's lines back whole. A precaution: suspected for MHF's
/// one-line streaks (2026-11-20), but an A/B (debug `copyverify 2`, 2 x 150
/// s each) showed no difference; their cause was `copy_pieces`.
pub fn cache_line_span(address: u32, size: u32) -> (u32, u32) {
    let start = address & !(CACHE_LINE_BYTES - 1);
    let end = address.saturating_add(size).saturating_add(CACHE_LINE_BYTES - 1) & !(CACHE_LINE_BYTES - 1);
    (start, end - start)
}

/// The word (index into the block) of the change check's `sample`: spread
/// over the block, at different columns (texture rows are often 64-512
/// bytes).
pub const fn sample_word(sample: u32) -> u32 {
    sample * (CHECK_BLOCK_BYTES / 4 / CHECK_WORDS_PER_BLOCK) + (sample * 9) % 32
}

/// The ranges the plugin has copied in full and keeps up to date.
#[derive(Clone, Copy, Debug)]
pub struct KnownRanges {
    pub ranges: [VramRange; MAX_RANGES],
    pub count: usize,
}

impl Default for KnownRanges {
    fn default() -> Self {
        Self::new()
    }
}

impl KnownRanges {
    pub const fn new() -> Self {
        KnownRanges { ranges: [VramRange { offset: 0, size: 0 }; MAX_RANGES], count: 0 }
    }

    pub fn ranges(&self) -> &[VramRange] {
        &self.ranges[..self.count.min(MAX_RANGES)]
    }

    /// Whether exactly this range is known (then it needn't be copied in
    /// full when the table changes).
    pub fn is_known(&self, offset: u32, size: u32) -> bool {
        self.ranges().iter().any(|range| range.offset == offset && range.size == size)
    }

    /// Whether the block at `block` overlaps one of the ranges in `mask`.
    pub fn in_ranges(&self, block: u32, mask: u32) -> bool {
        self.ranges().iter().enumerate().any(|(i, range)| {
            mask & (1 << i) != 0
                && u64::from(block) + u64::from(CHECK_BLOCK_BYTES) > u64::from(range.offset)
                && u64::from(block) < u64::from(range.offset) + u64::from(range.size)
        })
    }

    /// At a list's enqueue: the recent ranges (bit set in `recent_mask`)
    /// copied whole with `copy(offset, size)`, in table order, those that
    /// still fit `budget` bytes. Returns the mask of the ranges copied (the
    /// change check skips them).
    pub fn copy_recent_whole(&self, recent_mask: u32, budget: u32, mut copy: impl FnMut(u32, u32)) -> u32 {
        let (mut done, mut left) = (0u32, budget);
        for (i, range) in self.ranges().iter().enumerate() {
            if (recent_mask >> i) & 1 == 0 {
                continue;
            }
            let Some((offset, size)) = copy_span(range.offset, range.size) else {
                continue;
            };
            if size > left {
                continue;
            }
            copy(offset, size);
            left -= size;
            done |= 1 << i;
        }
        done
    }

    /// The change check over the recent ranges (`recent`, bit set in
    /// `recent_mask`) or the others; the others skip blocks a recent range
    /// also covers (those may hold what the frame on its way to the Vita was
    /// drawn with). `differs(block, word)`: VRAM and the copy differ at that
    /// word of the block; `copy(block)` copies the block again. Returns the
    /// blocks copied.
    pub fn changed_blocks(
        &self,
        recent_mask: u32,
        recent: bool,
        mut differs: impl FnMut(u32, u32) -> bool,
        mut copy: impl FnMut(u32),
    ) -> u32 {
        let mut changed = 0;
        for (i, range) in self.ranges().iter().enumerate() {
            if ((recent_mask >> i) & 1 != 0) != recent {
                continue;
            }
            let end = range.offset.saturating_add(range.size).min(VRAM_SIZE);
            let mut block = range.offset & !(CHECK_BLOCK_BYTES - 1);
            while block < end {
                if !(!recent && self.in_ranges(block, recent_mask))
                    && (0..CHECK_WORDS_PER_BLOCK).any(|sample| differs(block, sample_word(sample)))
                {
                    copy(block);
                    changed += 1;
                }
                block += CHECK_BLOCK_BYTES;
            }
        }
        changed
    }
}

/// Where the rolling refresh is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Refresh {
    range: usize,
    offset: u32,
}

impl Refresh {
    pub const fn new() -> Self {
        Refresh { range: 0, offset: 0 }
    }

    /// The next `budget` bytes of the ranges, as `copy(offset, size)` calls,
    /// going on to the next range (and round) as each is done.
    pub fn step(&mut self, known: &KnownRanges, budget: u32, mut copy: impl FnMut(u32, u32)) {
        let ranges = known.ranges();
        if ranges.is_empty() {
            return;
        }
        let mut budget = budget;
        let mut steps = 0;
        while budget > 0 && steps < ranges.len() + 1 {
            if self.range >= ranges.len() {
                self.range = 0;
            }
            // `get`, not indexing: the PSP plugin links no panic path.
            let Some(&range) = ranges.get(self.range) else { return };
            let chunk = range.size.saturating_sub(self.offset).min(budget);
            if chunk > 0 {
                copy(range.offset.wrapping_add(self.offset), chunk);
            }
            budget -= chunk;
            self.offset += chunk;
            if self.offset >= range.size {
                self.range += 1;
                self.offset = 0;
            }
            steps += 1;
        }
    }
}

/// The GE sync wait's state: after a wait that timed out the plugin doesn't
/// wait again until the Vita side has handled the events written up to the
/// timeout, so a stuck Vita side can't stall the game. (Waiting only until
/// it was caught up at the moment of a sync never happened while it ran a
/// little behind: the sync then stayed off for good.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncStall {
    stalled: bool,
    /// `write_count` when the last wait timed out.
    stalled_at: u32,
}

impl SyncStall {
    pub const fn new() -> Self {
        SyncStall { stalled: false, stalled_at: 0 }
    }

    /// Whether the game should wait now: the Vita side has `handled`
    /// events, `written` are in the ring (both counts wrap).
    pub fn should_wait(&mut self, handled: u32, written: u32) -> bool {
        if self.stalled && reached(handled, self.stalled_at) {
            self.stalled = false;
        }
        !self.stalled && !reached(handled, written)
    }

    /// The wait gave up with `written` events in the ring.
    pub fn timed_out(&mut self, written: u32) {
        self.stalled = true;
        self.stalled_at = written;
    }
}

/// Lists in VRAM followed at once by [`StallCopies`] (the GE's queue holds
/// a few; one list a frame is usual).
pub const STALL_LISTS: usize = 8;
/// At most this many bytes released by one enqueue or stall update are
/// copied (in the game's thread, ~6.8 us per KiB): a bigger step is left to
/// the copy's other ways, as before.
pub const STALL_COPY_MAX_BYTES: u32 = WHOLE_AT_ENQUEUE_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StallList {
    id: i32,
    /// Physical address up to which the list's words were copied.
    copied_to: u32,
}

/// The words of a display list in VRAM that the GE may run, copied as the
/// game releases them. The GE runs a list up to its stall address, so once
/// the game moves the stall (sceGeListUpdateStallAddr) or enqueues a list
/// with one, the words before it are final for this run of the list: the
/// plugin copies the newly released range `[previous stall, new stall)` into
/// the copy before the Vita side hears of the update, and the walk reads
/// what the GE runs.
///
/// Why: the copy keeps a list's VRAM blocks current only at enqueues (the
/// whole copy, taken before the game writes the list's commands), at GE
/// syncs (2 samples per KiB) and in the copy thread. A game that writes its
/// list at the same VRAM address every frame (Phantasy Star Portable,
/// 0x04130000) is walked through the previous frame's words, which is
/// harmless while they are the same. When the title's list became the
/// menu's, shorter by 0x144 bytes, the new FINISH/END lay where the copy
/// still held the title's commands: the walk ran to the final stall, never
/// saw an END, and the list stayed pending (with every list after it) until
/// the GE reused its id 64 lists later: the picture froze for ~2.1 s at
/// every title start (2026-12-21).
#[derive(Clone, Copy, Debug)]
pub struct StallCopies {
    lists: [Option<StallList>; STALL_LISTS],
    next: usize,
}

impl Default for StallCopies {
    fn default() -> Self {
        Self::new()
    }
}

impl StallCopies {
    pub const fn new() -> Self {
        StallCopies { lists: [None; STALL_LISTS], next: 0 }
    }

    /// sceGeListEnQueue(Head) returned `id` for `list` with `stall` (0: no
    /// stall, the whole list runs): the VRAM range to copy now, as
    /// (offset in VRAM, bytes), if any. A list in VRAM with a stall is
    /// followed from here on.
    pub fn enqueued(&mut self, id: i32, list: u32, stall: u32) -> Option<(u32, u32)> {
        if id < 0 {
            return None;
        }
        let followed = (stall != 0 && in_vram(physical(list))).then(|| StallList { id, copied_to: physical(stall) });
        // The slot this id had, else the next one in turn. (No indexing: the
        // PSP plugin links no panic path.)
        let slot = match self.lists.iter_mut().find(|list| list.is_some_and(|list| list.id == id)) {
            Some(slot) => slot,
            None => {
                let next = self.next;
                self.next = (next + 1) % STALL_LISTS;
                self.lists.get_mut(next)?
            }
        };
        *slot = followed;
        followed.and_then(|_| released(physical(list), physical(stall)))
    }

    /// sceGeListUpdateStallAddr(`id`, `stall`): the VRAM range the update
    /// releases, as (offset in VRAM, bytes), if the list is followed and the
    /// stall moved on within VRAM. A stall that went back or elsewhere (the
    /// list jumped) is followed from there without a copy.
    pub fn stall_moved(&mut self, id: i32, stall: u32) -> Option<(u32, u32)> {
        let list = self.lists.iter_mut().flatten().find(|list| list.id == id)?;
        let stall = physical(stall);
        let range = released(list.copied_to, stall);
        list.copied_to = stall;
        range
    }
}

/// A stall update of a game: its event's args (queue id, stall address
/// first) and the VRAM range it releases ([`StallCopies::stall_moved`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StallUpdate {
    pub args: [u32; 4],
    pub range: Option<(u32, u32)>,
}

/// The stall update of a list in VRAM held back until the game's next one,
/// or its next GE call or flip, and copied only then.
///
/// Why: the words before a stall are what the GE *may* run, but a game can
/// still be writing them while the GE is busy further back. Phantasy Star
/// Portable's menus put each text's vertices into the list itself, release
/// the PRIM that draws them and write them after that. Its GE reads them
/// some 100 us later; our copy, taken at the stall update, still had the
/// frame before's bytes there. They are the same while the menu stands
/// still, so it showed only when the text's place in the list moved: the
/// whole text gone for a frame at a cursor move in the character creator
/// (58 of the copy's 64-byte lines old, 2026-12-22).
///
/// By the update after it such a write was over at every layout change
/// measured, and a game that waits for the GE has to be done with it. The
/// copy is made once, as before, only later. The update that ends the list (END right before its
/// stall) has nothing left to be written and goes out at once: the walk is
/// done no later than before, as nothing follows it.
#[derive(Clone, Copy, Debug, Default)]
pub struct StallHold {
    held: Option<StallUpdate>,
}

impl StallHold {
    pub const fn new() -> Self {
        StallHold { held: None }
    }

    /// A new update; `last_word`: the list's word right before its stall
    /// (0 if it releases nothing in VRAM). The updates to copy and send now,
    /// in this order: the one held, then this one if it needn't wait.
    pub fn moved(&mut self, update: StallUpdate, last_word: u32) -> [Option<StallUpdate>; 2] {
        let before = self.held.take();
        let ends = (last_word >> 24) as u8 == crate::command::op::END;
        if update.range.is_none() || ends {
            return [before, Some(update)];
        }
        self.held = Some(update);
        [before, None]
    }

    /// Whether an update is held back.
    pub fn is_holding(&self) -> bool {
        self.held.is_some()
    }

    /// The update held back, to be copied and sent now: another event or a
    /// wait for the GE follows.
    pub fn take(&mut self) -> Option<StallUpdate> {
        self.held.take()
    }
}

fn physical(address: u32) -> u32 {
    address & 0x0FFF_FFFF
}

fn in_vram(address: u32) -> bool {
    (crate::vram_requests::VRAM_START..crate::vram_requests::VRAM_START + VRAM_SIZE).contains(&address)
}

/// `[from, to)` (physical) as a VRAM range to copy: inside VRAM, not empty,
/// at most [`STALL_COPY_MAX_BYTES`].
fn released(from: u32, to: u32) -> Option<(u32, u32)> {
    let start = crate::vram_requests::VRAM_START;
    (to > from && in_vram(from) && to <= start + VRAM_SIZE && to - from <= STALL_COPY_MAX_BYTES).then(|| (from - start, to - from))
}

/// Whether the copy thread starves: it runs below every thread of the game
/// and gets its time when the game idles, once a frame in most games. Need
/// for Speed Underground Rivals never idles in a race: requests stayed
/// uncopied for over 130 frames on end (2026-12-12), and every texture new to
/// the picture waited for them, Sony's picture shown meanwhile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopierWatch {
    /// The copy thread's runs as of the last flip, which woke it.
    runs: u32,
}

impl CopierWatch {
    pub const fn new() -> Self {
        CopierWatch { runs: 0 }
    }

    /// At a flip: true if a request waits (`pending`) and the copy thread,
    /// woken at the last flip, has finished no run since (`runs`, its count
    /// so far): it is then raised for that copy. A game that idles once a
    /// frame never gets there, also when the request came after the idling.
    pub fn starved_at_flip(&mut self, runs: u32, pending: bool) -> bool {
        let ran = runs != core::mem::replace(&mut self.runs, runs);
        pending && !ran
    }
}

/// The copy hold's longest wait (`psp_link::VramRequestTable::hold_active`):
/// the GPU finishes a frame ~55-90 ms after the game's flip (MHF's quest),
/// and the display reports it at its next pass.
pub const HOLD_TIMEOUT_US: u32 = 200_000;

/// The copy hold's state, the GE sync wait's rule with frame numbers:
/// `should_wait(done_frame, reads_frame)`; after a wait that gave up
/// (`timed_out(reads_frame)`) none until the display reports that frame
/// done, so a display that stopped drawing can't stall the game at every
/// change.
pub type CopyHold = SyncStall;

/// **Per-block stability** (`raw_arena::VRAM_DIRECT` for every game). The
/// copy hold makes drawing from the plugin's copy exact, but a game that
/// changes some VRAM every frame (MTX's race: two 1 KiB blocks of display
/// lists at each enqueue) would hold the game's thread at every change
/// (30 -> 20 fps). So the plugin marks each block it writes changed
/// bytes into as *unstable* for [`STABLE_FLIPS`] flips; the Vita side draws a
/// span from the copy only while all its blocks are stable (and copies the
/// rest as before), and tells the plugin which blocks frames in flight may
/// draw from (`psp_link::VramRequestTable::placed`). The plugin holds only
/// before writing a block that is placed and stable ([`hold_needed`]).
///
/// Why that is enough: the Vita side reads the plugin's unstable bits after
/// the plugin set them (at an enqueue, which it hears of only afterwards),
/// and a bit goes from set to clear only by flips without a change. If the
/// Vita side found a block stable and placed it, any later change of it sees
/// it stable too (nothing set the bit in between but a change, which then
/// held itself) and holds until the frames that drew from it are done. The
/// stability is only a guess at which blocks will change again; exactness
/// comes from the hold.
pub const STABLE_FLIPS: u16 = 8;
/// One bit per [`CHECK_BLOCK_BYTES`] block of VRAM.
pub const STABILITY_BLOCKS: usize = (VRAM_SIZE / CHECK_BLOCK_BYTES) as usize;
pub const STABILITY_WORDS: usize = STABILITY_BLOCKS / 32;
const _: () = assert!(STABILITY_BLOCKS.is_power_of_two() && STABILITY_WORDS.is_power_of_two());

/// The plugin's per-block record of recent changes: the flip count of each
/// block's last change and the unstable bits (the Vita side reads `bits`).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BlockStability {
    /// Bit `block % 32` of word `block / 32`: changed within the last
    /// [`STABLE_FLIPS`] flips.
    pub bits: [u32; STABILITY_WORDS],
    /// Flips counted so far (wraps; only compared for blocks whose bit is
    /// set, which `tick` clears long before a wrap).
    pub clock: u16,
    /// The clock at each block's last change.
    pub stamps: [u16; STABILITY_BLOCKS],
}

impl Default for BlockStability {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockStability {
    pub const fn new() -> Self {
        BlockStability { bits: [0; STABILITY_WORDS], clock: 0, stamps: [0; STABILITY_BLOCKS] }
    }

    /// The blocks of `size` bytes at VRAM `offset` got changed bytes.
    pub fn mark_changed(&mut self, offset: u32, size: u32) {
        // Masked indices: `blocks_of` stays inside VRAM, and the PSP plugin
        // links no panic path.
        for block in blocks_of(offset, size) {
            self.stamps[block & (STABILITY_BLOCKS - 1)] = self.clock;
            self.bits[(block / 32) & (STABILITY_WORDS - 1)] |= 1 << (block % 32);
        }
    }

    /// A flip: blocks unchanged for [`STABLE_FLIPS`] flips are stable again.
    /// Returns how many blocks are still unstable.
    pub fn tick(&mut self) -> u32 {
        self.clock = self.clock.wrapping_add(1);
        let mut unstable = 0;
        for (word_index, word) in self.bits.iter_mut().enumerate() {
            let mut rest = *word;
            while rest != 0 {
                let bit = rest.trailing_zeros();
                rest &= rest - 1;
                let block = (word_index * 32 + bit as usize) & (STABILITY_BLOCKS - 1);
                if self.clock.wrapping_sub(self.stamps[block]) >= STABLE_FLIPS {
                    *word &= !(1 << bit);
                } else {
                    unstable += 1;
                }
            }
        }
        unstable
    }
}

/// The block indices covering `size` bytes at VRAM `offset` (clipped to
/// VRAM).
pub fn blocks_of(offset: u32, size: u32) -> core::ops::Range<usize> {
    let end = offset.saturating_add(size).min(VRAM_SIZE);
    if size == 0 || offset >= end {
        return 0..0;
    }
    (offset / CHECK_BLOCK_BYTES) as usize..end.div_ceil(CHECK_BLOCK_BYTES) as usize
}

/// Whether bit `block` is set in a per-block bitmap read by `word(index)`.
fn block_bit(word: &impl Fn(usize) -> u32, block: usize) -> bool {
    word(block / 32) & (1 << (block % 32)) != 0
}

/// Whether all blocks of `size` bytes at VRAM `offset` are stable in the
/// unstable bitmap read by `unstable(word)` (Vita side, before placing).
pub fn all_stable(unstable: impl Fn(usize) -> u32, offset: u32, size: u32) -> bool {
    blocks_of(offset, size).all(|block| !block_bit(&unstable, block))
}

/// Plugin side, before writing changed bytes into `size` bytes at `offset`:
/// whether a frame in flight may draw one of those blocks from the copy:
/// placed by the Vita side (`placed(word)`) and stable now (an unstable block
/// isn't placed by any frame walked since it changed, see `STABLE_FLIPS`).
/// With `stable_only` 0 (a Vita side that places unstable blocks too) every
/// placed block counts.
pub fn hold_needed(placed: impl Fn(usize) -> u32, unstable: impl Fn(usize) -> u32, stable_only: bool, offset: u32, size: u32) -> bool {
    blocks_of(offset, size).any(|block| block_bit(&placed, block) && !(stable_only && block_bit(&unstable, block)))
}

/// The Vita side's `placed` bitmap: the blocks drawn from the copy by the
/// frames of this epoch and the one before. Bits of blocks no frame drew
/// from for a whole epoch are dropped (so a block that once held vertices
/// and now holds a texture stops holding the game), which is safe while an
/// epoch is longer than the frames in flight (~3).
#[derive(Clone, Copy, Debug)]
pub struct PlacedBlocks {
    previous: [u32; STABILITY_WORDS],
    current: [u32; STABILITY_WORDS],
    frames: u32,
}

impl Default for PlacedBlocks {
    fn default() -> Self {
        Self::new()
    }
}

/// Frames per epoch of [`PlacedBlocks`].
pub const PLACED_EPOCH_FRAMES: u32 = 64;

impl PlacedBlocks {
    pub const fn new() -> Self {
        PlacedBlocks { previous: [0; STABILITY_WORDS], current: [0; STABILITY_WORDS], frames: 0 }
    }

    /// Blocks of `size` bytes at VRAM `offset` drawn from the copy.
    pub fn place(&mut self, offset: u32, size: u32) {
        for block in blocks_of(offset, size) {
            self.current[(block / 32) & (STABILITY_WORDS - 1)] |= 1 << (block % 32);
        }
    }

    /// The blocks of word `index` drawn from the copy (`bits`).
    pub fn place_word(&mut self, index: usize, bits: u32) {
        if let Some(word) = self.current.get_mut(index) {
            *word |= bits;
        }
    }

    /// Word `index` of the bitmap to publish.
    pub fn word(&self, index: usize) -> u32 {
        let index = index & (STABILITY_WORDS - 1);
        self.previous[index] | self.current[index]
    }

    /// A recorded frame ended: every [`PLACED_EPOCH_FRAMES`] the epoch moves
    /// on (the oldest epoch's bits go).
    pub fn frame_end(&mut self) {
        self.frames += 1;
        if self.frames >= PLACED_EPOCH_FRAMES {
            self.frames = 0;
            self.previous = self.current;
            self.current = [0; STABILITY_WORDS];
        }
    }
}

/// The VRAM blocks the game's own display lists are written into, for the
/// Vita side's placing (`raw_arena::LIST_BLOCKS`): a game that writes its
/// list in VRAM bit by bit while the GE runs it (a stall address) puts the
/// vertices of its 2D quads between the commands. They are data of this one
/// frame, but a menu or HUD that stands still writes the same bytes every
/// frame, so [`BlockStability`] calls the blocks stable and the quads were
/// drawn from the copy; the next change of the HUD then had to wait for
/// the GPU in the game's thread, up to [`HOLD_TIMEOUT_US`] (Phantasy Star
/// Portable, list at 0x04130000: ~0.1-0.2 s in which the game stood still, at
/// every such change, 2026-12-21). Spans in these blocks are copied, as
/// before the copy was drawn from.
///
/// The blocks between a list's start and its stalls count
/// ([`StallCopies`]), as long as a list was there in this or the last epoch
/// ([`PlacedBlocks`]). Lists called from it and lists without a stall are
/// data the game keeps: they stay with the stability rule.
#[derive(Clone, Copy, Debug)]
pub struct ListBlocks {
    stalls: StallCopies,
    blocks: PlacedBlocks,
}

impl Default for ListBlocks {
    fn default() -> Self {
        Self::new()
    }
}

impl ListBlocks {
    pub const fn new() -> Self {
        ListBlocks { stalls: StallCopies::new(), blocks: PlacedBlocks::new() }
    }

    /// List `id` enqueued at `list` with `stall` (0: none).
    pub fn enqueued(&mut self, id: i32, list: u32, stall: u32) {
        let range = self.stalls.enqueued(id, list, stall);
        self.written(range);
    }

    /// List `id` may now run up to `stall`.
    pub fn stall_moved(&mut self, id: i32, stall: u32) {
        let range = self.stalls.stall_moved(id, stall);
        self.written(range);
    }

    fn written(&mut self, range: Option<(u32, u32)>) {
        if let Some((offset, size)) = range {
            self.blocks.place(offset, size);
        }
    }

    /// A frame ended ([`PlacedBlocks::frame_end`]).
    pub fn frame_end(&mut self) {
        self.blocks.frame_end();
    }

    /// Word `index` of the bitmap (a bit per block).
    pub fn word(&self, index: usize) -> u32 {
        self.blocks.word(index)
    }
}

/// Whether the count `handled` has reached `target` (wrapping counts).
pub fn reached(handled: u32, target: u32) -> bool {
    handled.wrapping_sub(target) as i32 >= 0
}

/// The copy method to use after the probe: the fastest of those that copied
/// correctly (`ok`: bit method - 1; `us[method - 1]`), not the VFPU one
/// (it works only in threads that have the VFPU), else word copies.
pub fn best_method(us: &[u32; 8], ok: u32) -> u32 {
    use crate::psp_link::copy_method::{METHODS, VFPU, WORDS};
    let mut best = WORDS;
    let mut best_us = u32::MAX;
    for method in 1..=METHODS {
        let index = (method - 1) as usize;
        if ok & (1 << index) != 0 && method != VFPU && us[index] < best_us {
            best_us = us[index];
            best = method;
        }
    }
    best
}

/// GE commands of the GE block-transfer probe's lists.
const GE_TRANSFER_SOURCE: u32 = 0xB2;
const GE_TRANSFER_SOURCE_WIDTH: u32 = 0xB3;
const GE_TRANSFER_DESTINATION: u32 = 0xB4;
const GE_TRANSFER_DESTINATION_WIDTH: u32 = 0xB5;
const GE_TRANSFER_SOURCE_POSITION: u32 = 0xEB;
const GE_TRANSFER_DESTINATION_POSITION: u32 = 0xEC;
const GE_TRANSFER_SIZE: u32 = 0xEE;
const GE_TRANSFER_START: u32 = 0xEA;
const GE_FINISH: u32 = 0x0F;
const GE_END: u32 = 0x0C;
/// Words of the longest probe list.
pub const GE_PROBE_LIST_WORDS: usize = 10;

/// The GE probe's list for `mode` (1 = an empty list, else a block transfer
/// of `bytes` from `from` to `to`, physical addresses, in rows of 256 32-bit
/// pixels): written into `list`, returns its length in words.
pub fn ge_probe_list(mode: u32, from: u32, to: u32, bytes: u32, list: &mut [u32; GE_PROBE_LIST_WORDS]) -> usize {
    let mut n = 0;
    let mut push = |word: u32| {
        list[n] = word;
        n += 1;
    };
    if mode != 1 {
        let rows = bytes / 1024;
        push(GE_TRANSFER_SOURCE << 24 | (from & 0xFF_FFF0));
        push(GE_TRANSFER_SOURCE_WIDTH << 24 | ((from >> 8) & 0xFF_0000) | 256);
        push(GE_TRANSFER_DESTINATION << 24 | (to & 0xFF_FFF0));
        push(GE_TRANSFER_DESTINATION_WIDTH << 24 | ((to >> 8) & 0xFF_0000) | 256);
        push(GE_TRANSFER_SOURCE_POSITION << 24);
        push(GE_TRANSFER_DESTINATION_POSITION << 24);
        push(GE_TRANSFER_SIZE << 24 | (rows.wrapping_sub(1) & 0x3FF) << 10 | (256 - 1));
        push(GE_TRANSFER_START << 24 | 1);
    }
    push(GE_FINISH << 24);
    push(GE_END << 24);
    n
}

/// One plugin's line in Adrenaline's plugins.txt
/// (ms0:/seplugins/plugins.txt), with the comment above it.
pub struct PluginsTxtEntry {
    /// The plugin's file name, as found in any line about it.
    pub file: &'static [u8],
    pub comment: &'static [u8],
    pub line: &'static [u8],
}

/// The line that loads the PSP plugin with every PSP game.
pub const PLUGINS_TXT_LINE: &[u8] = b"game, ms0:/seplugins/nativeres.prx, on";
pub const OUR_PLUGINS_TXT_ENTRY: PluginsTxtEntry = PluginsTxtEntry {
    file: b"nativeres.prx",
    comment: b"# NativeRes capture plugin, every PSP game (added by nativeres.suprx)",
    line: PLUGINS_TXT_LINE,
};

/// plugins.txt with our line added: None when it already has a line about
/// the plugin (on or off: the user's choice stays) or `out` is too small,
/// else the new file's length in `out`.
pub fn plugins_txt_with_ours(existing: &[u8], out: &mut [u8]) -> Option<usize> {
    plugins_txt_with(existing, out, &OUR_PLUGINS_TXT_ENTRY)
}

/// plugins.txt with `entry`'s line added, as [`plugins_txt_with_ours`].
pub fn plugins_txt_with(existing: &[u8], out: &mut [u8], entry: &PluginsTxtEntry) -> Option<usize> {
    let mentions = existing
        .split(|&byte| byte == b'\n')
        .any(|line| line.windows(entry.file.len()).any(|window| window.eq_ignore_ascii_case(entry.file)));
    if mentions {
        return None;
    }
    let mut length = 0;
    let mut push = |bytes: &[u8]| -> Option<()> {
        out.get_mut(length..length + bytes.len())?.copy_from_slice(bytes);
        length += bytes.len();
        Some(())
    };
    push(existing)?;
    let crlf = existing.windows(2).any(|pair| pair == b"\r\n");
    let newline: &[u8] = if crlf { b"\r\n" } else { b"\n" };
    if !existing.is_empty() && existing.last() != Some(&b'\n') {
        push(newline)?;
    }
    push(entry.comment)?;
    push(newline)?;
    push(entry.line)?;
    push(newline)?;
    Some(length)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::psp_link::copy_method;

    /// Phantasy Star Portable's list at 0x44130000 (uncached VRAM): enqueued
    /// with its stall at the start, then released in steps (the ring of
    /// 2026-12-21, list 35ab7ec4).
    #[test]
    fn stall_updates_release_the_words_before_the_stall() {
        let mut copies = StallCopies::new();
        let id = 0x35ab_7ec4;
        assert_eq!(copies.enqueued(id, 0x4413_0000, 0x4413_0000), None, "nothing released yet");
        assert_eq!(copies.stall_moved(id, 0x4413_06a8), Some((0x13_0000, 0x6a8)));
        assert_eq!(copies.stall_moved(id, 0x4413_8198), Some((0x13_06a8, 0x8198 - 0x6a8)));
        // The menu's first list: its END lies before the title's last stall.
        assert_eq!(copies.stall_moved(id, 0x4413_9ca8), Some((0x13_8198, 0x9ca8 - 0x8198)));
        assert_eq!(copies.stall_moved(id, 0x4413_b4c8), Some((0x13_9ca8, 0xb4c8 - 0x9ca8)));
        assert_eq!(copies.stall_moved(id, 0x4413_b4c8), None, "the same stall again");
        assert_eq!(copies.stall_moved(0x35ab_7e84, 0x4413_0510), None, "a list not followed");
    }

    #[test]
    fn an_enqueue_with_its_stall_ahead_releases_up_to_it() {
        let mut copies = StallCopies::new();
        assert_eq!(copies.enqueued(1, 0x0413_0000, 0x0413_0100), Some((0x13_0000, 0x100)));
        assert_eq!(copies.stall_moved(1, 0x0413_0180), Some((0x13_0100, 0x80)));
        // The id comes back for a new list: followed from its own start.
        assert_eq!(copies.enqueued(1, 0x0414_0000, 0x0414_0040), Some((0x14_0000, 0x40)));
        assert_eq!(copies.stall_moved(1, 0x0414_0080), Some((0x14_0040, 0x40)));
    }

    #[test]
    fn lists_without_a_stall_in_vram_are_not_followed() {
        let mut copies = StallCopies::new();
        assert_eq!(copies.enqueued(1, 0x0890_0000, 0x0890_0000), None, "main RAM: the Vita reads it directly");
        assert_eq!(copies.stall_moved(1, 0x0890_0100), None);
        assert_eq!(copies.enqueued(2, 0x0413_0000, 0), None, "no stall: runs to its END");
        assert_eq!(copies.stall_moved(2, 0x0413_0100), None);
        assert_eq!(copies.enqueued(-1, 0x0413_0000, 0x0413_0100), None, "the enqueue failed");
    }

    #[test]
    fn a_stall_that_goes_back_or_jumps_far_is_followed_without_a_copy() {
        let mut copies = StallCopies::new();
        copies.enqueued(1, 0x0413_0000, 0x0413_0000);
        assert_eq!(copies.stall_moved(1, 0x0413_0400), Some((0x13_0000, 0x400)));
        // The list jumped back to its buffer's start (a ring of lists).
        assert_eq!(copies.stall_moved(1, 0x0410_0040), None);
        assert_eq!(copies.stall_moved(1, 0x0410_0080), Some((0x10_0040, 0x40)), "on from the new place");
        // A step bigger than the bound, or out of VRAM.
        assert_eq!(copies.stall_moved(1, 0x0410_0080 + STALL_COPY_MAX_BYTES + 4), None);
        assert_eq!(copies.stall_moved(1, 0x0420_0040), None, "past VRAM");
    }

    #[test]
    fn more_lists_than_slots_replace_the_oldest() {
        let mut copies = StallCopies::new();
        for id in 0..STALL_LISTS as i32 + 1 {
            copies.enqueued(id, 0x0410_0000 + 0x1000 * id as u32, 0x0410_0000 + 0x1000 * id as u32);
        }
        assert_eq!(copies.stall_moved(0, 0x0410_0040), None, "the first list's slot went to the last");
        assert_eq!(copies.stall_moved(STALL_LISTS as i32, 0x0410_0000 + 0x1000 * STALL_LISTS as u32 + 0x40).map(|r| r.1), Some(0x40));
        assert_eq!(copies.stall_moved(1, 0x0410_1040), Some((0x10_1000, 0x40)));
    }

    #[test]
    fn a_copier_that_got_no_time_since_the_last_flip_starves() {
        let mut watch = CopierWatch::new();
        // A game that idles: a run per flip, requests now and then.
        assert!(!watch.starved_at_flip(1, true));
        assert!(!watch.starved_at_flip(2, true), "ran since the last flip: the request came after its run");
        assert!(!watch.starved_at_flip(2, false), "nothing to copy");
        // NFS's race: no run for frames on end.
        assert!(watch.starved_at_flip(2, true));
        assert!(watch.starved_at_flip(2, true));
        // Raised, it ran; the next request waits its frame again.
        assert!(!watch.starved_at_flip(3, true));
        assert!(watch.starved_at_flip(3, true));
    }

    #[test]
    fn blocks_of_spans() {
        assert_eq!(blocks_of(0, 1), 0..1);
        assert_eq!(blocks_of(1023, 2), 0..2, "across a block edge");
        assert_eq!(blocks_of(0x15_4400, 0x800), 0x551..0x553, "MTX's two list blocks");
        assert_eq!(blocks_of(0, 0), 0..0, "empty");
        assert_eq!(blocks_of(VRAM_SIZE - 4, 100), STABILITY_BLOCKS - 1..STABILITY_BLOCKS, "clipped to VRAM");
        assert_eq!(blocks_of(VRAM_SIZE, 4), 0..0, "past VRAM");
        assert_eq!(blocks_of(u32::MAX - 2, 8), 0..0, "no overflow");
    }

    #[test]
    fn a_changed_block_is_unstable_for_stable_flips() {
        let mut s = BlockStability::new();
        s.mark_changed(0x15_4400, 0x400);
        let bits = |s: &BlockStability| s.bits;
        assert!(!all_stable(|w| bits(&s)[w], 0x15_4400, 4));
        assert!(all_stable(|w| bits(&s)[w], 0x15_4800, 0x400), "the neighbour");
        for flip in 1..STABLE_FLIPS {
            assert_eq!(s.tick(), 1, "flip {flip}");
        }
        assert_eq!(s.tick(), 0, "stable after STABLE_FLIPS flips");
        assert!(all_stable(|w| bits(&s)[w], 0x15_4400, 4));
        // Changed every frame: never stable.
        for _ in 0..100 {
            s.mark_changed(0x15_4400, 4);
            assert_eq!(s.tick(), 1);
        }
        // Wrapping clock: a block changed at the wrap still waits its flips.
        s.clock = u16::MAX - 2;
        s.mark_changed(0, 4);
        for _ in 1..STABLE_FLIPS {
            s.tick();
            assert!(!all_stable(|w| bits(&s)[w], 0, 4));
        }
        s.tick();
        assert!(all_stable(|w| bits(&s)[w], 0, 4));
    }

    #[test]
    fn holds_only_for_placed_stable_blocks() {
        let mut s = BlockStability::new();
        let mut placed = PlacedBlocks::new();
        placed.place(0x10_0000, 0x900); // blocks 0x400..0x403
        let p = |w: usize| placed.word(w);
        assert!(hold_needed(p, |w| s.bits[w], true, 0x10_0800, 4), "placed, stable");
        assert!(!hold_needed(p, |w| s.bits[w], true, 0x10_0C00, 4), "not placed");
        s.mark_changed(0x10_0800, 4);
        assert!(!hold_needed(p, |w| s.bits[w], true, 0x10_0800, 4), "unstable: no frame since drew it");
        assert!(hold_needed(p, |w| s.bits[w], false, 0x10_0800, 4), "a Vita side placing unstable blocks too");
        assert!(hold_needed(p, |w| s.bits[w], true, 0x10_0000, 0x1000), "any block of the span");
    }

    #[test]
    fn placed_blocks_last_one_to_two_epochs() {
        let mut placed = PlacedBlocks::new();
        placed.place(0x400, 4); // block 1
        for _ in 0..PLACED_EPOCH_FRAMES {
            assert_eq!(placed.word(0), 2);
            placed.frame_end();
        }
        // Into the previous epoch: still there for a whole epoch.
        for _ in 0..PLACED_EPOCH_FRAMES {
            assert_eq!(placed.word(0), 2);
            placed.frame_end();
        }
        assert_eq!(placed.word(0), 0, "dropped after a whole epoch without a draw");
        // Placed in the last frame of an epoch: kept through the next one.
        for _ in 0..PLACED_EPOCH_FRAMES - 1 {
            placed.frame_end();
        }
        placed.place(0x800, 4);
        placed.frame_end();
        for _ in 0..PLACED_EPOCH_FRAMES {
            assert_eq!(placed.word(0), 4);
            placed.frame_end();
        }
    }

    /// MHF's streak (2026-11-20), modelled: a copy loop reads 64 bytes into
    /// registers, then stores them. `game_at` is the point where the game's
    /// thread runs: it moves the model data in VRAM and its enqueue-time copy
    /// writes the new bytes (whole, as `refresh_before_walk`). The game can
    /// only run between whole pieces when each runs with interrupts off
    /// (`copy_pieces`), but anywhere in one interruptible copy, including
    /// between a chunk's load and its store.
    fn copy_with_the_game_running(range: (u32, u32), game_at: (u32, bool), pieces: bool) -> (Vec<u8>, Vec<u8>) {
        const CHUNK: u32 = 64;
        let (offset, size) = range;
        let mut vram: Vec<u8> = (0..offset + size).map(|i| (i % 251) as u8).collect();
        let mut copy = vec![0u8; vram.len()];
        // The game: data moved down by 0x2000 (or anything new), then its own whole copy.
        let mut game_ran = false;
        let run_game = |vram: &mut Vec<u8>, copy: &mut Vec<u8>| {
            for byte in vram[offset as usize..].iter_mut() {
                *byte = byte.wrapping_add(0x55);
            }
            copy[offset as usize..].copy_from_slice(&vram[offset as usize..]);
        };
        let spans: Vec<(u32, u32)> = if pieces { copy_pieces(offset, size).collect() } else { vec![(offset, size)] };
        for (piece, piece_size) in spans {
            let mut at = piece;
            // In pieces the game can only run before a piece starts.
            if pieces && !game_ran && piece + piece_size > game_at.0 {
                run_game(&mut vram, &mut copy);
                game_ran = true;
            }
            while at < piece + piece_size {
                let held: Vec<u8> = vram[at as usize..(at + CHUNK) as usize].to_vec(); // load
                if !pieces && !game_ran && at >= game_at.0 && game_at.1 {
                    // Interruptible: between the load and the store.
                    run_game(&mut vram, &mut copy);
                    game_ran = true;
                }
                copy[at as usize..(at + CHUNK) as usize].copy_from_slice(&held); // store
                at += CHUNK;
                if !pieces && !game_ran && at > game_at.0 && !game_at.1 {
                    // Interruptible: between two chunks.
                    run_game(&mut vram, &mut copy);
                    game_ran = true;
                }
            }
        }
        (vram, copy)
    }

    #[test]
    fn the_game_never_runs_inside_a_copy_piece() {
        let range = (0x2000, 4 * COPY_PIECE_BYTES);
        let differing_lines = |(vram, copy): (Vec<u8>, Vec<u8>)| {
            (range.0..range.0 + range.1).step_by(64).filter(|&at| vram[at as usize..at as usize + 64] != copy[at as usize..at as usize + 64]).count()
        };
        // One interruptible copy, the game in the middle of a chunk: the
        // resumed copy stores one line of old bytes over the game's copy.
        let middle = range.0 + 0x1680;
        assert_eq!(differing_lines(copy_with_the_game_running(range, (middle, true), false)), 1, "the glitch: one stale line");
        assert_eq!(differing_lines(copy_with_the_game_running(range, (middle, false), false)), 0, "between chunks it is harmless");
        // In pieces with interrupts off the game runs only between pieces,
        // and every later piece reads the new bytes.
        for game_at in [range.0, middle, range.0 + COPY_PIECE_BYTES, range.0 + range.1 - 64] {
            for between_load_and_store in [true, false] {
                let result = copy_with_the_game_running(range, (game_at, between_load_and_store), true);
                assert_eq!(differing_lines(result), 0, "game at {game_at:#x}");
            }
        }
    }

    #[test]
    fn copies_go_in_pieces_that_cover_the_range_exactly() {
        // MHF's glitch: a range over the hunter's vertices, copied whole.
        let pieces: Vec<(u32, u32)> = copy_pieces(0x0C_C1CC, 0x2_1600).collect();
        assert_eq!(pieces.first(), Some(&(0x0C_C1CC, COPY_PIECE_BYTES)));
        let mut at = 0x0C_C1CC;
        for &(offset, size) in &pieces {
            assert_eq!(offset, at, "in order, no gap");
            assert!(size > 0 && size <= COPY_PIECE_BYTES);
            at += size;
        }
        assert_eq!(at, 0x0C_C1CC + 0x2_1600, "the whole range");
        assert_eq!(copy_pieces(0x100, 1024).collect::<Vec<_>>(), [(0x100, 1024)], "a block is one piece");
        assert_eq!(copy_pieces(0x100, 0).count(), 0);
        assert_eq!(copy_pieces(0, 2 * COPY_PIECE_BYTES).count(), 2);
    }

    #[test]
    fn cache_maintenance_covers_whole_lines() {
        // MHF's glitch: a word-aligned copy over the hunter's vertices; the
        // stale line 0x040ED680..0x040ED6C0 lies inside, the ends are partial.
        let (start, size) = cache_line_span(0x040E_D664, 0x9A);
        assert_eq!((start, size), (0x040E_D640, 0xC0));
        assert!(start <= 0x040E_D680 && 0x040E_D6C0 <= start + size);
        for (address, size) in [(0x0400_0000, 64), (0x0400_0004, 4), (0x0400_003C, 8), (0x0400_0040, 0x10000), (0x041F_FFFC, 4)] {
            let (start, covered) = cache_line_span(address, size);
            assert_eq!((start % CACHE_LINE_BYTES, covered % CACHE_LINE_BYTES), (0, 0), "{address:#x}+{size}");
            assert!(start <= address && address + size <= start + covered, "{address:#x}+{size}");
            assert!(covered < size + 2 * CACHE_LINE_BYTES, "{address:#x}+{size}: no more than the partial lines");
        }
        assert_eq!(cache_line_span(0x0400_0040, 0x10000), (0x0400_0040, 0x10000), "aligned stays as it is");
    }

    fn known(ranges: &[(u32, u32)]) -> KnownRanges {
        let mut known = KnownRanges::new();
        for (i, &(offset, size)) in ranges.iter().enumerate() {
            known.ranges[i] = VramRange { offset, size };
        }
        known.count = ranges.len();
        known
    }

    #[test]
    fn copy_span_rounds_and_stays_in_vram() {
        assert_eq!(copy_span(0x1002, 5), Some((0x1000, 8)));
        assert_eq!(copy_span(0, 0), None);
        assert_eq!(copy_span(VRAM_SIZE, 4), None);
        assert_eq!(copy_span(VRAM_SIZE - 4, 4), Some((VRAM_SIZE - 4, 4)));
        assert_eq!(copy_span(VRAM_SIZE - 4, 8), None);
        // Sizes near 4 GiB don't wrap into small ones (the Vita writes the
        // table; a bad entry must not copy anything).
        assert_eq!(copy_span(0, u32::MAX), None);
        assert_eq!(copy_span(0, u32::MAX - 3), None);
    }

    #[test]
    fn samples_are_the_c_plugins_words() {
        // main.c: k * (1024 / 4 / 2) + (k * 9) % 32
        assert_eq!(sample_word(0), 0);
        assert_eq!(sample_word(1), 128 + 9);
        assert!(sample_word(CHECK_WORDS_PER_BLOCK - 1) < CHECK_BLOCK_BYTES / 4);
    }

    #[test]
    fn known_ranges_and_overlap() {
        let known = known(&[(0x1000, 0x800), (0x4000, 0x400)]);
        assert!(known.is_known(0x1000, 0x800));
        assert!(!known.is_known(0x1000, 0x400));
        // Blocks touching range 0 (bit 0).
        assert!(!known.in_ranges(0x0C00, 1)); // 0x0C00..0x1000 ends where the range starts
        assert!(known.in_ranges(0x1000, 1));
        assert!(known.in_ranges(0x1400, 1));
        assert!(!known.in_ranges(0x1800, 1)); // range ends at 0x1800
        assert!(!known.in_ranges(0x1400, 2)); // not in mask
        // A range near the top of the address space doesn't wrap.
        let high = self::known(&[(u32::MAX - 0x100, 0x200)]);
        assert!(!high.in_ranges(0, 1));
    }

    #[test]
    fn changed_blocks_recent_and_others() {
        // Range 0 recent (0x0000..0x1000), range 1 not (0x0800..0x2000,
        // overlapping range 0's second half).
        let known = known(&[(0x0000, 0x1000), (0x0800, 0x1800)]);
        let all_differ = |_block: u32, _word: u32| true;
        let mut copied = [0u32; 16];
        let mut n = 0;
        let changed = known.changed_blocks(0b01, true, all_differ, |block| {
            copied[n] = block;
            n += 1;
        });
        assert_eq!(changed, 4);
        assert_eq!(&copied[..n], &[0x000, 0x400, 0x800, 0xC00]);
        // The others: range 1's blocks, minus those range 0 covers.
        n = 0;
        let changed = known.changed_blocks(0b01, false, all_differ, |block| {
            copied[n] = block;
            n += 1;
        });
        assert_eq!(changed, 4);
        assert_eq!(&copied[..n], &[0x1000, 0x1400, 0x1800, 0x1C00]);
        // Nothing differs: nothing copied.
        assert_eq!(known.changed_blocks(0b01, true, |_, _| false, |_| panic!()), 0);
        // Only the second sample of block 0x400 differs.
        let changed = known.changed_blocks(0b01, true, |block, word| block == 0x400 && word == sample_word(1), |block| {
            assert_eq!(block, 0x400)
        });
        assert_eq!(changed, 1);
    }

    /// MTX rider <-> bike select (2026-11-17, "graphics glitch again"): the
    /// 20 background tiles are triangle strips whose vertices MTX keeps in
    /// VRAM (0x041C29D4.., 4 vertices of 16 bytes per tile) and moves during
    /// the wipe. Only the positions change; the change check's two words in
    /// the block are a UV and a colour, so it found nothing and the copy kept
    /// the old positions (tiles drawn in a grid over leftover texture memory
    /// for ~8 frames; Sony's picture clean). Copied whole at the enqueue,
    /// the copy has the new positions.
    #[test]
    fn moved_vertices_the_samples_miss_are_copied_whole_at_the_enqueue() {
        const BLOCK_WORDS: usize = (CHECK_BLOCK_BYTES / 4) as usize;
        let block = 0x1C_2800u32;
        let known = known(&[(block, 2 * CHECK_BLOCK_BYTES)]);
        // vtype 0x13a, 16 bytes per vertex: u, v (16 bit); colour (16 bit),
        // normal x, y; normal z, pad, x; y, z (positions 16 bit). The wipe
        // moves the tiles sideways: only the x halfwords change.
        let tiles = |moved: i16| {
            let mut words = vec![0u32; 2 * BLOCK_WORDS];
            let first = (0x29D4 - 0x2800) / 4;
            for tile in 0..20 {
                for vertex in 0..4 {
                    let at = first + tile * 16 + vertex * 4;
                    let x = (96 * (tile % 5) as i16 + 96 * (vertex as i16 & 1)).wrapping_add(moved);
                    let (y, z) = (97 * (tile / 5) as i16 + 97 * (vertex as i16 >> 1), 300i16);
                    words[at] = 0x0080_0000 | vertex as u32;
                    words[at + 1] = 0x7F00_FFFF;
                    words[at + 2] = (x as u16 as u32) << 16 | 0x7F;
                    words[at + 3] = (z as u16 as u32) << 16 | y as u16 as u32;
                }
            }
            words
        };
        let vram = tiles(-37); // the game moved every tile
        let mut copy = tiles(0);
        let differs = |b: u32, word: u32| {
            let index = ((b - block) / 4 + word) as usize;
            vram[index] != copy[index]
        };
        assert_eq!(known.changed_blocks(1, true, differs, |_| {}), 0, "the samples see nothing (the bug)");

        let whole = known.copy_recent_whole(1, WHOLE_AT_ENQUEUE_BYTES, |offset, size| {
            let (from, count) = (((offset - block) / 4) as usize, (size / 4) as usize);
            copy[from..from + count].copy_from_slice(&vram[from..from + count]);
        });
        assert_eq!(whole, 1);
        assert_eq!(copy, vram, "the new positions");
    }

    #[test]
    fn whole_copies_stay_within_the_budget_and_skip_the_others() {
        // Range 0 recent and small, 1 not recent, 2 recent but too big for
        // what is left, 3 recent and fits.
        let known = known(&[(0x0000, 0x400), (0x1000, 0x400), (0x2000, 0x8000), (0xA000, 0x400)]);
        let mut copied = Vec::new();
        let whole = known.copy_recent_whole(0b1101, 0x1000, |offset, size| copied.push((offset, size)));
        assert_eq!(copied, [(0x0000, 0x400), (0xA000, 0x400)]);
        assert_eq!(whole, 0b1001, "range 2 is left to the samples");
        assert_eq!(known.copy_recent_whole(0b1101, 0, |_, _| panic!("budget 0: samples only")), 0);
    }

    #[test]
    fn changed_blocks_stop_at_vram_end() {
        let known = known(&[(VRAM_SIZE - 0x400, 0x10000)]);
        let mut blocks = 0;
        known.changed_blocks(1, true, |_, _| true, |block| {
            assert!(block < VRAM_SIZE);
            blocks += 1;
        });
        assert_eq!(blocks, 1);
    }

    #[test]
    fn refresh_cycles_through_all_ranges() {
        let known = known(&[(0x0000, 0x1800), (0x8000, 0x400)]);
        let mut refresh = Refresh::new();
        let mut copies = [(0u32, 0u32); 8];
        let mut n = 0;
        let mut record = |offset, size| {
            copies[n] = (offset, size);
            n += 1;
        };
        refresh.step(&known, 0x1000, &mut record);
        refresh.step(&known, 0x1000, &mut record);
        // Round 1: 0x1000 of range 0; round 2: its last 0x800, range 1's
        // 0x400, then range 0 again from its start.
        assert_eq!(&copies[..n], &[(0x0000, 0x1000), (0x1000, 0x800), (0x8000, 0x400), (0x0000, 0x400)]);
        // No ranges: nothing (the C plugin read a stale entry here).
        let mut empty = Refresh::new();
        empty.step(&KnownRanges::new(), 0x1000, |_, _| panic!());
    }

    #[test]
    fn refresh_skips_empty_ranges() {
        let known = known(&[(0x0000, 0), (0x4000, 0x400)]);
        let mut refresh = Refresh::new();
        let mut copied = 0;
        refresh.step(&known, 0x1000, |offset, size| {
            assert_eq!((offset, size), (0x4000, 0x400));
            copied += 1;
        });
        assert!(copied >= 1);
    }

    #[test]
    fn copy_hold_waits_for_the_frames_that_read_the_copy() {
        let mut hold = CopyHold::new();
        assert!(hold.should_wait(9, 10), "frame 10 read the copy, the GPU is done up to 9");
        assert!(!hold.should_wait(10, 10));
        assert!(!hold.should_wait(12, 10), "done ahead of the last frame that read it");
        assert!(hold.should_wait(u32::MAX, 0), "frame numbers wrap");
        hold.timed_out(20);
        assert!(!hold.should_wait(15, 21), "gave up: no wait until frame 20 is done");
        assert!(hold.should_wait(20, 21), "then again");
    }

    #[test]
    fn sync_stall_waits_again_once_caught_up() {
        let mut stall = SyncStall::new();
        assert!(!stall.should_wait(10, 10), "caught up: no wait");
        assert!(stall.should_wait(9, 10));
        stall.timed_out(12);
        assert!(!stall.should_wait(11, 14), "stalled until the events up to the timeout are handled");
        assert!(stall.should_wait(12, 14), "handled up to the timeout: waits again");
        // Wrapping counts.
        let mut stall = SyncStall::new();
        stall.timed_out(u32::MAX);
        assert!(!stall.should_wait(u32::MAX - 1, 3));
        assert!(stall.should_wait(0, 3));
        assert!(reached(1, u32::MAX));
    }

    #[test]
    fn best_method_is_the_fastest_correct_one_but_not_vfpu() {
        // The C plugin's live probe (MTX, 2026-11-14): words 2843, cached
        // 687, unrolled 1068, vfpu 421, memcpy 358; both DMA ways failed (ok
        // mask 0x76: words, cached, unrolled, vfpu, memcpy).
        let us = [0, 2843, 687, 0, 1068, 421, 358, 0];
        assert_eq!(best_method(&us, 0x76), copy_method::MEMCPY);
        // VFPU alone fastest and correct: not chosen.
        assert_eq!(best_method(&[9, 9, 9, 9, 9, 1, 9, 0], 1 << 5 | 1 << 2), copy_method::CACHED);
        // Nothing correct: words.
        assert_eq!(best_method(&us, 0), copy_method::WORDS);
    }

    #[test]
    fn ge_probe_lists_are_the_c_plugins() {
        let mut list = [0; GE_PROBE_LIST_WORDS];
        assert_eq!(ge_probe_list(1, 0, 0, 0, &mut list), 2);
        assert_eq!(&list[..2], &[0x0F00_0000, 0x0C00_0000]);
        // Mode 4: VRAM -> the copy area, 64 KiB.
        let n = ge_probe_list(4, 0x041F_0000, 0x0BFF_0000, 0x10000, &mut list);
        assert_eq!(n, 10);
        assert_eq!(
            &list[..n],
            &[
                0xB21F_0000,
                0xB304_0100,
                0xB4FF_0000,
                0xB50B_0100,
                0xEB00_0000,
                0xEC00_0000,
                0xEE00_FCFF, // 64 rows: (63 << 10) | 255
                0xEA00_0001,
                0x0F00_0000,
                0x0C00_0000
            ]
        );
    }

    #[test]
    fn plugins_txt_gets_our_line_once() {
        let mut out = [0u8; 512];
        let n = plugins_txt_with_ours(b"", &mut out).unwrap();
        let text = &out[..n];
        assert!(text.ends_with(b"game, ms0:/seplugins/nativeres.prx, on\n"));
        assert!(text.starts_with(b"# NativeRes"));
        // Again: already there.
        let mut again = [0u8; 512];
        assert_eq!(plugins_txt_with_ours(text, &mut again), None);
        // Turned off by the user: stays off.
        assert_eq!(plugins_txt_with_ours(b"game, ms0:/seplugins/NativeRes.prx, off\n", &mut again), None);
    }

    #[test]
    fn plugins_txt_keeps_the_users_lines_and_newlines() {
        let mut out = [0u8; 512];
        let n = plugins_txt_with_ours(b"vsh, ms0:/seplugins/a.prx, on\r\ngame, ms0:/b.prx, on", &mut out).unwrap();
        assert_eq!(
            &out[..n],
            &b"vsh, ms0:/seplugins/a.prx, on\r\ngame, ms0:/b.prx, on\r\n# NativeRes capture plugin, every PSP game (added by nativeres.suprx)\r\ngame, ms0:/seplugins/nativeres.prx, on\r\n"[..]
        );
        // Too small a buffer: nothing.
        let mut small = [0u8; 16];
        assert_eq!(plugins_txt_with_ours(b"vsh, ms0:/x.prx, on\n", &mut small), None);
    }

    #[test]
    fn plugins_txt_takes_another_plugins_line_beside_ours() {
        const OTHER: PluginsTxtEntry =
            PluginsTxtEntry { file: b"other_tool.prx", comment: b"# another tool", line: b"vsh, ms0:/seplugins/other_tool.prx, on" };
        let mut out = [0u8; 512];
        let n = plugins_txt_with(b"game, ms0:/seplugins/nativeres.prx, on\n", &mut out, &OTHER).unwrap();
        assert_eq!(
            &out[..n],
            &b"game, ms0:/seplugins/nativeres.prx, on\n# another tool\nvsh, ms0:/seplugins/other_tool.prx, on\n"[..]
        );
        let mut again = [0u8; 512];
        assert_eq!(plugins_txt_with(&out[..n], &mut again, &OTHER), None);
        // Ours is still added to a file with only the other line.
        assert!(plugins_txt_with_ours(b"vsh, ms0:/seplugins/other_tool.prx, on\n", &mut again).is_some());
    }

    /// Phantasy Star Portable's HUD in small: its list at 0x04130000, written
    /// anew every frame between the enqueue and the stall updates, holds the
    /// quads' vertices; the bytes stay the same for 20 frames, then one
    /// changes. Returns how often the plugin held the game's thread for it.
    fn holds_for_a_list_with_its_vertices(list_rule: bool) -> u32 {
        const LIST: u32 = 0x0413_0000;
        const VERTICES: (u32, u32) = (0x13_0AC8, 0x40);
        let (mut stability, mut placed, mut lists) = (BlockStability::new(), PlacedBlocks::new(), ListBlocks::new());
        let mut holds = 0;
        for frame in 0..200u32 {
            lists.enqueued(frame as i32 & 63, LIST, LIST);
            if frame % 20 == 0 {
                holds += u32::from(hold_needed(|word| placed.word(word), |word| stability.bits[word], true, VERTICES.0, 16));
                stability.mark_changed(VERTICES.0, 16);
            }
            lists.stall_moved(frame as i32 & 63, LIST + 0x1000);
            let own = |word| if list_rule { lists.word(word) } else { 0 };
            if all_stable(|word| stability.bits[word] | own(word), VERTICES.0, VERTICES.1) {
                placed.place(VERTICES.0, VERTICES.1);
            }
            placed.frame_end();
            lists.frame_end();
            stability.tick();
        }
        holds
    }

    #[test]
    fn vertices_inside_the_games_own_list_never_hold_the_game() {
        assert_eq!(holds_for_a_list_with_its_vertices(false), 9, "the fault: at every change after a still while");
        assert_eq!(holds_for_a_list_with_its_vertices(true), 0);
    }

    #[test]
    fn list_blocks_are_the_blocks_between_start_and_stall() {
        let bit = |lists: &ListBlocks, address: u32| {
            let block = (address - 0x0400_0000) / CHECK_BLOCK_BYTES;
            lists.word(block as usize / 32) >> (block % 32) & 1 != 0
        };
        let mut lists = ListBlocks::new();
        lists.enqueued(1, 0x4410_0010, 0x4410_0010);
        assert!(!bit(&lists, 0x0410_0000), "nothing written yet");
        lists.stall_moved(1, 0x4410_0404);
        assert!(bit(&lists, 0x0410_0000) && bit(&lists, 0x0410_0400) && !bit(&lists, 0x0410_0800));
        // A list without a stall (kept data), one in main RAM: none.
        lists.enqueued(2, 0x0412_0000, 0);
        lists.enqueued(3, 0x0890_0000, 0x0890_1000);
        assert!(!bit(&lists, 0x0412_0000));
        // No list there any more: forgotten within two epochs.
        for _ in 0..2 * PLACED_EPOCH_FRAMES {
            lists.frame_end();
        }
        assert!(!bit(&lists, 0x0410_0000));
    }
}
