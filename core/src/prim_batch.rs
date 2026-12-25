//! PRIM commands that directly follow each other, read once.
//!
//! The walk hands such PRIMs over as one batch, and what it, the statistics
//! and the raw draw's writer (`frame_builder`) want to know of them are sums:
//! how many vertices, which primitive types, how many index runs, where the
//! last whole triangle ends. Each step went over the batch for its own sum
//! (~86 instructions per PRIM in all; God of War's fight has ~12,000 PRIMs a
//! frame in ~1,140 batches). `PrimBatch` takes them all while the walk looks
//! for the batch's end.
//!
//! `Calls` is what the writer is given: such a batch, or the PRIMs as
//! `PrimCall`s with an address each (indexed draws, single PRIMs, and every
//! draw while `ONE_PASS` is off), answered from the PRIMs one by one. Both
//! give the same answers and write the same index runs (tests below).

use core::sync::atomic::AtomicBool;

use crate::command::{op, primitive, Command};
use crate::recorder::{triangle_count, PrimCall};

/// Batches read once (default), or each step over the PRIMs again, as before
/// 2026-12-25. Same frames. Debug `primpass`.
pub static ONE_PASS: AtomicBool = AtomicBool::new(true);

/// The primitive types drawn as index runs: lists, strips and fans.
const TRIANGLE_KINDS: u32 = 1 << primitive::TRIANGLES | 1 << primitive::TRIANGLE_STRIP | 1 << primitive::TRIANGLE_FAN;

/// PRIM commands that directly follow each other, with their sums.
#[derive(Clone, Copy, Debug)]
pub struct PrimBatch<'a> {
    prims: &'a [Command],
    vertices: u32,
    /// Bit n: a PRIM of primitive type n is among them.
    kinds: u32,
    /// PRIMs of three or more vertices.
    runs: u32,
}

impl<'a> PrimBatch<'a> {
    /// The PRIMs at the start of `words`, at most `limit`.
    #[inline]
    pub fn at_start(words: &'a [u32], limit: usize) -> PrimBatch<'a> {
        let (mut vertices, mut kinds, mut runs, mut len) = (0u32, 0u32, 0u32, 0);
        for &word in words.iter().take(limit) {
            if word >> 24 != op::PRIM as u32 {
                break;
            }
            // (`limit` counts of 16 bits: no overflow.)
            let count = word & 0xFFFF;
            vertices += count;
            kinds |= 1 << (word >> 16 & 7);
            runs += (count >= 3) as u32;
            len += 1;
        }
        // Safe: `Command` is a transparent `u32`.
        let prims = unsafe { core::slice::from_raw_parts(words.as_ptr() as *const Command, len) };
        PrimBatch { prims, vertices, kinds, runs }
    }

    #[inline]
    pub fn prims(&self) -> &'a [Command] {
        self.prims
    }

    /// All the PRIMs' vertices (or indices).
    #[inline]
    pub fn vertices(&self) -> u32 {
        self.vertices
    }

    /// Whether all are lists, strips or fans.
    #[inline]
    pub fn all_triangles(&self) -> bool {
        self.kinds & !TRIANGLE_KINDS == 0
    }

    /// The PRIMs as calls, the first one's data at `vertex_address` and
    /// `index_address`; `vertex_size` and `index_size` (0: no indices) say
    /// which of the two moves on, and how far, as
    /// `GeState::advance_after_draw`.
    pub(crate) fn calls(&self, (mut vertex_address, mut index_address): (u32, u32), (vertex_size, index_size): (u32, u32)) -> impl Iterator<Item = PrimCall> + 'a {
        self.prims.iter().map(move |prim| {
            let count = prim.data() & 0xFFFF;
            let call = PrimCall { primitive_type: prim.data() >> 16 & 7, count, vertex_address, index_address };
            if index_size == 0 {
                vertex_address = vertex_address.wrapping_add(count * vertex_size);
            } else {
                index_address = index_address.wrapping_add(count * index_size);
            }
            call
        })
    }
}

/// One draw's PRIMs, as the raw draw's writer takes them (at least one).
#[derive(Clone, Copy)]
pub(crate) enum Calls<'a> {
    Prims(&'a [PrimCall]),
    /// Lists, strips and fans without indices whose vertices start here.
    Batch(PrimBatch<'a>, u32),
}

impl<'a> Calls<'a> {
    pub fn len(&self) -> usize {
        match self {
            Calls::Prims(calls) => calls.len(),
            Calls::Batch(batch, _) => batch.prims.len(),
        }
    }

    /// Where the first PRIM's vertices are.
    #[inline]
    pub fn vertex_address(&self) -> u32 {
        match self {
            Calls::Prims(calls) => calls[0].vertex_address,
            Calls::Batch(_, address) => *address,
        }
    }

    #[inline]
    pub fn all_triangles(&self) -> bool {
        match self {
            Calls::Prims(calls) => calls.iter().all(|call| (primitive::TRIANGLES..=primitive::TRIANGLE_FAN).contains(&call.primitive_type)),
            Calls::Batch(batch, _) => batch.all_triangles(),
        }
    }

    /// A plain run's vertices: all of them up to the last PRIM's last whole
    /// triangle, and whether that is all of the last PRIM's. `None` if none
    /// or more than 16-bit indices reach.
    #[inline]
    pub fn run_vertices(&self) -> Option<(u32, bool)> {
        let (kind, count, before) = match self {
            Calls::Prims(calls) => {
                let (last, before) = calls.split_last()?;
                (last.primitive_type, last.count, before.iter().map(|call| call.count).sum::<u32>())
            }
            Calls::Batch(batch, _) => {
                let last = batch.prims.last()?.data();
                (last >> 16 & 7, last & 0xFFFF, batch.vertices - (last & 0xFFFF))
            }
        };
        let last_used = match kind {
            primitive::TRIANGLES => count / 3 * 3,
            _ if count >= 3 => count,
            _ => 0,
        };
        let used = before + last_used;
        (used > 0 && used <= 65_536).then_some((used, last_used == count))
    }

    /// The PRIMs with a triangle: each makes one index run. (A list, strip
    /// or fan has one from three vertices on.)
    #[inline]
    pub fn runs(&self) -> usize {
        match self {
            Calls::Prims(calls) => calls.iter().filter(|call| triangle_count(call.primitive_type, call.count) > 0).count(),
            Calls::Batch(batch, _) => batch.runs as usize,
        }
    }

    /// Writes the index runs ([type, vertices, first vertex] each) into
    /// `out` (three words for each of `runs`), the first PRIM's vertices
    /// counted from `first`. Returns the vertex after the last PRIM's, and
    /// the one after the last run's (no run reaches further: each starts
    /// where the PRIM before ended).
    #[inline]
    pub fn write_runs(&self, out: &mut [u16], mut first: u32) -> (u32, u32) {
        let mut records = out.chunks_exact_mut(3);
        let mut end = 0;
        match self {
            Calls::Prims(calls) => {
                for call in *calls {
                    if triangle_count(call.primitive_type, call.count) > 0 {
                        let record = records.next().expect("reserved for every run");
                        record.copy_from_slice(&[call.primitive_type as u16, call.count as u16, first as u16]);
                        end = first + call.count;
                    }
                    first += call.count;
                }
            }
            Calls::Batch(batch, _) => {
                for prim in batch.prims {
                    let count = prim.0 & 0xFFFF;
                    if count >= 3 {
                        // (`runs` counted the same PRIMs: never short.)
                        let Some(record) = records.next() else { break };
                        record[0] = (prim.0 >> 16 & 7) as u16;
                        record[1] = count as u16;
                        record[2] = first as u16;
                        end = first + count;
                    }
                    first += count;
                }
            }
        }
        (first, end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: &mut u32) -> u32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed
    }

    /// Batches of 1 to 32 PRIMs of any type, counts around the edges (0 to 7,
    /// multiples of three or not) or up to 65,535, a command after them.
    fn batches() -> Vec<(Vec<u32>, usize)> {
        let mut seed = 0x1234_5677;
        (0..20_000)
            .map(|n| {
                let len = 1 + random(&mut seed) as usize % 32;
                let kinds = if n % 3 == 0 { 0..7 } else { primitive::TRIANGLES..primitive::TRIANGLE_FAN + 1 };
                let mut words: Vec<u32> = (0..len)
                    .map(|_| {
                        let kind = kinds.start + random(&mut seed) % (kinds.end - kinds.start);
                        let count = if random(&mut seed) % 40 == 0 { random(&mut seed) & 0xFFFF } else { random(&mut seed) % 8 };
                        (op::PRIM as u32) << 24 | kind << 16 | count
                    })
                    .collect();
                words.push((op::RET as u32) << 24);
                (words, len)
            })
            .collect()
    }

    #[test]
    fn a_batch_answers_as_its_prims_one_by_one() {
        let (address, size) = (0x0912_3450, 20);
        for (words, len) in batches() {
            let batch = PrimBatch::at_start(&words, 32);
            let calls: Vec<PrimCall> = batch.calls((address, 0x0890_0000), (size, 0)).collect();
            assert_eq!((batch.prims().len(), calls.len()), (len, len));
            assert_eq!(batch.vertices(), words[..len].iter().map(|word| word & 0xFFFF).sum::<u32>());
            let (one, all) = (Calls::Batch(batch, address), Calls::Prims(&calls));
            assert_eq!(one.all_triangles(), all.all_triangles(), "{words:x?}");
            assert_eq!((one.len(), one.vertex_address()), (all.len(), all.vertex_address()));
            if !one.all_triangles() {
                continue; // never a `Calls::Batch`
            }
            assert_eq!(one.run_vertices(), all.run_vertices(), "{words:x?}");
            assert_eq!(one.runs(), all.runs(), "{words:x?}");
            let (mut a, mut b) = (vec![0u16; 3 * one.runs()], vec![0u16; 3 * all.runs()]);
            let (after, end) = one.write_runs(&mut a, 7);
            assert_eq!((after, end), all.write_runs(&mut b, 7));
            assert_eq!(a, b, "{words:x?}");
            // The end is the furthest any run reaches (while 16 bits hold it).
            if after <= 65_536 {
                assert_eq!(end, a.chunks_exact(3).map(|run| run[1] as u32 + run[2] as u32).max().unwrap_or(0), "{words:x?}");
            }
        }
    }

    #[test]
    fn a_batch_ends_at_the_limit_or_the_first_other_command() {
        let prim = (op::PRIM as u32) << 24 | primitive::TRIANGLE_STRIP << 16 | 4;
        assert_eq!(PrimBatch::at_start(&[prim; 40], 32).prims().len(), 32);
        assert_eq!(PrimBatch::at_start(&[prim, prim, 0, prim], 32).prims().len(), 2);
        assert_eq!(PrimBatch::at_start(&[0, prim], 32).prims().len(), 0);
        assert_eq!(PrimBatch::at_start(&[], 32).prims().len(), 0);
    }

    /// The calls' addresses move on as the GE's after each draw.
    #[test]
    fn calls_start_where_the_one_before_ended() {
        let word = |count: u32| (op::PRIM as u32) << 24 | primitive::TRIANGLES << 16 | count;
        let words = [word(6), word(3), word(9)];
        let batch = PrimBatch::at_start(&words, 32);
        let places = |sizes| batch.calls((1000, 5000), sizes).map(|call| (call.vertex_address, call.index_address)).collect::<Vec<_>>();
        assert_eq!(places((20, 0)), [(1000, 5000), (1120, 5000), (1180, 5000)]);
        assert_eq!(places((20, 2)), [(1000, 5000), (1000, 5012), (1000, 5018)]);
    }
}
