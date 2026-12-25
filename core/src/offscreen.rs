//! Off-screen framebuffers: render to texture into memory the display never
//! shows.
//!
//! Need for Speed Underground Rivals keeps a third 480x272 buffer in VRAM
//! (0x040cc000) as a trail / glow buffer: every frame it first darkens it,
//! then adds it onto the screen as a texture. Draws into such a buffer used
//! to be skipped (only the shown framebuffer's draws were drawn), so the
//! texture was waited for as VRAM data that never came, and every frame
//! fell back to the game's own picture.
//!
//! PPSSPP keeps a framebuffer for every address the GE renders into
//! (FramebufferManagerCommon). Our memory is short (each 960x544 target is
//! 2 MiB), so an off-screen framebuffer gets a target of its own only once a
//! frame samples it as a texture (`sampled`); a buffer that is drawn but
//! never read (NFS's 256x256 one at 0x04110000) stays skipped. The frame's
//! draws are then drawn in GE order, one GXM scene per run of draws into the
//! same framebuffer (`Runs`).

use core::ops::Range;

use crate::frame::{Draw, TextureDescriptor};
use crate::memory::fold_vram_mirror;
use crate::texture::{is_dxt_format, is_palette_format};

/// Off-screen framebuffers that can have targets at once. 6 since
/// 2026-11-22 (was 2): God of War's title samples five (a blur pre-pass and
/// a three-level bloom chain); the targets are made in CDRAM only when a
/// game samples that many, each as big as the frame samples (`sampled_size`;
/// GoW's five: 1.25 MiB), and only while CDRAM keeps its reserve for Sony's
/// emulator (the Vita crate's `gpu_memory::CDRAM_RESERVE`).
pub const MAX_OFFSCREEN: usize = 6;

/// Consecutive draws into the same framebuffer: (framebuffer, draw range),
/// in the frame's order.
pub struct Runs<'a> {
    draws: &'a [Draw],
    at: usize,
}

pub fn runs(draws: &[Draw]) -> Runs<'_> {
    Runs { draws, at: 0 }
}

impl Iterator for Runs<'_> {
    type Item = (u32, Range<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        let first = self.draws.get(self.at)?;
        let start = self.at;
        let framebuffer = first.framebuffer;
        while self.draws.get(self.at).is_some_and(|draw| draw.framebuffer == framebuffer) {
            self.at += 1;
        }
        Some((framebuffer, start..self.at))
    }
}

/// `runs`, the draws in `apart` left out of them (they get a scene of
/// their own, before the others: `copy_back`'s run, which nothing before
/// it reads): the runs on either side into the same framebuffer join, their
/// ranges spanning `apart`. Kenka Bancho's afterimage frame (clear, trail
/// run, scene) then keeps the clear and the scene in one scene: GXM keeps
/// no depth from one scene to the next, and the scene's depth tests read
/// the clear's (2026-12-09).
pub fn runs_without(draws: &[Draw], apart: Range<usize>) -> RunsWithout<'_> {
    RunsWithout { draws, apart, at: 0 }
}

pub struct RunsWithout<'a> {
    draws: &'a [Draw],
    apart: Range<usize>,
    at: usize,
}

impl Iterator for RunsWithout<'_> {
    type Item = (u32, Range<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        if self.apart.contains(&self.at) {
            self.at = self.apart.end;
        }
        let first = self.draws.get(self.at)?;
        let start = self.at;
        let framebuffer = first.framebuffer;
        loop {
            self.at += 1;
            if self.apart.contains(&self.at) {
                self.at = self.apart.end;
            }
            if !self.draws.get(self.at).is_some_and(|draw| draw.framebuffer == framebuffer) {
                break;
            }
        }
        // (A range may span `apart`: its draws go into another framebuffer.)
        Some((framebuffer, start..self.at))
    }
}

/// How many runs (`runs`: one GXM scene each when drawn in GE order) go
/// into each of `framebuffers`: `counts[i]` for `framebuffers[i]` (the
/// first `framebuffers.len()` places). A render target drawn in more scenes
/// per frame than it was made for makes the second wait until the GPU has
/// finished the first (God of War's bloom chain: ~26 ms per frame), so the
/// display makes such targets with room for more (2026-11-22).
pub fn runs_into(draws: &[Draw], framebuffers: &[u32], counts: &mut [u32], base: impl Fn(u32) -> u32) {
    counts.iter_mut().for_each(|count| *count = 0);
    for (framebuffer, _) in runs(draws) {
        let framebuffer = base(framebuffer);
        if let Some(index) = framebuffers.iter().position(|&known| known == framebuffer) {
            if let Some(count) = counts.get_mut(index) {
                *count += 1;
            }
        }
    }
}

/// True if `texture` reads framebuffer `framebuffer` as its colours (VRAM
/// mirrors folded). Index and DXT formats don't: a framebuffer read as
/// palette indices or blocks means something else than its colours (as
/// texture_cache's `is_render_target`).
pub fn reads_framebuffer(texture: &TextureDescriptor, framebuffer: u32) -> bool {
    framebuffer != 0
        && !is_palette_format(texture.format)
        && !is_dxt_format(texture.format)
        && fold_vram_mirror(texture.address) == fold_vram_mirror(framebuffer)
}

/// Bytes per pixel of a framebuffer read as `format` (16-bit or 32-bit
/// colours); None for index and DXT formats.
fn colour_bytes(format: u8) -> Option<u32> {
    match format {
        0..=2 => Some(2),
        3 => Some(4),
        _ => None,
    }
}

/// Where framebuffer `framebuffer` lies: inside the first row of a wider
/// one the frame samples, as (that framebuffer, x in pixels); else
/// (`framebuffer`, 0). God of War's glow in the game (2026-11-22): seven
/// 64x64 tiles at x 0, 64, .. 384 of a 1024-pixel 16-bit strip at
/// 0x04161800, drawn one by one as framebuffers 0x04161880, 0x04161900, ..
/// and read as one 512x64 texture; as targets of their own the strip read
/// only its first tile (and eleven framebuffers didn't fit into
/// `MAX_OFFSCREEN`: noise). PPSSPP takes such an address as rendering at an
/// x offset too (FramebufferManagerCommon, `SetCurRTOffset`). Where the
/// frame also reads the tile itself, those reads must have the wider one's
/// row stride (same rows). The outermost framebuffer wins where reads nest.
pub fn placement(textures: &[TextureDescriptor], framebuffer: u32) -> (u32, u32) {
    let folded = fold_vram_mirror(framebuffer);
    let same_rows = |stride: u32| {
        textures
            .iter()
            .filter(|texture| colour_bytes(texture.format).is_some() && fold_vram_mirror(texture.address) == folded)
            .all(|texture| texture.buffer_width == stride)
    };
    textures
        .iter()
        .filter_map(|texture| {
            let bytes = colour_bytes(texture.format)?;
            let base = fold_vram_mirror(texture.address);
            let inside = folded > base && folded < base + texture.width as u32 * bytes && (folded - base) % bytes == 0;
            (inside && same_rows(texture.buffer_width)).then(|| (texture.address, (folded - base) / bytes))
        })
        .max_by_key(|&(_, x)| x)
        .unwrap_or((framebuffer, 0))
}

/// Whether a texture at `address` is read from a render target of the
/// display's, not from VRAM: `has_target` says which framebuffers have one,
/// and a tile of a wider framebuffer (`placement`) is read from that one's.
/// One rule for the texture cache, which doesn't decode such a texture, and
/// for the VRAM requests, which don't ask the PSP plugin to copy it.
pub fn reads_target(textures: &[TextureDescriptor], address: u32, has_target: impl Fn(u32) -> bool) -> bool {
    if address == 0 {
        return false;
    }
    if has_target(address) {
        return true;
    }
    let (base, x) = placement(textures, address);
    x > 0 && has_target(base)
}

/// How much of off-screen framebuffer `framebuffer` the frame's textures
/// read, in PSP pixels: the widest and the highest of them (0 x 0 if none),
/// counting reads of its tiles (`placement`) from their x. Its target needs
/// no more: God of War's title samples five off-screen framebuffers of
/// 256x256 down to 32x32, which took 768 KiB of CDRAM each as 480x272
/// targets (2026-11-22, `CDRAM_RESERVE` in the Vita crate).
pub fn sampled_size(textures: &[TextureDescriptor], framebuffer: u32) -> (u32, u32) {
    let folded = fold_vram_mirror(framebuffer);
    textures.iter().filter(|texture| colour_bytes(texture.format).is_some()).fold((0, 0), |(width, height), texture| {
        let (base, x) = placement(textures, texture.address);
        if fold_vram_mirror(base) == folded {
            (width.max(x + texture.width as u32), height.max(texture.height as u32))
        } else {
            (width, height)
        }
    })
}

/// The off-screen framebuffers (not `shown`) this frame draws into AND
/// samples as a texture, first drawn first, tiles of a wider one
/// (`placement`) as that one; 0 for unused places.
pub fn sampled(draws: &[Draw], textures: &[TextureDescriptor], shown: u32) -> [u32; MAX_OFFSCREEN] {
    let mut found = [0u32; MAX_OFFSCREEN];
    let mut count = 0;
    for (framebuffer, _) in runs(draws) {
        if count == MAX_OFFSCREEN {
            break;
        }
        let (base, x) = placement(textures, framebuffer);
        if framebuffer == 0
            || fold_vram_mirror(base) == fold_vram_mirror(shown)
            || found[..count].contains(&base)
            || (x == 0 && !textures.iter().any(|texture| reads_framebuffer(texture, framebuffer)))
        {
            continue;
        }
        found[count] = base;
        count += 1;
    }
    found
}

/// Whether some framebuffer the frame draws into is a tile of another
/// (`placement` with an x): such frames are drawn in the GE's order.
pub fn draws_tiles(draws: &[Draw], textures: &[TextureDescriptor]) -> bool {
    runs(draws).any(|(framebuffer, _)| framebuffer != 0 && placement(textures, framebuffer).1 > 0)
}

/// Whether the frame can be drawn as one scene per target: first each
/// off-screen framebuffer's draws (`drawn` says which have targets), then
/// all of the shown framebuffer's in one scene. True when that gives what
/// the GE's order gives: every such framebuffer is drawn in one run, its
/// draws don't sample the shown framebuffer, and no shown draw before its
/// run samples it. Fewer scenes, and each target drawn once per frame: a
/// second scene on the same render target waited for the GPU (sceGxmEndScene
/// ~50 ms per frame on NFS UR's title).
pub fn offscreen_first(draws: &[Draw], textures: &[TextureDescriptor], shown: u32, drawn: impl Fn(u32) -> bool) -> bool {
    // A read of the copy of the frame before (`copy_back`) reads the
    // target's last picture, not what this frame draws.
    let samples = |draw: &Draw, framebuffer: u32| {
        draw.flags & crate::frame::draw_flags::TEXTURED != 0
            && textures.get(draw.texture as usize).is_some_and(|texture| {
                texture.flags & crate::frame::texture_flags::PREVIOUS == 0 && reads_framebuffer(texture, framebuffer)
            })
    };
    let mut seen = [0u32; MAX_OFFSCREEN];
    let mut seen_count = 0;
    for (framebuffer, range) in runs(draws) {
        if framebuffer == shown || !drawn(framebuffer) {
            continue;
        }
        if seen[..seen_count].contains(&framebuffer) || seen_count == MAX_OFFSCREEN {
            return false; // drawn in two runs
        }
        seen[seen_count] = framebuffer;
        seen_count += 1;
        if draws[range.clone()].iter().any(|draw| samples(draw, shown)) {
            return false;
        }
        if draws[..range.start].iter().any(|draw| draw.framebuffer == shown && samples(draw, framebuffer)) {
            return false;
        }
    }
    true
}

/// Off-screen runs that nothing before them matters to are drawn first
/// (`run_ahead`; true, default), false: in the GE's order, between two
/// scenes of the screen. Debug `runahead`.
pub static RUN_AHEAD: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// A run into an off-screen framebuffer between two runs into the screen
/// that can be drawn before the whole frame with the same result, so that
/// the screen's runs on either side join into one scene (`runs_without`);
/// 0..0 if there is none. Need for Speed Underground Rivals' race fades its
/// glow buffer after its twelfth draw: the screen's scene ended there for
/// it, the next one loaded the picture and the depth again, and the GPU
/// shaded the clear and the sky that the road then covers (a scene's end
/// shades what is left of it; in one scene the covered pixels are never
/// shaded).
///
/// The run reads nothing the frame drew before it: it is its framebuffer's
/// first, samples no framebuffer of the frame and doesn't test depth
/// (`reads_depth`). And nothing before it reads what it draws: no earlier
/// draw samples its framebuffer. `drawn`: which framebuffers have targets.
pub fn run_ahead(draws: &[Draw], textures: &[TextureDescriptor], shown: u32, drawn: impl Fn(u32) -> bool) -> Range<usize> {
    if !RUN_AHEAD.load(core::sync::atomic::Ordering::Relaxed) || draws_tiles(draws, textures) {
        return 0..0;
    }
    let samples = |draw: &Draw, framebuffer: u32| {
        draw.flags & crate::frame::draw_flags::TEXTURED != 0
            && textures.get(draw.texture as usize).is_some_and(|texture| reads_framebuffer(texture, framebuffer))
    };
    let mut before = None;
    for (framebuffer, range) in runs(draws) {
        // (Runs without a target aren't drawn: the screen's scene goes on.)
        if framebuffer != shown && !drawn(framebuffer) {
            continue;
        }
        let after_screen = before == Some(shown);
        before = Some(framebuffer);
        if framebuffer == shown || !after_screen {
            continue;
        }
        let next = runs(&draws[range.end..]).map(|(next, _)| next).find(|&next| next == shown || drawn(next));
        let earlier = &draws[..range.start];
        let run = &draws[range.clone()];
        let alone = !reads_depth(run) && runs(draws).all(|(other, _)| run.iter().all(|draw| !samples(draw, other)));
        let unread = earlier.iter().all(|draw| draw.framebuffer != framebuffer && !samples(draw, framebuffer));
        if next == Some(shown) && alone && unread {
            return range;
        }
    }
    0..0
}

/// Consecutive runs into tiles of one off-screen framebuffer (`placement`)
/// share a scene (`tile_runs_end`; true, default), false: a scene each.
/// Debug `jointiles`.
pub static JOIN_TILES: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Where the scene of the off-screen run `range` ends when the runs into
/// other tiles of its framebuffer right after it join it (`range.end` if
/// none does). God of War draws the shadow blobs of its figures into seven
/// 64x64 tiles of one strip, tile by tile: seven scenes of one target, each
/// with a scene's own cost on the GPU, and more than its render target takes
/// a frame, so that the display thread waited for the GPU.
///
/// Exact: the tiles lie in one target, each draw keeps its place in the
/// order, and a scene's end only matters to draws that read what it drew or
/// start with a depth of their own. So a run joins only if none of its draws
/// samples that target, and none of any joined run tests or writes depth.
/// `drawn`: which framebuffers are drawn, the screen's too (draws into others are left out).
pub fn tile_runs_end(draws: &[Draw], textures: &[TextureDescriptor], range: &Range<usize>, drawn: impl Fn(u32) -> bool) -> usize {
    let Some(first) = draws.get(range.start).filter(|_| JOIN_TILES.load(core::sync::atomic::Ordering::Relaxed)) else {
        return range.end;
    };
    let base = |address: u32| fold_vram_mirror(placement(textures, address).0);
    let target = base(first.framebuffer);
    let depth = |range: &Range<usize>| reads_depth(&draws[range.clone()]) || writes_depth(&draws[range.clone()]);
    let mut end = range.end;
    if depth(range) {
        return end;
    }
    for (framebuffer, run) in runs(&draws[range.end..]) {
        let run = range.end + run.start..range.end + run.end;
        if !drawn(framebuffer) {
            continue;
        }
        let reads = |draw: &Draw| {
            draw.flags & crate::frame::draw_flags::TEXTURED != 0
                && textures.get(draw.texture as usize).is_some_and(|texture| colour_bytes(texture.format).is_some() && base(texture.address) == target)
        };
        if base(framebuffer) != target || depth(&run) || draws[run.clone()].iter().any(reads) {
            break;
        }
        end = run.end;
    }
    end
}

/// The run drawn first (`run_ahead`) goes into the scene of its
/// framebuffer's next run instead, at its start (`join_later`; true,
/// default), false: a scene of its own before the frame's. Debug `joinlater`.
pub static JOIN_LATER: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Where the run `run_ahead` found (`ahead`) can be drawn instead of first:
/// at the start of its framebuffer's next run, in that run's scene; None if
/// it has none or must stay first. Need for Speed Underground Rivals' race
/// fades its glow buffer early in the frame and draws the lamp sprites into
/// it near the end: as a scene of its own the fade cost a scene's start and
/// end (~1 ms of GPU each frame for one draw); in the sprites' scene it
/// shares theirs.
///
/// Exact: the run samples no framebuffer of the frame and doesn't read
/// depth (`run_ahead`), so what it draws doesn't depend on when; it writes
/// no depth either (checked here: in the later scene the next draws would
/// test it), and no draw between it and its framebuffer's next run samples
/// that framebuffer (they would miss what the run drew). Nothing else draws
/// into that framebuffer between (the next run is the first that does).
pub fn join_later(draws: &[Draw], textures: &[TextureDescriptor], ahead: Range<usize>) -> Option<usize> {
    if !JOIN_LATER.load(core::sync::atomic::Ordering::Relaxed) || ahead.is_empty() {
        return None;
    }
    let run = draws.get(ahead.clone())?;
    let framebuffer = run.first()?.framebuffer;
    if writes_depth(run) || reads_depth(run) {
        return None;
    }
    let rest = &draws[ahead.end..];
    let next = rest.iter().position(|draw| draw.framebuffer == framebuffer)?;
    let samples = |draw: &Draw| {
        draw.flags & crate::frame::draw_flags::TEXTURED != 0
            && textures.get(draw.texture as usize).is_some_and(|texture| reads_framebuffer(texture, framebuffer))
    };
    (!rest[..next].iter().any(samples)).then_some(ahead.end + next)
}

/// Whether a run of draws reads the depth it starts with: a draw that tests
/// depth with a function other than NEVER (0) or ALWAYS (1) (clears write it
/// with ALWAYS).
pub fn reads_depth(draws: &[Draw]) -> bool {
    use crate::frame::test_flags::{DEPTH_FUNCTION_SHIFT, DEPTH_TEST};
    draws.iter().any(|draw| draw.tests & DEPTH_TEST != 0 && (draw.tests >> DEPTH_FUNCTION_SHIFT) & 0xF > 1)
}

/// Carrying the depth through a frame whose shown framebuffer is drawn in
/// several scenes (GE order, `offscreen_first` false). The GE has one depth
/// buffer for the whole frame, but GXM keeps no depth from one scene to the
/// next: each starts at its background value. NFS UR's race (2026-12-10):
/// the road, then one draw into the glow buffer, then the sky dome in the
/// next scene of the screen, whose depth test ("less or equal") then passed
/// over the whole road. Per scene of the shown framebuffer (`shown_runs`, in
/// order): (load, store) the depth. A scene stores when a later one loads;
/// one loads when it reads depth (`reads_depth`) or passes it on (stores),
/// and not the first. At most 8 scenes are planned; later ones neither.
pub fn depth_carries(draws: &[Draw], shown_runs: &[Range<usize>]) -> [(bool, bool); 8] {
    let mut chain: [(Range<usize>, bool); 8] = Default::default();
    let count = shown_runs.len().min(chain.len());
    for (link, range) in chain.iter_mut().zip(shown_runs) {
        *link = (range.clone(), true);
    }
    depth_chain_carries(draws, &chain[..count])
}

/// Whether a run of draws writes depth: a draw that tests depth without
/// DEPTH_WRITE_DISABLED (clears that write depth test it with ALWAYS).
pub fn writes_depth(draws: &[Draw]) -> bool {
    use crate::frame::test_flags::{DEPTH_TEST, DEPTH_WRITE_DISABLED};
    draws.iter().any(|draw| draw.tests & DEPTH_TEST != 0 && draw.tests & DEPTH_WRITE_DISABLED == 0)
}

/// Off-screen runs that share the screen's depth buffer test the depth the
/// screen's draws left (`shares_screen_depth`; true, default since
/// 2026-12-10); false: each starts at a depth of its own, as before. Debug
/// `shareddepth`, replay `--no-shared-depth`.
pub static SHARED_DEPTH: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Whether the draws into off-screen `framebuffer` test depth in the
/// screen's depth buffer and leave it as it is: the GE has one depth buffer
/// per address (ZBP), so draws into another framebuffer with the same one
/// test the depths the screen's draws left (NFS UR's race, 2026-12-10: the
/// tail lights' and street lamps' glow sprites drawn into the glow buffer
/// 0x040cc000 test "less or equal" against the screen's depth and write
/// none, so the car body hides them; drawn against a depth of their own,
/// the tail lights' red halo lay over the car's rear). Only a framebuffer
/// at its own x (not a tile of a wider one, `placement`). The Vita's
/// off-screen targets are 1:1 and can take the screen's depth in but not
/// give one back: one whose runs write depth shares it only where the screen
/// never goes on with what they wrote (`written_depth_links`).
pub fn shares_screen_depth(frame: &crate::frame::Frame, framebuffer: u32) -> bool {
    let (base, x) = placement(frame.textures(), framebuffer);
    let shown = frame.shown_framebuffer;
    if !SHARED_DEPTH.load(core::sync::atomic::Ordering::Relaxed) || framebuffer == shown || base != framebuffer || x != 0 {
        return false;
    }
    match (frame.depth_buffer_of(framebuffer), frame.depth_buffer_of(shown)) {
        (Some(own), Some(screen)) if own == screen => {
            let draws = frame.draws();
            if runs(draws).all(|(run_framebuffer, range)| run_framebuffer != framebuffer || !writes_depth(&draws[range])) {
                return true;
            }
            // (The run the game copies to RAM is drawn apart, `copy_back`.)
            if frame.copy_back.address == framebuffer {
                return false;
            }
            // The screen's runs as they are drawn: joined over framebuffers without a target.
            let mut chain: [(Range<usize>, bool); MAX_DEPTH_RUNS] = Default::default();
            let mut count = 0;
            for (run_framebuffer, range) in runs(draws).filter(|(run_framebuffer, _)| *run_framebuffer == shown || *run_framebuffer == framebuffer) {
                if count == chain.len() {
                    return false;
                }
                chain[count] = (range, run_framebuffer == shown);
                count += 1;
            }
            written_depth_links(frame, &chain[..count]).is_some()
        }
        _ => false,
    }
}

/// Off-screen runs that write depth share the screen's depth buffer too
/// (`written_depth_links`; true, default since 2026-12-22); false: each
/// starts at a depth of its own, as before. Debug `writtendepth`, replay
/// `--no-written-depth`.
pub static WRITTEN_DEPTH: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(true);

/// Runs `written_depth_links` plans at most.
pub const MAX_DEPTH_RUNS: usize = 16;

/// The depth a run starts with.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum DepthFrom {
    /// The background value: it reads none, or clears it first.
    #[default]
    Nothing,
    /// What the screen's last run that stored it left.
    Screen,
    /// What the last off-screen run that stored it left.
    Offscreen,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DepthLink {
    pub load: DepthFrom,
    /// A later run loads what this one leaves.
    pub store: bool,
}

/// `depth_chain_carries` for a frame with off-screen runs that write the
/// depth buffer they share with the screen: where each run of `chain`
/// (range, true for the screen's) gets its depth from. Phantasy Star
/// Portable's character creator (2026-12-22) fades from one race to the next
/// so: each character drawn, with depth, into 0x040cc000 (its colour cleared,
/// not its depth), that buffer blended over the screen, the next character.
/// With a depth of their own (1, the near end: they test "greater or equal")
/// nothing of them was drawn.
///
/// The GE's one buffer exactly, or None where the Vita can't follow it: the
/// screen's draws test or add to a depth an off-screen run wrote (its target
/// has a pixel per PSP pixel, the screen four), the depth before the frame's
/// first run is asked for, or there are more than `MAX_DEPTH_RUNS` runs.
pub fn written_depth_links(frame: &crate::frame::Frame, chain: &[(Range<usize>, bool)]) -> Option<[DepthLink; MAX_DEPTH_RUNS]> {
    if !WRITTEN_DEPTH.load(core::sync::atomic::Ordering::Relaxed) || chain.len() > MAX_DEPTH_RUNS {
        return None;
    }
    let mut links = [DepthLink::default(); MAX_DEPTH_RUNS];
    // The run whose depth the buffer holds now.
    let mut holder: Option<(usize, bool)> = None;
    for (k, (range, screen)) in chain.iter().enumerate() {
        let draws = &frame.draws()[range.clone()];
        let writes = writes_depth(draws);
        if !reads_depth(draws) && !writes {
            continue;
        }
        if !clears_depth_first(frame, draws) {
            // What it leaves is what it found, plus its own.
            match holder {
                // The screen's start depth: the caller's (core depth_carry).
                None if *screen && k == 0 => {}
                Some((from, true)) => {
                    links[k].load = DepthFrom::Screen;
                    links[from].store = true;
                }
                Some((from, false)) if !*screen => {
                    links[k].load = DepthFrom::Offscreen;
                    links[from].store = true;
                }
                _ => return None,
            }
        }
        if writes {
            holder = Some((k, *screen));
        }
    }
    Some(links)
}

/// Whether the first of `draws` that tests depth sets the whole screen's,
/// whatever was there: no depth from before them is seen.
fn clears_depth_first(frame: &crate::frame::Frame, draws: &[Draw]) -> bool {
    use crate::frame::draw_flags::{CACHED_VERTICES, CULL, RAW_VERTICES};
    use crate::frame::test_flags::{ALPHA_TEST, COLOR_TEST, DEPTH_FUNCTION_SHIFT, DEPTH_TEST, DEPTH_WRITE_DISABLED, STENCIL_TEST};
    let Some(draw) = draws.iter().find(|draw| draw.tests & DEPTH_TEST != 0) else {
        return false;
    };
    if draw.tests & (ALPHA_TEST | COLOR_TEST | STENCIL_TEST | DEPTH_WRITE_DISABLED) != 0
        || (draw.tests >> DEPTH_FUNCTION_SHIFT) & 7 != 1
        || draw.flags & (RAW_VERTICES | CACHED_VERTICES | CULL) != 0
        || draw.transform != 0
        || (draw.scissor_left, draw.scissor_top) != (0, 0)
        || draw.scissor_right < 479
        || draw.scissor_bottom < 271
    {
        return false;
    }
    // One rectangle, or games' clears in upright strips side by side (the
    // corners of each: two triangles).
    let (mut corners, mut right) = (frame.draw_corners(draw), 0.0f32);
    loop {
        let mut strip = [crate::frame::FrameVertex::default(); 6];
        for (k, corner) in strip.iter_mut().enumerate() {
            match corners.next() {
                Some(next) => *corner = *next,
                None => return k == 0 && right >= 480.0,
            }
        }
        let left = strip.iter().fold(f32::MAX, |least, corner| least.min(corner.x));
        let end = strip.iter().fold(f32::MIN, |most, corner| most.max(corner.x));
        // Widened to the screen's sides, a whole strip covers the screen.
        let widened = strip.map(|corner| crate::frame::FrameVertex { x: if corner.x == left { 0.0 } else if corner.x == end { 480.0 } else { f32::NAN }, ..corner });
        if left > right || !crate::hidden_draws::covers_screen(&widened) {
            return false;
        }
        right = right.max(end);
    }
}

/// Whether an off-screen run (`drawn` says which have targets) that shares
/// the screen's depth buffer (`shares_screen_depth`) and tests it comes
/// after a draw into the screen that writes depth: then the off-screen runs
/// can't be drawn before the screen (`offscreen_first`), they read its depth.
pub fn shared_depth_read_late(frame: &crate::frame::Frame, drawn: impl Fn(u32) -> bool) -> bool {
    let (draws, shown) = (frame.draws(), frame.shown_framebuffer);
    let mut screen_wrote = false;
    for (framebuffer, range) in runs(draws) {
        if framebuffer == shown {
            screen_wrote |= writes_depth(&draws[range]);
        } else if screen_wrote && drawn(framebuffer) && reads_depth(&draws[range]) && shares_screen_depth(frame, framebuffer) {
            return true;
        }
    }
    false
}

/// `depth_carries` over a chain of the runs that use the screen's depth
/// buffer, in the frame's order: (range, true) for the shown framebuffer's
/// scenes, (range, false) for off-screen runs that share it
/// (`shares_screen_depth`). An off-screen run loads (reads the depth the
/// screen's scenes before it left) when it tests depth and isn't first; it
/// never stores (it writes none), and the screen's scene before it stores
/// for it. A screen scene's load and store as in `depth_carries`.
pub fn depth_chain_carries(draws: &[Draw], chain: &[(Range<usize>, bool)]) -> [(bool, bool); 8] {
    let mut carries = [(false, false); 8];
    let count = chain.len().min(carries.len());
    let mut later_loads = false;
    for k in (0..count).rev() {
        let (range, screen) = &chain[k];
        if !*screen {
            let load = k > 0 && reads_depth(&draws[range.clone()]);
            carries[k] = (load, false);
            later_loads |= load;
            continue;
        }
        let store = later_loads;
        let load = k > 0 && (store || reads_depth(&draws[range.clone()]));
        carries[k] = (load, store);
        later_loads |= load;
    }
    carries
}

/// True if the frame reads the shown framebuffer `shown` as a texture, and
/// only in draws into other framebuffers. Drawn in GE order (one scene per
/// run, `offscreen_first` false), the screen's scene has ended before such a
/// draw, so it can sample our target of the screen as drawn so far, as the
/// GE samples VRAM. God of War's bloom chain samples the screen mid-frame;
/// decoding the 512x512 framebuffer from VRAM instead took ~9 ms per frame
/// and gave Sony's picture, not ours (2026-11-22). A draw into the screen
/// that reads it can't sample a target it draws into: false then.
pub fn screen_read_only_by_other_runs(draws: &[Draw], textures: &[TextureDescriptor], shown: u32) -> bool {
    let reads_screen = |index: u32| textures.get(index as usize).is_some_and(|texture| reads_framebuffer(texture, shown));
    // Cheap first: most frames have no texture at the screen at all.
    if !textures.iter().any(|texture| reads_framebuffer(texture, shown)) {
        return false;
    }
    let mut read = false;
    for draw in draws {
        if draw.flags & crate::frame::draw_flags::TEXTURED == 0 || !reads_screen(draw.texture) {
            continue;
        }
        if fold_vram_mirror(draw.framebuffer) == fold_vram_mirror(shown) {
            return false;
        }
        read = true;
    }
    read
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture::format;

    const SHOWN: u32 = 0x0400_0000;
    const TRAIL: u32 = 0x040C_C000;
    const QUAD: u32 = 0x0411_0000;

    /// `first` then zeros, as `sampled` returns them.
    fn slots(first: &[u32]) -> [u32; MAX_OFFSCREEN] {
        let mut slots = [0; MAX_OFFSCREEN];
        slots[..first.len()].copy_from_slice(first);
        slots
    }

    fn draw(framebuffer: u32) -> Draw {
        Draw { framebuffer, ..Default::default() }
    }

    fn texture(address: u32, format: u8) -> TextureDescriptor {
        TextureDescriptor { address, format, width: 512, height: 512, buffer_width: 512, ..Default::default() }
    }

    /// NFS UR's race (2026-12-10): the screen's clear and road (depth test
    /// "less or equal", writes), one draw into the glow buffer, the sky dome
    /// and the rest (same test), a draw into a 256x256 buffer, more of the
    /// screen, the glow buffer again, the screen's last run (HUD, no depth
    /// test). The road's depth must reach the sky's scene: the first stores,
    /// the second and third load and store, the last needs nothing.
    #[test]
    fn the_screens_depth_is_carried_to_its_later_scenes() {
        use crate::frame::test_flags::{DEPTH_FUNCTION_SHIFT, DEPTH_TEST, DEPTH_WRITE_DISABLED};
        let tested = |framebuffer: u32| Draw { tests: DEPTH_TEST | 5 << DEPTH_FUNCTION_SHIFT, ..draw(framebuffer) };
        let clear = Draw { tests: DEPTH_TEST | 1 << DEPTH_FUNCTION_SHIFT, ..draw(SHOWN) };
        let untested = |framebuffer: u32| Draw { tests: DEPTH_TEST | DEPTH_WRITE_DISABLED | 1 << DEPTH_FUNCTION_SHIFT, ..draw(framebuffer) };
        let draws = [clear, tested(SHOWN), untested(TRAIL), tested(SHOWN), untested(QUAD), tested(SHOWN), untested(TRAIL), draw(SHOWN)];
        let shown: Vec<Range<usize>> = runs(&draws).filter(|(framebuffer, _)| *framebuffer == SHOWN).map(|(_, range)| range).collect();
        assert_eq!(shown, [0..2, 3..4, 5..6, 7..8]);
        let carries = depth_carries(&draws, &shown);
        assert_eq!(carries[..4], [(false, true), (true, true), (true, false), (false, false)]);
        // A scene that doesn't test depth still passes it on to one that does.
        let draws = [clear, tested(SHOWN), untested(TRAIL), draw(SHOWN), untested(TRAIL), tested(SHOWN)];
        let shown: Vec<Range<usize>> = runs(&draws).filter(|(framebuffer, _)| *framebuffer == SHOWN).map(|(_, range)| range).collect();
        assert_eq!(depth_carries(&draws, &shown)[..3], [(false, true), (true, true), (true, false)]);
        // Nothing later tests depth: nothing carried.
        let draws = [clear, tested(SHOWN), untested(TRAIL), draw(SHOWN)];
        let shown: Vec<Range<usize>> = runs(&draws).filter(|(framebuffer, _)| *framebuffer == SHOWN).map(|(_, range)| range).collect();
        assert_eq!(depth_carries(&draws, &shown)[..2], [(false, false), (false, false)]);
    }

    /// NFS UR's race (dump tests/dumps/nfs_ULES00025/race-start.bin): the
    /// screen's clear and road, the glow buffer's fade (depth test ALWAYS,
    /// no write), more of the screen, the glow sprites (test "less or
    /// equal", no write: the car body hides them), the screen's last run.
    /// The glow sprites read the depth the screen's scenes left: the scene
    /// before them stores it, and the screen's last scene still loads it
    /// (the sprites write none).
    #[test]
    fn an_offscreen_run_sharing_the_screens_depth_reads_it() {
        use crate::frame::test_flags::{DEPTH_FUNCTION_SHIFT, DEPTH_TEST, DEPTH_WRITE_DISABLED};
        let tested = |framebuffer: u32| Draw { tests: DEPTH_TEST | 5 << DEPTH_FUNCTION_SHIFT, ..draw(framebuffer) };
        let clear = Draw { tests: DEPTH_TEST | 1 << DEPTH_FUNCTION_SHIFT, ..draw(SHOWN) };
        let fade = Draw { tests: DEPTH_TEST | DEPTH_WRITE_DISABLED | 1 << DEPTH_FUNCTION_SHIFT, ..draw(TRAIL) };
        let sprites = Draw { tests: DEPTH_TEST | DEPTH_WRITE_DISABLED | 5 << DEPTH_FUNCTION_SHIFT, ..draw(TRAIL) };
        let draws = [clear, tested(SHOWN), fade, tested(SHOWN), sprites, tested(SHOWN)];
        let chain: Vec<(Range<usize>, bool)> = runs(&draws).map(|(framebuffer, range)| (range, framebuffer == SHOWN)).collect();
        assert_eq!(chain.len(), 5);
        let carries = depth_chain_carries(&draws, &chain);
        // The fade reads nothing; the sprites load; every screen scene
        // after the first loads and the ones before a load store.
        assert_eq!(carries[..5], [(false, true), (false, false), (true, true), (true, false), (true, false)]);
        // The old way (the screen's scenes only) carries the same for them.
        let shown: Vec<Range<usize>> = chain.iter().filter(|(_, screen)| *screen).map(|(range, _)| range.clone()).collect();
        assert_eq!(depth_carries(&draws, &shown)[..3], [(false, true), (true, true), (true, false)]);
        // Without a later screen scene that tests depth, the scene before
        // the sprites still stores for them.
        let draws = [clear, tested(SHOWN), sprites, draw(SHOWN)];
        let chain: Vec<(Range<usize>, bool)> = runs(&draws).map(|(framebuffer, range)| (range, framebuffer == SHOWN)).collect();
        assert_eq!(depth_chain_carries(&draws, &chain)[..3], [(false, true), (true, false), (false, false)]);
        assert!(!writes_depth(&[fade, sprites]) && writes_depth(&[clear]) && writes_depth(&[tested(SHOWN)]));
    }

    /// NFS UR's race: the glow buffer's fade (one untextured draw, depth
    /// ALWAYS without writes) between the sky and the road goes first; the
    /// sprites don't (they test the screen's depth), nor does a run that
    /// samples the screen, or one whose framebuffer was read or drawn before.
    #[test]
    fn a_run_that_needs_nothing_before_it_is_drawn_first() {
        use crate::frame::draw_flags::TEXTURED;
        use crate::frame::test_flags::{DEPTH_FUNCTION_SHIFT, DEPTH_TEST, DEPTH_WRITE_DISABLED};
        let textures = [texture(SHOWN, format::BGR5650), texture(TRAIL, format::BGR5650), texture(0x0415_6000, format::BGR5650)];
        let road = Draw { tests: DEPTH_TEST | 5 << DEPTH_FUNCTION_SHIFT, ..draw(SHOWN) };
        let fade = Draw { tests: DEPTH_TEST | DEPTH_WRITE_DISABLED | 1 << DEPTH_FUNCTION_SHIFT, ..draw(TRAIL) };
        let sprites = Draw { tests: DEPTH_TEST | DEPTH_WRITE_DISABLED | 5 << DEPTH_FUNCTION_SHIFT, flags: TEXTURED, texture: 2, ..draw(TRAIL) };
        let glow = Draw { flags: TEXTURED, texture: 1, ..draw(SHOWN) };
        let mirror = Draw { flags: TEXTURED, texture: 0, ..draw(QUAD) };
        let ahead = |draws: &[Draw]| run_ahead(draws, &textures, SHOWN, |framebuffer| framebuffer == TRAIL || framebuffer == QUAD);
        let race = [road, road, fade, road, mirror, road, sprites, glow];
        assert_eq!(ahead(&race), 2..3);
        // What is left: the screen's first two runs are one.
        let left: Vec<_> = runs_without(&race, ahead(&race)).map(|(framebuffer, _)| framebuffer).collect();
        assert_eq!(left, [SHOWN, QUAD, SHOWN, TRAIL, SHOWN]);
        // It tests the depth, it samples the screen, it was read before, its
        // framebuffer was drawn before.
        assert_eq!(ahead(&[road, sprites, glow]), 0..0);
        assert_eq!(ahead(&[road, mirror, road]), 0..0);
        assert_eq!(ahead(&[road, glow, fade, road]), 0..0);
        assert_eq!(ahead(&[fade, road, fade, road]), 0..0);
        // Not between two scenes of the screen: nothing to join.
        assert_eq!(ahead(&[fade, road]), 0..0);
        assert_eq!(ahead(&[road, fade]), 0..0);
        // A framebuffer without a target is no scene of its own.
        assert_eq!(run_ahead(&race, &textures, SHOWN, |framebuffer| framebuffer == QUAD), 0..0);
    }

    /// NFS UR's race: the glow buffer's fade, drawn first (`run_ahead`),
    /// goes into the scene of the lamp sprites instead, unless a draw
    /// between samples the glow buffer, the fade writes depth, or the glow
    /// buffer has no later run.
    #[test]
    fn a_run_drawn_first_joins_its_framebuffers_next_scene() {
        use crate::frame::draw_flags::TEXTURED;
        use crate::frame::test_flags::{DEPTH_FUNCTION_SHIFT, DEPTH_TEST, DEPTH_WRITE_DISABLED};
        let textures = [texture(SHOWN, format::BGR5650), texture(TRAIL, format::BGR5650), texture(0x0415_6000, format::BGR5650)];
        let road = Draw { tests: DEPTH_TEST | 5 << DEPTH_FUNCTION_SHIFT, ..draw(SHOWN) };
        let fade = Draw { tests: DEPTH_TEST | DEPTH_WRITE_DISABLED | 1 << DEPTH_FUNCTION_SHIFT, ..draw(TRAIL) };
        let sprites = Draw { tests: DEPTH_TEST | DEPTH_WRITE_DISABLED | 5 << DEPTH_FUNCTION_SHIFT, flags: TEXTURED, texture: 2, ..draw(TRAIL) };
        let glow = Draw { flags: TEXTURED, texture: 1, ..draw(SHOWN) };
        let mirror = Draw { flags: TEXTURED, texture: 0, ..draw(QUAD) };
        let race = [road, road, fade, road, mirror, road, sprites, glow];
        assert_eq!(join_later(&race, &textures, 2..3), Some(6));
        // Nothing to do without a run drawn first.
        assert_eq!(join_later(&race, &textures, 0..0), None);
        // A draw between samples the glow buffer: it must see the fade.
        assert_eq!(join_later(&[road, fade, glow, sprites, glow], &textures, 1..2), None);
        // The glow buffer drawn only once: it stays first.
        assert_eq!(join_later(&[road, fade, road, glow], &textures, 1..2), None);
        // A fade writing depth would hide the sprites behind it.
        let writing = Draw { tests: DEPTH_TEST | 1 << DEPTH_FUNCTION_SHIFT, ..draw(TRAIL) };
        assert_eq!(join_later(&[road, writing, road, sprites, glow], &textures, 1..2), None);
        // Drawn into by a run of another framebuffer between: still the next run of its own.
        let other = Draw { flags: TEXTURED, texture: 2, ..draw(QUAD) };
        assert_eq!(join_later(&[road, fade, road, other, road, sprites, glow], &textures, 1..2), Some(5));
    }

    /// `shares_screen_depth`: the same depth buffer (ZBP and stride) as the
    /// screen's draws, at its own x, and no depth written into it.
    #[test]
    fn an_offscreen_framebuffer_shares_the_screens_depth_buffer_by_address() {
        use crate::frame::test_flags::{DEPTH_FUNCTION_SHIFT, DEPTH_TEST, DEPTH_WRITE_DISABLED};
        let mut frame = crate::frame::new_boxed_frame();
        frame.shown_framebuffer = SHOWN;
        let sprites = Draw { tests: DEPTH_TEST | DEPTH_WRITE_DISABLED | 5 << DEPTH_FUNCTION_SHIFT, ..draw(TRAIL) };
        let road = Draw { tests: DEPTH_TEST | 5 << DEPTH_FUNCTION_SHIFT, ..draw(SHOWN) };
        frame.draws[..2].copy_from_slice(&[road, sprites]);
        frame.draw_count = 2;
        let depth = 0x0408_8000;
        {
            let (_, mut catalog) = frame.split();
            catalog.note_depth_buffer(SHOWN, depth, 512);
            catalog.note_depth_buffer(TRAIL, depth, 512);
        }
        assert_eq!(frame.depth_buffer_of(TRAIL), Some((depth, 512)));
        assert!(shares_screen_depth(&frame, TRAIL));
        assert!(!shares_screen_depth(&frame, SHOWN));
        // A depth buffer of its own.
        frame.depth_buffers[1].address = 0x0415_0000;
        assert!(!shares_screen_depth(&frame, TRAIL));
        // Two in the frame: not known.
        frame.depth_buffers[1].address = depth;
        {
            let (_, mut catalog) = frame.split();
            catalog.note_depth_buffer(TRAIL, 0x0415_0000, 512);
        }
        assert_eq!(frame.depth_buffer_of(TRAIL), None);
        assert!(!shares_screen_depth(&frame, TRAIL));
        // Its draws write depth and the screen goes on with it.
        frame.depth_buffers[1].address = depth;
        frame.draws[1].tests &= !DEPTH_WRITE_DISABLED;
        frame.draws[2] = road;
        frame.draw_count = 3;
        assert!(!shares_screen_depth(&frame, TRAIL));
    }

    /// The draws of Phantasy Star Portable's character creator while its race
    /// changes (2026-12-22): the background on the screen, then per
    /// character the off-screen buffer cleared (its colour only), the
    /// character drawn into it with depth, and the buffer blended over the
    /// screen without a depth test; last the depth cleared for the menu.
    fn race_fade(passes: usize) -> Box<crate::frame::Frame> {
        use crate::frame::draw_flags::TEXTURED;
        use crate::frame::test_flags::{DEPTH_FUNCTION_SHIFT, DEPTH_TEST, DEPTH_WRITE_DISABLED};
        let clear = Draw { tests: DEPTH_TEST | 1 << DEPTH_FUNCTION_SHIFT, first_vertex: 0, vertex_count: 6, first_index: 0, index_count: 6, scissor_right: 479, scissor_bottom: 271, ..draw(SHOWN) };
        let model = |framebuffer| Draw { tests: DEPTH_TEST | 7 << DEPTH_FUNCTION_SHIFT, ..draw(framebuffer) };
        let blend = Draw { tests: DEPTH_WRITE_DISABLED, flags: TEXTURED, texture: 0, ..draw(SHOWN) };
        let mut draws = vec![clear, model(SHOWN)];
        for _ in 0..passes {
            draws.extend([draw(TRAIL), model(TRAIL), model(TRAIL), blend]);
        }
        draws.extend([clear, model(SHOWN)]);
        let mut frame = crate::frame::new_boxed_frame();
        frame.shown_framebuffer = SHOWN;
        frame.draws[..draws.len()].copy_from_slice(&draws);
        frame.draw_count = draws.len() as u32;
        for (k, (x, y)) in [(0.0, 0.0), (480.0, 0.0), (0.0, 272.0), (480.0, 0.0), (480.0, 272.0), (0.0, 272.0)].into_iter().enumerate() {
            frame.vertices[k] = crate::frame::FrameVertex { x, y, ..Default::default() };
            frame.indices[k] = k as u16;
        }
        (frame.vertex_count, frame.index_count) = (6, 6);
        frame.textures[0] = texture(TRAIL, format::ABGR5551);
        frame.texture_count = 1;
        let (_, mut catalog) = frame.split();
        catalog.note_depth_buffer(SHOWN, 0x0408_8000, 512);
        catalog.note_depth_buffer(TRAIL, 0x0408_8000, 512);
        frame
    }

    fn fade_chain(frame: &crate::frame::Frame) -> Vec<(Range<usize>, bool)> {
        runs(frame.draws()).map(|(framebuffer, range)| (range, framebuffer == SHOWN)).collect()
    }

    /// The characters vanished during the fade: their buffer has the
    /// screen's depth buffer and they write depth, so it started at a depth
    /// of its own, 1, where "greater or equal" passes nothing.
    #[test]
    fn an_offscreen_run_that_writes_depth_shares_it_too() {
        use DepthFrom::{Nothing, Offscreen, Screen};
        let frame = race_fade(4);
        assert!(shares_screen_depth(&frame, TRAIL));
        assert!(shared_depth_read_late(&frame, |framebuffer| framebuffer == TRAIL));
        let links = written_depth_links(&frame, &fade_chain(&frame)).unwrap();
        let link = |load, store| DepthLink { load, store };
        // Background; character, blend, ... the menu, which clears it first.
        assert_eq!(links[0], link(Nothing, true));
        assert_eq!(links[1], link(Screen, true), "the first character: the screen's depth");
        assert_eq!(links[2], link(Nothing, false), "a blend has nothing to do with it");
        assert_eq!(links[3], link(Offscreen, true), "the next one: what the first left");
        assert_eq!(links[5], link(Offscreen, true));
        assert_eq!(links[7], link(Offscreen, false), "nobody reads the last one's");
        assert_eq!(links[8], link(Nothing, false));
        let one = race_fade(1);
        let links = written_depth_links(&one, &fade_chain(&one)).unwrap();
        assert_eq!(links[..3], [link(Nothing, true), link(Screen, false), link(Nothing, false)]);
    }

    /// The Vita can't give an off-screen target's depth back to the screen
    /// (it has a pixel per PSP pixel, the screen four): a screen that goes on
    /// with what such a run wrote keeps the old way, as do longer chains.
    #[test]
    fn depth_written_off_screen_and_read_on_the_screen_is_not_shared() {
        use crate::frame::test_flags::{DEPTH_TEST, DEPTH_WRITE_DISABLED};
        let last_clear = |frame: &crate::frame::Frame| frame.draws().len() - 2;
        // The last clear leaves out a part of the screen.
        let mut frame = race_fade(2);
        let clear = last_clear(&frame);
        frame.draws[clear].scissor_right = 100;
        assert!(!shares_screen_depth(&frame, TRAIL));
        // No clear at all.
        let mut frame = race_fade(2);
        frame.draws[clear].tests = 0;
        assert!(!shares_screen_depth(&frame, TRAIL));
        // A blend that tests the depth.
        let mut frame = race_fade(2);
        frame.draws[5].tests = DEPTH_TEST | DEPTH_WRITE_DISABLED | 6 << crate::frame::test_flags::DEPTH_FUNCTION_SHIFT;
        assert!(!shares_screen_depth(&frame, TRAIL));
        // More runs than are planned.
        assert!(shares_screen_depth(&race_fade(7), TRAIL));
        assert!(!shares_screen_depth(&race_fade(8), TRAIL));
        // Off-screen first in the frame: the depth before it is unknown.
        let mut frame = race_fade(2);
        frame.draws[0].framebuffer = 0x0420_0000;
        frame.draws[1].framebuffer = 0x0420_0000;
        assert!(!shares_screen_depth(&frame, TRAIL));
    }

    /// God of War in the game: seven 64x64 tiles drawn into a 1024-pixel
    /// 16-bit strip at 0x04161800, then the strip read as 512x64.
    #[test]
    fn tiles_of_a_wider_framebuffer_are_placed_at_their_x() {
        let strip = 0x0416_1800;
        let tile = |k: u32| strip + 0x80 * k;
        let read = |address, width, height, format| TextureDescriptor { width, height, buffer_width: 1024, ..texture(address, format) };
        let mut textures = vec![read(strip, 512, 64, format::BGR5650)];
        textures.extend((1..7).map(|k| read(tile(k), 64, 64, format::BGR5650)));
        textures.push(TextureDescriptor { width: 256, height: 256, buffer_width: 512, ..texture(0x0416_2000, format::ABGR8888) });
        assert_eq!(placement(&textures, tile(3)), (strip, 192));
        assert_eq!(placement(&textures, strip), (strip, 0));
        assert_eq!(placement(&textures, 0x0416_1C00), (0x0416_1C00, 0), "past the 512 pixels read");
        assert_eq!(placement(&textures, 0x0416_2400), (0x0416_2400, 0), "at the end of a row read, not inside");
        let other_rows = [textures[0], TextureDescriptor { buffer_width: 512, ..textures[3] }];
        assert_eq!(placement(&other_rows, tile(3)), (tile(3), 0), "read itself with other rows: not a tile");
        let mut draws: Vec<Draw> = (0..7).map(|k| draw(tile(k))).collect();
        draws.push(draw(SHOWN));
        assert_eq!(sampled(&draws, &textures, SHOWN), slots(&[strip]));
        assert_eq!(sampled_size(&textures, strip), (512, 64));
        assert!(draws_tiles(&draws, &textures));
        let mut counts = [0; 2];
        runs_into(&draws, &[SHOWN, strip], &mut counts, |framebuffer| placement(&textures, framebuffer).0);
        assert_eq!(counts, [1, 7]);
        // God of War's title: framebuffers one row apart are not tiles.
        let title = [
            TextureDescriptor { width: 256, height: 256, buffer_width: 512, ..texture(0x0416_2000, format::ABGR8888) },
            TextureDescriptor { width: 128, height: 128, buffer_width: 512, ..texture(0x0416_2400, format::ABGR8888) },
        ];
        assert_eq!(placement(&title, 0x0416_2400), (0x0416_2400, 0));
        assert_eq!(placement(&title, 0x0416_2600), (0x0416_2600, 0));
    }

    /// God of War's shadow strip: the runs into its tiles share one scene,
    /// up to the first that reads the strip, needs depth or draws elsewhere.
    #[test]
    fn runs_into_tiles_of_one_framebuffer_share_a_scene() {
        use crate::frame::draw_flags::TEXTURED;
        use crate::frame::test_flags::{DEPTH_FUNCTION_SHIFT, DEPTH_TEST, DEPTH_WRITE_DISABLED};
        let strip = 0x0416_1800;
        let copy = 0x0418_1800;
        let tile = |k: u32| strip + 0x80 * k;
        let read = |address, width| TextureDescriptor { width, height: 64, buffer_width: 1024, ..texture(address, format::BGR5650) };
        let mut textures = vec![read(strip, 512)];
        textures.extend((1..7).map(|k| read(tile(k), 64)));
        textures.push(texture(0x09BF_BEE0, format::DXT5));
        let game_texture = 7;
        let into = |framebuffer: u32, texture: u32| Draw { flags: TEXTURED, texture, ..draw(framebuffer) };
        let mut draws: Vec<Draw> = (0..7).flat_map(|k| [into(tile(k), game_texture), into(tile(k), game_texture)]).collect();
        draws.extend([into(copy, 3), into(strip, game_texture), draw(SHOWN)]);
        let end = |draws: &[Draw], start: usize| tile_runs_end(draws, &textures, &(start..start + 2), |_| true);
        assert_eq!(end(&draws, 0), 14, "all seven, not the copy");
        assert_eq!(end(&draws, 4), 14, "from a tile in the middle");
        assert_eq!(end(&draws, 12), 14, "nothing follows the last tile");
        // A tile that reads another tile of the strip needs what was drawn before.
        let mut reading = draws.clone();
        reading[7] = into(tile(3), 1);
        assert_eq!(end(&reading, 0), 6);
        // Depth: a scene starts with a depth of its own.
        let mut tested = draws.clone();
        tested[8].tests = DEPTH_TEST | 5 << DEPTH_FUNCTION_SHIFT;
        assert_eq!(end(&tested, 0), 8);
        assert_eq!(end(&tested, 8), 10, "nor may a run with depth be joined to");
        tested[8].tests = DEPTH_TEST | DEPTH_WRITE_DISABLED | 1 << DEPTH_FUNCTION_SHIFT;
        assert_eq!(end(&tested, 0), 14, "always passes and writes none");
        // A run into a framebuffer without a target between two tiles is left out.
        let mut between = draws.clone();
        between.splice(4..4, [draw(QUAD), draw(QUAD)]);
        assert_eq!(tile_runs_end(&between, &textures, &(0..2), |framebuffer| framebuffer != QUAD), 16);
        assert_eq!(tile_runs_end(&between, &textures, &(0..2), |_| true), 4);
        // God of War's bloom chain: the screen copied into a target, a pass
        // from that target back onto the screen, then the target again. The
        // pass between is drawn, so nothing joins across it.
        let bloom = 0x0416_2000;
        let level = TextureDescriptor { width: 256, height: 256, ..texture(bloom, format::ABGR8888) };
        let chain = [into(bloom, 1), into(SHOWN, 0), into(bloom, 1), into(bloom, 1)];
        let read = [level, texture(SHOWN, format::ABGR8888)];
        assert_eq!(tile_runs_end(&chain, &read, &(0..1), |framebuffer| framebuffer == SHOWN || framebuffer == bloom), 1);
    }

    #[test]
    fn sampled_size_is_the_largest_texture_at_the_framebuffer() {
        // God of War's bloom level at 0x04162400: read as 128x64 and 128x128.
        let level = 0x0416_2400;
        let sized = |address, width, height| TextureDescriptor { width, height, ..texture(address, format::ABGR8888) };
        let textures = [
            sized(level, 128, 64),
            sized(SHOWN, 512, 512),
            sized(level, 128, 128),
            sized(0x0436_2400, 64, 256), // a VRAM mirror of the same address
            TextureDescriptor { width: 512, height: 512, ..texture(level, format::CLUT8) }, // not a framebuffer read
        ];
        assert_eq!(sampled_size(&textures, level), (128, 256));
        assert_eq!(sampled_size(&textures, TRAIL), (0, 0));
    }

    /// NFS UR's title: clear the screen, fade the trail buffer, a quad into
    /// 0x04110000, then the screen with the trail buffer as a texture.
    fn nfs_title() -> (Vec<Draw>, Vec<TextureDescriptor>) {
        let draws = vec![draw(SHOWN), draw(TRAIL), draw(QUAD), draw(SHOWN), draw(SHOWN), draw(SHOWN)];
        let textures = vec![texture(0x09BF_BEE0, format::DXT5), texture(TRAIL, format::BGR5650)];
        (draws, textures)
    }

    #[test]
    fn runs_follow_the_draw_order() {
        let (draws, _) = nfs_title();
        let runs: Vec<_> = runs(&draws).collect();
        assert_eq!(runs, vec![(SHOWN, 0..1), (TRAIL, 1..2), (QUAD, 2..3), (SHOWN, 3..6)]);
        assert_eq!(super::runs(&[]).count(), 0);
    }

    #[test]
    fn only_sampled_off_screen_framebuffers_get_targets() {
        let (draws, textures) = nfs_title();
        // The trail buffer is read back; the quad's buffer isn't.
        assert_eq!(sampled(&draws, &textures, SHOWN), slots(&[TRAIL]));
    }

    #[test]
    fn the_shown_framebuffer_is_never_off_screen() {
        // MTX samples the other framebuffer (motion blur) but draws only the
        // shown one: nothing off-screen.
        let draws = vec![draw(SHOWN), draw(SHOWN)];
        let textures = vec![texture(0x0408_8000, format::ABGR8888), texture(SHOWN, format::ABGR8888)];
        assert_eq!(sampled(&draws, &textures, SHOWN), slots(&[]));
    }

    #[test]
    fn mirrors_count_and_index_or_dxt_reads_do_not() {
        let draws = vec![draw(TRAIL), draw(SHOWN)];
        // The trail buffer sampled through a VRAM mirror.
        assert_eq!(sampled(&draws, &[texture(TRAIL | 0x0020_0000, format::BGR5650)], SHOWN), slots(&[TRAIL]));
        assert_eq!(sampled(&draws, &[texture(TRAIL, format::CLUT8)], SHOWN), slots(&[]));
        assert_eq!(sampled(&draws, &[texture(TRAIL, format::DXT1)], SHOWN), slots(&[]));
    }

    fn textured(framebuffer: u32, texture: u32) -> Draw {
        Draw { framebuffer, texture, flags: crate::frame::draw_flags::TEXTURED, ..Default::default() }
    }

    #[test]
    fn god_of_war_bloom_chain_gets_a_target_per_framebuffer() {
        // God of War's title (2026-11-22): a blur pre-pass ping-pongs two
        // 565 buffers, the scene goes to the screen, then a bloom chain
        // samples the screen into 0x04162000 (256x256), 0x04162400 (128),
        // 0x04162600 (64) and back up, and the screen samples 0x04162000.
        // Each of the five must get a target, else the chain reads VRAM
        // nobody drew (a band of noise across the title).
        const SCREEN: u32 = 0x0408_C000;
        const BLUR_A: u32 = 0x0416_1800;
        const BLUR_B: u32 = 0x0418_1800;
        const LEVEL_0: u32 = 0x0416_2000;
        const LEVEL_1: u32 = 0x0416_2400;
        const LEVEL_2: u32 = 0x0416_2600;
        // Read as in the title's dump (tests/dumps/gow_UCES00842/title.bin).
        let sized = |address, format, width, height, buffer_width| TextureDescriptor { width, height, buffer_width, ..texture(address, format) };
        let textures = vec![
            sized(BLUR_A, format::BGR5650, 64, 64, 1024),
            sized(BLUR_B, format::BGR5650, 32, 32, 1024),
            sized(SCREEN, format::ABGR8888, 512, 512, 512),
            sized(LEVEL_0, format::ABGR8888, 256, 256, 512),
            sized(LEVEL_1, format::ABGR8888, 128, 128, 512),
            sized(LEVEL_2, format::ABGR8888, 64, 64, 512),
        ];
        let draws = vec![
            draw(BLUR_A),
            textured(BLUR_B, 0),
            textured(BLUR_A, 1),
            draw(SCREEN),
            textured(LEVEL_0, 2),
            textured(LEVEL_1, 3),
            textured(LEVEL_2, 4),
            textured(LEVEL_1, 5),
            textured(LEVEL_0, 4),
            textured(SCREEN, 3),
        ];
        assert_eq!(sampled(&draws, &textures, SCREEN), slots(&[BLUR_A, BLUR_B, LEVEL_0, LEVEL_1, LEVEL_2]));
        // The chain samples the screen mid-frame: drawn in GE order.
        assert!(!offscreen_first(&draws, &textures, SCREEN, |framebuffer| framebuffer != SCREEN));
        // Drawn so, the screen, BLUR_A and two levels get two scenes each:
        // their targets need room for two scenes per frame, or the second
        // waits for the GPU to finish the first (~26 ms per frame).
        let framebuffers = [SCREEN, BLUR_A, BLUR_B, LEVEL_0, LEVEL_1, LEVEL_2, 0x0411_0000];
        let mut counts = [0u32; 7];
        runs_into(&draws, &framebuffers, &mut counts, |framebuffer| framebuffer);
        assert_eq!(counts, [2, 2, 1, 2, 2, 1, 0]);
        // Only from a run into another framebuffer: the screen's scene has
        // ended there, so our target of it is the texture.
        assert!(screen_read_only_by_other_runs(&draws, &textures, SCREEN));
    }

    #[test]
    fn the_screen_read_while_drawn_into_is_no_target_texture() {
        let textures = vec![texture(SHOWN, format::ABGR8888), texture(TRAIL, format::BGR5650)];
        // Read by a draw into the screen itself (feedback within one scene).
        let into_itself = vec![draw(SHOWN), textured(TRAIL, 0), textured(SHOWN, 0)];
        assert!(!screen_read_only_by_other_runs(&into_itself, &textures, SHOWN));
        // Not read at all (an untextured draw doesn't read texture 0).
        let not_read = vec![draw(SHOWN), draw(TRAIL), textured(SHOWN, 1)];
        assert!(!screen_read_only_by_other_runs(&not_read, &textures, SHOWN));
        // Through a VRAM mirror, from another run: read from the target.
        let mirrored = [texture(SHOWN | 0x0020_0000, format::ABGR8888)];
        assert!(screen_read_only_by_other_runs(&[draw(SHOWN), textured(TRAIL, 0)], &mirrored, SHOWN));
        // As palette indices it is something else.
        let indices = [texture(SHOWN, format::CLUT8)];
        assert!(!screen_read_only_by_other_runs(&[draw(SHOWN), textured(TRAIL, 0)], &indices, SHOWN));
    }

    #[test]
    fn nfs_title_draws_its_trail_buffer_first() {
        // Clear, fade the trail buffer, quad, screen with the trail buffer.
        let draws = vec![draw(SHOWN), draw(TRAIL), draw(QUAD), textured(SHOWN, 1), draw(SHOWN), textured(SHOWN, 0)];
        let (_, textures) = nfs_title();
        assert!(offscreen_first(&draws, &textures, SHOWN, |framebuffer| framebuffer == TRAIL));
    }

    #[test]
    fn not_first_when_the_order_matters() {
        let textures = vec![texture(TRAIL, format::BGR5650), texture(SHOWN, format::BGR5650)];
        let has_target = |framebuffer| framebuffer == TRAIL;
        // A shown draw reads the trail buffer before the frame draws it.
        let early_read = vec![textured(SHOWN, 0), draw(TRAIL), textured(SHOWN, 0)];
        assert!(!offscreen_first(&early_read, &textures, SHOWN, has_target));
        // The trail buffer's draws read the screen.
        let reads_screen = vec![draw(SHOWN), textured(TRAIL, 1), textured(SHOWN, 0)];
        assert!(!offscreen_first(&reads_screen, &textures, SHOWN, has_target));
        // Drawn in two runs.
        let twice = vec![draw(TRAIL), draw(SHOWN), draw(TRAIL), textured(SHOWN, 0)];
        assert!(!offscreen_first(&twice, &textures, SHOWN, has_target));
        // Framebuffers without targets don't count.
        assert!(offscreen_first(&twice, &textures, SHOWN, |_| false));
    }

    /// Kenka Bancho's afterimage frame: the screen's clear, the trail run
    /// into the copy (drawn apart, first), the scene, the glow, the HUD.
    #[test]
    fn runs_without_the_copy_run_join_around_it() {
        const COPY: u32 = 0x0943_A080;
        const GLOW: u32 = 0x0415_4000;
        let draws: Vec<Draw> = [SHOWN, COPY, COPY, SHOWN, SHOWN, GLOW, SHOWN].iter().map(|&framebuffer| draw(framebuffer)).collect();
        let joined: Vec<_> = runs_without(&draws, 1..3).collect();
        assert_eq!(joined, vec![(SHOWN, 0..5), (GLOW, 5..6), (SHOWN, 6..7)]);
        assert_eq!(runs_without(&draws, 0..0).collect::<Vec<_>>(), runs(&draws).collect::<Vec<_>>(), "nothing apart: the runs");
        // Apart at the start or the end.
        assert_eq!(runs_without(&draws[1..], 0..2).collect::<Vec<_>>(), vec![(SHOWN, 2..4), (GLOW, 4..5), (SHOWN, 5..6)]);
        let tail: Vec<Draw> = [SHOWN, SHOWN, COPY].iter().map(|&framebuffer| draw(framebuffer)).collect();
        assert_eq!(runs_without(&tail, 2..3).collect::<Vec<_>>(), vec![(SHOWN, 0..3)]);
    }

    #[test]
    fn at_most_max_offscreen_each_once() {
        // One framebuffer more than there are places, the first drawn twice.
        let framebuffers: Vec<u32> = (0..=MAX_OFFSCREEN as u32).map(|n| 0x0410_0000 + n * 0x2_0000).collect();
        let mut draws = vec![draw(framebuffers[0]), draw(SHOWN)];
        draws.extend(framebuffers.iter().map(|&framebuffer| draw(framebuffer)));
        draws.push(draw(SHOWN));
        let textures: Vec<_> = framebuffers.iter().map(|&address| texture(address, format::ABGR8888)).collect();
        assert_eq!(sampled(&draws, &textures, SHOWN), slots(&framebuffers[..MAX_OFFSCREEN]));
    }
}
