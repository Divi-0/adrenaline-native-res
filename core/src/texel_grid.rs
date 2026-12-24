//! Draws whose texture lies on the PSP's pixel grid one texel to one pixel
//! (HUDs, menus, text): on the PSP each pixel samples its texel's centre,
//! so the GE's bilinear filter returns the texel itself and the picture is
//! crisp. At 2x our pixels sample a quarter texel off the centres and the
//! filter mixes in the neighbours: smooth, but one-texel details (Kenka
//! Bancho's dark flame outlines in its HUD) come out paler than the PSP's
//! (2026-11-28: the fireball strip 5.8/7.5/4.6 abs against the PSP's picture
//! at 2x, 3.0/3.0/2.4 sampled at the PSP's own pixel centres). Such draws are
//! drawn with the nearest texel instead, which at 2x gives the PSP's
//! picture, each texel a 2x2 block.
//!
//! The test (`samples_texel_centres`): every triangle maps screen to texels
//! by a unit scale per axis (mirrored allowed, no rotation, no perspective),
//! with the PSP's pixel centres at most `CENTRE_TOLERANCE` from texel
//! centres. Used by the Vita's draw (debug `texelgrid`) and the replay.
//!
//! Not quite the texel itself everywhere (`grid_sampling`): the GE
//! interpolates u and v per triangle through fixed-point planes whose
//! gradients come from an approximate reciprocal and are floored, anchored
//! at one vertex, and cuts the result to 1/16 texel. So in a triangle the
//! GE may sample a sixteenth of a texel past the centre, and its filter
//! mixes 1/16 of the next texel into every pixel: Kenka Bancho's CONFIRM
//! stamp (name entry) is two triangles, the upper left one samples the
//! texel, the lower right one 1/16 lower (Sony's picture of the same frame:
//! 0.93 of the texel + 0.06 of the one below there, the upper left 1.00;
//! 2026-11-28). `ge_offset` reproduces it from ppsspp-ref's probed model
//! (GPU/Software/Rasterizer.cpp ComputePlane / ComputeUVPlanes /
//! GetTextureCoordinatesGE, Sampler.cpp TexelFixed): per triangle the GE's
//! sample position in 1/16 texels against the texel our nearest sampling
//! takes. Triangles with an offset are drawn by the GE's filter at that
//! offset (Vita: the TEXEL_SNAP programs, debug `texelsnap`).
//!
//! Draws a hair off one texel per pixel (`near_unit`: Need for Speed
//! Underground Rivals maps all its 2D, HUD, menus, title and movies, at
//! 0.998 x 0.996 texels per pixel; Final Fantasy's menu at exactly one with
//! the pixel centres on texel edges): the PSP's sample drifts across the
//! texels, from a texel's centre to its edge over a few hundred pixels, so
//! no offset holds for a whole triangle. Our 2x pixels sample a quarter texel
//! from where the GE does, and the filter mixes in what the GE leaves out:
//! where a texture's transparent texels are white (NFS's HUD panel), a dark
//! one-texel frame line came out ~2.6 times as bright as the PSP's. Such
//! draws are sampled where the GE samples them, at the PSP pixel's centre,
//! with the GE's filter (`CENTRE_OFFSET`; debug `uvcentre`): there is no
//! texture detail between one texel per pixel to gain at 2x. Replay of every
//! regression scene against its original: NFS title 5.18 -> 0.91, movie 0.90
//! -> 0.06, menu 4.94 -> 3.25, race 5.21 -> 4.33, Final Fantasy's menu 4.02
//! -> 3.56, Kenka Bancho's tip 0.88 -> 0.49 and difficulty 0.89 -> 0.75, three
//! God of War scenes 0.12 .. 0.16 closer, none farther; on the Vita against
//! Sony's same frozen frame NFS's title 2.69 -> 1.02, the race HUD panel 2.95
//! -> 2.12 (2026-12-10).
//!
//! Draws with the nearest filter whose quads show one texel after the other
//! (`GridSampling::turns`): Final Fantasy's text is drawn from the middle of
//! a glyph's first texel to the middle of its last, 9 texels on 10 pixels.
//! The GE takes the texel its plane has at the pixel's centre, floored
//! (ppsspp-ref Rasterizer.cpp `GetTextureCoordinatesGE`, Sampler.cpp
//! `SampleNearest`): texels 156, 157 .. 165, each on one pixel. Our 2x pixels
//! lie a quarter pixel beside the centre, and half of them took the next
//! texel: every glyph grew a lopsided outline. Such quads are put on whole
//! pixels and whole texels (`turn`), where the nearest texel at 2x is the
//! PSP's picture (2026-12-19).

use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::facing;
use crate::frame::{draw_flags, Draw, Frame, FrameVertex, RawCamera, RawTransform};
use crate::ge_grid::ReadVertices;
use crate::ge_math;
use crate::texel_turns::{any_turns, Sprites};
use crate::vertex::VertexFormat;
use crate::vertex_room::{Copied, VertexRoom};

pub mod line_tiles;

/// Draws on the texel grid take the nearest texel (debug `texelgrid`,
/// default on); off: their own filter, as before 2026-11-28.
pub static TEXEL_GRID: AtomicBool = AtomicBool::new(true);

/// Triangles on the grid where the GE samples off the texel's centre take
/// the GE's filter at its offset (debug `texelsnap`, default on); off: the
/// nearest texel in every triangle (`grid_sampling` gives no offsets).
pub static TEXEL_SNAP: AtomicBool = AtomicBool::new(true);

/// Draws a hair off one texel per pixel (`near_unit`) are sampled at the
/// PSP pixel's centre with the GE's filter (debug `uvcentre`, default on;
/// `CENTRE_OFFSET`); off: their own filter, as before 2026-12-10. Needs
/// `TEXEL_SNAP` (the same programs) and `TEXEL_GRID`.
pub static UV_CENTRE: AtomicBool = AtomicBool::new(true);

/// The triangles of a draw sampled at the PSP pixel's centre (`UV_CENTRE`)
/// cover the PSP's whole pixels (`placed_corners`; debug `pixeledges`,
/// default on); off: the 2x pixels their own edges cover.
pub static PIXEL_EDGES: AtomicBool = AtomicBool::new(true);

/// Of a draw sampled at the centre whose alpha test fails alpha 0,
/// `placed_corners` gives the triangles with three corners of alpha 0 no
/// area: nothing of them is ever written (`zero_alpha::rejects_zero`), and
/// the draw's triangles stay counted as they are (offsets, runs of one
/// depth). Phantasy Star Portable's title fades its glow in and out letter by
/// letter in one draw. Debug `fadedtriangles`, default on; off: drawn, the
/// test failing each fragment.
pub static FADED_TRIANGLES: AtomicBool = AtomicBool::new(true);

/// Draws near one texel per pixel along one axis only and stretched along the
/// other are sampled at the PSP pixel's centre too (`unit_one_way`; debug
/// `stretchedges`, default on); off: their own filter, as before 2026-12-12.
/// Needs `UV_CENTRE`.
pub static STRETCHED: AtomicBool = AtomicBool::new(true);

/// Draws past `MAX_CORNERS` whose sprites are all `whole_sprite`s take the
/// nearest texel (debug `wholesprites`, default on); off: sampled at the PSP
/// pixel's centre, as before 2026-12-19 (the same texels).
pub static WHOLE_SPRITES: AtomicBool = AtomicBool::new(true);

/// Nearest draws whose quads show one texel after the other, a pixel each,
/// without lying on the texel grid are put on it (`turn`; debug `texelturns`,
/// default on); off: their own corners, as before 2026-12-19.
pub static TEXEL_TURNS: AtomicBool = AtomicBool::new(true);

/// The planes of parts sampled at the PSP pixel's centre are nudged down where
/// that keeps more samples in their sixteenth of a texel (`UvPlane::beside`;
/// debug `samplesides`, default on); off: always up, as before 2026-12-20.
pub static BESIDE_DOWN: AtomicBool = AtomicBool::new(true);

/// The most texels per PSP pixel along the stretched axis for `STRETCHED`: a
/// tile between the ends of a frame shows a few texels on many pixels. A
/// layer near the screen's size (Final Fantasy's vignette, 124 texels on 136
/// pixels, all of the screen) isn't one: at the PSP pixel's centre it came
/// 0.17 levels closer and cost 14 ms of GPU time, 60 -> 36 frames a second.
const STRETCHED_SCALE: f32 = 0.5;

/// How far a draw's texels per PSP pixel may be from one (per axis, and
/// the cross terms from 0) for `UV_CENTRE`. NFS's 2D: 0.0021 and 0.0037;
/// MTX Mototrax's race start 0.006 and 0.010; the next scales seen in the
/// regression scenes are 0.06 (God of War) and above.
pub const NEAR_UNIT_TOLERANCE: f32 = 1.0 / 64.0;

/// `GridSampling::offsets` of every triangle of a draw sampled at the PSP
/// pixel's centre (`UV_CENTRE`): out of the 1/16 offsets' range (-8 .. 8).
/// The TEXEL_SNAP programs see it in uTexSize.zw (> 32: the centre's UV,
/// uv + ddx(uv) dx + ddy(uv) dy toward it, then the GE's 1/16 texel
/// position and filter, `GeTexel`).
pub const CENTRE_OFFSET: i8 = 64;

/// The most corners of a draw sampled at the PSP pixel's centre (text and
/// menus drawn as one draw of many quads: NFS's menu font 142 triangles,
/// Final Fantasy's menu 80); the test stops at the first triangle that is neither on
/// the grid nor `near_unit`.
pub const MAX_CENTRE_CORNERS: usize = 3072;

/// Raw draws in perspective are tested too if they are upright layers facing
/// the screen (`facing`), of at most `MAX_CORNERS` corners, and raw draws
/// whose vertices the GPU reads in place from PSP RAM, from a copy of them
/// (`vertex_room`; debug `rawlayers`, default on); off: only draws whose w is
/// the projection's, from vertices of ours, as before 2026-12-22. Phantasy
/// Star Portable draws all its 2D as such layers: text, buttons, windows.
pub static RAW_LAYERS: AtomicBool = AtomicBool::new(true);

/// Draws whose result `grid_sampling_memo` remembers (debug `gridmemo`,
/// default on); off: every draw tested anew, as before 2026-11-30.
pub static GRID_MEMO: AtomicBool = AtomicBool::new(true);

/// The most triangle corners looked at; bigger draws keep their filter (the
/// test runs for every draw drawn, on the display thread).
pub const MAX_CORNERS: usize = 96;

/// The most triangles of a draw on the grid.
pub const MAX_TRIANGLES: usize = MAX_CORNERS / 3;

/// How far a PSP pixel centre may lie from a texel centre, in texels: the
/// GE places vertices on a 1/16 pixel grid.
pub const CENTRE_TOLERANCE: f32 = 1.0 / 16.0;

/// Slack of the unit scale (texels per pixel) and of w's constancy.
const SCALE_TOLERANCE: f32 = 1.0 / 1024.0;

/// Whether `draw` (textured, linear filter, no mip levels) samples its
/// texture one texel per PSP pixel at the texel centres in every triangle,
/// and has at most `MAX_CORNERS` corners (`screen_corners`). False with the
/// switch off.
pub fn samples_texel_centres(frame: &Frame, draw: &Draw) -> bool {
    walk(frame, draw, None, None)
}

/// Where the GE samples a draw on the texel grid, per triangle in the order
/// of `Frame::screen_corners` (`Frame::draw_indices`): `offsets[i]` is the
/// GE's sample position in triangle i, in 1/16 texels per axis, from the
/// start of the texel the nearest texel takes there, minus half a texel:
/// (TexelFixed(s x size x 16) - 8) - 16 k. 0 = the texel itself (its
/// centre), 1 = 1/16 of the next texel mixed in, -1 = 1/16 of the one
/// before (wrapping into the texel before). Both triangles of a sprite
/// (`RECTANGLES`, `RAW_SPRITES`) take the sprite's offset (`sprite_offset`:
/// one plane per sprite on the GE). Triangles without area, rotated sprites
/// and draws with a triangle whose offset isn't the same at all its pixels
/// get 0 (the nearest texel, as before), as does every triangle with
/// `TEXEL_SNAP` off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridSampling {
    pub triangles: usize,
    pub offsets: [[i8; 2]; MAX_TRIANGLES],
    /// Every triangle sampled at the PSP pixel's centre (`UV_CENTRE`):
    /// `offset` gives `CENTRE_OFFSET` for each, `offsets` is unused and
    /// `triangles` may be beyond `MAX_TRIANGLES`.
    pub centre: bool,
    /// With `centre`: every triangle is half of an upright rectangle
    /// (`placed_corners`).
    pub upright: bool,
    /// A nearest draw with quads that show one texel after the other
    /// (`TEXEL_TURNS`): the nearest texel from the corners `placed_corners`
    /// gives. `triangles` may be beyond `MAX_TRIANGLES`.
    pub turns: bool,
}

impl GridSampling {
    /// The draw's corners come from `placed_corners`.
    pub fn is_placed(&self) -> bool {
        self.centre || self.turns
    }

    /// The draw is sampled at the PSP pixel's centre (`CENTRE_OFFSET`).
    pub fn is_centre(&self) -> bool {
        self.centre
    }

    /// Every triangle takes the nearest texel (no offsets).
    pub fn is_nearest(&self) -> bool {
        !self.centre && self.offsets[..self.triangles.min(MAX_TRIANGLES)].iter().all(|&offset| offset == [0, 0])
    }

    /// No triangle mixes the texel row below its nearest one in (an offset
    /// above the centre mixes the one above).
    pub fn reads_no_row_below(&self) -> bool {
        !self.centre && self.offsets[..self.triangles.min(MAX_TRIANGLES)].iter().all(|offset| offset[1] <= 0)
    }

    /// Triangle `i`'s offset ([0, 0] past the end; `CENTRE_OFFSET` for
    /// every triangle of a draw sampled at the centre).
    pub fn offset(&self, i: usize) -> [i8; 2] {
        if self.centre {
            [CENTRE_OFFSET; 2]
        } else if i < self.triangles.min(MAX_TRIANGLES) {
            self.offsets[i]
        } else {
            [0, 0]
        }
    }
}

/// `samples_texel_centres` with the GE's offset of each triangle
/// (`GridSampling`), or None if the draw isn't on the grid.
pub fn grid_sampling(frame: &Frame, draw: &Draw) -> Option<GridSampling> {
    grid_sampling_over(frame, draw, None)
}

/// `grid_sampling`. `copied`: the vertices of a raw draw the GPU reads in
/// place (`copy_in_place`); without them it isn't on the grid.
pub fn grid_sampling_over(frame: &Frame, draw: &Draw, copied: Option<Copied>) -> Option<GridSampling> {
    if let Some(quick) = quick_turns(frame, draw) {
        return quick;
    }
    let mut sampling = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
    if !walk(frame, draw, copied, Some(&mut sampling)) {
        return None;
    }
    Some(sampling)
}

/// The most corners `KeptCorners` holds: 128 triangles, 12 KiB (Need for
/// Speed's race: its HUD text has 110).
const MOST_KEPT: usize = 384;

/// A draw's screen corners as `grid_sampling_keeping` came across them, for
/// `placed_corners` to take instead of reading and transforming the vertices
/// again.
pub struct KeptCorners {
    corners: [MaybeUninit<FrameVertex>; MOST_KEPT],
    /// How many came; beyond `MOST_KEPT`: not all are held.
    count: usize,
}

impl KeptCorners {
    #[inline(always)]
    pub const fn new() -> Self {
        KeptCorners { corners: [const { MaybeUninit::uninit() }; MOST_KEPT], count: 0 }
    }

    fn keep(&mut self, corner: &FrameVertex) {
        if let Some(slot) = self.corners.get_mut(self.count) {
            slot.write(*corner);
        }
        self.count += 1;
    }

    /// How many corners the test looked at.
    pub fn looked_at(&self) -> usize {
        self.count
    }

    /// The draw's corners, if they are `count` and all held.
    fn all(&self, count: usize) -> Option<&[FrameVertex]> {
        let held = self.corners.get(..self.count).filter(|_| self.count == count)?;
        // Safe: the first `count` were written (`keep`).
        Some(unsafe { core::slice::from_raw_parts(held.as_ptr() as *const FrameVertex, held.len()) })
    }
}

impl Default for KeptCorners {
    fn default() -> Self {
        Self::new()
    }
}

/// The grid test of a nearest draw whose sprites or triangles `texel_turns`
/// takes, the same as `classify_nearest`'s; None: another draw. (Not inlined:
/// three callers.)
#[inline(never)]
fn quick_turns(frame: &Frame, draw: &Draw) -> Option<Option<GridSampling>> {
    if draw.flags & draw_flags::LINEAR_FILTER != 0 {
        return None;
    }
    let setup = setup(frame, draw)?;
    let (turns, triangles) = any_turns(frame, draw, setup.size)?;
    Some(turns.then(|| GridSampling {
        triangles,
        offsets: [[0; 2]; MAX_TRIANGLES],
        centre: false,
        upright: true,
        turns: true,
    }))
}

/// `VertexRoom::fill` with `draw`'s vertices if the GPU reads them in place
/// from PSP RAM and the draw may be on the grid: what `grid_sampling_over` and
/// its siblings and `placed_corners` need to know its corners.
pub fn copy_in_place(frame: &Frame, draw: &Draw, room: &mut VertexRoom, read: ReadVertices) {
    room.clear();
    if draw.flags & draw_flags::RAW_PSP_RAM != 0 && RAW_LAYERS.load(Ordering::Relaxed) && may_be_on_grid(frame, draw) {
        room.fill(frame, draw, MAX_CORNERS, read);
    }
}

/// A raw draw is asked for its first triangle's scale before all else
/// (`off_at_first_triangle`): the same results. Debug `gridfirst`, default
/// on; off: every corner worked out first.
pub static GRID_FIRST: AtomicBool = AtomicBool::new(true);

/// Whether raw `draw` is off the grid by its first triangle alone: neither
/// axis near one texel per PSP pixel, by twice what `classify` lets pass
/// (`texel_map`, `near_unit`, `unit_one_way` all want one of them). Places
/// and texture coordinates only: `RawCorners` (colors, fog, cutting) of the
/// same three cost ~10 times that, and Phantasy Star Portable's title asks 19
/// such layers a frame. False: not known.
#[inline(never)]
fn off_at_first_triangle(frame: &Frame, draw: &Draw, setup: &Setup, copied: Option<Copied>) -> bool {
    let in_place = draw.flags & draw_flags::RAW_PSP_RAM != 0;
    if draw.flags & draw_flags::RAW_VERTICES == 0 || setup.nearest || setup.sprites || draw.bones != 0 || !GRID_FIRST.load(Ordering::Relaxed) {
        return false;
    }
    let Some((transform, camera)) = frame.raw_transform_of(draw) else { return false };
    let (bytes, skipped) = match copied {
        Some(copied) => (copied.bytes, copied.skipped),
        None if in_place => return false,
        None => (frame.raw_bytes().get(draw.first_vertex as usize..).unwrap_or(&[]), 0),
    };
    let colors = frame.raw_colors_of(draw).copied().unwrap_or_default();
    let Some(places) = crate::ge_grid::RawPlaces::new(draw, transform, camera, &colors) else { return false };
    let stride = VertexFormat(draw.vertex_format).layout().size as usize;
    if skipped % stride != 0 {
        return false;
    }
    let mut indices = frame.draw_indices(draw);
    let mut corner = || {
        let corner = places.corner(bytes, (indices.next()? as usize).checked_sub(skipped / stride)?)?;
        // (Well inside the GE's screen range: a triangle past it is left out.)
        let on_screen = |value: f32, offset: f32| (16.0..4080.0).contains(&(value + offset));
        (on_screen(corner.x, camera.depth[2]) && on_screen(corner.y, camera.depth[3])).then_some(corner)
    };
    let (Some(a), Some(b), Some(c)) = (corner(), corner(), corner()) else { return false };
    let (e1, e2) = ((b.x - a.x, b.y - a.y), (c.x - a.x, c.y - a.y));
    let det = e1.0 * e2.1 - e1.1 * e2.0;
    let across = ((b.u - a.u) * e2.1 - (c.u - a.u) * e1.1) * setup.size.0 / det;
    let down = ((c.v - a.v) * e1.0 - (b.v - a.v) * e2.0) * setup.size.1 / det;
    let far = |scale: f32| (scale.abs() - 1.0).abs() > 2.0 * NEAR_UNIT_TOLERANCE;
    det.abs() > 1.0 && far(across) && far(down)
}

/// `grid_sampling`, the corners it came across into `kept` (a new one).
/// `copied`: as for `grid_sampling_over`.
pub fn grid_sampling_keeping(frame: &Frame, draw: &Draw, copied: Option<Copied>, kept: &mut KeptCorners) -> Option<GridSampling> {
    if let Some(quick) = quick_turns(frame, draw) {
        return quick; // (`placed_corners` reads them as quickly.)
    }
    let setup = setup(frame, draw)?;
    let offsets = TEXEL_SNAP.load(Ordering::Relaxed);
    let centre = offsets && UV_CENTRE.load(Ordering::Relaxed);
    let mut sampling = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
    // (By reference: the iterator is 2.5 KiB, and the corners are 12.)
    let mut corners = frame.screen_corners_over(draw, copied);
    let corners = corners.by_ref().inspect(|corner| kept.keep(corner));
    classify(corners, &setup, offsets, centre, Some(&mut sampling)).then_some(sampling)
}

/// `grid_sampling`, the result remembered in `memo` for draws of at most
/// `MEMO_CORNERS` corners (2D panels, HUD quads: the same every frame). The
/// test after the corners (`classify`: texel maps, the GE's UV planes per
/// triangle, ~60 % of the test's time) is a function of the corners' x, y,
/// w, u and v, the texture's size, the viewport centre and two flags, so a
/// draw whose inputs equal a remembered one's bit for bit gets that one's
/// result: the same as testing it anew. Larger draws are tested as before
/// (the same corners, in the same order). With `GRID_MEMO` off: as
/// `grid_sampling`. `copied`: as for `grid_sampling_over`.
pub fn grid_sampling_memo(frame: &Frame, draw: &Draw, copied: Option<Copied>, memo: &mut GridMemo) -> Option<GridSampling> {
    if !GRID_MEMO.load(Ordering::Relaxed) {
        return grid_sampling_over(frame, draw, copied);
    }
    if let Some(quick) = quick_turns(frame, draw) {
        return quick;
    }
    let setup = setup(frame, draw)?;
    if off_at_first_triangle(frame, draw, &setup, copied) {
        memo.turned_down += 1;
        return None;
    }
    let offsets = TEXEL_SNAP.load(Ordering::Relaxed);
    let centre = offsets && UV_CENTRE.load(Ordering::Relaxed);
    let mut sampling = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
    // The corners first, on the stack.
    let mut corners = [FrameVertex::default(); MEMO_CORNERS];
    let mut count = 0;
    let mut rest = frame.screen_corners_over(draw, copied);
    let mut extra = None;
    for corner in rest.by_ref() {
        if count == MEMO_CORNERS {
            extra = Some(corner);
            break;
        }
        corners[count] = corner;
        count += 1;
    }
    if let Some(extra) = extra {
        let found = classify(corners.into_iter().chain(Some(extra)).chain(rest), &setup, offsets, centre, Some(&mut sampling));
        return found.then_some(sampling);
    }
    let key = MemoKey::new(&corners[..count], &setup, offsets, centre);
    if let Some(result) = memo.find(&key) {
        memo.hits += 1;
        return result;
    }
    let found = classify(corners[..count].iter().copied(), &setup, offsets, centre, Some(&mut sampling));
    let result = found.then_some(sampling);
    memo.store(key, result);
    result
}

/// Draws of at most this many corners are remembered (`GridMemo`): a quad.
pub const MEMO_CORNERS: usize = 6;
const MEMO_TRIANGLES: usize = MEMO_CORNERS / 3;
/// Key words: flags and count, size, centre, then x, y, w, u, v per corner.
const KEY_WORDS: usize = 5 + 5 * MEMO_CORNERS;

/// Everything `classify` reads of a draw of at most `MEMO_CORNERS` corners,
/// as bits (so -0.0 and 0.0, or two NaNs, are different keys: a miss, never
/// a wrong hit).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct MemoKey([u32; KEY_WORDS]);

impl MemoKey {
    fn new(corners: &[FrameVertex], setup: &Setup, offsets: bool, uv_centre: bool) -> Self {
        let mut key = [0u32; KEY_WORDS];
        let centre = setup.centre.unwrap_or((0.0, 0.0));
        // Bit 31: a key (an empty slot has none).
        key[0] = 1 << 31
            | (setup.nearest as u32) << 13
            | (setup.stretched as u32) << 12
            | (uv_centre as u32) << 11
            | (setup.centre.is_some() as u32) << 10
            | (offsets as u32) << 9
            | (setup.sprites as u32) << 8
            | corners.len() as u32;
        key[1] = setup.size.0.to_bits();
        key[2] = setup.size.1.to_bits();
        key[3] = centre.0.to_bits();
        key[4] = centre.1.to_bits();
        for (slot, corner) in key[5..].chunks_exact_mut(5).zip(corners) {
            slot.copy_from_slice(&[corner.x.to_bits(), corner.y.to_bits(), corner.w.to_bits(), corner.u.to_bits(), corner.v.to_bits()]);
        }
        MemoKey(key)
    }

    fn hash(&self) -> u32 {
        self.0.iter().fold(0x811C_9DC5u32, |hash, &word| (hash ^ word).wrapping_mul(0x0100_0193).rotate_left(5))
    }
}

/// A remembered result: on the grid or not, and the triangles' offsets.
#[derive(Clone, Copy)]
struct MemoEntry {
    key: MemoKey,
    grid: bool,
    centre: bool,
    upright: bool,
    turns: bool,
    triangles: u8,
    offsets: [[i8; 2]; MEMO_TRIANGLES],
}

const EMPTY_ENTRY: MemoEntry = MemoEntry { key: MemoKey([0; KEY_WORDS]), grid: false, centre: false, upright: false, turns: false, triangles: 0, offsets: [[0; 2]; MEMO_TRIANGLES] };

/// The display thread's remembered grid results (`grid_sampling_memo`):
/// sets of two entries by the key's hash, the newer first. ~9.5 KiB.
pub struct GridMemo {
    entries: [[MemoEntry; 2]; GridMemo::SETS],
    /// Draws answered from the memo (counted for the stats; wraps).
    pub hits: u32,
    /// ... and by their first triangle (`off_at_first_triangle`).
    pub turned_down: u32,
}

impl GridMemo {
    const SETS: usize = 32;

    pub const fn new() -> Self {
        GridMemo { entries: [[EMPTY_ENTRY; 2]; Self::SETS], hits: 0, turned_down: 0 }
    }

    fn find(&mut self, key: &MemoKey) -> Option<Option<GridSampling>> {
        let set = &self.entries[key.hash() as usize % Self::SETS];
        let entry = set.iter().find(|entry| entry.key == *key)?;
        let mut sampling = GridSampling { triangles: entry.triangles as usize, offsets: [[0; 2]; MAX_TRIANGLES], centre: entry.centre, upright: entry.upright, turns: entry.turns };
        sampling.offsets[..MEMO_TRIANGLES].copy_from_slice(&entry.offsets);
        Some(entry.grid.then_some(sampling))
    }

    fn store(&mut self, key: MemoKey, result: Option<GridSampling>) {
        let set = &mut self.entries[key.hash() as usize % Self::SETS];
        let mut entry = MemoEntry { key, ..EMPTY_ENTRY };
        if let Some(sampling) = result {
            entry.grid = true;
            entry.centre = sampling.centre;
            entry.upright = sampling.upright;
            entry.turns = sampling.turns;
            entry.triangles = sampling.triangles.min(MEMO_TRIANGLES) as u8;
            entry.offsets.copy_from_slice(&sampling.offsets[..MEMO_TRIANGLES]);
        }
        set[1] = set[0];
        set[0] = entry;
    }
}

impl Default for GridMemo {
    fn default() -> Self {
        Self::new()
    }
}

/// The grid test, filling `sampling` (offsets) if given.
fn walk(frame: &Frame, draw: &Draw, copied: Option<Copied>, sampling: Option<&mut GridSampling>) -> bool {
    let Some(setup) = setup(frame, draw) else {
        return false;
    };
    let offsets = sampling.is_some() && TEXEL_SNAP.load(Ordering::Relaxed);
    let centre = offsets && UV_CENTRE.load(Ordering::Relaxed);
    classify(frame.screen_corners_over(draw, copied), &setup, offsets, centre, sampling)
}

/// What the test takes from a draw besides its corners.
#[derive(Clone, Copy)]
struct Setup {
    /// The texture's size in texels.
    size: (f32, f32),
    /// Sprites (`RECTANGLES`, `RAW_SPRITES`): one plane per pair.
    sprites: bool,
    /// `viewport_centre`.
    centre: Option<(f32, f32)>,
    /// `STRETCHED`.
    stretched: bool,
    /// Nearest filter: only `TEXEL_TURNS` can apply.
    nearest: bool,
}

/// False if `draw` is known not to be on the grid without a vertex read:
/// `grid_sampling` and its siblings give None.
pub fn may_be_on_grid(frame: &Frame, draw: &Draw) -> bool {
    setup(frame, draw).is_some()
}

/// Whether raw `draw` can't be on the grid, by its matrices (`look`) alone:
/// where this is true `may_be_on_grid` is false (`affine`), and nothing else
/// of the draw has to be read for it. Nearly all draws of a 3D scene.
pub fn is_off_grid(draw: &Draw, look: facing::Look) -> bool {
    draw.flags & draw_flags::RAW_VERTICES != 0 && !look.constant_w && (draw.bones != 0 || !look.faces)
}

/// The draw's `Setup`, or None if it can't be on the grid (switch off, not
/// a textured draw without mip levels, perspective, no texture; nearest draws
/// with `TEXEL_TURNS` off).
fn setup(frame: &Frame, draw: &Draw) -> Option<Setup> {
    let nearest = draw.flags & draw_flags::LINEAR_FILTER == 0;
    if !TEXEL_GRID.load(Ordering::Relaxed)
        || draw.flags & draw_flags::TEXTURED == 0
        || draw.flags & draw_flags::MIPS != 0
        || nearest && !TEXEL_TURNS.load(Ordering::Relaxed)
    {
        return None;
    }
    // Perspective draws (most 3D draws) fail without a vertex decoded: the
    // test runs on the display thread for every textured draw drawn.
    if !affine(frame, draw) {
        return None;
    }
    let texture = frame.textures().get(draw.texture as usize)?;
    Some(Setup {
        size: (texture.width as f32, texture.height as f32),
        sprites: draw.flags & (draw_flags::RECTANGLES | draw_flags::RAW_SPRITES) != 0,
        centre: viewport_centre(frame, draw),
        stretched: STRETCHED.load(Ordering::Relaxed),
        nearest,
    })
}

/// The test proper over a draw's screen corners (`Frame::screen_corners`,
/// in its order), filling `sampling` (offsets, with `offsets`) if given.
/// With `uv_centre` (and `sampling`), a draw with a triangle off the grid
/// but every one `near_unit` passes too, every triangle at `CENTRE_OFFSET`.
/// A function of the corners' x, y, w, u and v, `setup`, `offsets` and
/// `uv_centre` alone: nothing else is read (`GridMemo` relies on it).
fn classify(mut corners: impl Iterator<Item = FrameVertex>, setup: &Setup, offsets: bool, uv_centre: bool, mut sampling: Option<&mut GridSampling>) -> bool {
    if setup.nearest {
        return sampling.is_some_and(|sampling| classify_nearest(&mut corners, setup, sampling));
    }
    let Setup { size, sprites, centre, .. } = *setup;
    let offsets = offsets && sampling.is_some();
    let uv_centre = uv_centre && offsets;
    // A triangle off the grid but near one texel per pixel.
    let mut off_grid = false;
    let mut varies = false;
    let mut seen = 0;
    let mut any = false;
    // Sprites: the first triangle of the pair (corners A, (B x, A y),
    // (A x, B y)) and its offset, which the second takes on.
    let mut sprite_first: Option<(FrameVertex, FrameVertex, FrameVertex, Option<TexelMap>)> = None;
    // More than `MAX_CORNERS`: only at the centre (no offsets kept), or the
    // nearest texel where every sprite shows whole texels on whole pixels.
    let mut big = false;
    let find_whole = sprites && offsets && centre.is_none() && WHOLE_SPRITES.load(Ordering::Relaxed);
    let mut all_whole = find_whole;
    let mut upright = true;
    while let (Some(a), Some(b), Some(c)) = (corners.next(), corners.next(), corners.next()) {
        seen += 3;
        if seen > MAX_CORNERS {
            if !uv_centre || seen > MAX_CENTRE_CORNERS {
                return false;
            }
            big = true;
        }
        if all_whole && sprite_first.is_none() {
            if whole_sprite([&a, &b, &c], size) {
                // Its second triangle is the rest of it: the same texels.
                let rest = (corners.next(), corners.next(), corners.next());
                let triangles = if let (Some(_), Some(_), Some(_)) = rest { 2 } else { 1 };
                seen += 3 * (triangles - 1);
                any = true;
                // (Offsets [0, 0]: as `sampling` starts.)
                if let Some(sampling) = sampling.as_deref_mut() {
                    sampling.triangles += triangles;
                }
                continue;
            }
            all_whole = false;
        }
        let mut offset = [0i8; 2];
        let map = texel_map([&a, &b, &c], size);
        match map {
            Some(Some(_)) => any = true,
            Some(None) if uv_centre && (near_unit([&a, &b, &c], size) || setup.stretched && unit_one_way(&[a, b, c], size)) => {
                off_grid = true;
                any = true;
            }
            Some(None) => return false,
            None => {} // no area: draws nothing
        }
        upright = upright && (!uv_centre || map.is_none() || is_upright(&[a, b, c]));
        if offsets && !varies && !off_grid && !big {
            if sprites {
                // One plane for the whole sprite (`sprite_offset`): found at
                // its second triangle, whose second corner is B.
                match sprite_first.take() {
                    None => sprite_first = Some((a, b, c, map.flatten())),
                    Some((first_a, first_b, first_c, first_map)) => {
                        let sprite_map = first_map.or(map.flatten());
                        if let Some(sprite_map) = sprite_map {
                            match sprite_offset([&first_a, &first_b, &first_c, &b], size, &sprite_map, centre) {
                                Some(found) => offset = found,
                                None => varies = true,
                            }
                        }
                        if let Some(sampling) = sampling.as_deref_mut() {
                            if let Some(previous) = sampling.triangles.checked_sub(1) {
                                sampling.offsets[previous] = offset;
                            }
                        }
                    }
                }
            } else if let Some(Some(map)) = map {
                match ge_offset([&a, &b, &c], &[&a, &b, &c], size, &map, centre) {
                    Some(found) => offset = found,
                    None => varies = true,
                }
            }
        }
        if let Some(sampling) = sampling.as_deref_mut() {
            if sampling.triangles < MAX_TRIANGLES {
                sampling.offsets[sampling.triangles] = offset;
            }
            sampling.triangles += 1;
        }
    }
    if off_grid || big && !all_whole {
        // Every triangle at the PSP pixel's centre (on-grid ones of the
        // draw too: their centre is the texel's within 1/16, the GE's own
        // offset of them left out).
        if let Some(sampling) = sampling {
            sampling.offsets = [[0; 2]; MAX_TRIANGLES];
            sampling.centre = true;
            sampling.upright = upright;
        }
    } else if varies {
        // A triangle whose offset changes inside it: the nearest texel in
        // all, as before (neither way is the GE's there).
        if let Some(sampling) = sampling {
            sampling.offsets = [[0; 2]; MAX_TRIANGLES];
        }
    }
    any
}

/// `classify` for a nearest draw: whether `turn` moves any of its quads.
/// (Not inlined: `classify` is compiled once per corner iterator.)
#[inline(never)]
fn classify_nearest(corners: &mut dyn Iterator<Item = FrameVertex>, setup: &Setup, sampling: &mut GridSampling) -> bool {
    let size = if setup.sprites { 6 } else { 3 };
    let mut part = [FrameVertex::default(); 6];
    let mut seen = 0;
    while let Some(corner) = corners.next() {
        part[seen % size] = corner;
        seen += 1;
        if seen > MAX_CENTRE_CORNERS {
            return false;
        }
        if !sampling.turns && seen % size == 0 {
            sampling.turns = turn(&mut part[..size], setup.size, setup.centre);
        }
    }
    // (Whole triangles and sprites only: `placed_corners`' parts.)
    sampling.triangles = seen / 3;
    sampling.upright = true;
    sampling.turns && seen % size == 0
}

/// Puts an upright nearest triangle (3 corners) or sprite (6) whose PSP
/// pixels show one texel after the other, forward or mirrored, on both axes,
/// on those pixels' and texels' edges: at 2x each texel is a 2x2 block then,
/// the GE's picture. False: not such a part, or already there (the same
/// texels at 2x either way); its corners are as they were.
///
/// Parts with much fewer or more texels than pixels never do this, but on one
/// or two pixels any scale can: a texel more or less is the limit, so that
/// texture detail only 2x shows stays.
pub(crate) fn turn(part: &mut [FrameVertex], (width, height): (f32, f32), centre: Option<(f32, f32)>) -> bool {
    if !part.chunks_exact(3).all(is_upright) || part.iter().any(|c| (c.w - part[0].w).abs() > SCALE_TOLERANCE * part[0].w.abs()) {
        return false;
    }
    let (mut x, mut y) = ([0i32; 6], [0i32; 6]);
    for ((x, y), corner) in x.iter_mut().zip(&mut y).zip(part.iter()) {
        *x = subpixel(corner.x, centre.map(|centre| centre.0));
        *y = subpixel(corner.y, centre.map(|centre| centre.1));
    }
    let count = part.len();
    let (x, y) = (&x[..count], &y[..count]);
    let first = |p: &[i32]| (p.iter().fold(i32::MAX, |least, &p| least.min(p)).wrapping_add(7) >> 4 << 4) + 8;
    let (middle_x, middle_y) = (first(x), first(y));
    let from = plane_corners(part);
    let (px, py) = (from.map(|k| x[k]), from.map(|k| y[k]));
    // The texel of the GE's plane at a subpixel, for `turn_axis`' close calls.
    let (us, vs) = (from.map(|k| part[k].u), from.map(|k| part[k].v));
    let plane = |t: [f32; 3]| UvPlane::new(px, py, t.map(|t| ge_math::truncate24(t) as f64));
    let Some((turned_x, same_x)) = turn_axis(x, part, |c| c.u, width, &|at| plane(us).at(at, middle_y)) else { return false };
    let Some((turned_y, same_y)) = turn_axis(y, part, |c| c.v, height, &|at| plane(vs).at(middle_x, at)) else { return false };
    if same_x && same_y {
        return false;
    }
    for (corner, (at_x, at_y)) in part.iter_mut().zip(x.iter().zip(y)) {
        (corner.x, corner.u) = turned_x[is_high(x, *at_x) as usize];
        (corner.y, corner.v) = turned_y[is_high(y, *at_y) as usize];
    }
    true
}

/// The least and the largest of a part's subpixel positions on one axis.
fn ends(p: &[i32]) -> (i32, i32) {
    p.iter().fold((i32::MAX, i32::MIN), |(low, high), &p| (low.min(p), high.max(p)))
}

/// Whether `at` is the high one of an upright part's two edges.
fn is_high(p: &[i32], at: i32) -> bool {
    let (low, high) = ends(p);
    at - low > high - at
}

/// `turn` on one axis: `p` the part's subpixel positions, `t` its texture
/// coordinate across them (`texels` the texture's size), `at` the GE's own
/// coordinate at a subpixel. The low and high edges as (pixel, coordinate),
/// and whether they are the part's own already (within what changes no texel
/// at 2x). None: the pixels don't show one texel after the other.
fn turn_axis(p: &[i32], part: &[FrameVertex], t: fn(&FrameVertex) -> f32, texels: f32, at: &dyn Fn(i32) -> f32) -> Option<([(f32, f32); 2], bool)> {
    let (low, high) = ends(p);
    // The pixels whose centres the GE lights: [from, to).
    let (from, to) = (low.wrapping_add(7) >> 4, high.wrapping_add(7) >> 4);
    let count = to - from;
    if count <= 0 || count > 1024 {
        return None;
    }
    // One coordinate an edge, or the texture is turned.
    let edge = |is: bool| {
        let mut values = p.iter().zip(part).filter(|(&p_k, _)| is_high(p, p_k) == is).map(|(_, corner)| t(corner) * texels);
        let first = values.next()?;
        values.all(|value| (value - first).abs() <= 1.0 / 16.0).then_some(first)
    };
    let (t_low, t_high) = (edge(false)?, edge(true)?);
    let span = (t_high - t_low).abs();
    let pixels = count as f32;
    const SLACK: f32 = 1.0 / 16.0;
    if !(span >= pixels - 1.0 - SLACK && span <= pixels + (pixels - 1.0).min(1.0) + SLACK) {
        return None;
    }
    // The texel at a pixel's centre: exactly, or the GE's where its plane's
    // cut could decide.
    let step = (t_high - t_low) / (high - low) as f32;
    let texel = |pixel: i32| {
        let centre = (pixel << 4) + 8;
        let exact = t_low + step * (centre - low) as f32;
        let whole = ge_math::floor(exact + 0.5);
        if (exact - whole).abs() > 1.0 / 64.0 {
            ge_math::floor(exact)
        } else {
            ge_math::floor(at(centre) * texels)
        }
    };
    // (The distance from "one texel a pixel" is linear: the ends decide.)
    let forward = t_high >= t_low;
    let (first, last) = (texel(from), texel(to - 1));
    if last - first != if forward { pixels - 1.0 } else { 1.0 - pixels } {
        return None;
    }
    let edges = if forward { [first, first + pixels] } else { [first + 1.0, first + 1.0 - pixels] };
    let same = (low - (from << 4)).abs() <= 1 && (high - (to << 4)).abs() <= 1 && (t_low - edges[0]).abs() <= 0.125 && (t_high - edges[1]).abs() <= 0.125;
    Some(([(from as f32, edges[0] / texels), (to as f32, edges[1] / texels)], same))
}

/// Whether a through-mode sprite (its first triangle: A, (B x, A y), (A x,
/// B y)) shows whole texels on whole PSP pixels, unmirrored, where the GE's
/// planes are exact: `sprite_offset` is [0, 0] and every pixel samples its
/// texel's centre. Final Fantasy's battle start copies the last frame to the
/// screen with 510 of them.
///
/// Why exact: w is 1, and the sides are powers of two, so the GE's setup
/// reciprocal of the area is; u and v are multiples of 1 / 512 up to 1, whole
/// in the planes' 15 bits, and so are their gradients (1 / size a pixel) in
/// the 14 more bits a subpixel step has. Nothing is cut anywhere.
/// (Not inlined: `classify` is compiled once per corner iterator.)
#[inline(never)]
fn whole_sprite([a, b, c]: [&FrameVertex; 3], (width, height): (f32, f32)) -> bool {
    // (A side's whole number, 1 .. 512 and a power of two; 0: not one.)
    let power = |side: f32| {
        let whole = side as i32;
        if whole as f32 == side && (1..=512).contains(&whole) && whole & (whole - 1) == 0 { whole } else { 0 }
    };
    // (Positions and texels: whole and not negative.)
    let whole = |value: f32| value >= 0.0 && value <= 1024.0 && value as i32 as f32 == value;
    let axis = |from: f32, to: f32, t_from: f32, t_to: f32, size: f32| {
        let (texel_from, texel_to) = (t_from * size, t_to * size);
        power(size) != 0 && power(to - from) != 0 && whole(from) && whole(texel_from) && texel_to <= size && texel_to - texel_from == to - from
    };
    a.w == 1.0
        && b.w == 1.0
        && c.w == 1.0
        && b.y == a.y
        && c.x == a.x
        && b.v == a.v
        && c.u == a.u
        && axis(a.x, b.x, a.u, b.u, width)
        && axis(a.y, c.y, a.v, c.v, height)
}

/// Whether a triangle maps about one texel per PSP pixel: w the same at
/// its corners, texels per pixel within `NEAR_UNIT_TOLERANCE` of +-1 per
/// axis, the cross terms within it of 0 (no rotation). Triangles without
/// area: false.
pub fn near_unit(corners: [&FrameVertex; 3], (width, height): (f32, f32)) -> bool {
    let [a, b, c] = corners;
    let w = a.w;
    if (b.w - w).abs() > SCALE_TOLERANCE * w.abs() || (c.w - w).abs() > SCALE_TOLERANCE * w.abs() {
        return false;
    }
    let (e1, e2) = ((b.x - a.x, b.y - a.y), (c.x - a.x, c.y - a.y));
    let det = e1.0 * e2.1 - e1.1 * e2.0;
    if det.abs() < 0.25 {
        return false;
    }
    let (t1, t2) = (((b.u - a.u) * width, (b.v - a.v) * height), ((c.u - a.u) * width, (c.v - a.v) * height));
    let m00 = (t1.0 * e2.1 - t2.0 * e1.1) / det;
    let m01 = (t2.0 * e1.0 - t1.0 * e2.0) / det;
    let m10 = (t1.1 * e2.1 - t2.1 * e1.1) / det;
    let m11 = (t2.1 * e1.0 - t1.1 * e2.0) / det;
    let unit = |m: f32| (m.abs() - 1.0).abs() <= NEAR_UNIT_TOLERANCE;
    unit(m00) && unit(m11) && m01.abs() <= NEAR_UNIT_TOLERANCE && m10.abs() <= NEAR_UNIT_TOLERANCE
}

/// Half of an upright rectangle near one texel per pixel (`near_unit`) along
/// one axis and stretched along the other, as the middle tile of a frame or
/// banner is (Need for Speed's music banner: 64 rows of 2 texels): it shows
/// its neighbours' rows or columns, so it is sampled as they are and ends on
/// whole PSP pixels like them (`placed_corners`). With the 2x filter its
/// border lines stepped beside theirs, and the scene showed through a 2x pixel
/// column at the joints (2026-12-12); window frames of Final Fantasy's menu
/// and Kenka Bancho's lists too.
fn unit_one_way(corners: &[FrameVertex; 3], (width, height): (f32, f32)) -> bool {
    if !is_upright(corners) {
        return false;
    }
    // Upright: u changes along x only and v along y only, or it is rotated.
    let across = |t: fn(&FrameVertex) -> f32, p: fn(&FrameVertex) -> f32, texels: f32| {
        let [a, b, c] = corners;
        let (from, to) = if (p(a) - p(b)).abs() > 1.0 / 32.0 { (a, b) } else { (a, c) };
        (t(to) - t(from)) * texels / (p(to) - p(from))
    };
    let flat = |t: fn(&FrameVertex) -> f32, p: fn(&FrameVertex) -> f32, texels: f32| {
        let [a, b, c] = corners;
        [(a, b), (b, c), (c, a)].iter().all(|(from, to)| (p(from) - p(to)).abs() > 1.0 / 32.0 || ((t(from) - t(to)) * texels).abs() <= 1.0 / 16.0)
    };
    if corners.iter().any(|corner| (corner.w - corners[0].w).abs() > SCALE_TOLERANCE * corners[0].w.abs())
        || !flat(|c| c.u, |c| c.x, width)
        || !flat(|c| c.v, |c| c.y, height)
    {
        return false;
    }
    let (x, y) = (across(|c| c.u, |c| c.x, width).abs(), across(|c| c.v, |c| c.y, height).abs());
    let unit = |scale: f32| (scale - 1.0).abs() <= NEAR_UNIT_TOLERANCE;
    unit(x) && y <= STRETCHED_SCALE || unit(y) && x <= STRETCHED_SCALE
}

/// The corners of a draw sampled at the PSP pixel's centre (`GridSampling::
/// is_centre`) put where the GE draws them, into `out` (three a triangle, in
/// `Frame::screen_corners`' order; only written): the upright edges on the
/// edges of the PSP pixels the triangle covers, the texture coordinates on
/// the GE's planes. False: `PIXEL_EDGES` off, another draw, one with a triangle
/// that isn't half of an upright rectangle, or not as many corners as `out`
/// holds.
///
/// The GE lights a pixel whose centre lies in the triangle (left and top
/// edges included), whole. At 2x an edge between a pixel's quarter and its
/// centre lights half the pixel, and the sample at the PSP pixel's centre
/// lies outside the triangle then, on texels the draw doesn't show: dark
/// lines at the joins of Need for Speed's tiled menu frame, the next glyph's
/// texels at the edges of its text (2026-12-11).
///
/// The GE walks u and v on fixed-point planes from corners on 1/16 pixels
/// (`UvPlane`): up to a sixteenth of a texel from the exact coordinate, which
/// its filter shows. The corners take the plane's values, so the sample at
/// the PSP pixel's centre, cut to 1/16 texel, is the GE's.
///
/// `kept`: the draw's corners from its grid test (`grid_sampling_keeping`),
/// the same without them. `copied`: as for `grid_sampling_over`.
#[inline(never)]
pub fn placed_corners(frame: &Frame, draw: &Draw, grid: &GridSampling, copied: Option<Copied>, kept: Option<&KeptCorners>, out: &mut [FrameVertex]) -> bool {
    if !grid.upright || !grid.turns && !(grid.centre && PIXEL_EDGES.load(Ordering::Relaxed)) {
        return false;
    }
    let Some(texture) = frame.textures().get(draw.texture as usize) else { return false };
    // The texture's size; nearest quads are put on the grid (`turn`).
    let size = (texture.width as f32, texture.height as f32);
    let turns = grid.turns;
    if turns {
        if let Some(sprites) = Sprites::of(frame, draw, size) {
            return sprites.place(out);
        }
    }
    let sprites = draw.flags & (draw_flags::RECTANGLES | draw_flags::RAW_SPRITES) != 0;
    let centre = viewport_centre(frame, draw);
    // (Turned ones keep theirs: `Sprites::place` above gives the same corners.)
    let way = PlaceWay { sprites, turns, faded: !turns && FADED_TRIANGLES.load(Ordering::Relaxed) && crate::zero_alpha::rejects_zero(draw) };
    match kept.and_then(|kept| kept.all(out.len())) {
        Some(kept) => place_all(&mut kept.iter().copied(), way, centre, size, out),
        None => place_draw(frame, draw, copied, way, centre, size, out),
    }
}

/// How `place_all` takes a draw's corners.
#[derive(Clone, Copy)]
struct PlaceWay {
    /// Six corners a sprite, not three a triangle.
    sprites: bool,
    /// `turn`, not `place`.
    turns: bool,
    /// Triangles of three corners of alpha 0 get no area (`FADED_TRIANGLES`).
    faded: bool,
}

/// `place_all` for the corners of `draw`. (Not inlined: they are read by an
/// iterator of 2.5 KiB, no part of the caller's stack.)
#[inline(never)]
fn place_draw(frame: &Frame, draw: &Draw, copied: Option<Copied>, way: PlaceWay, centre: Option<(f32, f32)>, size: (f32, f32), out: &mut [FrameVertex]) -> bool {
    place_all(&mut frame.screen_corners_over(draw, copied), way, centre, size, out)
}

/// `placed_corners` for the draw's `corners`; false if they aren't as many
/// as `out` holds.
fn place_all(corners: &mut dyn Iterator<Item = FrameVertex>, way: PlaceWay, centre: Option<(f32, f32)>, size: (f32, f32), out: &mut [FrameVertex]) -> bool {
    let PlaceWay { sprites, turns, faded } = way;
    // A triangle at a time, a sprite's two together. (`out` is GPU memory,
    // slow to read: worked on here, then written.)
    for slots in out.chunks_mut(if sprites { 6 } else { 3 }) {
        let mut part = [FrameVertex::default(); 6];
        let part = &mut part[..slots.len()];
        for slot in part.iter_mut() {
            match corners.next() {
                Some(corner) => *slot = corner,
                None => return false,
            }
        }
        if faded && part.iter().all(|corner| corner.color >> 24 == 0) {
            let first = part[0];
            part.iter_mut().for_each(|corner| (corner.x, corner.y) = (first.x, first.y));
        } else if turns {
            turn(part, size, centre);
        } else {
            place(part, sprites, centre, size);
        }
        slots.copy_from_slice(part);
    }
    corners.next().is_none()
}

/// `placed_corners` for one triangle (3 corners) or sprite (6).
fn place(part: &mut [FrameVertex], sprites: bool, centre: Option<(f32, f32)>, size: (f32, f32)) {
    if part.len() % 3 != 0 || !part.chunks_exact(3).all(is_upright) {
        return; // no area (`classify` saw to the others)
    }
    let placing = Placing::new(part, sprites, centre, size);
    for (corner, edge) in part.iter_mut().zip(placing.edges) {
        *corner = placing.corner(corner, edge);
    }
}

/// An upright triangle or sprite as the GE draws it.
struct Placing {
    /// Per corner the first pixel whose centre is at or past its edges.
    edges: [(i32, i32); 6],
    /// The planes of u and v, and what `UvPlane::exact` takes for each.
    planes: [UvPlane; 2],
    beside: [i64; 2],
}

impl Placing {
    /// (Not inlined: for `place` and `line_tiles`.)
    #[inline(never)]
    fn new(part: &[FrameVertex], sprites: bool, centre: Option<(f32, f32)>, size: (f32, f32)) -> Self {
        let (mut x, mut y) = ([0i32; 6], [0i32; 6]);
        for ((x, y), corner) in x.iter_mut().zip(&mut y).zip(part.iter()) {
            *x = subpixel(corner.x, centre.map(|centre| centre.0));
            *y = subpixel(corner.y, centre.map(|centre| centre.1));
        }
        let from = if sprites { plane_corners(part) } else { [0, 1, 2] };
        let (px, py) = (from.map(|k| x[k]), from.map(|k| y[k]));
        let plane = |t: [f32; 3]| UvPlane::new(px, py, t.map(|t| ge_math::truncate24(t) as f64));
        let planes = [plane(from.map(|k| part[k].u)), plane(from.map(|k| part[k].v))];
        let edge = |p: i32| p.wrapping_add(7) >> 4;
        let (wide, high) = (ends(&x[..part.len()]), ends(&y[..part.len()]));
        let first = (edge(wide.0), edge(high.0));
        let pixels = (edge(wide.1).wrapping_sub(first.0), edge(high.1).wrapping_sub(first.1));
        let beside = [planes[0].beside(first, pixels, size.0), planes[1].beside(first, pixels, size.1)];
        Placing { edges: [0, 1, 2, 3, 4, 5].map(|k| (edge(x[k]), edge(y[k]))), planes, beside }
    }

    /// `like` at a pixel's edges, its texture coordinates on the planes.
    /// (Not inlined: 64-bit steps, four places.)
    #[inline(never)]
    fn corner(&self, like: &FrameVertex, (x, y): (i32, i32)) -> FrameVertex {
        let [u, v] = [0, 1].map(|axis| self.planes[axis].exact(x << 4, y << 4, self.beside[axis]));
        FrameVertex { x: x as f32, y: y as f32, u, v, ..*like }
    }
}

/// The corners a triangle's (3) or sprite's (6) UV planes come from on the GE.
fn plane_corners(part: &[FrameVertex]) -> [usize; 3] {
    if part.len() == 6 {
        // (As `sprite_offset`; a rotated sprite keeps its first triangle's.)
        let (a, b) = (part[0], part[4]);
        let at = |x: f32, y: f32| part.iter().position(|c| c.x == x && c.y == y);
        let (left, right, top, bottom) = (a.x.min(b.x), a.x.max(b.x), a.y.min(b.y), a.y.max(b.y));
        if let (Some(top_left), Some(top_right), Some(bottom_left)) = (at(left, top), at(right, top), at(left, bottom)) {
            return [top_left, top_right, bottom_left];
        }
    }
    [0, 1, 2]
}

/// Whether a triangle is half of an upright rectangle.
fn is_upright(corners: &[FrameVertex]) -> bool {
    let [a, b, c] = corners else { return false };
    half_rectangle([a.x, b.x, c.x]) && half_rectangle([a.y, b.y, c.y])
}

/// Two of the three values are the same (within a 1/32 pixel, half the GE's
/// step) and the third isn't: one axis of half an upright rectangle.
fn half_rectangle([a, b, c]: [f32; 3]) -> bool {
    let same = |p: f32, q: f32| (p - q).abs() < 1.0 / 32.0;
    same(a, b) as u8 + same(b, c) as u8 + same(a, c) as u8 == 1
}

/// The uTexSize of the short TEXEL_SNAP programs (nativeres_textured_read_f.cg
/// SNAP_SHORT) for a texture of `size` texels: `centre`, sampled at the PSP
/// pixel's centre: 16 x the size and 1 / that; else, a triangle `offset` 16ths
/// of a texel from the texel's centre (`GridSampling::offset`): half a texel
/// toward the neighbour mixed in, and the fractions of the mix.
pub fn short_snap_size(size: [f32; 2], offset: [i8; 2], centre: bool) -> [f32; 4] {
    if centre {
        let sixteenths = [16.0 * size[0], 16.0 * size[1]];
        return [sixteenths[0], sixteenths[1], 1.0 / sixteenths[0], 1.0 / sixteenths[1]];
    }
    let half = |axis: usize| if offset[axis] < 0 { -0.5 / size[axis] } else { 0.5 / size[axis] };
    [half(0), half(1), (offset[0] & 15) as f32 / 16.0, (offset[1] & 15) as f32 / 16.0]
}

/// The viewport centre (screen offset taken off) of a draw the GE
/// transforms (raw, GPU- or CPU-transformed), None in through mode.
pub fn viewport_centre(frame: &Frame, draw: &Draw) -> Option<(f32, f32)> {
    if draw.flags & draw_flags::RAW_VERTICES != 0 {
        return frame.raw_transform_of(draw).map(|(_, camera)| (camera.viewport[0], camera.viewport[1]));
    }
    frame.transform_of(draw).map(|transform| (transform.viewport[0], transform.viewport[1])).or_else(|| draw.screen_centre())
}

/// A screen coordinate in subpixels as the GE has it (`ge_math::
/// screen_subpixel`: toward the viewport's centre for transformed vertices,
/// Kenka Bancho's button hints at y 11.98 are at 12, its stamp at y 215.98
/// at 215.94, measured against Sony's picture; through mode floors).
fn subpixel(value: f32, centre: Option<f32>) -> i32 {
    ge_math::screen_subpixel(value, centre)
}

/// Whether the draw's w is the same for every vertex: through mode, or a
/// projection (raw draws) or whole transform (GPU-transformed ones) whose w
/// doesn't depend on x, y, z, in either matrix layout (orthographic: HUDs).
/// Or the same in each of a raw draw's layers (`RAW_LAYERS`).
fn affine(frame: &Frame, draw: &Draw) -> bool {
    // Upright layers facing the screen: a w each, in perspective too.
    let layers = |draw: &Draw, transform: &RawTransform, camera: &RawCamera| {
        RAW_LAYERS.load(Ordering::Relaxed)
            && draw.bones == 0
            && facing::faces_screen(transform, camera)
            && !facing::turned(transform, camera)
            && frame.stored_indices(draw).is_some_and(|stored| stored.len() <= MAX_CORNERS)
    };
    if draw.flags & draw_flags::RAW_VERTICES != 0 {
        return frame.raw_transform_of(draw).is_some_and(|(transform, camera)| facing::constant_w(&camera.projection) || layers(draw, transform, camera));
    }
    frame.transform_of(draw).is_none_or(|transform| facing::constant_w(&transform.rows))
}

/// One triangle: `Some(true)` if it lies on the texel grid, `None` if it
/// has (almost) no area.
pub fn on_texel_grid(corners: [&FrameVertex; 3], size: (f32, f32)) -> Option<bool> {
    texel_map(corners, size).map(|map| map.is_some())
}

/// How a triangle on the grid maps the screen to texels: texel u =
/// `sign[0]` x u + `offset[0]` for screen x (v likewise for y).
#[derive(Clone, Copy, Debug)]
pub struct TexelMap {
    sign: [f32; 2],
    offset: [f32; 2],
}

/// The triangle's map if it lies on the texel grid (`Some(None)`: not on
/// it), `None` if it has (almost) no area.
fn texel_map(corners: [&FrameVertex; 3], (width, height): (f32, f32)) -> Option<Option<TexelMap>> {
    let [a, b, c] = corners;
    let w = a.w;
    if (b.w - w).abs() > SCALE_TOLERANCE * w.abs() || (c.w - w).abs() > SCALE_TOLERANCE * w.abs() {
        return Some(None);
    }
    let (e1, e2) = ((b.x - a.x, b.y - a.y), (c.x - a.x, c.y - a.y));
    let det = e1.0 * e2.1 - e1.1 * e2.0;
    if det.abs() < 0.25 {
        return None;
    }
    let texel = |v: &FrameVertex| (v.u * width, v.v * height);
    let (ta, tb, tc) = (texel(a), texel(b), texel(c));
    let (t1, t2) = ((tb.0 - ta.0, tb.1 - ta.1), (tc.0 - ta.0, tc.1 - ta.1));
    // texels = M x pixels: M = [t1 t2] x inverse([e1 e2]).
    let m00 = (t1.0 * e2.1 - t2.0 * e1.1) / det;
    let m01 = (t2.0 * e1.0 - t1.0 * e2.0) / det;
    let m10 = (t1.1 * e2.1 - t2.1 * e1.1) / det;
    let m11 = (t2.1 * e1.0 - t1.1 * e2.0) / det;
    let unit = |m: f32| (m.abs() - 1.0).abs() <= SCALE_TOLERANCE;
    if !unit(m00) || !unit(m11) || m01.abs() > SCALE_TOLERANCE || m10.abs() > SCALE_TOLERANCE {
        return Some(None);
    }
    // Pixel centre x + 0.5 lands on texel m00 (x + 0.5) + offset: a texel
    // centre (k + 0.5) when the offset (with m00 = +-1) is a whole number.
    let centred = |offset: f32| (offset - ge_math::floor(offset + 0.5)).abs() <= CENTRE_TOLERANCE;
    let sign = [m00.signum(), m11.signum()];
    let offset = [ta.0 - sign[0] * a.x, ta.1 - sign[1] * a.y];
    Some((centred(offset[0]) && centred(offset[1])).then_some(TexelMap { sign, offset }))
}

/// A texture coordinate's plane as the GE sets it up (ppsspp-ref
/// Rasterizer.cpp `ComputePlane` through `FixedPlane`): the three values as
/// 15-bit integers at the largest one's exponent, gradients n / det x 2^14
/// per subpixel from the setup reciprocal, floored, anchored at the
/// leftmost vertex (the rightmost when the long edge is the right side).
struct UvPlane {
    base: i64,
    kx: i64,
    ky: i64,
    /// 2^-shift: takes a plane value back to the coordinate.
    scale: f64,
}

impl UvPlane {
    fn new(x: [i32; 3], y: [i32; 3], values: [f64; 3]) -> Self {
        // SharedShift: 14 - the largest exponent of a value that isn't 0.
        let exponent = |v: f64| ((v.to_bits() >> 52) & 0x7FF) as i32 - 1023;
        let largest = values.iter().filter(|&&v| v != 0.0).map(|&v| exponent(v)).max();
        let shift = largest.map_or(0, |e| 14 - e);
        // (15 bits: whole in 32.)
        let to_unit = ge_math::pow2(shift);
        let z = values.map(|v| (v * to_unit) as i32);
        let scale = ge_math::pow2(-shift);
        // a x b - c x d of differences between two corners.
        let area = |a: i32, b: i32, c: i32, d: i32| a as i64 * b as i64 - c as i64 * d as i64;
        let from_first = |p: &[i32; 3]| (p[1].wrapping_sub(p[0]), p[2].wrapping_sub(p[0]));
        let ((x1, x2), (y1, y2), (z1, z2)) = (from_first(&x), from_first(&y), from_first(&z));
        let det = area(x1, y2, x2, y1);
        if det == 0 {
            return UvPlane { base: (z[0] as i64) << 14, kx: 0, ky: 0, scale };
        }
        let nx = area(z1, y2, z2, y1);
        let ny = area(z2, x1, z1, x2);
        let (q, e) = ge_math::setup_recip(det.unsigned_abs());
        let sign = if det < 0 { -1 } else { 1 };
        let kx = (sign * nx * q) >> (e + 2);
        let ky = (sign * ny * q) >> (e + 2);
        // The vertices top, middle, bottom (by y, then x).
        let above = |a: usize, b: usize| y[a] < y[b] || (y[a] == y[b] && x[a] < x[b]);
        let (mut top, mut mid, mut bot) = (0, 1, 2);
        if above(mid, top) {
            core::mem::swap(&mut mid, &mut top);
        }
        if above(bot, mid) {
            core::mem::swap(&mut bot, &mut mid);
        }
        if above(mid, top) {
            core::mem::swap(&mut mid, &mut top);
        }
        let cross = area(x[bot].wrapping_sub(x[top]), y[mid].wrapping_sub(y[top]), y[bot].wrapping_sub(y[top]), x[mid].wrapping_sub(x[top]));
        let flat = y[top] == y[mid] || y[mid] == y[bot];
        let right = cross > 0 && !flat;
        let mut anchor = 0;
        for i in 1..3 {
            let further = if right { x[i] > x[anchor] } else { x[i] < x[anchor] };
            if further || (x[i] == x[anchor] && y[i] < y[anchor]) {
                anchor = i;
            }
        }
        UvPlane { base: ((z[anchor] as i64) << 14) - kx * x[anchor] as i64 - ky * y[anchor] as i64, kx, ky, scale }
    }

    /// The plane's value at subpixel (x, y), in 2^-14 units.
    fn value(&self, x: i32, y: i32) -> i64 {
        self.base + self.kx * x as i64 + self.ky * y as i64
    }

    /// The plane's value at subpixel (x, y), not floored, for a vertex the
    /// GPU interpolates from: `beside` (2^-14 units) off, so that the GPU's
    /// float rounding doesn't take it across a whole unit.
    fn exact(&self, x: i32, y: i32, beside: i64) -> f32 {
        (to_f64(self.value(x, y) + beside) / 16384.0 * self.scale) as f32
    }

    /// `exact`'s `beside` for an upright part whose first pixel is `first`,
    /// `pixels` across and down, on a texture `texels` long: a 64th of a unit
    /// up, as many values are whole units, or down where that moves fewer of
    /// the part's samples to another sixteenth of a texel. A window frame's 8
    /// texels on 8 pixels beside a side of 400 all lie less than it below a
    /// sixteenth (the area's reciprocal is rounded down): up, they came out
    /// the texels themselves where the GE mixes in some of the one before
    /// (Final Fantasy's menu, Sony's picture; 2026-12-20).
    fn beside(&self, first: (i32, i32), pixels: (i32, i32), texels: f32) -> i64 {
        const BESIDE: i32 = 1 << 8;
        // A sixteenth of a texel in 2^-14 units (a unit at least), a power of
        // two: 32 bits hold a value's place in it.
        let sixteenth = ((1.0 / (self.scale as f32 * 16.0 * texels)) as i32).clamp(1, 1 << 16) << 14;
        // (Along the axis the plane changes on.)
        let (step, pixels) = if self.kx != 0 { (self.kx, pixels.0) } else { (self.ky, pixels.1) };
        let (mut value, step) = (self.value((first.0 << 4) + 8, (first.1 << 4) + 8) as i32, (step as i32) << 4);
        let mut down = 0;
        for _ in 0..pixels {
            let place = value & (sixteenth - 1);
            down += (place >= sixteenth - BESIDE) as i32 - (place < BESIDE) as i32;
            value = value.wrapping_add(step);
        }
        if down > 0 && BESIDE_DOWN.load(Ordering::Relaxed) { -BESIDE as i64 } else { BESIDE as i64 }
    }

    /// The plane's value at subpixel (x, y), floored, as a float24.
    fn at(&self, x: i32, y: i32) -> f32 {
        ge_math::truncate24((to_f64(self.value(x, y) >> 14) * self.scale) as f32)
    }
}

/// `value as f64`, its halves converted by the VFP (the compiler's own call
/// works on the bits). The high half is exact, so the sum rounds once, as the
/// call does.
fn to_f64(value: i64) -> f64 {
    (value >> 32) as i32 as f64 * 4294967296.0 + value as u32 as f64
}

/// The GE's sample offset of a sprite on the grid (`GridSampling`), from
/// our two triangles' corners A, (B x, A y), (A x, B y) and B. The GE
/// draws a sprite with one set of UV planes for all its pixels, built as a
/// triangle's from three corners: top left, top right, bottom left, each
/// with s and q from the vertex that gives its x and t from the one that
/// gives its y (ppsspp-ref Rasterizer.cpp `DrawRectangle`, probed: gpu/probe
/// exp57, exp122, exp129). Our corners carry x with u and y with v, so the
/// sprite's top left, top right and bottom left corners are the GE's three.
/// None (the nearest texel) for a rotated sprite (drawn bottom left to top
/// right or top right to bottom left: the GE swaps s and t there, which
/// neither the Vita nor the replay draws) and where `ge_offset` gives none.
pub fn sprite_offset(corners: [&FrameVertex; 4], size: (f32, f32), map: &TexelMap, centre: Option<(f32, f32)>) -> Option<[i8; 2]> {
    let [a, _, _, b] = corners;
    if (a.x < b.x) != (a.y < b.y) {
        return None;
    }
    let at = |x: f32, y: f32| corners.into_iter().find(|c| c.x == x && c.y == y);
    let (left, right) = (a.x.min(b.x), a.x.max(b.x));
    let (top, bottom) = (a.y.min(b.y), a.y.max(b.y));
    let (top_left, top_right, bottom_left) = (at(left, top)?, at(right, top)?, at(left, bottom)?);
    ge_offset([top_left, top_right, bottom_left], &corners, size, map, centre)
}

/// The GE's sample offset of a triangle on the grid (`GridSampling`) whose
/// UV planes come from `corners`, over the pixels inside `area` (the
/// triangle itself, or a sprite's four corners): the same at a pixel near
/// each of `area`'s corners and in its middle (the GE's error against the
/// exact coordinate is linear across the plane up to its truncations, so
/// these bound it), or None where they differ or w isn't a positive float24
/// the GE's reciprocal takes.
pub fn ge_offset(corners: [&FrameVertex; 3], area: &[&FrameVertex], (width, height): (f32, f32), map: &TexelMap, centre: Option<(f32, f32)>) -> Option<[i8; 2]> {
    // Screen positions in subpixels, as the GE has them (`subpixel`; then
    // TransformUnit ClipToScreen: floor(x x 16) of the GE's value).
    let x = corners.map(|c| subpixel(c.x, centre.map(|centre| centre.0)));
    let y = corners.map(|c| subpixel(c.y, centre.map(|centre| centre.1)));
    // q = 1 / w, s = u q, t = v q per vertex (ComputeUVPlanes).
    let mut q = [0.0f64; 3];
    let mut s = [0.0f64; 3];
    let mut t = [0.0f64; 3];
    for (i, corner) in corners.iter().enumerate() {
        let w24 = ge_math::truncate24(corner.w);
        if !(w24 > 0.0) || !w24.is_finite() || w24.to_bits() >> 23 >= 126 + 127 {
            return None;
        }
        let r = ge_math::recip(w24) as f64;
        q[i] = r;
        s[i] = ge_math::product_to_f24(ge_math::truncate24(corner.u) as f64 * r) as f64;
        t[i] = ge_math::product_to_f24(ge_math::truncate24(corner.v) as f64 * r) as f64;
    }
    let planes = [UvPlane::new(x, y, s), UvPlane::new(x, y, t)];
    let q_plane = UvPlane::new(x, y, q);
    let sizes = [width, height];
    // The offset at PSP pixel (px, py): the GE's 1/16-texel position there
    // (GetTextureCoordinatesGE, TexelFixed) against the texel ours takes.
    let offset_at = |px: i32, py: i32| -> Option<[i32; 2]> {
        let (cx, cy) = ((px << 4) + 8, (py << 4) + 8);
        let qv = q_plane.at(cx, cy);
        if !(qv > 0.0) || qv.to_bits() >> 23 >= 126 + 127 {
            return None;
        }
        let r = ge_math::recip(qv) as f64;
        let centre = [px as f32 + 0.5, py as f32 + 0.5];
        let mut out = [0i32; 2];
        for axis in 0..2 {
            let coordinate = ge_math::uv_product(planes[axis].at(cx, cy) as f64 * r);
            let fixed = (coordinate * sizes[axis] * 16.0) as i32 - 8;
            let ours = ge_math::floor(map.sign[axis] * centre[axis] + map.offset[axis]) as i32;
            out[axis] = fixed - 16 * ours;
        }
        Some(out)
    };
    // A pixel 1.5 pixels in from each corner of the area towards its
    // middle, and the middle.
    let count = area.len() as f32;
    let middle = (area.iter().map(|c| c.x).sum::<f32>() / count, area.iter().map(|c| c.y).sum::<f32>() / count);
    let pixel = |(px, py): (f32, f32)| (ge_math::floor(px) as i32, ge_math::floor(py) as i32);
    let inward = |c: &FrameVertex| {
        let (dx, dy) = (middle.0 - c.x, middle.1 - c.y);
        let length = libm_hypot(dx, dy);
        let step = if length > 1.5 { 1.5 / length } else { 1.0 };
        (c.x + dx * step, c.y + dy * step)
    };
    // The middle's offset holds for the triangle when the corners' are within
    // one step of it: a corner on a pixel centre (subpixel 16k + 8) samples
    // its own row and column exactly, the floored gradient takes the rest
    // a step lower (Kenka Bancho's NAME ENTRY logo at x, y 0.5: offset 0 in
    // row and column 0, -1 everywhere else, Sony's picture -1). The draw
    // takes the middle's: those rows are a sixteenth off, as they were.
    let first = offset_at(pixel(middle).0, pixel(middle).1)?;
    for &corner in area {
        let (px, py) = pixel(inward(corner));
        let found = offset_at(px, py)?;
        if (0..2).any(|axis| (found[axis] - first[axis]).abs() > 1) {
            return None;
        }
    }
    // Far offsets would mean the map is off (the test allows 1/16).
    if first.iter().any(|&o| !(-8..=8).contains(&o)) {
        return None;
    }
    Some([first[0] as i8, first[1] as i8])
}

/// sqrt(x^2 + y^2) without libm (no_std): a few Newton steps from a
/// bound, enough for a step length.
fn libm_hypot(x: f32, y: f32) -> f32 {
    let square = x * x + y * y;
    if square <= 0.0 {
        return 0.0;
    }
    let mut r = x.abs() + y.abs();
    for _ in 0..8 {
        r = 0.5 * (r + square / r);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `is_off_grid` says from the matrices is what `may_be_on_grid`
    /// finds: matrices of zeros, ones, small numbers and NaNs, skinned or not.
    #[test]
    fn a_draw_off_the_grid_by_its_matrices_is_off_it() {
        let mut frame = crate::frame::new_boxed_frame();
        frame.textures[0] = crate::frame::TextureDescriptor { width: 256, height: 256, ..Default::default() };
        (frame.texture_count, frame.raw_camera_count, frame.raw_transform_count, frame.raw_colors_count) = (1, 1, 1, 1);
        let draw = Draw {
            flags: draw_flags::TEXTURED | draw_flags::LINEAR_FILTER | draw_flags::RAW_VERTICES,
            index_count: 6,
            transform: 1,
            raw_colors: 1,
            ..Default::default()
        };
        let values = [0.0, 0.0, 0.0, 0.0, 0.0, -0.0, 1.0, -1.0, 0.6, f32::NAN];
        let mut seed = 0x9E37_79B9u32;
        let mut value = |most: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            values[(seed >> 5) as usize % most]
        };
        let (mut off, mut maybe) = (0, 0);
        for round in 0..100_000 {
            let most = if round % 4 == 0 { values.len() } else { 7 };
            let mut camera = RawCamera::default();
            camera.view.iter_mut().chain(&mut camera.projection).flatten().for_each(|number| *number = value(most));
            frame.raw_cameras[0] = camera;
            frame.raw_transforms[0] = RawTransform { world: core::array::from_fn(|_| core::array::from_fn(|_| value(most))), ..Default::default() };
            let look = facing::Look::of(&frame.raw_transforms[0], &frame.raw_cameras[0]);
            for bones in [0, 1] {
                let draw = Draw { bones, ..draw };
                if is_off_grid(&draw, look) {
                    assert!(!may_be_on_grid(&frame, &draw), "{look:?} bones {bones}");
                    off += 1;
                } else {
                    maybe += may_be_on_grid(&frame, &draw) as u32;
                }
            }
        }
        assert!(off > 10_000 && maybe > 10_000, "{off} {maybe}");
        // (Not a raw draw: its own transform decides.)
        assert!(!is_off_grid(&Draw { flags: draw_flags::TEXTURED, ..draw }, facing::Look::default()));
    }

    fn corner(x: f32, y: f32, u: f32, v: f32) -> FrameVertex {
        FrameVertex { x, y, z: 0.5, w: 1.0, u, v, color: 0xFFFF_FFFF, fog: 1.0 }
    }

    /// Phantasy Star Portable's character creator: its 2D is raw layers at
    /// z -5000 before a perspective projection that shifts them sideways by
    /// their depth. The same answer as for the corners the CPU makes of them,
    /// also from a copy of vertices the GPU reads in place from PSP RAM.
    #[test]
    fn raw_layers_in_perspective_are_asked_as_their_corners_are() {
        use crate::frame::{RawColors, TextureDescriptor};
        const Z: f32 = -5000.0;
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let camera = RawCamera {
            view: identity,
            projection: [[1.3684082, 0.0, -0.3999939, 0.0], [0.0, 2.414856, 0.0, 0.0], [0.0, 0.0, -0.0006671101, -20.013184], [0.0, 0.0, -1.0, 0.0]],
            viewport: [240.0, 136.0, 240.0, -136.0],
            depth: [0.5, -0.5, 0.0, 0.0],
            texture: [1.0, 1.0, 0.0, 0.0],
            ..RawCamera::default()
        };
        // Quads as (left, top, right, bottom) in pixels and in texels of 256.
        type Quad = ([f32; 4], [f32; 4]);
        let ask = |quads: &[Quad], world: [[f32; 4]; 3], step: f32| {
            let mut bytes = Vec::new();
            let mut indices = Vec::new();
            for (k, (at, texels)) in quads.iter().enumerate() {
                let z = Z + step * k as f32;
                for (x, y) in [(0, 1), (0, 3), (2, 1), (2, 3)] {
                    let model = [
                        ((at[x] - 240.0) / 240.0 * -z + 0.3999939 * z) / 1.3684082,
                        (at[y] - 136.0) / -136.0 * -z / 2.414856,
                        z,
                    ];
                    let values = [(texels[x] / 256.0).to_bits(), (texels[y] / 256.0).to_bits(), 0xFFFF_FFFF].into_iter().chain(model.map(f32::to_bits));
                    bytes.extend(values.flat_map(u32::to_le_bytes));
                }
                indices.extend([0, 1, 2, 2, 1, 3].map(|corner| 4 * k as u16 + corner));
            }
            let mut frame = crate::frame::new_boxed_frame();
            frame.textures[0] = TextureDescriptor { width: 256, height: 256, ..Default::default() };
            frame.raw_cameras[0] = camera;
            frame.raw_transforms[0] = RawTransform { world, ..Default::default() };
            frame.raw_colors[0] = RawColors::default();
            (frame.texture_count, frame.raw_camera_count, frame.raw_transform_count, frame.raw_colors_count) = (1, 1, 1, 1);
            (frame.raw_vertices, frame.raw_vertices_len) = (bytes.as_ptr(), bytes.len() as u32);
            frame.indices[..indices.len()].copy_from_slice(&indices);
            let raw = Draw {
                flags: draw_flags::TEXTURED | draw_flags::LINEAR_FILTER | draw_flags::RAW_VERTICES,
                vertex_format: 0x19F, // float texture coordinates and positions, 8888 colours
                index_count: indices.len() as u32,
                transform: 1,
                raw_colors: 1,
                ..Default::default()
            };
            let corners: Vec<FrameVertex> = frame.screen_corners(&raw).collect();
            // The CPU's: every corner a vertex, the viewport's centre noted.
            let first_index = indices.len() as u32;
            frame.vertices[..corners.len()].copy_from_slice(&corners);
            for k in 0..corners.len() {
                frame.indices[indices.len() + k] = k as u16;
            }
            let mut decoded = Draw {
                flags: draw_flags::TEXTURED | draw_flags::LINEAR_FILTER,
                vertex_count: corners.len() as u32,
                first_index,
                index_count: corners.len() as u32,
                ..Default::default()
            };
            decoded.set_screen_centre((240.0, 136.0));
            assert_eq!(viewport_centre(&frame, &decoded), viewport_centre(&frame, &raw));
            let (found, expected) = (grid_sampling(&frame, &raw), grid_sampling(&frame, &decoded));
            let place = |draw: &Draw, copied: Option<Copied>| {
                let grid = found.filter(|grid| grid.is_placed())?;
                let mut out = vec![FrameVertex::default(); 3 * grid.triangles];
                placed_corners(&frame, draw, &grid, copied, None, &mut out).then(|| out.iter().map(|c| [c.x, c.y, c.z, c.u, c.v].map(f32::to_bits)).collect::<Vec<_>>())
            };
            if expected == found {
                assert_eq!(place(&raw, None), place(&decoded, None));
            }
            // In place: nothing is known without the copy, the same with it.
            let in_place = Draw { flags: raw.flags | draw_flags::RAW_PSP_RAM, ..raw };
            assert_eq!(grid_sampling(&frame, &in_place), None);
            let mut room = VertexRoom::new();
            copy_in_place(&frame, &in_place, &mut room, &mut |offset, count, words| {
                for (word, bytes) in words.iter_mut().zip(bytes.get(offset..offset + count)?.chunks_exact(4)) {
                    *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                }
                Some(0)
            });
            assert_eq!(grid_sampling_over(&frame, &in_place, room.copied()), found);
            assert_eq!(place(&in_place, room.copied()), place(&raw, None));
            // Layers at several depths: each triangle, its corners placed or
            // not, lies at the depth of its number's run.
            let mut runs = [(0, 0); crate::plane_depth::MOST_RUNS];
            let count = crate::plane_depth::layers(&frame, &raw, &bytes, &indices, &mut runs);
            assert_eq!(count, if step == 0.0 || quads.len() < 2 { 0 } else { quads.len() });
            if let Some(grid) = found.filter(|_| count != 0) {
                let mut corners = corners.clone();
                assert_eq!(placed_corners(&frame, &raw, &grid, None, None, &mut corners), grid.is_placed());
                for (triangle, part) in corners.chunks(3).enumerate() {
                    assert!(part.iter().all(|corner| crate::plane_depth::floored(corner.z) == Some(runs[triangle / 2].1)), "{triangle}");
                }
            }
            (found, expected)
        };
        let button = ([385.0, 22.0, 475.0, 50.0], [0.0, 141.0, 90.0, 169.0]);
        let text = ([100.0, 242.0, 119.0, 254.0], [0.0, 0.0, 19.0, 12.0]);
        // A hair off one texel per pixel: at the PSP pixel's centre.
        let near = ([40.0, 100.0, 296.5, 148.0], [0.0, 80.0, 256.0, 128.0]);
        let scaled = ([240.0, 0.0, 480.0, 240.0], [0.0, 0.0, 256.0, 256.0]);
        for quads in [&[button][..], &[text], &[near], &[button, text], &[button, near, text], &[scaled], &[button, scaled]] {
            // At one depth, and each quad behind the one before.
            for step in [0.0, -250.0] {
                let (found, expected) = ask(quads, identity, step);
                assert_eq!(found, expected, "{quads:?}");
                assert_eq!(found.is_some(), !quads.contains(&scaled), "{quads:?}");
                assert_eq!(found.is_some_and(|grid| grid.is_centre()), quads.contains(&near) && !quads.contains(&scaled), "{quads:?}");
            }
        }
        // Not asked: turned about the screen's axis or away from the screen,
        // more than `MAX_CORNERS` corners.
        let turned = [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let away = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.01, 0.0, 1.0, 0.0]];
        assert_eq!(ask(&[button], turned, 0.0).0, None);
        assert_eq!(ask(&[button], away, 0.0).0, None);
        assert_eq!(ask(&[button; 16], identity, 0.0).0, ask(&[button; 16], identity, 0.0).1);
        assert_eq!(ask(&[button; 17], identity, 0.0).0, None);
    }

    #[test]
    fn a_sprite_one_texel_per_pixel_lies_on_the_grid() {
        // Kenka Bancho's fireball: x 133.98 (the GE's 1/16 grid) .. 165.98,
        // u 96 .. 128 texels of a 128-wide texture.
        let (a, b, c) = (corner(133.98163, 30.9816, 0.75, 0.0), corner(165.98114, 30.9816, 1.0, 0.0), corner(133.98163, 74.98093, 0.75, 0.6875));
        assert_eq!(on_texel_grid([&a, &b, &c], (128.0, 64.0)), Some(true));
        // Mirrored along u is still one texel per pixel.
        let b = corner(165.98114, 30.9816, 0.5, 0.0);
        assert_eq!(on_texel_grid([&a, &b, &c], (128.0, 64.0)), Some(true));
    }

    #[test]
    fn scaled_offset_or_perspective_triangles_keep_their_filter() {
        let a = corner(10.0, 10.0, 0.0, 0.0);
        // Two texels per pixel.
        assert_eq!(on_texel_grid([&a, &corner(42.0, 10.0, 0.5, 0.0), &corner(10.0, 42.0, 0.0, 1.0)], (32.0, 64.0)), Some(false));
        // Half a texel off the centres: the PSP mixes two texels there.
        let half = corner(10.5, 10.0, 0.0, 0.0);
        assert_eq!(on_texel_grid([&half, &corner(42.5, 10.0, 0.5, 0.0), &corner(10.5, 42.0, 0.0, 0.5)], (64.0, 64.0)), Some(false));
        // Different w: perspective.
        let mut far = corner(42.0, 10.0, 0.5, 0.0);
        far.w = 2.0;
        assert_eq!(on_texel_grid([&a, &far, &corner(10.0, 42.0, 0.0, 0.5)], (64.0, 64.0)), Some(false));
        // Rotated by 90 degrees.
        assert_eq!(on_texel_grid([&a, &corner(42.0, 10.0, 0.0, 0.5), &corner(10.0, 42.0, 0.5, 0.0)], (64.0, 64.0)), Some(false));
        // No area.
        assert_eq!(on_texel_grid([&a, &a, &corner(10.0, 42.0, 0.0, 0.5)], (64.0, 64.0)), None);
    }

    /// The GE's offset of triangle `corners` (on the grid), transformed
    /// with the viewport centre (240, 136) as Kenka Bancho's menus are.
    fn offset_of(corners: [&FrameVertex; 3], size: (f32, f32)) -> Option<[i8; 2]> {
        let map = texel_map(corners, size).flatten().expect("on the grid");
        ge_offset(corners, &corners, size, &map, Some((240.0, 136.0)))
    }

    #[test]
    fn the_ge_rounds_screen_positions_toward_the_viewport_centre() {
        // 1/16 steps toward the centre: up left of / above it, down right
        // of / below it; through mode floors.
        assert_eq!(subpixel(343.97842, Some(240.0)), 5503); // 343.9375
        assert_eq!(subpixel(215.97878, Some(136.0)), 3455); // 215.9375
        assert_eq!(subpixel(11.981895, Some(136.0)), 192); // 12
        assert_eq!(subpixel(198.98062, Some(240.0)), 3184); // 199
        assert_eq!(subpixel(11.981895, None), 191);
    }

    #[test]
    fn button_hints_above_the_centre_sample_a_sixteenth_texel_higher_in_their_first_triangle() {
        // Kenka Bancho's name entry, the "Confirm" hint (draw 10): 32x24
        // pixels at (259.98, 11.98), u 0.3125 .. 0.5625 of 128, v 0.125 ..
        // 0.21875 of 256. Sony's picture: the upper left triangle 15/16 of
        // the texel and 1/16 of the one above, the lower right the texel.
        let size = (128.0, 256.0);
        let tl = corner(259.9797, 11.981895, 0.3125, 0.125);
        let tr = corner(291.97922, 11.981895, 0.5625, 0.125);
        let bl = corner(259.9797, 35.98152, 0.3125, 0.21875);
        let br = corner(291.97922, 35.98152, 0.5625, 0.21875);
        assert_eq!(offset_of([&tl, &tr, &bl], size), Some([0, -1]));
        assert_eq!(offset_of([&bl, &tr, &br], size), Some([0, 0]));
    }

    #[test]
    fn the_ges_second_triangle_of_a_stamp_samples_a_sixteenth_texel_lower() {
        // Kenka Bancho's CONFIRM stamp (name entry, draw 7 of
        // tests/dumps/kb_ULUS10442/name-entry.bin): 96x48 pixels, u and v
        // 0 .. 0.75 of a 128x64 CLUT4 texture, a strip of two triangles.
        // Sony's picture: the upper left triangle the texel itself, the
        // lower right one 15/16 of it and 1/16 of the texel below.
        let size = (128.0, 64.0);
        let tl = corner(343.97842, 215.97878, 0.0, 0.0);
        let tr = corner(439.97693, 215.97878, 0.75, 0.0);
        let bl = corner(343.97842, 263.97806, 0.0, 0.75);
        let br = corner(439.97693, 263.97806, 0.75, 0.75);
        assert_eq!(offset_of([&tl, &tr, &bl], size), Some([0, 0]));
        assert_eq!(offset_of([&bl, &tr, &br], size), Some([0, 1]));
        // The corners' order doesn't matter (the plane is the triangle's).
        assert_eq!(offset_of([&br, &bl, &tr], size), Some([0, 1]));
    }

    #[test]
    fn the_hud_fireballs_left_of_and_above_the_centre_sample_a_sixteenth_texel_back() {
        // The yard HUD's fireball: u 96 .. 128 of
        // 128, v 0 .. 44 of 64 texels, at (133.98, 30.98): the GE has it at
        // (134, 31). Sony's frozen yard frame: 1/16 of the texel to the left
        // in both triangles (+0.08; the fireballs overlap, 9 px apart, so
        // the vertical part can't be told apart there).
        let size = (128.0, 64.0);
        let tl = corner(133.98163, 30.9816, 0.75, 0.0);
        let tr = corner(165.98114, 30.9816, 1.0, 0.0);
        let bl = corner(133.98163, 74.98093, 0.75, 0.6875);
        let br = corner(165.98114, 74.98093, 1.0, 0.6875);
        assert_eq!(offset_of([&tl, &tr, &bl], size), Some([-1, -1]));
        assert_eq!(offset_of([&bl, &tr, &br], size), Some([-1, 0]));
    }

    #[test]
    fn a_corner_on_a_pixel_centre_takes_the_offset_of_the_triangles_middle() {
        // Kenka Bancho's NAME ENTRY logo (name entry, draw 13): 143x55 pixels
        // at (0.48, 0.48), the GE's (0.5, 0.5), u 168.5 .. 311.5 and v 226.5
        // .. 281.5 of a 512x512 texture. Row and column 0 sample their
        // texels exactly, the rest 1/16 back (Sony: +0.06 from the left in
        // both triangles, from above in the upper left one).
        let size = (512.0, 512.0);
        let tl = corner(0.48365784, 0.48207092, 0.32910156, 0.4423828);
        let tr = corner(143.48148, 0.48207092, 0.60839844, 0.4423828);
        let bl = corner(0.48365784, 55.481224, 0.32910156, 0.5498047);
        let br = corner(143.48148, 55.481224, 0.60839844, 0.5498047);
        assert_eq!(offset_of([&tl, &tr, &bl], size), Some([-1, -1]));
        assert_eq!(offset_of([&bl, &tr, &br], size), Some([-1, 0]));
    }

    /// The GE's offset of a sprite from A to B (our corners A, (B x, A y),
    /// (A x, B y), B), transformed with the viewport centre (240, 136).
    fn sprite_offset_of(a: FrameVertex, b: FrameVertex, size: (f32, f32)) -> Option<[i8; 2]> {
        let ba = FrameVertex { x: b.x, u: b.u, ..a };
        let ab = FrameVertex { y: b.y, v: b.v, ..a };
        let map = texel_map([&a, &ba, &ab], size).flatten().expect("on the grid");
        sprite_offset([&a, &ba, &ab, &b], size, &map, Some((240.0, 136.0)))
    }

    #[test]
    fn a_sprite_samples_through_one_plane_from_its_top_left_top_right_and_bottom_left_corners() {
        // The CONFIRM stamp's rectangle as a sprite: the GE's one plane is
        // the upper left triangle's, so the whole sprite samples the texel
        // itself, where two triangles put the lower right one 1/16 lower
        // (ppsspp-ref Rasterizer.cpp DrawRectangle).
        let size = (128.0, 64.0);
        let tl = corner(343.97842, 215.97878, 0.0, 0.0);
        let br = corner(439.97693, 263.97806, 0.75, 0.75);
        assert_eq!(sprite_offset_of(tl, br, size), Some([0, 0]));
        // Drawn from B to A: the same corners, the same plane.
        assert_eq!(sprite_offset_of(br, tl, size), Some([0, 0]));
        // The "Confirm" hint as a sprite: the upper left triangle's -1/16 v
        // everywhere.
        let size = (128.0, 256.0);
        let (tl, br) = (corner(259.9797, 11.981895, 0.3125, 0.125), corner(291.97922, 35.98152, 0.5625, 0.21875));
        assert_eq!(sprite_offset_of(tl, br, size), Some([0, -1]));
        // Rotated (bottom left to top right): the GE swaps s and t, not
        // modelled.
        let (bl, tr) = (corner(259.9797, 35.98152, 0.3125, 0.21875), corner(291.97922, 11.981895, 0.5625, 0.125));
        assert_eq!(sprite_offset_of(bl, tr, size), None);
    }

    #[test]
    fn the_memo_answers_only_bit_equal_inputs() {
        // The "Confirm" hint's two triangles (offsets [0, -1], [0, 0]).
        let size = (128.0, 256.0);
        let tl = corner(259.9797, 11.981895, 0.3125, 0.125);
        let tr = corner(291.97922, 11.981895, 0.5625, 0.125);
        let bl = corner(259.9797, 35.98152, 0.3125, 0.21875);
        let br = corner(291.97922, 35.98152, 0.5625, 0.21875);
        let corners = [tl, tr, bl, bl, tr, br];
        let setup = Setup { size, sprites: false, centre: Some((240.0, 136.0)), stretched: true, nearest: false };
        let mut fresh = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
        assert!(classify(corners.iter().copied(), &setup, true, true, Some(&mut fresh)));
        assert_eq!(&fresh.offsets[..2], &[[0, -1], [0, 0]]);
        let mut memo = GridMemo::new();
        let key = MemoKey::new(&corners, &setup, true, true);
        assert_eq!(memo.find(&key), None);
        memo.store(key, Some(fresh));
        assert_eq!(memo.find(&key), Some(Some(fresh)));
        // One bit of one corner's v, the snap flag, the sprite flag or the
        // centre: other keys, not answered.
        let mut moved = corners;
        moved[5].v = f32::from_bits(moved[5].v.to_bits() + 1);
        assert_eq!(memo.find(&MemoKey::new(&moved, &setup, true, true)), None);
        assert_eq!(memo.find(&MemoKey::new(&corners, &setup, false, true)), None);
        assert_eq!(memo.find(&MemoKey::new(&corners, &Setup { sprites: true, ..setup }, true, true)), None);
        assert_eq!(memo.find(&MemoKey::new(&corners, &Setup { centre: None, ..setup }, true, true)), None);
        assert_eq!(memo.find(&MemoKey::new(&corners, &setup, true, false)), None);
        // A draw not on the grid is remembered as such.
        let off = MemoKey::new(&corners[..3], &setup, true, true);
        memo.store(off, None);
        assert_eq!(memo.find(&off), Some(None));
        assert_eq!(memo.find(&key), Some(Some(fresh)));
    }

    /// `classify` of a quad (two triangles, a strip's order) with `UV_CENTRE`.
    fn classify_quad(tl: FrameVertex, br: FrameVertex, size: (f32, f32), uv_centre: bool) -> Option<GridSampling> {
        let tr = FrameVertex { x: br.x, u: br.u, ..tl };
        let bl = FrameVertex { y: br.y, v: br.v, ..tl };
        let setup = Setup { size, sprites: false, centre: Some((240.0, 136.0)), stretched: true, nearest: false };
        let mut sampling = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
        classify([tl, tr, bl, bl, tr, br].into_iter(), &setup, true, uv_centre, Some(&mut sampling)).then_some(sampling)
    }

    #[test]
    fn a_draw_a_hair_off_one_texel_per_pixel_is_sampled_at_the_psp_pixel_centre() {
        // Need for Speed Underground Rivals' race HUD panel (draw 528 of
        // tests/dumps/nfs_ULES00025/race-start.bin): u 0 .. 1 and v 0 ..
        // 0.7265625 of a 128x128 CLUT8 texture over 128.27 x 93.34 pixels,
        // 0.998 x 0.996 texels per pixel. Its transparent texels are white:
        // at a quarter texel from the GE's sample the filter pulled that
        // white into the dark frame lines (2.6 times the PSP's level).
        let size = (128.0, 128.0);
        let tl = corner(345.71527, 175.64421, 0.0, 0.0);
        let br = corner(473.98065, 268.98657, 1.0, 0.7265625);
        let centre = classify_quad(tl, br, size, true).expect("near one texel per pixel");
        assert!(centre.is_centre() && !centre.is_nearest());
        assert_eq!([centre.offset(0), centre.offset(1)], [[CENTRE_OFFSET; 2]; 2]);
        // Switched off: not on the grid, its own filter as before.
        assert_eq!(classify_quad(tl, br, size, false), None);
        // 1.6 pixels per texel (texture detail at 2x): its own filter.
        assert_eq!(classify_quad(tl, corner(345.71527 + 80.0, 175.64421 + 58.0, 1.0, 0.7265625), size, true), None);
        // Exactly on the grid (the CONFIRM stamp): the GE's offsets, as before.
        let stamp = classify_quad(corner(343.97842, 215.97878, 0.0, 0.0), corner(439.97693, 263.97806, 0.75, 0.75), (128.0, 64.0), true).expect("on the grid");
        assert_eq!(&stamp.offsets[..2], &[[0, 0], [0, 1]]);
        assert!(!stamp.is_centre());
    }

    #[test]
    fn a_text_draw_of_many_quads_is_sampled_at_the_centre_past_the_offsets_limit() {
        // 40 glyph quads of 8x8 texels at 0.998 texels per pixel in one draw
        // (NFS's menu text: 142 triangles): more corners than offsets are
        // kept for, all at the centre.
        let size = (256.0, 128.0);
        let mut corners = [FrameVertex::default(); 240];
        for (glyph, quad) in corners.chunks_exact_mut(6).enumerate() {
            let x = 20.0 + glyph as f32 * 8.0168;
            let u = glyph as f32 * 8.0 / 256.0;
            let tl = corner(x, 50.0, u, 0.0);
            let br = corner(x + 8.0168, 58.0294, u + 8.0 / 256.0, 8.0 / 128.0);
            let tr = FrameVertex { x: br.x, u: br.u, ..tl };
            let bl = FrameVertex { y: br.y, v: br.v, ..tl };
            quad.copy_from_slice(&[tl, tr, bl, bl, tr, br]);
        }
        let setup = Setup { size, sprites: false, centre: None, stretched: true, nearest: false };
        let mut sampling = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
        assert!(classify(corners.iter().copied(), &setup, true, true, Some(&mut sampling)));
        assert!(sampling.is_centre());
        assert_eq!(sampling.triangles, 80);
        assert_eq!(sampling.offset(79), [CENTRE_OFFSET; 2]);
        // Without the centre: over the corner limit, not on the grid.
        assert!(!classify(corners.iter().copied(), &setup, true, false, None));
    }

    /// A nearest quad's two triangles from its top left and bottom right
    /// corners, and the texel (column, row) our nearest filter takes at a 2x
    /// pixel of `quad`.
    fn nearest_quad(tl: FrameVertex, br: FrameVertex) -> [FrameVertex; 6] {
        let (tr, bl) = (FrameVertex { x: br.x, u: br.u, ..tl }, FrameVertex { y: br.y, v: br.v, ..tl });
        [tl, tr, bl, tr, br, bl]
    }

    fn texel_at_2x(quad: &[FrameVertex; 6], size: (f32, f32), x: i32, y: i32) -> (i32, i32) {
        let (a, b) = (quad[0], quad[4]);
        let (px, py) = ((x as f32 + 0.5) / 2.0, (y as f32 + 0.5) / 2.0);
        let (u, v) = (a.u + (px - a.x) / (b.x - a.x) * (b.u - a.u), a.v + (py - a.y) / (b.y - a.y) * (b.v - a.v));
        (ge_math::floor(u * size.0) as i32, ge_math::floor(v * size.1) as i32)
    }

    fn nearest_sampling(corners: &[FrameVertex], size: (f32, f32), sprites: bool) -> Option<GridSampling> {
        let setup = Setup { size, sprites, centre: None, stretched: true, nearest: true };
        let mut sampling = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
        classify(corners.iter().copied(), &setup, true, true, Some(&mut sampling)).then_some(sampling)
    }

    #[test]
    fn a_glyph_drawn_from_texel_middle_to_texel_middle_shows_whole_texels() {
        // Final Fantasy's menu text (draw 10 of logs/ff1/menu-b4.bin, the "H"
        // of HP): 9 x 11 texels from 156.5, 48.5 on 10 x 12 pixels. The PSP
        // shows texels 156 .. 165 x 48 .. 59, each on one pixel; our 2x
        // pixels showed the next texel in half of every pixel but the first.
        let size = (256.0, 128.0);
        let quad = nearest_quad(corner(187.0, 43.0, 156.5 / 256.0, 48.5 / 128.0), corner(197.0, 55.0, 165.5 / 256.0, 59.5 / 128.0));
        assert_eq!(texel_at_2x(&quad, size, 2 * 187 + 1, 2 * 43), (157, 48), "the fault: the first pixel's right half");
        for sprites in [false, true] {
            let grid = nearest_sampling(&quad, size, sprites).expect("one texel after the other");
            assert!(grid.turns && grid.is_placed() && grid.is_nearest() && !grid.is_centre());
            assert_eq!(grid.triangles, 2);
            let mut placed = [FrameVertex::default(); 6];
            assert!(place_all(&mut quad.iter().copied(), PlaceWay { sprites, turns: true, faded: false }, None, size, &mut placed));
            for y in 0..24 {
                for x in 0..20 {
                    assert_eq!(texel_at_2x(&placed, size, 2 * 187 + x, 2 * 43 + y), (156 + x / 2, 48 + y / 2), "2x pixel {x},{y}");
                }
            }
        }
        // Both triangles alike: the corners they share stay shared.
        let mut placed = [FrameVertex::default(); 6];
        place_all(&mut quad.iter().copied(), PlaceWay { sprites: false, turns: true, faded: false }, None, size, &mut placed);
        assert_eq!((placed[1].x, placed[1].u, placed[2].y, placed[2].v), (placed[3].x, placed[3].u, placed[5].y, placed[5].v));
    }

    #[test]
    fn a_mirrored_glyph_shows_whole_texels_backwards() {
        let size = (256.0, 128.0);
        let quad = nearest_quad(corner(20.0, 10.0, 41.5 / 256.0, 0.0), corner(30.0, 18.0, 32.5 / 256.0, 8.0 / 128.0));
        assert!(nearest_sampling(&quad, size, false).is_some());
        let mut placed = [FrameVertex::default(); 6];
        place_all(&mut quad.iter().copied(), PlaceWay { sprites: false, turns: true, faded: false }, None, size, &mut placed);
        for x in 0..20 {
            assert_eq!(texel_at_2x(&placed, size, 40 + x, 20).0, 41 - x / 2);
        }
    }

    #[test]
    fn nearest_quads_on_the_grid_or_at_another_scale_keep_their_corners() {
        let size = (256.0, 128.0);
        let quad = |x: f32, width: f32, u: f32, texels: f32| nearest_quad(corner(x, 10.0, u / 256.0, 0.0), corner(x + width, 26.0, (u + texels) / 256.0, 16.0 / 128.0));
        // On it already: nothing to move.
        assert_eq!(nearest_sampling(&quad(20.0, 16.0, 32.0, 16.0), size, false), None);
        // Enlarged (a texel on two pixels), reduced (texels left out: 2x
        // shows more of them): their own.
        assert_eq!(nearest_sampling(&quad(20.0, 32.0, 32.0, 16.0), size, false), None);
        assert_eq!(nearest_sampling(&quad(20.0, 16.0, 32.0, 24.0), size, false), None);
        // 14 texels on 16 pixels: two of them show twice.
        assert_eq!(nearest_sampling(&quad(20.0, 16.0, 32.0, 14.0), size, false), None);
        // Among quads that move, such a one stays as it is.
        let mut both = [FrameVertex::default(); 12];
        both[..6].copy_from_slice(&quad(20.0, 32.0, 32.0, 16.0));
        both[6..].copy_from_slice(&quad(60.0, 16.0, 32.5, 15.0));
        assert!(nearest_sampling(&both, size, false).is_some_and(|grid| grid.triangles == 4));
        let mut placed = [FrameVertex::default(); 12];
        assert!(place_all(&mut both.iter().copied(), PlaceWay { sprites: false, turns: true, faded: false }, None, size, &mut placed));
        assert_eq!(placed[..6], both[..6]);
        assert_eq!((placed[6].u * 256.0, placed[7].u * 256.0), (32.0, 48.0));
    }

    /// The GE's sample at PSP pixel (px, py) in 1/16 texels (TexelFixed) of a
    /// triangle's coordinate plane, w = 1.
    fn ge_sample(from: [&FrameVertex; 3], value: fn(&FrameVertex) -> f32, texels: f32, px: i32, py: i32) -> i32 {
        let centre = Some((240.0, 136.0));
        let x = from.map(|c| subpixel(c.x, centre.map(|c| c.0)));
        let y = from.map(|c| subpixel(c.y, centre.map(|c| c.1)));
        let plane = UvPlane::new(x, y, from.map(|c| ge_math::truncate24(value(c)) as f64));
        ge_math::floor(plane.at(16 * px + 8, 16 * py + 8) * texels * 16.0) as i32
    }

    #[test]
    fn a_tile_at_the_pixel_centre_covers_whole_psp_pixels_at_the_ges_texels() {
        // Two tiles of Need for Speed's menu frame meeting at x 133.28 (main
        // menu, draws 320 and 321, the GE's viewport centre (240, 136)): the
        // 2x pixel at 133.25 is the left tile's, the PSP pixel's centre 133.5
        // the right one's. The left tile's sample there lay past its edge.
        let size = (128.0, 32.0);
        let tile = |x0: f32, x1: f32| {
            let tl = corner(x0, 246.90622, 0.0, 0.0);
            let br = corner(x1, 273.0, (x1 - x0) * 0.998 / size.0, 26.0 / size.1);
            [tl, FrameVertex { x: br.x, u: br.u, ..tl }, FrameVertex { y: br.y, v: br.v, ..tl }, br]
        };
        for (tile, left, right) in [(tile(3.0206757, 133.27763), 3.0, 133.0), (tile(133.27763, 260.0), 133.0, 260.0)] {
            let [tl, tr, bl, br] = tile;
            for part in [[tl, tr, bl], [bl, tr, br]] {
                let mut placed = part;
                place(&mut placed, false, Some((240.0, 136.0)), size);
                for corner in placed {
                    assert!(corner.x == left || corner.x == right, "{}", corner.x);
                    assert!(corner.y == 247.0 || corner.y == 273.0, "{}", corner.y);
                }
                // Every PSP pixel's sample, interpolated from the placed
                // corners, is the GE's.
                let [a, b, c] = placed;
                let det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                for (px, py) in [(left as i32, 247), (left as i32 + 40, 255), (right as i32 - 1, 272)] {
                    let (dx, dy) = (px as f32 + 0.5 - a.x, py as f32 + 0.5 - a.y);
                    let (i, j) = ((dx * (c.y - a.y) - dy * (c.x - a.x)) / det, (dy * (b.x - a.x) - dx * (b.y - a.y)) / det);
                    let (u, v) = (a.u + i * (b.u - a.u) + j * (c.u - a.u), a.v + i * (b.v - a.v) + j * (c.v - a.v));
                    let ours = [ge_math::floor(u * size.0 * 16.0) as i32, ge_math::floor(v * size.1 * 16.0) as i32];
                    let from = [&part[0], &part[1], &part[2]];
                    assert_eq!(ours, [ge_sample(from, |c| c.u, size.0, px, py), ge_sample(from, |c| c.v, size.1, px, py)], "pixel {px},{py}");
                }
            }
        }
    }

    /// The corners' planes as they were worked out in 64-bit integers
    /// throughout: what `subpixel` and `UvPlane` have to give, bit for bit.
    struct WidePlane {
        base: i64,
        kx: i64,
        ky: i64,
        scale: f64,
    }

    fn wide_subpixel(value: f32, centre: Option<f32>) -> i64 {
        match centre {
            Some(centre) => (centre * 16.0) as i64 + ((value - centre) * 16.0) as i64,
            None => ge_math::floor(value * 16.0) as i64,
        }
    }

    impl WidePlane {
        fn new(x: [i64; 3], y: [i64; 3], values: [f64; 3]) -> Self {
            let exponent = |v: f64| ((v.to_bits() >> 52) & 0x7FF) as i32 - 1023;
            let largest = values.iter().filter(|&&v| v != 0.0).map(|&v| exponent(v)).max();
            let shift = largest.map_or(0, |e| 14 - e);
            let z = values.map(|v| (v * ge_math::pow2(shift)) as i64);
            let scale = ge_math::pow2(-shift);
            let det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
            if det == 0 {
                return WidePlane { base: z[0] << 14, kx: 0, ky: 0, scale };
            }
            let nx = (z[1] - z[0]) * (y[2] - y[0]) - (z[2] - z[0]) * (y[1] - y[0]);
            let ny = (z[2] - z[0]) * (x[1] - x[0]) - (z[1] - z[0]) * (x[2] - x[0]);
            let e = 63 - det.unsigned_abs().leading_zeros() as i32;
            let index = (((det.unsigned_abs() as u128) << 16) >> e) as i64 - 65536;
            let (k, m) = ge_math::SETUP_RECIP[(index >> 8) as usize];
            let q = (2 * k as i64 + m as i64 * (index & 255)) >> 8;
            let sign = if det < 0 { -1 } else { 1 };
            let (kx, ky) = ((sign * nx * q) >> (e + 2), (sign * ny * q) >> (e + 2));
            let mut order = [0usize, 1, 2];
            order.sort_by_key(|&k| (y[k], x[k]));
            let [top, mid, bot] = order;
            let cross = (x[bot] - x[top]) * (y[mid] - y[top]) - (y[bot] - y[top]) * (x[mid] - x[top]);
            let right = cross > 0 && y[top] != y[mid] && y[mid] != y[bot];
            let anchor = (0..3).min_by_key(|&k| (if right { -x[k] } else { x[k] }, y[k])).unwrap();
            WidePlane { base: (z[anchor] << 14) - kx * x[anchor] - ky * y[anchor], kx, ky, scale }
        }

        fn exact(&self, x: i64, y: i64) -> f32 {
            ((self.base + self.kx * x + self.ky * y + (1 << 8)) as f64 / 16384.0 * self.scale) as f32
        }

        fn at(&self, x: i64, y: i64) -> f32 {
            ge_math::truncate24((((self.base + self.kx * x + self.ky * y) >> 14) as f64 * self.scale) as f32)
        }
    }

    #[test]
    fn planes_in_32_bits_are_those_in_64() {
        let mut seed = 0x1234_5678u32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut place_in = |from: f32, to: f32| from + (to - from) * (random() >> 8) as f32 / (1 << 24) as f32;
        for round in 0..200_000 {
            // Mostly on the screen, sometimes anywhere the GE's 4096 x 4096
            // reach, or so small and far out that the gradients are steep.
            let (low, high) = [(0.0, 480.0), (-2048.0, 2048.0), (100.0, 103.0)][round % 3];
            let centre = [Some(240.0), Some(136.0 + 1.0 / 16.0), None][round / 3 % 3];
            let mut x = [0.0f32; 3].map(|_| place_in(low, high));
            let mut y = [0.0f32; 3].map(|_| place_in(low, high));
            if round % 5 < 3 {
                (x[2], y[1]) = (x[0], y[0]); // half an upright rectangle
            }
            if round % 64 == 0 {
                (x[1], y[1]) = (x[0], y[0]); // no area
            }
            let reach = [1.0, 0.01, 40.0, 0.0][round / 7 % 4];
            let t = [0.0f32; 3].map(|_| ge_math::truncate24(place_in(-reach, reach)) as f64);
            let (wide_x, wide_y) = (x.map(|x| wide_subpixel(x, centre)), y.map(|y| wide_subpixel(y, centre)));
            let (x, y) = (x.map(|x| subpixel(x, centre)), y.map(|y| subpixel(y, centre)));
            assert_eq!((x.map(i64::from), y.map(i64::from)), (wide_x, wide_y));
            let (plane, wide) = (UvPlane::new(x, y, t), WidePlane::new(wide_x, wide_y, t));
            assert_eq!((plane.base, plane.kx, plane.ky, plane.scale), (wide.base, wide.kx, wide.ky, wide.scale), "{x:?} {y:?} {t:?}");
            for (px, py) in [(x[0], y[0]), (x[1], y[2]), (8, 8), (7672, 4344)] {
                let ours = [plane.exact(px, py, 1 << 8), plane.at(px, py)];
                let wide = [wide.exact(px as i64, py as i64), wide.at(px as i64, py as i64)];
                assert_eq!(ours.map(f32::to_bits), wide.map(f32::to_bits), "{x:?} {y:?} {t:?} at {px},{py}");
            }
        }
    }

    #[test]
    fn whole_numbers_to_doubles_round_once() {
        for value in [0, 1, -1, i32::MAX as i64, i32::MIN as i64, u32::MAX as i64, 1 << 32, -(1 << 32), (1 << 53) + 1, -(1 << 53) - 1, (1 << 54) + 3, i64::MAX, i64::MIN] {
            assert_eq!(to_f64(value), value as f64, "{value}");
        }
    }

    #[test]
    fn corners_kept_from_the_grid_test_are_given_only_whole() {
        let mut kept = KeptCorners::new();
        assert!(kept.all(0).is_some_and(|corners| corners.is_empty()));
        for k in 0..MOST_KEPT {
            kept.keep(&corner(k as f32, 0.0, 0.0, 0.0));
        }
        assert!(kept.all(MOST_KEPT).is_some_and(|corners| corners.iter().enumerate().all(|(k, corner)| corner.x == k as f32)));
        assert!(kept.all(MOST_KEPT - 3).is_none());
        kept.keep(&FrameVertex::default());
        assert!(kept.all(MOST_KEPT + 1).is_none() && kept.all(MOST_KEPT).is_none());
    }

    /// Need for Speed's music banner, its middle tile (2 x 64 texels, 47 rows
    /// on 47 pixels, stretched from x 192.40 to 220.63): sampled and placed as
    /// its neighbours, or its border lines step beside theirs and a 2x pixel
    /// column stays open at each joint.
    #[test]
    fn a_tile_stretched_along_one_axis_is_sampled_like_its_neighbours() {
        let quad = |width: f32, u: f32, bottom: f32| {
            let (tl, br) = (corner(192.40, 210.77, -0.25, -0.0078), corner(192.40 + width, bottom, u, 0.7266));
            let (tr, bl) = (FrameVertex { x: br.x, u: br.u, ..tl }, FrameVertex { y: br.y, v: br.v, ..tl });
            [tl, bl, tr, tr, bl, br]
        };
        let sampled = |corners: [FrameVertex; 6], stretched: bool| {
            let setup = Setup { size: (2.0, 64.0), sprites: false, centre: Some((240.0, 136.0)), stretched, nearest: false };
            let mut sampling = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
            classify(corners.into_iter(), &setup, true, true, Some(&mut sampling)) && sampling.centre && sampling.upright
        };
        let bottom = 210.77 + 47.0;
        assert!(sampled(quad(28.23, 0.75, bottom), true));
        assert!(!sampled(quad(28.23, 0.75, bottom), false));
        // Shrunk along x, or stretched along both axes: its own filter.
        assert!(!sampled(quad(28.23, 40.0, bottom), true));
        assert!(!sampled(quad(28.23, 0.75, bottom + 30.0), true));
        // Slanted: too.
        let mut slanted = quad(28.23, 0.75, bottom);
        slanted[1].x += 4.0;
        slanted[4].x += 4.0;
        assert!(!sampled(slanted, true));
    }

    /// Final Fantasy's vignette, a quarter of it (240 x 136 pixels of a
    /// 256 x 128 texture): one texel per pixel across, 0.92 down. A layer over
    /// the screen, not a frame's tile: its own filter (14 ms of GPU time else).
    #[test]
    fn a_layer_barely_stretched_keeps_its_filter() {
        let tile = |rows: f32| {
            let (tl, br) = (corner(0.0, 0.0, 2.0 / 256.0, 1.0 / 128.0), corner(240.0, 136.0, 242.0 / 256.0, (1.0 + rows) / 128.0));
            classify_quad(tl, br, (256.0, 128.0), true).is_some_and(|sampling| sampling.is_centre())
        };
        assert!(!tile(125.0));
        assert!(tile(2.0));
    }

    #[test]
    fn only_upright_draws_are_placed() {
        let size = (128.0, 128.0);
        let (tl, br) = (corner(345.71527, 175.64421, 0.0, 0.0), corner(473.98065, 268.98657, 1.0, 0.7265625));
        assert!(classify_quad(tl, br, size, true).expect("at the centre").upright);
        // A slanted edge at the same texels per pixel: drawn by its own edges.
        let slanted = [tl, corner(tl.x + 64.13, tl.y, 0.5, 0.0), corner(tl.x + 32.065, tl.y + 64.24, 0.25, 0.5)];
        let setup = Setup { size, sprites: false, centre: Some((240.0, 136.0)), stretched: true, nearest: false };
        let mut sampling = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
        assert!(classify(slanted.into_iter(), &setup, true, true, Some(&mut sampling)));
        assert!(sampling.is_centre() && !sampling.upright);
    }

    #[test]
    fn near_unit_takes_mirrors_and_refuses_rotation_and_perspective() {
        let size = (64.0, 64.0);
        let a = corner(10.0, 10.0, 0.0, 0.0);
        // 32.1 pixels for 32 texels, mirrored in x.
        assert!(near_unit([&corner(42.1, 10.0, 0.0, 0.0), &corner(10.0, 10.0, 0.5, 0.0), &corner(42.1, 42.0, 0.0, 0.5)], size));
        // Rotated by 90 degrees.
        assert!(!near_unit([&a, &corner(42.0, 10.0, 0.0, 0.5), &corner(10.0, 42.0, 0.5, 0.0)], size));
        // Different w.
        let mut far = corner(42.0, 10.0, 0.5, 0.0);
        far.w = 2.0;
        assert!(!near_unit([&a, &far, &corner(10.0, 42.0, 0.0, 0.5)], size));
        // 3 % off: beyond the tolerance.
        assert!(!near_unit([&a, &corner(43.0, 10.0, 0.5, 0.0), &corner(10.0, 42.0, 0.0, 0.5)], size));
        // No area.
        assert!(!near_unit([&a, &a, &corner(10.0, 42.0, 0.0, 0.5)], size));
    }

    #[test]
    fn a_power_of_two_quad_on_whole_pixels_samples_its_texels() {
        // 64x32 pixels at (100, 50), the whole 64x32 texture: the setup
        // reciprocal of a power-of-two area is exact, no offset anywhere.
        let size = (64.0, 32.0);
        let tl = corner(100.0, 50.0, 0.0, 0.0);
        let tr = corner(164.0, 50.0, 1.0, 0.0);
        let bl = corner(100.0, 82.0, 0.0, 1.0);
        let br = corner(164.0, 82.0, 1.0, 1.0);
        assert_eq!(offset_of([&tl, &tr, &bl], size), Some([0, 0]));
        assert_eq!(offset_of([&bl, &tr, &br], size), Some([0, 0]));
    }

    #[test]
    fn the_setup_reciprocal_of_a_power_of_two_is_exact() {
        // n / det x 2^14 for det = 2^k: floor(n 2^14 / 2^k).
        for k in [4, 10, 20, 30] {
            let (q, e) = ge_math::setup_recip(1u64 << k);
            assert_eq!(e, k);
            for n in [12345i64, -12345, 1 << 30] {
                assert_eq!((n * q) >> (e + 2), (n << 14) >> k, "det 2^{k}, n {n}");
            }
        }
    }

    /// Final Fantasy's battle start: the previous frame copied 1:1 to the
    /// screen by 30 x 17 sprites of 16 x 16 texels (draw 1 of
    /// tests/dumps/ff1_ULES00986/boss-rays.bin) of a 512 x 512 texture.
    fn frame_copy(count: usize) -> std::vec::Vec<FrameVertex> {
        let mut corners = std::vec::Vec::new();
        for sprite in 0..count {
            let (x, y) = ((sprite % 30 * 16) as f32, (sprite / 30 * 16) as f32);
            let a = corner(x, y, x / 512.0, y / 512.0);
            let b = corner(x + 16.0, y + 16.0, (x + 16.0) / 512.0, (y + 16.0) / 512.0);
            let (ba, ab) = (FrameVertex { x: b.x, u: b.u, ..a }, FrameVertex { y: b.y, v: b.v, ..a });
            corners.extend([a, ba, ab, ab, ba, b]);
        }
        corners
    }

    #[test]
    fn a_frame_copied_by_many_whole_sprites_takes_the_nearest_texel() {
        // Past the offsets' limit every draw went to the PSP pixel's centre
        // program (19.7 ms of GPU time for this one, the nearest texel 1 to
        // 2): the battle start ran at 30 frames a second of 60.
        let setup = Setup { size: (512.0, 512.0), sprites: true, centre: None, stretched: true, nearest: false };
        let sampled = |corners: &[FrameVertex]| {
            let mut sampling = GridSampling { triangles: 0, offsets: [[0; 2]; MAX_TRIANGLES], centre: false, upright: false, turns: false };
            classify(corners.iter().copied(), &setup, true, true, Some(&mut sampling)).then_some(sampling)
        };
        let copy = frame_copy(510);
        let grid = sampled(&copy).expect("on the grid");
        assert!(grid.is_nearest() && !grid.is_centre());
        assert_eq!(grid.triangles, 1020);
        // One sprite a hair off: all at the centre, as before.
        let mut off = copy.clone();
        for k in [1, 4, 5] {
            off[6 * 400 + k].u += 0.1 / 512.0;
        }
        assert!(sampled(&off).expect("near one texel per pixel").is_centre());
        // Half a texel off: its own filter.
        let mut half = copy;
        half[6 * 400..6 * 401].iter_mut().for_each(|c| c.u += 0.5 / 512.0);
        assert!(sampled(&half).is_none_or(|grid| !grid.is_nearest()));
    }

    /// Every kind of sprite `whole_sprite` takes: the GE samples its texels'
    /// centres at every pixel, not only where `ge_offset` looks.
    #[test]
    fn the_ge_samples_whole_sprites_at_their_texels_centres_everywhere() {
        let sides = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
        let mut taken = 0;
        for (size_u, size_v) in [(512, 512), (512, 256), (64, 128), (16, 16), (8, 512)] {
            for (n, (w, h)) in sides.iter().flat_map(|&w| sides.iter().map(move |&h| (w, h))).enumerate() {
                if w > size_u || h > size_v {
                    continue;
                }
                let step = |k: usize, most: i32| (k as i32 * 37 + 11) % (most + 1);
                for k in 0..6 {
                    let (x, y) = (step(n + k, 480), step(n + 3 * k, 272));
                    let (s, t) = (step(n + 5 * k, size_u - w), step(n + 7 * k, size_v - h));
                    let at = |px: i32, py: i32| {
                        corner((x + px) as f32, (y + py) as f32, (s + px) as f32 / size_u as f32, (t + py) as f32 / size_v as f32)
                    };
                    let (a, ba, ab) = (at(0, 0), at(w, 0), at(0, h));
                    let size = (size_u as f32, size_v as f32);
                    assert!(whole_sprite([&a, &ba, &ab], size), "{w}x{h} at {x},{y} texel {s},{t} of {size:?}");
                    taken += 1;
                    let from = [&a, &ba, &ab];
                    let (px, py) = (from.map(|c| subpixel(c.x, None)), from.map(|c| subpixel(c.y, None)));
                    let plane = |value: fn(&FrameVertex) -> f32| {
                        UvPlane::new(px, py, from.map(|c| ge_math::product_to_f24(ge_math::truncate24(value(c)) as f64 * ge_math::recip(1.0) as f64) as f64))
                    };
                    let (u, v, q) = (plane(|c| c.u), plane(|c| c.v), plane(|c| c.w));
                    for (i, j) in (0..w).map(|i| (i, i % h)).chain((0..h).map(|j| (j % w, j))) {
                        let (cx, cy) = (((x + i) << 4) + 8, ((y + j) << 4) + 8);
                        let r = ge_math::recip(q.at(cx, cy)) as f64;
                        let fixed = |plane: &UvPlane, size: i32| (ge_math::uv_product(plane.at(cx, cy) as f64 * r) * size as f32 * 16.0) as i32 - 8;
                        assert_eq!((fixed(&u, size_u), fixed(&v, size_v)), (16 * (s + i), 16 * (t + j)), "{w}x{h} at {x},{y} texel {s},{t} of {size:?}, pixel {i},{j}");
                    }
                }
            }
        }
        assert!(taken > 1000);
    }

    #[test]
    fn sprites_off_whole_pixels_or_texels_are_not_whole() {
        let size = (512.0, 512.0);
        let sprite = |x: f32, u: f32, w: f32, texels: f32| {
            let a = corner(x, 16.0, u / 512.0, 0.0);
            whole_sprite([&a, &corner(x + w, 16.0, (u + texels) / 512.0, 0.0), &corner(x, 32.0, u / 512.0, 16.0 / 512.0)], size)
        };
        assert!(sprite(32.0, 32.0, 16.0, 16.0));
        assert!(!sprite(32.5, 32.0, 16.0, 16.0)); // between pixels
        assert!(!sprite(32.0, 32.5, 16.0, 16.0)); // between texels
        assert!(!sprite(32.0, 32.0, 24.0, 24.0)); // the reciprocal isn't exact
        assert!(!sprite(32.0, 32.0, 16.0, 15.0)); // scaled
        assert!(!sprite(32.0, 32.0, 16.0, -16.0)); // mirrored
        assert!(!sprite(48.0, 32.0, -16.0, 16.0));
        assert!(!sprite(-16.0, 32.0, 16.0, 16.0)); // left of the screen
        assert!(!sprite(32.0, f32::NAN, 16.0, 16.0));
        let mut far = corner(48.0, 16.0, 48.0 / 512.0, 0.0);
        far.w = 2.0;
        assert!(!whole_sprite([&corner(32.0, 16.0, 32.0 / 512.0, 0.0), &far, &corner(32.0, 32.0, 32.0 / 512.0, 16.0 / 512.0)], size));
    }

    /// Phantasy Star Portable's title: letters of one draw, some faded out.
    #[test]
    fn faded_triangles_of_a_placed_draw_have_no_area() {
        let corner = |x: f32, y: f32, color: u32| FrameVertex { x, y, z: 0.5, w: 1.0, u: x / 256.0, v: y / 256.0, color, fog: 1.0 };
        let quad = |x: f32, colors: [u32; 4]| {
            let [a, b, c, d] = [corner(x, 8.0, colors[0]), corner(x + 16.0, 8.0, colors[1]), corner(x, 24.0, colors[2]), corner(x + 16.0, 24.0, colors[3])];
            [a, b, c, c, b, d]
        };
        let (shown, gone) = (0x40FF_FFFF, 0x00FF_FFFF);
        // Shown; faded; its second triangle with one corner that isn't.
        let corners = [quad(0.0, [shown; 4]), quad(16.0, [gone; 4]), quad(32.0, [gone, gone, gone, shown])].concat();
        let area = |part: &[FrameVertex]| ((part[1].x - part[0].x) * (part[2].y - part[0].y) - (part[2].x - part[0].x) * (part[1].y - part[0].y)).abs();
        let placed = |faded: bool| {
            let mut out = vec![FrameVertex::default(); corners.len()];
            assert!(place_all(&mut corners.iter().copied(), PlaceWay { sprites: false, turns: false, faded }, None, (256.0, 256.0), &mut out));
            out
        };
        let (all, left) = (placed(false), placed(true));
        assert_eq!(left.len(), all.len(), "the triangles stay counted");
        for (k, (all, left)) in all.chunks(3).zip(left.chunks(3)).enumerate() {
            assert_eq!(area(all), 256.0, "{k}");
            let faded = matches!(k, 2 | 3 | 4);
            assert_eq!(area(left), if faded { 0.0 } else { 256.0 }, "{k}");
            // The rest of them as before (the depth a run of them is drawn at).
            assert!(all.iter().zip(left).all(|(a, b)| a.z == b.z && a.color == b.color), "{k}");
            if !faded {
                assert_eq!(all, left);
            }
        }
    }

    /// nativeres_textured_read_f.cg SNAP_SHORT against TEXEL_SNAP's own steps
    /// (`SnapTexel`): the texel and the fraction of the mix, at every 16th of a
    /// texel and for every offset, well inside what the texture unit resolves.
    #[test]
    fn the_short_programs_gather_the_same_texels() {
        // A gather at `at` takes the texels floor(at x size - 1/2) and the next.
        let gathered = |at: f32, size: f32| at * size - 0.5;
        for size in [8.0f32, 64.0, 256.0, 512.0] {
            for p in 0..16 * size as i32 {
                // The GE's sample: half a texel back.
                let (texel, fraction) = ((p - 8) >> 4, (p - 8) & 15);
                for within in [0.001f32, 0.5, 0.999] {
                    let uv = (p as f32 + within) / 16.0 / size;
                    let [sixteenths, _, step, _] = short_snap_size([size; 2], [CENTRE_OFFSET; 2], true);
                    let whole = (uv * sixteenths).floor();
                    let from = gathered(whole * step + 0.5 * step, size);
                    assert!(from > texel as f32 + 1.0 / 64.0 && from < texel as f32 + 1.0 - 1.0 / 64.0, "{p} of {size}: {from}, not in texel {texel}");
                    let half = whole * (1.0 / 16.0) + 0.5;
                    assert_eq!(half - half.floor(), fraction as f32 / 16.0);
                }
            }
            for offset in -8..=8i8 {
                let [half, _, fraction, _] = short_snap_size([size; 2], [offset; 2], false);
                for texel in [0, 1, size as i32 - 1] {
                    // (At 2x our samples lie a quarter of a texel from the centre.)
                    for within in [0.25f32, 0.75] {
                        let p = 16 * texel + offset as i32;
                        let from = gathered((texel as f32 + within) / size + half, size);
                        assert!(from > (p >> 4) as f32 + 0.1 && from < (p >> 4) as f32 + 0.9, "{texel} + {offset}/16 of {size}: {from}");
                        assert_eq!(fraction, (p & 15) as f32 / 16.0);
                    }
                }
            }
        }
    }

    /// Its mix: weights x 255 and the 1/32 with the first of them, against
    /// the GE's integers and `SnapTexel`'s steps.
    #[test]
    fn the_short_programs_mix_the_same() {
        for fraction in 0..16i32 {
            let f = fraction as f32 / 16.0;
            for a in 0..=255i32 {
                for b in 0..=255i32 {
                    for error in [1.0 - 2.0e-7f32, 1.0, 1.0 + 2.0e-7] {
                        let (x, y) = (a as f32 / 255.0 * error, b as f32 / 255.0 * error);
                        let short = (y * (f * 255.0) + (x * ((1.0 - f) * 255.0) + 1.0 / 32.0)).floor();
                        assert_eq!(short, ((x + (y - x) * f) * 255.0 + 1.0 / 32.0).floor(), "{a} {b} {fraction}");
                        assert_eq!(short as i32, (a * (16 - fraction) + b * fraction) >> 4);
                        // The rows, whole numbers: exact.
                        assert_eq!((a as f32 * (1.0 - f) + b as f32 * f).floor() as i32, (a * (16 - fraction) + b * fraction) >> 4);
                    }
                }
            }
        }
    }
}
