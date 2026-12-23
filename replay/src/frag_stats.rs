//! Debugging: REPLAY_FRAG_STATS=1 counts per draw what its fragments cost a
//! tile-based deferred GPU, and prints one line per drawn draw and one per
//! scene (a run of draws into one framebuffer) after the frame:
//!
//! - `fragments`: covered pixels (inside the scissor), before any test;
//!   `at_start_depth`: of them, depth-tested against the untouched start
//!   depth 1.0; `depth_fail`, `stencil_fail`: failing those tests;
//! - `alpha_kill`: dropped by the alpha test; `written`: reaching the target;
//!   of those `opaque` / `see_through` with source alpha 255 / 0, `black` with
//!   source colour 0, `zero_term` with a GE term of 0 (source alpha blended:
//!   ((2c + 1)(2a + 1)) >> 10), `unchanged` leaving the pixel's colour as it was,
//!   before blending; `spread`: the widest range of one
//!   source channel (0: one colour everywhere);
//! - `shaded`: the draw's written fragments a deferred GPU shades. Such a GPU
//!   keeps per pixel the last opaque fragment that passed (a tag) and shades
//!   it only when it must: when a fragment that needs the pixel below it
//!   lands on a tagged pixel, every tag of that 32 x 32 tile is shaded
//!   first, and at the scene's end all that are left. An opaque fragment on
//!   a tagged pixel replaces the tag: the one below is never shaded.
//!   `shaded_px`: the same with only the one pixel's tag shaded (the bound
//!   the other way);
//! - `tiles`: tiles holding a fragment of the draw, `new_tiles`: those no
//!   earlier draw of its scene touched; per scene those of any of its draws,
//!   out of the target's;
//! - `issue`: the indices issued for the draw (index runs: their triangles'
//!   corners, or one stitched strip where all runs of a raw draw are strips);
//! - `stencil`: the draw's stencil state, test (function, reference, mask)
//!   and value written (core `StencilState`), `-` without one;
//! - `clear`: fragments that pass depth and stencil whose texels are all
//!   transparent (the texture's core `shown_texels` picture is 0 there),
//!   `four`: whose four filtered texels all have an alpha that fails the
//!   alpha test by itself, `clear_written` / `four_written`: of them, written
//!   all the same;
//! - `repeats`: written fragments on a pixel the same draw had written already;
//! - `scale`: replay pixels per pixel of the Vita's target (4 for draws
//!   shaded at the PSP's resolution, REPLAY_NATIVE): divide every count
//!   but `tiles` by it.
//!
//! Which draws need the pixel below (`class`, a sum): 1 blended or reading
//! the target, 2 may drop fragments, 4 the program computes depth itself (no
//! fragment is decided before it runs), 8 drawn without a fragment program.
//! From the GE state: 1 with blending, 2 with the alpha test.
//! REPLAY_FRAG_CLASS=<file> with lines "<draw> <class>" gives the classes of
//! the programs really taken instead (for the draws it lists).
//!
//! "frag blend: draw n ..." says what decides a blended draw's program: the
//! source alphas of its written fragments with their counts (`alphas`, the
//! eight most frequent of `kinds`), its vertex colors (`colors`: one, runs of
//! triangles of one, or mixed), the texture's format, whether every texel has
//! alpha 0 or 255 (`cutout`) or 255 (`opaque`), and whether the texture is
//! filtered (`linear`: not where the draw takes the nearest texel on the grid).
//!
//! "frag again: draw n = draw k": draw n (3D) has the corners of draw k, the
//! last one before it with them, in the same places of the screen.
//!
//! "frag open: draw n": of an alpha-tested draw, the triangles and the screen
//! tiles with a fragment that is not `four`, and all fragments in those: what
//! is left if the others are not drawn.
//!
//! "frag hides: draw n over k count": fragments of draw k that waited to be
//! shaded and never are, because opaque fragments of draw n took their
//! pixels. A frame cut off before draw n (a prefix of its draws) shades them.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use nativeres_core::blend::BLEND_ENABLED;
use nativeres_core::frame::{draw_flags, stitched_strip_count, test_flags, Draw, Frame};

use crate::raster::{HEIGHT, WIDTH};

pub const BLENDED: u8 = 1;
pub const DISCARDS: u8 = 2;
pub const COMPUTES_DEPTH: u8 = 4;
pub const NO_PROGRAM: u8 = 8;

/// The GPU's tile, in pixels of its target.
const TILE: usize = 32;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("REPLAY_FRAG_STATS").is_some())
}

#[derive(Clone, Copy, Default)]
struct Counts {
    fragments: u32,
    at_start: u32,
    depth_fails: u32,
    stencil_fails: u32,
    alpha_kills: u32,
    clear: u32,
    four: u32,
    clear_written: u32,
    four_written: u32,
    written: u32,
    repeats: u32,
    opaque: u32,
    see_through: u32,
    black: u32,
    unchanged: u32,
    zero_term: u32,
    /// Every channel's lowest and highest source value (+ 1; 0: none yet).
    lowest: [u16; 4],
    highest: [u16; 4],
    shaded: u32,
    shaded_pixel: u32,
    tiles: u32,
    new_tiles: u32,
    scale: u32,
    class: u8,
    /// The smallest fog factor of its drawn triangles' corners (+ 1; 0:
    /// none seen). Its fog changes no pixel where every corner's GE factor
    /// is 255 / 256 (`fog_identity`).
    fog_min_plus_one: f32,
}

struct Scene {
    framebuffer: u32,
    first: usize,
    last: usize,
    draws: u32,
    issued: u32,
    tiles: u32,
    all_tiles: u32,
    scale: u32,
}

struct State {
    classes: Option<HashMap<usize, u8>>,
    draws: BTreeMap<usize, Counts>,
    /// (the draw that hides, the draw hidden) -> fragments.
    hides: BTreeMap<(usize, usize), u32>,
    scenes: Vec<Scene>,
    /// Per draw the source alphas written, and what it samples.
    alphas: BTreeMap<usize, BTreeMap<u8, u32>>,
    samplings: BTreeMap<usize, String>,
    /// Per draw: the triangle whose fragments follow, and by triangle and by
    /// tile the fragments that pass depth and stencil and those not `four`.
    triangle: usize,
    open_triangles: BTreeMap<(usize, usize), (u32, u32)>,
    open_tiles: BTreeMap<(usize, usize), (u32, u32)>,
    current: usize,
    class: u8,
    /// Replay pixels along one side of a tile (32, or 64 at the PSP's resolution).
    tile: usize,
    /// Per pixel the draw (+ 1) whose fragment waits to be shaded; 0 none.
    tags: Vec<u32>,
    tags_pixel: Vec<u32>,
    /// Per pixel the draw (+ 1) that wrote it last.
    writers: Vec<u32>,
    /// Per tile (64 columns a row): touched in the scene; the draw (+ 1)
    /// that touched it last.
    scene_tiles: Vec<bool>,
    draw_tiles: Vec<usize>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State {
        classes: None,
        draws: BTreeMap::new(),
        hides: BTreeMap::new(),
        scenes: Vec::new(),
        alphas: BTreeMap::new(),
        samplings: BTreeMap::new(),
        triangle: 0,
        open_triangles: BTreeMap::new(),
        open_tiles: BTreeMap::new(),
        current: 0,
        class: 0,
        tile: TILE,
        tags: vec![0; WIDTH * HEIGHT],
        tags_pixel: vec![0; WIDTH * HEIGHT],
        writers: vec![0; WIDTH * HEIGHT],
        scene_tiles: vec![false; 64 * 64],
        draw_tiles: vec![0; 64 * 64],
    });
}

impl State {
    fn tile_of(&self, x: usize, y: usize) -> usize {
        (y / self.tile) * 64 + x / self.tile
    }

    /// Shades every tag of the tile holding (x, y).
    fn shade_tile(&mut self, x: usize, y: usize) {
        let (left, top) = (x / self.tile * self.tile, y / self.tile * self.tile);
        for row in top..(top + self.tile).min(HEIGHT) {
            for at in row * WIDTH + left..row * WIDTH + (left + self.tile).min(WIDTH) {
                let tag = std::mem::take(&mut self.tags[at]);
                if tag != 0 {
                    self.draws.entry(tag as usize - 1).or_default().shaded += 1;
                }
            }
        }
    }

    /// A fragment that needs the pixel below: what waits there is shaded.
    fn needs_below(&mut self, x: usize, y: usize) {
        let at = y * WIDTH + x;
        if self.tags[at] != 0 {
            self.shade_tile(x, y);
        }
        let tag = std::mem::take(&mut self.tags_pixel[at]);
        if tag != 0 {
            self.draws.entry(tag as usize - 1).or_default().shaded_pixel += 1;
        }
    }

    fn end_scene(&mut self) {
        let Some(scene) = self.scenes.last_mut() else { return };
        scene.tiles = self.scene_tiles.iter().filter(|&&touched| touched).count() as u32;
        self.scene_tiles.fill(false);
        for at in 0..WIDTH * HEIGHT {
            let (tag, tag_pixel) = (std::mem::take(&mut self.tags[at]), std::mem::take(&mut self.tags_pixel[at]));
            if tag != 0 {
                self.draws.entry(tag as usize - 1).or_default().shaded += 1;
            }
            if tag_pixel != 0 {
                self.draws.entry(tag_pixel as usize - 1).or_default().shaded_pixel += 1;
            }
        }
    }
}

/// The draw whose fragments follow. `native`: shaded at the PSP's
/// resolution (four replay pixels per pixel of its target); `no_program`:
/// only its depths are drawn.
pub fn begin_draw(index: usize, frame: &Frame, draw: &Draw, native: bool, no_program: bool) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let state = &mut *state;
        let classes = state.classes.get_or_insert_with(|| {
            let listed = std::env::var("REPLAY_FRAG_CLASS").ok().and_then(|path| std::fs::read_to_string(path).ok()).unwrap_or_default();
            listed
                .lines()
                .filter_map(|line| {
                    let mut words = line.split_whitespace();
                    Some((words.next()?.parse().ok()?, words.next()?.parse().ok()?))
                })
                .collect()
        });
        let from_state = if draw.blend & BLEND_ENABLED != 0 { BLENDED } else { 0 } | if draw.tests & test_flags::ALPHA_TEST != 0 { DISCARDS } else { 0 };
        let class = if no_program { NO_PROGRAM } else { classes.get(&index).copied().unwrap_or(from_state) };
        let scale = if native { 4 } else { 1 };
        if state.scenes.last().map_or(true, |scene| scene.framebuffer != draw.framebuffer) {
            state.end_scene();
            state.tile = if native { 2 * TILE } else { TILE };
            let all_tiles = (WIDTH.div_ceil(state.tile) * HEIGHT.div_ceil(state.tile)) as u32;
            state.scenes.push(Scene { framebuffer: draw.framebuffer, first: index, last: index, draws: 0, issued: 0, tiles: 0, all_tiles, scale });
        }
        let issued = issued_indices(frame, draw);
        if let Some(scene) = state.scenes.last_mut() {
            scene.last = index;
            scene.draws += 1;
            scene.issued += issued;
        }
        state.current = index;
        state.class = class;
        state.draws.insert(index, Counts { scale, class, ..Counts::default() });
    });
}

/// What draw `index` samples, for its "frag blend" line.
pub fn note_sampling(index: usize, sampling: String) {
    STATE.with(|state| {
        state.borrow_mut().samplings.insert(index, sampling);
    });
}

/// The vertex colors of `draw` as the Vita looks at them for the
/// constant-color program (core `constant_color`, `color_runs`).
fn colors_of(frame: &Frame, draw: &Draw) -> String {
    use nativeres_core::opaque_source::{color_runs, constant_color};
    if draw.flags & (draw_flags::RAW_VERTICES | draw_flags::CACHED_VERTICES) != 0 || draw.transform != 0 {
        return "raw".into();
    }
    let vertices = &frame.vertices[draw.first_vertex as usize..(draw.first_vertex + draw.vertex_count) as usize];
    let alphas = vertices.iter().fold((255, 0), |(low, high), vertex| ((vertex.color >> 24).min(low), (vertex.color >> 24).max(high)));
    if let Some(color) = constant_color(vertices) {
        return format!("one:{color:08x}");
    }
    let indices: Vec<u16> = frame.draw_indices(draw).collect();
    let flat = indices.chunks_exact(3).all(|t| {
        let [a, b, c] = [t[0], t[1], t[2]].map(|at| vertices.get(at as usize).map(|vertex| vertex.color));
        a == b && b == c
    });
    let runs = color_runs(vertices, &indices).map(|runs| runs.as_slice().len());
    // Runs of triangles of alpha 255 (o) and others (t), with half their boxes' PSP pixels.
    let mut kinds: Vec<(bool, u32, f32)> = Vec::new();
    for t in indices.chunks_exact(3) {
        let corners = [t[0], t[1], t[2]].map(|at| vertices[at as usize]);
        let opaque = corners.iter().all(|corner| corner.color >> 24 == 0xFF);
        let span = |value: fn(&nativeres_core::frame::FrameVertex) -> f32, most: f32| {
            let [a, b, c] = [value(&corners[0]), value(&corners[1]), value(&corners[2])];
            (a.max(b).max(c).min(most) - a.min(b).min(c).max(0.0)).max(0.0)
        };
        let pixels = span(|corner| corner.x, 480.0) * span(|corner| corner.y, 272.0) * 0.5;
        match kinds.last_mut() {
            Some(last) if last.0 == opaque => (last.1, last.2) = (last.1 + 1, last.2 + pixels),
            _ => kinds.push((opaque, 1, pixels)),
        }
    }
    let list: Vec<String> = kinds.iter().take(24).map(|(opaque, count, pixels)| format!("{}{count}/{pixels:.0}", if *opaque { "o" } else { "t" })).collect();
    format!("{}:{}:a{}-{}:{}#{}", if flat { "runs" } else { "mixed" }, runs.unwrap_or(0), alphas.0, alphas.1, kinds.len(), list.join("+"))
}

fn issued_indices(frame: &Frame, draw: &Draw) -> u32 {
    if draw.flags & draw_flags::INDEX_RUNS != 0 && draw.flags & draw_flags::RAW_VERTICES != 0 {
        let runs = &frame.indices()[draw.first_index as usize..(draw.first_index + draw.index_count) as usize];
        if let Some(count) = stitched_strip_count(runs) {
            return count;
        }
    }
    frame.draw_index_count(draw)
}

/// A covered pixel, before the tests: `at_start` depth-tested against the
/// untouched start depth; which test it fails, if any.
pub fn covered(x: usize, y: usize, at_start: bool, depth_fails: bool, stencil_fails: bool) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let state = &mut *state;
        let (index, tile) = (state.current, state.tile_of(x, y));
        let new_tile = state.draw_tiles[tile] != index + 1;
        state.draw_tiles[tile] = index + 1;
        let new_in_scene = !std::mem::replace(&mut state.scene_tiles[tile], true);
        let counts = state.draws.entry(index).or_default();
        counts.fragments += 1;
        counts.at_start += at_start as u32;
        counts.depth_fails += depth_fails as u32;
        counts.stencil_fails += stencil_fails as u32;
        counts.tiles += new_tile as u32;
        counts.new_tiles += new_in_scene as u32;
        // A program that computes depth runs for every covered fragment; one
        // that may drop or blends, for those passing the tests.
        let runs = state.class & COMPUTES_DEPTH != 0 || (state.class & (BLENDED | DISCARDS) != 0 && !depth_fails && !stencil_fails);
        if runs {
            state.needs_below(x, y);
        }
    });
}

/// The fragment last `covered` samples only transparent texels (`clear`),
/// only texels whose alpha fails the alpha test (`four`), and is written.
pub fn texels_seen(at: (usize, usize), clear: bool, four: bool, written: bool) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let state = &mut *state;
        let index = state.current;
        let counts = state.draws.entry(index).or_default();
        counts.clear += clear as u32;
        counts.four += four as u32;
        counts.clear_written += (clear && written) as u32;
        counts.four_written += (four && written) as u32;
        let (triangle, tile) = (state.triangle, state.tile_of(at.0, at.1));
        for entry in [state.open_triangles.entry((index, triangle)).or_default(), state.open_tiles.entry((index, tile)).or_default()] {
            entry.0 += 1;
            entry.1 += !four as u32;
        }
    });
}

/// The fragment last `covered` was dropped by the alpha test.
pub fn alpha_killed() {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let index = state.current;
        state.draws.entry(index).or_default().alpha_kills += 1;
    });
}

/// What the fragment last `written` is before blending (0..255 each).
pub fn source([r, g, b, a]: [u8; 4]) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let index = state.current;
        *state.alphas.entry(index).or_default().entry(a).or_default() += 1;
        let counts = state.draws.entry(index).or_default();
        counts.opaque += (a == 255) as u32;
        counts.see_through += (a == 0) as u32;
        counts.black += (r | g | b == 0) as u32;
        counts.zero_term += ((2 * r.max(g).max(b) as u32 + 1) * (2 * a as u32 + 1) < 1024) as u32;
        for (k, value) in [r, g, b, a].into_iter().enumerate() {
            let value = value as u16 + 1;
            counts.lowest[k] = if counts.lowest[k] == 0 { value } else { counts.lowest[k].min(value) };
            counts.highest[k] = counts.highest[k].max(value);
        }
    });
}

/// The fragment last `written` found the pixel `before` and left `after`.
pub fn left(before: u32, after: u32) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let index = state.current;
        state.draws.entry(index).or_default().unchanged += ((before ^ after) & 0xFF_FFFF == 0) as u32;
    });
}

/// The fragment last `covered` reaches the target.
pub fn written(x: usize, y: usize) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        let state = &mut *state;
        let (index, at) = (state.current, y * WIDTH + x);
        let again = std::mem::replace(&mut state.writers[at], index as u32 + 1) == index as u32 + 1;
        let counts = state.draws.entry(index).or_default();
        counts.written += 1;
        counts.repeats += again as u32;
        if state.class & NO_PROGRAM != 0 {
            return;
        }
        // It waits to be shaded; an opaque one in place of what waited there.
        if state.tags[at] != 0 {
            *state.hides.entry((index, state.tags[at] as usize - 1)).or_default() += 1;
        }
        state.tags[at] = index as u32 + 1;
        state.tags_pixel[at] = index as u32 + 1;
    });
}

/// A triangle of the current draw is rasterized, with these corner fog
/// factors (1 without fog).
pub fn corners_fog(fogs: [f32; 3]) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        state.triangle += 1;
        let current = state.current;
        let counts = state.draws.entry(current).or_default();
        let least = fogs[0].min(fogs[1]).min(fogs[2]) + 1.0;
        if counts.fog_min_plus_one == 0.0 || least < counts.fog_min_plus_one {
            counts.fog_min_plus_one = least;
        }
    });
}

pub fn print(frame: &Frame) {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        state.end_scene();
        let dithered = frame.draws().iter().filter(|draw| draw.flags & draw_flags::DITHER != 0).count();
        println!("frag dither: matrices {:016x?}, {dithered} of {} draws dithered", &frame.dither_matrices[..frame.dither_matrix_count as usize], frame.draws().len());
        for (index, counts) in state.draws.iter() {
            let draw = &frame.draws()[*index];
            let texture = frame.textures().get(draw.texture as usize);
            let address = texture.map_or(0, |texture| texture.address);
            let texels = texture.filter(|_| draw.flags & draw_flags::TEXTURED != 0).map_or(0, |texture| texture.width as u32 * texture.height as u32);
            println!(
                "frag stats: draw {index} fragments {} at_start_depth {} depth_fail {} stencil_fail {} fb {:08x} tex {address:08x} blend {:08x} tests {:x} flags {:x} verts {} idx {} alpha_kill {} written {} opaque {} see_through {} black {} zero_term {} unchanged {} spread {} shaded {} shaded_px {} tiles {} new_tiles {} issue {} texels {texels} scale {} class {} fogmin {:.4} fogon {} stencil {} repeats {} clear {} four {} clear_written {} four_written {}",
                counts.fragments, counts.at_start, counts.depth_fails, counts.stencil_fails,
                draw.framebuffer, draw.blend, draw.tests, draw.flags, draw.vertex_count, draw.index_count,
                counts.alpha_kills, counts.written, counts.opaque, counts.see_through, counts.black, counts.zero_term, counts.unchanged, (0..4).map(|k| counts.highest[k] - counts.lowest[k]).max().unwrap_or(0), counts.shaded, counts.shaded_pixel, counts.tiles, counts.new_tiles, issued_indices(frame, draw), counts.scale, counts.class,
                counts.fog_min_plus_one - 1.0, (draw.flags & draw_flags::FOG != 0) as u8,
                frame.stencil_state_of(draw).map_or("-".to_string(), |state| format!("{:?}>{:?}", state.test(), state.write()).replace(' ', "")),
                counts.repeats, counts.clear, counts.four, counts.clear_written, counts.four_written
            );
            if counts.four > 0 {
                let open = |of: &BTreeMap<(usize, usize), (u32, u32)>| {
                    let own: Vec<_> = of.range((*index, 0)..(*index + 1, 0)).map(|(_, entry)| *entry).collect();
                    let left: Vec<_> = own.iter().filter(|entry| entry.1 > 0).collect();
                    format!("{} of {} with {} fragments", left.len(), own.len(), left.iter().map(|entry| entry.0).sum::<u32>())
                };
                println!("frag open: draw {index} not all four failing: triangles {}; tiles {}", open(&state.open_triangles), open(&state.open_tiles));
            }
            let mut alphas: Vec<(u32, u8)> = state.alphas.get(index).into_iter().flatten().map(|(&alpha, &count)| (count, alpha)).collect();
            alphas.sort_unstable_by(|a, b| b.cmp(a));
            let list: Vec<String> = alphas.iter().take(8).map(|(count, alpha)| format!("{alpha}:{count}")).collect();
            println!(
                "frag blend: draw {index} blend {:03x} textured {} written {} alphas {} kinds {} colors {} {}",
                draw.blend & 0x7FF,
                (draw.flags & draw_flags::TEXTURED != 0) as u8,
                counts.written,
                if list.is_empty() { "-".to_string() } else { list.join(",") },
                alphas.len(),
                colors_of(frame, draw),
                state.samplings.get(index).map_or("", |sampling| sampling.as_str())
            );
            if std::env::var_os("REPLAY_FOG_PROOF").is_some() {
                fog_proof(frame, *index, draw);
            }
        }
        let mut meshes: HashMap<Vec<[u32; 3]>, usize> = HashMap::new();
        for (index, draw) in frame.draws().iter().enumerate() {
            if draw.transform == 0 && draw.flags & draw_flags::RAW_VERTICES == 0 {
                continue;
            }
            let places: Vec<_> = frame.screen_corners(draw).map(|corner| [corner.x.to_bits(), corner.y.to_bits(), corner.z.to_bits()]).collect();
            if places.is_empty() {
                continue;
            }
            if let Some(before) = meshes.insert(places, index) {
                println!("frag again: draw {index} = draw {before}");
            }
        }
        for ((by, hidden), count) in state.hides.iter() {
            println!("frag hides: draw {by} over {hidden} {count}");
        }
        for (number, scene) in state.scenes.iter().enumerate() {
            println!(
                "frag scene: {number} fb {:08x} draws {}-{} drawn {} issue {} tiles {} of {} scale {}",
                scene.framebuffer, scene.first, scene.last, scene.draws, scene.issued, scene.tiles, scene.all_tiles, scene.scale
            );
        }
    });
}

/// REPLAY_FOG_PROOF=1 (with REPLAY_FRAG_STATS=1): per raw draw with fog,
/// the per-draw proof that its fog step changes nothing (core `fog_proof`:
/// from the position format's range, else from its used vertices'
/// positions) against the exact per-vertex factors of the raw path
/// (`raw_vertex`: every used vertex cut to 255). A draw the proof accepts
/// with a vertex below 255 is a mismatch (`fog proof mismatch`).
fn fog_proof(frame: &Frame, index: usize, draw: &Draw) {
    use nativeres_core::fog_proof::{clip_rows, fog_is_identity, format_view_z, used_view_z, view_z_row};
    use nativeres_core::opaque_source::raw_vertex_span;
    use nativeres_core::raw_blocks;
    use nativeres_core::raw_vertex::decode_raw;
    use nativeres_core::transform::ge_fog_factor;
    use nativeres_core::vertex::VertexFormat;
    if draw.flags & draw_flags::FOG == 0 {
        return;
    }
    let Some((transform, camera)) = frame.raw_transform_of(draw) else { return };
    if camera.fog[0] == 0.0 {
        return;
    }
    let format = VertexFormat(draw.vertex_format);
    let layout = format.layout();
    let bones = frame.bones_of(draw);
    let bytes = frame.raw_bytes();
    let stride = layout.size as usize;
    // Exact: every used vertex's factor as the raw path cuts it.
    let (mut least, mut used) = (f32::MAX, 0u32);
    for vertex in frame.draw_indices(draw) {
        let offset = draw.first_vertex as usize + vertex as usize * stride;
        let Some(fields) = decode_raw(bytes, offset, format, &layout) else { continue };
        let (model, _) = raw_blocks::model_space(format, bones, fields.position, &fields.weights, fields.normal);
        let (_, view_z) = raw_blocks::clip_position(transform, camera, model);
        least = least.min(ge_fog_factor((view_z * camera.fog[0] + camera.fog[1]) * camera.fog[2]));
        used += 1;
    }
    let exact = used > 0 && least >= 255.0 / 256.0;
    // The proof.
    let row = view_z_row(transform, camera);
    let by_format = format_view_z(format, &row, bones).is_some_and(|range| fog_is_identity(camera, range));
    let mut read = None;
    if !by_format && format.0 >> 7 & 3 == 3 && bones.is_empty() && !format.is_through() && format.morph_count() == 1 {
        if let (Some(stored), Some((first, end))) = (frame.stored_indices(draw), raw_vertex_span(frame, draw)) {
            let mut seen = vec![0u32; ((end - first) as usize).div_ceil(32)];
            let at = layout.position_offset as usize;
            let load = |vertex: u32| -> Option<[u32; 3]> {
                let start = draw.first_vertex as usize + vertex as usize * stride + at;
                let field = bytes.get(start..start + 12)?;
                Some([0, 4, 8].map(|k| u32::from_le_bytes(field[k..k + 4].try_into().unwrap())))
            };
            let runs = draw.flags & draw_flags::INDEX_RUNS != 0;
            read = used_view_z(stored, runs, (first, end), &mut seen, (&row, &clip_rows(transform, camera)), load);
        }
    }
    let by_read = read.is_some_and(|extent| fog_is_identity(camera, (extent.low, extent.high)));
    // Density: the span, and the 128-byte blocks (from the span's start) holding a used vertex.
    let (span, blocks) = match raw_vertex_span(frame, draw) {
        Some((first, end)) => {
            let mut touched = std::collections::BTreeSet::new();
            for vertex in frame.draw_indices(draw) {
                let start = (vertex as usize - first as usize) * stride;
                touched.insert(start / 128);
                touched.insert((start + stride - 1) / 128);
            }
            (end - first, touched.len())
        }
        None => (0, 0),
    };
    let proven = by_format || by_read;
    println!(
        "fog proof: draw {index} fmt {:x} bones {} used {used} span {span} blocks128 {blocks} least_factor {least:.4} exact {} by_format {} by_read {} read {} area {:.3}",
        draw.vertex_format,
        bones.len() / 12,
        exact as u8,
        by_format as u8,
        by_read as u8,
        read.map_or(0, |extent| extent.read),
        read.map_or(0.0, |extent| extent.area),
    );
    if proven && !exact {
        println!("fog proof mismatch: draw {index}");
    }
}
