//! Replays one PSP frame dumped on the Vita and renders it on the PC.
//!
//!     replay <dump.bin> <out.png> [--trace]
//!     replay <dump.bin> --bench <runs> [walk|stats|produce|full]
//!
//! 3D draws are transformed the way the Vita does it, by default on the
//! GPU (`frame::GpuTransform`, here `GpuTransform::to_screen`); with
//! `--cpu-transform` (or `NATIVERES_CPU_TRANSFORM=1`) the capture
//! transforms every vertex itself, as before. Both give the same picture.
//!
//! Draws for the GPU transform go through a vertex cache as on the Vita
//! (`--no-cache` or `NATIVERES_NO_CACHE=1`: none; `--raw` or
//! `NATIVERES_RAW=1`: 3D runs as raw PSP vertices, `raw_arena`). With `--twice` the frame is replayed a second
//! time with the cache already filled, and that second frame is drawn.
//! `--gather`: indexed raw draws gather their vertices (the old way).
//!
//! With `--trace`, prints the GE state of every draw (texture function,
//! blending, tests, ...), to explain differences.
//!
//! If the dump contains the original picture, also writes
//! `<out>-original.png` (enlarged 2x) and `<out>-diff.png` (differences
//! amplified, black = identical), and prints the average difference per
//! screen region. `--reference-vram`: compared with the shown framebuffer
//! in the dump's memory instead (Sony's own picture of the dumped frame,
//! where the dump holds it). `--box=x,y,w,h` (PSP pixels, repeatable):
//! also prints the difference in that box at 480x272, our picture averaged
//! 2x2 (mean absolute difference and signed bias per channel).
//!
//! `--ge-filter`: every textured draw filters as the GE
//! (measuring).
//!
//! Runs the same `nativeres-core` code as the Vita: restores the capture
//! state from the start of the frame, feeds the frame's events through
//! `Capture`, then draws the resulting frame description with a small
//! software renderer that imitates what the Vita side does (its GPU
//! shaders, alpha blending, 2x scale). Differences between this image and a
//! Vita screenshot point at the Vita-specific code; wrong content in both
//! points at the core.

mod compare;
mod dump_file;
mod early_check;
mod frag_stats;
mod plane_check;
mod png;
mod raster;
mod sublists;
mod trace;

use std::process::ExitCode;

use nativeres_core::bench::{self, Mode};
use nativeres_core::block_cache::{BlockCache, BlockStore, CAPTURE_BLOCKS};
use nativeres_core::capture::{Capture, Event};
use nativeres_core::dump::DumpView;
use nativeres_core::frame::{Frame, FrameVertex};

use nativeres_core::vertex_cache::{VertexCache, ARENA_VERTICES};
use nativeres_core::report;
use nativeres_core::snapshot::Reader;

use dump_file::DumpFile;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let trace = args.iter().any(|arg| arg == "--trace");
    // `--slope-mip`: setting `slopemip=1` (core `texture::SLOPE_MIP`): draws
    // in the GE's slope level mode sample the level the PSP picks per pixel.
    if args.iter().any(|arg| arg == "--slope-mip") {
        nativeres_core::texture::SLOPE_MIP.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-lines`: points and lines left out, as before 2026-12-05 (core
    // `line::LINES`, debug `lines 0`).
    if args.iter().any(|arg| arg == "--no-lines") {
        nativeres_core::line::LINES.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-line-range`: 3D lines and points with a vertex off the GE's
    // screen range drawn anyway, as before 2026-12-07 (core
    // `line::SCREEN_RANGE`, debug `linerange 0`).
    if args.iter().any(|arg| arg == "--no-line-range") {
        nativeres_core::line::SCREEN_RANGE.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-raw-texgen`: every texgen draw on the CPU route, as before
    // 2026-12-10 (core `transform::RAW_TEXGEN`, debug `rawtexgen 0`).
    if args.iter().any(|arg| arg == "--no-raw-texgen") {
        nativeres_core::transform::RAW_TEXGEN.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-normal-texgen`: texgen from the normal on the CPU route, as before
    // 2026-12-16 (core `transform::RAW_TEXGEN_NORMAL`, debug `normaltexgen 0`).
    if args.iter().any(|arg| arg == "--no-normal-texgen") {
        nativeres_core::transform::RAW_TEXGEN_NORMAL.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-curves`: BEZIER / SPLINE commands left out, as before 2026-11-28
    // (core `patch::CURVES`, debug `curves 0`).
    if args.iter().any(|arg| arg == "--no-curves") {
        nativeres_core::patch::CURVES.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--curve-budget=<units>`: the frame's curve tessellation budget (core
    // `patch::BUDGET`, debug `curvebudget`; 0 = no limit).
    if let Some(units) = args.iter().find_map(|arg| arg.strip_prefix("--curve-budget=")).and_then(|units| units.parse().ok()) {
        nativeres_core::patch::BUDGET.store(units, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-shared-corners`: a curve tile's vertices made once per corner, as
    // before 2026-11-29 (core `patch::SHARED_CORNERS`, debug `curvecorners 0`).
    if args.iter().any(|arg| arg == "--no-shared-corners") {
        nativeres_core::patch::SHARED_CORNERS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--curve-split=<0|1|2>`: which thread tessellates curves (core
    // `patch::SPLIT`, debug `curvesplit`); the replay has no recorder thread,
    // so 1 keeps them on the walk and 2 queues them all as curve jobs.
    if let Some(mode) = args.iter().find_map(|arg| arg.strip_prefix("--curve-split=")).and_then(|mode| mode.parse().ok()) {
        nativeres_core::patch::SPLIT.store(mode, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-raw-curve-tiles`: curve jobs' tiles transformed and lit on the
    // CPU (core `patch::RAW_TILES`, debug `curverawtiles 0`); curve jobs need
    // `--curve-split=2`.
    if args.iter().any(|arg| arg == "--no-raw-curve-tiles") {
        nativeres_core::patch::RAW_TILES.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-curve-memo`: every curve job tessellated, none copied from an
    // earlier job's room (core `patch::MEMO`, debug `curvememo 0`); the
    // replay sends curves to jobs only with `--curve-split=2`.
    if args.iter().any(|arg| arg == "--no-curve-memo") {
        nativeres_core::patch::MEMO.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--walk-raw-curves` / `--no-walk-raw-curves`: the curves the walk
    // tessellates go raw, written into their room there (core
    // `patch::WALK_RAW` 2 / 0, debug `curvewalkraw`); by default only with a
    // recorder thread (not the replay's).
    if args.iter().any(|arg| arg == "--walk-raw-curves") {
        nativeres_core::patch::WALK_RAW.store(2, std::sync::atomic::Ordering::Relaxed);
    }
    if args.iter().any(|arg| arg == "--no-walk-raw-curves") {
        nativeres_core::patch::WALK_RAW.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-curve-carry`: a curve tile's first row evaluated again, not
    // taken from the tile above (core `patch::CARRY_ROWS`, debug `curvecarry 0`).
    if args.iter().any(|arg| arg == "--no-curve-carry") {
        nativeres_core::patch::CARRY_ROWS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-curve-neon`: curves evaluated along u without NEON (core
    // `patch::NEON_EVAL`, debug `curveneon 0`; only ARM builds use NEON).
    if args.iter().any(|arg| arg == "--no-curve-neon") {
        nativeres_core::patch::NEON_EVAL.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-texgen-q`: projective texgens divide per corner, as before
    // 2026-11-29 (core `transform::PROJECTIVE_PER_PIXEL`, debug `texgenq 0`).
    if args.iter().any(|arg| arg == "--no-texgen-q") {
        nativeres_core::transform::PROJECTIVE_PER_PIXEL.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-texel-grid`: draws on the texel grid keep their bilinear filter,
    // as before 2026-11-28 (core `texel_grid::TEXEL_GRID`, debug `texelgrid 0`).
    if args.iter().any(|arg| arg == "--no-texel-grid") {
        nativeres_core::texel_grid::TEXEL_GRID.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-vertex-fog`: each vertex's fog factor as it is, clamped only per
    // pixel, as before 2026-12-05 (core `transform::FOG_8BIT`, debug
    // `vertexfog 0`; the GE cuts it to 8 bits per vertex).
    if args.iter().any(|arg| arg == "--no-vertex-fog") {
        nativeres_core::transform::FOG_8BIT.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-draw-dither`: every draw dithered with the frame's last matrix, as
    // before 2026-12-23 (core `frame::DITHER_PER_DRAW`).
    if args.iter().any(|arg| arg == "--no-draw-dither") {
        nativeres_core::frame::DITHER_PER_DRAW.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-written-depth`: those that write depth keep one of their own, as
    // before 2026-12-22 (core `offscreen::WRITTEN_DEPTH`).
    if args.iter().any(|arg| arg == "--no-written-depth") {
        nativeres_core::offscreen::WRITTEN_DEPTH.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-shared-depth`: off-screen runs that share the screen's depth
    // buffer test a depth of their own, as before 2026-12-10 (core
    // `offscreen::SHARED_DEPTH`).
    if args.iter().any(|arg| arg == "--no-shared-depth") {
        nativeres_core::offscreen::SHARED_DEPTH.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-stencil-marks`: colour-keeping draws that mark the stencil left
    // out, tests beside other ops not done, as before 2026-12-19 (core
    // `blend::STENCIL_MARKS`, debug `stencilmarks 0`).
    if args.iter().any(|arg| arg == "--no-stencil-marks") {
        nativeres_core::blend::STENCIL_MARKS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-wide-stencil`: normal and additive blends into 8-bit targets
    // that write a stencil value without a test blended as GXM does, as
    // before 2026-12-05 (core `frame::WIDE_STENCIL_WRITE`, debug
    // `widestencil 0`).
    if args.iter().any(|arg| arg == "--no-wide-stencil") {
        nativeres_core::frame::WIDE_STENCIL_WRITE.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-ge-pause`: a FINISH after a PAUSE signal ends its list, as
    // before 2026-12-05 (core `display_list::GE_PAUSE`, debug `gepause 0`).
    if args.iter().any(|arg| arg == "--no-ge-pause") {
        nativeres_core::display_list::GE_PAUSE.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-pause-walk`: a walk that reaches a GE PAUSE waits there and the
    // flip walks on, as before 2026-12-10 (core
    // `capture::WALK_ON_AT_PAUSE`, debug `pausewalk 0`).
    if args.iter().any(|arg| arg == "--no-pause-walk") {
        nativeres_core::capture::WALK_ON_AT_PAUSE.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-depth-carry`: every frame's screen starts at depth 1, as before
    // 2026-12-09 (core `depth_carry::DEPTH_CARRY`, debug `depthcarry 0`).
    if args.iter().any(|arg| arg == "--no-depth-carry") {
        nativeres_core::depth_carry::DEPTH_CARRY.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-raw-colored`: untextured 3D draws on the CPU route, as before
    // 2026-12-21 (core `recorder::RAW_UNTEXTURED`, debug `rawcolored 0`).
    if args.iter().any(|arg| arg == "--no-raw-colored") {
        nativeres_core::recorder::RAW_UNTEXTURED.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-lit-replace`, `--no-skinned-texgen`: as before 2026-12-21 (core
    // `recorder::LIT_REPLACE_RAW`, `transform::TEXGEN_SKINNED`; debug
    // `litreplace 0`, `skinnedtexgen 0`).
    if args.iter().any(|arg| arg == "--no-lit-replace") {
        nativeres_core::recorder::LIT_REPLACE_RAW.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    if args.iter().any(|arg| arg == "--no-skinned-texgen") {
        nativeres_core::transform::TEXGEN_SKINNED.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-drawn-shown`: a frame's picture is always its closing flip's
    // buffer, as before 2026-12-20 (core `drawn_while_shown`, debug
    // `drawnshown 0`).
    if args.iter().any(|arg| arg == "--no-drawn-shown") {
        nativeres_core::drawn_while_shown::DRAWN_WHILE_SHOWN.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-copy-back`: the run the game copies to RAM drawn into its
    // framebuffer, the copy's RAM bytes as the texture, as before 2026-12-09
    // (core `copy_back::COPY_BACK`, debug `copyback 0`).
    if args.iter().any(|arg| arg == "--no-copy-back") {
        nativeres_core::copy_back::COPY_BACK.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-triangle-rows`: a tall texture's frame kept by its top rows only
    // for CPU draws with V clamped, triangles bounded by their corners, as
    // before 2026-12-11 (core `texture_cache::TRIANGLE_ROWS`, debug
    // `trianglerows 0`); the replay's `top rows:` lines.
    if args.iter().any(|arg| arg == "--no-triangle-rows") {
        nativeres_core::texture_cache::TRIANGLE_ROWS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-logic-ops`: draws with a logic op drawn as their blend alone, as
    // before 2026-12-05 (core `blend::LOGIC_OPS`, debug `logicops 0`).
    if args.iter().any(|arg| arg == "--no-logic-ops") {
        nativeres_core::blend::LOGIC_OPS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-texel-snap`: every triangle on the texel grid takes the nearest
    // texel, also where the GE samples off its centre (core
    // `texel_grid::TEXEL_SNAP`, debug `texelsnap 0`).
    if args.iter().any(|arg| arg == "--no-texel-snap") {
        nativeres_core::texel_grid::TEXEL_SNAP.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-raw-layers`: raw layers facing the screen in perspective are not
    // on the texel grid (core `texel_grid::RAW_LAYERS`, debug `rawlayers 0`).
    if args.iter().any(|arg| arg == "--no-raw-layers") {
        nativeres_core::texel_grid::RAW_LAYERS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-uv-centre`: draws a hair off one texel per pixel keep their own
    // filter, as before 2026-12-10 (core `texel_grid::UV_CENTRE`, debug
    // `uvcentre 0`).
    if args.iter().any(|arg| arg == "--no-uv-centre") {
        nativeres_core::texel_grid::UV_CENTRE.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-stretched-edges`: tiles stretched along one axis keep their own
    // filter, as before 2026-12-12 (core `texel_grid::STRETCHED`, debug
    // `stretchedges 0`).
    if args.iter().any(|arg| arg == "--no-stretched-edges") {
        nativeres_core::texel_grid::STRETCHED.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-whole-sprites`: big draws of whole sprites sampled at the PSP
    // pixel's centre, as before 2026-12-19 (core
    // `texel_grid::WHOLE_SPRITES`, debug `wholesprites 0`).
    if args.iter().any(|arg| arg == "--no-whole-sprites") {
        nativeres_core::texel_grid::WHOLE_SPRITES.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-line-tiles`: window frames all at the PSP pixel's centre, as
    // before 2026-12-20 (core `line_tiles::LINE_TILES`, debug `linetiles 0`).
    if args.iter().any(|arg| arg == "--no-line-tiles") {
        nativeres_core::texel_grid::line_tiles::LINE_TILES.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-texel-turns`: nearest quads that show one texel after the other
    // keep their own corners, as before 2026-12-19 (core
    // `texel_grid::TEXEL_TURNS`, debug `texelturns 0`).
    if args.iter().any(|arg| arg == "--no-texel-turns") {
        nativeres_core::texel_grid::TEXEL_TURNS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-quick-turns`: every corner of them by `turn` (core
    // `texel_turns::QUICK_TURNS`, debug `quickturns 0`).
    if args.iter().any(|arg| arg == "--no-quick-turns") {
        nativeres_core::texel_turns::QUICK_TURNS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-pixel-edges`: their triangles cover the 2x pixels of their own
    // edges, as before 2026-12-11 (core `texel_grid::PIXEL_EDGES`, debug
    // `pixeledges 0`).
    if args.iter().any(|arg| arg == "--no-pixel-edges") {
        nativeres_core::texel_grid::PIXEL_EDGES.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-near-cut`: triangles the near plane cuts split from their first
    // corner, no piece thrown away, as before 2026-12-12 (core
    // `near_cut::NEAR_CUT`, debug `nearcut 0`).
    if args.iter().any(|arg| arg == "--no-near-cut") {
        nativeres_core::near_cut::NEAR_CUT.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--plane-flat-depth`: a triangle with one depth at its corners takes
    // its plane's depth per pixel, as before 2026-12-18 (`raster::FLAT_DEPTH`).
    if args.iter().any(|arg| arg == "--plane-flat-depth") {
        raster::FLAT_DEPTH.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--poison-left-out`: textures the Vita doesn't ask the PSP plugin to
    // copy (it has render targets for them) are noise.
    if args.iter().any(|arg| arg == "--poison-left-out") {
        raster::POISON_LEFT_OUT.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-sprite-loss`: added sprites keep the texture unit's alpha, as before
    // 2026-12-18 (core `SPRITE_FILTER_LOSS`, debug `spriteprogram 0`).
    if args.iter().any(|arg| arg == "--no-sprite-loss") {
        raster::SPRITE_LOSS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_LIGHTS=0: lit draws with their vertex colours as they are
    // (`lighting::LIGHTS_ON` off), for comparing costs.
    if std::env::var("NATIVERES_LIGHTS").is_ok_and(|value| value == "0") {
        nativeres_core::lighting::LIGHTS_ON.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_THROUGH_CORNERS=0: a through-mode vertex made for every
    // triangle again (`recorder::THROUGH_CORNERS`, same frames).
    if std::env::var("NATIVERES_THROUGH_CORNERS").is_ok_and(|value| value == "0") {
        nativeres_core::recorder::THROUGH_CORNERS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_THROUGH_RUNS=0: through-mode PRIMs vertex by vertex
    // (`recorder::THROUGH_RUNS`, same frames).
    if std::env::var("NATIVERES_THROUGH_RUNS").is_ok_and(|value| value == "0") {
        nativeres_core::recorder::THROUGH_RUNS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_JOIN_STRIPS=0: untextured 2D strips that only cut a rectangle
    // into pieces stay in pieces (core `join_strips`, same picture).
    if std::env::var("NATIVERES_JOIN_STRIPS").is_ok_and(|value| value == "0") {
        nativeres_core::join_strips::JOIN_STRIPS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_THROUGH_BATCH=0: a job for every through-mode PRIM
    // (`recorder::THROUGH_BATCHES`, same frames).
    if std::env::var("NATIVERES_THROUGH_BATCH").is_ok_and(|value| value == "0") {
        nativeres_core::recorder::THROUGH_BATCHES.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_TEXGEN_CALLS=0: a job's texgen draws one by one, as before
    // (`recorder::TEXGEN_CALLS`, same frames).
    if std::env::var("NATIVERES_TEXGEN_CALLS").is_ok_and(|value| value == "0") {
        nativeres_core::recorder::TEXGEN_CALLS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_TEXGEN_RUNS=0: texgen draws vertex by vertex as before, 2:
    // both ways and compared (`recorder::TEXGEN_RUNS`; --bench prints the
    // counts); the frames must be the same.
    if let Some(mode) = std::env::var("NATIVERES_TEXGEN_RUNS").ok().and_then(|value| value.parse::<u8>().ok()) {
        nativeres_core::recorder::TEXGEN_RUNS.store(mode, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_LONG_RUNS=0: long PRIMs decoded corner by corner as before
    // (`recorder::LONG_RUNS`); the frames must be the same.
    if std::env::var("NATIVERES_LONG_RUNS").is_ok_and(|value| value == "0") {
        nativeres_core::recorder::LONG_RUNS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_LIT_ONCE=0: bare positions lit one by one as before
    // (`recorder::LIT_ONCE`); the frames must be the same.
    if std::env::var("NATIVERES_LIT_ONCE").is_ok_and(|value| value == "0") {
        nativeres_core::recorder::LIT_ONCE.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_LIST_MEMO=1: lists called again in a frame taken from their
    // first call, 2: walked and compared (`list_memo::MODE`; on the Vita in
    // the games of `game_quirks::repeated_lists`); the pictures must be the
    // same.
    if let Some(mode) = std::env::var("NATIVERES_LIST_MEMO").ok().and_then(|value| value.parse::<u32>().ok()) {
        nativeres_core::list_memo::MODE.store(mode, std::sync::atomic::Ordering::Relaxed);
        nativeres_core::list_memo::WANTED.store(mode != 0, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_CYCLES=<mask>: the core's cycle parts (`cycles::MEASURED`,
    // bit = part; 0 = all) timed with the PC's time stamp counter, printed
    // per frame after --bench (x86 cycles: they only locate, the Vita judges).
    if let Some(mask) = std::env::var("NATIVERES_CYCLES").ok().and_then(|value| value.parse::<u32>().ok()) {
        fn tsc() -> u32 {
            #[cfg(target_arch = "x86_64")]
            // Safe: reads the time stamp counter.
            return unsafe { core::arch::x86_64::_rdtsc() } as u32;
            #[cfg(not(target_arch = "x86_64"))]
            return 0;
        }
        nativeres_core::cycles::set_clock(Some(tsc));
        let mask = if mask == 0 { nativeres_core::cycles::ALL_PARTS } else { mask };
        nativeres_core::cycles::MEASURED.store(mask, std::sync::atomic::Ordering::Relaxed);
    }
    // NATIVERES_EXPERIMENT=<mask>: the debug server's `benchexp` bits
    // (`bench::EXPERIMENT`), for A/Bs of the same frame.
    if let Some(mask) = std::env::var("NATIVERES_EXPERIMENT").ok().and_then(|value| value.parse::<u32>().ok()) {
        nativeres_core::bench::EXPERIMENT.store(mask, std::sync::atomic::Ordering::Relaxed);
    }
    if args.iter().any(|arg| arg == "--sublists") {
        return match print_sublists(&args[1]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("error: {message}");
                ExitCode::FAILURE
            }
        };
    }
    if let Some(at) = args.iter().position(|arg| arg == "--bench") {
        let runs = args.get(at + 1).and_then(|runs| runs.parse().ok()).unwrap_or(100);
        let only = args.get(at + 2).map(String::as_str);
        return match bench(&args[1], runs, only) {
            Ok(()) => ExitCode::SUCCESS,
            Err(message) => {
                eprintln!("error: {message}");
                ExitCode::FAILURE
            }
        };
    }
    let paths: Vec<&String> = args.iter().skip(1).filter(|arg| !arg.starts_with("--")).collect();
    if paths.len() != 2 {
        eprintln!("usage: replay <dump.bin> <out.png> [--trace]");
        return ExitCode::FAILURE;
    }
    match run(paths[0], paths[1], trace) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Whether the draw stream's copier copies the vertex memory (as the Vita's
/// copy thread, here in this thread): `--copier` or NATIVERES_COPIER set.
fn copier() -> bool {
    std::env::args().any(|arg| arg == "--copier") || std::env::var("NATIVERES_COPIER").is_ok()
}

/// Whether 3D draws are left to the GPU transform (see the module comment).
fn gpu_transform() -> bool {
    !std::env::args().any(|arg| arg == "--cpu-transform") && std::env::var("NATIVERES_CPU_TRANSFORM").is_err()
}

/// A vertex cache (`nativeres_core::vertex_cache`) for the session, unless
/// `--no-cache`.
fn new_vertex_cache() -> Option<&'static mut VertexCache> {
    if std::env::args().any(|arg| arg == "--no-cache") || std::env::var("NATIVERES_NO_CACHE").is_ok() {
        return None;
    }
    let arena = Box::leak(vec![FrameVertex::default(); ARENA_VERTICES].into_boxed_slice());
    let cache = Box::leak(Box::new(VertexCache::new(arena)));
    // Raw PSP vertices for the GPU (`--raw` or NATIVERES_RAW=1, as on the
    // Vita by default): a raw arena as big as the Vita's. Without: the old
    // path (the regression hashes are the old path's).
    let raw = std::env::args().any(|arg| arg == "--raw") || std::env::var("NATIVERES_RAW").is_ok_and(|value| value == "1");
    nativeres_core::raw_arena::ENABLED.store(raw, std::sync::atomic::Ordering::Relaxed);
    nativeres_core::raw_arena::SPRITES.store(raw, std::sync::atomic::Ordering::Relaxed);
    // `--gather`: indexed raw draws gather each corner's vertex, as before
    // their indices were kept (`raw_arena::INDEXED_DRAWS`).
    let gather = std::env::args().any(|arg| arg == "--gather");
    nativeres_core::raw_arena::INDEXED_DRAWS.store(!gather, std::sync::atomic::Ordering::Relaxed);
    // NATIVERES_POINT_LIGHTS=0: point-lit draws lit on the CPU, as before
    // 2026-11-22 (`lighting::POINT_LIGHTS_GPU`, on by default as on the Vita).
    let point_lights = std::env::var("NATIVERES_POINT_LIGHTS").map_or(true, |value| value != "0");
    nativeres_core::lighting::POINT_LIGHTS_GPU.store(point_lights, std::sync::atomic::Ordering::Relaxed);
    // `--float-light`: directional lights in float, as before
    // 2026-12-11 (`lighting::GE_DIRECTIONAL_LIGHTING`).
    if std::env::args().any(|arg| arg == "--float-light") {
        nativeres_core::lighting::GE_DIRECTIONAL_LIGHTING.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--fold-specular` (or REPLAY_FOLD_SPECULAR=1): a GPU-lit draw's
    // separate specular colour folded into its vertex colour before
    // texturing, as the replay did before 2026-12-11 (the Vita's programs
    // add it after texturing).
    if std::env::args().any(|arg| arg == "--fold-specular") || std::env::var_os("REPLAY_FOLD_SPECULAR").is_some() {
        raster::SEPARATE_SPECULAR.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--float-blend16` (or REPLAY_FLOAT_BLEND16=1): blends into 16-bit
    // targets in floats, as the replay did before 2026-12-11 (the Vita's
    // frame-read programs blend them with the GE's terms).
    // `--round-plain`: untextured gradients rounded, as before 2026-12-19
    // (raster `WHOLE_PLAIN_COLORS`).
    if std::env::args().any(|arg| arg == "--round-plain") {
        raster::WHOLE_PLAIN_COLORS.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--no-cutout-sources`, `--no-flat-sources`, `--no-plain-colors`: blends
    // without a frame read and one-color panels as before (the same picture).
    for (name, switch) in [
        ("--no-cutout-sources", &nativeres_core::opaque_source::CUTOUT_SOURCES),
        ("--no-flat-sources", &nativeres_core::flat_color::FLAT_SOURCES),
        ("--no-plain-colors", &nativeres_core::flat_color::PLAIN_COLORS),
    ] {
        if std::env::args().any(|arg| arg == name) {
            switch.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
    // `--exact-blends`: 8-bit targets blend as the GE in every frame (core
    // `game_quirks::exact_blends`; raster `EXACT_BLENDS`).
    if std::env::args().any(|arg| arg == "--exact-blends") {
        raster::EXACT_BLENDS.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if std::env::args().any(|arg| arg == "--float-blend16") || std::env::var_os("REPLAY_FLOAT_BLEND16").is_some() {
        raster::SIXTEEN_BIT_GE_BLEND.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--ge-positions`: transformed corners on the GE's 1/16 pixel grid, off
    // the sample lines (core ge_math `GE_POSITIONS`), and the texel rules
    // (core ge_grid `TEXEL_CUT`, `NEAREST_TIE_RULE`, `CENTRE_TEXELS`; also
    // REPLAY_GE_POSITIONS=1).
    if std::env::args().any(|arg| arg == "--ge-positions") || std::env::var_os("REPLAY_GE_POSITIONS").is_some() {
        nativeres_core::ge_math::GE_POSITIONS.store(
            nativeres_core::ge_math::positions::GRID | nativeres_core::ge_math::positions::SAMPLE_LINES,
            std::sync::atomic::Ordering::Relaxed,
        );
        for rule in [&nativeres_core::ge_grid::TEXEL_CUT, &nativeres_core::ge_grid::NEAREST_TIE_RULE, &nativeres_core::ge_grid::CENTRE_TEXELS] {
            rule.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    // `--no-ge-grid`, `--no-sample-lines`: the position rules one by one
    // (debug `gepositions`); REPLAY_EXACT_SAMPLE_LINES=1: the samples on an
    // edge by the GE's rule (raster `SAMPLE_LINES`), not moved off.
    for (flag, bit) in [("--no-ge-grid", nativeres_core::ge_math::positions::GRID), ("--no-sample-lines", nativeres_core::ge_math::positions::SAMPLE_LINES)] {
        if std::env::args().any(|arg| arg == flag) {
            nativeres_core::ge_math::GE_POSITIONS.fetch_and(!bit, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if std::env::var_os("REPLAY_EXACT_SAMPLE_LINES").is_some() {
        raster::SAMPLE_LINES.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // REPLAY_TEXEL_CUT=1: the texel cut and the nearest tie on (the model
    // only, no program of the Vita has them); REPLAY_CUT_NEAREST=1: the cut
    // for the nearest filter only.
    if std::env::var_os("REPLAY_TEXEL_CUT").is_some() {
        nativeres_core::ge_grid::TEXEL_CUT.store(true, std::sync::atomic::Ordering::Relaxed);
        nativeres_core::ge_grid::NEAREST_TIE_RULE.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if std::env::var_os("REPLAY_CUT_NEAREST").is_some() {
        nativeres_core::ge_grid::CUT_LINEAR.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // REPLAY_CENTRE_NEAREST=1: the centre texels for the nearest filter only
    // (debug `centrelinear 0`).
    if std::env::var_os("REPLAY_CENTRE_NEAREST").is_some() {
        nativeres_core::ge_grid::CENTRE_LINEAR.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    // `--ge-textures`: the GE's bilinear filter as the Vita has it in the games
    // of core game_quirks `ge_textures` (debug `getextures`).
    if std::env::args().any(|arg| arg == "--ge-textures") {
        nativeres_core::ge_grid::GE_TEXTURES.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // `--texel-shift`, `--no-texel-shift`: the cut as a constant offset of
    // the texture coordinates (core ge_grid `TEXEL_SHIFT`, debug `texelshift`).
    for (flag, on) in [("--texel-shift", true), ("--no-texel-shift", false)] {
        if std::env::args().any(|arg| arg == flag) {
            nativeres_core::ge_grid::TEXEL_SHIFT.store(on, std::sync::atomic::Ordering::Relaxed);
        }
    }
    // `--centre-texels`: the centre texels alone (off in every game; debug `centretexels 1`).
    if std::env::args().any(|arg| arg == "--centre-texels") {
        nativeres_core::ge_grid::CENTRE_TEXELS.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // The texel rules one by one (debug `texelcut`, `nearesttie`, `centretexels`).
    for (flag, rule) in [
        ("--no-texel-cut", &nativeres_core::ge_grid::TEXEL_CUT),
        ("--no-nearest-tie", &nativeres_core::ge_grid::NEAREST_TIE_RULE),
        ("--no-centre-texels", &nativeres_core::ge_grid::CENTRE_TEXELS),
    ] {
        if std::env::args().any(|arg| arg == flag) {
            rule.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
    // Like the Vita once its alpha-test program exists: textured draws are
    // alpha-tested in the shader (this rasterizer tests every draw).
    // NATIVERES_BLEND_ALPHA_TEST=1: blending stands in as before (A/B).
    let shader_alpha_test = std::env::var("NATIVERES_BLEND_ALPHA_TEST").is_err();
    nativeres_core::blend::ALPHA_TEST_IN_SHADER.store(shader_alpha_test, std::sync::atomic::Ordering::Relaxed);
    // REPLAY_ZERO_COPY=1 (with --copier, which lets runs be read later):
    // big raw runs in main RAM stay there as on the Vita (`raw_arena::
    // ZERO_COPY`), for counting only (REPLAY_OPAQUE_SPANS): this
    // rasterizer doesn't draw such draws.
    if std::env::var_os("REPLAY_ZERO_COPY").is_some() {
        nativeres_core::raw_arena::ZERO_COPY.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if raw {
        cache.set_raw_arena(Box::leak(vec![0u8; RAW_ARENA_BYTES].into_boxed_slice()));
    }
    Some(cache)
}

/// The capture thread's own lists for the raw draws it writes itself
/// (`frame_builder`, as on the Vita), unless `--jobs` (or NATIVERES_JOBS):
/// every draw then goes through the draw stream's job queue, as before.
fn new_direct_lists() -> Option<&'static mut nativeres_core::frame_builder::DirectLists> {
    if std::env::args().any(|arg| arg == "--jobs") || std::env::var("NATIVERES_JOBS").is_ok() {
        return None;
    }
    let layout = std::alloc::Layout::new::<nativeres_core::frame_builder::DirectLists>();
    // Safe: the lists are valid as zero bytes (`DirectLists::init_zeroed`)
    // and the layout is non-zero-sized; kept for the whole run.
    unsafe { Some(&mut *(std::alloc::alloc_zeroed(layout) as *mut nativeres_core::frame_builder::DirectLists)) }
}

/// The memo of lists called again (`list_memo`), if NATIVERES_LIST_MEMO
/// asks for it.
fn new_list_memo() -> Option<&'static mut nativeres_core::list_memo::ListMemo> {
    if !nativeres_core::list_memo::wanted() {
        return None;
    }
    let layout = std::alloc::Layout::new::<nativeres_core::list_memo::ListMemo>();
    // Safe: zeroed memory of the right size, made by `init_zeroed`; kept for
    // the whole run.
    unsafe {
        let place = std::alloc::alloc_zeroed(layout) as *mut nativeres_core::list_memo::ListMemo;
        nativeres_core::list_memo::ListMemo::init_zeroed(place);
        Some(&mut *place)
    }
}

/// The raw arena's size, as the Vita's (nativeres_render.c RAW_ARENA_BYTES).
const RAW_ARENA_BYTES: usize = 6 * 1024 * 1024;


/// An empty frame description on the heap (it is ~2.2 MiB).
fn new_frame() -> Box<Frame> {
    let layout = std::alloc::Layout::new::<Frame>();
    // Safe: Frame consists of integers and floats only, for which all-zero
    // bytes are valid values, and the layout is non-zero-sized.
    unsafe { Box::from_raw(std::alloc::alloc_zeroed(layout) as *mut Frame) }
}

fn run(dump_path: &str, png_path: &str, trace: bool) -> Result<(), String> {
    let bytes = std::fs::read(dump_path).map_err(|error| format!("{dump_path}: {error}"))?;
    let mut dump = DumpFile::parse(&bytes)?;
    println!(
        "dump: {} events, {} memory blocks of 1 KiB",
        dump.events.len(),
        dump.memory.block_count()
    );

    let mut capture = Capture::new();
    capture.set_gpu_transform(gpu_transform());
    capture.set_vertex_cache(new_vertex_cache());
    capture.set_direct_lists(new_direct_lists());
    capture.set_list_memo(new_list_memo());
    // `--copier`: the vertex memory goes through the draw stream's copier
    // (copied before the jobs are recorded, as the Vita's copy_thread.rs).
    if copier() {
        static COPIER: nativeres_core::draw_stream::CopierHooks = nativeres_core::draw_stream::CopierHooks { wake: early_check::copier_wake };
        dump_file::use_for_copier(&dump.memory);
        capture.set_stream_reader(Some(dump_file::COPIER_READER));
        capture.set_stream_copier(Some(&COPIER));
    }

    let mut frame = new_frame();
    early_check::install(&mut capture, &frame);
    let mut stats = None;
    let rounds = if std::env::args().any(|arg| arg == "--twice") { 2 } else { 1 };
    // Traces the round that is drawn (the last).
    let mut tracer = trace::DrawTracer::new(trace);
    let mut silent = trace::DrawTracer::new(false);
    {
        let result = (|| -> Result<(), String> {
            let mut store = Box::new(BlockStore::<CAPTURE_BLOCKS>::new());
            for round in 0..rounds {
                capture
                    .load_state(&mut Reader::new(&dump.snapshot))
                    .ok_or("the dump's capture state can't be restored (other version?)")?;
                // REPLAY_FLIP_BEFORE=<hex>: the framebuffer the flip before the
                // frame showed, for dumps from before it was saved (snapshot
                // version 10, core `drawn_while_shown`).
                if let Some(address) = std::env::var("REPLAY_FLIP_BEFORE").ok().and_then(|text| u32::from_str_radix(text.trim_start_matches("0x"), 16).ok()) {
                    capture.set_flip_before(address);
                }
                frame.clear();
                let tracer = if round + 1 == rounds { &mut tracer } else { &mut silent };
                // REPLAY_QUEUE=1: the lists the dump's frame starts with.
                if round == 0 && std::env::var_os("REPLAY_QUEUE").is_some() {
                    for list in capture.queued_lists() {
                        println!("queued: id {} pc {:08x} stall {:?} paused {} pause_signalled {}", list.id, list.pc, list.stall, list.paused, list.pause_signalled);
                    }
                }
                for &(event_type, args) in &dump.events {
                    let Some(event) = Event::from_ring(event_type, args) else {
                        continue;
                    };
                    // A fresh block cache per event, as on the Vita.
                    let mut memory = BlockCache::new(&mut *store, &dump.memory);
                    if let Some(finished) = capture.handle_traced(event, &mut memory, Some(&mut frame), &mut *tracer) {
                        early_check::frame_done(&frame);
                        stats = Some(finished);
                    }
                }
                if round + 1 == rounds && rounds > 1 {
                    if let Some(stats) = &stats {
                        let cache = stats.cache;
                        println!(
                            "second round: vertex cache {} hits, {} misses, {} stored, {} for the CPU; raw runs {} ({} lit); transforms {}, light sets {}, raw colours {}, bone floats {}",
                            cache.hits, cache.misses, cache.stored, cache.cpu_only, cache.raw_runs, cache.raw_lit,
                            frame.transform_count, frame.light_set_count, frame.raw_colors_count, frame.bone_float_count
                        );
                    }
                }
            }
            Ok(())
        })();
        result?;
    }
    let stats = stats.ok_or("the dump contains no complete frame")?;
    early_check::report();
    if nativeres_core::list_memo::wanted() {
        println!("list memo: {:?}, draws {}", stats.lists, frame.draw_count);
    }
    if stats.approximated_draws > 0 {
        let reasons: Vec<String> = nativeres_core::recorder::approx::NAMES
            .iter()
            .zip(stats.approximated_by_reason)
            .filter(|(_, count)| *count > 0)
            .map(|(name, count)| format!("{name} {count}"))
            .collect();
        println!("approximated: {} ({})", stats.approximated_draws, reasons.join(", "));
    }
    if std::env::args().any(|arg| arg == "--vram") {
        // Textures in VRAM (what the Vita side asks the PSP plugin to copy)
        // and the framebuffers the frame draws into.
        let framebuffers: std::collections::BTreeSet<u32> = frame.draws().iter().map(|draw| draw.framebuffer).collect();
        println!("vram: framebuffers drawn {:08x?}", framebuffers);
        for texture in frame.textures() {
            let address = nativeres_core::memory::fold_vram_mirror(texture.address & 0x0FFF_FFFF);
            if (0x0400_0000..0x0420_0000).contains(&address) {
                let size = nativeres_core::texture::data_size(texture).unwrap_or(0);
                println!(
                    "vram: texture {address:08x} {}x{} format {} stride {}: {} KiB",
                    texture.width, texture.height, texture.format, texture.buffer_width, size / 1024
                );
            }
        }
    }
    if std::env::args().any(|arg| arg == "--runs") {
        print_index_runs(&frame);
    }
    if std::env::var_os("REPLAY_OPAQUE_SPANS").is_some() {
        print_opaque_spans(&frame);
    }
    print_palette_gaps(&frame, &dump.memory);
    if std::env::var_os("REPLAY_PALETTE_USE").is_some() {
        print_palette_use(&frame, &dump.memory);
    }
    if std::env::args().any(|arg| arg == "--palettes") {
        // The palette tables the Vita fills for this frame (one per distinct
        // palette, as nativeres_render.c SamePalette tells them apart).
        let mut tables = std::collections::BTreeMap::<u8, std::collections::BTreeSet<(u32, u32, u32, u16)>>::new();
        for texture in frame.textures().iter().filter(|texture| nativeres_core::texture::is_palette_format(texture.format)) {
            tables.entry(texture.format).or_default().insert((
                texture.clut_format,
                texture.palette_hash,
                texture.palette_word_count,
                texture.flags & nativeres_core::frame::texture_flags::IGNORE_ALPHA,
            ));
        }
        for (format, set) in &tables {
            println!("palette tables: format {format}: {}", set.len());
        }
        println!(
            "frame palettes: {} (by address and length), {} words",
            frame.palettes().len(),
            frame.palette_word_count
        );
        // Where they and the textures next to them lie in VRAM (as
        // `vram_requests::PalettePool` has to tell them apart).
        let in_vram = |address: u32| (0x0400_0000..0x0420_0000).contains(&nativeres_core::memory::physical(address));
        let mut palettes: Vec<(u32, u32)> =
            frame.palettes().iter().filter(|palette| in_vram(palette.address)).map(|palette| (palette.address, 4 * palette.word_count)).collect();
        palettes.sort();
        let mut textures: Vec<(u32, u32)> = frame
            .textures()
            .iter()
            .filter(|texture| in_vram(texture.address))
            .map(|texture| (texture.address, nativeres_core::texture::data_size(texture).unwrap_or(0)))
            .collect();
        textures.sort();
        for (name, ranges) in [("palettes", palettes), ("textures", textures)] {
            let ranges: Vec<String> = ranges.iter().map(|(address, size)| format!("{address:08x}+{size:x}")).collect();
            println!("{name} in VRAM: {}", ranges.join(" "));
        }
    }
    if std::env::args().any(|arg| arg == "--opcodes") {
        tracer.print_opcode_counts();
    }
    {
        tracer.print_light_survey();
    }

    let mut line = String::new();
    report::write_frame(&mut line, &stats).map_err(|_| "report failed")?;
    println!("frame: {line}");
    // How full the frame's tables for the GPU are: a run that finds one full
    // is transformed / lit on the CPU instead.
    println!(
        "gpu tables: transforms {} of {}, light sets {} of {}, raw transforms {} of {}, raw cameras {} of {}, bone floats {} of {}",
        frame.transform_count,
        nativeres_core::frame::MAX_TRANSFORMS,
        frame.light_set_count,
        nativeres_core::frame::MAX_LIGHT_SETS,
        frame.raw_transform_count,
        nativeres_core::frame::MAX_RAW_TRANSFORMS,
        frame.raw_camera_count,
        nativeres_core::frame::MAX_RAW_CAMERAS,
        frame.bone_float_count,
        nativeres_core::frame::MAX_BONE_FLOATS
    );
    // REPLAY_GRID_COST=1: what asking the frame's draws whether they are on
    // the texel grid takes: the raw layers in perspective (core
    // `texel_grid::RAW_LAYERS`) and the others apart; 2: each such layer.
    if let Some(level) = std::env::var_os("REPLAY_GRID_COST") {
        use nativeres_core::{frame::draw_flags, texel_grid};
        use std::sync::atomic::Ordering::Relaxed;
        // Draws asked, their corners, corners looked at, draws on the grid, corners placed.
        let mut sums = [[0usize; 5]; 2];
        let on = texel_grid::RAW_LAYERS.load(Relaxed);
        for (index, draw) in frame.draws().iter().enumerate().filter(|(_, draw)| texel_grid::may_be_on_grid(&frame, draw)) {
            texel_grid::RAW_LAYERS.store(false, Relaxed);
            let layer = draw.flags & draw_flags::RAW_VERTICES != 0 && !texel_grid::may_be_on_grid(&frame, draw);
            texel_grid::RAW_LAYERS.store(on, Relaxed);
            let mut kept = texel_grid::KeptCorners::new();
            let grid = texel_grid::grid_sampling_keeping(&frame, draw, None, &mut kept);
            let corners: Vec<u16> = frame.draw_indices(draw).collect();
            let placed = grid.filter(|grid| grid.is_placed()).map_or(0, |grid| 3 * grid.triangles);
            for (sum, add) in sums[layer as usize].iter_mut().zip([1, corners.len(), kept.looked_at(), grid.is_some() as usize, placed]) {
                *sum += add;
            }
            if layer && level == "2" {
                let stride = nativeres_core::vertex::VertexFormat(draw.vertex_format).layout().size as usize;
                let span = corners.iter().max().map_or(0, |&last| (last - corners.iter().min().unwrap_or(&0)) as usize + 1);
                let kind = grid.map_or("no", |grid| if grid.is_centre() { "centre" } else if grid.turns { "turns" } else if grid.is_nearest() { "nearest" } else { "offsets" });
                let invisible = !frame.screen_corners(draw).any(|corner| corner.color >> 24 != 0);
                println!("grid layer: draw {index}, {} corners, {} looked at, {} vertices of {stride} bytes, depth tested {}, invisible {invisible}: {kind}", corners.len(), kept.looked_at(), span, draw.tests & nativeres_core::frame::test_flags::DEPTH_TEST != 0);
            }
        }
        for (name, [asked, corners, looked, on, placed]) in ["others", "raw layers"].iter().zip(sums) {
            println!("grid cost: {name}: {asked} asked with {corners} corners, {looked} looked at, {on} on the grid, {placed} corners placed");
        }
    }
    // REPLAY_GRID_MEMO_CHECK=1: every draw's texel grid result through the
    // display thread's memo (core `texel_grid::grid_sampling_memo`), once
    // when it is new and once remembered, against testing it anew: must be
    // the same (replay/tests/texel_grid.rs). Corners placed from those the
    // grid test came across (`grid_sampling_keeping`): as from the draw.
    if std::env::var_os("REPLAY_GRID_MEMO_CHECK").is_some() {
        let mut memo = nativeres_core::texel_grid::GridMemo::new();
        let (mut grid, mut differ) = (0, 0);
        let (mut in_place, mut in_place_grid) = (0, 0);
        let mut room = nativeres_core::vertex_room::VertexRoom::new();
        for _ in 0..2 {
            for draw in frame.draws() {
                let fresh = nativeres_core::texel_grid::grid_sampling(&frame, draw);
                let remembered = nativeres_core::texel_grid::grid_sampling_memo(&frame, draw, None, &mut memo);
                grid += fresh.is_some() as u32;
                let mut kept = nativeres_core::texel_grid::KeptCorners::new();
                let keeping = nativeres_core::texel_grid::grid_sampling_keeping(&frame, draw, None, &mut kept);
                differ += (fresh != remembered || fresh != keeping) as u32;
                // A raw draw as if the GPU read its vertices in place from PSP
                // RAM, from a copy of them (`copy_in_place`): the same.
                let bytes = frame.raw_bytes();
                let mut from_ram = *draw;
                from_ram.flags |= nativeres_core::frame::draw_flags::RAW_PSP_RAM;
                nativeres_core::texel_grid::copy_in_place(&frame, &from_ram, &mut room, &mut |offset, count, words| {
                    // (Not at the room's start, as a copy from a word begins.)
                    let skip = offset & 3;
                    let from = bytes.get(draw.first_vertex as usize + offset..)?.get(..count)?;
                    words.fill(0x7FC0_DEAD);
                    let end = skip + count;
                    for (at, byte) in (skip..end).zip(from) {
                        words[at / 4] = words[at / 4] & !(0xFF << (at % 4 * 8)) | (*byte as u32) << (at % 4 * 8);
                    }
                    Some(skip)
                });
                if draw.flags & nativeres_core::frame::draw_flags::RAW_VERTICES != 0 && room.copied().is_some() {
                    in_place += 1;
                    in_place_grid += fresh.is_some() as u32;
                    let mut kept = nativeres_core::texel_grid::KeptCorners::new();
                    differ += (fresh != nativeres_core::texel_grid::grid_sampling_over(&frame, &from_ram, room.copied())) as u32;
                    differ += (fresh != nativeres_core::texel_grid::grid_sampling_memo(&frame, &from_ram, room.copied(), &mut memo)) as u32;
                    differ += (fresh != nativeres_core::texel_grid::grid_sampling_keeping(&frame, &from_ram, room.copied(), &mut kept)) as u32;
                }
                let Some(sampling) = fresh.filter(|sampling| sampling.is_centre()) else { continue };
                let placed_from = |draw: &nativeres_core::frame::Draw, copied, kept| {
                    let mut out = vec![nativeres_core::frame::FrameVertex::default(); 3 * sampling.triangles];
                    let whole = nativeres_core::texel_grid::placed_corners(&frame, draw, &sampling, copied, kept, &mut out);
                    whole.then(|| out.iter().map(|corner| [corner.x, corner.y, corner.z, corner.w, corner.u, corner.v, corner.fog, f32::from_bits(corner.color)].map(f32::to_bits)).collect::<Vec<_>>())
                };
                let placed = placed_from(draw, None, None);
                differ += (placed != placed_from(draw, None, Some(&kept))) as u32;
                if room.copied().is_some() {
                    differ += (placed != placed_from(&from_ram, room.copied(), None)) as u32;
                }
            }
        }
        // Nearest draws by `texel_turns` and by `turn` alone: the same.
        use nativeres_core::texel_turns::{ASKED, PLACED, QUICK_TURNS, TRIANGLES, TRIANGLES_ASKED};
        use std::sync::atomic::Ordering::Relaxed;
        let (placed_before, asked_before) = (PLACED.load(Relaxed), ASKED.load(Relaxed));
        let (triangles_before, triangles_asked_before) = (TRIANGLES.load(Relaxed), TRIANGLES_ASKED.load(Relaxed));
        let (mut turned, mut turned_corners, mut others) = (0, 0, 0);
        for draw in frame.draws() {
            let by = |quick: bool| {
                QUICK_TURNS.store(quick, Relaxed);
                let sampling = nativeres_core::texel_grid::grid_sampling(&frame, draw);
                let placed = sampling.filter(|sampling| sampling.turns).map(|sampling| {
                    let mut out = vec![nativeres_core::frame::FrameVertex::default(); 3 * sampling.triangles];
                    let whole = nativeres_core::texel_grid::placed_corners(&frame, draw, &sampling, None, None, &mut out);
                    (whole, out.iter().map(|corner| [corner.x, corner.y, corner.z, corner.w, corner.u, corner.v, corner.fog, f32::from_bits(corner.color)].map(f32::to_bits)).collect::<Vec<_>>())
                });
                (sampling, placed)
            };
            let before = PLACED.load(Relaxed);
            let quick = by(true);
            let taken = PLACED.load(Relaxed) != before;
            let old = by(false);
            QUICK_TURNS.store(true, Relaxed);
            differ += (quick != old) as u32;
            if let Some((_, corners)) = &quick.1 {
                turned += 1;
                turned_corners += corners.len();
                others += !taken as u32;
            }
        }
        println!(
            "quick turns: {turned} draws turned, {turned_corners} corners, {others} draws not by texel_turns, {} sprites there, {} asked turn, {} triangles there, {} of them asked",
            PLACED.load(Relaxed) - placed_before,
            ASKED.load(Relaxed) - asked_before,
            TRIANGLES.load(Relaxed) - triangles_before,
            TRIANGLES_ASKED.load(Relaxed) - triangles_asked_before
        );
        println!("grid in place: {in_place} raw draws twice, {in_place_grid} on the grid");
        println!("grid first triangle: {} draws turned down", memo.turned_down);
        println!("grid memo check: {} draws twice, {grid} on the grid, {} memo hits, {differ} differ", frame.draws().len(), memo.hits);
    }
    let broken = frame.unfogged_draws_with_fog();
    if broken > 0 {
        println!("BROKEN: {broken} draws without fog have vertices with fog (Frame::unfogged_draws_with_fog)");
    }
    // Debugging: REPLAY_FEEDBACK=1, the frame's glow buffer (core `feedback`)
    // and the corners of the draws that read it.
    if std::env::var_os("REPLAY_FEEDBACK").is_some() {
        let feedback = &frame.feedback;
        println!("feedback: {feedback:08x?}");
        println!("feedback: own sprites in {} tiles: {:?}", feedback.own_lit().count(), feedback.own_lit().rects().collect::<Vec<_>>());
        for (i, draw) in frame.draws().iter().enumerate().filter(|(_, draw)| draw.flags & nativeres_core::frame::draw_flags::TEXTURED != 0) {
            let Some(texture) = frame.textures().get(draw.texture as usize).filter(|texture| feedback.framebuffer != 0 && texture.address == feedback.framebuffer) else {
                continue;
            };
            println!("feedback: read by draw {i} ({}x{}, flags {:08x} tests {:08x} blend {:08x})", texture.width, texture.height, draw.flags, draw.tests, draw.blend);
            for corner in frame.screen_corners(draw).take(6) {
                println!("  {:?}: texel {}, {}", corner, corner.u * texture.width as f32, corner.v * texture.height as f32);
            }
        }
    }
    // Debugging: REPLAY_PLANES=1, per draw that tests depth its one floored
    // depth (core `plane_depth::depths`, which the Vita takes from the
    // viewport) and its corners' depths in 16-bit units, lowest and highest.
    if std::env::var_os("REPLAY_PLANES").is_some() {
        for (index, draw) in frame.draws().iter().enumerate().filter(|(_, draw)| draw.tests & nativeres_core::frame::test_flags::DEPTH_TEST != 0) {
            let depths: Vec<f32> = frame.screen_corners(draw).map(|corner| corner.z * 65535.0).collect();
            let low = depths.iter().copied().fold(f32::INFINITY, f32::min);
            let high = depths.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let list: Vec<u16> = frame.stored_indices(draw).map(|stored| nativeres_core::frame::Frame::corners_of_stored(draw, stored).collect()).unwrap_or_default();
            let mut runs = [(0u32, 0u16); nativeres_core::plane_depth::MOST_RUNS];
            let (found, count) = plane_check::depths(&frame, draw, frame.stored_indices(draw).unwrap_or_default(), plane_check::vertices(&frame, draw, None), &list, &mut runs);
            println!(
                "plane: draw {index} flags {:08x} transform {} corners {} plane {:?} layers {:?} depth {low}..{high}",
                draw.flags,
                draw.transform,
                depths.len(),
                found.one(),
                &runs[..count]
            );
        }
    }
    // REPLAY_PLANE_CHECK=1: the draws' depths found from their positions
    // alone (core `plane_depth::POSITIONS_ONLY`) against those of their
    // corners (test plane_depth).
    if std::env::var_os("REPLAY_PLANE_CHECK").is_some() {
        plane_check::report(&frame);
    }
    // REPLAY_PAINT_AREAS=1: raw draws whose painted part is taken from their
    // vertices (core `black_texels::paint_area`), those taken for their whole
    // scissor, and those with a corner outside that part (test black_texels).
    if std::env::var_os("REPLAY_PAINT_AREAS").is_some() {
        use nativeres_core::{black_texels, frame::draw_flags};
        let (mut boxed, mut whole, mut outside) = (0, 0, 0);
        for (index, draw) in frame.draws().iter().enumerate().filter(|(_, draw)| draw.flags & draw_flags::RAW_VERTICES != 0) {
            let area = black_texels::paint_area(&frame, draw, None);
            // As if the GPU read the vertices in place from PSP RAM: the same.
            let mut in_place = *draw;
            in_place.flags |= draw_flags::RAW_PSP_RAM;
            let bytes = frame.raw_bytes().get(draw.first_vertex as usize..).unwrap_or_default();
            if black_texels::paint_area(&frame, &in_place, Some(black_texels::InPlace { bytes, burst: plane_check::copy })) != area {
                outside += 1;
                println!("paint areas: draw {index} read in place: not {area:?}");
            }
            let scissor = [draw.scissor_left as i32, draw.scissor_top as i32, draw.scissor_right as i32 + 1, draw.scissor_bottom as i32 + 1];
            if [area.left, area.top, area.right, area.bottom] == scissor || nativeres_core::hidden_draws::colourless(draw) {
                whole += 1;
                continue;
            }
            boxed += 1;
            let mut edges = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
            for corner in frame.screen_corners(draw) {
                edges = [edges[0].min(corner.x), edges[1].min(corner.y), edges[2].max(corner.x), edges[3].max(corner.y)];
            }
            // What of the corners' box lies in the scissor.
            let inside = |edge: f32, low: i32, high: i32| edge.clamp(low as f32, high as f32);
            let (left, right) = (inside(edges[0], scissor[0], scissor[2]), inside(edges[2], scissor[0], scissor[2]));
            let (top, bottom) = (inside(edges[1], scissor[1], scissor[3]), inside(edges[3], scissor[1], scissor[3]));
            if left < right && top < bottom && !(left >= area.left as f32 && top >= area.top as f32 && right <= area.right as f32 && bottom <= area.bottom as f32) {
                outside += 1;
                println!("paint areas: draw {index} {area:?} but its corners {edges:?}");
            }
        }
        println!("paint areas: {boxed} raw draws by their vertices, {whole} whole, {outside} outside");
    }
    // Debugging: REPLAY_SCREEN_RANGE=1, the small float layers facing the
    // screen (core `near_cut::asks_facing`): how many, and each one with a
    // vertex past the GE's screen range, its corners in PSP pixels. (Test
    // facing_range.)
    if std::env::var_os("REPLAY_SCREEN_RANGE").is_some() {
        use nativeres_core::{near_cut, opaque_source, vertex::VertexFormat};
        let mut asked = 0;
        for (index, draw) in frame.draws().iter().enumerate() {
            let Some((transform, camera)) = frame.raw_transform_of(draw).filter(|(transform, camera)| near_cut::asks_facing(draw, transform, camera)) else { continue };
            let runs = draw.flags & nativeres_core::frame::draw_flags::INDEX_RUNS != 0;
            let Some((first, end)) = frame.stored_indices(draw).and_then(|stored| opaque_source::stored_span(stored, runs)) else { continue };
            let layout = VertexFormat(draw.vertex_format).layout();
            let stride = layout.size as usize;
            let from = draw.first_vertex as usize + first as usize * stride + layout.position_offset as usize;
            let Some(bytes) = frame.raw_bytes().get(from..from + (end - first - 1) as usize * stride + 12) else { continue };
            asked += 1;
            if near_cut::FacingPlanes::new(&near_cut::planes_of(&near_cut::view_planes(camera), transform)).any_past(bytes, stride) {
                let corners: Vec<String> = bytes
                    .chunks(stride)
                    .map(|vertex| {
                        let position = [0, 4, 8].map(|at| f32::from_le_bytes(vertex[at..at + 4].try_into().unwrap()));
                        let ([x, y, _, w], _) = nativeres_core::raw_blocks::clip_position(transform, camera, position);
                        let [centre_x, centre_y, scale_x, scale_y] = camera.viewport;
                        format!("{position:?} at {:.1},{:.1}", centre_x + scale_x * x / w, centre_y + scale_y * y / w)
                    })
                    .collect();
                println!("screen range: draw {index} past it: {}", corners.join("; "));
            }
        }
        println!("screen range: {asked} layers asked");
    }
    // Debugging: REPLAY_DEPTH_CARRY=1, the screen's scenes as the Vita draws
    // a frame in GE order (frame_loop `draw_runs`: off-screen runs that can't
    // go first) and which of them load / store its depth (core
    // `offscreen::depth_carries`).
    if std::env::var_os("REPLAY_DEPTH_CARRY").is_some() {
        use nativeres_core::offscreen;
        let (draws, textures, shown) = (frame.draws(), frame.textures(), frame.shown_framebuffer);
        let targets = offscreen::sampled(draws, textures, shown);
        let sharing: Vec<String> = targets.iter().filter(|&&framebuffer| framebuffer != 0 && offscreen::shares_screen_depth(&frame, framebuffer)).map(|framebuffer| format!("{framebuffer:08x}")).collect();
        println!("shared depth: [{}]", sharing.join(" "));
        let has_target = |framebuffer: u32| framebuffer != 0 && framebuffer != shown && targets.contains(&offscreen::placement(textures, framebuffer).0);
        if !offscreen::draws_tiles(draws, textures)
            && offscreen::offscreen_first(draws, textures, shown, has_target)
            && !offscreen::shared_depth_read_late(&frame, has_target)
        {
            println!("depth carry: one scene of the screen");
        } else {
            let copy = &frame.copy_back;
            let apart = if copy.address != 0 && has_target(copy.address) { copy.run_start as usize..copy.run_end as usize } else { 0..0 };
            let shown_runs: Vec<_> = offscreen::runs_without(draws, apart).filter(|(framebuffer, _)| *framebuffer == shown).map(|(_, range)| range).collect();
            let carries = offscreen::depth_carries(draws, &shown_runs);
            let carried: Vec<String> = shown_runs.iter().zip(carries).map(|(range, (load, store))| format!("{}-{}:{}{}", range.start, range.end, if load { "L" } else { "" }, if store { "S" } else { "" })).collect();
            println!("depth carry: {} scenes of the screen [{}]", shown_runs.len(), carried.join(" "));
        }
    }
    println!(
        "description: {} draws, {} vertices, {} indices, {} textures, overflow {}, hash {:016x}",
        frame.draws().len(),
        frame.vertices().len(),
        frame.corner_count(),
        frame.textures().len(),
        frame.is_overflowed() as u32,
        frame.description_hash()
    );
    let (vertices, indices) = (frame.vertex_count as usize, frame.index_count as usize);
    if vertices > nativeres_core::frame::VITA_VERTICES || indices > 3 * nativeres_core::frame::VITA_VERTICES {
        println!("more than the Vita's frame holds: {vertices} vertices, {indices} indices stored");
    }
    // The capture's texture samples (`recorder::sample_texture`; not in the
    // description hash): the same with and without a copier thread.
    let samples: Vec<u32> = (0..frame.textures().len()).map(|index| frame.texture_sample(index)).collect();
    let samples_hash = samples.iter().fold(0xCBF2_9CE4_8422_2325u64, |hash, &sample| (hash ^ sample as u64).wrapping_mul(0x100_0000_01B3));
    println!(
        "texture samples: {} of {} textures sampled, hash {:016x}",
        samples.iter().filter(|&&sample| sample != 0).count(),
        samples.len(),
        samples_hash
    );
    let gpu_draws: Vec<_> = frame.draws().iter().filter(|draw| draw.transform != 0).collect();
    println!(
        "gpu transform: {} transforms, {} draws, {} of {} vertices",
        frame.transform_count,
        gpu_draws.len(),
        gpu_draws.iter().map(|draw| draw.vertex_count).sum::<u32>(),
        frame.vertices().len()
    );
    println!("vertex hash: {:016x}", frame.vertex_hash());
    // Textures taller than the screen: whether the frame's draws read only
    // their first rows, which keeps a frame whose texture changed below
    // them after the capture (`texture_cache::reads_only_top_rows`; a
    // repeating V's tap above row 0 counted / not counted).
    for (index, texture) in frame.textures().iter().enumerate() {
        if texture.height as u32 > nativeres_core::texture::TOP_SAMPLE_ROWS {
            use nativeres_core::texture_cache::{reads_only_top_rows, WrapTap};
            let answer = |wrap_tap| if reads_only_top_rows(&frame, index, false, wrap_tap) { "yes" } else { "no" };
            println!(
                "top rows: texture {index} {:08x} {}x{} read only above row {}: {} (wrap tap counted: {})",
                texture.address,
                texture.width,
                texture.height,
                nativeres_core::texture::TOP_SAMPLE_ROWS,
                answer(WrapTap::Ignored),
                answer(WrapTap::Counts)
            );
        }
    }
    if trace {
        // The frame's textures, as the Vita looks them up.
        for (index, texture) in frame.textures().iter().enumerate() {
            println!(
                "texture {index:3}: {:08x} {}x{} buffer width {} format {} swizzled {} data {} bytes",
                texture.address,
                texture.width,
                texture.height,
                texture.buffer_width,
                texture.format,
                texture.swizzled,
                nativeres_core::texture::data_size(texture).unwrap_or(0)
            );
        }
        // The recorded draws, as the Vita gets them.
        for (index, draw) in frame.draws().iter().enumerate() {
            let corners: Vec<String> = frame.screen_corners(draw).take(3).map(|v| format!("({:.1},{:.1} z {:.6} uv {:.3},{:.3} c {:08x})", v.x, v.y, v.z, v.u, v.v, v.color)).collect();
            println!(
                "draw {index:3}: fb {:08x} tex {} flags {:x} blend {:08x} tests {:x} scissor {},{}-{},{} {} vertices {}",
                draw.framebuffer, draw.texture, draw.flags, draw.blend, draw.tests, draw.scissor_left, draw.scissor_top, draw.scissor_right,
                draw.scissor_bottom, frame.draw_index_count(draw), corners.join(" ")
            );
        }
    }

    // Debugging: REPLAY_FEEDBACK=<n>: the frame rendered n times, off-screen
    // pictures carried from one to the next (raster.rs FEEDBACK_CARRY).
    let repeats = std::env::var("REPLAY_FEEDBACK").ok().and_then(|value| value.parse::<usize>().ok()).unwrap_or(1).max(1);
    for _ in 1..repeats {
        raster::render_frame(&frame, &mut dump.memory, dump.original.as_ref());
    }
    // `--moved=`: layers of another frame put at the stored picture's (raster `Move`).
    if let Some(moves) = std::env::args().find_map(|arg| arg.strip_prefix("--moved=").map(str::to_string)) {
        if !raster::set_moves(&moves) {
            return Err(format!("--moved={moves}: expected draw[-draw][:triangle-triangle]=dx,dy[,alpha[,scale]];..."));
        }
    }
    let image = raster::render_frame(&frame, &mut dump.memory, dump.original.as_ref());
    print_texture_gaps(&frame, &dump.memory, &raster::textures_from_memory());
    if std::env::var_os("REPLAY_ZERO_BLOCKS").is_some() {
        print_zero_blocks(&frame, &dump.memory, &raster::textures_from_memory());
    }
    raster::print_blend_stats();
    raster::print_zero_test();
    {
        // What debug skinwatch / dump-glitch measure on the Vita.
        let (edge, draw, triangles) = frame.longest_skinned_edge();
        println!("skinned: longest edge {edge} px in draw {} ({triangles} skinned triangles)", draw as i32);
    }
    write_png(png_path, &image)?;

    // `--reference-vram`: compared with the shown framebuffer as the dump's
    // memory holds it (Sony's own picture of this frame, where the dump has
    // it: God of War's screen) instead of the picture the dump stored, which
    // can be another frame where the game animates (God of War's title: the
    // fire glow, the menu highlight).
    let vram_reference = if std::env::args().any(|arg| arg == "--reference-vram") {
        let shown = stats.displayed.ok_or("--reference-vram: the frame shows no framebuffer")?;
        let picture = dump.memory.framebuffer_picture(shown.address, shown.stride, shown.pixel_format, raster::WIDTH / 2, raster::HEIGHT / 2);
        Some(picture.ok_or("--reference-vram: the dump doesn't hold the shown framebuffer")?)
    } else {
        None
    };
    if std::env::args().any(|arg| arg == "--grain") {
        compare::print_grain(&image, raster::WIDTH, raster::HEIGHT);
    }
    if let Some(original) = vram_reference.as_ref().or(dump.original.as_ref()) {
        let enlarged = compare::enlarge(original, raster::WIDTH, raster::HEIGHT);
        let base = png_path.trim_end_matches(".png");
        write_png(&format!("{base}-original.png"), &enlarged)?;
        write_png(&format!("{base}-diff.png"), &compare::difference_image(&image, &enlarged))?;
        compare::print_region_differences(&image, &enlarged, raster::WIDTH, raster::HEIGHT);
        for area in std::env::args().filter_map(|arg| arg.strip_prefix("--box=").map(str::to_string)) {
            let area = compare::parse_box(&area).ok_or_else(|| format!("--box={area}: expected x,y,w,h in PSP pixels"))?;
            compare::print_box_difference(&image, raster::WIDTH, original, area);
        }
    } else {
        println!("(no original picture in this dump)");
    }
    Ok(())
}

/// `--sublists`: the frame's sub-list calls (see `sublists`).
fn print_sublists(dump_path: &str) -> Result<(), String> {
    let bytes = std::fs::read(dump_path).map_err(|error| format!("{dump_path}: {error}"))?;
    let dump = DumpFile::parse(&bytes)?;
    let mut capture = Capture::new();
    capture.set_gpu_transform(gpu_transform());
    let mut frame = new_frame();
    capture
        .load_state(&mut Reader::new(&dump.snapshot))
        .ok_or("the dump's capture state can't be restored (other version?)")?;
    let mut sublists = sublists::SubLists::new();
    let mut store = Box::new(BlockStore::<CAPTURE_BLOCKS>::new());
    for &(event_type, args) in &dump.events {
        let Some(event) = Event::from_ring(event_type, args) else {
            continue;
        };
        let mut memory = BlockCache::new(&mut *store, &dump.memory);
        capture.handle_traced(event, &mut memory, Some(&mut frame), &mut sublists);
    }
    sublists.print();
    Ok(())
}

/// Times the capture over the dump's events, `runs` times per mode, with
/// the same code a benchmark on the Vita uses (`core::bench`).
/// `--runs`: the frame's index runs (`draw_flags::INDEX_RUNS`) by primitive
/// type, with their triangles, and how many GPU draw calls they would take
/// drawn straight from fixed index tables: list and sprite runs that follow
/// on from the run before (same type, next vertex) join it; strips and fans
/// are one call each.
/// Debugging (REPLAY_OPAQUE_SPANS=1): what the Vita's opaque-source check
/// (vita draw.rs `vertices_opaque`) reads per raw draw: the vertex span
/// (`opaque_source::raw_vertex_span`) against the vertices its runs or
/// indices really use, whether its colour rules decide the answer without
/// the vertices, and over the frame the bytes read against the distinct
/// bytes (the union of the spans, in the raw arena).
fn print_opaque_spans(frame: &nativeres_core::frame::Frame) {
    use nativeres_core::frame::{draw_flags, test_flags};
    use nativeres_core::opaque_source::raw_vertex_span;
    use nativeres_core::vertex::VertexFormat;
    let indices = frame.indices();
    let (mut draws, mut span_bytes, mut used_bytes, mut decided, mut decided_bytes, mut tested) = (0u32, 0u64, 0u64, 0u32, 0u64, 0u32);
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for (index, draw) in frame.draws().iter().enumerate().filter(|(_, draw)| draw.flags & draw_flags::RAW_VERTICES != 0) {
        let Some((first, end)) = raw_vertex_span(frame, draw) else { continue };
        let format = VertexFormat(draw.vertex_format);
        let layout = format.layout();
        let stride = layout.size as u64;
        let stored = &indices[draw.first_index as usize..][..draw.index_count as usize];
        let used: u64 = if draw.flags & draw_flags::INDEX_RUNS != 0 {
            let mut seen = std::collections::BTreeSet::new();
            for run in stored.chunks_exact(3) {
                let count = if run[0] as u32 == nativeres_core::command::primitive::RECTANGLES { 2 * run[1] as u32 } else { run[1] as u32 };
                seen.extend(run[2] as u32..run[2] as u32 + count);
            }
            seen.len() as u64
        } else {
            stored.iter().collect::<std::collections::BTreeSet<_>>().len() as u64
        };
        let colors = match draw.raw_colors {
            0 => None,
            n if n <= frame.raw_colors_count => frame.raw_colors.get(n as usize - 1),
            _ => None,
        };
        let rules_decide = layout.color_offset.is_none()
            || format.color_format_bits() == 4
            || colors.is_some_and(|colors| colors.alpha_always_255(Some(0)) == colors.alpha_always_255(Some(0xFF)));
        let span = (end - first) as u64 * stride;
        draws += 1;
        span_bytes += span;
        used_bytes += used * stride;
        if rules_decide {
            decided += 1;
            decided_bytes += span;
        }
        if draw.tests & test_flags::ALPHA_TEST != 0 {
            tested += 1;
        }
        let start = draw.first_vertex as u64 + first as u64 * stride;
        ranges.push((start, start + span));
        println!(
            "opaque span: draw {index:4} psp_ram {} span {:6} vertices ({:7} B) used {:6} stride {:2} colour bits {} rules decide {} rule {:?} alpha test {} blend {:08x}",
            (draw.flags & draw_flags::RAW_PSP_RAM != 0) as u32,
            end - first,
            span,
            used,
            stride,
            format.color_format_bits(),
            rules_decide as u32,
            colors.map(|colors| colors.rules),
            (draw.tests & test_flags::ALPHA_TEST != 0) as u32,
            draw.blend
        );
    }
    ranges.sort_unstable();
    let mut union = 0u64;
    let mut covered_to = 0u64;
    for (start, end) in ranges {
        let start = start.max(covered_to);
        if end > start {
            union += end - start;
            covered_to = end;
        }
    }
    println!(
        "opaque spans: {draws} raw draws ({tested} alpha-tested), span bytes {span_bytes}, used vertices' bytes {used_bytes}, distinct bytes {union}; rules decide {decided} draws ({decided_bytes} span bytes)"
    );
}

/// Debugging (REPLAY_PALETTE_USE=1): per 4- and 8-bit index texture of the
/// frame (level 0), how many palette entries are not opaque, and how many
/// of those its texels really use. The Vita takes a palette texture as
/// opaque only when the whole table is (`opaque_source::palette_texture_opaque`).
/// The frame's palettes whose words the dump lacks (read as zeros here, so
/// their texels are black and alpha 0): a dump gap, not the game's picture.
/// Kenka Bancho's dumps from 2026-12-07 to 2026-12-10 lack most of their VRAM
/// palettes (read as exact spans, not recorded): the train's seats were
/// alpha-tested away. regression.rs fails a scene with a gap.
fn print_palette_gaps(frame: &nativeres_core::frame::Frame, memory: &dump_file::DumpMemory) {
    let palettes = frame.palettes().iter().filter(|palette| palette.address != 0);
    let missing: Vec<String> = palettes
        .clone()
        .filter(|palette| memory.bytes(palette.address, 4 * palette.word_count).is_none())
        .map(|palette| format!("{:08x}", palette.address))
        .collect();
    if !missing.is_empty() {
        println!("dump gap: {} of {} palettes not in the dump (read as zeros): {}", missing.len(), palettes.count(), missing.join(" "));
    }
}

/// The textures of `drawn` (indices, those the picture took from the dump's
/// memory) whose texels the dump lacks: a dump gap too, the picture was drawn
/// without them. The Vita leaves out the VRAM blocks its copy didn't hold in
/// the dumped frame.
fn print_texture_gaps(frame: &nativeres_core::frame::Frame, memory: &dump_file::DumpMemory, drawn: &[usize]) {
    let missing: Vec<String> = drawn
        .iter()
        .map(|&index| &frame.textures()[index])
        .filter(|texture| nativeres_core::texture::data_size(texture).is_some_and(|size| memory.bytes(texture.address, size).is_none()))
        .map(|texture| format!("{:08x}", texture.address))
        .collect();
    if !missing.is_empty() {
        println!("dump gap: {} of {} textures not in the dump (drawn without them): {}", missing.len(), drawn.len(), missing.join(" "));
    }
}

/// Debugging (REPLAY_ZERO_BLOCKS=1): the VRAM textures the picture took from
/// the dump's memory (`drawn`) with 1 KiB blocks of nothing but zeros, and
/// the VRAM palettes that are all zeros. Black texels or blocks recorded
/// before the plugin's copy held them: dumps taken before the Vita left
/// such blocks out can't tell.
fn print_zero_blocks(frame: &nativeres_core::frame::Frame, memory: &dump_file::DumpMemory, drawn: &[usize]) {
    use nativeres_core::memory::{fold_vram_mirror, physical, VRAM_END, VRAM_START};
    let in_vram = |address: u32| (VRAM_START..VRAM_END).contains(&fold_vram_mirror(physical(address)));
    for &index in drawn {
        let texture = &frame.textures()[index];
        let Some(data) = nativeres_core::texture::data_size(texture).and_then(|size| memory.bytes(texture.address, size)) else { continue };
        if !in_vram(texture.address) || data.is_empty() {
            continue;
        }
        // Split where the dump's blocks begin.
        let first = (nativeres_core::dump::BLOCK_SIZE - physical(texture.address) % nativeres_core::dump::BLOCK_SIZE) as usize;
        let (head, rest) = data.split_at(first.min(data.len()));
        let blocks = std::iter::once(head).chain(rest.chunks(nativeres_core::dump::BLOCK_SIZE as usize));
        let zero: Vec<bool> = blocks.map(|block| block.iter().all(|&byte| byte == 0)).collect();
        let count = zero.iter().filter(|&&zero| zero).count();
        if count > 0 {
            let longest = zero.split(|&zero| !zero).map(<[bool]>::len).max().unwrap_or(0);
            println!(
                "zero blocks: texture {index} {:08x} {}x{} format {}: {count} of {} blocks, {longest} in a row",
                texture.address, texture.width, texture.height, texture.format, zero.len()
            );
        }
    }
    for palette in frame.palettes().iter().filter(|palette| palette.address != 0 && in_vram(palette.address)) {
        if memory.bytes(palette.address, 4 * palette.word_count).is_some_and(|bytes| bytes.iter().all(|&byte| byte == 0)) {
            println!("zero blocks: palette {:08x}, all {} words", palette.address, palette.word_count);
        }
    }
}

fn print_palette_use(frame: &nativeres_core::frame::Frame, memory: &dump_file::DumpMemory) {
    use nativeres_core::texture::{data_size, format, palette_rgba};
    for (index, texture) in frame.textures().iter().enumerate() {
        if texture.format != format::CLUT4 && texture.format != format::CLUT8 {
            continue;
        }
        let Some(data) = data_size(texture).and_then(|size| memory.bytes(texture.address, size)) else { continue };
        let words = &frame.palette_words[..(frame.palette_word_count as usize).min(frame.palette_words.len())];
        let start = (texture.palette_offset as usize).min(words.len());
        let end = (start + texture.palette_word_count as usize).min(words.len());
        let mut table = [0u32; 256];
        palette_rgba(texture, &words[start..end], &mut table);
        let mut used = [false; 256];
        for &byte in &data {
            if texture.format == format::CLUT4 {
                used[(byte & 15) as usize] = true;
                used[(byte >> 4) as usize] = true;
            } else {
                used[byte as usize] = true;
            }
        }
        let entries = if texture.format == format::CLUT4 { 16 } else { 256 };
        let not_opaque = (0..entries).filter(|&k| table[k] >> 24 != 0xFF).count();
        let used_not_opaque = (0..entries).filter(|&k| used[k] && table[k] >> 24 != 0xFF).count();
        let lowest_used = (0..entries).filter(|&k| used[k]).map(|k| table[k] >> 24).min().unwrap_or(0xFF);
        let draws = frame.draws().iter().filter(|draw| draw.texture as usize == index && draw.flags & nativeres_core::frame::draw_flags::TEXTURED != 0).count();
        // Where the texture's palette words were loaded from (CLOAD address).
        let palette_address = frame.palettes().iter().find(|palette| palette.offset == texture.palette_offset).map_or(0, |palette| palette.address);
        // The dump lacks the palette's bytes: the replay reads it as zeros.
        let missing = palette_address != 0 && memory.bytes(palette_address, 4 * texture.palette_word_count).is_none();
        println!(
            "palette use: texture {index:3} {:08x} palette {palette_address:08x}+{}{} {}x{} format {} levels {}: {} entries used, {not_opaque} not opaque, {used_not_opaque} of them used (lowest used alpha {lowest_used}), {draws} draws",
            texture.address,
            texture.palette_word_count,
            if missing { " MISSING" } else { "" },
            texture.width,
            texture.height,
            texture.format,
            nativeres_core::frame::texture_level_count(texture),
            used.iter().take(entries).filter(|&&u| u).count()
        );
    }
}

fn print_index_runs(frame: &nativeres_core::frame::Frame) {
    use nativeres_core::command::primitive;
    use nativeres_core::frame::{draw_flags, run_triangles};
    let mut by_type = std::collections::BTreeMap::<u16, (u32, u32)>::new();
    let (mut draws, mut calls, mut corners) = (0u32, 0u32, 0u32);
    let indices = frame.indices();
    for draw in frame.draws().iter().filter(|draw| draw.flags & draw_flags::INDEX_RUNS != 0) {
        draws += 1;
        let runs = &indices[draw.first_index as usize..][..draw.index_count as usize];
        let mut next: Option<(u16, u32)> = None; // type and vertex a joining run starts at
        for run in runs.chunks_exact(3) {
            let (kind, count, base) = (run[0], run[1], run[2] as u32);
            let triangles = run_triangles(kind, count);
            let entry = by_type.entry(kind).or_default();
            entry.0 += 1;
            entry.1 += triangles;
            corners += 3 * triangles;
            let vertices = match kind as u32 {
                primitive::RECTANGLES => 4 * count as u32,
                _ => count as u32,
            };
            let joinable = matches!(kind as u32, primitive::TRIANGLES | primitive::RECTANGLES);
            if !(joinable && next == Some((kind, base))) {
                calls += 1;
            }
            next = joinable.then_some((kind, base + vertices));
        }
    }
    let name = |kind: u16| match kind as u32 {
        primitive::TRIANGLES => "lists",
        primitive::TRIANGLE_STRIP => "strips",
        primitive::TRIANGLE_FAN => "fans",
        primitive::RECTANGLES => "sprites",
        _ => "other",
    };
    for (kind, (runs, triangles)) in &by_type {
        println!("index runs: {} {runs} runs, {triangles} triangles", name(*kind));
    }
    println!("index runs: {draws} draws, {corners} corners written today, {calls} draw calls from tables");
}

fn bench(dump_path: &str, runs: u32, only: Option<&str>) -> Result<(), String> {
    let bytes = std::fs::read(dump_path).map_err(|error| format!("{dump_path}: {error}"))?;
    let dump = DumpView::parse(&bytes).ok_or("not a complete NativeRes dump (or another version)")?;
    let mut index = vec![0u32; dump.block_count()];
    let sorted = dump.sort_blocks(&mut index).ok_or("block index too small")?;
    let mut capture = Box::new(Capture::new());
    capture.set_gpu_transform(gpu_transform());
    capture.set_vertex_cache(new_vertex_cache());
    // The raw draws written by the capture thread itself, as on the Vita.
    capture.set_direct_lists(new_direct_lists());
    capture.set_list_memo(new_list_memo());
    let mut frame = new_frame();
    let mut store = Box::new(BlockStore::new());
    let modes = [("walk", Mode::WalkOnly), ("stats", Mode::Stats), ("produce", Mode::Produce), ("full", Mode::Full)];
    for (name, mode) in modes.into_iter().filter(|(name, _)| only.is_none_or(|only| only == *name)) {
        let start = std::time::Instant::now();
        let totals = bench::run(&dump, sorted, mode, runs, &mut capture, &mut frame, &mut store)
            .ok_or("the dump's capture state can't be restored (other version?)")?;
        let per_run = start.elapsed() / runs;
        println!(
            "{name:>12}: {per_run:>10.1?} per frame, {} copies (blocks + lines), {} draws, {} vertices ({runs} runs)",
            totals.copies, totals.draws, totals.vertices
        );
        if mode == Mode::Full {
            // The hashes the Vita's capture of this dump must give too.
            println!("{:>12}  hashes {:016x} {:016x}", "", frame.description_hash(), frame.vertex_hash());
        }
    }
    if nativeres_core::cycles::MEASURED.load(std::sync::atomic::Ordering::Relaxed) != 0 {
        use nativeres_core::cycles::{ENTRIES, NAMES, TOTALS};
        for (part, name) in NAMES.iter().enumerate() {
            let (total, entries) = (TOTALS[part].load(std::sync::atomic::Ordering::Relaxed), ENTRIES[part].load(std::sync::atomic::Ordering::Relaxed));
            if entries > 0 {
                println!("cycles {name:>12}: {:>10} per frame, {:>6} entries per frame", total / runs, entries / runs);
            }
        }
    }
    if nativeres_core::recorder::TEXGEN_RUNS.load(std::sync::atomic::Ordering::Relaxed) == 2 {
        let [checked, differing, vertices] = nativeres_core::recorder::TEXGEN_CHECKS.each_ref().map(|count| count.load(std::sync::atomic::Ordering::Relaxed));
        println!("texgen check: {checked} draws, {differing} differing, {vertices} vertices");
    }
    Ok(())
}

fn write_png(path: &str, pixels: &[u32]) -> Result<(), String> {
    png::write_rgba(path, raster::WIDTH, raster::HEIGHT, pixels).map_err(|error| format!("{path}: {error}"))?;
    println!("wrote {path}");
    Ok(())
}
