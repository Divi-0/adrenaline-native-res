//! Where the display thread's time goes; read and reset by `report`.

use core::fmt::Write;

use nativeres_core::report::TextBuffer;

use crate::{frame_pool, palettes, sys, textures, SingleThreaded};

#[derive(Clone, Copy)]
pub struct RenderStats {
    pub frames: u32,
    /// The whole NativeResRenderFrame.
    pub total_us: u64,
    /// The texture cache (hashing + decoding) and palettes.
    pub textures_us: u64,
    /// Palette tables filled.
    pub palettes: u32,
    /// With MEASURE_GPU: GPU time until the target scene is done.
    pub gpu_us: u64,
    pub draws: u32,
    /// sceGxmDraw calls (PSP draws merged by the core, Frame::finish_draw).
    pub gxm_draws: u32,
    /// Shown as the game's own picture.
    pub fallback_frames: u32,
    /// Framebuffer outside VRAM: the game's own picture.
    pub cpu_frames: u32,
    /// Textures taken from our render targets (render to texture).
    pub target_textures: u32,
    /// A target reused although drawn into in the last 2 frames.
    pub target_evictions: u32,
    /// Sampled targets not holding the frame just before.
    pub stale_targets: u32,
    /// Of them, refreshed from the newer target.
    pub stale_copies: u32,
    /// Glow passes of frames not drawn, made up for (core feedback).
    pub missed_passes: u32,
    /// Glow buffers added onto the screen by tile (`Draws::draw_by_tile`),
    /// and their tiles that may hold light.
    pub glow_tile_draws: u32,
    pub glow_tiles: u32,
    /// Raw sprites added by their own program (core `ReadWay::SpriteAdd`).
    pub sprite_add_draws: u32,
    /// Draws that keep the larger of colour and target (core `ReadWay::Max`),
    /// by their own program or the generic one (`draw::MAX_PROGRAM`).
    pub max_draws: u32,
    /// Targets filled from Sony's picture.
    pub seeded_targets: u32,
    /// Frames drawn in several scenes for off-screen targets (frame_loop.rs
    /// `draw_runs`).
    pub offscreen_frames: u32,
    /// Frames left out: textures rewritten after the GE drew them.
    pub moved_on_frames: u32,
    /// sceGxmBeginScene (can wait for the GPU).
    pub begin_us: u64,
    /// The draw loop.
    pub loop_us: u64,
    /// In it: vertices and indices copied into the frame pool
    /// (`draw::DRAW_TIMING` only).
    pub convert_us: u64,
    /// Of that: the index copies.
    pub indices_us: u64,
    /// Frame pool bytes written, in KiB.
    pub pool_kb: u32,
    /// Frame pool full: waited for the GPU.
    pub pool_waits: u32,
    /// Textured draws with an alpha test.
    pub alpha_tested: u32,
    /// Of them, drawn without the discard program.
    pub alpha_test_skipped: u32,
    /// Draws whose indices came from the index ring.
    pub ring_draws: u32,
    /// Of them, strips whose length the frame knew (`memos::RING_COUNT`; not
    /// in `strip_corners`).
    pub ring_counted: u32,
    /// Raw draws with the plain program (no skinning, no lights).
    pub plain_draws: u32,
    /// Raw draws with the lit one- or four-bone programs (RAW_LIT1, RAW_LIT4).
    pub lit_variant_draws: u32,
    /// Of those, with the flat-light programs (RAW_LIT1_FLAT, RAW_LIT4_FLAT).
    pub flat_light_draws: u32,
    /// Of those, with the point-light programs (RAW_LIT1_POINT, RAW_LIT4_POINT).
    pub point_light_draws: u32,
    /// Raw draws with a fixed-colour program (draw.rs `RAW_FIXED_COLOR`).
    pub fixed_color_draws: u32,
    /// Draws blended with FIX B through the alpha (BLEND_FIX programs).
    pub fix_b_draws: u32,
    /// Exact stencil states (draw.rs `stencil_way`): value by a BLEND_FIX
    /// program, 0 by GXM's alpha factors, the generic frame-read program
    /// (of those `stencil_fast_draws` by an 8-bit target's fast program
    /// that writes the value, programs.rs `writes_stencil`), and states
    /// left approximated for want of that program.
    pub stencil_fix_draws: u32,
    pub stencil_zero_draws: u32,
    /// Unblended draws whose value the program of its own wrote
    /// (`OPAQUE_STENCIL`; the value 0 counts above too).
    pub stencil_own_draws: u32,
    pub stencil_read_draws: u32,
    pub stencil_fast_draws: u32,
    pub stencil_missing_draws: u32,
    /// Draws by the generic frame-read program, for whatever reason (238
    /// instructions with the PSP depth): one of a game's every frame may lack
    /// a fast program.
    pub generic_draws: u32,
    /// Windows tested against the stencil drawn by tile (`Draws::draw_part`),
    /// their tiles with the test and those without.
    pub stencil_tile_draws: u32,
    pub stencil_tested_tiles: u32,
    pub stencil_free_tiles: u32,
    /// Passes tested against a mark drawn by tile (marks.rs), the tiles this
    /// frame's draws can have marked, those with old marks at most, and the
    /// fragments the GPU counted there.
    pub mark_passes: u32,
    pub mark_tiles: u32,
    pub mark_old_tiles: u32,
    pub mark_left: u32,
    pub mark_reads: u32,
    /// Fragments that passed in a tile thought to hold no mark, and how often
    /// that was counted (`marktiles 2`): not 0, a mark was missed.
    pub mark_missed: u32,
    pub mark_checks: u32,
    /// Textured draws whose alpha test has a mask other than 0xFF (done by
    /// the generic frame-read program, draw.rs `masked_alpha_test_uniform`).
    pub masked_alpha_tests: u32,
    /// Of those, the ones GXM blends, in the alpha-test program with the mask
    /// (draw.rs `MASKED_TEST`).
    pub mask_test_draws: u32,
    /// Draws the centre texels apply to (core ge_grid), a frame: drawn by the
    /// plain program (no magnified pixel), by its twin with them, by the plain
    /// one for want of a twin; and the time that took to tell.
    pub plain_program_draws: u32,
    pub magnified_draws: u32,
    pub magnified_missed: u32,
    pub magnified_us: u64,
    /// Draws into 16-bit PSP targets with the frame-read programs
    /// (draw.rs `TARGET_CUT`).
    pub cut_draws: u32,
    /// Of them, with a fast frame-read program (core frame.rs
    /// `read_variant`).
    pub cut_fast_draws: u32,
    /// Of those, without a frame read (unblended, or `ReadWay::Precut`).
    pub cut_off_draws: u32,
    /// Draws into 8-bit targets blended as the GE does (draw.rs
    /// `BLEND_8888`).
    pub wide_draws: u32,
    /// Normal alpha blends drawn unblended: every fragment opaque (draw.rs
    /// `OPAQUE_SOURCES`, core `opaque_source`).
    pub opaque_draws: u32,
    /// Alpha-tested draws whose test was dropped: every fragment opaque
    /// (draw.rs `OPAQUE_UNTESTED`).
    pub opaque_untested_draws: u32,
    /// Draws found opaque by the rows of the texture they sample (draw.rs
    /// `samples_opaque_rows`), not the whole texture.
    pub opaque_rows_draws: u32,
    /// Raw draws whose used vertices the opaque-source check read (`draw::OPAQUE_USED_ONLY`).
    pub opaque_checked_draws: u32,
    /// Raw draws from the plugin's VRAM copy whose span's lowest alpha the
    /// memo knew (`draw::OPAQUE_MEMO`), read and remembered (new or written
    /// since), and whose remembered lowest didn't reach (the used check then).
    pub opaque_memo_hits: u32,
    pub opaque_memo_reads: u32,
    pub opaque_memo_low: u32,
    /// Memo lookups: the memo flushed (new copy epoch, clock back), a block
    /// of a remembered span written since, the span not in the copy (or no
    /// stamps), the span longer than `opaque_memo::MAX_READ_BYTES`.
    pub opaque_memo_flushes: u32,
    pub opaque_memo_stale: u32,
    pub opaque_memo_outside: u32,
    pub opaque_memo_wide: u32,
    /// `opaquememo 2`: draws the memo called opaque enough where their used
    /// vertices aren't (must stay 0).
    pub opaque_memo_mismatches: u32,
    /// Renders that copied the plugin's change stamps for their lookups
    /// (`draw::MEMO_SNAPSHOT`).
    pub opaque_memo_snapshots: u32,
    /// Memo lookups with the span the capture bounded (`draw::MEMO_CAPTURE_SPAN`).
    pub opaque_memo_capture_spans: u32,
    /// Alpha-tested draws drawn without the test: it passes every alpha their
    /// fragments can have (`draw::LOWEST_UNTESTED`).
    pub lowest_untested_draws: u32,
    /// Draws left out: a later draw paints over them (frame_loop.rs
    /// `HIDE_DRAWS`), and the time finding them.
    pub hidden_draws: u32,
    /// Draws drawn for their depths alone (core `hidden_draws`).
    pub depth_only_draws: u32,
    pub hidden_us: u64,
    /// Draws behind the opaque world instead of before the depth clear
    /// (`LATE_SKY`), draws made once more behind those, draws taken for a
    /// second pass over a mesh that weren't (none should be); the search.
    pub late_sky_draws: u32,
    pub late_sky_again: u32,
    pub late_sky_misfits: u32,
    /// Passes 4 or more refreshes after the last LCD sync that drew a
    /// published frame at once (`display_hooks::LATE_PASS_STEPS`).
    pub late_step_passes: u32,
    /// Frames let go for the next one, due in a moment
    /// (`frames::let_go_for_fresher`); how often it didn't come in time, how
    /// often the GPU was a frame behind; us waited in all.
    pub fresher_waits: u32,
    pub fresher_missed: u32,
    pub fresher_behind: u32,
    pub fresher_us: u64,
    /// Corners of textured draws' own vertices (`draw::CORNER_RUNS`), and
    /// how many of them no drawn triangle needed.
    pub corners_placed: u32,
    pub corners_left: u32,
    pub late_sky_us: u64,
    /// Draws kept out of the tiles a later draw covers, and those tiles,
    /// summed over the frames (core `covered_tiles`).
    pub covered_draws: u32,
    pub covered_tiles: u32,
    /// Draws whose depth bias came from a level (core `tie_levels`; counted
    /// with draw.rs `TIE_STATS`).
    pub tie_draws: u32,
    /// Draws at one floored depth, which take it from the viewport (core
    /// `plane_depth`; draw.rs `draw_plane`), a frame.
    pub plane_draws: u32,
    /// Raw draws of layers at several depths drawn in runs of one depth
    /// (core `plane_depth::layers`), a frame.
    pub plane_layer_draws: u32,
    /// Textured draws through the flat program (draw.rs `FLAT_SHADING`).
    pub flat_draws: u32,
    /// Flat draws of one vertex colour through the constant-colour program
    /// (draw.rs `CONST_COLOR`).
    pub const_draws: u32,
    /// Draws by `ReadWay::AddWhite`'s program.
    pub add_white_draws: u32,
    /// Default uniform buffers reserved: vertex, fragment (draw.rs).
    pub vertex_reserves: u32,
    pub fragment_reserves: u32,
    /// Frame-read draws that kept the fragment uniform buffer of the draw
    /// before (draw.rs `UNIFORM_REUSE`), and vertex reserves left out at a
    /// program switch whose caller reserves its own.
    pub fragment_kept: u32,
    pub vertex_reserves_saved: u32,
    /// Raw draws drawn as an earlier one of their kind (draw.rs
    /// `memos::KINDS`; the counts of programs and tests have a kind's first
    /// draw only).
    pub kind_draws: u32,
    /// Those of them `Draws::draw_straight` drew.
    pub straight_draws: u32,
    /// Objects asked how they lie on the screen (`memos::LOOK`).
    pub looks: u32,
    /// Draws that got an earlier draw's triangles next to the camera
    /// (`memos::NEAR_AGAIN`).
    pub near_again: u32,
    /// Default uniform buffer reserves GXM refused (its ring full).
    pub reserve_failures: u32,
    /// Untextured dithered normal blends of a white source with low alphas
    /// through their own frame-read program (draw.rs `WHITE_SOURCES`).
    pub white_draws: u32,
    /// Draws in the GE's slope level mode through a SLOPE_LOD sibling (setting
    /// `slopemip`), and those without one (level 0).
    pub slope_draws: u32,
    pub slope_missed: u32,
    /// Textured draws reading one of our targets through the GE_FILTER
    /// programs (the GE's bilinear filter; core `ge_filter_read`).
    pub ge_filter_draws: u32,
    /// Those that gather from a whole target instead (draw.rs `TARGET_GATHER`).
    pub target_gather_draws: u32,
    /// Draws on the texel grid drawn with the nearest texel (core texel_grid).
    pub texel_grid_draws: u32,
    /// Of them, drawn by a TEXEL_SNAP program (a triangle the GE samples off
    /// the texel's centre, core `GridSampling`), the draws beyond the first
    /// per such draw (runs of another offset), and those that wanted one but
    /// took the nearest texel (no program for them, or a masked alpha test, a
    /// texture from our targets, scaled UVs; draw.rs).
    pub texel_snap_draws: u32,
    pub texel_snap_parts: u32,
    pub texel_snap_missed: u32,
    /// Draws a hair off one texel per pixel sampled at the PSP pixel's
    /// centre (core texel_grid `UV_CENTRE`; drawn by a TEXEL_SNAP twin, or
    /// as before where none: `texel_snap_missed`), and of them those sent to
    /// the generic frame-read program for its twin.
    pub uv_centre_draws: u32,
    pub uv_centre_generic: u32,
    /// Draws on the texel grid by the short 5551 twins (draw.rs `SHORT_SNAPS`).
    pub short_snap_draws: u32,
    /// Of them drawn on the PSP's pixels and the GE's planes (core
    /// `texel_grid::placed_corners`).
    pub pixel_edge_draws: u32,
    /// Draws from the vertex cache drawn without their texture coordinate
    /// offset (core ge_grid `shift`): their program has none.
    pub uv_shift_missed: u32,
    /// Window frames drawn in two parts (core `line_tiles`).
    pub line_tile_draws: u32,
    /// Flat draws split by color for the constant-color program (core
    /// `color_runs`), and the runs they were drawn as.
    pub color_run_draws: u32,
    pub color_run_parts: u32,
    /// Blends without the frame read they took before: sprites cut out by
    /// their palette (core `cutout_draw`), untextured draws of alpha 255, and
    /// those of alpha 0, left out (core flat_color `Plan`).
    pub cutout_draws: u32,
    pub unread_color_draws: u32,
    pub clear_color_draws: u32,
    /// Untextured draws left out: their alpha test fails every vertex alpha (`REJECTED_COLORS`).
    pub rejected_color_draws: u32,
    /// Opaque untextured draws whose color is handed on (`Kind::ColorPlain`).
    pub plain_color_draws: u32,
    /// Untextured draws with triangles of one color by their own program
    /// (`ReadWay::NormalFlat`), and the runs they were drawn as.
    pub flat_source_draws: u32,
    pub flat_source_parts: u32,
    /// Raw untextured draws, drawn with a white texture (`draw_raw_colored`).
    pub raw_colored_draws: u32,
    /// Raw draws with triangles the near plane cuts or the GE's screen range
    /// throws away (draw.rs `near_pieces`, core `near_cut`), those triangles,
    /// the draws looked through for them, those thrown away whole unread,
    /// those left to the GPU (a separate specular, clip distances, too many),
    /// those whose position format doesn't say whether they reach, and the
    /// time (`draw::DRAW_TIMING` only).
    pub near: crate::near_pieces::Counts,
    pub near_us: u64,
    /// Draws whose near pieces and grid the helper thread had worked out
    /// (draw_ahead.rs), and those it had not reached.
    pub ahead_used: u32,
    /// Frames it had begun with before the display thread took them.
    pub ahead_begun: u32,
    pub ahead_late: u32,
    /// Textured linear draws whose grid test the memo answered (core
    /// `texel_grid::grid_sampling_memo`: their corners as before).
    pub texel_grid_memo_hits: u32,
    /// Raw draws off the texel grid by their first triangle (core
    /// `texel_grid::GRID_FIRST`).
    pub texel_grid_turned_down: u32,
    /// Scissors bound as exact clip distances (core scissor.rs: an edge off
    /// GXM's 32-pixel region clip tiles), and those left to the region clip
    /// alone because the scene's clip slots ran out (draw.rs `set_scissor`).
    pub scissor_clips: u32,
    pub scissor_clip_missed: u32,
    /// Draws through the GE's own bilinear filter (the GE_SHORT twins, core
    /// ge_grid `GE_TEXTURES`), and ones whose program has none (the texture
    /// unit's filter).
    pub ge_gather_draws: u32,
    pub ge_gather_missed: u32,
    /// Draws onto the screen reading black texels with a blend that keeps
    /// the target there (core black_texels),
    /// their triangles left out and kept, and the draws left
    /// out whole.
    pub black_draws: u32,
    pub black_culled: u32,
    /// Vertices asked ahead for that (`draw::BLACK_CODES`).
    pub black_coded: u32,
    pub black_kept: u32,
    pub black_skipped: u32,
    /// Of `black_draws`: those drawn only in the tiles where they can sample
    /// non-black texels (draw.rs `BLACK_TILES`), and those tiles.
    pub black_tile_draws: u32,
    pub black_tiles: u32,
    /// Blended draws with triangles whose three corners have alpha 0 (core
    /// zero_alpha), those triangles left
    /// out and the others kept, and the draws left out whole.
    pub alpha0_draws: u32,
    pub alpha0_culled: u32,
    pub alpha0_kept: u32,
    pub alpha0_skipped: u32,
    /// The draws whose vertex alphas were read for it, and the display
    /// thread's time in it (with `drawtiming 1` only, else 0).
    pub alpha0_read: u32,
    pub alpha0_us: u64,
    /// The copies out of PSP RAM made for it (`draw::VertexWindow::fill`)
    /// and their bytes.
    pub alpha0_fills: u32,
    pub alpha0_fill_bytes: u32,
    /// Draws read with a texel test (`draw::texel_test`), and the triangles
    /// it left out (counted in `alpha0_culled` too).
    pub texel0_draws: u32,
    pub texel0_culled: u32,
    /// Draws that lost triangles so because their alpha test fails alpha 0
    /// (`draw::TESTED_TEXELS`; counted in `alpha0_draws` too).
    pub tested0_draws: u32,
    /// Strip draws whose cull came out as a triangle list (the kept
    /// triangles scattered: the strip would have been longer).
    pub alpha0_as_list: u32,
    /// Those read into codes (core `alpha_codes`).
    pub alpha0_coded: u32,
    /// Raw draws drawn as one triangle strip (`stripdraws`), their indices
    /// and the triangle-list corners they replaced.
    pub strip_draws: u32,
    pub strip_indices: u32,
    pub strip_corners: u32,
    /// Draws of the index memo's strips (core `MEMO_STRIP`, debug
    /// `liststrips`) drawn as a strip and their indices; and drawn as the
    /// list of their triangles (callers that need a list, `liststrips 2`).
    pub list_strip_draws: u32,
    pub list_strip_indices: u32,
    pub list_strip_lists: u32,
    /// sceGxmMidSceneFlush calls (frame_loop.rs `MID_FLUSH_PARTS`).
    pub mid_flushes: u32,
    /// Frames drawn in two scenes (`frame_loop::SCENE_SPLIT`).
    pub split_scenes: u32,
    /// Tiles of glow buffers faded (`Draws::fade_by_tile`; 510: all of one).
    pub fade_tiles: u32,
    /// Frames whose screen's depth went from one of its scenes to the next
    /// (`frame_loop::SCENE_DEPTH`).
    pub depth_carry_frames: u32,
    /// Of them with the depth in CDRAM (targets.rs `SplitDepth`).
    pub depth_carry_cdram: u32,
    /// Frames drawn into a screen target in the movies' CDRAM (`targets::SCREEN_CDRAM`).
    pub screen_cdram_frames: u32,
    /// Off-screen scenes given the screen's depth (`Targets::fill_screen_depth`).
    pub depth_fills: u32,
    /// Blocks of 2x2 tiles they were drawn in, where not the whole target
    /// (core `Feedback::depth_tiles`).
    pub depth_fill_tiles: u32,
    /// Off-screen runs drawn before the frame (core `offscreen::run_ahead`).
    pub runs_ahead: u32,
    /// Of them drawn in their framebuffer's next scene (core
    /// `offscreen::join_later`).
    pub runs_joined: u32,
    /// Runs into tiles of an off-screen framebuffer drawn in the scene of
    /// the run before (core `offscreen::tile_runs_end`).
    pub tile_runs_joined: u32,
    /// Frames prepared for a split that never came (the GPU stayed busy).
    pub split_missed: u32,
    /// Stage C (frame_loop/early.rs): frames finished in a scene opened
    /// while the capture still recorded them, draws drawn then, and early
    /// scenes given up (the frame then drawn in full).
    pub early_frames: u32,
    pub early_draws: u32,
    pub early_abandons: u32,
    /// Why `start_early` didn't open a scene (its checks in order: state,
    /// no checkpoint, draw 0 not ready, draw 0 not recorded, no frame slot,
    /// no draw, draw 0 doesn't paint the whole target or draws into the
    /// shown one, no target).
    pub early_refused: [u32; 8],
    /// Early scenes ended as a split's first scene (the GPU idle), and
    /// waits held over their refresh with an early scene open.
    pub early_splits: u32,
    pub early_held: u32,
    /// Early scenes not opened because the frame's end began while the
    /// start waited for the GPU (`frame_pool::fence_frame`, early.rs
    /// `EARLY_RECHECK`).
    pub early_closed: u32,
    /// Textures of frames being recorded looked up while the display waited
    /// (frame_loop/early.rs `prefetch_step`): decoded then, found in the
    /// cache, left to their frame; and the display's time doing it.
    pub prefetch_decodes: u32,
    pub prefetch_cached: u32,
    pub prefetch_skipped: u32,
    pub prefetch_us: u64,
    /// Of the decodes: by the frame's list of textures (`LIST_PREFETCH`).
    pub prefetch_listed: u32,
    /// Frames that waited for the copy of new VRAM textures
    /// (`textures::wait_for_copies`), in how many it didn't come in time, and
    /// the time waited.
    pub copy_waits: u32,
    pub copy_waits_failed: u32,
    pub copy_wait_us: u64,
    /// Time spent re-checking textures between frames (frame_loop/early.rs
    /// `CHECK_AHEAD`).
    pub check_ahead_us: u64,
    /// The display thread's time finding them (vertex alphas read).
    pub opaque_us: u64,
    /// Draws whose fog changes nothing (draw.rs `fog_proven`) proven from
    /// their format's range, proven by reading their positions, read and
    /// not proven, not read (too small last time, or past the budget); the
    /// positions read and the display's time for it.
    pub fog_proof_format: u32,
    pub fog_proof_read: u32,
    pub fog_proof_failed: u32,
    pub fog_proof_skipped: u32,
    pub fog_proof_reads: u32,
    pub fog_proof_us: u64,
    /// Raw draws left out: no vertex program for their format (all
    /// `programs::RAW_PROGRAMS` places taken, or the shaders not ready).
    pub raw_no_program: u32,
    /// Of textures_us: the cache's lookups.
    pub lookup_us: u64,
    /// Of textures_us: palette tables for the frame's index textures.
    pub palette_us: u64,
    /// Of lookup_us: the cache's begin_frame.
    pub begin_tex_us: u64,
    /// Of lookup_us: hashing texture data.
    pub hash_tex_us: u64,
    /// sceGxmEndScene.
    pub end_us: u64,
}

impl RenderStats {
    const ZERO: RenderStats = RenderStats {
        frames: 0,
        total_us: 0,
        textures_us: 0,
        palettes: 0,
        gpu_us: 0,
        draws: 0,
        gxm_draws: 0,
        fallback_frames: 0,
        cpu_frames: 0,
        target_textures: 0,
        target_evictions: 0,
        stale_targets: 0,
        stale_copies: 0,
        missed_passes: 0,
        glow_tile_draws: 0,
        glow_tiles: 0,
        sprite_add_draws: 0,
        max_draws: 0,
        seeded_targets: 0,
        offscreen_frames: 0,
        moved_on_frames: 0,
        begin_us: 0,
        loop_us: 0,
        convert_us: 0,
        indices_us: 0,
        pool_kb: 0,
        pool_waits: 0,
        alpha_tested: 0,
        alpha_test_skipped: 0,
        ring_draws: 0,
        ring_counted: 0,
        plain_draws: 0,
        lit_variant_draws: 0,
        flat_light_draws: 0,
        point_light_draws: 0,
        fixed_color_draws: 0,
        raw_no_program: 0,
        fix_b_draws: 0,
        stencil_fix_draws: 0,
        stencil_own_draws: 0,
        stencil_zero_draws: 0,
        stencil_read_draws: 0,
        stencil_fast_draws: 0,
        stencil_missing_draws: 0,
        generic_draws: 0,
        stencil_tile_draws: 0,
        stencil_tested_tiles: 0,
        stencil_free_tiles: 0,
        mark_passes: 0,
        mark_tiles: 0,
        mark_old_tiles: 0,
        mark_left: 0,
        mark_reads: 0,
        mark_missed: 0,
        mark_checks: 0,
        masked_alpha_tests: 0,
        mask_test_draws: 0,
        plain_program_draws: 0,
        magnified_draws: 0,
        magnified_missed: 0,
        magnified_us: 0,
        cut_draws: 0,
        cut_fast_draws: 0,
        wide_draws: 0,
        cut_off_draws: 0,
        opaque_draws: 0,
        opaque_untested_draws: 0,
        opaque_rows_draws: 0,
        opaque_checked_draws: 0,
        opaque_memo_hits: 0,
        opaque_memo_reads: 0,
        opaque_memo_low: 0,
        opaque_memo_flushes: 0,
        opaque_memo_stale: 0,
        opaque_memo_outside: 0,
        opaque_memo_wide: 0,
        opaque_memo_mismatches: 0,
        opaque_memo_snapshots: 0,
        opaque_memo_capture_spans: 0,
        lowest_untested_draws: 0,
        hidden_draws: 0,
        depth_only_draws: 0,
        hidden_us: 0,
        late_sky_draws: 0,
        late_sky_again: 0,
        late_sky_misfits: 0,
        late_step_passes: 0,
        fresher_waits: 0,
        fresher_missed: 0,
        fresher_behind: 0,
        fresher_us: 0,
        corners_placed: 0,
        corners_left: 0,
        late_sky_us: 0,
        covered_draws: 0,
        tie_draws: 0,
        plane_draws: 0,
        plane_layer_draws: 0,
        covered_tiles: 0,
        flat_draws: 0,
        const_draws: 0,
        add_white_draws: 0,
        vertex_reserves: 0,
        fragment_reserves: 0,
        fragment_kept: 0,
        vertex_reserves_saved: 0,
        kind_draws: 0,
        straight_draws: 0,
        looks: 0,
        near_again: 0,
        reserve_failures: 0,
        white_draws: 0,
        slope_draws: 0,
        slope_missed: 0,
        ge_filter_draws: 0,
        target_gather_draws: 0,
        texel_grid_draws: 0,
        texel_snap_draws: 0,
        texel_snap_parts: 0,
        texel_snap_missed: 0,
        uv_centre_draws: 0,
        uv_centre_generic: 0,
        short_snap_draws: 0,
        pixel_edge_draws: 0,
        uv_shift_missed: 0,
        line_tile_draws: 0,
        color_run_draws: 0,
        color_run_parts: 0,
        cutout_draws: 0,
        unread_color_draws: 0,
        clear_color_draws: 0,
        rejected_color_draws: 0,
        plain_color_draws: 0,
        flat_source_draws: 0,
        raw_colored_draws: 0,
        flat_source_parts: 0,
        near: crate::near_pieces::Counts::NONE,
        near_us: 0,
        ahead_used: 0,
        ahead_begun: 0,
        ahead_late: 0,
        texel_grid_memo_hits: 0,
        texel_grid_turned_down: 0,
        scissor_clips: 0,
        scissor_clip_missed: 0,
        ge_gather_draws: 0,
        ge_gather_missed: 0,
        black_draws: 0,
        black_culled: 0,
        black_coded: 0,
        black_kept: 0,
        black_skipped: 0,
        black_tile_draws: 0,
        black_tiles: 0,
        alpha0_draws: 0,
        alpha0_culled: 0,
        alpha0_kept: 0,
        alpha0_skipped: 0,
        alpha0_read: 0,
        alpha0_us: 0,
        alpha0_fills: 0,
        alpha0_fill_bytes: 0,
        texel0_draws: 0,
        texel0_culled: 0,
        tested0_draws: 0,
        alpha0_as_list: 0,
        alpha0_coded: 0,
        strip_draws: 0,
        strip_indices: 0,
        strip_corners: 0,
        list_strip_draws: 0,
        list_strip_indices: 0,
        list_strip_lists: 0,
        mid_flushes: 0,
        split_scenes: 0,
        fade_tiles: 0,
        depth_carry_frames: 0,
        depth_carry_cdram: 0,
        screen_cdram_frames: 0,
        depth_fills: 0,
        depth_fill_tiles: 0,
        runs_ahead: 0,
        runs_joined: 0,
        tile_runs_joined: 0,
        split_missed: 0,
        early_frames: 0,
        early_draws: 0,
        early_abandons: 0,
        early_refused: [0; 8],
        early_splits: 0,
        early_held: 0,
        early_closed: 0,
        prefetch_decodes: 0,
        prefetch_cached: 0,
        prefetch_skipped: 0,
        prefetch_us: 0,
        prefetch_listed: 0,
        copy_waits: 0,
        copy_waits_failed: 0,
        copy_wait_us: 0,
        check_ahead_us: 0,
        opaque_us: 0,
        fog_proof_format: 0,
        fog_proof_read: 0,
        fog_proof_failed: 0,
        fog_proof_skipped: 0,
        fog_proof_reads: 0,
        fog_proof_us: 0,
        lookup_us: 0,
        palette_us: 0,
        begin_tex_us: 0,
        hash_tex_us: 0,
        end_us: 0,
    };
}

/// The display thread's counters (and `report`'s read-and-reset from
/// another thread, racy as ever: counters only).
static STATS: SingleThreaded<RenderStats> = SingleThreaded::new(RenderStats::ZERO);

/// The display thread's stats. Hold the reference only briefly (no call
/// that may take it again in between).
pub fn stats() -> &'static mut RenderStats {
    // Safe: the display thread's (see the static).
    unsafe { STATS.get() }
}

/// Render timing since the last call, as text into
/// `out` (`size` bytes, NUL-terminated); resets the counters. Returns the
/// length.
///
/// # Safety
/// `out` must hold `size` bytes.
pub unsafe fn report(out: *mut u8, size: i32) -> i32 {
    if out.is_null() || size <= 0 {
        return 0;
    }
    // The display thread may be counting meanwhile (racy, as in C before).
    let shared = STATS.get() as *mut RenderStats;
    let mut s = shared.read_volatile();
    shared.write_volatile(RenderStats::ZERO);
    s.pool_waits = frame_pool::take_waits();
    s.palettes = palettes::take_filled();
    let t = textures::take_counters();
    let frames = s.frames.max(1);
    // Per frame, as the C version printed them (unsigned long: 32 bits).
    let per_frame = |value: u64| (value / frames as u64) as u32;
    let mut memory = sys::SceKernelFreeMemorySizeInfo {
        size: core::mem::size_of::<sys::SceKernelFreeMemorySizeInfo>() as i32,
        size_user: 0,
        size_cdram: 0,
        size_phycont: 0,
    };
    sys::sceKernelGetFreeMemorySize(&mut memory);

    let out = core::slice::from_raw_parts_mut(out, size as usize);
    let mut text = TextBuffer::new(&mut out[..size as usize - 1]);
    let _ = write!(
        text,
        "frames={} avg_total={}us avg_textures={}us avg_decode={}us decodes={} palettes={} refreshes={} avg_refresh={}us ",
        s.frames,
        per_frame(s.total_us),
        per_frame(s.textures_us),
        t.decode_us / frames,
        t.decodes,
        s.palettes,
        t.refreshes,
        if t.refreshes != 0 { t.refresh_us / t.refreshes } else { 0 }
    );
    let _ = write!(
        text,
        "hashed_kb_per_frame={} draws_per_frame={} gxm_draws_per_frame={} ",
        t.hashed_bytes / 1024 / frames,
        s.draws / frames,
        s.gxm_draws / frames
    );
    let _ = write!(
        text,
        "texture_kb={} arena_kb={} evictions={} create_failures={} fallback_frames={} cpu_frames={} target_textures={} free_user_kb={} free_cdram_kb={} target_evictions={} gpu={}us ",
        t.texture_bytes / 1024,
        t.arena_bytes / 1024,
        t.evictions,
        t.create_failures,
        s.fallback_frames,
        s.cpu_frames,
        s.target_textures,
        memory.size_user / 1024,
        memory.size_cdram / 1024,
        s.target_evictions,
        per_frame(s.gpu_us)
    );
    let _ = write!(
        text,
        "begin={}us loop={}us convert={}us indices={}us pool_kb={} pool_waits={} alpha_tested={} alpha_test_skipped={} ring_draws={} ring_counted={} plain_draws={} lit_variant_draws={} flat_light_draws={} point_light_draws={} fixed_color_draws={} fix_b_draws={} cut_draws={} cut_fast_draws={} cut_off_draws={} wide_draws={} opaque_draws={} opaque_untested_draws={} opaque_rows_draws={} opaque_checked_draws={} opaque_memo_hits={} opaque_memo_reads={} opaque_memo_low={} opaque_memo_flushes={} opaque_memo_stale={} opaque_memo_outside={} opaque_memo_wide={} opaque_memo_mismatches={} opaque_memo_snapshots={} opaque_memo_capture_spans={} lowest_untested_draws={} hidden_draws={} depth_only_draws={} hidden={}us late_sky_draws={} late_sky_again={} late_sky_misfits={} late_step_passes={} fresher_waits={}/{}/{} fresher={}us corners_placed={} corners_left={} late_sky={}us flat_draws={} const_draws={} add_white_draws={} white_draws={} slope_draws={} slope_missed={} ge_filter_draws={} target_gather_draws={} texel_grid_draws={} texel_snap_draws={} texel_snap_parts={} texel_snap_missed={} uv_centre_draws={} uv_centre_generic={} short_snap_draws={} pixel_edge_draws={} uv_shift_missed={} line_tile_draws={} color_run_draws={} color_run_parts={} cutout_draws={} unread_color_draws={} clear_color_draws={} rejected_color_draws={} plain_color_draws={} flat_source_draws={} flat_source_parts={} raw_colored_draws={} texel_grid_memo_hits={} texel_grid_turned_down={} quick_turns={} quick_turns_asked={} quick_triangles={} quick_triangles_asked={} scissor_clips={} scissor_clip_missed={} ge_gather_draws={} ge_gather_missed={} black_draws={} black_culled={} black_coded={} black_kept={} black_skipped={} black_tile_draws={} black_tiles={} alpha0_draws={} alpha0_culled={} alpha0_kept={} alpha0_skipped={} alpha0_read={} alpha0={}us alpha0_fills={} alpha0_fill_bytes={} texel0_draws={} texel0_culled={} tested0_draws={} alpha0_as_list={} alpha0_coded={} strip_draws={} strip_indices={} strip_corners={} list_strip_draws={} list_strip_indices={} list_strip_lists={} mid_flushes={} split_scenes={} fade_tiles={} depth_carry_frames={} depth_carry_cdram={} screen_cdram_frames={} depth_fills={} depth_fill_tiles={} runs_ahead={} runs_joined={} tile_runs_joined={} split_missed={} early_frames={} early_draws={} early_abandons={} early_refused={}/{}/{}/{}/{}/{}/{}/{} early_splits={} early_held={} early_closed={} prefetch_decodes={} prefetch_cached={} prefetch_skipped={} prefetch={}us opaque={}us ",
        per_frame(s.begin_us),
        per_frame(s.loop_us),
        per_frame(s.convert_us),
        per_frame(s.indices_us),
        s.pool_kb / frames,
        s.pool_waits,
        s.alpha_tested / frames,
        s.alpha_test_skipped / frames,
        s.ring_draws / frames,
        s.ring_counted / frames,
        s.plain_draws / frames,
        s.lit_variant_draws / frames,
        s.flat_light_draws / frames,
        s.point_light_draws / frames,
        s.fixed_color_draws / frames,
        s.fix_b_draws / frames,
        s.cut_draws / frames,
        s.cut_fast_draws / frames,
        s.cut_off_draws / frames,
        s.wide_draws / frames,
        s.opaque_draws / frames,
        s.opaque_untested_draws / frames,
        s.opaque_rows_draws / frames,
        s.opaque_checked_draws / frames,
        s.opaque_memo_hits / frames,
        s.opaque_memo_reads / frames,
        s.opaque_memo_low / frames,
        s.opaque_memo_flushes / frames,
        s.opaque_memo_stale / frames,
        s.opaque_memo_outside / frames,
        s.opaque_memo_wide / frames,
        s.opaque_memo_mismatches,
        s.opaque_memo_snapshots,
        s.opaque_memo_capture_spans,
        s.lowest_untested_draws / frames,
        s.hidden_draws / frames,
        s.depth_only_draws / frames,
        per_frame(s.hidden_us),
        s.late_sky_draws / frames,
        s.late_sky_again / frames,
        s.late_sky_misfits,
        s.late_step_passes,
        s.fresher_waits,
        s.fresher_missed,
        s.fresher_behind,
        s.fresher_us,
        s.corners_placed / frames,
        s.corners_left / frames,
        per_frame(s.late_sky_us),
        s.flat_draws / frames,
        s.const_draws / frames,
        s.add_white_draws / frames,
        s.white_draws / frames,
        s.slope_draws / frames,
        s.slope_missed / frames,
        s.ge_filter_draws / frames,
        s.target_gather_draws / frames,
        s.texel_grid_draws / frames,
        s.texel_snap_draws / frames,
        s.texel_snap_parts / frames,
        s.texel_snap_missed / frames,
        s.uv_centre_draws / frames,
        s.uv_centre_generic / frames,
        s.short_snap_draws / frames,
        s.pixel_edge_draws / frames,
        s.uv_shift_missed / frames,
        s.line_tile_draws / frames,
        s.color_run_draws / frames,
        s.color_run_parts / frames,
        s.cutout_draws / frames,
        s.unread_color_draws / frames,
        s.clear_color_draws / frames,
        s.rejected_color_draws / frames,
        s.plain_color_draws / frames,
        s.flat_source_draws / frames,
        s.flat_source_parts / frames,
        s.raw_colored_draws / frames,
        s.texel_grid_memo_hits / frames,
        s.texel_grid_turned_down / frames,
        nativeres_core::texel_turns::PLACED.load(core::sync::atomic::Ordering::Relaxed),
        nativeres_core::texel_turns::ASKED.load(core::sync::atomic::Ordering::Relaxed),
        nativeres_core::texel_turns::TRIANGLES.load(core::sync::atomic::Ordering::Relaxed),
        nativeres_core::texel_turns::TRIANGLES_ASKED.load(core::sync::atomic::Ordering::Relaxed),
        s.scissor_clips / frames,
        s.scissor_clip_missed,
        s.ge_gather_draws / frames,
        s.ge_gather_missed / frames,
        s.black_draws / frames,
        s.black_culled / frames,
        s.black_coded / frames,
        s.black_kept / frames,
        s.black_skipped / frames,
        s.black_tile_draws / frames,
        s.black_tiles / frames,
        s.alpha0_draws / frames,
        s.alpha0_culled / frames,
        s.alpha0_kept / frames,
        s.alpha0_skipped / frames,
        s.alpha0_read / frames,
        per_frame(s.alpha0_us),
        s.alpha0_fills / frames,
        s.alpha0_fill_bytes / frames,
        s.texel0_draws / frames,
        s.texel0_culled / frames,
        s.tested0_draws / frames,
        s.alpha0_as_list / frames,
        s.alpha0_coded / frames,
        s.strip_draws / frames,
        s.strip_indices / frames,
        s.strip_corners / frames,
        s.list_strip_draws / frames,
        s.list_strip_indices / frames,
        s.list_strip_lists / frames,
        s.mid_flushes / frames,
        s.split_scenes,
        s.fade_tiles,
        s.depth_carry_frames,
        s.depth_carry_cdram,
        s.screen_cdram_frames,
        s.depth_fills,
        s.depth_fill_tiles,
        s.runs_ahead,
        s.runs_joined,
        s.tile_runs_joined,
        s.split_missed,
        s.early_frames,
        s.early_draws / frames,
        s.early_abandons,
        s.early_refused[0],
        s.early_refused[1],
        s.early_refused[2],
        s.early_refused[3],
        s.early_refused[4],
        s.early_refused[5],
        s.early_refused[6],
        s.early_refused[7],
        s.early_splits,
        s.early_held,
        s.early_closed,
        s.prefetch_decodes,
        s.prefetch_cached,
        s.prefetch_skipped,
        s.prefetch_us,
        per_frame(s.opaque_us)
    );
    let _ = write!(
        text,
        "fogless_format={} fogless_read={} fog_kept={} fog_unread={} fog_reads={} fog_proof={}us ",
        s.fog_proof_format / frames,
        s.fog_proof_read / frames,
        s.fog_proof_failed / frames,
        s.fog_proof_skipped / frames,
        s.fog_proof_reads / frames,
        per_frame(s.fog_proof_us)
    );
    let _ = write!(
        text,
        "stale_targets={} stale_copies={} missed_passes={} glow_tile_draws={} glow_tiles={} sprite_add_draws={} covered_draws={} covered_tiles={} tie_draws={} plane_draws={} plane_layer_draws={} max_draws={} seeded={} offscreen_frames={} lookup={}us tex_begin={}us tex_hash={}us palette={}us tex_finds={} tex_scans={} end={}us",
        s.stale_targets,
        s.stale_copies,
        s.missed_passes,
        s.glow_tile_draws,
        s.glow_tiles,
        s.sprite_add_draws,
        s.covered_draws / frames,
        s.covered_tiles / frames,
        s.tie_draws / frames,
        s.plane_draws / frames,
        s.plane_layer_draws / frames,
        s.max_draws,
        s.seeded_targets,
        s.offscreen_frames,
        per_frame(s.lookup_us),
        per_frame(s.begin_tex_us),
        per_frame(s.hash_tex_us),
        per_frame(s.palette_us),
        t.finds / frames,
        t.scans / frames,
        per_frame(s.end_us)
    );
    if s.raw_no_program > 0 {
        let _ = write!(text, " raw_no_program={}", s.raw_no_program);
    }
    // Totals: frames left out as "moved on", textures kept by their top rows,
    // decodes of only those rows, decodes staged straight into the texture.
    let _ = write!(
        text,
        " moved_on_frames={} kept_drawn={} returned_checks={} top_rows_kept={} top_row_decodes={} staged_into={} checked_ahead={} check_ahead={}us prefetch_listed={} copy_waits={}/{}/{}us",
        s.moved_on_frames, t.kept_drawn, t.returned_checks, t.top_rows_kept, t.top_row_decodes, t.staged_into_textures, t.checked_ahead, s.check_ahead_us / frames as u64,
        s.prefetch_listed, s.copy_waits, s.copy_waits_failed, s.copy_wait_us
    );
    let _ = write!(
        text,
        " stencil_fix_draws={} stencil_zero_draws={} stencil_own_draws={} stencil_read_draws={} stencil_fast_draws={} stencil_missing_draws={} generic_draws={} stencil_tile_draws={} stencil_tiles={}/{} mark_passes={} mark_tiles={}/{} mark_left={}/{} mark_missed={}/{} masked_alpha_tests={} mask_test_draws={} plain_program_draws={} magnified_draws={} magnified_missed={} magnified={}us unpacked={}/{}/{}/{}/{}us",
        s.stencil_fix_draws / frames,
        s.stencil_zero_draws / frames,
        s.stencil_own_draws / frames,
        s.stencil_read_draws / frames,
        s.stencil_fast_draws / frames,
        s.stencil_missing_draws / frames,
        s.generic_draws / frames,
        s.stencil_tile_draws / frames,
        s.stencil_tested_tiles / frames,
        s.stencil_free_tiles / frames,
        s.mark_passes,
        s.mark_tiles / frames,
        s.mark_old_tiles / frames,
        s.mark_left,
        s.mark_reads,
        s.mark_missed,
        s.mark_checks,
        s.masked_alpha_tests / frames,
        s.mask_test_draws / frames,
        s.plain_program_draws / frames,
        s.magnified_draws / frames,
        s.magnified_missed / frames,
        s.magnified_us / frames as u64,
        crate::shaders::UNPACKED_BYTES.load(core::sync::atomic::Ordering::Relaxed),
        crate::shaders::UNPACKED_COUNT.load(core::sync::atomic::Ordering::Relaxed),
        crate::shaders::UNPACK_FAILURES.load(core::sync::atomic::Ordering::Relaxed),
        crate::shaders::UNPACK_LONGEST_US.load(core::sync::atomic::Ordering::Relaxed),
        crate::shaders::UNPACK_BURST_US.load(core::sync::atomic::Ordering::Relaxed)
    );
    let _ = write!(
        text,
        " vertex_reserves={} fragment_reserves={} fragment_kept={} vertex_reserves_saved={} kind_draws={} straight_draws={} looks={} reserve_failures={}",
        s.vertex_reserves / frames,
        s.fragment_reserves / frames,
        s.fragment_kept / frames,
        s.vertex_reserves_saved / frames,
        s.kind_draws / frames,
        s.straight_draws / frames,
        s.looks / frames,
        s.reserve_failures
    );
    let _ = write!(
        text,
        " near_draws={} near_bytes={} near_cut={} near_gone={} near_asked={} near_whole={} near_missed={} near_unknown={} near_kept={} near_busy={} near_wrong={} near_again={} near={}us ahead_begun={} ahead_used={} ahead_late={} ahead_full={}",
        s.near.draws / frames,
        s.near.bytes / frames,
        s.near.cut / frames,
        s.near.gone / frames,
        s.near.asked / frames,
        s.near.whole / frames,
        s.near.missed / frames,
        s.near.unknown / frames,
        s.near.kept / frames,
        crate::near_pieces::KEPT_BUSY.load(core::sync::atomic::Ordering::Relaxed),
        crate::near_pieces::KEPT_WRONG.load(core::sync::atomic::Ordering::Relaxed),
        s.near_again / frames,
        per_frame(s.near_us),
        s.ahead_begun,
        s.ahead_used / frames,
        s.ahead_late / frames,
        crate::draw_ahead::FULL.load(core::sync::atomic::Ordering::Relaxed)
    );
    let _ = write!(text, " ");
    crate::heap::report(&mut text);
    let length = text.len();
    out[length] = 0;
    length as i32
}