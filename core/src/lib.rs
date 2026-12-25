//! NativeRes core: understands what a PSP game asks the PSP graphics engine
//! (the "GE") to do.
//!
//! This crate has no Vita dependencies, so it builds and is tested on a PC.
//! It never touches memory directly: PSP memory is read through the
//! [`memory::PspMemory`] trait, which the Vita side implements over the
//! emulator's RAM and tests implement over a plain array.
//!
//! How a PSP game draws:
//! 1. It writes a *display list*: an array of 32-bit GE commands in RAM
//!    (see [`command`]).
//! 2. It hands the list to the GE with `sceGeListEnQueue`, optionally with a
//!    *stall address*: the GE executes up to that address and waits. The game
//!    keeps appending commands and moves the stall address forward with
//!    `sceGeListUpdateStallAddr`.
//! 3. When the frame is done, it shows the framebuffer with
//!    `sceDisplaySetFrameBuf`.
//!
//! [`capture::Capture`] follows that sequence of events, walks each list with
//! [`display_list::walk`], and collects per-frame statistics
//! ([`stats::FrameStats`]).

// The NEON intrinsics are still unstable on 32-bit ARM (the Vita build
// uses nightly anyway, for build-std); see transform::RowTransform::clip.
#![cfg_attr(target_arch = "arm", feature(stdarch_arm_neon_intrinsics))]
#![cfg_attr(not(test), no_std)]

pub mod ahead_job;
pub mod alpha_codes;
pub mod bench;
pub mod black_texels;
pub mod blend;
pub mod block_cache;
pub mod called_lists;
pub mod capture;
pub mod class_heap;
pub mod color;
pub mod copy_back;
pub(crate) mod corner_box;
pub mod corner_run;
pub mod covered_tiles;
pub mod copy_tasks;
pub mod copy_watch;
pub mod cycles;
pub mod debug_hooks;
pub mod command;
pub mod display_list;
pub mod display_loop;
pub mod draw_stream;
pub mod drawn_while_shown;
pub mod depth_carry;
pub mod dump;
pub mod early_frame;
pub mod early_palettes;
pub mod event_ring;
pub mod facing;
pub mod feedback;
pub mod flat_color;
pub mod fog_proof;
pub mod frame;
pub mod frame_builder;
pub mod frame_gate;
pub mod frame_pool;
pub mod game_fps;
pub mod game_quirks;
pub mod ge_math;
pub mod ge_context;
pub mod ge_grid;
pub mod ge_state;
pub mod ge_writes;
pub mod heap;
pub mod hidden_draws;
pub mod index_memo;
pub mod join_strips;
pub(crate) mod int_lanes;
pub mod kept;
pub mod late_sky;
pub mod light_kind;
pub mod lighting;
pub mod line;
pub mod list_memo;
pub mod lit_tiles;
pub mod marked_tiles;
pub mod loan;
pub mod log_ring;
pub mod memory;
pub mod menu_layout;
pub mod near_boxes;
pub mod near_cut;
pub mod offscreen;
pub mod opaque_memo;
pub mod opaque_source;
pub mod options;
pub mod options_menu;

pub mod palette_tables;
pub mod patch;
pub mod phase;
pub mod plane_depth;
pub mod prim_batch;
pub mod psp_copy;
pub mod psp_link;
pub mod raw_arena;
pub mod raw_blocks;
pub mod raw_vertex;
pub mod recorder;
pub mod report;
pub mod scissor;
pub mod side_codes;
pub mod snapshot;
pub mod span;
pub mod stats;
pub mod stencil_tiles;
pub mod target_alpha;
pub mod texel_grid;
pub mod texel_turns;
pub mod through_run;
pub mod tie_levels;
pub mod texgen_run;
pub mod texture;
pub mod texture_cache;
pub mod texture_copies;
pub mod texture_leftovers;
pub mod transform;
pub mod triple_buffer;
pub mod uniform_layout;
pub mod vertex;
pub mod vertex_cache;
pub mod vertex_room;
pub mod vram_requests;
pub mod zero_alpha;
