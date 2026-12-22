//! REPLAY_PLANE_CHECK=1: core `plane_depth` finds a draw's depth from its
//! vertices' positions alone; here every draw of the frame is asked both
//! that way and as it was found first, from its corners made as the vertex
//! programs make them (`first`, kept as it was), and the two compared (test
//! plane_depth).

use std::sync::atomic::Ordering::Relaxed;

use nativeres_core::frame::{draw_flags, test_flags, Draw, Frame};
use nativeres_core::plane_depth::{self, Depths, Vertices, MOST_RUNS};

type Runs = [(u32, u16); MOST_RUNS];

/// `draw`'s vertices, raw ones read in place from `psp_ram` through a copy.
pub fn vertices<'a>(frame: &'a Frame, draw: &Draw, psp_ram: Option<&'a [u8]>) -> Option<Vertices<'a>> {
    match Vertices::of(frame, draw, psp_ram) {
        Some(Vertices::Raw { bytes, .. }) if psp_ram.is_some() => Some(Vertices::Raw { bytes, burst: Some(copy) }),
        other => other,
    }
}

/// As the Vita's `platform::psp_copy`: from a word, to a word.
pub unsafe fn copy(target: *mut u8, source: *const u8, size: u32) {
    assert!(target as usize & 3 == 0 && source as usize & 3 == 0, "a copy not on words");
    std::ptr::copy_nonoverlapping(source, target, size as usize);
}

/// What the Vita works out for `draw`: its depths and, facing the screen,
/// its layers' runs over `list` (their count).
pub fn depths(frame: &Frame, draw: &Draw, stored: &[u16], vertices: Option<Vertices>, list: &[u16], runs: &mut Runs) -> (Depths, usize) {
    let Some(vertices) = vertices else {
        return (Depths::Several, 0);
    };
    let depths = plane_depth::depths(frame, draw, stored, vertices);
    let count = match vertices {
        Vertices::Raw { bytes, .. } if depths == Depths::Facing => plane_depth::layers(frame, draw, bytes, list, runs),
        _ => 0,
    };
    (depths, count)
}

/// Compares every draw that tests depth; a raw one also as if its vertices
/// were read in place from PSP RAM.
pub fn report(frame: &Frame) {
    let exact = nativeres_core::ge_math::GE_EXACT_DEPTH.swap(0, Relaxed);
    let (mut asked, mut planes, mut layered, mut facing, mut by_corners, mut differ) = (0, 0, 0, 0, 0, 0);
    for (index, draw) in frame.draws().iter().enumerate().filter(|(_, draw)| draw.tests & test_flags::DEPTH_TEST != 0) {
        let stored = frame.stored_indices(draw).unwrap_or_default();
        let list: Vec<u16> = Frame::corners_of_stored(draw, stored).collect();
        let raw = draw.flags & draw_flags::RAW_VERTICES != 0;
        let mut in_place = *draw;
        in_place.flags |= draw_flags::RAW_PSP_RAM;
        let bytes = if raw { frame.raw_bytes().get(draw.first_vertex as usize..) } else { None };
        let ways = [Some((*draw, None)), bytes.map(|bytes| (in_place, Some(bytes)))];
        for (draw, psp_ram) in ways.into_iter().flatten().filter(|(draw, psp_ram)| draw.flags & draw_flags::RAW_PSP_RAM == 0 || psp_ram.is_some()) {
            let (mut was_runs, mut runs) = (Runs::default(), Runs::default());
            let was = first::plane(frame, &draw, psp_ram);
            let was_count = if was.is_none() { first::layers(frame, &draw, &list, &mut was_runs) } else { 0 };
            let at = vertices(frame, &draw, psp_ram);
            for positions in [true, false] {
                plane_depth::POSITIONS_ONLY.store(positions, Relaxed);
                let (now, count) = depths(frame, &draw, stored, at, &list, &mut runs);
                if now.one() != was || count != was_count || runs[..count] != was_runs[..count] {
                    differ += 1;
                    println!("plane check: draw {index} (positions {positions}, in place {}): {now:?}, {count} layers, was {was:?}, {was_count}", psp_ram.is_some());
                }
                facing += (positions && raw && now != Depths::Several) as u32;
            }
            if let (Some(Vertices::Raw { bytes, burst }), Some(blocks)) = (at, frame.raw_transform_of(&draw)) {
                if draw.bones == 0 && nativeres_core::facing::faces_screen(blocks.0, blocks.1) {
                    by_corners += plane_depth::raw_walk(&draw, stored, blocks, bytes, burst).is_none() as u32;
                }
            }
            if was_count != 0 {
                differ += split_halves(frame, &draw, &list, at, index);
                if let (None, Some(grid)) = (psp_ram, nativeres_core::texel_grid::grid_sampling(frame, &draw)) {
                    let lost = untied(frame, &draw, &grid, &list, &was_runs[..was_count]);
                    differ += lost;
                    println!("plane check: draw {index}: layers on the texel grid, {} triangles, {lost} not at their layer's depth", list.len() / 3);
                }
            }
            asked += 1;
            planes += was.is_some() as u32;
            layered += (was_count != 0) as u32;
        }
    }
    plane_depth::POSITIONS_ONLY.store(true, Relaxed);
    nativeres_core::ge_math::GE_EXACT_DEPTH.store(exact, Relaxed);
    println!("plane check: {asked} asked, {planes} at one depth, {layered} in layers, {facing} raw facing ({by_corners} by their corners), {differ} differ");
}

/// The triangles of layered `draw`, on the texel grid, that would not take
/// the depth of their layer (`runs` over its triangle list): the Vita gives
/// it to the triangles by their number, also where their corners are placed
/// (`placed_corners`), so these must be the list's, one by one, each corner
/// at the layer's floored depth.
fn untied(frame: &Frame, draw: &Draw, grid: &nativeres_core::texel_grid::GridSampling, list: &[u16], runs: &[(u32, u16)]) -> u32 {
    let mut corners: Vec<_> = frame.screen_corners(draw).collect();
    if grid.is_placed() && grid.upright && !nativeres_core::texel_grid::placed_corners(frame, draw, grid, None, None, &mut corners) {
        return list.len() as u32 / 3;
    }
    let layer = |triangle: usize| runs.iter().rfind(|run| run.0 as usize <= triangle).map(|run| run.1);
    let tied = corners.chunks(3).enumerate().filter(|(triangle, part)| part.iter().all(|corner| plane_depth::floored(corner.z) == layer(*triangle))).count();
    (list.len() / 3).abs_diff(tied) as u32 + (corners.len() / 3).abs_diff(grid.triangles) as u32
}

/// A layered draw as two, split at every triangle, as the ring of raw
/// vertices splits it where a window ends: each half must take the GE's
/// depths too, as one or in layers. Returns how many don't.
fn split_halves(frame: &Frame, draw: &Draw, list: &[u16], at: Option<Vertices>, index: usize) -> u32 {
    let mut lost = 0;
    for corner in (3..list.len()).step_by(3) {
        for half in [&list[..corner], &list[corner..]] {
            let mut part = *draw;
            part.flags &= !draw_flags::INDEX_RUNS;
            part.index_count = half.len() as u32;
            let (found, count) = depths(frame, &part, half, at, half, &mut Runs::default());
            if found.one().is_none() && count == 0 {
                lost += 1;
                println!("plane check: draw {index} split at triangle {}: {} triangles keep their float depths", corner / 3, half.len() / 3);
            }
        }
    }
    lost
}

/// The check as it was first (2026-12-21), the measure of the one in core.
mod first {
    use std::sync::atomic::Ordering;

    use nativeres_core::frame::{draw_flags, test_flags, Draw, Frame};
    use nativeres_core::plane_depth;

    pub fn plane(frame: &Frame, draw: &Draw, psp_ram: Option<&[u8]>) -> Option<u16> {
        if !plane_depth::PLANE_DEPTH.load(Ordering::Relaxed) || draw.tests & test_flags::DEPTH_TEST == 0 {
            return None;
        }
        if draw.flags & draw_flags::RAW_VERTICES != 0 {
            let (transform, camera) = frame.raw_transform_of(draw)?;
            if draw.bones != 0 || !nativeres_core::facing::faces_screen(transform, camera) {
                return None;
            }
            // The vertices: the frame's copy, or those the GPU reads in PSP RAM
            // (`psp_ram`, vertex 0 at its start).
            let (bytes, window) = match draw.flags & draw_flags::RAW_PSP_RAM {
                0 => (frame.raw_bytes(), draw.first_vertex as usize),
                _ => (psp_ram?, 0),
            };
            let corners = nativeres_core::raw_vertex::RawCorners::new(
                frame,
                draw.first_vertex,
                draw.vertex_format,
                (*transform, *camera),
                nativeres_core::frame::RawColors::default(),
                &[],
                Frame::corners_of_stored(draw, frame.stored_indices(draw)?),
                draw.flags & draw_flags::RAW_SPRITES != 0,
            )
            .over(&bytes[window.min(bytes.len())..]);
            // Facing the screen, every vertex at one model z: one depth, worked
            // out from one triangle, however many there are.
            if one_model_z(frame, draw, bytes, window) {
                return plane_depth::of_corners(corners.take(3).map(|corner| corner.z), 3);
            }
            return plane_depth::of_corners(corners.map(|corner| corner.z), plane_depth::MOST_VERTICES);
        } else if draw.transform == 0 {
            return plane_depth::of_corners(frame.draw_corners(draw).map(|corner| corner.z), usize::MAX);
        }
        plane_depth::of_corners(frame.screen_corners(draw).map(|corner| corner.z), plane_depth::MOST_CORNERS)
    }

    fn one_model_z(frame: &Frame, draw: &Draw, bytes: &[u8], window: usize) -> bool {
        let Some(stored) = frame.stored_indices(draw) else {
            return false;
        };
        let layout = nativeres_core::vertex::VertexFormat(draw.vertex_format).layout();
        let stride = layout.size as usize;
        // Sprites: corner index i is the pair of vertices 2i (A) and 2i + 1 (B).
        let (step, per_index) = if draw.flags & draw_flags::RAW_SPRITES != 0 { (2 * stride, 2) } else { (stride, 1) };
        // The position's z field as it lies in memory (s8, s16 or float: 1, 2 or
        // 4 bytes after x and y): equal bytes, equal model z. Only those bytes
        // are read (the vertices may be uncached PSP RAM).
        let size = [0usize, 1, 2, 4][(draw.vertex_format >> 7 & 3) as usize];
        let at = layout.position_offset as usize + 2 * size;
        if size == 0 {
            return false;
        }
        let mut first: Option<u32> = None;
        for (count, index) in Frame::corners_of_stored(draw, stored).enumerate() {
            if count >= plane_depth::MOST_VERTICES {
                return false;
            }
            for vertex in 0..per_index {
                let offset = window + index as usize * step + vertex * stride + at;
                let Some(field) = bytes.get(offset..offset + size) else {
                    return false;
                };
                let z = field.iter().rev().fold(0u32, |z, &byte| z << 8 | byte as u32);
                if *first.get_or_insert(z) != z {
                    return false;
                }
            }
        }
        first.is_some()
    }

    pub fn layers(frame: &Frame, draw: &Draw, indices: &[u16], runs: &mut [(u32, u16); plane_depth::MOST_RUNS]) -> usize {
        if !plane_depth::PLANE_DEPTH.load(Ordering::Relaxed)
            || draw.tests & test_flags::DEPTH_TEST == 0
            || draw.flags & (draw_flags::RAW_VERTICES | draw_flags::RAW_PSP_RAM | draw_flags::RAW_SPRITES) != draw_flags::RAW_VERTICES
            || draw.bones != 0
            || indices.len() % 3 != 0
            || indices.len() / 3 > plane_depth::MOST_TRIANGLES
        {
            return 0;
        }
        let Some((transform, camera)) = frame.raw_transform_of(draw) else {
            return 0;
        };
        if !nativeres_core::facing::faces_screen(transform, camera) {
            return 0;
        }
        // Depth only: no colour rules (no lighting worked out).
        let mut corners = nativeres_core::raw_vertex::RawCorners::new(
            frame,
            draw.first_vertex,
            draw.vertex_format,
            (*transform, *camera),
            nativeres_core::frame::RawColors::default(),
            &[],
            indices.iter().copied(),
            false,
        );
        let mut count = 0;
        let mut triangle = 0u32;
        while let Some(a) = corners.next() {
            let (Some(b), Some(c)) = (corners.next(), corners.next()) else {
                return 0;
            };
            let depth = match plane_depth::of_corners([a.z, b.z, c.z].into_iter(), 3) {
                Some(depth) => depth,
                None => return 0,
            };
            if count == 0 || runs[count - 1].1 != depth {
                if count == plane_depth::MOST_RUNS {
                    return 0;
                }
                runs[count] = (triangle, depth);
                count += 1;
            }
            triangle += 1;
        }
        // A triangle left out or cut (near plane): the runs would not match the
        // GPU's triangles.
        if corners.left_out || triangle as usize != indices.len() / 3 || count < 2 {
            return 0;
        }
        count
    }
}
