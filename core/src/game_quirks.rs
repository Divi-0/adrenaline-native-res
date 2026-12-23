//! Per-game choices, by the game's title ID (Adrenaline's, e.g. "UCES00842").
//!
//! Everything here is a way of drawing that is NOT the default for all games,
//! because it costs too much GPU time to give it to games that don't need it
//! (as PPSSPP's compat.ini does for its depth flags).

/// Games drawn with the PSP's whole-unit depth (the depth-writing GPU
/// programs, vita/src/shaders.rs `Twin`):
/// vertex depth floored, the plane taken at the PSP pixel's centre and
/// floored, written by the fragment programs. Not bit-exact with the PSP
/// (float vertex maths: ~91 % of God of War's title depth exact), but near-
/// coplanar draws tie as on the PSP. It turns off the GPU's early depth test
/// (God of War's title 81 -> 165 ms GPU, 2026-11-23), so only for games whose
/// picture needs it (2026-11-24). Every other game keeps the float depth.
///
/// - God of War: Chains of Olympus: the title fence's rail boxes tie with the
///   planks (z-fighting the PSP decides by whole units). Every version PPSSPP's
///   compat.ini lists (2026-11-24); only UCES00842 (Europe) tested on the Vita.
///
/// These games' program set also filters every texture as the GE does
/// (GE_FILTER in the textured fragment programs' PSP-depth twins: four point
/// samples, 1/16 positions, each lerp truncated; nativeres_textured_f.cg
/// `GeTexel`): God of War's clut textures, doubled by "modulate x2", came out
/// brighter with the Vita's rounding filter (title vs Sony's own VRAM 3.48 ->
/// 2.87 in the replay; God of War only,
/// 2026-11-24). It costs GPU time (four dependent reads a pixel).
const PSP_DEPTH_GAMES: &[&[u8]] = &[
    // God of War: Chains of Olympus: discs (Europe, US, Asia, Japan, Korea).
    b"UCES00842", b"UCET00844", b"UCUS98653", b"UCAS40198", b"UCAS40191", b"ULJM05348", b"ULJM05438", b"UCKS45084",
    // ... PSN downloads (EBOOT.PBP: the ID from its PARAM.SFO, psp/src/main.rs
    // sfo_title_id; no EBOOT tested) and demos.
    b"NPUG80325", b"NPEG00023", b"NPHG00027", b"NPHG00028", b"NPJH50170",
    b"UCUS98705", b"UCUS98713", b"UCED00970", b"UCED00971",
];

/// Whether the game `title_id` (NUL-terminated or not) is drawn with the
/// PSP's whole-unit depth (`PSP_DEPTH_GAMES`).
pub fn psp_depth(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    PSP_DEPTH_GAMES.contains(&&title_id[..length])
}

/// Games whose raw draws with vertices in PSP VRAM are NOT drawn by the GPU
/// straight from the PSP plugin's VRAM copy (`raw_arena::VRAM_DIRECT`, plan
/// A4) but copied out of it as before. Every other game draws from the copy:
/// the copy is read up to ~70 ms after the frame was recorded, and the
/// plugin's copy hold keeps that exact (it waits before writing changed bytes
/// into a block drawn from the copy, and only blocks unchanged for
/// `psp_copy::STABLE_FLIPS` flips are drawn from it).
///
/// - Monster Hunter Freedom (ULES00318): its models live in VRAM (~1 MiB of
///   copy tasks a frame); quest walk 19.0 -> ~15 ms, the copier 14.7 -> 0.5 ms
///   a frame, GPU 31.9 -> 29.5 ms (2026-11-30).
/// - MTX (ULES00581): rewrites two blocks of display lists every frame (copied,
///   never held for); race walk p50 24.8 -> 17.3 ms, copier 19-21 -> 12 ms a
///   frame, 30 fps, no holds (2026-12-01).
/// - God of War, Final Fantasy, Kenka Bancho: nothing of theirs is drawn
///   from the copy (no change).
///
/// A game listed here goes back to copies (e.g. if its waits cost frames).
const VRAM_DIRECT_EXCLUDED: &[&[u8]] = &[];

/// Whether the game `title_id` (NUL-terminated or not) draws VRAM vertices
/// from the plugin's copy (every game not in `VRAM_DIRECT_EXCLUDED`).
pub fn vram_direct(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    !VRAM_DIRECT_EXCLUDED.contains(&&title_id[..length])
}

/// Games whose draws the GPU transforms (`draw_flags::RAW_VERTICES`) are
/// looked through for triangles next to the camera, which the GE cuts or
/// throws away its own way (`near_cut`). The search reads every vertex a
/// draw that may reach the camera uses, from uncached PSP memory: Monster
/// Hunter Freedom's village fly-over lost 6 of its 30 frames a second to it
/// and not one pixel changed (2026-12-12). So only games whose picture needs
/// it; triangles cut on the CPU are cut the GE's way in every game.
///
/// - Need for Speed Underground Rivals: walls and signs next to the car in
///   other colours, guard rails the PSP doesn't show, a lit window missing.
///   Every disc (Europe, US, Korea, Japan); only ULES00025 tested.
const NEAR_CUT_GAMES: &[&[u8]] = &[b"ULES00025", b"ULUS10007", b"ULKS46004", b"ULJM05008", b"ULJM08003"];

/// Whether the game `title_id` (NUL-terminated or not) has its raw draws
/// looked through for triangles next to the camera (`NEAR_CUT_GAMES`).
pub fn near_cut(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    NEAR_CUT_GAMES.contains(&&title_id[..length])
}

/// Games whose screen targets hold 565 pixels while all draws are cut to
/// that format (renderer `targets::NARROW_TARGETS`): the GPU's time in Need
/// for Speed Underground Rivals' race, the same pixels.
const NARROW_TARGET_GAMES: &[&[u8]] = NEAR_CUT_GAMES;

/// Whether the game `title_id` (NUL-terminated or not) is one of them.
pub fn narrow_targets(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    NARROW_TARGET_GAMES.contains(&&title_id[..length])
}

/// Games one of whose screen targets lies in the CDRAM kept for movies while
/// none starts (renderer `targets::SCREEN_CDRAM`): those that draw the
/// screen in several scenes a frame and read it in between, and leave the
/// reserve alone otherwise (Need for Speed's race has its depth there).
/// All 2 MiB of the reserve go to it: only for games tried with that.
///
/// None yet. God of War: Chains of Olympus draws the screen in three scenes
/// and makes its bloom from it (-4 ms on a paused frame, every other frame
/// live), but then no CDRAM is free during play, and Adrenaline's menu, the
/// PS button and suspend have not been tried that way.
const SCREEN_CDRAM_GAMES: &[&[u8]] = &[];

/// Whether the game `title_id` (NUL-terminated or not) is one of them.
pub fn screen_in_cdram(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    SCREEN_CDRAM_GAMES.contains(&&title_id[..length])
}

/// Games that call the same lists several times a frame, only their world
/// matrix changed: the later calls are taken from the first (`list_memo`).
/// Of the games tested only Need for Speed Underground Rivals (more than
/// half of a race frame's commands); the others' walks would pay for the
/// look-up and find nothing.
const REPEATED_LIST_GAMES: &[&[u8]] = NEAR_CUT_GAMES;

/// Whether the game `title_id` (NUL-terminated or not) is one of them.
pub fn repeated_lists(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    REPEATED_LIST_GAMES.contains(&&title_id[..length])
}

/// The part of VRAM the game `title_id` (NUL-terminated or not) keeps all
/// its palettes in, if it has one: copied as a whole for the walk instead of
/// palette by palette (`vram_requests::PalettePool`, which says why).
///
/// The most it may take; it starts where the textures end.
///
/// - Need for Speed Underground Rivals: palettes from VRAM's end down to
///   0x041F3EA0 at most (Nexus East, 17 dumps, 2026-12-16); 0x041F4800 in
///   the menus and on the other tracks dumped.
pub fn palette_pool(title_id: &[u8]) -> Option<crate::vram_requests::VramRange> {
    use crate::vram_requests::{VramRange, VRAM_SIZE};
    const NFS_POOL: u32 = 0x1F_2000;
    near_cut(title_id).then_some(VramRange { offset: NFS_POOL, size: VRAM_SIZE - NFS_POOL })
}

/// Games whose normal and additive blends into 8-bit targets are worked out
/// as the GE does in every frame (`frame::wide_variant`: each term cut to its
/// whole part, where GXM rounds the whole blend once). Every other game has
/// them only while it reads its targets' alpha: MTX's paused race paid 4 ms
/// of GPU time for them, past its 30 pictures a second (2026-11-23).
///
/// - Persona 2: Eternal Punishment (ULJM06081): dark panels and shadows laid
///   over each other, every layer half a level brighter than the GE's: its
///   Arcana list 0.27 levels too bright, with them 0.01. Battle 7.1 -> 12.3 ms
///   of GPU time, still 30 pictures a second (2026-12-19).
const EXACT_BLEND_GAMES: &[&[u8]] = &[b"ULJM06081"];

/// Whether the game `title_id` (NUL-terminated or not) is one of them.
pub fn exact_blends(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    EXACT_BLEND_GAMES.contains(&&title_id[..length])
}

/// Games drawn without the GE's corner positions and texel rules (ge_math
/// `GE_POSITIONS`, ge_grid `CENTRE_TEXELS`), at our float positions as
/// before 2026-12-21. None: Kenka Bancho (ULUS10442) was here, farther from
/// Sony's pictures with them alone (word game 1.22 -> 1.31, move list glow
/// 0.93 -> 1.01); with the texel offset too (`SHIFTED_GAMES`) its pins hold.
const FLOAT_POSITION_GAMES: &[&[u8]] = &[];

/// Whether the game `title_id` (NUL-terminated or not) is drawn with the
/// GE's positions and centre texels (not one of `FLOAT_POSITION_GAMES`).
pub fn ge_positions(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    !FLOAT_POSITION_GAMES.contains(&&title_id[..length])
}

/// Games drawn with the mean of the GE's cut to 1/16 texel taken off their
/// texture coordinates (ge_grid `TEXEL_SHIFT`): those whose pictures get
/// closer to Sony's with it at the PSP's resolution, on the Vita as in the
/// replay (2026-12-22):
///
/// - Phantasy Star Portable (ULES01218): hub 3.623 -> 3.574, title 4.413 ->
///   4.366, every scene closer.
/// - Kenka Bancho (ULUS10442), with the GE's positions, on the Vita: moves
///   0.772 -> 0.538, word game 1.183 -> 1.061, shop 0.330 -> 0.304.
///
/// Not Need for Speed Underground Rivals (ULES00025): closer in the replay
/// (guard rail 2.957 -> 2.663, tyre smoke 4.300 -> 3.849), farther on the
/// Vita in three of four frames of the race (1.840 -> 1.934, 1.959 -> 2.053,
/// 2.444 -> 2.449; one 2.198 -> 2.185).
///
/// The offset is the GE's in every game (the coordinates of its own planes,
/// cut, lie 0.02 .. 0.04 texel below ours on average), but others get farther
/// off: Final Fantasy's field 2.119 -> 2.142 and Monster Hunter's camp 5.363
/// -> 5.388, all of it by one full-screen blended layer each, which the
/// offset makes 0.05 .. 0.08 level brighter where our picture is 0.5 .. 0.8
/// level too bright already. (Monster Hunter's intro, 12.577 -> 12.629, by
/// its terrain.) No property of the draws was found that tells the two kinds
/// apart.
const SHIFTED_GAMES: &[&[u8]] = &[b"ULES01218", b"ULUS10442"];

/// Whether the game `title_id` (NUL-terminated or not) is one of them.
pub fn texel_shift(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    SHIFTED_GAMES.contains(&&title_id[..length])
}

/// Games whose bilinear textures are filtered as the GE filters them (ge_grid
/// `GE_TEXTURES`): 1/16 texel steps, each mix cut, where the texture unit
/// rounds. It costs ~23 instructions a pixel (on the Vita, frozen: title 16.2
/// -> 23.7 ms GPU, menu 22.4 -> 36.7), so only for games it was decided for:
///
/// - Phantasy Star Portable (ULES01218): the texture unit's picture is 0.1 ..
///   0.4 level brighter than Sony's, this one 0.0 .. 0.06 (2026-12-23).
///
/// (God of War's program set filters so by itself: `PSP_DEPTH_GAMES`.)
const GE_TEXTURE_GAMES: &[&[u8]] = &[b"ULES01218"];

/// Whether the game `title_id` (NUL-terminated or not) is one of them.
pub fn ge_textures(title_id: &[u8]) -> bool {
    let length = title_id.iter().position(|&byte| byte == 0).unwrap_or(title_id.len());
    GE_TEXTURE_GAMES.contains(&&title_id[..length])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_game_has_the_ges_positions() {
        for game in [&b"ULUS10442\0"[..], b"ULUS10442", b"ULES00318\0", b"ULES00581", b"ULES00986", b"UCES00842", b"ULES00025", b"ULJM06081", b"ULES01218", b"\0", b""] {
            assert!(ge_positions(game));
        }
    }

    #[test]
    fn only_listed_games_filter_as_the_ge() {
        assert!(ge_textures(b"ULES01218\0") && ge_textures(b"ULES01218"));
        for other in [&b"ULUS10442\0"[..], b"ULES00986", b"ULES00318", b"ULES00025", b"ULES00581", b"ULJM06081", b"UCES00842", b"\0", b""] {
            assert!(!ge_textures(other), "{:?}", other);
        }
    }

    #[test]
    fn only_listed_games_shift_their_texture_coordinates() {
        for game in [&b"ULES01218\0"[..], b"ULES01218", b"ULUS10442"] {
            assert!(texel_shift(game), "{:?}", game);
        }
        for other in [&b"ULES00986\0"[..], b"ULES00318", b"ULES00025", b"ULES00581", b"ULJM06081", b"UCES00842", b"\0", b""] {
            assert!(!texel_shift(other), "{:?}", other);
        }
    }

    #[test]
    fn only_listed_games_blend_as_the_ge_in_every_frame() {
        assert!(exact_blends(b"ULJM06081\0") && exact_blends(b"ULJM06081"));
        for other in [&b"ULES00318\0"[..], b"ULES00581", b"ULES00986", b"UCES00842", b"ULUS10442", b"ULES00025", b"\0", b""] {
            assert!(!exact_blends(other), "{:?}", other);
        }
    }

    #[test]
    fn no_game_keeps_a_screen_in_the_movies_cdram_by_default() {
        for game in [&b"UCES00842\0"[..], b"UCES00842", b"ULES00318\0", b"ULES00025", b"\0", b""] {
            assert!(!screen_in_cdram(game), "{:?}", game);
        }
    }

    #[test]
    fn only_listed_games_are_looked_through_for_near_triangles() {
        for nfs in [&b"ULES00025\0"[..], b"ULES00025", b"ULUS10007"] {
            assert!(near_cut(nfs) && narrow_targets(nfs) && repeated_lists(nfs) && palette_pool(nfs).is_some(), "{:?}", nfs);
        }
        for other in [&b"ULES00318\0"[..], b"ULES00581", b"UCES00842", b"ULUS10442", b"\0", b""] {
            assert!(!near_cut(other) && !narrow_targets(other) && !repeated_lists(other) && palette_pool(other).is_none(), "{:?}", other);
        }
    }

    #[test]
    fn every_game_draws_vram_from_the_copy() {
        for game in [&b"ULES00318\0"[..], b"ULES00318", b"ULES00581\0", b"UCES00842", b"ULES00986", b"ULES01213", b"ULUS10442", b"\0", b""] {
            assert!(vram_direct(game), "{:?}", game);
        }
    }

    #[test]
    fn only_listed_games_get_the_psp_depth() {
        assert!(psp_depth(b"UCES00842\0"));
        assert!(psp_depth(b"UCES00842"));
        // Every version of God of War: Chains of Olympus PPSSPP's compat.ini lists.
        for gow in [
            &b"UCES00842"[..], b"UCET00844", b"UCUS98653", b"UCAS40198", b"UCAS40191", b"ULJM05348", b"ULJM05438",
            b"UCKS45084", b"NPUG80325", b"NPEG00023", b"NPHG00027", b"NPHG00028", b"NPJH50170", b"UCUS98705",
            b"UCUS98713", b"UCED00970", b"UCED00971",
        ] {
            assert!(psp_depth(gow), "{:?}", gow);
        }
        for other in [&b"ULES00318\0"[..], b"ULES00581\0", b"ULES00986\0", b"ULES00987\0", b"ULES01213\0", b"ULES00025\0", b"\0", b""] {
            assert!(!psp_depth(other), "{:?}", other);
        }
    }
}
