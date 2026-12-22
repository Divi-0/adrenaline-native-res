//! God of War's shadow passes lay each 64x64 shadow tile over the ground
//! with "target x (1 - texel)": triangles that sample only the tile's black
//! texels change nothing, and the Vita leaves them out (core black_texels).
//! The replay does the same with
//! `REPLAY_BLACK_TEXELS=1`: the gameplay dump must give the very same
//! picture with and without, and some triangles must go: also those inside
//! a tile's reach that the tile's blob does not reach, known since the
//! black texels are followed through the game's blur of the strip (core
//! `black_texels::Source`). Skipped
//! without the private test directory's dump (see regression.rs).

use std::path::Path;
use std::process::Command;

mod common;
use common::{in_parallel, scene_flags, tests_dir};

/// Replays the dump into `picture` with REPLAY_BLACK_TEXELS=`on`; returns the output.
fn replay(dump: &Path, picture: &Path, on: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(dump)
        .arg(picture)
        .args(["--raw", "--twice", "--ge-filter", "--ge-light", "--ge-depth"])
        .env("REPLAY_BLACK_TEXELS", on)
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn black_texel_triangles_change_nothing_in_god_of_wars_shadows() {
    let dump = tests_dir().join("dumps/gow_UCES00842/game.bin");
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let (all, culled) = (out.join("gow-black-all.png"), out.join("gow-black-culled.png"));
    replay(&dump, &all, "0");
    let text = replay(&dump, &culled, "1");
    // "black texels: <kept> triangles kept, <culled> culled"
    let left_out: u32 = text
        .lines()
        .find_map(|line| line.strip_prefix("black texels: ")?.split_once(" triangles kept, ")?.1.strip_suffix(" culled")?.parse().ok())
        .expect("no black texels summary");
    // 2026-11-24: 256 of 836 triangles in the dump's three shadow passes and the bloom add;
    // 2026-11-26, with the blur followed: 417.
    assert!(left_out > 300, "only {left_out} triangles left out: the blur's copies paint whole tiles again?");
    assert!(std::fs::read(&all).unwrap() == std::fs::read(&culled).unwrap(), "the pictures differ");
}

/// The blobs of the shadow tiles are raw draws, skinned by the GPU: what each
/// may paint is found from its vertices (core `black_texels::raw_box`), and
/// holds every corner the vertex programs make. With and without the cull the
/// other scenes with shadows give the same picture too.
#[test]
fn what_raw_draws_may_paint_holds_their_corners() {
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let mut jobs = Vec::new();
    for game in ["gow_UCES00842", "psp1_ULES01218"] {
        for file in std::fs::read_dir(tests_dir().join("dumps").join(game)).into_iter().flatten().flatten() {
            if let Some(scene) = file.file_name().to_string_lossy().strip_suffix(".bin") {
                jobs.push(format!("{game}/{scene}"));
            }
        }
    }
    if jobs.is_empty() {
        eprintln!("skipped: no dumps in {}", tests_dir().display());
        return;
    }
    let sums = in_parallel(&jobs, |scene| {
        let run = |on: &str| {
            let picture = out.join(format!("{}-paint-{on}.png", scene.replace('/', "-")));
            let output = Command::new(env!("CARGO_BIN_EXE_replay"))
                .arg(tests_dir().join(format!("dumps/{scene}.bin")))
                .arg(&picture)
                .args(["--raw", "--twice"])
                .args(scene_flags(scene))
                .env("REPLAY_PAINT_AREAS", "1")
                .env("REPLAY_BLACK_TEXELS", on)
                .output()
                .expect("can't run replay");
            assert!(output.status.success(), "{scene}: {}", String::from_utf8_lossy(&output.stderr));
            (String::from_utf8_lossy(&output.stdout).into_owned(), std::fs::read(&picture).unwrap())
        };
        let ((text, all), (culled_text, culled)) = (run("0"), run("1"));
        assert!(all == culled, "{scene}: the pictures differ");
        let lines: Vec<&str> = text.lines().filter(|line| line.starts_with("paint areas: ")).collect();
        // "paint areas: 200 raw draws by their vertices, 430 whole, 0 outside"
        let sum: Vec<u32> = lines.last().expect("no summary").split(' ').filter_map(|word| word.parse().ok()).collect();
        assert_eq!(sum[2], 0, "{scene}: {}", lines.join("\n"));
        println!("{scene}: {}; {}", lines.last().unwrap(), culled_text.lines().find(|line| line.starts_with("black texels: ")).unwrap_or(""));
        (scene.clone(), sum[0])
    });
    // The gameplay dump's ~200 blobs are among them.
    let blobs = sums.iter().find(|(scene, _)| scene == "gow_UCES00842/game").map(|(_, boxed)| *boxed);
    assert!(blobs.is_none_or(|boxed| boxed >= 200), "{blobs:?}");
}
