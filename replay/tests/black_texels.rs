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

/// Replays the dump into `picture` with REPLAY_BLACK_TEXELS=`on`,
/// REPLAY_BLACK_PARTS=`parts` and REPLAY_BLACK_TILES=`tiles`; returns the output.
fn replay(dump: &Path, picture: &Path, on: &str, parts: &str, tiles: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(dump)
        .arg(picture)
        .args(["--raw", "--twice", "--ge-filter", "--ge-light", "--ge-depth"])
        .env("REPLAY_BLACK_TEXELS", on)
        .env("REPLAY_BLACK_PARTS", parts)
        .env("REPLAY_BLACK_TILES", tiles)
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn black_texel_triangles_change_nothing_in_god_of_wars_shadows() {
    for scene in ["game", "fight"] {
        let dump = tests_dir().join(format!("dumps/gow_UCES00842/{scene}.bin"));
        if dump.exists() {
            check_shadows(scene, &dump);
        } else {
            eprintln!("skipped: no {}", dump.display());
        }
    }
}

/// `dump` without the cull, with it as before 2026-12-23, with the black parts
/// followed closely and with the large triangles drawn by tile: one picture.
fn check_shadows(scene: &str, dump: &Path) {
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    // "black texels: <kept> triangles kept, <culled> culled"
    let left_out = |text: &str| -> u32 {
        text.lines()
            .find_map(|line| line.strip_prefix("black texels: ")?.split_once(" triangles kept, ")?.1.strip_suffix(" culled")?.parse().ok())
            .expect("no black texels summary")
    };
    let passes = |text: &str| text.lines().filter(|line| line.starts_with("black texels: draw ")).count();
    let in_tiles = |text: &str| text.lines().filter(|line| line.starts_with("black tiles: draw ")).count();
    let picture = |name: &str| out.join(format!("gow-black-{scene}-{name}.png"));
    let same = |name: &str| std::fs::read(picture("all")).unwrap() == std::fs::read(picture(name)).unwrap();
    replay(dump, &picture("all"), "0", "1", "1");
    let loose = replay(dump, &picture("loose"), "1", "0", "0");
    let close = replay(dump, &picture("close"), "1", "1", "0");
    let tiles = replay(dump, &picture("tiles"), "1", "1", "1");
    println!("{scene}: {} passes: {} triangles left out, {} with the parts followed closely, {} passes by tile", passes(&close), left_out(&loose), left_out(&close), in_tiles(&tiles));
    // Every tile of the strip is followed, not its first alone (3 passes, 2026-12-23).
    assert!(passes(&close) >= 30, "only {} passes know their black texels", passes(&close));
    assert!(left_out(&close) > left_out(&loose) + 700, "{} against {}: the blobs' parts grow together again?", left_out(&close), left_out(&loose));
    assert!(in_tiles(&tiles) >= 3 && in_tiles(&close) == 0, "{} passes by tile", in_tiles(&tiles));
    for name in ["loose", "close", "tiles"] {
        assert!(same(name), "{scene}: the pictures differ: {name}");
    }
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
