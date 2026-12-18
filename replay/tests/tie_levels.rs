//! The depth bias levels of flat draws (core tie_levels), as the Vita sets
//! them, on stored frames: in Need for Speed Underground Rivals' race
//! settings the page's needle (a turned flat quad at the depth of every
//! other 2D layer) goes one level toward passing and the panel and frame
//! drawn over it a level further, so they cover it as on the PSP; the
//! race's minimap box, with nothing turned under it, stays at the exact
//! depth for the line the GPU draws over it. Skipped without the private
//! test directory's dumps (see regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// The replay's `tie level:` lines of a scene (None: no dump), as
/// (draw, units).
fn levels(scene: &str) -> Option<Vec<(usize, i32)>> {
    let dump = tests_dir().join(format!("dumps/{scene}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return None;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(&dump)
        .arg(out.join("tie-levels.png"))
        .args(["--raw", "--twice"])
        .env("REPLAY_TIE_LEVELS", "1")
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(text.contains("tie levels: "), "no summary line");
    // "tie level: draw 382 bias [0, -2] plain [0, 0] ..."
    Some(
        text.lines()
            .filter_map(|line| line.strip_prefix("tie level: draw "))
            .map(|line| {
                let mut words = line.split([' ', ',', '[', ']']).filter(|word| !word.is_empty());
                let draw = words.next().unwrap().parse().unwrap();
                let units = words.nth(2).unwrap().parse().unwrap();
                (draw, units)
            })
            .collect(),
    )
}

#[test]
fn the_race_settings_panel_passes_over_the_turned_needle() {
    let Some(levels) = levels("nfs_ULES00025/race-settings") else { return };
    let units = |draw: usize| levels.iter().find(|(index, _)| *index == draw).map(|(_, units)| *units);
    // The needle (draw 382): toward passing over the page's dark layer.
    assert_eq!(units(382), Some(-2));
    // The see-through black, the panel and the frame's left piece over it:
    // past what the needle wrote, and level with each other.
    let panel = units(391).expect("the panel has no level");
    assert!(panel <= -4, "{panel}");
    assert_eq!(units(390), Some(panel));
    assert_eq!(units(398), Some(panel));
    // The page's dark layer under the needle keeps the exact depth.
    assert_eq!(units(349), None);
}

#[test]
fn the_race_minimap_keeps_the_exact_depth() {
    for scene in ["nfs_ULES00025/race-start", "nfs_ULES00025/race-driving", "nfs_ULES00025/race-traffic"] {
        let Some(levels) = levels(scene) else { return };
        assert!(levels.is_empty(), "{scene}: {levels:?}");
    }
    // With the player's arrow on the minimap (turned, nearer than the box
    // and the line): the arrow alone.
    let Some(levels) = levels("nfs_ULES00025/race-city") else { return };
    assert_eq!(levels, [(722, -2)]);
}

#[test]
fn other_games_frames_take_no_level() {
    for scene in ["mhf_ULES00318/village", "kb_ULUS10442/yard", "ff1_ULES00986/field", "mtx_ULES00581/race-start", "gow_UCES00842/game"] {
        if let Some(levels) = levels(scene) {
            assert!(levels.is_empty(), "{scene}: {levels:?}");
        }
    }
}
