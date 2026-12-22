//! The depth bias levels of flat draws (core tie_levels), as the Vita sets
//! them, on stored frames: in Need for Speed Underground Rivals' race
//! settings the page's needle (a turned flat quad at the depth of every
//! other 2D layer) goes one level toward passing and the panel and frame
//! drawn over it a level further, so they cover it as on the PSP; the
//! race's minimap box, with nothing turned under it, stays at the exact
//! depth for the line the GPU draws over it, and the player's arrow on it
//! lies at its own depth. Skipped without the private test directory's dumps
//! (see regression.rs).

use std::path::Path;
use std::process::Command;

mod common;
use common::{read_picture, tests_dir};

/// The replay's `tie level:` lines of a scene (None: no dump), as
/// (draw, units).
fn levels(scene: &str) -> Option<Vec<(usize, i32)>> {
    levels_with(scene, &[])
}

/// `levels` with more replay `flags`.
fn levels_with(scene: &str, flags: &[&str]) -> Option<Vec<(usize, i32)>> {
    let dump = tests_dir().join(format!("dumps/{scene}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return None;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(&dump)
        .arg(out.join(format!("tie-levels-{}{}.png", scene.replace('/', "-"), flags.concat())))
        .args(["--raw", "--twice"])
        .args(flags)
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
}

/// The player's arrow on the minimap (untextured, turned, drawn with "<="
/// nearer than the box and the line under it). It took a bias level while
/// its corners were made on the CPU; since untextured 3D draws whose depth
/// counts go raw (core `recorder::RAW_UNTEXTURED`, 2026-12-21) the GPU
/// makes them and its one depth comes from the viewport (core
/// `plane_depth`), the exact number of every draw at that depth: a level has
/// nothing to make up for there.
#[test]
fn the_race_minimap_s_arrow_lies_at_its_own_depth() {
    const SCENE: &str = "nfs_ULES00025/race-city";
    const RAW_VERTICES: u32 = 1 << 12;
    let dump = tests_dir().join(format!("dumps/{SCENE}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    // Per draw that tests depth: its flags and its depth from the viewport;
    // and the picture.
    let replay = |name: &str, flags: &[&str]| {
        let picture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression").join(name);
        std::fs::create_dir_all(picture.parent().unwrap()).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_replay"))
            .args([&dump, &picture])
            .args(["--raw", "--twice"])
            .args(flags)
            .env("REPLAY_PLANES", "1")
            .output()
            .expect("can't run replay");
        assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
        // "plane: draw 722 flags 02001202 transform 400 corners 3 plane Some(24144) ..."
        let planes: Vec<(usize, u32, String)> = String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|line| line.strip_prefix("plane: draw "))
            .map(|line| {
                let words: Vec<&str> = line.split(' ').collect();
                (words[0].parse().unwrap(), u32::from_str_radix(words[2], 16).unwrap(), words[8].to_string())
            })
            .collect();
        (planes, read_picture(&picture))
    };
    let (planes, picture) = replay("tie-arrow.png", &[]);
    let draw = |planes: &[(usize, u32, String)], number: usize| {
        let (_, flags, plane) = planes.iter().find(|(index, ..)| *index == number).unwrap_or_else(|| panic!("draw {number} tests no depth"));
        (flags & RAW_VERTICES != 0, plane.clone())
    };
    // The box, the line over it, the arrow, the line's rest.
    assert_eq!(draw(&planes, 720), (false, "Some(31042)".into()));
    assert_eq!(draw(&planes, 721), (true, "Some(31042)".into()));
    assert_eq!(draw(&planes, 722), (true, "Some(24144)".into()), "the arrow");
    assert_eq!(draw(&planes, 723), (true, "Some(31042)".into()));
    assert_eq!(levels(SCENE), Some(vec![]));
    // It is there, over the box: 169 of our pixels in its orange, those of
    // the CPU route's arrow and two more at its edge.
    let (old_planes, old_picture) = replay("tie-arrow-cpu.png", &["--no-raw-colored"]);
    assert_eq!(draw(&old_planes, 722), (false, "Some(24144)".into()));
    assert_eq!(levels_with(SCENE, &["--no-raw-colored"]), Some(vec![(722, -2)]));
    let orange = |picture: &[[u8; 4]]| picture.iter().filter(|pixel| pixel[..3] == [255, 130, 0]).count();
    assert_eq!((orange(&picture), orange(&old_picture)), (169, 167));
    let differing: Vec<(usize, usize)> = (0..picture.len()).filter(|&at| picture[at] != old_picture[at]).map(|at| (at % 960, at / 960)).collect();
    assert_eq!(differing, [(94, 453), (108, 454)]);
}

#[test]
fn other_games_frames_take_no_level() {
    for scene in ["mhf_ULES00318/village", "kb_ULUS10442/yard", "ff1_ULES00986/field", "mtx_ULES00581/race-start", "gow_UCES00842/game"] {
        if let Some(levels) = levels(scene) {
            assert!(levels.is_empty(), "{scene}: {levels:?}");
        }
    }
}
