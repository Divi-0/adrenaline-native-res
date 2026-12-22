//! Untextured 3D draws that come out the same on both routes stay on the CPU
//! one (core `recorder::RAW_UNTEXTURED`): what looks for them by their corners
//! must go on finding them. The picture of one frame doesn't show it when it
//! doesn't. Skipped without the private test directory's dumps (see
//! regression.rs).

use std::path::Path;
use std::process::Command;

mod common;
use common::{in_parallel, scene_flags, tests_dir};

/// What the replay prints for `scene` on the raw route with `variable` = 1;
/// None without its dump.
fn output_of(scene: &str, variable: &str) -> Option<String> {
    let dump = tests_dir().join(format!("dumps/{scene}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return None;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(&dump)
        .arg(out.join(format!("{}-route.png", scene.replace('/', "-"))))
        .args(["--raw", "--twice"])
        .args(scene_flags(scene))
        .env(variable, "1")
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "{scene}: {}", String::from_utf8_lossy(&output.stderr));
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Need for Speed Underground Rivals fades its glow buffer 040cc000 with an
/// untextured draw (depth test "always", nothing written). Gone raw it was no
/// fade any more, and no frame had a glow buffer (core `feedback`): the glow
/// passes of frames not drawn were not made up for, its fade and its add
/// drawn whole instead of by tile.
#[test]
fn need_for_speed_s_glow_buffer_is_found() {
    const SCENES: [&str; 21] = [
        "career-garage", "career-part-info", "career-race-description", "career-rival-intro", "career-tuning", "menu", "race-banner",
        "race-bridge", "race-city", "race-driving", "race-guard-rail", "race-nexus-east", "race-pause-menu", "race-settings", "race-sign",
        "race-smoke", "race-speed-effect", "race-start", "race-traffic", "race-wall", "title",
    ];
    let lost: Vec<String> = in_parallel(&SCENES, |scene| {
        let text = output_of(&format!("nfs_ULES00025/{scene}"), "REPLAY_FEEDBACK")?;
        let found = text.lines().find(|line| line.starts_with("feedback: Feedback {")).expect("no feedback line").to_string();
        (!found.contains("framebuffer: 040cc000")).then(|| format!("{scene}: {found}"))
    })
    .into_iter()
    .flatten()
    .collect();
    assert!(lost.is_empty(), "no glow buffer in {} scenes:\n{}", lost.len(), lost.join("\n"));
}

/// Kenka Bancho's speech bubbles, a white shape over a black one (no depth
/// test): one color a triangle, so both by the plain color program without a
/// frame read (core `flat_color`).
#[test]
fn kenka_bancho_s_speech_bubbles_take_the_plain_program() {
    for scene in ["kb_ULUS10442/train-slope", "kb_ULUS10442/wipe"] {
        let Some(text) = output_of(scene, "REPLAY_BLEND_STATS") else { continue };
        // "blends without a frame read: 0 cutout draws, 1 of alpha 255, 2 plain, ..."
        let line = text.lines().find(|line| line.starts_with("blends without a frame read: ")).unwrap_or("");
        assert!(line.contains(" 2 plain"), "{scene}: {line:?}");
    }
}
