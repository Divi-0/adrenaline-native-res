//! A draw's one floored depth and its layers' (core `plane_depth`), found
//! from the vertices' positions alone, over every draw of every stored
//! frame: the same as from the corners made as the vertex programs make them
//! (replay `REPLAY_PLANE_CHECK`, src/plane_check.rs), also for raw vertices
//! read in place from PSP RAM. A layered draw on the texel grid keeps its
//! layers' depths, its corners placed or not (`untied` there). Skipped without the private test directory's
//! dumps (see regression.rs).

mod common;

use std::path::Path;
use std::process::Command;

#[test]
fn every_draw_s_depth_is_the_one_of_its_corners() {
    let mut scenes: Vec<String> = Vec::new();
    for game in std::fs::read_dir(common::tests_dir().join("dumps")).into_iter().flatten().flatten() {
        for file in std::fs::read_dir(game.path()).into_iter().flatten().flatten() {
            if let Some(scene) = file.file_name().to_string_lossy().strip_suffix(".bin") {
                scenes.push(format!("{}/{scene}", game.file_name().to_string_lossy()));
            }
        }
    }
    scenes.sort();
    if scenes.is_empty() {
        eprintln!("skipped: no dumps in {}", common::tests_dir().display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression/plane-depth");
    std::fs::create_dir_all(&out).unwrap();
    let jobs: Vec<_> = scenes.iter().flat_map(|scene| common::MODES.iter().map(move |mode| (scene, mode))).collect();
    let sums = common::in_parallel(&jobs, |(scene, mode)| {
        let output = Command::new(env!("CARGO_BIN_EXE_replay"))
            .arg(common::tests_dir().join(format!("dumps/{scene}.bin")))
            .arg(out.join(format!("{}{}.png", scene.replace('/', "-"), mode.suffix)))
            .args(mode.flags)
            .args(common::scene_flags(scene))
            .env("REPLAY_PLANE_CHECK", "1")
            .output()
            .expect("can't run replay");
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        assert!(output.status.success(), "{scene}: {}", String::from_utf8_lossy(&output.stderr));
        // "plane check: 129 asked, 63 at one depth, 0 in layers, 110 raw facing (0 by their corners), 0 differ"
        let lines: Vec<&str> = text.lines().filter(|line| line.starts_with("plane check: ")).collect();
        let sum: Vec<u32> = lines.last().expect("no summary").split([' ', '(']).filter_map(|word| word.parse().ok()).collect();
        println!("{scene}{}: {}", mode.suffix, lines.last().unwrap());
        assert_eq!(sum[5], 0, "{scene}{}: {}", mode.suffix, lines.join("\n"));
        sum
    });
    let total: Vec<u32> = (0..6).map(|k| sums.iter().map(|sum| sum[k]).sum()).collect();
    println!("{} replays: {total:?}", sums.len());
    // The test means something: draws of each kind were compared.
    assert!(total[1] > 100 && total[3] > 100, "{total:?}");
}
