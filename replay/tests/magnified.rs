//! Draws without a magnified pixel take the programs without the centre
//! texels (core `ge_grid::magnified`; the Vita's plain programs). The replay
//! does the same with `REPLAY_PLAIN_PROGRAMS=1`: every dump must give the
//! very same picture with and without, no pixel the centre texels would have
//! moved may be drawn plain, and most of the frames' pixels must be plain
//! (that is what the programs are for). Skipped without the private test
//! directory's dumps (see regression.rs).

mod common;

use common::{in_parallel, scene_flags, tests_dir};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Replays the dump into `picture`, with the plain programs or not; returns
/// the output.
fn replay(name: &str, dump: &Path, picture: &Path, plain: bool) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_replay"));
    command.arg(dump).arg(picture).args(["--raw", "--twice"]);
    // (Off in every game: on here, the rule itself is tested.)
    command.args(scene_flags(name).into_iter().filter(|&flag| flag != "--no-centre-texels")).arg("--centre-texels");
    if plain {
        command.env("REPLAY_PLAIN_PROGRAMS", "1");
    }
    let output = command.output().expect("can't run replay");
    assert!(output.status.success(), "{name}: replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// "centre texels: <draws> draws with them, <pixels> pixels, <moved> moved;
/// <draws> plain, <pixels> pixels, <missed> missed", the rounds' lines summed.
fn counts(text: &str) -> [u64; 6] {
    let mut sum = [0; 6];
    for line in text.lines().filter_map(|line| line.strip_prefix("centre texels: ")) {
        let numbers = line.split(|c: char| !c.is_ascii_digit()).filter(|part| !part.is_empty()).map(|part| part.parse::<u64>().unwrap());
        for (sum, number) in sum.iter_mut().zip(numbers) {
            *sum += number;
        }
    }
    sum
}

#[test]
fn plain_programs_draw_the_same_picture() {
    let mut dumps = Vec::<(String, PathBuf)>::new();
    for game in std::fs::read_dir(tests_dir().join("dumps")).into_iter().flatten().flatten() {
        for scene in std::fs::read_dir(game.path()).into_iter().flatten().flatten() {
            let path = scene.path();
            if path.extension().is_some_and(|extension| extension == "bin") {
                dumps.push((format!("{}/{}", game.file_name().to_string_lossy(), path.file_stem().unwrap().to_string_lossy()), path));
            }
        }
    }
    dumps.sort();
    if dumps.is_empty() {
        eprintln!("skipped: no dumps");
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let results = in_parallel(&dumps, |(name, dump)| {
        let place = |kind: &str| out.join(format!("{}-{kind}.png", name.replace('/', "-")));
        let (all, plain) = (place("magnified-all"), place("magnified-plain"));
        replay(name, dump, &all, false);
        let counts = counts(&replay(name, dump, &plain, true));
        let same = std::fs::read(&all).unwrap() == std::fs::read(&plain).unwrap();
        let _ = std::fs::remove_file(all);
        let _ = std::fs::remove_file(plain);
        (counts, same)
    });
    let mut problems = Vec::new();
    let mut games = std::collections::BTreeMap::<String, [u64; 6]>::new();
    for ((name, _), (counts, same)) in dumps.iter().zip(&results) {
        let [draws, pixels, moved, plain_draws, plain_pixels, missed] = *counts;
        println!("{name:36} with: {draws:4} draws {pixels:8} px ({moved:7} moved)  plain: {plain_draws:4} draws {plain_pixels:8} px");
        if !same || missed != 0 {
            problems.push(format!("{name}: same picture {same}, {missed} moved pixels drawn plain"));
        }
        for (sum, count) in games.entry(name.split('/').next().unwrap().to_string()).or_default().iter_mut().zip(counts) {
            *sum += count;
        }
    }
    for (game, [_, pixels, moved, _, plain, _]) in &games {
        println!("{game}: {:.1} % of the pixels plain, {:.1} % moved", 100.0 * *plain as f64 / (plain + pixels).max(1) as f64, 100.0 * *moved as f64 / (plain + pixels).max(1) as f64);
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    // Phantasy Star Portable's full-screen layers: the reason for the plain programs.
    if let Some([_, pixels, _, _, plain, _]) = games.get("psp1_ULES01218") {
        assert!(plain > pixels, "only {plain} of {} pixels plain", plain + pixels);
    }
}
