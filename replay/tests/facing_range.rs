//! Which small float layers facing the screen lie past the GE's screen range
//! (core `near_cut::asks_facing`: the Vita leaves their triangles out, in
//! every game), over every stored frame: only Phantasy Star Portable's beam,
//! once it has grown past it. The picture of that frame is pinned in
//! accuracy_pins.rs (`psp1_ULES01218/sweep-end`), and left out whichever way
//! its corners are made. Skipped without the private test directory's dumps
//! (see regression.rs).

use std::path::PathBuf;
use std::process::Command;

mod common;
use common::{in_parallel, tests_dir};

/// Scene, draws past the range.
const PAST: &[(&str, usize)] = &[("psp1_ULES01218/sweep-end", 1)];

#[test]
fn only_the_beam_is_past_the_range() {
    let mut dumps: Vec<(String, PathBuf)> = Vec::new();
    for game in std::fs::read_dir(tests_dir().join("dumps")).into_iter().flatten().flatten() {
        for dump in std::fs::read_dir(game.path()).into_iter().flatten().flatten().map(|entry| entry.path()) {
            if dump.extension().is_some_and(|extension| extension == "bin") {
                dumps.push((format!("{}/{}", game.file_name().to_string_lossy(), dump.file_stem().unwrap().to_string_lossy()), dump));
            }
        }
    }
    if dumps.is_empty() {
        eprintln!("skipped: no dumps in {}", tests_dir().display());
        return;
    }
    dumps.sort();
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let found = in_parallel(&dumps, |(name, dump)| {
        let output = Command::new(env!("CARGO_BIN_EXE_replay"))
            .arg(dump)
            .arg(out.join(format!("{}-range.png", name.replace('/', "-"))))
            .args(["--raw", "--twice"])
            .env("REPLAY_SCREEN_RANGE", "1")
            .output()
            .expect("can't run replay");
        assert!(output.status.success(), "{name}: {}", String::from_utf8_lossy(&output.stderr));
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        let lines: Vec<String> = text.lines().filter_map(|line| line.strip_prefix("screen range: ")).map(str::to_string).collect();
        let asked = lines.iter().find_map(|line| line.strip_suffix(" layers asked")?.parse::<usize>().ok()).expect("no summary");
        (asked, lines.into_iter().filter(|line| line.contains(" past it: ")).collect::<Vec<_>>())
    });
    let mut past = Vec::new();
    for ((name, _), (asked, lines)) in dumps.iter().zip(&found) {
        if *asked != 0 {
            println!("{name}: {asked} layers asked, {} past the range", lines.len());
        }
        lines.iter().for_each(|line| println!("  {line}"));
        if !lines.is_empty() {
            past.push((name.as_str(), lines.len()));
        }
    }
    let expected: Vec<_> = PAST.iter().copied().filter(|(name, _)| dumps.iter().any(|(dump, _)| dump == name)).collect();
    assert_eq!(past, expected);
}

/// The beam grown past the range, thrown away by the GE: as raw vertices, as
/// decoded ones the GPU transforms, and with every corner made by the CPU.
/// Drawn, it whitens the frame (7.6 levels off the stored picture).
#[test]
fn the_beam_past_the_range_is_left_out_on_every_route() {
    let dump = tests_dir().join("dumps/psp1_ULES01218/sweep-end.bin");
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let difference = |name: &str, flags: &[&str]| -> f64 {
        let output = Command::new(env!("CARGO_BIN_EXE_replay"))
            .arg(&dump)
            .arg(out.join(format!("sweep-end-{name}.png")))
            .args(flags)
            .arg("--box=0,0,480,272")
            .output()
            .expect("can't run replay");
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        text.split_once(": abs ").and_then(|(_, rest)| rest.split(' ').next()?.parse().ok()).unwrap_or_else(|| panic!("no box difference:\n{text}"))
    };
    let routes: [(&str, &[&str]); 3] = [("raw", &["--raw", "--twice"]), ("gpu", &[]), ("cpu", &["--cpu-transform"])];
    let found = routes.map(|(name, flags)| (name, difference(name, flags)));
    println!("{found:?}");
    assert!(found.iter().all(|&(_, difference)| difference < 2.0), "{found:?}: the beam is drawn");
}
