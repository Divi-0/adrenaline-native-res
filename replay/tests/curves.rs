//! The GE's curves (BEZIER, SPLINE; core `patch`). Kenka Bancho's temple
//! yard draws the orange barrier at its gate as six Bezier commands (4 x 4
//! and 4 x 8 control points, 64 steps along u, additive, generated texture
//! coordinates); before 2026-11-28 curves were left out and the barrier was
//! missing. Checked against the dump's stored PSP picture: with curves the
//! barrier's regions (the left two of the second row) come much closer, and
//! no region moves farther. Skipped without the private test directory's
//! files (see regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// The replay's "average difference per region" grid (4 rows of 6) and its
/// frame summary line.
fn region_differences(dump: &Path, picture: &Path, extra: &[&str]) -> (Vec<Vec<f64>>, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_replay")).arg(dump).arg(picture).args(extra).output().expect("can't run replay");
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    let grid: Vec<Vec<f64>> = text
        .lines()
        .skip_while(|line| !line.starts_with("average difference per region"))
        .skip(1)
        .take(4)
        .map(|line| line.split_whitespace().filter_map(|value| value.parse().ok()).collect())
        .collect();
    assert!(grid.len() == 4 && grid.iter().all(|row| row.len() == 6), "no region grid in:\n{text}");
    let summary = text.lines().find(|line| line.starts_with("frame:")).unwrap_or_default().to_string();
    (grid, summary)
}

#[test]
fn the_yard_barrier_is_drawn_from_its_bezier_patches() {
    let dump = tests_dir().join("dumps/kb_ULUS10442/gate.bin");
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let (without, _) = region_differences(&dump, &out.join("curves-off.png"), &["--no-curves"]);
    let (with, summary) = region_differences(&dump, &out.join("curves-on.png"), &[]);
    assert!(summary.contains("curves=6") && summary.contains("curve_draws=9"), "{summary}");
    assert!(!summary.contains("unreadable"), "{summary}");
    let barrier = |grid: &[Vec<f64>]| (grid[1][0] + grid[1][1]) / 2.0;
    println!("barrier regions {:.2} -> {:.2}", barrier(&without), barrier(&with));
    assert!(barrier(&with) < barrier(&without) / 2.0, "barrier regions {:.2} -> {:.2}", barrier(&without), barrier(&with));
    for (row, (old, new)) in without.iter().zip(&with).enumerate() {
        for (column, (old, new)) in old.iter().zip(new).enumerate() {
            assert!(new <= &(old + 0.05), "region {row},{column} moved farther: {old:.2} -> {new:.2}");
        }
    }
}
