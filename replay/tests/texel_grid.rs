//! Draws one texel per PSP pixel at the texel centres take the nearest
//! texel (core `texel_grid`): there the PSP's bilinear filter returns the
//! texel itself, while ours at 2x mixed in a quarter of the neighbours and
//! paled one-texel details (Kenka Bancho's HUD flame outlines, its name
//! entry portrait). Checked against the dumps' stored PSP pictures: closer
//! overall and in the HUD, no region farther. Skipped without the private
//! test directory's files (see regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// The replay's "average difference per region" grid (4 rows of 6).
fn region_differences(dump: &Path, picture: &Path, extra: &[&str]) -> Vec<Vec<f64>> {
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
    grid
}

fn mean(grid: &[Vec<f64>]) -> f64 {
    grid.iter().flatten().sum::<f64>() / 24.0
}

/// (old, new) region grids of a scene of Kenka Bancho, or `None` without its dump.
fn old_and_new(scene: &str) -> Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let dump = tests_dir().join(format!("dumps/kb_ULUS10442/{scene}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return None;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let old = region_differences(&dump, &out.join(format!("grid-{scene}-off.png")), &["--no-texel-grid"]);
    let new = region_differences(&dump, &out.join(format!("grid-{scene}-on.png")), &[]);
    for (row, (old, new)) in old.iter().zip(&new).enumerate() {
        for (column, (old, new)) in old.iter().zip(new).enumerate() {
            assert!(new <= &(old + 0.05), "{scene}: region {row},{column} moved farther: {old:.2} -> {new:.2}");
        }
    }
    Some((old, new))
}

#[test]
fn the_name_entry_portrait_is_drawn_texel_for_pixel() {
    let Some((old, new)) = old_and_new("name-entry") else {
        return;
    };
    println!("name entry {:.2} -> {:.2}", mean(&old), mean(&new));
    assert!(mean(&new) < mean(&old) / 2.0, "name entry {:.2} -> {:.2}", mean(&old), mean(&new));
}

#[test]
fn the_yard_hud_is_drawn_texel_for_pixel() {
    let Some((old, new)) = old_and_new("gate") else {
        return;
    };
    // The HUD (icon, HP bar, fireballs) lies in the top left region.
    println!("gate top left {:.2} -> {:.2}", old[0][0], new[0][0]);
    assert!(new[0][0] < old[0][0] - 0.5, "gate top left {:.2} -> {:.2}", old[0][0], new[0][0]);
}

/// Where the GE samples a grid triangle 1/16 texel off the texel's centre
/// (core `texel_grid::grid_sampling`), its filter there: Kenka Bancho's
/// CONFIRM stamp (name entry, bottom right) is two triangles, the lower
/// right one 15/16 of each texel and 1/16 of the one below on the PSP.
/// `--no-texel-snap` (the nearest texel in both) against the default.
#[test]
fn the_name_entry_stamps_lower_triangle_mixes_a_sixteenth_of_the_texel_below() {
    let dump = tests_dir().join("dumps/kb_ULUS10442/name-entry.bin");
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let old = region_differences(&dump, &out.join("snap-name-entry-off.png"), &["--no-texel-snap"]);
    let new = region_differences(&dump, &out.join("snap-name-entry-on.png"), &[]);
    for (row, (old, new)) in old.iter().zip(&new).enumerate() {
        for (column, (old, new)) in old.iter().zip(new).enumerate() {
            assert!(new <= &(old + 0.05), "region {row},{column} moved farther: {old:.2} -> {new:.2}");
        }
    }
    // The stamp lies in the bottom row's last two regions.
    println!("stamp regions {:.2} {:.2} -> {:.2} {:.2}", old[3][4], old[3][5], new[3][4], new[3][5]);
    assert!(new[3][4] < old[3][4] - 0.15 && new[3][5] < old[3][5] - 0.15, "stamp regions {:.2} {:.2} -> {:.2} {:.2}", old[3][4], old[3][5], new[3][4], new[3][5]);
}
