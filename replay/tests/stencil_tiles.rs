//! Windows tested against stencil marks are drawn by tile (core
//! stencil_tiles): Final Fantasy's menu and load screen must give the very
//! same picture as drawn whole (`REPLAY_STENCIL_TILES=0`), and the tiles must
//! be found. Skipped without the private test directory's dumps (see
//! regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

fn replay(dump: &Path, picture: &Path, mode: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(dump)
        .arg(picture)
        .arg("--raw")
        .env("REPLAY_STENCIL_TILES", mode)
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// `name`'s stencil draws go by tile as `expected` says, the picture the same.
fn same_picture_by_tile(name: &str, expected: &[&str]) {
    let dump = tests_dir().join(format!("dumps/ff1_ULES00986/{name}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let (whole, tiled) = (out.join(format!("ff1-{name}-stencil-whole.png")), out.join(format!("ff1-{name}-stencil-tiled.png")));
    assert!(!replay(&dump, &whole, "0").contains("stencil tiles: "));
    let text = replay(&dump, &tiled, "1");
    let found: Vec<_> = text.lines().filter_map(|line| line.strip_prefix("stencil tiles: ")).collect();
    assert_eq!(found, expected);
    assert!(std::fs::read(&whole).unwrap() == std::fs::read(&tiled).unwrap(), "{name}: drawn by tile it differs");
}

#[test]
fn menu() {
    same_picture_by_tile(
        "menu",
        &["draw 2 as it is in 15, untested in 0", "draw 3 as it is in 15, untested in 0", "draw 4 as it is in 15, untested in 255"],
    );
}

#[test]
fn load_screen() {
    same_picture_by_tile(
        "load",
        &[
            "draw 8 as it is in 29, untested in 0",
            "draw 9 as it is in 29, untested in 0",
            "draw 10 as it is in 23, untested in 48",
            "draw 11 as it is in 29, untested in 0",
            "draw 12 as it is in 29, untested in 0",
            "draw 13 as it is in 23, untested in 209",
        ],
    );
}
