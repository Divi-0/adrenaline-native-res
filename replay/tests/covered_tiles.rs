//! Draws are kept out of the tiles a later opaque draw covers (core
//! covered_tiles): Need for Speed Underground Rivals' race settings and pause
//! menu are panels over a whole page, its title a layer over its trails.
//! `REPLAY_COVERED=2` paints those tiles magenta right before the covering
//! draw: each dump must give the very same picture as with `REPLAY_COVERED=0`
//! (everything drawn), and the tiles must be found. Skipped without the
//! private test directory's dumps (see regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// Replays the dump into `picture` with REPLAY_COVERED=`mode`; returns the
/// output.
fn replay(dump: &Path, picture: &Path, mode: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(dump)
        .arg(picture)
        .args(["--raw", "--twice"])
        .env("REPLAY_COVERED", mode)
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// The covered tiles of the dump are `hole`, and nothing in them shows.
fn nothing_shows_in(name: &str, hole: &str) {
    let dump = tests_dir().join(format!("dumps/nfs_ULES00025/{name}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let (whole, painted) = (out.join(format!("nfs-{name}-covered-drawn.png")), out.join(format!("nfs-{name}-covered-painted.png")));
    assert!(!replay(&dump, &whole, "0").contains("covered tiles"));
    let text = replay(&dump, &painted, "2");
    let found = text.lines().find(|line| line.starts_with("covered tiles: ")).expect("no covered tiles");
    assert!(found.contains(hole), "{found}");
    assert!(std::fs::read(&whole).unwrap() == std::fs::read(&painted).unwrap(), "{name}: something shows in the covered tiles");
}

/// The panel has a transparent rim, and the page's needle (turned, at the
/// panel's depth) reaches into tile column 1.
#[test]
fn race_settings_panel() {
    nothing_shows_in("race-settings", "hole: TileRect { x: 2, y: 1, width: 27, height: 15 }");
}

#[test]
fn race_pause_menu_panel() {
    nothing_shows_in("race-pause-menu", "hole: TileRect { x: 1, y: 1, width: 28, height: 15 }");
}

#[test]
fn title_layer() {
    nothing_shows_in("title", "hole: TileRect { x: 0, y: 0, width: 30, height: 17 }");
}
