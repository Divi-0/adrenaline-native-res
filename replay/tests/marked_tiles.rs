//! A pass tested against a stencil mark is drawn in the tiles that can hold the
//! mark (core marked_tiles): God of War's depth of field must give the very same
//! picture as drawn whole (`REPLAY_MARK_TILES=0`), and the tiles must be few.
//! Skipped without the private test directory's dumps (see regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// The picture, its alpha the stencil, and what the replay says of the tiles.
fn replay(dump: &Path, picture: &Path, mode: &str) -> Vec<String> {
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(dump)
        .arg(picture)
        .args(["--raw", "--ge-filter", "--ge-light", "--ge-depth"])
        .env("REPLAY_MARK_TILES", mode)
        .env("REPLAY_KEEP_ALPHA", "1")
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).lines().filter_map(|line| line.strip_prefix("mark tiles: ").map(str::to_owned)).collect()
}

fn same_picture_by_tile(name: &str, expected: &str) {
    let dump = tests_dir().join(format!("dumps/gow_UCES00842/{name}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let [whole, tiled, without] = ["whole", "tiled", "without"].map(|how| out.join(format!("gow-{name}-marks-{how}.png")));
    assert_eq!(replay(&dump, &whole, "0"), [expected]);
    assert_eq!(replay(&dump, &tiled, "1"), [expected]);
    assert!(std::fs::read(&whole).unwrap() == std::fs::read(&tiled).unwrap(), "{name}: drawn by tile it differs");
    // (The pass shows: left out, the picture is another.)
    replay(&dump, &without, "2");
    assert!(std::fs::read(&whole).unwrap() != std::fs::read(&without).unwrap(), "{name}: nothing to see of the pass");
}

#[test]
fn game() {
    same_picture_by_tile("game", "draw 831 in 47, 4114 marked, covers Some([4.0, 0.0, 484.0, 272.0])");
}

#[test]
fn fight() {
    same_picture_by_tile("fight", "draw 879 in 69, 29015 marked, covers Some([-4.0, -2.0, 476.0, 270.0])");
}
