//! A framebuffer the game copies to RAM with its CPU and draws with as a
//! texture (core `copy_back`): Kenka Bancho's fight afterimage stretches
//! the RAM copy of its 565 trail over the screen. Sony's emulator leaves
//! old 8888 bytes in that copy (red and yellow grain all over the picture,
//! its own picture has it too); the PSP and PPSSPP copy the trail. Drawn
//! into a framebuffer at the copy, the frame has no grain; the old way
//! (`--no-copy-back`) must show it, or the test guards nothing.
//! Skipped without the private test directory's files (see regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// The replay's `--grain` value of `dump`.
fn grain(dump: &Path, picture: &Path, extra: &[&str]) -> (f64, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_replay")).arg(dump).arg(picture).arg("--grain").args(extra).output().expect("can't run replay");
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    let value = text.lines().find_map(|line| line.strip_prefix("grain ")?.trim().parse().ok());
    (value.unwrap_or_else(|| panic!("no grain line in:\n{text}")), text)
}

#[test]
fn the_afterimage_trail_comes_from_our_picture_not_the_stale_copy() {
    let dump = tests_dir().join("dumps/kb_ULUS10442/afterimage.bin");
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let (new, text) = grain(&dump, &out.join("copy-back-on.png"), &[]);
    let (old, _) = grain(&dump, &out.join("copy-back-off.png"), &["--no-copy-back"]);
    println!("grain {old:.2} -> {new:.2}");
    assert!(text.contains("copy_back=1"), "the trail run wasn't found:\n{text}");
    assert!(old > 20.0, "the old way should show the grain: {old:.2}");
    assert!(new < 10.0, "grain left: {new:.2}");
}
