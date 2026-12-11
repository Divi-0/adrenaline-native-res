//! A tall texture that the game rewrites below the rows a frame drew from
//! (a movie's other buffer) keeps the frame when its draws read only its
//! first 272 rows (core `texture_cache::reads_only_top_rows`). Need for
//! Speed Underground Rivals' intro movie draws its 512x512 frame as a raw
//! 3D strip, V repeating, bilinear, v up to 272/512 at y = 273, past the
//! screen: its pixel centres read rows 0-271 and the repeat's tap above
//! row 0. The old rule (`--no-triangle-rows`: CPU vertices, V clamped)
//! couldn't tell, and 28-60 frames of each 3.5 s were left out on the
//! Vita. Skipped without the private test directory's files (see
//! regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// The replay's `top rows:` lines of `dump`.
fn top_rows(dump: &Path, picture: &Path, extra: &[&str]) -> Vec<String> {
    let output = Command::new(env!("CARGO_BIN_EXE_replay")).arg(dump).arg(picture).args(extra).output().expect("can't run replay");
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    text.lines().filter(|line| line.starts_with("top rows:")).map(str::to_owned).collect()
}

#[test]
fn the_nfs_intro_movie_frame_reads_only_its_top_rows() {
    let dump = tests_dir().join("dumps/nfs_ULES00025/intro-movie.bin");
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let new = top_rows(&dump, &out.join("top-rows-on.png"), &["--raw", "--twice"]);
    let old = top_rows(&dump, &out.join("top-rows-off.png"), &["--raw", "--twice", "--no-triangle-rows"]);
    println!("{new:?}\n{old:?}");
    let movie = "texture 0 096b6bf0 512x512 read only above row 272";
    assert_eq!(new, [format!("top rows: {movie}: yes (wrap tap counted: no)")], "kept, decoded whole");
    assert_eq!(old, [format!("top rows: {movie}: no (wrap tap counted: no)")], "the old rule left it out");
}
