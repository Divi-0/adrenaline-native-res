//! The GE rasterizes a transformed vertex at its own 1/16 pixel position,
//! rounded toward the viewport's centre (core ge_math `screen_position`), and
//! anchors the triangle's texture planes there; we keep the float position.
//! Phantasy Star Portable's character creator: the HUMAN bar and the bottom
//! bar are untextured-looking strips of one texture column, 1.5 .. 1.8 texels
//! per pixel, with alpha-edged border rows. At the PSP's own pixel centres
//! (`REPLAY_NATIVE=1`) the bar's left end matches the stored picture exactly
//! only with the GE's positions (`--ge-positions`): from the float positions
//! PSP row 241 takes 4/16 of the bottom bar's dark border texel instead of
//! the GE's 2/16 (115 for 123). Skipped without the private test
//! directory's dumps (see regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// The creator dump replayed at the PSP's pixel centres, with `extra`
/// flags: the abs difference in `area` (PSP pixels) against the stored picture.
fn box_difference(dump: &Path, picture: &Path, area: &str, extra: &[&str]) -> f64 {
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(dump)
        .arg(picture)
        .arg(format!("--box={area}"))
        .args(extra)
        .env("REPLAY_NATIVE", "1")
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    let text = String::from_utf8_lossy(&output.stdout);
    // "box x,y,w,h: abs A bias R G B pixels N"
    text.lines()
        .find_map(|line| line.strip_prefix(&format!("box {area}: abs "))?.split_whitespace().next()?.parse().ok())
        .expect("no box line")
}

#[test]
fn the_creator_bars_sample_from_the_ges_sixteenth_pixel_positions() {
    let dump = tests_dir().join("dumps/psp1_ULES01218/creator.bin");
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    // The HUMAN bar's left end, rows 216 .. 241 (its borders and the bottom
    // bar's first rows), left of the letters.
    let bar = "0,216,30,26";
    let float = box_difference(&dump, &out.join("psp1-creator-float-positions.png"), bar, &[]);
    let ge = box_difference(&dump, &out.join("psp1-creator-ge-positions.png"), bar, &["--ge-positions"]);
    assert!(float > 0.25, "float positions: {float}, the bottom bar's border row a step off expected");
    assert!(ge < 0.01, "GE positions: {ge}, the stored picture expected");
}
