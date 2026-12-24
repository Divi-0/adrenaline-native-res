//! God of War's sky goes in behind the opaque world, only on the pixels that
//! left alone (core `late_sky`): each dump gives the very same picture as
//! with `REPLAY_LATE_SKY=0` (the sky at its place), and the sky must be
//! found, with a good part of it left out. Skipped without the private test
//! directory's dumps (see regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// Replays the dump into `picture` with REPLAY_LATE_SKY=`mode`; returns the
/// output.
fn replay(dump: &Path, picture: &Path, mode: &str) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(dump)
        .arg(picture)
        .args(["--raw", "--twice"])
        .env("REPLAY_LATE_SKY", mode)
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// The dump's sky is drawn late without a trace, at least `least` fragments
/// left out behind the world (the sky's, the clear's, the shades').
fn late_sky_of(name: &str, least: u64) {
    let dump = tests_dir().join(format!("dumps/gow_UCES00842/{name}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let (early, late) = (out.join(format!("gow-{name}-sky-first.png")), out.join(format!("gow-{name}-sky-late.png")));
    assert!(!replay(&dump, &early, "0").contains("late sky"));
    let text = replay(&dump, &late, "1");
    let found = text.lines().rfind(|line| line.starts_with("late sky: ")).expect("no late sky");
    let left_out: u64 = found.rsplit(" drawn, ").next().and_then(|rest| rest.split(' ').next()).and_then(|count| count.parse().ok()).expect("no count");
    assert!(left_out >= least, "{found}");
    assert!(std::fs::read(&early).unwrap() == std::fs::read(&late).unwrap(), "{name}: the picture changed");
}

#[test]
fn late_sky_of_the_title() {
    late_sky_of("title", 1_000_000);
}

/// (Its shore is drawn twice, a coat; so is the game's.)
#[test]
fn late_sky_of_the_fight() {
    late_sky_of("fight", 500_000);
}

#[test]
fn late_sky_of_the_game() {
    late_sky_of("game", 500_000);
}
