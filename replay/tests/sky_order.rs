//! The sky before the clear of every depth is drawn without depth (core
//! sky_order): God of War's dome and cloud layer, in every dump of its
//! gameplay, the same picture as with `REPLAY_SKY_ORDER=0`. Skipped without
//! the private test directory's dumps (see regression.rs).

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
        .env("REPLAY_SKY_ORDER", mode)
        .output()
        .expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// The dump's sky is `draws` (None: it has none that is free of depth), and
/// the picture stays the same.
fn sky_is(name: &str, draws: Option<&str>) {
    let dump = tests_dir().join(format!("dumps/gow_UCES00842/{name}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let (with, without) = (out.join(format!("gow-{name}-sky-depth.png")), out.join(format!("gow-{name}-sky-free.png")));
    assert!(!replay(&dump, &with, "0").contains("sky without depth"));
    let text = replay(&dump, &without, "1");
    let found = text.lines().find_map(|line| line.strip_prefix("sky without depth: draws "));
    assert_eq!(found.and_then(|found| found.split(' ').next()), draws);
    assert!(std::fs::read(&with).unwrap() == std::fs::read(&without).unwrap(), "{name}: the sky changed");
}

#[test]
fn gameplay() {
    sky_is("game", Some("204..207"));
}

#[test]
fn shore_fight() {
    sky_is("fight", Some("230..233"));
}

#[test]
fn title_has_none() {
    sky_is("title", None);
}
