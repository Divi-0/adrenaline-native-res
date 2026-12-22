//! Draws under a full-screen backdrop are left out (core hidden_draws):
//! Phantasy Star Portable's hub adds two layers over the whole screen and
//! then paints a full-screen picture from raw vertices over them, all
//! leaving the target's alpha alone (`BACKDROPS`). The same picture with
//! every draw drawn (`REPLAY_NO_HIDE=1`) and with the backdrops left out of
//! account, and the layers must go. Skipped without the private test
//! directory's dumps (see regression.rs).

mod common;

use common::{scene_flags, tests_dir};
use std::path::Path;
use std::process::Command;

fn replay(dump: &Path, picture: &Path, setting: Option<(&str, &str)>) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_replay"));
    command.arg(dump).arg(picture).args(["--raw", "--twice"]).args(scene_flags("psp1_ULES01218/hub"));
    if let Some((name, value)) = setting {
        command.env(name, value);
    }
    let output = command.output().expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn the_hubs_backdrop_hides_the_layers_under_it() {
    let dump = tests_dir().join("dumps/psp1_ULES01218/hub.bin");
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let place = |kind: &str| out.join(format!("psp1-hub-backdrop-{kind}.png"));
    let (hidden, without, all) = (place("hidden"), place("without"), place("all"));
    let text = replay(&dump, &hidden, None);
    replay(&dump, &without, Some(("REPLAY_BACKDROPS", "0")));
    replay(&dump, &all, Some(("REPLAY_NO_HIDE", "1")));
    let line = text.lines().rfind(|line| line.starts_with("hidden draws: ")).unwrap_or("none hidden");
    assert!(line.ends_with("[7, 8]"), "{line}");
    let picture = std::fs::read(&hidden).unwrap();
    assert!(picture == std::fs::read(&all).unwrap(), "not the picture with every draw");
    assert!(picture == std::fs::read(&without).unwrap(), "not the picture without backdrops");
}
