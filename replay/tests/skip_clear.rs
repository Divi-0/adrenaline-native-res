//! Fragments whose texels are all transparent change nothing in a draw that
//! keeps the target there: the Vita's SKIP_CLEAR programs end them before the
//! texture filter and the blend (core shown_texels; God of War's debris and
//! smoke sprites). The replay does the same with `REPLAY_SKIP_CLEAR=1`: every
//! dump of the game must give the very same picture with and without, and in
//! the fight, half of the fragments of those draws or more must end that way.
//! Skipped without the private test directory's dumps (see regression.rs).

use std::path::Path;
use std::process::Command;

mod common;
use common::{in_parallel, scene_flags, tests_dir};

#[test]
fn fragments_of_transparent_texels_change_nothing_in_god_of_war() {
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let game = "gow_UCES00842";
    let scenes: Vec<String> = std::fs::read_dir(tests_dir().join("dumps").join(game))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|file| Some(format!("{game}/{}", file.file_name().to_string_lossy().strip_suffix(".bin")?)))
        .collect();
    if scenes.is_empty() {
        eprintln!("skipped: no dumps in {}", tests_dir().display());
        return;
    }
    let counts = in_parallel(&scenes, |scene| {
        let run = |on: &str| {
            let picture = out.join(format!("{}-clear-{on}.png", scene.replace('/', "-")));
            let output = Command::new(env!("CARGO_BIN_EXE_replay"))
                .arg(tests_dir().join(format!("dumps/{scene}.bin")))
                .arg(&picture)
                .args(["--raw", "--twice"])
                .args(scene_flags(scene))
                .env("REPLAY_SKIP_CLEAR", on)
                .output()
                .expect("can't run replay");
            assert!(output.status.success(), "{scene}: {}", String::from_utf8_lossy(&output.stderr));
            (String::from_utf8_lossy(&output.stdout).into_owned(), std::fs::read(&picture).unwrap())
        };
        let ((_, all), (text, ended)) = (run("0"), run("1"));
        assert!(all == ended, "{scene}: the pictures differ");
        // "skip clear: <shaded> fragments shaded, <ended> ended before the texture"
        let line = text.lines().rfind(|line| line.starts_with("skip clear: ")).expect("no summary");
        println!("{scene}: {line}");
        let count: Vec<u64> = line.split(' ').filter_map(|word| word.parse().ok()).collect();
        (scene.clone(), count[0], count[1])
    });
    if let Some((_, shaded, ended)) = counts.iter().find(|(scene, ..)| scene == "gow_UCES00842/fight") {
        assert!(ended >= shaded, "{ended} of {} fragments ended", shaded + ended);
    }
}
