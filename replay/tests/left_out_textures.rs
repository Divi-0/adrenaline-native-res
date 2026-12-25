//! Textures the Vita doesn't ask the PSP plugin to copy, as its display has
//! render targets for them (core `texture_cache::is_render_target`): in every
//! dump the picture is the same with noise in their place, so nothing reads
//! the copy left out. God of War's dumps hold other bytes than the target's
//! picture there already: its bloom is drawn over the strip of shadow tiles,
//! and lists and vertices are uploaded into the bloom's buffer. Skipped
//! without the private test directory's files (see regression.rs).

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

fn replay(dump: &Path, picture: &Path, extra: &[&str]) -> (String, Vec<u8>) {
    let output = Command::new(env!("CARGO_BIN_EXE_replay")).arg(dump).arg(picture).args(["--raw", "--twice"]).args(extra).output().expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    (String::from_utf8_lossy(&output.stdout).into_owned(), std::fs::read(picture).expect("the picture"))
}

#[test]
fn no_picture_reads_a_texture_left_out() {
    let mut dumps: Vec<(String, PathBuf)> = Vec::new();
    for game in std::fs::read_dir(common::tests_dir().join("dumps")).into_iter().flatten().flatten() {
        for file in std::fs::read_dir(game.path()).into_iter().flatten().flatten().map(|entry| entry.path()) {
            if file.extension().is_some_and(|extension| extension == "bin") {
                let name = format!("{}-{}", game.file_name().to_string_lossy(), file.file_stem().unwrap().to_string_lossy());
                dumps.push((name, file));
            }
        }
    }
    if dumps.is_empty() {
        eprintln!("skipped: no dumps");
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression/left-out");
    std::fs::create_dir_all(&out).unwrap();
    let left_out = common::in_parallel(&dumps, |(name, dump)| {
        let picture = |kind: &str| out.join(format!("{name}-{kind}.png"));
        let (text, noise) = replay(dump, &picture("noise"), &["--poison-left-out"]);
        let count = text.lines().find_map(|line| line.strip_prefix("left out: ")?.split(' ').next()?.parse::<u32>().ok()).unwrap_or(0);
        if count > 0 {
            let (_, plain) = replay(dump, &picture("plain"), &[]);
            assert!(noise == plain, "{name}: {count} textures left out, and the picture reads one");
        }
        count
    });
    for ((name, _), count) in dumps.iter().zip(&left_out).filter(|(_, count)| **count > 0) {
        println!("{name}: {count} textures left out");
    }
    let of = |game: &str| dumps.iter().zip(&left_out).filter(|((name, _), _)| name.starts_with(game)).map(|(_, count)| count).sum::<u32>();
    assert!(of("gow_UCES00842") > 20, "God of War reads its targets in every scene");
}
