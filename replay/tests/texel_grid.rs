//! Draws one texel per PSP pixel at the texel centres take the nearest
//! texel (core `texel_grid`): there the PSP's bilinear filter returns the
//! texel itself, while ours at 2x mixed in a quarter of the neighbours and
//! paled one-texel details (Kenka Bancho's HUD flame outlines, its name
//! entry portrait). Checked against the dumps' stored PSP pictures: closer
//! overall and in the HUD, no region farther. Skipped without the private
//! test directory's files (see regression.rs).

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// The replay's "average difference per region" grid (4 rows of 6).
fn region_differences(dump: &Path, picture: &Path, extra: &[&str]) -> Vec<Vec<f64>> {
    let output = Command::new(env!("CARGO_BIN_EXE_replay")).arg(dump).arg(picture).args(extra).output().expect("can't run replay");
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    let grid: Vec<Vec<f64>> = text
        .lines()
        .skip_while(|line| !line.starts_with("average difference per region"))
        .skip(1)
        .take(4)
        .map(|line| line.split_whitespace().filter_map(|value| value.parse().ok()).collect())
        .collect();
    assert!(grid.len() == 4 && grid.iter().all(|row| row.len() == 6), "no region grid in:\n{text}");
    grid
}

fn mean(grid: &[Vec<f64>]) -> f64 {
    grid.iter().flatten().sum::<f64>() / 24.0
}

/// (old, new) region grids of a scene of Kenka Bancho, or `None` without its dump.
fn old_and_new(scene: &str) -> Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let dump = tests_dir().join(format!("dumps/kb_ULUS10442/{scene}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return None;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let old = region_differences(&dump, &out.join(format!("grid-{scene}-off.png")), &["--no-texel-grid"]);
    let new = region_differences(&dump, &out.join(format!("grid-{scene}-on.png")), &[]);
    for (row, (old, new)) in old.iter().zip(&new).enumerate() {
        for (column, (old, new)) in old.iter().zip(new).enumerate() {
            assert!(new <= &(old + 0.05), "{scene}: region {row},{column} moved farther: {old:.2} -> {new:.2}");
        }
    }
    Some((old, new))
}

#[test]
fn the_name_entry_portrait_is_drawn_texel_for_pixel() {
    let Some((old, new)) = old_and_new("name-entry") else {
        return;
    };
    println!("name entry {:.2} -> {:.2}", mean(&old), mean(&new));
    assert!(mean(&new) < mean(&old) / 2.0, "name entry {:.2} -> {:.2}", mean(&old), mean(&new));
}

#[test]
fn the_yard_hud_is_drawn_texel_for_pixel() {
    let Some((old, new)) = old_and_new("gate") else {
        return;
    };
    // The HUD (icon, HP bar, fireballs) lies in the top left region.
    println!("gate top left {:.2} -> {:.2}", old[0][0], new[0][0]);
    assert!(new[0][0] < old[0][0] - 0.5, "gate top left {:.2} -> {:.2}", old[0][0], new[0][0]);
}

/// Where the GE samples a grid triangle 1/16 texel off the texel's centre
/// (core `texel_grid::grid_sampling`), its filter there: Kenka Bancho's
/// CONFIRM stamp (name entry, bottom right) is two triangles, the lower
/// right one 15/16 of each texel and 1/16 of the one below on the PSP.
/// `--no-texel-snap` (the nearest texel in both) against the default.
#[test]
fn the_name_entry_stamps_lower_triangle_mixes_a_sixteenth_of_the_texel_below() {
    let dump = tests_dir().join("dumps/kb_ULUS10442/name-entry.bin");
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let old = region_differences(&dump, &out.join("snap-name-entry-off.png"), &["--no-texel-snap"]);
    let new = region_differences(&dump, &out.join("snap-name-entry-on.png"), &[]);
    for (row, (old, new)) in old.iter().zip(&new).enumerate() {
        for (column, (old, new)) in old.iter().zip(new).enumerate() {
            assert!(new <= &(old + 0.05), "region {row},{column} moved farther: {old:.2} -> {new:.2}");
        }
    }
    // The stamp lies in the bottom row's last two regions.
    println!("stamp regions {:.2} {:.2} -> {:.2} {:.2}", old[3][4], old[3][5], new[3][4], new[3][5]);
    assert!(new[3][4] < old[3][4] - 0.15 && new[3][5] < old[3][5] - 0.15, "stamp regions {:.2} {:.2} -> {:.2} {:.2}", old[3][4], old[3][5], new[3][4], new[3][5]);
}

/// Phantasy Star Portable's 2D is raw layers facing the screen in
/// perspective (core `texel_grid::RAW_LAYERS`). Drawn from the raw vertices
/// they are the CPU route's pixels, all four of each PSP pixel: the whole
/// map screen, the hub's line of text; `--no-raw-layers` (before) is not.
#[test]
fn raw_layers_show_the_cpu_routes_pixels() {
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    // The scene, the box on our 960x544 picture.
    for (scene, [left, top, right, bottom]) in [("map", [0, 0, 960, 544]), ("hub", [10, 10, 366, 50])] {
        let name = format!("psp1_ULES01218/{scene}");
        let dump = tests_dir().join(format!("dumps/{name}.bin"));
        if !dump.exists() {
            eprintln!("skipped: no {}", dump.display());
            continue;
        }
        let picture = |kind: &str, flags: &[&str]| {
            let place = out.join(format!("raw-layers-{scene}-{kind}.png"));
            let status = Command::new(env!("CARGO_BIN_EXE_replay")).arg(&dump).arg(&place).args(flags).args(common::scene_flags(&name)).output().expect("can't run replay").status;
            assert!(status.success(), "{scene} {kind}");
            common::read_picture(&place)
        };
        let raw = picture("on", &["--raw", "--twice"]);
        let before = picture("off", &["--raw", "--twice", "--no-raw-layers"]);
        let cpu = picture("cpu", &["--cpu-transform"]);
        let differ = |a: &[[u8; 4]]| (top..bottom).flat_map(|y| (left..right).map(move |x| y * 960 + x)).filter(|&at| a[at] != cpu[at]).count();
        println!("{scene}: {} pixels off the CPU route's, {} before", differ(&raw), differ(&before));
        assert_eq!(differ(&raw), 0, "{scene}");
        assert!(differ(&before) > 4000, "{scene}: {}", differ(&before));
    }
}

/// The display thread remembers grid results of small draws (core
/// `texel_grid::grid_sampling_memo`, debug `gridmemo`): for every draw of
/// every stored dump, new and remembered, the same result as testing it
/// anew (`REPLAY_GRID_MEMO_CHECK`), on the CPU and the raw path; raw draws
/// also as if the GPU read their vertices in place from PSP RAM.
#[test]
fn remembered_grid_results_equal_testing_anew() {
    let dumps = tests_dir().join("dumps");
    let Ok(games) = std::fs::read_dir(&dumps) else {
        eprintln!("skipped: no {}", dumps.display());
        return;
    };
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let (mut checked, mut hits, mut quick, mut triangles, mut asked, mut turned_down) = (0, 0u64, 0u64, 0u64, 0u64, 0u64);
    for game in games.flatten() {
        let Ok(scenes) = std::fs::read_dir(game.path()) else { continue };
        for scene in scenes.flatten().map(|entry| entry.path()).filter(|path| path.extension().is_some_and(|e| e == "bin")) {
            for extra in [&[][..], &["--raw", "--twice"][..]] {
                let output = Command::new(env!("CARGO_BIN_EXE_replay"))
                    .arg(&scene)
                    .arg(out.join("grid-memo.png"))
                    .args(extra)
                    .env("REPLAY_GRID_MEMO_CHECK", "1")
                    .output()
                    .expect("can't run replay");
                let text = String::from_utf8_lossy(&output.stdout).into_owned();
                let Some(line) = text.lines().find(|line| line.starts_with("grid memo check:")) else {
                    continue; // a dump the replay can't read
                };
                let number = |word: &str| -> u64 {
                    let words: Vec<&str> = line.split_whitespace().collect();
                    words.iter().rposition(|w| *w == word).and_then(|i| words[i - 1].parse().ok()).unwrap_or(0)
                };
                assert_eq!(number("differ"), 0, "{} {extra:?}: {line}", scene.display());
                // (`differ` counts nearest draws too: placed by core
                // `texel_turns` and by `turn` alone, debug `quickturns`.)
                let turns = text.lines().find(|line| line.starts_with("quick turns:")).expect("no quick turns line");
                let count = |of: &str| turns.split(", ").find_map(|part| part.strip_suffix(of)).and_then(|count| count.parse::<u64>().ok()).expect(turns);
                quick += count(" sprites there");
                triangles += count(" triangles there");
                asked += count(" of them asked");
                hits += number("memo");
                let first = text.lines().find_map(|line| line.strip_prefix("grid first triangle: ")?.split(' ').next()?.parse::<u64>().ok());
                turned_down += first.expect("no first triangle line");
                checked += 1;
            }
        }
    }
    println!("grid memo: {checked} replays checked, {hits} memo hits; texel_turns: {quick} sprites, {triangles} triangles, {asked} of them asked turn; {turned_down} turned down by the first triangle");
    assert!(!dumps.join("psp1_ULES01218/title.bin").exists() || turned_down > 0, "no raw draw turned down by its first triangle");
    assert!(checked == 0 || hits > 0, "the memo never answered");
    assert!(!dumps.join("ff1_ULES00986/menu.bin").exists() || quick > 0, "no sprite placed by texel_turns");
    // (Persona 2's whole picture: none of them needs `turn`.)
    assert!(!dumps.join("p2_ULJM06081/sushi-menu.bin").exists() || triangles > 0 && asked * 100 < triangles, "{asked} of {triangles} triangles asked turn");
}
