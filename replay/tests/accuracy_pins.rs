//! Pinned accuracy: once a fix brings a scene (or a box in it) closer to the
//! game's own picture, that score is pinned and may only get better.
//!
//! `accuracy-pins.txt` in the private test directory (see regression.rs)
//! holds one pin per line:
//!
//! ```text
//! <game>/<scene> <all | box=x,y,w,h> best=<abs> best-raw=<abs>  # what fixed it (commit)
//! ```
//!
//! The box is in PSP pixels (480x272); the score is the replay's `--box`
//! line: the mean absolute difference (0..255, over the three channels)
//! between our picture, averaged 2x2, and the dump's picture (Sony's; the
//! scene's flags as in regression.rs, e.g. God of War's `--reference-vram`).
//! `moved=<...>` after the region puts scrolling layers where the stored
//! picture's frame has them (the replay's `--moved=`), for scenes whose stored
//! picture is another frame than the dumped list.
//! `best` is the plain replay, `best-raw` the way the Vita draws
//! (`--raw --twice`).
//!
//! The test fails when a pin's score is worse than its best by more than
//! `TOLERANCE`. A better score passes and is reported as a new best; the
//! update command used for regression.rs,
//!
//! ```text
//! NATIVERES_UPDATE_EXPECTED=1 cargo test --release -p nativeres-replay --test accuracy_pins
//! ```
//!
//! lowers the pinned bests to it and fills in new pins (written without
//! `best=`). It never raises one: a worse score still fails with it, and a
//! pin is loosened only by editing its line, with the reason in its comment.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

mod common;
use common::{in_parallel, scene_flags, tests_dir, MODES};

/// A score may move this much without counting as better or worse.
const TOLERANCE: f64 = 0.05;

const PINS: &str = "accuracy-pins.txt";

#[derive(Clone, Debug)]
struct Pin {
    scene: String,
    /// `None` = the whole screen.
    area: Option<[usize; 4]>,
    /// The replay's `--moved=`: layers at the stored picture's frame.
    moved: Option<String>,
    /// Per mode (index into `MODES`).
    best: [Option<f64>; 2],
    comment: String,
}

impl Pin {
    fn region(&self) -> String {
        match self.area {
            None => "all".to_string(),
            Some([x, y, w, h]) => format!("box={x},{y},{w},{h}"),
        }
    }

    fn area(&self) -> [usize; 4] {
        self.area.unwrap_or([0, 0, 480, 272])
    }
}

const BEST_KEYS: [&str; 2] = ["best=", "best-raw="];

/// The file's lines: `Ok(pin)` or `Err(line)` for comments and blank lines.
fn read_pins(text: &str) -> std::result::Result<Vec<std::result::Result<Pin, String>>, String> {
    let mut lines = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let (body, comment) = match line.find('#') {
            Some(at) => (&line[..at], line[at..].to_string()),
            None => (line, String::new()),
        };
        let mut fields = body.split_whitespace();
        let Some(scene) = fields.next() else {
            lines.push(Err(line.to_string()));
            continue;
        };
        let bad = |what: &str| format!("{PINS} line {}: {what}: {line}", number + 1);
        let region = fields.next().ok_or_else(|| bad("no region (all or box=x,y,w,h)"))?;
        let area = match region {
            "all" => None,
            _ => Some(region.strip_prefix("box=").and_then(parse_box).ok_or_else(|| bad("bad region"))?),
        };
        let (mut best, mut moved) = ([None; 2], None);
        for field in fields {
            if let Some(text) = field.strip_prefix("moved=") {
                moved = Some(text.to_string());
                continue;
            }
            let (index, value) = BEST_KEYS
                .iter()
                .enumerate()
                .find_map(|(index, key)| field.strip_prefix(key).map(|value| (index, value)))
                .ok_or_else(|| bad("unknown field"))?;
            best[index] = Some(value.parse().map_err(|_| bad("bad score"))?);
        }
        lines.push(Ok(Pin { scene: scene.to_string(), area, moved, best, comment }));
    }
    Ok(lines)
}

fn parse_box(text: &str) -> Option<[usize; 4]> {
    let values: Vec<usize> = text.split(',').map(|value| value.parse().ok()).collect::<Option<_>>()?;
    let [x, y, w, h] = values[..] else { return None };
    (w > 0 && h > 0).then_some([x, y, w, h])
}

fn write_pins(path: &Path, lines: &[std::result::Result<Pin, String>]) {
    let mut text = String::new();
    for line in lines {
        match line {
            Err(line) => text += line,
            Ok(pin) => {
                text += &format!("{} {}", pin.scene, pin.region());
                if let Some(moved) = &pin.moved {
                    text += &format!(" moved={moved}");
                }
                for (key, best) in BEST_KEYS.iter().zip(pin.best) {
                    if let Some(best) = best {
                        text += &format!(" {key}{best:.2}");
                    }
                }
                if !pin.comment.is_empty() {
                    text += &format!("  {}", pin.comment);
                }
            }
        }
        text.push('\n');
    }
    std::fs::write(path, text).expect("can't write accuracy-pins.txt");
}

/// (abs, signed bias r g b) per box, in the order given.
fn replay_boxes(scene: &str, dump: &Path, moved: Option<&str>, mode: usize, areas: &[[usize; 4]]) -> std::result::Result<Vec<(f64, String)>, String> {
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let layers = moved.map(|moved| format!("-moved{}", moved.replace(|c: char| !c.is_ascii_alphanumeric(), "_"))).unwrap_or_default();
    let picture = out.join(format!("pin-{}{layers}{}.png", scene.replace('/', "-"), MODES[mode].suffix));
    let output = Command::new(env!("CARGO_BIN_EXE_replay"))
        .arg(dump)
        .arg(&picture)
        .args(MODES[mode].flags)
        .args(scene_flags(scene))
        .args(moved.map(|moved| format!("--moved={moved}")))
        .args(areas.iter().map(|[x, y, w, h]| format!("--box={x},{y},{w},{h}")))
        .output()
        .map_err(|error| format!("can't run replay: {error}"))?;
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.status.success() {
        return Err(format!("replay failed: {}{}", text.trim(), String::from_utf8_lossy(&output.stderr).trim()));
    }
    let scores: Vec<(f64, String)> = text
        .lines()
        .filter_map(|line| line.strip_prefix("box "))
        .filter_map(|line| {
            let rest = line.split_once(": abs ")?.1;
            let (abs, rest) = rest.split_once(" bias ")?;
            let bias = rest.split(" pixels").next()?.to_string();
            Some((abs.parse().ok()?, bias))
        })
        .collect();
    if scores.len() != areas.len() {
        return Err(format!("expected {} box lines (dump without original picture?):\n{text}", areas.len()));
    }
    Ok(scores)
}

#[test]
fn pinned_scores_never_get_worse() {
    let tests = tests_dir();
    let path = tests.join(PINS);
    let Ok(text) = std::fs::read_to_string(&path) else {
        println!("no {}: nothing pinned", path.display());
        return;
    };
    let mut lines = read_pins(&text).unwrap_or_else(|error| panic!("{error}"));
    let update = std::env::var_os("NATIVERES_UPDATE_EXPECTED").is_some();

    // The pins per scene (and its moved layers), so each is replayed once per mode.
    let mut scenes: BTreeMap<(String, Option<String>), Vec<usize>> = BTreeMap::new();
    for (index, line) in lines.iter().enumerate() {
        if let Ok(pin) = line {
            scenes.entry((pin.scene.clone(), pin.moved.clone())).or_default().push(index);
        }
    }

    // Every replay the pins need, then the verdicts in the file's order.
    let areas_of = |indices: &[usize]| -> Vec<[usize; 4]> { indices.iter().map(|&index| lines[index].as_ref().unwrap().area()).collect() };
    let jobs: Vec<_> = scenes
        .iter()
        .filter(|((scene, _), _)| tests.join(format!("dumps/{scene}.bin")).exists())
        .flat_map(|((scene, moved), indices)| (0..MODES.len()).map(|mode| (scene.clone(), moved.clone(), mode, areas_of(indices))))
        .collect();
    let mut replays = in_parallel(&jobs, |(scene, moved, mode, areas)| {
        replay_boxes(scene, &tests.join(format!("dumps/{scene}.bin")), moved.as_deref(), *mode, areas)
    })
    .into_iter();

    let mut problems = Vec::new();
    for ((scene, _), indices) in &scenes {
        let dump = tests.join(format!("dumps/{scene}.bin"));
        if !dump.exists() {
            problems.push(format!("{scene}: pinned, but {} is missing", dump.display()));
            continue;
        }
        for mode in 0..MODES.len() {
            let scores = match replays.next().expect("one replay per scene and mode") {
                Ok(scores) => scores,
                Err(error) => {
                    problems.push(format!("{scene}{}: {error}", MODES[mode].suffix));
                    continue;
                }
            };
            for (&index, (score, bias)) in indices.iter().zip(scores) {
                let pin = lines[index].as_mut().unwrap();
                let name = format!("{scene} {}{}{}", pin.region(), if pin.moved.is_some() { " moved" } else { "" }, MODES[mode].suffix);
                let verdict = match pin.best[mode] {
                    None => {
                        if update {
                            pin.best[mode] = Some(score);
                            "PINNED".to_string()
                        } else {
                            problems.push(format!("{name}: new pin, no score yet ({score:.2})"));
                            "NEW".to_string()
                        }
                    }
                    Some(best) if score > best + TOLERANCE => {
                        problems.push(format!(
                            "{name}: WORSE than its pinned best {best:.2} -> {score:.2} (bias {bias}); pinned by: {}",
                            pin.comment.trim_start_matches('#').trim()
                        ));
                        "WORSE".to_string()
                    }
                    Some(best) if score < best - TOLERANCE => {
                        if update {
                            pin.best[mode] = Some(score);
                        }
                        format!("BETTER {best:.2} ->")
                    }
                    Some(_) => "ok".to_string(),
                };
                println!("{verdict:14} {name:44} abs {score:6.2}  bias {bias}");
            }
        }
    }

    if update {
        write_pins(&path, &lines);
        println!("wrote {} (bests only lowered)", path.display());
    }
    assert!(
        problems.is_empty(),
        "\n{}\n\nA worse pin is a regression: find the rule that keeps it and fits the new scene.\n\
         New pins and better scores: NATIVERES_UPDATE_EXPECTED=1 cargo test --release -p nativeres-replay --test accuracy_pins\n",
        problems.join("\n")
    );
}
