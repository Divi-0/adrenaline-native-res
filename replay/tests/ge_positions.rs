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
    replayed_box(dump, picture, area, extra, true)
}

/// A dump replayed with `extra` flags, at the PSP's pixel centres
/// (`native`) or at 2x as the Vita draws: the abs difference in `area`
/// (PSP pixels, ours averaged 2x2) against the stored picture.
fn replayed_box(dump: &Path, picture: &Path, area: &str, extra: &[&str], native: bool) -> f64 {
    let mut command = Command::new(env!("CARGO_BIN_EXE_replay"));
    command.arg(dump).arg(picture).arg(format!("--box={area}")).args(extra).env_remove("REPLAY_GE_POSITIONS");
    if native {
        command.env("REPLAY_NATIVE", "1");
    } else {
        command.env_remove("REPLAY_NATIVE");
    }
    let output = command.output().expect("can't run replay");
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

/// One rule of `--ge-positions` at 2x (as the Vita draws): `area` of
/// `scene` with every rule within `with`, and with `rule` left out above
/// `without`. The Vita's way (`--raw --twice`) for Need for Speed.
fn rule_at_2x(scene: &str, area: &str, raw: bool, rule: &str, with: f64, without: f64) {
    let dump = tests_dir().join(format!("dumps/{scene}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let name = scene.replace('/', "-");
    let mut flags = vec!["--ge-positions"];
    if raw {
        flags.extend(["--raw", "--twice"]);
    }
    let all = replayed_box(&dump, &out.join(format!("{name}-ge-rules.png")), area, &flags, false);
    flags.push(rule);
    let left_out = replayed_box(&dump, &out.join(format!("{name}-ge-rules{rule}.png")), area, &flags, false);
    assert!(all < with, "{scene} {area} with the GE's rules: {all}, below {with} expected");
    assert!(left_out > without, "{scene} {area} {rule}: {left_out}, above {without} expected (the rule pins nothing)");
}

/// Final Fantasy's world map from the airship: 32-texel tiles with the
/// nearest filter, magnified toward the bottom. The PSP shows their texel
/// edges on its whole pixels; our 2x pixels sampled their own positions
/// and split a texel edge's pixel between two texels (core ge_math
/// `psp_centre_axes`). Whole frame against Sony's picture: 1.96 -> 1.15.
#[test]
fn magnified_nearest_texels_are_sampled_at_the_psp_pixel_centre() {
    rule_at_2x("ff1_ULES00986/airship", "0,0,480,272", false, "--no-centre-texels", 1.25, 1.9);
}

/// Kenka Bancho's move list: glyph quads at one texel per pixel whose GE
/// position puts every PSP centre on a texel edge; the GE takes the texel
/// before it (core ge_math `nearest_texel`). Without the tie the glyphs
/// came out a texel to the right.
#[test]
fn nearest_samples_on_a_texel_edge_take_the_texel_before() {
    rule_at_2x("kb_ULUS10442/moves", "0,68,110,68", false, "--no-nearest-tie", 2.2, 6.0);
}

/// Kenka Bancho's word game: the swirl's steep band of one texel column,
/// which Sony's picture shows 1/32 texel above ours, the mean of the GE's
/// cut to 1/16 texel toward zero (core ge_math `texel_cut`). Its stable
/// lower half: 1.31 (positions alone) -> 1.13.
#[test]
fn texture_coordinates_are_cut_to_the_ges_sixteenths() {
    rule_at_2x("kb_ULUS10442/words", "0,136,480,136", false, "--no-texel-cut", 1.17, 1.25);
}

/// Need for Speed's race start: a billboard's lower edge at the GE's y
/// 126.25 runs through 2x row 252's samples, which took the billboard for
/// half of PSP row 126; the GE leaves the row out, and the samples take
/// their PSP centre's side (core ge_math `sample_on_edge_inside`). The
/// street lamp's box: 5.02 -> 3.15.
#[test]
fn edges_on_a_row_of_2x_samples_leave_it_to_the_psp_centres_side() {
    rule_at_2x("nfs_ULES00025/race-start", "160,104,16,24", true, "--no-sample-lines", 3.4, 4.5);
    // The HUD below the speedometer: bars ending at y 208.75, which the
    // GE's top-left rule alone would leave out of 2x row 417 (1.30).
    let dump = tests_dir().join("dumps/nfs_ULES00025/race-start.bin");
    if dump.exists() {
        let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression/nfs-race-start-hud-ge-rules.png");
        let hud = replayed_box(&dump, &out, "345,175,129,94", &["--ge-positions", "--raw", "--twice"], false);
        assert!(hud < 1.22, "race-start HUD with the GE's rules: {hud}, below 1.22 expected");
    }
}
