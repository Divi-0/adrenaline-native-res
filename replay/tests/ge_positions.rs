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

/// Every rule off (`--no-...`): our float positions and coordinates.
const FLOAT: [&str; 6] = ["--no-ge-grid", "--no-sample-lines", "--no-texel-cut", "--no-nearest-tie", "--no-centre-texels", "--no-texel-shift"];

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
    let float = box_difference(&dump, &out.join("psp1-creator-float-positions.png"), bar, &FLOAT);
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
    // (The shift stands in for the cut where that is off: left out here.)
    let mut flags = vec!["--ge-positions", "--no-texel-shift"];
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

/// The Vita's way: `area` of `scene` at 2x with the texel shift (core
/// ge_grid `TEXEL_SHIFT`) below `with`, and without it above `without`;
/// `flags`: the replay's besides.
fn shift_at_2x(scene: &str, area: &str, flags: &[&str], with: f64, without: f64) {
    let dump = tests_dir().join(format!("dumps/{scene}.bin"));
    if !dump.exists() {
        eprintln!("skipped: no {}", dump.display());
        return;
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let name = scene.replace('/', "-");
    let on = replayed_box(&dump, &out.join(format!("{name}-shift.png")), area, &[&["--raw", "--twice", "--texel-shift"], flags].concat(), false);
    let off = replayed_box(&dump, &out.join(format!("{name}-no-shift.png")), area, &[&["--raw", "--twice", "--no-texel-shift"], flags].concat(), false);
    assert!(on < with, "{scene} {area} with the shift: {on}, below {with} expected");
    assert!(off > without, "{scene} {area} without it: {off}, above {without} expected (the rule pins nothing)");
}

/// The GE cuts texture coordinates to 1/16 texel, 1/32 below ours on
/// average; the same offset on our coordinates (core ge_grid `shift`):
/// Need for Speed's guard rail along the road 2.96 -> 2.66, its road sign
/// 4.30 -> 3.85, Phantasy Star's hub name bar 3.96 -> 3.88, the hint box of
/// its character select 3.33 -> 3.24. (The name bar as before it was put on
/// the texel grid, which has the GE's own offsets: 2.22 with or without.)
#[test]
fn bilinear_coordinates_are_offset_by_the_cuts_mean() {
    shift_at_2x("nfs_ULES00025/race-guard-rail", "288,160,128,32", &[], 2.75, 2.9);
    shift_at_2x("nfs_ULES00025/race-sign", "300,200,90,72", &[], 3.95, 4.2);
    shift_at_2x("psp1_ULES01218/hub", "0,4,180,20", &["--no-raw-layers"], 3.9, 3.94);
    shift_at_2x("psp1_ULES01218/charsel", "237,216,233,40", &[], 3.28, 3.31);
}

/// Need for Speed's race start: the HUD below the speedometer has bars
/// ending at y 208.75, which run through 2x row 417's samples (PSP row 208's
/// lower half). The GE covers row 208 (its centre 208.5 lies inside); the
/// Vita's top-left rule leaves a bottom edge's samples out. The corners on
/// such a line move 1/32 pixel down (core ge_math `sample_line`): the HUD's
/// box 1.30 -> 1.19. (A billboard's lower edge at 126.25 runs through the
/// upper samples of row 126, which top-left leaves out as the GE does.)
#[test]
fn edges_on_a_row_of_2x_samples_leave_it_to_the_psp_centres_side() {
    rule_at_2x("nfs_ULES00025/race-start", "345,175,129,94", true, "--no-sample-lines", 1.22, 1.28);
}
