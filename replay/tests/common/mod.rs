//! Shared by regression.rs and accuracy_pins.rs: where the private test
//! directory is and how each scene is replayed.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

/// `NATIVERES_TESTS`, or `tests/` at the repository root.
pub fn tests_dir() -> PathBuf {
    match std::env::var_os("NATIVERES_TESTS") {
        Some(dir) => PathBuf::from(dir),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests"),
    }
}

/// One way of replaying the dumps, with its own baseline.
pub struct Mode {
    /// The replay's extra arguments.
    pub flags: &'static [&'static str],
    /// The baseline's file in the test directory.
    pub expected: &'static str,
    /// Added to the pictures' names.
    pub suffix: &'static str,
}

/// The old way (CPU-decoded vertices) and the way the Vita draws by default
/// (raw PSP vertices, vertex cache filled by a first round).
pub const MODES: [Mode; 2] = [
    Mode { flags: &[], expected: "expected.txt", suffix: "" },
    Mode { flags: &["--raw", "--twice"], expected: "expected-raw.txt", suffix: "-raw" },
];

/// The replay's extra arguments for scene `name` ("<game>/<scene>"), in
/// every mode:
/// - God of War: its program set on the Vita filters every texture as the
///   GE (core game_quirks.rs `PSP_DEPTH_GAMES`): `--ge-filter`; its lit
///   vertex programs light as the GE (core `lighting::GE_LIGHTING`):
///   `--ge-light`; its raw vertex programs take the depth from the GE's
///   arithmetic (core `ge_math`, GE_DEPTH): `--ge-depth`.
/// - gow_UCES00842/title: compared with Sony's own picture in the dump's VRAM
///   (`--reference-vram`): the stored picture is another frame where the
///   title animates (the fire glow behind the fence, the menu highlight).
///   gow_UCES00842/game keeps its stored picture: its
///   VRAM screen holds pieces of the next frame's HUD.
/// - Persona 2: 8-bit blends as the GE's in every frame (core game_quirks.rs
///   `EXACT_BLEND_GAMES`): `--exact-blends`.
pub fn scene_flags(name: &str) -> &'static [&'static str] {
    match name {
        "gow_UCES00842/title" | "gow_UCES00842/upgrade-menu" => &["--ge-filter", "--ge-light", "--ge-depth", "--reference-vram"],
        _ if name.starts_with("gow_UCES00842/") => &["--ge-filter", "--ge-light", "--ge-depth"],
        _ if name.starts_with("p2_ULJM06081/") => &["--exact-blends"],
        // core game_quirks `ge_positions`.
        _ if name.starts_with("kb_ULUS10442/") => &["--no-ge-grid", "--no-sample-lines", "--no-centre-texels"],
        _ => &[],
    }
}
