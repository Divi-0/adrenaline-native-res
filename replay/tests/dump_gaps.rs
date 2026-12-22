//! A texture whose blocks a dump lacks is a dump gap, said in the replay's
//! output ("dump gap:"), which regression.rs refuses: Phantasy Star Portable's
//! character select was once dumped before the plugin's VRAM copy held the UI
//! sheet at 0x041F50C0 (its boxes' frames), and the replay showed boxes the
//! game never drew. The scene's dump with the sheet's blocks cut out must say
//! so; the whole dump must not. Skipped without the private test directory's
//! dumps (see regression.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

use nativeres_core::dump::{Header, BLOCK_SIZE, EVENT_WORDS, HEADER_BYTES};

mod common;
use common::tests_dir;

/// The dump without its blocks at `lacks`; how many those were.
fn without_blocks(dump: &[u8], lacks: impl Fn(u32) -> bool) -> (Vec<u8>, u32) {
    let header = Header::read(dump).expect("a dump");
    let start = HEADER_BYTES + header.snapshot_bytes as usize + header.event_count as usize * EVENT_WORDS * 4;
    let end = start + header.block_count as usize * (4 + BLOCK_SIZE as usize);
    let mut out = dump[..start].to_vec();
    let mut cut = 0;
    for record in dump[start..end].chunks_exact(4 + BLOCK_SIZE as usize) {
        if lacks(u32::from_le_bytes(record[..4].try_into().unwrap())) {
            cut += 1;
        } else {
            out.extend_from_slice(record);
        }
    }
    out.extend_from_slice(&dump[end..]);
    let mut head = [0u8; HEADER_BYTES];
    Header { block_count: header.block_count - cut, ..header }.write(&mut head);
    out[..HEADER_BYTES].copy_from_slice(&head);
    (out, cut)
}

/// The replay's "dump gap:" lines for `dump`.
fn gaps(name: &str, dump: &[u8]) -> Vec<String> {
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/regression");
    std::fs::create_dir_all(&out).unwrap();
    let path: PathBuf = out.join(format!("{name}.bin"));
    std::fs::write(&path, dump).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_replay")).arg(&path).arg(out.join(format!("{name}.png"))).args(["--raw", "--twice"]).output().expect("can't run replay");
    assert!(output.status.success(), "replay failed: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).lines().filter(|line| line.starts_with("dump gap: ")).map(str::to_string).collect()
}

#[test]
fn a_texture_the_dump_lacks_is_a_gap() {
    let path = tests_dir().join("dumps/psp1_ULES01218/charsel.bin");
    let Ok(dump) = std::fs::read(&path) else {
        eprintln!("skipped: no {}", path.display());
        return;
    };
    assert_eq!(gaps("dump-gaps-whole", &dump), Vec::<String>::new());

    let (lacking, cut) = without_blocks(&dump, |address| address >= 0x041F_5000 && address < 0x0420_0000);
    assert_eq!(cut, 44, "the sheet's blocks up to VRAM's end");
    let found = gaps("dump-gaps-sheet", &lacking);
    assert!(found.iter().any(|line| line.contains("textures") && line.contains("041f50c0")), "{found:?}");
}
