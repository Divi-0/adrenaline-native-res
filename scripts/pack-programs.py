#!/usr/bin/env python3
"""Packs compiled programs of the normal set for the plugin
(vita/src/shaders.rs `unpacked`): a game draws with a few dozen of the ~280,
so most are carried deflated and unpacked when first asked for.

- The programs shaders.rs embeds with `embed_packed!` / `embed_packed_twin!`:
  each deflated on its own with the one of the plainly embedded programs as
  the dictionary that saves most (they are variants of each other: ~400
  bytes instead of ~1.3 KB).
- The twins with the centre texels (GE_MAGNIFIED, nativeres_x_magnified_f:
  vita/shaders/magnified_twins.txt), with their plain program as the
  dictionary behind one of the twins (what the centre texels add is much the
  same in all).
- The twins with the GE's bilinear filter (GE_SHORT, getexel_twins.txt): those
  without the centre texels likewise, then those with them, each behind its
  own one without.

Writes vita/shaders/programs.pak (the raw deflate streams one after the
other) and vita/shaders/programs_pack.rs (the table). Run by the build
scripts before cargo; both are checked in, so a plain cargo build has them.
"""
import re
import struct
import zlib
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "vita"
shaders = root / "shaders"
NONE = 0xFFFF


def write(path, data):
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def program(name):
    return (shaders / f"{name}.gxp").read_bytes()


def deflated(data, words):
    packer = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY, words)
    packed = packer.compress(data) + packer.flush()
    check = zlib.decompressobj(-15, zdict=words)
    assert check.decompress(packed) + check.flush() == data
    return packed


def parameters(program):
    """The .gxp's parameters: name -> (kind and container, array size, place)."""
    count, table = struct.unpack_from("<II", program, 0x24)
    found = {}
    for at in range(0x28 + table, 0x28 + table + 16 * count, 16):
        name, kind, semantic, size, place = struct.unpack_from("<iHHIi", program, at)
        name = program[at + name : program.index(b"\0", at + name)].decode()
        found[name] = (kind, semantic, size, place)
    return found


def check_uniforms(name, plain, twin, added="uGeGrid"):
    """The plugin takes a twin only with its plain program's parameters where
    they were, `added`, and the unnamed one of its buffer
    (programs.rs `extends_uniforms`): else every draw would keep its plain
    program."""
    plain, twin = parameters(plain), parameters(twin)
    assert set(twin) == set(plain) | {added, ""}, f"{name}: parameters {sorted(twin)}"
    # (Not the semantic: a sampler that is gathered from has another there.)
    assert all((twin[key][0], twin[key][2:]) == (value[0], value[2:]) for key, value in plain.items()), f"{name}: a parameter moved"


def main():
    names = [line.strip() for line in (shaders / "magnified_twins.txt").read_text().splitlines()]
    names = [name for name in names if name and not name.startswith("#")]
    found = re.findall(r"^embed_(packed_twin|packed|twin|gxp)!\((\w+)", (root / "src" / "shaders.rs").read_text(encoding="utf-8"), re.M)
    packed = [name for kind, name in found if kind.startswith("packed")]
    # Embedded plainly: possible dictionaries (`Twin`: the program is its `base`).
    embedded = {name: f"{name}.base.0" if kind == "twin" else f"{name}.0" for kind, name in found if not kind.startswith("packed")}
    images = {name: program(name) for name in packed + list(embedded)}

    pack = bytearray()
    rows = []  # (label, first dictionary, second dictionary, end, bytes); a dictionary by name
    for name in packed:
        kind = name[-2:]
        data, words = min(
            ((deflated(images[name], images[other]), other) for other in embedded if other.endswith(kind)), key=lambda found: len(found[0])
        )
        pack += data
        rows.append((name, None, words, len(pack), len(images[name])))

    twins = [program(f"{name[:-2]}_magnified_f") for name in names]
    for name, twin in zip(names, twins):
        check_uniforms(name, images[name], twin)

    def streams(reference):
        return [deflated(twin, (b"" if i == reference else twins[reference]) + images[names[i]]) for i, twin in enumerate(twins)]

    choices = [streams(reference) for reference in range(len(names))]
    reference = min(range(len(names)), key=lambda i: sum(map(len, choices[i])))
    for i, (name, twin, data) in enumerate(zip(names, twins, choices[reference])):
        pack += data
        rows.append((f"{name[:-2]}_magnified_f", None if i == reference else len(packed) + reference, name, len(pack), len(twin)))

    filter_start = len(rows)
    filtered = [line.strip() for line in (shaders / "getexel_twins.txt").read_text().splitlines()]
    filtered = [name for name in filtered if name and not name.startswith("#")]
    without, with_centre = ([program(f"{name[:-2]}_{kind}_f") for name in filtered] for kind in ("getexel", "getexelmagnified"))
    for name, *pair in zip(filtered, without, with_centre):
        for twin in pair:
            check_uniforms(name, images[name], twin, "uGeTexel")

    def filter_streams(reference):
        return [deflated(twin, (b"" if i == reference else without[reference]) + images[filtered[i]]) for i, twin in enumerate(without)]

    choices = [filter_streams(reference) for reference in range(len(filtered))]
    reference = min(range(len(filtered)), key=lambda i: sum(map(len, choices[i])))
    for i, (name, twin, data) in enumerate(zip(filtered, without, choices[reference])):
        pack += data
        rows.append((f"{name[:-2]}_getexel_f", None if i == reference else filter_start + reference, name, len(pack), len(twin)))
    for i, (name, twin) in enumerate(zip(filtered, with_centre)):
        pack += deflated(twin, without[i] + images[name])
        rows.append((f"{name[:-2]}_getexelmagnified_f", filter_start + i, name, len(pack), len(twin)))

    # A dictionary's number: a packed program's place in the table, or behind
    # those an embedded one's in EMBEDDED_WORDS.
    used = sorted({words for *_, words, _, _ in rows if words in embedded})
    number = {name: i for i, name in enumerate(packed)} | {name: len(rows) + i for i, name in enumerate(used)}
    lines = [
        "// GENERATED by scripts/pack-programs.py from the .gxp files: do not edit.",
        "/// Programs in the pack: the packed ones, then the twins with the centre",
        "/// texels (magnified_twins.txt's lines).",
        f"const PACKED_COUNT: usize = {len(rows)};",
        "/// Where the twins start.",
        f"const MAGNIFIED_START: usize = {len(packed)};",
        "/// Where those with the GE's filter start (getexel_twins.txt's lines, then",
        "/// the same with the centre texels).",
        f"const GETEXEL_START: usize = {filter_start};",
        "static PACKED_PROGRAMS: [PackedProgram; PACKED_COUNT] = [",
    ]
    for label, first, words, end, size in rows:
        first = NONE if first is None else first
        lines.append(f"    PackedProgram {{ words: [{first}, {number[words]}], end: {end}, bytes: {size} }}, // {label}")
    lines += [
        "];",
        "/// The embedded programs that are dictionaries.",
        f"static EMBEDDED_WORDS: [&[u8]; {len(used)}] = [",
        *(f"    &{embedded[name]}," for name in used),
        "];",
        "/// The packed programs' places in the table, by name.",
        "#[allow(non_upper_case_globals)]",
        "mod packed_place {",
        *(f"    pub const {name}: u16 = {i};" for i, name in enumerate(packed)),
        "}",
        "",
    ]
    write(shaders / "programs.pak", bytes(pack))
    write(shaders / "programs_pack.rs", "\n".join(lines).encode())
    total = sum(size for *_, size in rows)
    plain = sum(len(images[name]) for name in embedded)
    print(f"pack-programs: {len(packed)} programs, {len(names)} + 2 x {len(filtered)} twins, {total} bytes, {len(pack)} packed; {len(embedded)} programs embedded plainly, {plain} bytes")


main()
