<div align="center">

<p><img src=".github/images/logo.svg" alt="NativeRes" width="441"></p>

### PSP games at the PS Vita's native resolution

NativeRes is a plugin for Adrenaline.<br>
The Vita's own GPU draws each PSP game at 960×544, where the emulator shows a 480×272 picture scaled up.

![Works with Adrenaline 8](https://img.shields.io/badge/works%20with-Adrenaline%208-blue)
![Latest release](https://img.shields.io/github/v/release/Divi-0/adrenaline-native-res?color=blue)
![Downloads](https://img.shields.io/github/downloads/Divi-0/adrenaline-native-res/total?color=blue)
![License](https://img.shields.io/github/license/Divi-0/adrenaline-native-res?color=blue)

<p><img src=".github/images/compare.png" alt="The same race in Need for Speed: Underground Rivals twice: jagged cars and a hard-to-read road sign in stock Adrenaline at 480×272, clean edges and a readable sign in NativeRes at 960×544" width="830"></p>

</div>


> NativeRes is still in development. Some games show wrong pictures or run slower than without it, and
> heavy 3D scenes can drop frames. See how yours does on the
> [tested games](https://divi-0.github.io/adrenaline-native-res/games.html) page, and back up your saves first.

## How it works

Adrenaline runs games in Sony's PSP emulator, which draws the PSP's graphics engine (the GE) at 480×272.
NativeRes lets it do that and draws every frame on the Vita's GPU:

1. A small PSP plugin, which NativeRes installs by itself, notes each display list the game sends to the GE.
2. On the Vita side, a capture thread reads those lists without changing them and turns them into draws.
3. The Vita's GPU draws them at 960×544, and that picture goes to the screen instead of Sony's.

Movies and other frames the game's CPU draws are Sony's own picture, scaled up.

### Compared with GePatch

[GePatch](https://github.com/TheOfficialFloW/GePatch) by TheFloW was the first plugin to show PSP games at a
higher resolution in Adrenaline. NativeRes hooks the GE functions the same way, but draws differently:

| | GePatch | NativeRes |
|---|---|---|
| Who draws the picture | Sony's emulator, into a bigger framebuffer | The Vita's GPU |
| Cost | Four times the pixels for the emulated GE: a big frame-rate loss | Work for the Vita's GPU and spare CPU time, beside the emulation |
| Color | 16-bit | 32-bit |
| The game's display lists | Rewritten in place | Only read |
| Movies | Missing in some games | Sony's picture, scaled up |

## Installation

You need a PS Vita with HENkaku/taiHEN (tested on firmware 3.65 with Enso) and a working
[Adrenaline 8](https://github.com/isage/Adrenaline).

1. Download `adrenaline-native-res.suprx` from the
   [latest release](https://github.com/Divi-0/adrenaline-native-res/releases/latest).
2. Copy it to `ur0:tai/` on the Vita, with VitaShell for example.
3. Add these two lines to `ur0:tai/config.txt`. If you already have a `*PSPEMUCFW` section, add only the
   second line to it.

   ```
   *PSPEMUCFW
   ur0:tai/adrenaline-native-res.suprx
   ```
   > If `ux0:tai/config.txt` exists, taiHEN reads that file instead. Add the lines there.
4. Reboot the Vita, open Adrenaline and start a game. The first game pauses once and asks how 2D graphics
   should look: **Sharp** or **Soft**.

### Uninstalling

Remove the plugin's line from taiHEN's `config.txt` and reboot. Then delete:

- `ur0:tai/adrenaline-native-res.suprx`
- `ux0:data/nativeres/`
- `seplugins/nativeres.prx` on Adrenaline's Memory Stick, and its line in `seplugins/plugins.txt`

## Troubleshooting

Each time Adrenaline starts, the plugin writes `ux0:data/nativeres/log.txt`. Its lines are marked `OK`,
`WARNING` or `ERROR`, and the last one shows how far the start got.

| What you see | What it means |
|---|---|
| No `log.txt` | taiHEN didn't load the plugin. Check the line in `config.txt`, the file's name and place, whether `ux0:tai/config.txt` exists, and that you rebooted. |
| `ERROR` about AdrenalineUser, settings or hooks | This Adrenaline isn't supported. NativeRes needs Adrenaline 8 from [isage/Adrenaline](https://github.com/isage/Adrenaline). |
| `ERROR`: the PSP side `is another version` | You loaded a savestate from an older version, or an old `nativeres.prx` is still in `seplugins`. Start the game fresh and make a new savestate. |
| Ends at `waiting for the PSP side` with a game running | The PSP side didn't start. The `psp plugin` line shows where it was installed; that must be the Memory Stick location set in Adrenaline. |

Still stuck, or a game looks wrong? [Open an issue](https://github.com/Divi-0/adrenaline-native-res/issues)
with the game's title ID and your `log.txt`.

## Building

You only need Docker. The image holds vitasdk, pspdev and a pinned Rust nightly:

```sh
docker build -t nativeres-sdk docker
docker run --rm -v "$PWD:/src" -w /src nativeres-sdk bash -lc "sh scripts/build.sh"
```

This runs the PC tests and writes `target/adrenaline-native-res.suprx`.


> The picture regression test needs frame dumps of commercial games, which can't be published. Without
> them it passes and says so.

| Folder | What's inside |
|---|---|
| `core/` | Reads the PSP's display lists and builds the frames. No Vita code, so it is tested on a PC. |
| `vita/` | The renderer on the Vita: hooks, threads, GPU programs, options menu |
| `plugin/` | The taiHEN plugin that wraps `vita/` |
| `psp/` | The PSP side that the plugin carries and installs |
| `replay/` | Draws a recorded frame on the PC, for the regression tests |
| `shadercompiler/` | A Vita app that compiles the shaders |
| `site/` | The project website |

### Shaders

The compiled shaders are checked in, so you only need this to change one:

1. Edit the `.cg` source in `vita/shaders/`. If it has generated variants, run `scripts/shader-variants.sh`.
2. Build the compiler app with `sh scripts/build-shadercompiler.sh` in the Docker image and install the VPK.
   It needs Sony's `libshacccg.suprx` in `ur0:data/`, which isn't included.
3. Copy the changed `.cg` files to `ux0:data/nativeres/shaders/`, start the app, and copy the `.gxp` files it
   writes back to `vita/shaders/`.

## Credits

- [Adrenaline](https://github.com/isage/Adrenaline) by TheFloW, isage and contributors: what this plugin runs in.
- [GePatch](https://github.com/TheOfficialFloW/GePatch) by TheFloW: how to hook the GE on the PSP side.
- [PPSSPP](https://github.com/hrydgard/ppsspp): the reference for how the GE behaves. Many parts of `core/`
  follow it, and the comments say where.
- [SceShaccCgExt](https://github.com/bythos14/SceShaccCgExt) by bythos14 and Rinnegatamante: how to switch on
  the Vita-specific extensions of Sony's shader compiler.

Game names and pictures belong to their publishers.

---

This project is developed with the help of AI (Claude by Anthropic).
