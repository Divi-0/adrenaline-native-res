"""Packs the "NativeRes Options" menu's own art into vita/assets/options-ui.bin
(format: core/src/options_menu.rs `ui_pack`). The menu's text needs nothing
here: it is drawn with the Vita's system font, as Adrenaline's menu is.

Run on the PC (needs Pillow) when the pictures or symbols change; the build
only embeds the packed file (vita/src/options_screen.rs).

  python scripts/pack-options-ui.py <sharp.png> <soft.png> [out]

- symbols: the button signs the system font may lack (cross, circle, left,
  right, up-down), drawn here, sized to the system font's capitals.
- pictures: the same frame rendered by the replay with the texel grid on
  (sharp) and off (`--no-texel-grid`, soft), cut at CROP: Kenka Bancho's HUD
  (tests/dumps/kb_ULUS10442/gate.bin, the top left):
    replay gate.bin gate-on.png; replay gate.bin gate-off.png --no-texel-grid
  Soft is stored as its difference from Sharp, which packs smaller.
"""

import struct
import sys
import zlib
from pathlib import Path

from PIL import Image, ImageDraw

CROP = (16, 2, 192, 98)  # left, top, right, bottom in the 960x544 picture
# Button symbols (core ui_pack::CROSS ...).
CROSS, CIRCLE, LEFT_ARROW, RIGHT_ARROW, UP_DOWN = 1, 2, 3, 4, 5
SYMBOL_PIXELS = 15  # about the system font's capital height in Adrenaline's menu
SYMBOL_ADVANCE = SYMBOL_PIXELS + 3
SUPERSAMPLE = 4


def symbol(code):
    big = SYMBOL_PIXELS * SUPERSAMPLE
    image = Image.new("L", (big, big), 0)
    draw = ImageDraw.Draw(image)
    stroke = max(SUPERSAMPLE * 2, big // 8)
    inset = stroke
    if code == CROSS:
        draw.line((inset, inset, big - inset, big - inset), fill=255, width=stroke)
        draw.line((inset, big - inset, big - inset, inset), fill=255, width=stroke)
    elif code == CIRCLE:
        draw.ellipse((inset // 2, inset // 2, big - inset // 2, big - inset // 2), outline=255, width=stroke)
    elif code == LEFT_ARROW:
        draw.polygon([(big * 0.8, big * 0.1), (big * 0.8, big * 0.9), (big * 0.15, big * 0.5)], fill=255)
    elif code == RIGHT_ARROW:
        draw.polygon([(big * 0.2, big * 0.1), (big * 0.2, big * 0.9), (big * 0.85, big * 0.5)], fill=255)
    elif code == UP_DOWN:
        draw.polygon([(big * 0.5, big * 0.0), (big * 0.85, big * 0.4), (big * 0.15, big * 0.4)], fill=255)
        draw.polygon([(big * 0.5, big * 1.0), (big * 0.85, big * 0.6), (big * 0.15, big * 0.6)], fill=255)
    return image.resize((SYMBOL_PIXELS, SYMBOL_PIXELS), Image.LANCZOS)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sharp_path, soft_path = sys.argv[1:3]
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).resolve().parent.parent / "vita/assets/options-ui.bin"

    codes = [CROSS, CIRCLE, LEFT_ARROW, RIGHT_ARROW, UP_DOWN]
    atlas_width = len(codes) * (SYMBOL_PIXELS + 1)
    atlas = Image.new("L", (atlas_width, SYMBOL_PIXELS), 0)
    entries = b""
    for index, code in enumerate(codes):
        x = index * (SYMBOL_PIXELS + 1)
        atlas.paste(symbol(code), (x, 0))
        entries += struct.pack("<BBHHBBBB", code, 0, x, 0, SYMBOL_PIXELS, SYMBOL_PIXELS, SYMBOL_PIXELS, SYMBOL_ADVANCE)

    sharp = Image.open(sharp_path).convert("RGB").crop(CROP)
    soft = Image.open(soft_path).convert("RGB").crop(CROP)
    width, height = sharp.size
    sharp_bytes = sharp.tobytes()
    delta = bytes((s - h) & 255 for h, s in zip(sharp_bytes, soft.tobytes()))

    data = bytearray(b"NRUI")
    data += struct.pack("<6H", 2, len(codes), atlas_width, SYMBOL_PIXELS, width, height)
    data += entries
    data += atlas.tobytes()
    data += sharp_bytes
    data += delta

    packed = b"NRUZ" + struct.pack("<I", len(data)) + zlib.compress(bytes(data), 9)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(packed)
    print(f"{out}: {len(packed)} bytes ({len(data)} unpacked): {len(codes)} symbols, pictures {width}x{height}")


if __name__ == "__main__":
    main()
