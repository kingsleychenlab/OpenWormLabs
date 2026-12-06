"""Draw the app icon (the worm of the app's favicon on a white tile) and save it as a macOS .icns file.

  python packaging/macos/make_icon.py OUT.icns      (uses Pillow and the Mac's iconutil)
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ACCENT = (42, 120, 214, 255)  # the app's accent colour, #2a78d6
# The favicon's path "M5 22c4 0 4-12 8-12s4 12 8 12 4-8 6-8" (32-unit box) as cubic Bezier segments
SEGMENTS = [((5, 22), (9, 22), (9, 10), (13, 10)), ((13, 10), (17, 10), (17, 22), (21, 22)),
            ((21, 22), (25, 22), (25, 14), (27, 14))]


def master(size: int = 2048) -> Image.Image:
    """The icon at `size` px: a rounded white tile with a soft shadow (Apple's icon grid: tile 824/1024)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    k = size / 1024
    x0, x1, r = 100 * k, 924 * k, 185 * k
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle((x0, x0 + 12 * k, x1, x1 + 12 * k), r, fill=(0, 0, 0, 70))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(14 * k)))
    tile = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(tile).rounded_rectangle((x0, x0, x1, x1), r, fill=(255, 255, 255, 255), outline=(225, 225, 230, 255),
                                           width=max(1, round(2 * k)))
    img.alpha_composite(tile)
    t = np.linspace(0, 1, 400)[:, None]
    pts = np.vstack([(1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
                     for p0, p1, p2, p3 in (np.array(s, float) for s in SEGMENTS)])
    scale = 600 * k / 22  # the worm spans 22 units: make it 600 of 1024 px wide, centred on the tile
    centre = np.array([16, 16]) * scale - size / 2
    xy = pts * scale - centre
    w = 3.2 * scale / 2
    draw = ImageDraw.Draw(img)
    for x, y in xy:  # a disc at every sample: a thick curve with round ends
        draw.ellipse((x - w, y - w, x + w, y + w), fill=ACCENT)
    return img


def main(out: Path) -> None:
    big = master()
    with tempfile.TemporaryDirectory() as tmp:
        iconset = Path(tmp) / "OpenWormLabs.iconset"
        iconset.mkdir()
        for px in (16, 32, 128, 256, 512):
            big.resize((px, px), Image.LANCZOS).save(iconset / f"icon_{px}x{px}.png")
            big.resize((2 * px, 2 * px), Image.LANCZOS).save(iconset / f"icon_{px}x{px}@2x.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(out)], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
