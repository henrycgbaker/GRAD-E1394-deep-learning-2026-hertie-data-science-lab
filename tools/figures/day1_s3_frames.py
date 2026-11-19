"""Cropped frames for Day 1 S3, cut from figures that already exist (nothing is redrawn).

    .venv/bin/python tools/figures/day1_s3_frames.py

Each figure is put on white and cut to one box (source pixels, the ink plus a small margin), so the white
border of the source no longer costs the picture its size on the slide. The frames of the flattened chain
all take the same box: a frame and the finished figure sit on the same pixels.
Output: assets/figures/d1-s3-*-crop.png
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets" / "figures"
DOC = OUT / "doc" / "figs"

Box = tuple[int, int, int, int]


def crop(src: Path, name: str, box: Box) -> None:
    im = Image.open(src).convert("RGBA")
    white = Image.new("RGBA", im.size, (255, 255, 255, 255))
    Image.alpha_composite(white, im).convert("RGB").crop(box).save(OUT / f"d1-s3-{name}-crop.png", optimize=True)


# The flattened chain ("The chain rule", two slides): canvas 3533 x 1166, ink 144..3387 x 160..952.
CHAIN: Box = (104, 120, 3427, 992)
for src, name in [
    (OUT / "d1-s3-chain-1-forward-padded.png", "chain-1-forward"),
    (OUT / "d1-s3-chain-2-loss-padded.png", "chain-2-loss"),
    (OUT / "d1-s3-chain-backward-1of4.png", "chain-backward-1of4"),
    (OUT / "d1-s3-chain-backward-2of4.png", "chain-backward-2of4"),
    (OUT / "d1-s3-chain-backward-3of4.png", "chain-backward-3of4"),
    (DOC / "s2-chain-3-backward.png", "chain-backward-4of4"),
    (OUT / "d1-s3-chain-backward-times.png", "chain-backward-times"),
]:
    crop(src, name, CHAIN)

# "Rinse & repeat": batches, epochs and early stopping. Canvas 3200 x 1800, ink 86..3086 x 192..1772.
crop(DOC / "s2-loop-epochs.png", "loop-epochs", (56, 162, 3116, 1800))

# "Opening up .fit()": convex vs non-convex loss. Canvas 2424 x 1168, ink 82..2393 x 34..1087.
crop(OUT / "s2-loss-landscapes.png", "loss-landscapes", (62, 14, 2413, 1107))
