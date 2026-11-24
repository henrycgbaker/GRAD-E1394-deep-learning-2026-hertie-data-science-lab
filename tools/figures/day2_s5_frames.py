"""Click-through frames for Day 2 S5, cut from figures that already exist (nothing is redrawn).

    python tools/figures/day2_s5_frames.py

The context-window slide builds all three frames of d2-s5-lm-corpus-windows (stream, windows, windows stacked
as a batch) on one spot. Their canvas has white margins, so all three are cut to one shared box (the union of
their ink) and keep one canvas. Output: assets/figures/d2-s5-lm-corpus-windows-crop-{1,2,3}.png

The four d2-s5-sequence-rows pictures (table, order, length, far) replace each other on one spot of the
'What makes a sequence different' slide, which has little height to spare; their wide white margins are cut
to one common box (the union of their ink), so all four keep one canvas and the content gets the room.
Output: assets/figures/d2-s5-sequence-rows-{table,order,length,far}-crop.png
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "assets" / "figures" / "doc" / "figs"
OUT = ROOT / "assets" / "figures"


def main() -> None:
    frames = [Image.open(FIGS / f"d2-s5-lm-corpus-windows-{k}.png").convert("RGB") for k in (1, 2, 3)]
    ink = np.zeros(np.asarray(frames[0].convert("L")).shape, bool)
    for im in frames:
        ink |= np.asarray(im.convert("L")) < 245
    rows, cols = np.nonzero(ink.any(axis=1))[0], np.nonzero(ink.any(axis=0))[0]
    pad = 30
    box = (max(cols.min() - pad, 0), max(rows.min() - pad, 0), min(cols.max() + pad, frames[0].width),
           min(rows.max() + pad, frames[0].height))
    for k, im in zip((1, 2, 3), frames):
        im.crop(box).save(OUT / f"d2-s5-lm-corpus-windows-crop-{k}.png", optimize=True)
    print("d2-s5-lm-corpus-windows-crop-*.png", box)


def sequence_rows() -> None:
    names = ("table", "order", "length", "far")
    ims = [Image.open(FIGS / f"d2-s5-sequence-rows-{n}.png").convert("RGB") for n in names]
    ink = np.zeros(np.asarray(ims[0].convert("L")).shape, bool)
    for im in ims:
        ink |= np.asarray(im.convert("L")) < 245
    rows, cols = np.nonzero(ink.any(axis=1))[0], np.nonzero(ink.any(axis=0))[0]
    pad = 30
    box = (max(cols.min() - pad, 0), max(rows.min() - pad, 0), min(cols.max() + pad, ims[0].width),
           min(rows.max() + pad, ims[0].height))
    for n, im in zip(names, ims):
        im.crop(box).save(OUT / f"d2-s5-sequence-rows-{n}-crop.png", optimize=True)
    print("d2-s5-sequence-rows-*-crop.png", box)


if __name__ == "__main__":
    main()
    sequence_rows()
