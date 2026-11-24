"""Click-through frames for Day 2 S5, cut from figures that already exist (nothing is redrawn).

    python tools/figures/day2_s5_frames.py

The context-window slide shows only frames 1 and 2 of d2-s5-lm-corpus-windows (frame 3, the windows stacked
as a batch, belongs to the Batches slide). Their canvas keeps empty room for frame 3's rows, so both are cut
to one common box: the rows that frame 2 uses. Output: assets/figures/d2-s5-lm-corpus-windows-top-{1,2}.png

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
    frames = [Image.open(FIGS / f"d2-s5-lm-corpus-windows-{k}.png").convert("RGB") for k in (1, 2)]
    ink = (np.asarray(frames[1].convert("L")) < 245).any(axis=1)  # rows of frame 2 with any ink
    bottom = int(np.nonzero(ink)[0].max()) + 40
    for k, im in zip((1, 2), frames):
        im.crop((0, 0, im.width, min(bottom, im.height))).save(OUT / f"d2-s5-lm-corpus-windows-top-{k}.png", optimize=True)
        print(f"d2-s5-lm-corpus-windows-top-{k}.png", im.width, min(bottom, im.height))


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
