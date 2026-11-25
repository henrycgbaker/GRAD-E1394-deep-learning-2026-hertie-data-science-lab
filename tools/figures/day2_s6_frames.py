"""Click-through frames for Day 2 S6, cut from figures that already exist (nothing is redrawn).

    python tools/figures/day2_s6_frames.py

The two stacked builds of d2-s5-rnn-matmul-stacked (the joined weight matrix, 2 frames; the batch step, 3 frames)
sit on canvases with wide white margins. Each chain is cut to one shared box (the union of its frames' ink, plus a
pad), so a frame replaced on a click keeps its canvas. Output: assets/figures/d2-s5-rnn-matmul-stacked-{chain}-{k}-crop.png
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1].parent
FIGS = ROOT / "assets" / "figures" / "doc" / "figs"
OUT = ROOT / "assets" / "figures"


def crop_chain(stem: str, n: int, pad: int = 50) -> None:
    frames = [Image.open(FIGS / f"{stem}-{k}.png").convert("RGB") for k in range(1, n + 1)]
    assert len({im.size for im in frames}) == 1, f"one chain, one canvas: {stem}"
    ink = np.zeros(np.asarray(frames[0].convert("L")).shape, bool)
    for im in frames:
        ink |= np.asarray(im.convert("L")) < 245
    rows, cols = np.nonzero(ink.any(axis=1))[0], np.nonzero(ink.any(axis=0))[0]
    box = (max(cols.min() - pad, 0), max(rows.min() - pad, 0), min(cols.max() + pad, frames[0].width),
           min(rows.max() + pad, frames[0].height))
    for k, im in enumerate(frames, 1):
        im.crop(box).save(OUT / f"{stem}-{k}-crop.png", optimize=True)
    print(stem, box, "size", (box[2] - box[0], box[3] - box[1]))


if __name__ == "__main__":
    crop_chain("d2-s5-rnn-matmul-stacked-concat", 2)
    crop_chain("d2-s5-rnn-matmul-stacked-batch", 3)
