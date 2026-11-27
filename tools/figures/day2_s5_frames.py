"""Click-through frames for Day 2 S5, cut from figures that already exist (nothing is redrawn).

    python tools/figures/day2_s5_frames.py

The context-window slide builds all three frames of d2-s5-lm-corpus-windows (stream, windows, windows stacked
as a batch) on one spot. Their canvas has white margins, so all three are cut to one shared box (the union of
their ink) and keep one canvas. Output: assets/figures/d2-s5-lm-corpus-windows-crop-{1,2,3}.png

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


def crop_chain(*chains: list[str], pad: int = 30) -> None:
    """Crop the frames of each click chain to one shared box (the union of their ink), so a frame replaced on a
    click keeps its canvas. Chains passed together (views stacked on the slide, drawn on canvases of one width at
    one scale) also share the box's columns, so they stay aligned with each other. Prints each chain's size."""
    ims = {n: Image.open(FIGS / f"d2-s5-sequence-rows-{n}.png").convert("RGB") for ch in chains for n in ch}
    assert len({im.width for im in ims.values()}) == 1, "chains cropped together need one canvas width"
    ink = {n: np.asarray(im.convert("L")) < 245 for n, im in ims.items()}
    cols = np.nonzero(np.any([k.any(axis=0) for k in ink.values()], axis=0))[0]
    x0, x1 = max(cols.min() - pad, 0), min(cols.max() + pad, next(iter(ims.values())).width)
    for ch in chains:
        assert len({ims[n].size for n in ch}) == 1, f"one chain, one canvas: {ch}"
        rows = np.nonzero(np.any([ink[n].any(axis=1) for n in ch], axis=0))[0]
        box = (x0, max(rows.min() - pad, 0), x1, min(rows.max() + pad, ims[ch[0]].height))
        for n in ch:
            ims[n].crop(box).save(OUT / f"d2-s5-sequence-rows-{n}-crop.png", optimize=True)
        print("sequence-rows", ch, box, "size", (box[2] - box[0], box[3] - box[1]))


if __name__ == "__main__":
    main()
    crop_chain(["table", "table-n"])
    crop_chain(["order-tokens", "length", "far"], ["order", "length-X", "far-X"])
