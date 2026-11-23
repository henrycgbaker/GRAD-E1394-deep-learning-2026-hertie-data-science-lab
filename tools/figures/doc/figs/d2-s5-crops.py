"""Crops of built S5 pictures for slides where the original canvas leaves an empty band (a sibling of
d2-s5-frames.py; outputs are build products like every other doc figure).

1. The "Three limits" strip (one picture per limit, all the same pixel height, no white margin):
     d2-s5-path-length-rnn-strip.png          recurrence row of d2-s5-path-length-8 (the final hop: 7 hops, 0.03)
     d2-s5-context-bottleneck-strip.png        the 50-token squeeze of d2-s5-context-bottleneck-2 (no caption)
     d2-s5-sequential-parallel-rnn-strip.png   the RNN row of d2-s5-sequential-parallel-11 (10 ticks)
   Each is cut to its ink and scaled (down only) to the smallest of the three heights.
2. Tight variants: the original frames cut to the union of their ink (so frames still click through with nothing
   moving), white margin 24 px:
     d2-s5-seq-task-shapes-tight-1, -2, -5      d2-s5-context-bottleneck-tight-1..3
     d2-s5-rnn-step-matmul-batch-tight          d2-s5-rnn-hidden-state-run-long-tight
     d2-s5-lstm-gate-intuition-tight-1, -2

All read the built PNGs of other scripts. build.py does not see that dependency (it hashes code, not pictures), so
after changing any of d2-s5-path-length, -context-bottleneck, -sequential-parallel (d2-s5-path-length.py),
-seq-task-shapes, -rnn-step-matmul, -rnn-hidden-state-run, -lstm-gate-intuition, rebuild this one too
(build.py --force, or delete its line from assets/figures/doc/.build-cache.json). On a fresh build it fails once
(pictures not there yet) and build.py's retry, run after the stage, makes it."""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE
INK_LEVEL = 245                   # a pixel darker than this in any channel counts as ink


def load(stem):
    return Image.open(HERE / f"{stem}.png").convert("RGB")


def ink_box(im, region=None):
    """Bounding box (x0, y0, x1, y1) of the ink inside region (fractions x0, y0, x1, y1 of the picture)."""
    a = np.asarray(im)
    W_, H_ = im.size
    rx0, ry0, rx1, ry1 = region or (0, 0, 1, 1)
    X0, Y0, X1, Y1 = int(rx0 * W_), int(ry0 * H_), int(rx1 * W_), int(ry1 * H_)
    m = (a[Y0:Y1, X0:X1] < INK_LEVEL).any(axis=2)
    ys, xs = np.nonzero(m)
    return X0 + xs.min(), Y0 + ys.min(), X0 + xs.max() + 1, Y0 + ys.max() + 1


def pad_box(box, size, pad):
    x0, y0, x1, y1 = box
    return max(0, x0 - pad), max(0, y0 - pad), min(size[0], x1 + pad), min(size[1], y1 + pad)


def strips():
    # regions as fractions of the source canvas, read off the scripts' layouts
    src = [
        ("d2-s5-path-length-8", (0, 0, 1, 600 / 1130), "d2-s5-path-length-rnn-strip"),
        # d2-s5-context-bottleneck: canvas 3060 x 1060, 50-token column centred at x = 1480 (half-width 540),
        # caption at y = 960
        ("d2-s5-context-bottleneck-2", (900 / 3060, 0, 2060 / 3060, 900 / 1060), "d2-s5-context-bottleneck-strip"),
        ("d2-s5-sequential-parallel-11", (0, 0, 1, 570 / 1100), "d2-s5-sequential-parallel-rnn-strip"),
    ]
    cuts = []
    for stem, region, name in src:
        im = load(stem)
        cuts.append((im.crop(pad_box(ink_box(im, region), im.size, 4)), name))
    h = min(c.height for c, _ in cuts)
    for c, name in cuts:
        if c.height != h:
            c = c.resize((round(c.width * h / c.height), h), Image.LANCZOS)
        c.save(OUT / f"{name}.png", optimize=True)
    return h


def tight(stems, suffix_of=lambda s: s, pad=24):
    ims = [load(s) for s in stems]
    boxes = [ink_box(im) for im in ims]
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    for s, im in zip(stems, ims):
        im.crop(pad_box(box, im.size, pad)).save(OUT / f"{suffix_of(s)}.png", optimize=True)


def framed(base):
    return lambda s: s.replace(base, base + "-tight")


if __name__ == "__main__":
    h = strips()
    tight([f"d2-s5-seq-task-shapes-{k}" for k in (1, 2, 5)], framed("d2-s5-seq-task-shapes"))
    tight([f"d2-s5-context-bottleneck-{k}" for k in (1, 2, 3)], framed("d2-s5-context-bottleneck"))
    tight(["d2-s5-rnn-step-matmul-batch"], lambda s: s + "-tight")
    tight(["d2-s5-rnn-hidden-state-run-long"], lambda s: s + "-tight")
    tight([f"d2-s5-lstm-gate-intuition-{k}" for k in (1, 2)], framed("d2-s5-lstm-gate-intuition"))
    print("d2-s5 crops: three limit strips at height", h, "px; tight variants written")
