"""Click-through frames for Day 2 S7 (attention), cut from figures that already exist (nothing is redrawn).

    python tools/figures/day2_s7_frames.py

Run after tools/figures/doc/build.py. Output, all in assets/figures/:

- d2-s7-limit-even-{state,clock}.png: the all-to-all arcs (d2-s6-limit-path-attn-all-even) padded with white onto
  the canvas of the picture it replaces on "Three limits of recurrence" (the static-context frame of row 2, the
  clock of row 3), so the replacement keeps that picture's box.
- d2-s7-causal-read-0.png: "For reading" opens with the whole figure greyed out (d2-s6-causal-steps-1, faded).
- d2-s7-causal-write-{1,2,3}.png: "For writing" in three steps (author: "start with just full score S matrix >
  apply mask (just apply it on the S + M matrix, no need for additional M) > add softmax & A"): frames 1, 2 and 8
  of d2-s6-causal-mask with the separate small M matrix blanked, cut and scaled onto the canvas of
  d2-s6-causal-steps (that series is the same drawing at 0.8 scale, cropped at the bottom), so the figure sits on
  the same pixels as on "For reading".
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1].parent
FIGS = ROOT / "assets" / "figures" / "doc" / "figs"
OUT = ROOT / "assets" / "figures"


def load(stem: str) -> Image.Image:
    return Image.open(FIGS / f"{stem}.png").convert("RGB")


def pad_to(im: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Centre im on a white canvas of the given size (it must fit)."""
    assert im.width <= size[0] and im.height <= size[1], (im.size, size)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(im, ((size[0] - im.width) // 2, (size[1] - im.height) // 2))
    return canvas


def limits() -> None:
    even = load("d2-s6-limit-path-attn-all-even")
    state = load("d2-s5-static-context-v2-tight-2")          # 3436 x 860: scale its aspect to the arcs' width
    h = round(even.width * state.height / state.width)
    pad_to(even, (even.width, h)).save(OUT / "d2-s7-limit-even-state.png", optimize=True)
    clock = load("d2-s6-limit-clock-rnn")
    assert clock.width == even.width
    pad_to(even, clock.size).save(OUT / "d2-s7-limit-even-clock.png", optimize=True)


def causal() -> None:
    steps = load("d2-s6-causal-steps-1")
    grey = steps.convert("L").convert("RGB")
    Image.blend(grey, Image.new("RGB", grey.size, "white"), 0.72).save(OUT / "d2-s7-causal-read-0.png", optimize=True)

    f1, f2, f8 = (load(f"d2-s6-causal-mask-{k}") for k in (1, 2, 8))
    a1, a2 = (np.asarray(f.convert("L"), float) for f in (f1, f2))
    W, H = f1.size
    x0, x1, y0, y1 = int(0.40 * W), int(0.57 * W), int(0.42 * H), int(0.90 * H)   # between the arrow and A, below it
    diff = np.abs(a1[y0:y1, x0:x1] - a2[y0:y1, x0:x1]) > 30
    ys, xs = np.nonzero(diff)
    box = (x0 + xs.min() - 12, y0 + ys.min() - 12, x0 + xs.max() + 12, y0 + ys.max() + 12)
    print("small M matrix blanked:", box)
    scale = steps.width / W
    crop = (0, 0, W, round(steps.height / scale))
    for k, im in enumerate((f1, f2, f8), 1):
        im = im.copy()
        if k > 1:
            im.paste((255, 255, 255), box)
        im.crop(crop).resize(steps.size, Image.LANCZOS).save(OUT / f"d2-s7-causal-write-{k}.png", optimize=True)
    # check the claim in the docstring: frame 1 of the mask series, so scaled, lands on causal-steps-1
    a = np.asarray(Image.open(OUT / "d2-s7-causal-write-1.png").convert("L"), float)
    b = np.asarray(steps.convert("L"), float)
    print("write-1 vs steps-1: mean grey difference", round(float(np.abs(a - b).mean()), 2), "(0-255)")


if __name__ == "__main__":
    limits()
    causal()
