"""Click-through frames for Day 1 S2, cut from figures that already exist (nothing is redrawn).

    python tools/figures/day1_s2_frames.py

A multi-panel figure becomes one frame per click: the panels not yet shown are painted white, so every
frame has the size of the original and the panels stay exactly where they are. Each animation also gets
its finished frame as a still (the picture a click on the animation pauses on). Output: assets/figures/d1-s2-*.png
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "assets" / "figures" / "doc"
OUT = ROOT / "assets" / "figures"


def gap_centre(im: Image.Image, near: float, axis: int = 0, band: tuple[float, float] = (0, 1)) -> int:
    """The middle of the all-white run of columns (axis 0) or rows (axis 1) closest to `near` (a fraction)."""
    a = np.asarray(im.convert("L"))
    lo, hi = (int(b * a.shape[axis]) for b in band)  # only look at this part of the other axis
    a = a[lo:hi, :] if axis == 0 else a[:, lo:hi]
    white = (a > 250).all(axis=axis)
    runs, start = [], None
    for i, w in enumerate(list(white) + [False]):
        if w and start is None:
            start = i
        elif not w and start is not None:
            runs.append((start, i)); start = None
    target = near * len(white)
    s, e = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - target))
    return (s + e) // 2


def mask(im: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    out = im.convert("RGB").copy()
    out.paste((255, 255, 255), box)
    return out


def width_pair() -> None:
    """Width: the narrow and the wide layer, both cut to one box around their joint ink, so the pair stays at
    one scale and fills its half of the slide (the originals carry a wide white margin)."""
    srcs = [DOC / "s1-net-layer-narrow.png", DOC / "s1-net-layer-wide.png"]
    ims = [Image.open(s).convert("RGB") for s in srcs]
    ink = [np.nonzero(np.asarray(im.convert("L")) < 245) for im in ims]
    pad = 20
    box = (max(min(xs.min() for _, xs in ink) - pad, 0), max(min(ys.min() for ys, _ in ink) - pad, 0),
           max(xs.max() for _, xs in ink) + pad, max(ys.max() for ys, _ in ink) + pad)
    for s, im in zip(srcs, ims):
        im.crop(box).save(OUT / f"d1-s2-{s.stem.removeprefix('s1-')}-trim.png")


def main() -> None:
    width_pair()

    # classify | detect | a new feature: one panel per click (each '=' arrives with the panel after it)
    im = Image.open(DOC / "figs" / "s1-classify-detect-feature.png")
    w, h = im.size
    c1, c2 = gap_centre(im, 0.31), gap_centre(im, 0.655)  # the white gaps just before each '='
    mask(im, (c1, 0, w, h)).save(OUT / "d1-s2-classify-detect-feature-1of3.png")
    mask(im, (c2, 0, w, h)).save(OUT / "d1-s2-classify-detect-feature-2of3.png")

    # without the squash | with the squash
    im = Image.open(DOC / "figs" / "s1-new-column-rank.png")
    w, h = im.size
    mask(im, (gap_centre(im, 0.49), 0, w, h)).save(OUT / "d1-s2-new-column-rank-1of2.png")

    # XOR: input space first, hidden space on the click; the legend under both stays
    im = Image.open(DOC / "s1-xor.png")
    w, h = im.size
    x = gap_centre(im, 0.455, band=(0.1, 0.85))  # between the two panels, above the legend
    y = gap_centre(im, 0.90, axis=1)  # between the axis labels and the legend
    mask(im, (x, 0, w, y)).save(OUT / "d1-s2-xor-1of2.png")

    # D: each layer picture opens without its shapes and gains them on the click; the opening frame is the
    # finished picture with the shape rows painted white, so the diagram does not move or rescale
    im = Image.open(DOC / "s1-neuron-v5.png")
    w, h = im.size
    mask(im, (0, gap_centre(im, 0.85, axis=1), w, h)).save(OUT / "d1-s2-neuron-v5-noshapes.png")  # keep x w + b = z
    for src, name in [(DOC / "s1-net-one-layer-eq.png", "d1-s2-net-one-layer-noeq.png"),
                      (OUT / "d1-s2-the-usual-one-layer-network-fed-2.png", "d1-s2-the-usual-one-layer-network-fed-noeq.png")]:
        im = Image.open(src)
        w, h = im.size
        mask(im, (0, gap_centre(im, 0.79, axis=1), w, h)).save(OUT / name)  # the gap between network and equation

    # networks & their shapes: trimmed to its ink (plus a small border) so it can fill the slide's width
    im = Image.open(OUT / "d1-s2-network-per-layer-matrices-side-side.png").convert("RGB")
    ys, xs = np.nonzero(np.asarray(im.convert("L")) < 245)
    pad = 20
    im.crop((xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad)).save(
        OUT / "d1-s2-network-per-layer-matrices-side-side-trim.png")

    # the MLP builds click by click (the author paces it): the ten frames of the v3 build (empty units first,
    # then the pre-activation z on its own step; figs/s1-net-build-v3.py), step-9 being the finished network
    frames = sorted((DOC / "figs" / "s1-net-build-v3-simple-frames").glob("step-*.png"))
    for k, f in enumerate(frames):
        Image.open(f).convert("RGB").save(OUT / f"d1-s2-building-the-network-step-{k}.png")

    # the finished frame of each animation
    for gif in ["figs/s1-composition-v2.gif", "figs/s1-composition-text-v2.gif", "figs/s2-collapse-matrix.gif",
                "figs/s1-matmul-v4-1-dot.gif", "figs/s1-matmul-v4-2-scan.gif", "figs/s1-matmul-v4-3-batch.gif"]:
        g = Image.open(DOC / gif)
        g.seek(0 if "composition" in gif else g.n_frames - 1)  # composition: the whole network is its first frame
        g.convert("RGB").save(OUT / f"d1-s2-{Path(gif).stem}-still.png")


if __name__ == "__main__":
    main()
