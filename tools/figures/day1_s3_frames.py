"""Cropped frames for Day 1 S3, cut from figures that already exist (nothing is redrawn).

    .venv/bin/python tools/figures/day1_s3_frames.py

Each figure is put on white and cut to one box (source pixels, the ink plus a small margin), so the white
border of the source no longer costs the picture its size on the slide. The frames of the flattened chain
all take the same box: a frame and the finished figure sit on the same pixels.
Output: assets/figures/d1-s3-*-crop.png
"""
from pathlib import Path

from PIL import Image, ImageFilter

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

# "The chain rule" (part 2), "Compute the loss": the left picture first gains only the loss L and the dashed ochre
# step up to it; the dotted link to w1 and its dL/dw1 label come a click later. Cut from the finished picture
# (same canvas, 2500 x 2216): the link and the label are painted over with the plain path, which is drawn on the
# same pixels.
def loss_only_frame() -> None:
    import numpy as np

    def on_white(p: Path) -> np.ndarray:
        im = Image.open(p).convert("RGBA")
        return np.array(Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB"))

    full = on_white(OUT / "d1-s3-one-path-through-the-network-with.png")
    path = on_white(OUT / "d1-s3-chain-0-path-aligned.png")
    grey_f, grey_p = full.mean(-1), path.mean(-1)
    neutral = (full.max(-1).astype(int) - full.min(-1)) < 40       # the link and the label are black; w1 is blue
    link = neutral & (grey_f < 200) & (np.abs(grey_f - grey_p) > 40)  # black ink the plain path does not have
    zone = np.zeros(link.shape, bool)
    zone[200:560, 380:720] = True                                  # the dL/dw1 ? label
    zone[150:1700, 820:1312] = True                                # the dotted link, up to the L box's edge
    m = np.array(Image.fromarray(((link & zone) * 255).astype("uint8")).filter(ImageFilter.MaxFilter(13))) > 0
    ink = neutral & (grey_f < 250)                                 # only the black ink is painted over: w1's label
    out = np.where((m & zone & ink)[..., None], path, full)        # and the L box keep their own pixels
    Image.fromarray(out).save(OUT / "d1-s3-one-path-loss-only.png", optimize=True)
    # and the path alone (the slide opens on it), cut from the same picture, so the grey layer labels, which sit
    # a little differently in d1-s3-chain-0-path-aligned.png, do not move when the loss arrives
    r, g, b = (out[..., i].astype(int) for i in range(3))
    ochre = (r - b > 40) & (r >= g) & (g - b > 25)                 # the loss box, its step and (y - y-hat)^2
    ochre = np.array(Image.fromarray((ochre * 255).astype("uint8")).filter(ImageFilter.MaxFilter(5))) > 0
    Image.fromarray(np.where(ochre[..., None], path, out)).save(OUT / "d1-s3-one-path-plain.png", optimize=True)


loss_only_frame()
