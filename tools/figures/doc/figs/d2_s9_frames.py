"""S9-only output helper: render a build's frames, then crop every frame of a group to one common box.

Henry's rule for figures (2026-11-23): a figure holds only the diagram and its labels; titles, notes and the
step strip live on the slide. Once those are gone the canvases have empty margins, so the frames of one
build are cropped to the union of their ink (plus a margin): every frame of a group keeps one canvas, so a
build still replaces in place without jumping.

    render_cropped(NAME, draw, states, durs, hold=4500, groups=None)
      writes NAME-1.png ... NAME-N.png (250 dpi), NAME.gif, and the static NAME.png/.svg (= last state).
      groups: lists of 1-based frame numbers that share one canvas (default: all frames). Frames in
      different groups are separate figures (one idea each) and are cropped on their own.

build.py runs this file as a script too, which is a no-op.
"""
import io
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

DPI = 250


def _img(c, dpi):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _ink_box(im, thr=245):
    a = np.asarray(im.convert("L"))
    ys, xs = np.where(a < thr)
    if not len(xs):
        return (0, 0, im.width, im.height)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


def render_cropped(name, draw, states, durs=2200, hold=4500, groups=None, pad=40, gif_scale=0.4):
    from d2_common import OUT
    ims = [_img(draw(st), DPI) for st in states]
    n = len(ims)
    groups = groups or [list(range(1, n + 1))]
    boxes = {}
    for g in groups:
        bb = [_ink_box(ims[i - 1]) for i in g]
        W, H = ims[g[0] - 1].size
        box = (max(0, min(b[0] for b in bb) - pad), max(0, min(b[1] for b in bb) - pad),
               min(W, max(b[2] for b in bb) + pad), min(H, max(b[3] for b in bb) + pad))
        for i in g:
            boxes[i] = box
    crops = []
    for i, im in enumerate(ims, 1):
        cr = im.crop(boxes[i])
        cr.save(f"{OUT}/{name}-{i}.png", dpi=(DPI, DPI))
        crops.append(cr)
    # GIF: frames of the first group only would jump between groups, so pad all to one size
    Wm, Hm = max(c.width for c in crops), max(c.height for c in crops)
    gfr = []
    for cr in crops:
        bg = Image.new("RGB", (Wm, Hm), "white")
        bg.paste(cr, (0, 0))
        bg = bg.resize((int(Wm * gif_scale), int(Hm * gif_scale)), Image.LANCZOS)
        gfr.append(bg.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    d = list(durs) if not np.isscalar(durs) else [durs] * n
    d[-1] = hold
    gfr[0].save(f"{OUT}/{name}.gif", save_all=True, append_images=gfr[1:], duration=d, loop=0, optimize=True)
    c = draw(states[-1])
    c.fig.savefig(f"{OUT}/{name}.svg", facecolor="white", bbox_inches="tight")
    plt.close(c.fig)
    crops[-1].save(f"{OUT}/{name}.png", dpi=(DPI, DPI))
    print(name, "frames", n, "boxes", sorted(set(boxes.values())))
    return crops


if __name__ == "__main__":
    pass
