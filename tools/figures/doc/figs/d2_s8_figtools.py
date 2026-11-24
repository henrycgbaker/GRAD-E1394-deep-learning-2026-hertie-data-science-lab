"""S8-only helpers (local to the d2-s8 / d2-s7-llm figures that S8 uses; not a shared module).

render_trim(): d2_s7_llm_common.render(), then every output of the figure (NAME-1..N.png, NAME.png, NAME.gif) is
cropped to ONE box: the union of the ink over all frames, plus a margin. Frames keep one canvas, so nothing jumps
on a click, and the white space left where a title or a step strip was taken out of the figure is gone.
(The .svg is left uncropped; the decks use the PNGs.)

build.py runs this module as a script too, which is a no-op.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from d2_s7_llm_common import render, OUT


def _ink_box(path, thr=245):
    a = np.asarray(Image.open(path).convert("L"))
    ys, xs = np.where(a < thr)
    if len(xs) == 0:
        return None, a.shape
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), a.shape


def trim_outputs(name, n, pad=0.012, out=OUT):
    """Crop NAME-1..n.png, NAME.png and NAME.gif to the union ink box (as fractions, so the 100-dpi GIF matches)."""
    frames = [f"{out}/{name}-{i}.png" for i in range(1, n + 1)]
    boxes = []
    for f in frames:
        b, (h, w) = _ink_box(f)
        if b:
            boxes.append((b[0] / w, b[1] / h, b[2] / w, b[3] / h))
    x0 = max(0.0, min(b[0] for b in boxes) - pad)
    y0 = max(0.0, min(b[1] for b in boxes) - pad)
    x1 = min(1.0, max(b[2] for b in boxes) + pad)
    y1 = min(1.0, max(b[3] for b in boxes) + pad)

    def crop(im):
        w, h = im.size
        return im.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))

    for f in frames + [f"{out}/{name}.png"]:
        if os.path.exists(f):
            crop(Image.open(f)).save(f)
    g = f"{out}/{name}.gif"
    if os.path.exists(g):
        im = Image.open(g)
        fr, durs = [], []
        try:
            while True:
                fr.append(crop(im.convert("RGB")))
                durs.append(im.info.get("duration", 1000))
                im.seek(im.tell() + 1)
        except EOFError:
            pass
        q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in fr]
        q[0].save(g, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)


def render_trim(name, draw, states, durs, pad=0.012, **kw):
    render(name, draw, states, durs, **kw)
    trim_outputs(name, len(states), pad=pad)


if __name__ == "__main__":
    pass
