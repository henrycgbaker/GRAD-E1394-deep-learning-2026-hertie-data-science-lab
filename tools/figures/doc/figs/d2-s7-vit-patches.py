"""d2-s7-vit-patches: an image becomes a sequence of tokens (ViT), redrawn in the S6 grammar
(replaces assets/figures/d2-s6c-a-224-224-image-cut-into.png for "Images are sequences too / Tokenise, then transform").
A 224 x 224 x 3 image (a drawn scene, greyscale here) is cut into 14 x 14 = 196 patches of 16 x 16 x 3; each patch
is flattened to 16 * 16 * 3 = 768 numbers; one linear layer E (768 x d, blue: the embedding, as for words) turns each
into a token; a learned [CLS] row is put in front and positions P (terracotta) added: X_0 is 197 x d; then the
identical encoder blocks (attention plum, MLP sage), and a head (ochre) on the [CLS] row.
  -1  the image and its patch grid (one patch outlined)
  -2  flatten each patch, times E: 196 tokens, a 196 x d matrix, like the rows of a sentence
  -3  [CLS] + positions, then the same encoder as for text, and a head on [CLS]"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_E, C_P, C_ATT, C_MLP, C_HEAD, tint, W, T, arr,
                          line, rbox, cells, outline, snap, write_gif)

CW, CH = 2600, 900
YC = 470                                      # vertical centre line


def scene():
    n = 224
    yy, xx = np.mgrid[0:n, 0:n]
    img = 0.78 - 0.25 * yy / n                                      # sky
    img[(xx - 165) ** 2 + (yy - 52) ** 2 < 24 ** 2] = 0.97            # sun
    hill = 150 + 18 * np.cos((xx - 150) / 40)
    img[yy > hill] = 0.42                                           # hill
    img[yy > 165] = 0.36
    house = (xx > 38) & (xx < 92) & (yy > 112) & (yy < 168)
    img[house] = 0.18
    roof = (yy > 80) & (yy <= 112) & (np.abs(xx - 65) < (yy - 80) * 0.95 + 1)
    img[roof] = 0.12
    img[(xx > 58) & (xx < 72) & (yy > 140) & (yy < 168)] = 0.55       # door
    return img


def draw(k):
    c = Canvas(CW, CH)
    caps = ["an image, cut into $16 \\times 16$ patches: $14 \\times 14 = 196$ of them",
            "flatten each patch, then one linear layer $E$: 196 tokens, like the words of a sentence",
            "add [CLS] and positions, then the very same encoder as for text"]
    # the image
    x0, s = 90, 420
    y0 = YC - s / 2
    c.ax.imshow(scene(), cmap="gray", vmin=0, vmax=1, extent=(x0, x0 + s, y0 + s, y0), zorder=1,
                interpolation="nearest")
    c.ax.set_xlim(0, CW)
    c.ax.set_ylim(CH, 0)
    for i in range(15):
        line(c, (x0 + i * s / 14, y0), (x0 + i * s / 14, y0 + s), color="white", lw=1.6, z=2)
        line(c, (x0, y0 + i * s / 14), (x0 + s, y0 + i * s / 14), color="white", lw=1.6, z=2)
    pi, pj = 3, 2                                        # the outlined patch: row 4, column 3
    ps = s / 14
    c.ax.add_patch(Rectangle((x0 + pj * ps, y0 + pi * ps), ps, ps, fc="none", ec=INK, lw=4, zorder=4))
    c.text(x0 + s / 2, y0 - 40, W("image"), fs=28)
    c.text(x0 + s / 2, y0 + s + 42, r"$224 \times 224 \times 3$", fs=26, color=MUTED)
    c.text(x0 + s / 2, y0 + s + 92, r"$14 \times 14 = 196$" + W(" patches"), fs=25, color=MUTED)
    if k >= 2:
        # flattened patches: a 196 x 768 matrix (8 rows drawn, the outlined patch dark)
        xm, wm, rh = 610, 240, 26
        rows = 9
        ym = YC - rows * rh / 2
        for r in range(rows):
            fc = "#8a8a8a" if r == 3 else DATA
            c.ax.add_patch(Rectangle((xm, ym + r * rh), wm, rh, fc=fc, ec="white", lw=1.4, zorder=3))
        c.text(xm + wm / 2, ym + rows * rh + 20, r"$\vdots$", fs=26, color=MUTED)
        line(c, (x0 + (pj + 1) * ps, y0 + (pi + .5) * ps), (xm - 8, ym + 3.5 * rh), color="#6a6a6a", lw=2.4,
             ls=(0, (4, 3)), z=3)
        c.text(xm + wm / 2, ym - 40, W("flattened patches"), fs=26)
        c.text(xm + wm / 2, ym + rows * rh + 85, r"$196 \times 768$", fs=26, color=MUTED)
        c.text(xm + wm + 40, YC, r"$\times$", fs=32, color=DARK)
        rbox(c, xm + wm + 130, YC, 120, 120, r"$E$", ec=C_E, fc=tint(C_E, .2), lw=4, fs=34, r=10)
        c.text(xm + wm + 130, YC + 100, r"$768 \times d$", fs=24, color=MUTED)
        c.text(xm + wm + 230, YC, r"$=$", fs=32, color=DARK)
        xt = xm + wm + 270                          # tokens: 196 x d
        for r in range(rows):
            c.ax.add_patch(Rectangle((xt, ym + r * rh), 140, rh, fc=DATA, ec="white", lw=1.4, zorder=3))
        c.text(xt + 70, ym + rows * rh + 20, r"$\vdots$", fs=26, color=MUTED)
        c.text(xt + 70, ym - 40, W("tokens"), fs=26)
        c.text(xt + 70, ym + rows * rh + 85, r"$196 \times d$", fs=26, color=MUTED)
    if k >= 3:
        xa = 1310
        c.text(xa, YC, r"$\to$", fs=34, color=DARK)
        xx0 = 1470
        c.ax.add_patch(Rectangle((xx0, ym - rh), 150, rh, fc=tint(C_E, .45), ec="white", lw=1.4, zorder=3))
        c.text(xx0 - 10, ym - rh / 2, W("[CLS]"), fs=24, ha="right", color=C_E)
        for r in range(rows):
            c.ax.add_patch(Rectangle((xx0, ym + r * rh), 150, rh, fc=DATA, ec="white", lw=1.4, zorder=3))
        c.text(xx0 + 75, ym + rows * rh + 20, r"$\vdots$", fs=26, color=MUTED)
        c.text(xx0 + 195, YC, r"$+$", fs=32, color=DARK)
        c.ax.add_patch(Rectangle((xx0 + 235, ym - rh), 60, (rows + 1) * rh, fc=tint(C_P, .3), ec=C_P, lw=3,
                                 zorder=3))
        c.text(xx0 + 265, ym - rh - 40, r"$P$", fs=30, color=C_P)
        c.text(xx0 + 75, ym - rh - 45, r"$X_0$", fs=30)
        c.text(xx0 + 150, ym + rows * rh + 85, r"$197 \times d$", fs=26, color=MUTED)
        # the encoder: the same block as for text
        xe = 2040
        arr(c, (xx0 + 310, YC), (xe - 160, YC), color="#6a6a6a", lw=3.6, head=24)
        rbox(c, xe, YC, 310, 300, None, ec="#5a5a5a", fc="#fafafa", lw=4, r=18)
        c.text(xe, YC - 110, W("encoder"), fs=28)
        rbox(c, xe, YC - 30, 240, 62, W("attention"), ec=C_ATT, fc=tint(C_ATT, .18), lw=3, fs=24, r=10)
        rbox(c, xe, YC + 50, 240, 62, W("FFN"), ec=C_MLP, fc=tint(C_MLP, .18), lw=3, fs=24, r=10)
        c.text(xe + 165, YC - 150, r"$\times N$", fs=28, ha="left")
        arr(c, (xe + 155, YC - 40), (2305, YC - 40), color="#6a6a6a", lw=3.6, head=24)
        rbox(c, 2372, YC - 40, 130, 80, W("head"), ec=C_HEAD, fc=tint(C_HEAD, .2), lw=3.6, fs=25, r=10)
        c.text(2372, YC + 30, W("on [CLS]"), fs=24, color=MUTED)
        arr(c, (2437, YC - 40), (2495, YC - 40), color="#6a6a6a", lw=3.6, head=24)
        c.text(2540, YC - 40, r"$\hat{y}$", fs=32)
    return c


def _crop(fn, y0, y1=None):
    """Same drawing, canvas cut to y0..y1 (layout units, same scale): the sentence that used to run across the top is
    gone (it is on the slide), so the empty band goes with it. Every frame gets the same cut: one canvas."""
    def wrapped(*a, **kw):
        c = fn(*a, **kw)
        bot = c.H if y1 is None else y1
        c.ax.set_ylim(bot, y0)
        c.fig.set_size_inches(c.W / 150, (bot - y0) / 150)
        return c
    return wrapped


draw = _crop(draw, 150, 830)


if __name__ == "__main__":
    name = "d2-s7-vit-patches"
    frames = [snap(draw(k), f"{name}-{k}") for k in (1, 2, 3)]
    draw(3).save(name, OUT)
    write_gif(frames, [2800, 2800, 5000], f"{name}.gif")
