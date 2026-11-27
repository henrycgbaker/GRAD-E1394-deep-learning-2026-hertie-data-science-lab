"""S5: the autoencoder is the encoder-decoder with source = target.

Two identical pictures side by side (same funnel language as d2-s5-context-bottleneck): input -> encoder -> a small
code -> decoder -> output, scored against a target. seq2seq: the target is the translation y (cross-entropy per word).
Autoencoder: the target is the input x itself (reconstruction; ||x - x_hat||^2 for numeric series). The only
difference is what the decoder is asked to produce.
Third panel: what the code z is for once trained: codes of many sequences cluster; a sequence the model reconstructs
badly is unusual (anomaly). TOY data: 2-D codes drawn from three Gaussian blobs plus one outlier (seeded numpy).

The cell shades of c are those of d2-s5-seq2seq-run (same seed); z comes from the same recipe with its own weights.
Frames d2-s5-autoencoder-special-case-1..3.png, d2-s5-autoencoder-special-case.gif, d2-s5-autoencoder-special-case.png."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, FancyArrowPatch
from PIL import Image
from d2_common import Canvas, OUT, TERRA, MUTED, INK
from plot_style import arrow_axes

NAME = "d2-s5-autoencoder-special-case"
SRC = ["the", "court", "overturned", "the", "ban"]
TGT = ["das", "Gericht", "hob", "das", "Verbot", "auf"]


def encoder(seed):
    rng = np.random.default_rng(seed)
    E = {w: rng.normal(0, 1.0, 3) for w in dict.fromkeys(SRC)}
    Wx, Wh, b = rng.normal(0, 0.6, (3, 4)), rng.normal(0, 0.45, (4, 4)), rng.normal(0, 0.1, 4)
    h = np.zeros(4)
    for w in SRC:
        h = np.tanh(E[w] @ Wx + h @ Wh + b)
    return h


C = encoder(32)          # = c of d2-s5-seq2seq-run
Z = encoder(7)           # the autoencoder's own encoder: same recipe, other weights

CW, CH = 3060, 1130
PX = [560, 1610]         # panel centres
P3 = (2230, 3010)        # third panel x-range
Y_TI, Y_IN, Y_F0, Y_F1, Y_CODE, Y_G0, Y_G1, Y_OUT, Y_TGT, Y_LOSS = 70, 165, 205, 400, 445, 490, 685, 735, 840, 945
S = 70
FW = 800                 # funnel wide end
BAND = "#eef2f6"


def shade(v):
    g = 0.94 - 0.62 * (v + 1) / 2
    return (g, g, g)


def arr(c, p, q, color, lw=4.0, head=24, z=2):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter"))


def words(c, xm, y, ws, fs=22, color=INK, bold=False):
    cw, gap = 21.5 * fs / 22, 40
    widths = [cw * len(w) for w in ws]
    x = xm - (sum(widths) + gap * (len(ws) - 1)) / 2
    f = "mathbf" if bold else "mathrm"
    for w, wd in zip(ws, widths):
        c.text(x + wd / 2, y, rf"$\{f}{{{w}}}$", fs=fs, color=color)
        x += wd + gap


def funnel(c, xm, ya, yb, wa, wb, label, muted):
    ec = "#dedede" if muted else "#cfcfcf"
    c.ax.add_patch(Polygon([(xm - wa / 2, ya), (xm + wa / 2, ya), (xm + wb / 2, yb), (xm - wb / 2, yb)],
                           closed=True, fc="#f4f4f4" if muted else "#f0f0f0", ec=ec, lw=2, zorder=1))
    c.text(xm, (ya + yb) / 2 - 24, label, fs=21, color="#b0b0b0" if muted else MUTED)
    arr(c, (xm - 100, (ya + yb) / 2 + 26), (xm + 100, (ya + yb) / 2 + 26),
        "#e6c7b9" if muted else TERRA, lw=3.6, head=20)


def panel(c, xm, kind, muted=False, band=False):
    ink = "#a0a0a0" if muted else INK
    seq = kind == "seq2seq"
    title = r"$\mathbf{seq2seq}\ \ \mathrm{(translate)}$" if seq else r"$\mathbf{autoencoder}\ \ \mathrm{(reconstruct)}$"
    c.text(xm, Y_TI, title, fs=27, color=INK)
    c.text(xm - FW / 2 - 30, Y_IN, r"$x$", fs=26, color=ink, ha="right")
    words(c, xm, Y_IN, SRC, color=ink)
    funnel(c, xm, Y_F0, Y_F1, FW, 4 * S, r"$\mathrm{encoder\ RNN}$", muted)
    vals = C if seq else Z
    for j, v in enumerate(vals):
        fc = shade(v)
        if muted:
            fc = tuple(1 - 0.45 * (1 - np.array(fc)))
        c.ax.add_patch(Rectangle((xm - 2 * S + j * S, Y_CODE - S / 2), S, S, fc=fc, ec="#9a9a9a", lw=1.8, zorder=3))
    c.ax.add_patch(Rectangle((xm - 2 * S - 3, Y_CODE - S / 2 - 3), 4 * S + 6, S + 6, fc="none",
                             ec="#a0a0a0" if muted else INK, lw=4.0, zorder=5))
    c.text(xm - 2 * S - 24, Y_CODE, r"$c$" if seq else r"$z$", fs=28, color=ink, ha="right")
    c.text(xm + 2 * S + 24, Y_CODE, r"$\mathrm{context}$" if seq else r"$\mathrm{code}$", fs=21,
           color="#b0b0b0" if muted else MUTED, ha="left")
    funnel(c, xm, Y_G0, Y_G1, 4 * S, FW, r"$\mathrm{decoder\ RNN}$", muted)
    if band:
        c.ax.add_patch(FancyBboxPatch((xm - FW / 2 - 78, Y_OUT - 48), FW + 205, Y_LOSS - Y_OUT + 96,
                                      boxstyle="round,pad=0,rounding_size=20", fc=BAND, ec="none", zorder=0))
    out = TGT if seq else SRC
    c.text(xm - FW / 2 - 30, Y_OUT, r"$\hat{y}$" if seq else r"$\hat{x}$", fs=26, ha="right")
    words(c, xm, Y_OUT, out)
    c.text(xm - FW / 2 - 30, Y_TGT, r"$y$" if seq else r"$x$", fs=26, ha="right")
    words(c, xm, Y_TGT, out, bold=True)
    c.text(xm + FW / 2 + 16, Y_TGT, r"$\mathrm{target}$", fs=20, color=MUTED, ha="left")
    c.text(xm + FW / 2 + 16, Y_OUT, r"$\mathrm{output}$", fs=20, color=MUTED, ha="left")
    loss = (r"$\mathrm{loss}\ \ \mathcal{L}(\hat{y},\,y)\mathrm{:\ match\ the\ translation}$" if seq else
            r"$\mathrm{loss}\ \ \mathcal{L}(\hat{x},\,x)\mathrm{:\ match\ the\ input\ itself}$")
    c.text(xm, Y_LOSS, loss, fs=22)


def uses(c):
    """Third panel: once trained, z is a learned summary of a sequence (toy 2-D codes)."""
    x0, x1 = P3
    xm = (x0 + x1) / 2
    c.text(xm, Y_TI, r"$\mathbf{what}\ z\ \mathbf{is\ for}$", fs=27)
    y0, y1 = 150, 610
    ax = c.fig.add_axes([(x0 + 40) / CW, 1 - y1 / CH, (x1 - x0 - 60) / CW, (y1 - y0) / CH])
    rng = np.random.default_rng(11)
    centres = np.array([[1.2, 3.6], [3.6, 3.9], [2.5, 1.3]])
    pts = np.concatenate([m + rng.normal(0, 0.33, (14, 2)) for m in centres])
    out = np.array([4.5, 1.0])
    arrow_axes(ax, (0, 5.2), (0, 5.2), xlabel=r"$z_1$", ylabel=r"$z_2$", fs_label=22)
    ax.scatter(pts[:, 0], pts[:, 1], s=60, color="#8a8a8a", edgecolor="white", linewidth=0.8, zorder=3)
    ax.scatter(*out, s=150, color=INK, marker="X", zorder=4)
    ax.annotate(r"$\mathrm{large}\ \Vert x-\hat{x}\Vert$", out, xytext=(3.0, 0.55), fontsize=19,
                ha="center", va="center", arrowprops=dict(arrowstyle="-", color="#555555", lw=1.6, shrinkB=8))
    c.text(xm, Y_OUT + 25, r"$\mathrm{codes\ cluster:\ group\ similar\ sequences}$", fs=21)
    c.text(xm, Y_TGT + 15, r"$\mathrm{bad\ reconstruction:\ flag\ an\ anomaly}$", fs=21)
    c.text(xm, Y_LOSS, r"$\mathit{toy\ codes,\ 2\ of\ 4\ dimensions}$", fs=18, color=MUTED)


def draw(k):
    c = Canvas(CW, CH)
    panel(c, PX[0], "seq2seq", muted=k == 2, band=k >= 2)
    if k >= 2:
        panel(c, PX[1], "autoencoder", muted=k == 2, band=True)
        c.text((PX[0] + PX[1]) / 2, CH - 70,
               r"$\mathrm{same\ machine;\ the\ only\ difference\ is\ what\ the\ decoder\ must\ produce}$", fs=24)
    if k >= 3:
        uses(c)
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    frames = []
    for k in range(1, 4):
        c = draw(k)
        c.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(png(c))
    draw(3).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2600, 3200, 5000], loop=0,
              optimize=True)
    print("c", np.round(C, 2), "z", np.round(Z, 2))
