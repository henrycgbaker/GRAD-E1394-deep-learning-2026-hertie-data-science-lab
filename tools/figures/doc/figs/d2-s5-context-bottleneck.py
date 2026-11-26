"""S5: what the context c is and why it is a bottleneck.

Left: a 5-token sentence and a 50-token sentence (schematic) are each read by the same encoder RNN and squeezed into
the same 1 x 4 context c before the decoder sees anything; the decoder only ever sees c. The two c's are computed:
the 5-token one is the c of d2-s5-seq2seq-run (same seed and weights); the 50-token one runs the same RNN over
50 random token vectors.
Right: translation quality against source sentence length, falling for the plain encoder-decoder and staying flat
with attention. SCHEMATIC curves in the shape reported by Cho et al. 2014 / Bahdanau et al. 2015 (Fig. 2), not data.

Frames d2-s5-context-bottleneck-1..4.png, d2-s5-context-bottleneck.gif, d2-s5-context-bottleneck.png (= frame 4)."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, FancyArrowPatch
from PIL import Image
from d2_common import Canvas, OUT, TERRA, PLUM, MUTED, INK
from plot_style import arrow_axes, LW

NAME = "d2-s5-context-bottleneck"

# ---- the same small encoder RNN as d2-s5-seq2seq-run
rng = np.random.default_rng(32)
DX, DH = 3, 4
SRC = ["the", "court", "overturned", "the", "ban"]
E_src = {w: rng.normal(0, 1.0, DX) for w in dict.fromkeys(SRC)}
W_xh, W_hh, b_h = rng.normal(0, 0.6, (DX, DH)), rng.normal(0, 0.45, (DH, DH)), rng.normal(0, 0.1, DH)


def encode(vectors):
    h = np.zeros(DH)
    for x in vectors:
        h = np.tanh(x @ W_xh + h @ W_hh + b_h)
    return h


C5 = encode([E_src[w] for w in SRC])
C50 = encode(np.random.default_rng(50).normal(0, 1.0, (50, DX)))

# ---- layout
CW, CH = 3060, 1060
YT, YF0, YF1, YC, YD, YCAP = 215, 262, 560, 610, 790, 960
SCC = 100
X5, X50 = 480, 1480                # column centres
DEC_W, DEC_H = 300, 84


def shade(v):
    g = 0.94 - 0.62 * (v + 1) / 2
    return (g, g, g)


def cvec(c, xc, y, vals):
    x0 = xc - 2 * SCC
    for j, v in enumerate(vals):
        fc = shade(v)
        c.ax.add_patch(Rectangle((x0 + j * SCC, y - SCC / 2), SCC, SCC, fc=fc, ec="#8a8a8a", lw=1.8, zorder=3))
        c.text(x0 + j * SCC + SCC / 2, y, rf"${v:.2f}$", fs=17, color="white" if fc[0] < 0.6 else INK, z=6)
    c.ax.add_patch(Rectangle((x0 - 3, y - SCC / 2 - 3), 4 * SCC + 6, SCC + 6, fc="none", ec=INK, lw=4.0, zorder=5))
    c.text(x0 - 22, y, r"$c$", fs=28, ha="right")


def arr(c, p, q, color, lw=4.0, head=24, z=2):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter"))


def column(c, xc, tokens_left, tokens_right, label, vals, words=None, n=0):
    # tokens
    c.text((tokens_left + tokens_right) / 2, YT - 72, label, fs=24, color=INK)
    if words:
        cw, gap = 21.5, 44                       # approx. glyph width at fs 22, gap between words
        widths = [cw * len(w) for w in words]
        x = (tokens_left + tokens_right) / 2 - (sum(widths) + gap * (len(words) - 1)) / 2
        for w, wd in zip(words, widths):
            c.text(x + wd / 2, YT, rf"$\mathrm{{{w}}}$", fs=22)
            x += wd + gap
    else:
        step = (tokens_right - tokens_left) / n
        for k in range(n):
            c.ax.add_patch(Rectangle((tokens_left + k * step + 2, YT - 15), step - 4, 30, fc="#cfcfcf",
                                     ec="none", zorder=3))
    # funnel = the encoder squeezing everything into four numbers
    c.ax.add_patch(Polygon([(tokens_left, YF0), (tokens_right, YF0), (xc + 2 * SCC, YF1), (xc - 2 * SCC, YF1)],
                           closed=True, fc="#f0f0f0", ec="#cfcfcf", lw=2, zorder=1))
    arr(c, ((tokens_left + tokens_right) / 2 - 120, (YF0 + YF1) / 2 + 30),
        ((tokens_left + tokens_right) / 2 + 120, (YF0 + YF1) / 2 + 30), TERRA, lw=4.0)
    c.text((tokens_left + tokens_right) / 2, (YF0 + YF1) / 2 - 30, r"$\mathrm{encoder\ RNN}$", fs=22, color=MUTED)
    cvec(c, xc, YC, vals)
    c.text(xc + 2 * SCC + 20, YC, r"$1\times d_h$", fs=20, color=MUTED, ha="left")
    # decoder
    arr(c, (xc, YC + SCC / 2 + 6), (xc, YD - DEC_H / 2 - 4), INK, lw=4.0)
    c.ax.add_patch(FancyBboxPatch((xc - DEC_W / 2, YD - DEC_H / 2), DEC_W, DEC_H,
                                  boxstyle="round,pad=0,rounding_size=18", fc="white", ec=INK, lw=4, zorder=3))
    c.text(xc, YD, r"$\mathrm{decoder}$", fs=24, z=6)
    c.text(xc, YD + DEC_H / 2 + 40, r"$\mathrm{sees\ only}\ c$", fs=21, color=MUTED)


def plot(c, attention):
    # panel area in canvas units -> figure fraction
    x0, x1, y0, y1 = 2240, 2990, 170, 790
    ax = c.fig.add_axes([x0 / CW, 1 - y1 / CH, (x1 - x0) / CW, (y1 - y0) / CH])
    L = np.linspace(5, 62, 200)
    plain = 0.70 - 0.48 / (1 + np.exp(-(L - 33) / 7))
    att = 0.84 - 0.07 / (1 + np.exp(-(L - 52) / 4))
    arrow_axes(ax, (0, 65), (0, 1), xticks=(10, 20, 30, 40, 50, 60), yticks=(),
               xlabel=r"$\mathrm{source\ sentence\ length\ (words)}$", ylabel=r"$\mathrm{translation\ quality}$",
               fs_tick=17, fs_label=21)
    ax.plot(L, plain, color="#3a3a3a", lw=LW + 0.6, solid_capstyle="round")
    ax.text(46, 0.40, r"$\mathrm{one\ fixed}\ c$", fontsize=20, color="#3a3a3a", ha="left")
    if attention:
        ax.plot(L, att, color=PLUM, lw=LW + 0.6, solid_capstyle="round")
        ax.text(8, 0.92, r"$\mathrm{with\ attention}$", fontsize=20, color=PLUM, ha="left")
    c.text((x0 + x1) / 2, y1 + 140, r"$\mathit{schematic,\ after\ Bahdanau\ et\ al.\ 2015}$", fs=18, color=MUTED)


def draw(k):
    c = Canvas(CW, CH)
    column(c, X5, X5 - 400, X5 + 400, r"$5\ \mathrm{tokens}$", C5, words=SRC)
    if k >= 2:
        column(c, X50, X50 - 540, X50 + 540, r"$50\ \mathrm{tokens}$", C50, n=50)
        c.text((X5 + X50) / 2, YCAP, r"$\mathrm{the\ same\ }d_h\mathrm{\ numbers,\ whatever\ the\ length{:}\ all\ the\ decoder\ ever\ gets\ of\ the\ source}$",
               fs=24, color=INK)
    if k >= 3:
        plot(c, attention=k >= 4)
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    frames = []
    for k in range(1, 5):
        c = draw(k)
        c.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(png(c))
    draw(4).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2400, 2800, 2800, 5000], loop=0,
              optimize=True)
    print("c5", np.round(C5, 2), "c50", np.round(C50, 2))
