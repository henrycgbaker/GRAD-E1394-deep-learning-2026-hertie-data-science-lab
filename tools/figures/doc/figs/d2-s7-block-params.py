"""d2-s7-block-params: where one transformer block's parameters sit, drawn to scale.
Every weight matrix is drawn with area proportional to its number of entries, one d x d square as the unit:
attention W^Q, W^K, W^V, W^O (4 d^2, each d x d) and the MLP's W_1 (d x 4d) and W_2 (4d x d) (8 d^2): the MLP holds
two thirds. The counts on the right are exact, with biases and the two layer norms (gamma and beta, 2d each):
  d = 64, h = 4 (the Block(64, 4) of the PyTorch slide): attention 16,640, MLP 33,088, norms 256, total 49,984
  d = 768 (BERT-base): attention 2,362,368, MLP 4,722,432, norms 3,072, total 7,087,872 per block (x 12 = 85.1M)
The number of heads h changes nothing: the heads split the same W^Q, W^K, W^V.
Colours (S6 grammar): W^Q blue, W^K ochre, W^V teal, W^O plum (attention), MLP sage, layer norm grey."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, C_Q, C_K, C_V, C_ATT, C_MLP, tint, W, T, line)


def counts(d):
    att = 4 * (d * d + d)
    mlp = d * 4 * d + 4 * d + 4 * d * d + d
    ln = 2 * 2 * d
    return att, mlp, ln, att + mlp + ln


def fmt(n):
    return f"${n:,}$".replace(",", "{,}")


def mat(c, x, y, w, h, col, name, shape, below=False):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=tint(col, .35), ec=col, lw=3.4, zorder=3))
    c.text(x + w / 2, y + h / 2 - (24 if shape and not below else 0), name, fs=30, color=INK, z=6)
    if shape and below:                               # beside the box, to its right
        c.text(x + w + 18, y + h / 2, shape, fs=24, color=DARK, z=6, ha="left")
    elif shape:
        c.text(x + w / 2, y + h / 2 + 34, shape, fs=24, color=DARK, z=6)


def draw():
    c = Canvas(2440, 1000)
    U = 125                                           # one d x d square
    c.text(1220, 70, T("one block, drawn to scale: the MLP holds two thirds of the weights"), fs=31)
    x0, y0 = 120, 250
    # attention: four d x d squares, 2 x 2
    c.text(x0, y0 - 45, W("attention") + r"$\ = 4d^2$", fs=28, color=C_ATT, ha="left")
    for k, (col, nm) in enumerate(((C_Q, r"$W^Q$"), (C_K, r"$W^K$"), (C_V, r"$W^V$"), (C_ATT, r"$W^O$"))):
        mat(c, x0 + (k % 2) * (U + 10), y0 + (k // 2) * (U + 10), U, U, col, nm, None)
    # MLP: W_1 (d x 4d) under the attention, W_2 (4d x d) to the right
    y1 = y0 + 2 * U + 90
    mat(c, x0, y1, 4 * U, U, C_MLP, r"$W_1$", r"$d \times 4d$")
    xw2 = x0 + 4 * U + 70
    c.text(xw2, y0 - 45, W("MLP") + r"$\ = 8d^2$", fs=28, color=C_MLP, ha="left")
    mat(c, xw2, y0, U, 4 * U, C_MLP, r"$W_2$", r"$4d \times d$", below=True)
    # norms: 4d numbers, a line (to scale it would be invisible)
    yn = y1 + U + 60
    line(c, (x0, yn), (x0 + 4 * U, yn), color="#8a8a8a", lw=4)
    c.text(x0, yn + 45, W("two layer norms: ") + r"$4d$" + W(" numbers"), fs=25, color=MUTED, ha="left")
    c.text(x0, yn + 95, W("one square") + r"$\ = d \times d$" + W(" weights"), fs=25, color=MUTED, ha="left")
    # the table
    xt, yt = 1130, 300
    cols = [1830, 2290]                               # right edges of the number columns
    c.text(cols[0] - 120, yt - 95, r"$d = 64,\ h = 4$", fs=27, color=DARK)
    c.text(cols[0] - 120, yt - 50, W("PyTorch slide"), fs=24, color=MUTED)
    c.text(cols[1] - 140, yt - 95, r"$d = 768$", fs=27, color=DARK)
    c.text(cols[1] - 140, yt - 50, W("BERT-base"), fs=24, color=MUTED)
    rows = [("attention", C_ATT, 0), ("MLP", C_MLP, 1), ("layer norms", "#8a8a8a", 2), ("one block", INK, 3)]
    for r, (lab, col, idx) in enumerate(rows):
        y = yt + 30 + r * 85 + (25 if idx == 3 else 0)
        if idx == 3:
            line(c, (xt, y - 52), (cols[1] + 10, y - 52), color=INK, lw=2.4)
        c.text(xt, y, W(lab, bf=idx == 3), fs=28, color=col if idx < 3 else INK, ha="left")
        for j, d in enumerate((64, 768)):
            c.text(cols[j], y, fmt(counts(d)[idx]), fs=28, ha="right", color=INK)
    y = yt + 30 + 4 * 85 + 60
    a, m, n_, t = counts(768)
    pc = lambda v: rf"${v:.0%}$".replace("%", r"\%")   # noqa: E731
    c.text(xt, y, W("MLP ") + pc(m / t) + W(", attention ") + pc(a / t) + W(", norms under 0.1") + r"$\%$", fs=26,
           color=DARK, ha="left")
    c.text(xt, y + 62, r"$\approx 12d^2$" + W(" per block; BERT-base, 12 blocks: ") + rf"${12 * t / 1e6:.1f}$" + W("M"),
           fs=26, color=DARK, ha="left")
    c.text(xt, y + 124, W("heads cost nothing extra: they split") + r"$\ W^Q, W^K, W^V$", fs=26, color=MUTED, ha="left")
    return c


if __name__ == "__main__":
    draw().save("d2-s7-block-params", OUT)
    print(counts(64), counts(768))
