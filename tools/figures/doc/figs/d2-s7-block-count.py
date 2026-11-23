"""d2-s7-block-count: the answer to "count the parameters of Block(d=64, h=4)" (slide "The transformer block, in
PyTorch"), as one bar drawn to scale. Counts, by formula and checked against PyTorch (nn.MultiheadAttention,
nn.LayerNorm, nn.Linear) when torch is importable:
  attention  4 d^2 + 4 d         = 16,640   (W^Q, W^K, W^V, W^O and their biases)
  two norms  2 x 2 d             =    256   (gamma and beta each)
  MLP        d*4d + 4d + 4d*d + d = 33,088
  total                           = 49,984  (the MLP two thirds, attention one third, norms 0.5%)
The number of heads changes nothing: h = 1, 4 and 8 give the same counts (the -alt figure draws the three bars).
(d2-s7-block-params draws the weight matrices as areas for d = 64 and BERT-base; this one is the slide's answer, the
counts for d = 64 only.)  Colours (S6 grammar): attention plum, MLP sage, layer norm grey."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, C_ATT, C_MLP, tint, W, T

D = 64


def counts(d):
    att = 4 * d * d + 4 * d
    ln = 2 * 2 * d
    mlp = d * 4 * d + 4 * d + 4 * d * d + d
    return att, ln, mlp


def torch_counts(d, h):
    try:
        import torch.nn as nn
    except ImportError:
        return None
    att = sum(p.numel() for p in nn.MultiheadAttention(d, h, batch_first=True).parameters())
    ln = sum(p.numel() for m in (nn.LayerNorm(d), nn.LayerNorm(d)) for p in m.parameters())
    mlp = sum(p.numel() for p in nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)).parameters())
    return att, ln, mlp


ATT, LN, MLP = counts(D)
TOTAL = ATT + LN + MLP
assert (ATT, LN, MLP, TOTAL) == (16_640, 256, 33_088, 49_984)
for h in (1, 4, 8):
    tc = torch_counts(D, h)
    assert tc is None or tc == (ATT, LN, MLP), (h, tc)


def f(nm):
    return f"${nm:,}$".replace(",", "{,}")


X0, L = 210, 2080          # bar left edge and length (= 49,984 parameters)
CW = 2400


def bar(c, y, h, labels=True):
    s = L / TOTAL
    xs = [X0, X0 + ATT * s, X0 + (ATT + LN) * s, X0 + TOTAL * s]
    for (a, b), fc, ec in zip(zip(xs, xs[1:]), (tint(C_ATT, .4), "#8a8a8a", tint(C_MLP, .45)),
                              (C_ATT, "#6a6a6a", C_MLP)):
        c.ax.add_patch(Rectangle((a, y), b - a, h, fc=fc, ec="none", zorder=3))
    c.ax.add_patch(Rectangle((X0, y), L, h, fc="none", ec="#6a6a6a", lw=2.4, zorder=4))
    if not labels:
        return xs
    c.text((xs[0] + xs[1]) / 2, y + h / 2 - 26, W("attention"), fs=30, color=INK, z=8)
    c.text((xs[0] + xs[1]) / 2, y + h / 2 + 26, f(ATT), fs=30, color=INK, z=8)
    c.text((xs[2] + xs[3]) / 2, y + h / 2 - 26, W("MLP"), fs=30, color=INK, z=8)
    c.text((xs[2] + xs[3]) / 2, y + h / 2 + 26, f(MLP), fs=30, color=INK, z=8)
    return xs


def draw():
    c = Canvas(CW, 700)
    c.text(CW / 2, 60, W("Block") + r"$(d = 64,\ h = 4)$" + T(": 49,984 parameters, to scale"), fs=32)
    y, h = 240, 170
    xs = bar(c, y, h)
    # the norms: a sliver, labelled with a leader from above
    xn = (xs[1] + xs[2]) / 2
    c.ax.plot([xn, xn], [y - 8, y - 52], color="#6a6a6a", lw=2.4, zorder=5)
    c.text(xn, y - 82, W("two layer norms ") + f(LN), fs=27, color=DARK)
    # formulas under the parts
    yf = y + h + 50
    c.text((xs[0] + xs[1]) / 2, yf, r"$4d^2 + 4d$", fs=28, color=MUTED)
    c.text(xn, yf + 52, r"$2 \times 2d$", fs=26, color=MUTED)
    c.text((xs[2] + xs[3]) / 2, yf, r"$d \cdot 4d + 4d + 4d \cdot d + d$", fs=28, color=MUTED)
    # thirds
    yb = yf + 120
    c.ax.plot([X0, X0, X0 + L, X0 + L], [yb - 22, yb, yb, yb - 22], color="#9a9a9a", lw=2.2)
    for frac in (1 / 3, 2 / 3):
        c.ax.plot([X0 + L * frac] * 2, [yb - 22, yb], color="#9a9a9a", lw=2.2)
    c.text(X0 + L / 2, yb + 52, T("MLP two thirds, attention one third; the heads $h$ add nothing"), fs=28,
           color=DARK)
    return c


def alt():
    c = Canvas(CW, 820)
    c.text(CW / 2, 60, T("any number of heads, the same count: the heads only slice attention"), fs=31)
    for k, hh in enumerate((1, 4, 8)):
        y = 170 + k * 200
        xs = bar(c, y, 120, labels=False)
        for j in range(1, hh):                    # the heads only cut attention's width into slices
            xj = xs[0] + (xs[1] - xs[0]) * j / hh
            c.ax.plot([xj, xj], [y + 6, y + 114], color="white", lw=3, zorder=5)
        c.text(X0 - 20, y + 60, rf"$h = {hh}$", fs=30, ha="right")
        c.text(X0 + L / 2, y + 60, f(TOTAL), fs=30, z=8)
    c.text(X0 + 20, 170 + 3 * 200 + 20, W("attention ") + f(ATT) + W("  +  layer norms ") + f(LN) + W("  +  MLP ") +
           f(MLP), fs=27, ha="left", color=MUTED)
    return c


if __name__ == "__main__":
    import matplotlib.pyplot as plt  # noqa: F401
    draw().save("d2-s7-block-count", OUT)
    alt().save("d2-s7-block-count-alt", OUT)
    print("block-count", ATT, LN, MLP, TOTAL, "torch checked:", torch_counts(D, 4) is not None)
