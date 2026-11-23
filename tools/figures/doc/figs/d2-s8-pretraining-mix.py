"""S8 B.4 "What goes in, and what comes out": the pretraining data of one fully open model (reused small in F.4).

Source (verified): Groeneveld et al. / OLMo Team 2025, "2 OLMo 2 Furious", arXiv 2501.00656, Table 4 "Composition of
the pretraining data for OLMo 2 (the OLMo 2 1124 Mix)", tokens column:
    DCLM-Baseline (web pages) 3.71T | StarCoder (code) 83.0B | peS2o (academic papers) 58.6B | arXiv (STEM papers)
    20.8B | OpenWebMath (maths web pages) 12.2B | Algebraic Stack (maths proofs code) 11.8B |
    Wikipedia & Wikibooks 3.7B | total 3.90T.
Maths here = OpenWebMath + Algebraic Stack = 24.0B. Percentages are computed from these numbers (of 3,900.1B).

Frames:
  1  one bar for all 3.90T tokens: web text is 95%; the thin rest is zoomed into a second bar (190B) with its parts
  2  + the steps that made it: crawl -> filter -> deduplicate -> mix
The -alt figure: the same mix as 1,000 squares (one square = 3.9B tokens), counts by largest remainder.
Outputs d2-s8-pretraining-mix-1..2.png, .gif, .png/.svg (= frame 2); d2-s8-pretraining-mix-alt.png/.svg."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Polygon
from d2_s7_llm_common import (Canvas, OUT, INK, MUTED, TEAL, PLUM, BLUE, OCHRE, SAGE, TERRA, txt, rbox, arr, render,
                              tint, width)

NAME = "d2-s8-pretraining-mix"
WEB = 3710.0
REST = [("code", 83.0, TEAL), ("academic papers", 58.6, PLUM), ("maths", 24.0, OCHRE), ("arXiv", 20.8, BLUE),
        ("Wikipedia", 3.7, SAGE)]
TOTAL = WEB + sum(v for _, v, _ in REST)              # 3,900.1B
C_WEB = "#9aa6b2"
CW, CH = 2800, 1250
X0, X1 = 140, 2660
Y1, Y2, YP = 300, 640, 1000                           # main bar, zoom bar, pipeline strip
BH = 130


def fmt(v):
    return f"{v / 1000:.2f}T" if v >= 1000 else f"{v:.1f}B"


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "what a base model reads: OLMo 2's pretraining data, by tokens", fs=32, ha="left")
    txt(c, 60, 130, "one of the few labs that publish the whole mix (OLMo 2 report, Table 4)", fs=23, ha="left",
        color=MUTED)
    L = X1 - X0
    # main bar
    xw = X0 + L * WEB / TOTAL
    c.ax.add_patch(Rectangle((X0, Y1), xw - X0, BH, fc=C_WEB, ec="white", lw=2, zorder=3))
    x = xw
    for _, v, col in REST:
        w = L * v / TOTAL
        c.ax.add_patch(Rectangle((x, Y1), w, BH, fc=col, ec="none", zorder=3))
        x += w
    txt(c, (X0 + xw) / 2, Y1 + BH / 2, f"web pages   {fmt(WEB)} tokens   {100 * WEB / TOTAL:.0f}%", fs=30,
        color="white")
    txt(c, X0, Y1 - 36, f"all {fmt(TOTAL)} tokens", fs=24, ha="left", color=INK)
    txt(c, X1, Y1 - 36, f"the rest: {fmt(TOTAL - WEB)}, {100 * (TOTAL - WEB) / TOTAL:.0f}%", fs=24, ha="right",
        color=INK)
    # zoom
    c.ax.add_patch(Polygon([(xw, Y1 + BH), (X1, Y1 + BH), (X1, Y2), (X0, Y2)], closed=True, fc="#f3f3f3",
                           ec="#d0d0d0", lw=1.6, zorder=1))
    rest = TOTAL - WEB
    x = X0
    for k, (lab, v, col) in enumerate(REST):
        w = L * v / rest
        c.ax.add_patch(Rectangle((x, Y2), w, BH, fc=col, ec="white", lw=2, zorder=3))
        if w > 200:
            txt(c, x + w / 2, Y2 + BH / 2 - 24, lab, fs=26, color="white")
            txt(c, x + w / 2, Y2 + BH / 2 + 28, fmt(v), fs=22, color="white")
        else:                                           # small slices: label below with a tick
            xm = x + w / 2
            yl = Y2 + BH + 50
            c.ax.plot([xm, xm, xm - 14], [Y2 + BH + 4, yl, yl], color=col, lw=2.4, zorder=3)
            txt(c, xm - 22, yl, f"{lab} {fmt(v)}", fs=22, color=INK, ha="right")
        x += w
    txt(c, X0, Y1 + BH + 50, f"zoom: the other {fmt(rest)}", fs=24, ha="left", color=MUTED)
    # the pipeline
    if f >= 2:
        steps = [("crawl", "web pages, code,", "papers, books"), ("filter", "quality classifiers,", "language ID"),
                 ("deduplicate", "remove repeated", "documents"), ("mix", "choose the share", "of each source")]
        bw, gap = 470, 140
        x0 = (CW - (4 * bw + 3 * gap)) / 2
        for k, (h, a, b) in enumerate(steps):
            xb = x0 + k * (bw + gap)
            rbox(c, xb, YP - 60, bw, 190, ec="#8a8a8a", fc="white", lw=3, r=18)
            txt(c, xb + bw / 2, YP - 10, h, fs=30, color=INK)
            txt(c, xb + bw / 2, YP + 45, a, fs=22, color=MUTED)
            txt(c, xb + bw / 2, YP + 85, b, fs=22, color=MUTED)
            if k < 3:
                arr(c, (xb + bw + 12, YP + 35), (xb + bw + gap - 12, YP + 35), color="#4a4a4a", lw=4, head=26)
    return c


def draw_alt():
    """1,000 squares, one per 3.9B tokens."""
    parts = [("web pages", WEB, C_WEB)] + REST
    raw = np.array([v for _, v, _ in parts]) / TOTAL * 1000
    n = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - n))[: 1000 - n.sum()]:
        n[i] += 1
    c = Canvas(2800, 1100)
    c.fig.canvas.draw()
    txt(c, 60, 70, "OLMo 2's pretraining tokens: one square = 3.9 billion tokens", fs=32, ha="left")
    S, cols = 40, 50
    gx, gy = 120, 170
    cells = [col for (_, _, col), k in zip(parts, n) for _ in range(k)]
    for i, col in enumerate(cells):
        r, q = divmod(i, cols)
        c.ax.add_patch(Rectangle((gx + q * S, gy + r * S), S, S, fc=col, ec="white", lw=1.6, zorder=3))
    lx = gx + cols * S + 70
    for k, ((lab, v, col), cnt) in enumerate(zip(parts, n)):
        y = gy + 50 + k * 135
        c.ax.add_patch(Rectangle((lx, y - 22), 44, 44, fc=col, ec="none", zorder=3))
        txt(c, lx + 70, y - 20, lab, fs=26, ha="left")
        txt(c, lx + 70, y + 30, f"{fmt(v)}: {cnt} square" + ("s" if cnt != 1 else ""), fs=22, ha="left",
            color=MUTED)
    txt(c, gx, gy + 20 * S + 70, "source: OLMo 2 report (arXiv 2501.00656), Table 4", fs=22, ha="left", color=MUTED)
    return c, n


if __name__ == "__main__":
    render(NAME, draw, [1, 2], [3500, 4500])
    c, n = draw_alt()
    c.save(NAME + "-alt", OUT)
    print("total", TOTAL, "| squares", n.tolist(), "| % web", round(100 * WEB / TOTAL, 1))
