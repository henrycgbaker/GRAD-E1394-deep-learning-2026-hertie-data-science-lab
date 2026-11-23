"""S9 LLMs in use: how sure is that macro-F1? The bootstrap.

The computation is exactly the handout's code (10_llms-in-use.qmd, "Validate, validate, validate"):
    rng = np.random.default_rng(0)
    y_true = env x 10 + other x 90;  y_pred = env x 6 + other x 4 + env x 2 + other x 88
    2,000 times: b = rng.integers(0, 100, 100); macro-F1 of (y_true[b], y_pred[b])
    np.percentile(scores, [2.5, 97.5]) -> [0.65, 0.93]   (point estimate 0.82)
For the picture, item k of that code is drawn in the cell of the eval-design figure's grid that holds a
sentence with the same role (TP, FN, FP or TN), so the grid is the one students saw in C1-C3 (cell = the
model's label, black outline = disagrees with coder A). The resample shown is the code's first draw.

Frames: 1 the 100 items and macro-F1 0.82  2 one resample with replacement: how often each item was drawn
(0 = dashed empty cell, 2+ = the count), and its macro-F1, placed on the axis  3 2,000 resamples as a
histogram  4 the 2.5th and 97.5th percentiles: the 95% interval [0.65, 0.93].
Outputs: d2-s9-bootstrap-1.png ... -4.png, .gif, and the static .png/.svg (= last frame)."""
import importlib.util
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from sklearn.metrics import f1_score
from d2_s7_llm_common import Canvas, INK, MUTED, SAGE, GHOST, BF, DARK, txt, arr, progress, render, tint

_spec = importlib.util.spec_from_file_location("evd", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                   "d2-s7-llm-eval-design.py"))
evd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evd)

NAME = "d2-s9-bootstrap"

# ---- the handout's code, verbatim in substance
rng = np.random.default_rng(0)
y_true = np.array(["env"] * 10 + ["other"] * 90)
y_pred = np.array(["env"] * 6 + ["other"] * 4 + ["env"] * 2 + ["other"] * 88)
scores, draws = [], []
for _ in range(2000):
    b = rng.integers(0, len(y_true), len(y_true))
    draws.append(b)
    scores.append(f1_score(y_true[b], y_pred[b], average="macro"))
scores = np.array(scores)
POINT = f1_score(y_true, y_pred, average="macro")
LO, HI = np.percentile(scores, [2.5, 97.5])
assert (round(POINT, 2), round(LO, 2), round(HI, 2)) == (0.82, 0.65, 0.93)
COUNT = np.bincount(draws[0], minlength=100)     # the first resample: times each item was drawn
S0 = scores[0]

# ---- map code item k -> eval-design sentence with the same role, hence its grid cell
A, M = evd.A, evd.M
role_ed = {r: [k for k in range(100) if (A[k], M[k]) == r] for r in [(1, 1), (1, 0), (0, 1), (0, 0)]}
role_code = {r: [k for k in range(100) if ((y_true[k] == "env") * 1, (y_pred[k] == "env") * 1) == r]
             for r in role_ed}
CELL = np.zeros(100, int)
for r in role_ed:
    assert len(role_ed[r]) == len(role_code[r])
    for kc, ke in zip(role_code[r], role_ed[r]):
        CELL[kc] = evd.pos[ke]
LAB = (y_pred == "env")                          # cell colour = the model's label
DIS = y_true != y_pred                           # outlined = disagrees with coder A

CW, CH = 2800, 1420
S = 54
GX = [70, 700]                                   # the two grids
GY = 330
HX0, HX1, HY = 1400, 2720, 1060                  # histogram: x range for macro-F1 0.40..1.00, baseline
FMIN, FMAX = 0.40, 1.00
BINW = 0.02
HSC = 560 / 330                                  # px per count (tallest bin < 330)


def FX(v):
    return HX0 + (HX1 - HX0) * (v - FMIN) / (FMAX - FMIN)


def grid(c, x0, count=None):
    for k in range(100):
        i, j = divmod(CELL[k], 10)
        x, y = x0 + j * S, GY + i * S
        fc = SAGE if LAB[k] else "#e6e6e6"
        n = 1 if count is None else count[k]
        if n == 0:
            c.ax.add_patch(Rectangle((x + 3, y + 3), S - 6, S - 6, fc="white", ec="#c4c4c4", lw=1.6,
                                     ls=(0, (3, 2)), zorder=3))
            continue
        c.ax.add_patch(Rectangle((x, y), S, S, fc=fc, ec="white", lw=2.2, zorder=3))
        if DIS[k]:
            c.ax.add_patch(Rectangle((x + 3, y + 3), S - 6, S - 6, fc="none", ec=INK, lw=4.0, zorder=5))
        if n >= 2:
            txt(c, x + S / 2, y + S / 2 + 1, f"{n}", fs=22, color=INK, fam=BF, z=6)


def axis(c):
    c.ax.plot([HX0, HX1], [HY, HY], color="#555555", lw=2.6, zorder=3)
    for v in np.arange(0.4, 1.001, 0.1):
        c.ax.plot([FX(v)] * 2, [HY, HY + 14], color="#555555", lw=2.2, zorder=3)
        txt(c, FX(v), HY + 46, f"{v:.1f}", fs=22, color=MUTED)
    txt(c, (HX0 + HX1) / 2, HY + 105, r"macro-F$_1$ of a resample", fs=24, color=MUTED)


def hist(c, shade=False):
    edges = np.arange(FMIN, FMAX + 1e-9, BINW)
    h, _ = np.histogram(scores, bins=edges)
    assert h.max() * HSC < 600
    for n, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if h[n]:
            inside = LO <= (a + b) / 2 <= HI
            c.ax.add_patch(Rectangle((FX(a) + 1, HY - h[n] * HSC), FX(b) - FX(a) - 2, h[n] * HSC,
                                     fc="#8a8a8a" if shade and inside else "#c8c8c8", ec="none", zorder=2))
    return h


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 50, 70, "how sure is that number? resample the items", fs=34, ha="left")
    txt(c, 50, 128, "the same 100 held-out sentences, drawn again with replacement", fs=24, ha="left", color=MUTED)
    txt(c, GX[0] + 5 * S, GY - 90, "the 100 items", fs=28)
    txt(c, GX[0] + 5 * S, GY - 44, r"macro-F$_1$ = " + f"{POINT:.2f}", fs=26, color=INK)
    grid(c, GX[0])
    axis(c)
    # the point estimate on the axis, from frame 1
    c.ax.plot([FX(POINT)] * 2, [HY - 640, HY], color=INK, lw=3.2, zorder=6)
    txt(c, FX(POINT), HY - 670, f"{POINT:.2f}  all 100", fs=24, color=INK, ha="center")
    if f >= 2:
        txt(c, GX[1] + 5 * S, GY - 90, "one resample", fs=28)
        txt(c, GX[1] + 5 * S, GY - 44, r"macro-F$_1$ = " + f"{S0:.2f}", fs=26, color=INK)
        grid(c, GX[1], COUNT)
        # legend
        y = GY + 10 * S + 55
        x = GX[1]
        c.ax.add_patch(Rectangle((x + 3, y - 15), 30, 30, fc="white", ec="#c4c4c4", lw=1.6, ls=(0, (3, 2)),
                                 zorder=3))
        txt(c, x + 46, y, f"not drawn ({(COUNT == 0).sum()})", fs=22, ha="left", color=MUTED)
        c.ax.add_patch(Rectangle((x, y + 45), 36, 36, fc="#e6e6e6", ec="none", zorder=3))
        txt(c, x + 18, y + 64, "2", fs=20, fam=BF)
        txt(c, x + 46, y + 63, f"drawn twice or more ({(COUNT >= 2).sum()})", fs=22, ha="left", color=MUTED)
        if f == 2:
            c.ax.plot([FX(S0)] * 2, [HY - 60, HY], color=DARK, lw=6, zorder=6)
            txt(c, FX(S0), HY - 90, f"{S0:.2f}", fs=24, color=DARK)
    if f >= 3:
        hist(c, shade=f >= 4)
        txt(c, HX0, GY - 90, "2,000 resamples", fs=28, ha="left")
    if f >= 4:
        for v in (LO, HI):
            c.ax.plot([FX(v)] * 2, [HY - 560, HY], color=INK, lw=2.6, ls=(0, (6, 4)), zorder=6)
        ya = HY - 520
        arr(c, (FX(LO) + 4, ya), (FX(HI) - 4, ya), color=INK, lw=2.6, head=20)
        arr(c, (FX(HI) - 4, ya), (FX(LO) + 4, ya), color=INK, lw=2.6, head=20)
        txt(c, (FX(LO) + FX(POINT)) / 2, ya - 34, "95% interval", fs=24, bbox=dict(fc="white", ec="none", pad=2))
        txt(c, FX(LO) - 12, HY - 470, f"{LO:.2f}", fs=26, ha="right", fam=BF)
        txt(c, FX(HI) + 12, HY - 470, f"{HI:.2f}", fs=26, ha="left", fam=BF)
        txt(c, GX[0], 1170, "report " + f"{POINT:.2f}" + f"  [{LO:.2f}, {HI:.2f}]" + ", not 0.82 alone",
            fs=28, ha="left", fam=BF)
    progress(c, f - 1, ["100 items", "one resample", "2,000 resamples", "95% interval"], CW, CH, w=480, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4], 2600, hold=5000)
    print("point", round(POINT, 3), "interval", LO.round(3), HI.round(3), "first resample", round(S0, 3),
          "not drawn", (COUNT == 0).sum(), "2+", (COUNT >= 2).sum(), "max count", COUNT.max())
