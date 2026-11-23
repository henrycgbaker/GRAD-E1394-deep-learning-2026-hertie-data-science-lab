"""S7 LLMs: evaluate an LLM classifier like any classifier.

The session's worked example: 100 held-out sentences hand-coded by coder A, 10 "environment", 90 "other".
The LLM flags 8 as environment, 6 of them correctly: confusion matrix [[6, 4], [2, 88]] (rows = human,
columns = model). A second human coder B, coding the same 100 blind, agrees on 8 of A's 10 environment
sentences and adds 1: [[8, 2], [1, 89]]. All metrics and both Cohen's kappas are computed with sklearn.
Item positions in the 10 x 10 grids are a fixed random draw (seed 3); the same cell is the same sentence in
every grid.

Frames: 1 held-out set, coder A  2 the model's labels  3 confusion matrix and metrics  4 coder B
5 the comparison: model-human kappa against the human-human ceiling.
Focus stills of frame 3 (same canvas, not in the GIF): 6 precision (the model's env. column, 6 of 8)
7 recall (coder A's env. row, 6 of 10)  8 accuracy against F1 (env.) and macro-F1.
Tight stills for slides: frames 1-3 and 6-8 draw only in the top-left of the shared canvas, so they are also
written cropped to one common, tighter canvas (TIGHT: the union of their content, progress bar dropped) as
d2-s7-llm-eval-design-tight-1.png ... -3.png and -tight-6.png ... -8.png; the original frames are unchanged.
Outputs: d2-s7-llm-eval-design-1.png ... -8.png, .gif (1-5), and the static .png/.svg (= frame 5)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score,
                             cohen_kappa_score)
from d2_s7_llm_common import Canvas, OUT, SAGE, INK, MUTED, GHOST, txt, progress, render, tint

NAME = "d2-s7-llm-eval-design"
ENV, OTH = 1, 0
rng = np.random.default_rng(3)
pos = rng.permutation(100)                      # pos[k] = grid cell of sentence k
A = np.array([ENV] * 10 + [OTH] * 90)           # coder A (the test labels)
M = A.copy()                                    # the model
M[[1, 4, 6, 9]] = OTH                           # misses 4 of the 10 environment sentences
M[[23, 71]] = ENV                               # 2 false alarms
Bc = A.copy()                                   # coder B
Bc[[4, 9]] = OTH
Bc[[55]] = ENV

CM = confusion_matrix(A, M, labels=[ENV, OTH])
assert CM.tolist() == [[6, 4], [2, 88]]
MET = dict(acc=accuracy_score(A, M), p=precision_score(A, M), r=recall_score(A, M), f1=f1_score(A, M),
           mf1=f1_score(A, M, average="macro"), k=cohen_kappa_score(A, M))
K_H = cohen_kappa_score(A, Bc)
CMB = confusion_matrix(A, Bc, labels=[ENV, OTH])
assert abs(MET["f1"] - 0.667) < 1e-3 and abs(MET["k"] - 0.634) < 1e-3

CW, CH = 2800, 1500
TIGHT = (25, 2565, 15, 1030)                    # x0, x1, y0, y1 of the cropped stills
S, YG = 42, 330                                 # grid cell, grid top
XG = [110, 620, 1130]
ENVC, OTHC = SAGE, "#e6e6e6"


def grid(c, x0, labels, ref=None, muted=False):
    for k in range(100):
        i, j = divmod(pos[k], 10)
        fc = ENVC if labels[k] == ENV else OTHC
        if muted:
            fc = tint(fc, 0.45) if labels[k] == ENV else "#f1f1f1"
        c.ax.add_patch(Rectangle((x0 + j * S, YG + i * S), S, S, fc=fc, ec="white", lw=2.2, zorder=3))
    if ref is not None:
        for k in np.flatnonzero(labels != ref):
            i, j = divmod(pos[k], 10)
            c.ax.add_patch(Rectangle((x0 + j * S + 3, YG + i * S + 3), S - 6, S - 6, fc="none",
                                     ec=INK if not muted else GHOST, lw=4.0, zorder=5))


def grid_head(c, x0, title, sub, muted=False):
    txt(c, x0 + 5 * S, YG - 95, title, fs=28, color=GHOST if muted else INK)
    txt(c, x0 + 5 * S, YG - 45, sub, fs=22, color=GHOST if muted else MUTED)


def legend(c):
    y = YG + 10 * S + 70
    x = XG[0]
    c.ax.add_patch(Rectangle((x, y - 16), 32, 32, fc=ENVC, ec="none", zorder=3))
    txt(c, x + 46, y, "environment", fs=22, ha="left", color=MUTED)
    c.ax.add_patch(Rectangle((x + 330, y - 16), 32, 32, fc=OTHC, ec="none", zorder=3))
    txt(c, x + 376, y, "other", fs=22, ha="left", color=MUTED)
    c.ax.add_patch(Rectangle((x + 540, y - 16), 32, 32, fc="white", ec=INK, lw=3.5, zorder=3))
    txt(c, x + 586, y, "disagrees with coder A", fs=22, ha="left", color=MUTED)


def confusion(c, x0, y0, cm, muted=False, focus=None):
    C = 150
    col = lambda s: GHOST if muted else s                  # noqa: E731
    # focus "p": the model's env. column (precision = TP / all flagged); "r": coder A's env. row (recall)
    lit = {"p": {(0, 0), (1, 0)}, "r": {(0, 0), (0, 1)}}.get(focus)
    txt(c, x0 + C, y0 - 85, "model", fs=24, color=col(MUTED))
    txt(c, x0 + C / 2, y0 - 35, "env.", fs=22, color=col(MUTED))
    txt(c, x0 + 1.5 * C, y0 - 35, "other", fs=22, color=col(MUTED))
    txt(c, x0 - 40, y0 + C / 2, "env.", fs=22, ha="right", color=col(MUTED))
    txt(c, x0 - 40, y0 + 1.5 * C, "other", fs=22, ha="right", color=col(MUTED))
    txt(c, x0 - 190, y0 + C, "coder A", fs=24, color=col(MUTED), rotation=90)
    names = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            fc = tint(SAGE, 0.35) if i == j else "#f3f3f3"
            dim = muted or (lit is not None and (i, j) not in lit)
            if dim:
                fc = "#f7f7f7"
            c.ax.add_patch(Rectangle((x0 + j * C, y0 + i * C), C, C, fc=fc, ec="white", lw=4, zorder=3))
            txt(c, x0 + j * C + C / 2, y0 + i * C + C / 2 - 8, f"{cm[i, j]}", fs=38, color=GHOST if dim else INK)
            txt(c, x0 + j * C + C / 2, y0 + i * C + C - 26, names[i][j], fs=18, color=GHOST if dim else MUTED)
    if lit:                                                 # outline the highlighted column / row
        (i0, j0), (i1, j1) = min(lit), max(lit)
        c.ax.add_patch(Rectangle((x0 + j0 * C - 6, y0 + i0 * C - 6), (j1 - j0 + 1) * C + 12, (i1 - i0 + 1) * C + 12,
                                 fc="none", ec=INK, lw=5, zorder=6))


def metrics(c, x0, y0, muted=False, focus=None):
    rows = [("accuracy", MET["acc"], r"$(6 + 88)/100$"), ("precision", MET["p"], r"$6/8$"),
            ("recall", MET["r"], r"$6/10$"), (r"F$_1$ (env.)", MET["f1"], ""),
            (r"macro-F$_1$", MET["mf1"], ""), (r"Cohen's $\kappa$", MET["k"], "")]
    hots = {None: (3, 5), "p": (1,), "r": (2,), "f": (0, 3, 4)}[focus]
    for n, (lab, v, how) in enumerate(rows):
        y = y0 + n * 56
        hot = n in hots and not muted
        dim = muted or (focus is not None and not hot)
        col = GHOST if dim else (INK if hot else "#555555")
        txt(c, x0, y, lab, fs=24, ha="left", color=col, fam="cmb10" if hot and focus else "cmr10")
        txt(c, x0 + 330, y, f"{v:.2f}", fs=24, ha="right", color=col)
        if how:
            txt(c, x0 + 360, y, how, fs=21, ha="left", color=GHOST if dim else (INK if hot and focus else MUTED))
    if focus == "f":
        txt(c, x0 + 360, y0 + 3 * 56, "the rare class", fs=21, ha="left", color=INK)
        txt(c, x0 + 360, y0 + 4 * 56, "every class counts equally", fs=21, ha="left", color=INK)


def kappa_axis(c, x0, x1, y):
    """kappa from 0 to 1, Landis-Koch bands as faint ticks; the model and the human ceiling marked."""
    X = lambda v: x0 + (x1 - x0) * v                       # noqa: E731
    c.ax.plot([x0, x1], [y, y], color="#555555", lw=2.6, zorder=3)
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        c.ax.plot([X(v), X(v)], [y, y + 14], color="#555555", lw=2.2, zorder=3)
        txt(c, X(v), y + 44, f"{v:.1f}", fs=20, color=MUTED)
    for a, b, lab in [(0.4, 0.6, "moderate"), (0.6, 0.8, "substantial"), (0.8, 1.0, "almost perfect")]:
        txt(c, X((a + b) / 2), y + 88, lab, fs=18, color="#9a9a9a")
    txt(c, x0 - 30, y, r"$\kappa$" + " with coder A", fs=24, ha="right")
    for v, lab, col in [(MET["k"], "model", INK), (K_H, "coder B", "#6a6a6a")]:
        c.ax.add_patch(Rectangle((X(v) - 8, y - 70), 16, 70, fc=col, ec="none", zorder=4))
        txt(c, X(v), y - 140, f"{v:.2f}", fs=28, color=col)
        txt(c, X(v), y - 96, lab, fs=21, color=col)
    c.ax.add_patch(Rectangle((X(K_H), y - 18), X(1.0) - X(K_H), 18, fc="none", ec="#bdbdbd", lw=1.6,
                             hatch="///", zorder=2))


def draw(k, focus=None):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 80, "evaluate an LLM like any classifier", fs=34, ha="left")
    txt(c, 60, 140, "100 held-out sentences, hand-coded before any prompt was written, never used to tune anything",
        fs=22, ha="left", color=MUTED)

    grid_head(c, XG[0], "coder A", "the test labels")
    grid(c, XG[0], A)
    if k >= 1:
        grid_head(c, XG[1], "the model", "flags 8, 6 of them right", muted=k == 3)
        grid(c, XG[1], M, ref=A, muted=k == 3)
    if k >= 3:
        grid_head(c, XG[2], "coder B", "the same 100, blind")
        grid(c, XG[2], Bc, ref=A)
    legend(c) if k >= 1 else None

    XC, YC = 1890, 330
    if k >= 2:
        muted = k == 3
        confusion(c, XC, YC, CM, muted=muted, focus=focus)
        metrics(c, XC - 210, YC + 370, muted=muted, focus=focus)
    if k >= 3:
        txt(c, 2530, YC + 60, "coder B vs A", fs=22, color=MUTED)
        for i in range(2):
            for j in range(2):
                txt(c, 2470 + j * 120, YC + 130 + i * 70, f"{CMB[i, j]}", fs=28)
        txt(c, 2530, YC + 300, rf"$\kappa = {K_H:.2f}$", fs=26)
    if k >= 4:
        kappa_axis(c, 1320, 2650, 1240)
        txt(c, 110, 1110, "the ceiling is human agreement, not 1.0", fs=28, ha="left")
        txt(c, 110, 1165, "report the model's " + r"$\kappa$" + " next to the human-human " + r"$\kappa$",
            fs=22, ha="left", color=MUTED)

    progress(c, k, ["held-out set", "model labels", "confusion matrix", "second coder", "the ceiling"],
             CW, CH, w=440)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(5)), [2600] * 5)
    for i, fo in enumerate(("p", "r", "f"), start=6):   # focus stills of frame 3 for C2-C3 (not in the GIF)
        draw(2, focus=fo).fig.savefig(f"{OUT}/{NAME}-{i}.png", dpi=250, facecolor="white")
    X0, X1, Y0, Y1 = TIGHT                              # one common crop for frames 1-3 and 6-8
    for i, (k, fo) in {1: (0, None), 2: (1, None), 3: (2, None), 6: (2, "p"), 7: (2, "r"), 8: (2, "f")}.items():
        c = draw(k, focus=fo)
        c.ax.set_xlim(X0, X1)
        c.ax.set_ylim(Y1, Y0)
        c.fig.set_size_inches((X1 - X0) / 150, (Y1 - Y0) / 150)
        c.fig.savefig(f"{OUT}/{NAME}-tight-{i}.png", dpi=250, facecolor="white")
    print({n: round(v, 3) for n, v in MET.items()}, "| kappa A-B", round(K_H, 3), CMB.tolist())
