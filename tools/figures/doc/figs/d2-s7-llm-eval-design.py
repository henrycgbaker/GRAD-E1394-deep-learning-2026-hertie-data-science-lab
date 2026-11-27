"""S9 LLMs in use: evaluate an LLM classifier like any classifier.

The session's worked example is one domain of the running example (manifesto coding), against the rest:
100 held-out sentences hand-coded by coder A, 10 "external relations" (ext.), 90 "other". The LLM flags 8 as
external relations, 6 of them correctly: confusion matrix [[6, 4], [2, 88]] (rows = human, columns = model).
A second human coder B, coding the same 100 blind, agrees on 8 of A's 10 and adds 1: [[8, 2], [1, 89]].
All metrics and both Cohen's kappas are computed with sklearn. Item positions in the 10 x 10 grids are a fixed
random draw (seed 3); the same cell is the same sentence in every grid.

The figure holds only the diagram and its labels (Henry, 2026-11-23): titles, the metric list and the step strip
are slide text. Three figures, one idea each, cropped apart:
  frames 1-3, 6-8 (one canvas): 1 coder A's labels  2 + the model's labels  3 + the confusion matrix
      6 precision (the model's ext. column)  7 recall (coder A's ext. row)  8 accuracy (the diagonal)
  frame 4: a second coder, B against A, with its matrix and kappa
  frame 5: the kappa axis: the model against the human-human ceiling
Outputs: d2-s7-llm-eval-design-1.png ... -8.png, .gif, and the static .png/.svg (= frame 8)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score,
                             cohen_kappa_score)
from d2_s9_frames import render_cropped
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
    txt(c, x + 46, y, "external relations", fs=22, ha="left", color=MUTED)
    c.ax.add_patch(Rectangle((x + 450, y - 16), 32, 32, fc=OTHC, ec="none", zorder=3))
    txt(c, x + 496, y, "other", fs=22, ha="left", color=MUTED)
    c.ax.add_patch(Rectangle((x + 660, y - 16), 32, 32, fc="white", ec=INK, lw=3.5, zorder=3))
    txt(c, x + 706, y, "disagrees with coder A", fs=22, ha="left", color=MUTED)


def confusion(c, x0, y0, cm, muted=False, focus=None, xlab="model", ylab="coder A"):
    C = 150
    col = lambda s: GHOST if muted else s                  # noqa: E731
    # focus "p": the model's env. column (precision = TP / all flagged); "r": coder A's env. row (recall)
    lit = {"p": {(0, 0), (1, 0)}, "r": {(0, 0), (0, 1)}, "a": {(0, 0), (1, 1)}}.get(focus)
    txt(c, x0 + C, y0 - 85, xlab, fs=24, color=col(MUTED))
    txt(c, x0 + C / 2, y0 - 35, "ext.", fs=22, color=col(MUTED))
    txt(c, x0 + 1.5 * C, y0 - 35, "other", fs=22, color=col(MUTED))
    txt(c, x0 - 40, y0 + C / 2, "ext.", fs=22, ha="right", color=col(MUTED))
    txt(c, x0 - 40, y0 + 1.5 * C, "other", fs=22, ha="right", color=col(MUTED))
    txt(c, x0 - 190, y0 + C, ylab, fs=24, color=col(MUTED), rotation=90)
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
    if lit and focus != "a":                                # outline the highlighted column / row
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
    if k == 3:                                      # a second coder: B against A (its own figure)
        grid_head(c, XG[0], "coder A", "the test labels")
        grid(c, XG[0], A)
        grid_head(c, XG[1], "coder B", "the same 100, blind")
        grid(c, XG[1], Bc, ref=A)
        legend(c)
        confusion(c, 1500, 330, CMB, xlab="coder B")
        txt(c, 1650, 330 + 380, rf"$\kappa = {K_H:.2f}$", fs=30)
        return c
    if k == 4:                                      # the ceiling (its own figure)
        kappa_axis(c, 400, 2400, 1240)
        return c
    grid_head(c, XG[0], "coder A", "the test labels")
    grid(c, XG[0], A)
    if k >= 1:
        grid_head(c, XG[1], "the model", "flags 8, 6 of them right")
        grid(c, XG[1], M, ref=A)
        legend(c)
    if k >= 2:
        confusion(c, 1500, 330, CM, focus=focus)
    return c


if __name__ == "__main__":
    states = [(0, None), (1, None), (2, None), (3, None), (4, None), (2, "p"), (2, "r"), (2, "a")]
    render_cropped(NAME, lambda st: draw(*st), states, 2600, hold=5000, groups=[[1, 2, 3, 6, 7, 8], [4], [5]])
    print({n: round(v, 3) for n, v in MET.items()}, "| kappa A-B", round(K_H, 3), CMB.tolist())
