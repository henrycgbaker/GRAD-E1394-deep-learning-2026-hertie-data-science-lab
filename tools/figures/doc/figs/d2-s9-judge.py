"""S9 LLMs in use: LLM-as-judge, and its limits.

Left: the pipeline. A model's output and a rubric go into a second model, the judge (TEAL, the model box of the
d2-s7-llm figures; text a model wrote is OCHRE-edged), which writes a score. Three known biases arrive as
overlays, one per frame, each marked in TERRA: it prefers longer answers, the first of two answers shown,
and text like its own. The overlay scores are schematic (they show the direction of each bias, not a measurement).
Right: the check. Judge and a human rate the same 50 outputs acceptable / not acceptable. Counts (hand-made,
illustrative): human acceptable 30 (judge agrees on 27), human not acceptable 20 (judge passes 9 of them).
Cohen's kappa is computed with sklearn from those counts: p_o = 38/50 = 0.76, p_e = 0.544, kappa = 0.47.

Frames: 1 the pipeline  2 + length bias  3 + position bias  4 + self-preference  5 + judge vs human, kappa.
Alternate (-alt): judge score against human score (1-5) for 50 outputs as a dot grid, the agreeing diagonal
shaded; frame 1 all dots grey, frame 2 coloured by answer length (simulated, seed 4, illustrative): the long
answers sit above the diagonal, the judge scoring them higher than people do.
Outputs: d2-s9-judge-1..5.png, .gif, .png/.svg; d2-s9-judge-alt-1..2.png, .gif, .png/.svg."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle
from sklearn.metrics import cohen_kappa_score
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, TEAL, TERRA, SAGE, GHOST, BF, TT, DARK, txt, rbox,
                              model_box, arr, progress, render, tint)

NAME = "d2-s9-judge"

# ---- the agreement check: rows human (acceptable, not), columns judge (acceptable, not)
TAB = np.array([[27, 3], [9, 11]])
hum = np.repeat([1, 1, 0, 0], TAB.ravel())
jud = np.repeat([1, 0, 1, 0], TAB.ravel())
K = cohen_kappa_score(hum, jud)
PO = (TAB[0, 0] + TAB[1, 1]) / TAB.sum()
PE = (TAB.sum(1) / 50) @ (TAB.sum(0) / 50)
assert TAB.sum() == 50 and abs(K - (PO - PE) / (1 - PE)) < 1e-12 and round(K, 2) == 0.47

CW, CH = 2800, 1560
RX = 1640                                         # right column (the check)


def doc(c, x, y, w, n, ec=OCHRE, fc=None, label=None, lw=2.8):
    """A small card of text lines (glyph). n lines."""
    h = 34 + 26 * n
    rbox(c, x, y, w, h, ec=ec, fc=fc or tint(ec, 0.12), lw=lw, r=10)
    for k in range(n):
        ln = w - 50 - (40 if k == n - 1 else 0)
        c.ax.plot([x + 22, x + 22 + ln], [y + 30 + 26 * k] * 2, color="#9a9a9a", lw=5, solid_capstyle="round",
                  zorder=5)
    if label:
        txt(c, x + w / 2, y - 30, label, fs=23, color=MUTED)
    return h


def pipeline(c):
    txt(c, 60, 185, "model output", fs=24, ha="left", color=MUTED)
    rbox(c, 60, 210, 660, 150, ec=OCHRE, fc=tint(OCHRE, 0.12), lw=3.2, r=14)
    txt(c, 84, 285, "The 45% cut is conditional\non international finance.", fs=24, ha="left", linespacing=1.35)
    txt(c, 60, 415, "rubric", fs=24, ha="left", color=MUTED)
    rbox(c, 60, 440, 660, 150, ec="#8a8a8a", fc="white", lw=3.0, r=14)
    txt(c, 84, 515, "Score 1-5: faithful to the\nsource? complete? concise?", fs=24, ha="left", linespacing=1.35)
    model_box(c, 850, 290, 330, 220, label="judge", fs=36)
    txt(c, 1015, 550, "a second LLM", fs=23, color=MUTED)
    arr(c, (728, 285), (842, 360), color="#8a8a8a", lw=3.4, head=24)
    arr(c, (728, 515), (842, 440), color="#8a8a8a", lw=3.4, head=24)
    arr(c, (1188, 400), (1280, 400), color=TEAL, lw=4.2, head=28)
    rbox(c, 1290, 340, 200, 120, ec=OCHRE, fc=tint(OCHRE, 0.18), lw=3.6, r=14)
    txt(c, 1390, 400, "4 / 5", fs=38, fam=BF)
    txt(c, 1390, 500, "score", fs=24, color=MUTED)


PX = [60, 965, 1870]                              # bias panels, a row across the bottom
PY, PW, PH = 770, 870, 520


def panel(c, k, title, caption):
    x = PX[k]
    rbox(c, x, PY, PW, PH, ec=TERRA, fc=tint(TERRA, 0.05), lw=3.0, r=16)
    txt(c, x + 30, PY + 50, f"{k + 1}  {title}", fs=27, ha="left", color=TERRA, fam=BF)
    txt(c, x + PW / 2, PY + PH - 45, caption, fs=24, color=DARK)
    return x


def bias_length(c):
    x = panel(c, 0, "longer wins", "same content, more words")
    doc(c, x + 90, PY + 170, 210, 2, label="short")
    doc(c, x + 490, PY + 170, 210, 7, label="long")
    txt(c, x + 360, PY + 213, "3", fs=38, fam=BF)
    txt(c, x + 760, PY + 270, "5", fs=38, fam=BF, color=TERRA)


def bias_position(c):
    x = panel(c, 1, "first shown wins", "swap the order, the verdict flips")
    for r, (a, b) in enumerate((("A", "B"), ("B", "A"))):
        y = PY + 120 + r * 150
        for j, s in enumerate((a, b)):
            rbox(c, x + 90 + j * 130, y, 110, 100, ec=OCHRE, fc=tint(OCHRE, 0.12), lw=2.8, r=10)
            txt(c, x + 145 + j * 130, y + 50, s, fs=32)
        arr(c, (x + 350, y + 50), (x + 450, y + 50), color=TEAL, lw=3.6, head=24, z=6)
        txt(c, x + 475, y + 50, f"{a} is better", fs=27, ha="left", color=TERRA if r else INK, fam=BF)


def bias_self(c):
    x = panel(c, 2, "prefers its own style", "same quality, scored differently")
    doc(c, x + 90, PY + 170, 210, 4, ec=TEAL, label="judge's family")
    doc(c, x + 490, PY + 170, 210, 4, ec=OCHRE, label="another model")
    txt(c, x + 360, PY + 240, "5", fs=38, fam=BF, color=TERRA)
    txt(c, x + 760, PY + 240, "3", fs=38, fam=BF)


def check(c):
    txt(c, RX, 185, "check the judge against people", fs=28, ha="left")
    txt(c, RX, 232, "the same 50 outputs, rated by both", fs=23, ha="left", color=MUTED)
    C = 120
    x0, y0 = RX + 240, 380
    txt(c, x0 + C, y0 - 82, "judge", fs=24, color=MUTED)
    txt(c, x0 + C / 2, y0 - 34, "pass", fs=22, color=MUTED)
    txt(c, x0 + 1.5 * C, y0 - 34, "fail", fs=22, color=MUTED)
    txt(c, x0 - 24, y0 + C / 2, "pass", fs=22, ha="right", color=MUTED)
    txt(c, x0 - 24, y0 + 1.5 * C, "fail", fs=22, ha="right", color=MUTED)
    txt(c, x0 - 150, y0 + C, "human", fs=24, color=MUTED, rotation=90)
    for i in range(2):
        for j in range(2):
            fc = tint(SAGE, 0.35) if i == j else "#f3f3f3"
            c.ax.add_patch(Rectangle((x0 + j * C, y0 + i * C), C, C, fc=fc, ec="white", lw=4, zorder=3))
            txt(c, x0 + j * C + C / 2, y0 + i * C + C / 2, f"{TAB[i, j]}", fs=36,
                color=TERRA if (i, j) == (1, 0) else INK, fam=BF if (i, j) == (1, 0) else "cmr10")
    c.ax.add_patch(Rectangle((x0 + 4, y0 + C + 4), C - 8, C - 8, fc="none", ec=TERRA, lw=4.5, zorder=5))
    txt(c, x0 - 200, y0 + 2 * C + 50, "9 passed by the judge, failed by people", fs=23, ha="left", color=TERRA)
    xr = x0 + 2 * C + 70
    txt(c, xr, y0 + 10, rf"$p_o = 38/50 = {PO:.2f}$", fs=26, ha="left")
    txt(c, xr, y0 + 70, rf"$p_e = {PE:.3f}$", fs=26, ha="left")
    txt(c, xr, y0 + 150, rf"$\kappa = {K:.2f}$", fs=36, ha="left", fam=BF)
    txt(c, xr, y0 + 215, "moderate", fs=25, ha="left", color=DARK)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 50, 70, "LLM-as-judge: a second model scores the output", fs=34, ha="left")
    pipeline(c)
    if f >= 2:
        txt(c, 60, PY - 45, "the judge is an instrument with known biases", fs=27, ha="left", color=TERRA)
        bias_length(c)
    if f >= 3:
        bias_position(c)
    if f >= 4:
        bias_self(c)
    if f >= 5:
        c.ax.plot([RX - 60, RX - 60], [160, 660], color="#dddddd", lw=2.4, zorder=1)
        check(c)
    progress(c, f - 1, ["the judge", "length", "position", "own style", "check vs people"], CW, CH, w=440, fs=20)
    return c


# ---------------------------------------------------------------- alternate: judge vs human, dot grid
rng = np.random.default_rng(4)
N = 50
H = rng.choice([1, 2, 3, 4, 5], N, p=[0.1, 0.2, 0.3, 0.25, 0.15])        # human score
LONG = rng.random(N) < 0.5
J = H + np.where(LONG, rng.choice([0, 1, 1, 2], N), rng.choice([-1, 0, 0, 0, 1], N))
J = np.clip(J, 1, 5)
EXACT = int((J == H).sum())
UP_LONG, UP_SHORT = int((J[LONG] > H[LONG]).sum()), int((J[~LONG] > H[~LONG]).sum())

CW2, CH2 = 2200, 1500
GX0, GY0, G = 420, 220, 190                       # grid origin (top-left), cell size; y = judge 5 at top


def draw_alt(f):
    c = Canvas(CW2, CH2)
    c.fig.canvas.draw()
    txt(c, 50, 70, "judge against people, 50 outputs (illustrative)", fs=32, ha="left")
    for i in range(5):                            # i = 0 is judge score 5
        for j in range(5):                        # j = 0 is human score 1
            diag = (5 - i) == (j + 1)
            c.ax.add_patch(Rectangle((GX0 + j * G, GY0 + i * G), G, G, fc=tint(SAGE, 0.3) if diag else "#f6f6f6",
                                     ec="white", lw=4, zorder=2))
    for v in range(1, 6):
        txt(c, GX0 + (v - 0.5) * G, GY0 + 5 * G + 40, f"{v}", fs=26, color=MUTED)
        txt(c, GX0 - 36, GY0 + (5 - v + 0.5) * G, f"{v}", fs=26, color=MUTED)
    txt(c, GX0 + 2.5 * G, GY0 + 5 * G + 100, "human score", fs=28)
    txt(c, GX0 - 120, GY0 + 2.5 * G, "judge score", fs=28, rotation=90)
    # dots packed in each cell, long answers first
    for j in range(1, 6):
        for jj in range(1, 6):
            idx = [k for k in np.flatnonzero((H == j) & (J == jj))]
            idx.sort(key=lambda k: not LONG[k])
            for n, k in enumerate(idx):
                r_, q = divmod(n, 4)
                cx = GX0 + (j - 1) * G + 38 + q * 38
                cy = GY0 + (5 - jj) * G + 38 + r_ * 38
                col = "#9a9a9a" if f == 1 else (OCHRE if LONG[k] else "#c8c8c8")
                c.ax.add_patch(Circle((cx, cy), 15, fc=col, ec="white", lw=1.5, zorder=4))
    xl = GX0 + 5 * G + 70
    txt(c, xl, GY0 + 30, "diagonal: judge = people", fs=24, ha="left", color=MUTED)
    txt(c, xl, GY0 + 80, f"{EXACT} of {N} exactly", fs=24, ha="left", color=MUTED)
    txt(c, xl, GY0 + 200, "above the diagonal:", fs=24, ha="left")
    txt(c, xl, GY0 + 250, "judge more generous", fs=24, ha="left")
    if f >= 2:
        c.ax.add_patch(Circle((xl + 15, GY0 + 380), 15, fc=OCHRE, ec="none", zorder=4))
        txt(c, xl + 45, GY0 + 380, f"long answers: {UP_LONG} of {LONG.sum()} above", fs=24, ha="left")
        c.ax.add_patch(Circle((xl + 15, GY0 + 440), 15, fc="#c8c8c8", ec="none", zorder=4))
        txt(c, xl + 45, GY0 + 440, f"short answers: {UP_SHORT} of {(~LONG).sum()}", fs=24, ha="left")
        txt(c, xl, GY0 + 540, "the judge rewards length", fs=26, ha="left", color=TERRA, fam=BF)
    progress(c, f - 1, ["judge vs people", "coloured by length"], CW2, CH2, w=620, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4, 5], 2600, hold=5500)
    render(NAME + "-alt", draw_alt, [1, 2], 3000, hold=5000)
    print("kappa", round(K, 3), "p_o", PO, "p_e", round(PE, 3), "| alt exact", EXACT, "up long", UP_LONG,
          "of", LONG.sum(), "up short", UP_SHORT, "of", (~LONG).sum())
