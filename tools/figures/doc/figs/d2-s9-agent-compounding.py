"""S9 LLMs in use: why agents break. Per-step reliability compounds over the steps of a run.

If each step of an agent run (one pass of the tool loop: the model picks an action, the harness runs it) is right
with probability p, and steps fail independently, a run of n steps is right throughout with probability p^n.
Top: one ten-step run, each step a tool-loop action with p = 0.95; 0.95^10 = 0.60. Bottom: p^n for p = 0.99,
0.95, 0.90 and n = 1..20 (0.99^20 = 0.82, 0.95^20 = 0.36, 0.90^20 = 0.12). All values computed here.
Independence is an assumption, said on the figure; correlated errors change the numbers, not the direction.

Frames: 1 one step, p = 0.95; 2 ten steps: the product 0.60; 3 the 0.95 curve with n = 10 marked;
4 all three curves.
Alt (-alt, 2 frames): 40 simulated ten-step runs at p = 0.95 (numpy, seed 0), one row per run, the first failed
step marked; 1 the runs; 2 the runs that were right throughout, counted against 0.60 x 40.
Outputs: d2-s9-agent-compounding-1.png ... -4.png, .gif, static .png/.svg (= last); the same for -alt."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (Canvas, INK, MUTED, TEAL, TERRA, SAGE, GHOST, BF, TT, SANS, txt, rbox, arr, progress,
                              render, tint)
from plot_style import arrow_axes

NAME = "d2-s9-agent-compounding"
PS = [0.99, 0.95, 0.90]
P0, N0 = 0.95, 10
NMAX = 20
ACTIONS = ["search", "open", "read", "extract", "search", "open", "read", "compare", "compute", "answer"]
assert len(ACTIONS) == N0
RUN = P0 ** N0                                                      # 0.599
END = {p: p ** NMAX for p in PS}
CURVE_COL = {0.99: "#9a9a9a", 0.95: TEAL, 0.90: "#4a4a4a"}

CW, CH = 2600, 1560
FS_MIN = 18
SX0, SW, SG, SY, SH = 80, 196, 48, 250, 96                         # step chips


def strip(c, f):
    txt(c, SX0, SY - 70, "one agent run: ten passes of the tool loop", fs=24, ha="left", color=MUTED)
    for k, a in enumerate(ACTIONS):
        x = SX0 + k * (SW + SG)
        on = f >= 2 or k == 0
        ec = TEAL if on else "#dddddd"
        rbox(c, x, SY, SW, SH, ec=ec, fc=tint(TEAL, 0.10) if on else "white", lw=3.4, r=14)
        txt(c, x + SW / 2, SY + SH / 2, a, fs=23, fam=TT, color=INK if on else GHOST)
        txt(c, x + SW / 2, SY + SH + 38, f"{P0:.2f}", fs=22, color=INK if on else GHOST)
        if k < N0 - 1:
            arr(c, (x + SW + 4, SY + SH / 2), (x + SW + SG - 4, SY + SH / 2), color="#8a8a8a" if f >= 2 else
                "#e0e0e0", lw=3.0, head=20)
    if f == 1:
        txt(c, SX0, SY + SH + 110, r"each step right with probability $p = 0.95$", fs=26, ha="left")
    else:
        s = r"$0.95 \times 0.95 \times \cdots \times 0.95 = 0.95^{10} = " + f"{RUN:.2f}$"
        txt(c, SX0, SY + SH + 110, s, fs=28, ha="left")
        txt(c, SX0 + 1060, SY + SH + 110, f"only {RUN:.0%} of runs get every step right",
            fs=26, ha="left", fam=BF)


def plot(c, f):
    # axes placed in canvas units: left, top, width, height
    L, T, Wd, Ht = 300, 640, 1300, 620
    ax = c.fig.add_axes([L / CW, 1 - (T + Ht) / CH, Wd / CW, Ht / CH])
    arrow_axes(ax, (0, NMAX + 0.6), (0, 1.05), xticks=[1, 5, 10, 15, 20], yticks=[0, 0.25, 0.5, 0.75, 1.0],
               yticklabels=["0", "0.25", "0.50", "0.75", "1"], fs_tick=21, fs_label=26)
    ax.set_xlabel(r"number of steps $n$", fontsize=26, labelpad=8)
    ax.set_ylabel(r"runs right throughout, $p^{\,n}$", fontsize=26, labelpad=10)
    n = np.arange(1, NMAX + 1)
    shown = [0.95] if f == 3 else PS
    for p in shown:
        lw = 4.2 if p == P0 else 3.4
        ax.plot(n, p ** n, color=CURVE_COL[p], lw=lw, marker="o", ms=6, zorder=3)
        ax.text(NMAX + 0.5, p ** NMAX, rf"$p = {p:.2f}$", fontsize=24, color=CURVE_COL[p], va="center", ha="left")
    ax.plot([N0, N0], [0, RUN], color=TEAL, lw=2, ls=(0, (4, 3)), zorder=2)
    ax.plot([0, N0], [RUN, RUN], color=TEAL, lw=2, ls=(0, (4, 3)), zorder=2)
    ax.plot([N0], [RUN], "o", ms=14, color=TEAL, zorder=4)
    ax.text(N0 + 0.4, RUN + 0.06, rf"$0.95^{{10}} = {RUN:.2f}$", fontsize=24, color=INK)
    ax.set_xlim(0, NMAX + 0.6)
    if f >= 4:
        x0 = L + Wd + 330
        txt(c, x0, T + 40, r"after $n = 20$ steps", fs=26, ha="left")
        for k, p in enumerate(PS):
            txt(c, x0, T + 120 + k * 64, rf"$p = {p:.2f}$:  ${END[p]:.2f}$", fs=26, ha="left", color=CURVE_COL[p])
        txt(c, x0, T + 360, "if steps fail independently", fs=24, ha="left", color=MUTED)
        txt(c, x0, T + 430, "a small error per step", fs=24, ha="left", color=INK)
        txt(c, x0, T + 474, "becomes a large one per run", fs=24, ha="left", color=INK)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, SX0, 70, "an agent's errors compound over its steps", fs=32, ha="left")
    strip(c, f)
    if f >= 3:
        plot(c, f)
    progress(c, f - 1, ["one step", "ten steps", "the curve", "three reliabilities"], CW, CH, w=480, fs=FS_MIN)
    return c


# ---------------------------------------------------------------- alt: simulated runs
NRUN = 40
rng = np.random.default_rng(0)
OK = rng.random((NRUN, N0)) < P0                    # True = that step was right
FIRST_FAIL = np.where(OK.all(1), N0, np.argmin(OK, 1))
N_ALL = int(OK.all(1).sum())
GX0, GY0, GS = 520, 230, 30                         # grid of runs: one row per run, rows in two blocks of 20


def draw_alt(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, SX0, 70, rf"40 simulated agent runs, ten steps each, $p = {P0:.2f}$ per step", fs=32, ha="left")
    cell_w, cell_h = 64, 46
    for b in range(2):                               # two blocks of 20 runs side by side
        x0 = SX0 + 140 + b * 1150
        for j, a in enumerate(ACTIONS):
            txt(c, x0 + j * cell_w + cell_w / 2, GY0 - 34, f"{j + 1}", fs=20, color=MUTED)
        for r in range(20):
            run = b * 20 + r
            y = GY0 + r * cell_h
            good = FIRST_FAIL[run] == N0
            hot = f >= 2 and good
            txt(c, x0 - 22, y + cell_h / 2, f"run {run + 1}", fs=19, ha="right", color=INK if hot else MUTED)
            for j in range(N0):
                if j < FIRST_FAIL[run]:
                    fc = SAGE if (f == 1 or good) else tint(SAGE, 0.35)
                elif j == FIRST_FAIL[run]:
                    fc = TERRA
                else:
                    fc = "#f1f1f1"
                c.ax.add_patch(Rectangle((x0 + j * cell_w, y), cell_w, cell_h, fc=fc, ec="white", lw=2.5, zorder=3))
            if hot:
                c.ax.add_patch(Rectangle((x0 - 4, y + 2), N0 * cell_w + 8, cell_h - 4, fc="none", ec=INK, lw=2.6,
                                         zorder=4))
        txt(c, x0 + N0 * cell_w / 2, GY0 - 80, "step", fs=21, color=MUTED)
    yl = GY0 + 20 * cell_h + 60
    for k, (fc, lab) in enumerate([(SAGE, "step right"), (TERRA, "first wrong step"),
                                   ("#f1f1f1", "after it: the run is already off track")]):
        x = SX0 + 140 + k * 420
        c.ax.add_patch(Rectangle((x, yl - 16), 32, 32, fc=fc, ec="none", zorder=3))
        txt(c, x + 46, yl, lab, fs=22, ha="left", color=MUTED)
    if f >= 2:
        txt(c, SX0 + 140, yl + 90, f"{N_ALL} of {NRUN} runs right throughout ({N_ALL / NRUN:.2f}); "
            rf"$0.95^{{10}} \times 40 = {RUN * NRUN:.0f}$ expected", fs=26, ha="left")
    progress(c, f - 1, ["the runs", "right throughout"], CW, CH, w=480, fs=FS_MIN)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4], [2400, 3000, 2600, 3000], hold=5000)
    render(NAME + "-alt", draw_alt, [1, 2], [3000, 3000], hold=5000)
    print({p: round(p ** N0, 3) for p in PS}, {p: round(v, 3) for p, v in END.items()}, "sim all-right", N_ALL)
