"""S7 LLMs: the adaptation ladder. Zero-shot prompt -> few-shot -> RAG -> LoRA -> full fine-tuning.

Each rung shows what changes (a mini input box over a mini weight grid: the input grows for the prompting
rungs and RAG; LoRA adds two thin trained matrices A (d x r) and B (r x d) beside the frozen grid; full
fine-tuning trains every weight), what it needs (labels, compute), when to move on, and the macro-F1 from
d2-s65-accuracy-ladder.py (illustrative values, not measurements: 0.58 zero-shot, 0.71 few-shot, 0.74
few-shot with structured output, 0.86 LoRA with ~2k labels, human-human agreement 0.90 as the ceiling).
RAG gets no bar: it supplies missing knowledge, not the task, so it is a side rung for a classifier.
Full fine-tuning gets no bar either: the session text only says "comparable to LoRA on most tasks".

Colours: frozen weights grey, trained weights BLUE (as in the LoRA figures); retrieved passages OCHRE (as in
the RAG figure); the prompting rungs grey bars, LoRA BLUE, as in d2-s65-accuracy-ladder.

Outputs: d2-s7-llm-adaptation-ladder-1.png ... -6.png, .gif, and the static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, BLUE, GHOST, BF, txt, rbox, arr, progress, render, tint)

NAME = "d2-s7-llm-adaptation-ladder"
RUNGS = ["zero-shot prompt", "few-shot prompt", "RAG", "LoRA", "full fine-tuning"]
F1 = [0.58, 0.71, None, 0.86, None]          # d2-s65-accuracy-ladder (illustrative)
F1_STRUCT = 0.74                             # few-shot + structured output
HUMAN = 0.90
CHANGES = ["the instruction", "+ worked examples", "+ retrieved passages", "two thin matrices\n(under 1% of weights)",
           "every weight"]
LABELS = ["none", "3 to 10 examples", "none, but documents", "hundreds to\na few thousand", "as for LoRA"]
COMPUTE = ["per query", "per query, longer input", "index once, then\nper query", "one GPU, hours",
           "several large GPUs"]
MOVE_ON = ["format or label words\nare wrong", "it plateaus below\nthe ceiling", "side rung: fixes missing\nknowledge, not the task",
           "rarely: LoRA still\nfalls short", "top rung"]

CW, CH = 2900, 1560
LBL_X = 40
XC = [580 + 490 * k for k in range(5)]       # column centres
COL_W = 490
Y_NAME, Y_IN, Y_W, Y_CHG = 70, 120, 290, 520
S = 28                                       # weight-cell size; grid is 6 x 6
Y_BASE, Y_TOP = 930, 590                     # macro-F1 0.4 at Y_BASE, 1.0 at Y_TOP
Y_LAB, Y_CMP, Y_MOVE = 1015, 1115, 1235


def yf(v):
    return Y_BASE - (v - 0.4) / 0.6 * (Y_BASE - Y_TOP)


def text_lines(c, x0, y0, n, w, col="#9a9a9a", dy=20, lw=5):
    for k in range(n):
        c.ax.plot([x0, x0 + w * (0.95 if k % 2 == 0 else 0.7)], [y0 + k * dy] * 2, color=col, lw=lw,
                  solid_capstyle="round", zorder=5)


def icon(c, k, on, tcol=INK):
    """Input box over weight grid for rung k."""
    x = XC[k]
    g = 1.0 if on else 0.35
    edge = lambda col: col if on else tint(col, 0.35)          # noqa: E731
    # input box
    iw, ih = 300, 150
    x0 = x - iw / 2
    hot_in = k <= 2
    rbox(c, x0, Y_IN, iw, ih, ec=edge(INK if hot_in else "#9a9a9a"), fc="white", lw=4.0 if hot_in else 2.4, r=10)
    text_lines(c, x0 + 22, Y_IN + 24, 1, 200, col=edge("#555555"))                 # the instruction
    if k == 1:
        for j in range(3):
            yy = Y_IN + 54 + j * 26
            c.ax.plot([x0 + 22, x0 + 170], [yy, yy], color=edge("#8a8a8a"), lw=5, solid_capstyle="round", zorder=5)
            c.ax.plot([x0 + 192, x0 + 236], [yy, yy], color=edge(INK), lw=5, solid_capstyle="round", zorder=5)
    if k == 2:
        for j in range(2):
            rbox(c, x0 + 18, Y_IN + 46 + j * 44, iw - 36, 36, ec=edge(OCHRE), fc=tint(OCHRE, 0.2 * g), lw=2.2, r=6)
            text_lines(c, x0 + 32, Y_IN + 58 + j * 44, 1, 200, col=edge(OCHRE), lw=4)
    # weight grid (6 x 6); LoRA: B (1 x 6) on top, A (6 x 1) at the side, both trained
    gx0 = x - 3 * S - (120 if k == 3 else 0)
    gy0 = Y_W - 10
    full = k == 4
    for i in range(6):
        for j in range(6):
            fc = tint(BLUE, 0.75 * g) if full else ("#d9d9d9" if on else "#efefef")
            c.ax.add_patch(Rectangle((gx0 + j * S, gy0 + i * S), S, S, fc=fc, ec="white", lw=1.6, zorder=3))
    c.ax.add_patch(Rectangle((gx0, gy0), 6 * S, 6 * S, fc="none", ec=edge(BLUE if full else "#8a8a8a"),
                             lw=3.6 if full else 2.2, zorder=4))
    if k == 3:                                                                     # W0 + A B, r = 1 here
        txt(c, gx0 + 6 * S + 30, gy0 + 3 * S, r"$+$", fs=30, color=INK)
        ax0 = gx0 + 6 * S + 60
        for i in range(6):                                                         # A: d x r
            c.ax.add_patch(Rectangle((ax0, gy0 + i * S), S, S, fc=tint(BLUE, 0.75 * g), ec="white", lw=1.6, zorder=3))
        c.ax.add_patch(Rectangle((ax0, gy0), S, 6 * S, fc="none", ec=edge(BLUE), lw=3.2, zorder=4))
        bx0 = ax0 + S + 14
        for j in range(6):                                                         # B: r x d
            c.ax.add_patch(Rectangle((bx0 + j * S, gy0), S, S, fc=tint(BLUE, 0.75 * g), ec="white", lw=1.6, zorder=3))
        c.ax.add_patch(Rectangle((bx0, gy0), 6 * S, S, fc="none", ec=edge(BLUE), lw=3.2, zorder=4))
        txt(c, ax0 + S + 16, gy0 + 4.5 * S, r"$A$", fs=24, color=edge(BLUE), ha="left")
        txt(c, bx0 + 3 * S, gy0 + S + 26, r"$B$", fs=24, color=edge(BLUE))
    txt(c, x, Y_CHG, CHANGES[k], fs=21, color=tcol, linespacing=1.3)


def draw(f):
    """f = 1..5: rungs shown; 6: the whole ladder with the climbing rule."""
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    n = min(f, 5)
    cur = f - 1 if f <= 5 else None

    # row labels
    for y, s in [(Y_IN + 75, "input"), (Y_W + 75, "weights"), ((Y_BASE + Y_TOP) / 2 - 18, "macro-F1"),
                 (Y_LAB, "labels"), (Y_CMP, "compute"), (Y_MOVE, "move on\nwhen")]:
        txt(c, LBL_X, y, s, fs=23, ha="left", color=MUTED, linespacing=1.2)
    txt(c, LBL_X, (Y_BASE + Y_TOP) / 2 + 20, "illustrative", fs=18, ha="left", color=MUTED)
    for sep in (Y_CHG + 50, Y_BASE + 30):
        c.ax.plot([LBL_X, CW - 40], [sep, sep], color="#e6e6e6", lw=1.6, zorder=1)

    # F1 axis: faint gridlines and the human ceiling
    for v in (0.4, 0.6, 0.8, 1.0):
        c.ax.plot([270, CW - 60], [yf(v)] * 2, color="#eeeeee" if v > 0.4 else "#9a9a9a", lw=1.4 if v > 0.4 else 2,
                  zorder=1)
        txt(c, 262, yf(v), f"{v:.1f}", fs=17, ha="right", color="#9a9a9a")
    c.ax.plot([270, CW - 60], [yf(HUMAN)] * 2, color=MUTED, lw=2.4, ls=(0, (6, 4)), zorder=2)
    txt(c, XC[0] - COL_W / 2 + 20, yf(HUMAN) - 26, f"human-human agreement {HUMAN:.2f}: the ceiling", fs=20,
        ha="left", color=MUTED)

    for k in range(5):
        on = k < n
        hot = k == cur
        name_col = INK if (hot or f == 6) else ("#8a8a8a" if on else "#d0d0d0")
        txt(c, XC[k], Y_NAME, RUNGS[k], fs=28, color=name_col, fam=BF if hot else "cmr10")
        if not on:
            continue
        tcol = INK if (hot or f == 6) else "#8a8a8a"           # earlier rungs recede
        icon(c, k, True, tcol)
        # F1 bar
        bw = 170
        if F1[k] is not None:
            col = BLUE if k == 3 else "#c4c4c4"
            c.ax.add_patch(Rectangle((XC[k] - bw / 2, yf(F1[k])), bw, Y_BASE - yf(F1[k]), fc=col, ec="none", zorder=3))
            txt(c, XC[k], yf(F1[k]) + 30, f"{F1[k]:.2f}", fs=23, color="white" if k == 3 else INK)
            if k == 1:                                                # + structured output
                c.ax.add_patch(Rectangle((XC[k] - bw / 2, yf(F1_STRUCT)), bw, yf(F1[k]) - yf(F1_STRUCT),
                                         fc="white", ec="#9a9a9a", lw=1.8, ls=(0, (3, 2)), zorder=3))
                txt(c, XC[k] + bw / 2 + 14, yf(F1_STRUCT) - 2, f"{F1_STRUCT:.2f} with\nstructured\noutput", fs=18,
                    ha="left", va="top", color=MUTED, linespacing=1.2)
        elif k == 2:
            txt(c, XC[k], (yf(0.55)), "no bar: retrieval does\nnot teach the task", fs=20, color=MUTED,
                linespacing=1.3)
        else:
            txt(c, XC[k], (yf(0.6)), "about the same\nas LoRA on most tasks", fs=20, color=MUTED, linespacing=1.3)
        for y, rows in ((Y_LAB, LABELS), (Y_CMP, COMPUTE), (Y_MOVE, MOVE_ON)):
            txt(c, XC[k], y, rows[k], fs=21, linespacing=1.3, color=tcol)

    if f == 6:                                                        # climb only when measured
        arr(c, (XC[0] + 100, yf(F1[0]) - 20), (XC[1] - 100, yf(F1[1]) - 20), color=INK, lw=3.6, head=28,
            rad=-0.2, z=6)
        arr(c, (XC[1] + 70, yf(0.78)), (XC[3] - 100, yf(0.845)), color=INK, lw=3.6, head=28, rad=-0.06, z=6)
        txt(c, CW / 2, Y_MOVE + 120, "measure the rung you are on; climb only when it falls short", fs=25,
            color=INK, fam=BF)

    progress(c, f - 1, RUNGS + ["climb when measured"], CW, CH, w=400, fs=16)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(1, 7)), 2400, hold=5000)
