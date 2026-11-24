"""S10 LLMs in use: the decision. Five options, one question: what is the model missing?

A table-figure: one row per option (prompt; embed + classical model; fine-tune a small encoder; retrieve;
fine-tune an LLM), with what it changes (mini glyphs in the grammar of d2-s7-llm-adaptation-ladder: an input box
next to a weight grid; frozen weights grey, trained weights BLUE, retrieved passages OCHRE, LoRA's thin A and B),
what it needs (labels, compute) and what it fixes (the author's three gaps: the task format, the knowledge,
consistency at scale). The requirements are the session text's (outline A3); no cost figures.

Retrieval sits BESIDE the accuracy ladder (it adds knowledge; it is not a step up), so its row is set apart:
the four ladder rows (prompt, embed + classical, small encoder, fine-tune an LLM) stand together and the
retrieval row sits below a gap, in its own ochre panel. Frame numbering keeps the option order of the session
text (frame 4 introduces retrieval in its panel; frame 5 fills the fourth ladder row).

The last frame revisits the table for the running example (manifesto sentences into seven domains): the model
lacks the task, not facts, so the path is prompt, measured on dev, falls short, fine-tune (an encoder or LoRA);
the retrieval row is struck.

Main frames: 1-5 one row each (the row under discussion banded)  6 revisited: the path ticked, retrieval struck.
Alt (d2-s9-decision-table-alt): the five options placed on two axes, what changes (prompt -> context -> a new
head -> a few weights -> all weights) against how many labels it needs; 1 the placement  2 the running example's
path. Outputs: d2-s9-decision-table-1.png ... -6.png, .gif, static .png/.svg (= last frame); same for -alt."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle, Circle
from d2_s9_frames import render_cropped
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, BLUE, TERRA, SAGE, GHOST, BF, txt, rbox, arr, progress,
                              render, tint)

NAME = "d2-s9-decision-table"
OPTS = ["prompt", "embed +\nclassical model", "fine-tune a\nsmall encoder", "retrieve", "fine-tune\nan LLM"]
SUB = ["zero- or few-shot", "recalled from S8", "recalled from S8", "RAG", "LoRA, or full"]
CHANGES = ["the prompt", "no LLM weight:\na small model\non its vectors", "every weight\nof a small model",
           "the context", "a few weights\n(LoRA) or all"]
LABELS = ["0 to 10\nexamples", "hundreds", "hundreds to\nthousands", "none; needs\ndocuments", "hundreds to\nthousands"]
COMPUTE = ["none to train", "a CPU", "one GPU", "an index", "one or more\nGPUs"]
FIXES = ["the task format", "consistency\nat scale", "the task,\nat scale", "the knowledge", "the task,\nat scale"]

CW, CH = 3060, 1640
YH, Y0, RH = 205, 250, 215             # header, first row top, row height
GAP = 95                               # the space that sets the retrieval row apart from the ladder
SLOT = {0: 0, 1: 1, 2: 2, 4: 3, 3: 4}  # option -> row slot: the ladder rows 0-3, retrieval below the gap
RAG_TOP = Y0 + 4 * RH + GAP            # top of the retrieval row
XO, XG, XC, XL, XP, XF, XR = 130, 590, 1080, 1520, 1880, 2200, 2560
XEND = XR - 20                         # right end of the table rules
STEPS = ["prompt", "embed + classical", "small encoder", "retrieve", "fine-tune an LLM", "revisited"]
S = 18                                 # weight-cell size


def ytop(k):
    return Y0 + SLOT[k] * RH + (GAP if k == 3 else 0)


def ymid(k):
    return ytop(k) + RH / 2


def text_lines(c, x0, y0, n, w, col, dy=22, lw=5):
    for j in range(n):
        c.ax.plot([x0, x0 + w * (0.95 if j % 2 == 0 else 0.7)], [y0 + j * dy] * 2, color=col, lw=lw,
                  solid_capstyle="round", zorder=5)


def grid(c, x0, y0, n, trained, on=True):
    for i in range(n):
        for j in range(n):
            fc = tint(BLUE, 0.75 if on else 0.35) if trained else ("#d9d9d9" if on else "#efefef")
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc, ec="white", lw=1.4, zorder=3))
    ec = (BLUE if trained else "#8a8a8a") if on else "#d0d0d0"
    c.ax.add_patch(Rectangle((x0, y0), n * S, n * S, fc="none", ec=ec, lw=3.0 if trained else 2.0, zorder=4))


def glyph(c, k, on=True):
    """What changes: input box (left) feeding the weight grid (right)."""
    y = ymid(k)
    col = (lambda s: s) if on else (lambda s: tint(s, 0.35) if s.startswith("#") and len(s) == 7 else s)  # noqa
    ix, iw, ih = XG, 150, 112
    hot_in = k in (0, 3)
    rbox(c, ix, y - ih / 2, iw, ih, ec=col(INK if hot_in else "#9a9a9a"), fc="white", lw=3.6 if hot_in else 2.2,
         r=9)
    text_lines(c, ix + 18, y - ih / 2 + 22, 1, 105, col("#555555"))
    if k == 0:
        text_lines(c, ix + 18, y - ih / 2 + 50, 3, 100, col(INK), dy=20, lw=4.4)
    if k == 3:
        for j in range(2):
            rbox(c, ix + 14, y - ih / 2 + 42 + j * 34, iw - 28, 28, ec=col(OCHRE), fc=tint(OCHRE, 0.22), lw=2, r=5)
    arr(c, (ix + iw + 8, y), (ix + iw + 46, y), color=col("#9a9a9a"), lw=2.6, head=16)
    gx = ix + iw + 56
    if k == 2:                                                  # a smaller model, every weight trained
        grid(c, gx + S, y - 2 * S, 4, True, on)
    else:
        grid(c, gx, y - 3 * S, 6, k == -1, on)
    if k == 1:                                                  # vectors out, into a small separate model
        arr(c, (gx + 6 * S + 8, y), (gx + 6 * S + 50, y), color=col("#9a9a9a"), lw=2.6, head=16)
        cx = gx + 6 * S + 92
        c.ax.add_patch(Circle((cx, y), 36, fc=tint(BLUE, 0.3), ec=col(BLUE), lw=3, zorder=4))
        txt(c, cx, y, "LR", fs=21, color=col(INK))
    if k == 4:                                                  # LoRA: A (d x r) and B (r x d), trained
        ax0 = gx + 6 * S + 12
        for i in range(6):
            c.ax.add_patch(Rectangle((ax0, y - 3 * S + i * S), S, S, fc=tint(BLUE, 0.75), ec="white", lw=1.4,
                                     zorder=3))
        c.ax.add_patch(Rectangle((ax0, y - 3 * S), S, 6 * S, fc="none", ec=col(BLUE), lw=2.6, zorder=4))
        bx0 = ax0 + S + 10
        for j in range(6):
            c.ax.add_patch(Rectangle((bx0 + j * S, y - 3 * S), S, S, fc=tint(BLUE, 0.75), ec="white", lw=1.4,
                                     zorder=3))
        c.ax.add_patch(Rectangle((bx0, y - 3 * S), 6 * S, S, fc="none", ec=col(BLUE), lw=2.6, zorder=4))
        txt(c, ax0 + S + 12, y + 2 * S, r"$A$", fs=21, color=col(BLUE), ha="left")
        txt(c, bx0 + 3 * S, y - 3 * S + S + 22, r"$B$", fs=21, color=col(BLUE))


def row(c, k, cur, rev):
    y = ymid(k)
    if k == cur:
        c.ax.add_patch(Rectangle((XO - 30, ytop(k) + 6), XEND - XO + 30, RH - 12,
                                 fc="#f3f3f3" if k != 3 else tint(OCHRE, 0.16), ec="none", zorder=0))
    txt(c, XO, y + 2, OPTS[k], fs=27, ha="left", va="bottom", fam=BF, linespacing=1.15)
    txt(c, XO, y + 16, SUB[k], fs=21, ha="left", va="top", color=MUTED)
    glyph(c, k)
    txt(c, XC, y, CHANGES[k], fs=23, ha="left", linespacing=1.3)
    txt(c, XL, y, LABELS[k], fs=23, ha="left", linespacing=1.3)
    txt(c, XP, y, COMPUTE[k], fs=23, ha="left", color="#555555", linespacing=1.3)
    txt(c, XF, y, FIXES[k], fs=25, ha="left", linespacing=1.3)


def tick(c, x, y, col=SAGE, s=26):
    c.ax.plot([x - s, x - s * 0.3, x + s], [y, y + s * 0.7, y - s * 0.8], color=col, lw=6, zorder=8,
              solid_capstyle="round", solid_joinstyle="round")


def revisit(c):
    txt(c, XR + 20, YH, "manifesto coding", fs=24, ha="left", color=INK)
    for k, lab in [(0, "measure on dev:\nfalls short"), (2, "fine-tune\nan encoder"), (4, "or fine-tune\nwith LoRA")]:
        tick(c, XR + 50, ymid(k))
        txt(c, XR + 100, ymid(k), lab, fs=23, ha="left", color=INK, linespacing=1.25)
    xa = 60
    arr(c, (xa, ymid(0) + 30), (xa, ymid(2) - 14), color=SAGE, lw=4, head=24)
    arr(c, (xa, ymid(2) + 30), (xa, ymid(4) - 14), color=SAGE, lw=4, head=24, ls=(0, (5, 4)))
    for k in (0, 2, 4):
        c.ax.add_patch(Circle((xa, ymid(k)), 12, fc=SAGE, ec="none", zorder=6))
    y = ymid(3)                                        # retrieval struck: the model lacks the task, not facts
    c.ax.plot([XO - 20, XEND], [y, y], color=TERRA, lw=4.4, zorder=9)
    txt(c, XR + 20, y, "lacks the task,\nnot facts", fs=23, ha="left", color=TERRA, linespacing=1.25)


def draw(f, shade=True):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    for x, s in [(XO, "option"), (XG, "what changes"), (XL, "labels"), (XP, "compute"), (XF, "what it fixes")]:
        txt(c, x, YH, s, fs=24, ha="left", color=MUTED)
    c.ax.plot([XO - 30, XEND], [Y0 - 2, Y0 - 2], color="#cfcfcf", lw=2, zorder=1)
    n = min(f, 5)
    cur = f - 1 if f <= 5 and shade else None
    # retrieval's own panel, below the ladder rows: beside the ladder, not a step on it
    rbox(c, XO - 50, RAG_TOP - 8, XEND - XO + 70, RH + 16, ec=tint(OCHRE, 0.75 if n >= 4 else 0.3),
         fc=tint(OCHRE, 0.06) if n >= 4 else "white", lw=2.6, r=18, z=0, ls="-" if n >= 4 else (0, (5, 4)))
    if n < 4:                                       # its place is kept, visibly empty, until its click
        txt(c, (XO + XEND) / 2, RAG_TOP + RH / 2, "???", fs=30, color="#c8c8c8")
    for k in range(n):
        row(c, k, cur, f == 6)
        if k != 3:
            c.ax.plot([XO - 30, XEND], [ytop(k) + RH] * 2, color="#ececec", lw=1.6, zorder=1)
    if f == 6:
        revisit(c)
    return c


def draw_locator(rows):
    """Part locator: the whole table, with the rows this part is about in full and the rest faded."""
    c = draw(5, shade=False)
    for k in range(5):
        if k not in rows:
            c.ax.add_patch(Rectangle((XO - 60, ytop(k) + 4), XEND - XO + 90, RH - 8, fc="white", ec="none",
                                     alpha=0.78, zorder=20))
    return c


# ---------------------------------------------------------------- alt: two axes
ACW, ACH = 2600, 1420
XS = ["the prompt", "the context", "a new head", "a few weights", "all weights"]
YS = ["none", "0 to 10", "hundreds", "thousands"]
GX0, GX1, GY0, GY1 = 420, 2500, 1170, 280       # plot area: x left->right, y bottom->top


def gx(i):
    return GX0 + (i + 0.5) * (GX1 - GX0) / 5


def gy(j):
    return GY0 - (j + 0.5) * (GY0 - GY1) / 4


# option: x index (what changes), y index (labels, ordinal), half-width in columns, colour
PLACE = [("prompt", 0, 1, 0.45, INK), ("retrieve", 1, 0, 0.45, OCHRE), ("embed +\nclassical model", 2, 2, 0.45, BLUE),
         ("fine-tune an LLM:  LoRA ... full", 3.55, 3.1, 0.95, BLUE), ("fine-tune a\nsmall encoder", 4, 2.05, 0.45, BLUE)]


def draw_alt(f):
    c = Canvas(ACW, ACH)
    c.fig.canvas.draw()
    txt(c, 40, 70, "the options on two axes: what changes, and the labels it needs", fs=34, ha="left")
    for i, s in enumerate(XS):
        txt(c, gx(i), GY0 + 50, s, fs=25, color=INK)
        c.ax.plot([gx(i)] * 2, [GY1 - 40, GY0], color="#efefef", lw=1.6, zorder=0)
    for j, s in enumerate(YS):
        txt(c, GX0 - 30, gy(j), s, fs=25, ha="right", color=INK)
        c.ax.plot([GX0, GX1], [gy(j)] * 2, color="#efefef", lw=1.6, zorder=0)
    arr(c, (GX0, GY0), (GX1 + 40, GY0), color="#555555", lw=2.6, head=22)
    arr(c, (GX0, GY0), (GX0, GY1 - 70), color="#555555", lw=2.6, head=22)
    txt(c, (GX0 + GX1) / 2, GY0 + 115, "what changes: further right, more of the model is trained", fs=24,
        color=MUTED)
    txt(c, 60, GY1 - 100, "hand labels", fs=25, ha="left", color=MUTED)
    colw = (GX1 - GX0) / 5
    for name, i, j, hw, col in PLACE:
        x, y = gx(i), gy(j)
        rbox(c, x - hw * colw, y - 58, 2 * hw * colw, 116, ec=col, fc=tint(col, 0.14) if col != INK else "white",
             lw=3.6, r=14, z=4)
        txt(c, x, y, name, fs=25, color=INK, linespacing=1.2)
    if f >= 2:
        hw = 0.45 * colw
        c.ax.plot([gx(1) - hw, gx(1) + hw], [gy(0) - 58, gy(0) + 58], color=TERRA, lw=4, zorder=6)
        txt(c, gx(1) + hw + 30, gy(0), "lacks the task, not facts", fs=24, ha="left", color=TERRA)
        # the fine-tune options as one target, reached from the prompt once dev says it falls short
        x0, x1 = gx(3) - 0.46 * colw, gx(4) + 0.54 * colw
        rbox(c, x0, gy(3.1) - 80, x1 - x0, gy(2.05) - gy(3.1) + 160, ec=SAGE, fc="none", lw=3.4, r=20, z=3,
             ls=(0, (6, 4)))
        arr(c, (gx(0) + 0.2 * colw, gy(1) - 60), (x0 - 10, gy(3.0)), color=SAGE, lw=5, head=30, rad=-0.25, z=6)
        txt(c, gx(1) - 0.2 * colw, gy(3.05), "measure on dev;\nfalls short", fs=24, color=INK, linespacing=1.2)
    return c


if __name__ == "__main__":
    render_cropped(NAME, draw, [1, 2, 3, 4, 5, 6], [2600] * 5 + [4000], hold=5000, groups=[[1, 2, 3, 4, 5, 6]])
    # part locators (B prompt; D retrieve; E the fine-tune rows), on the canvas of frames 1-5
    render_cropped(NAME + "-loc", draw_locator, [(0,), (3,), (2, 4)], 2600, hold=2600)
    render(NAME + "-alt", draw_alt, [1, 2], 3000, hold=5000)
