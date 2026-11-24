"""d2-s7-four-gaps: what one attention layer cannot do yet, and the fix the block adds, one icon per row.
  1  one notion of "relevant" (one W^Q, W^K: one heat map)          -> multi-head attention (several maps, side by side)
  2  a weighted average: no non-linearity (a straight line)         -> an MLP on every token (a small network, a bent curve)
  3  deep stacks are hard to train (the gradient fades going down)  -> residual stream + layer norm (a straight highway)
  4  order-blind ("dog bites man" = "man bites dog" as a set)       -> position vectors (+ P_1, P_2, P_3)
Icons only, no numbers: the heat maps are hand-drawn patterns (illustrative), not computed attention weights.
Frames (one canvas, one row per click as on the slide): -1 .. -4; the full figure is -4.
  -alt   the same eight icons as a 2 x 2 grid (gap -> fix in each quadrant), for a slide without the table.
Colours (S6 grammar): the gaps (left) all grey; the fixes in their concept colours: attention PLUM, FFN BLUE;
the residual stream and position vectors dark grey (no extra hue). In row 3 each bar of the stack is one block:
its attention sub-layer (plum) and its FFN sub-layer (sage). The '=' of row 4 sits between the two sentences."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, LIGHT, C_ATT, C_MLP, C_P, C_RES, tint, W, T, rbox, arr, line, plus, \
    snap, write_gif

GREY = "#8a8a8a"
PAT = {"one": np.array([[.2, .5, .2, .1], [.6, .2, .1, .1], [.1, .2, .3, .4], [.2, .1, .5, .2]]),
       "diag": np.eye(4) * .8 + .05,
       "prev": np.eye(4, k=-1) * .8 + np.diag([.8, 0, 0, 0]) + .05,
       "first": np.c_[np.full(4, .85), np.full((4, 3), .08)]}


def heat(c, x0, y0, s, pat, col, ec=None, z=4):
    for i in range(4):
        for j in range(4):
            c.ax.add_patch(Rectangle((x0 + j * s, y0 + i * s), s, s, fc=tint(col, .1 + .85 * pat[i, j]), ec="white",
                                     lw=2.5, zorder=z))
    c.ax.add_patch(Rectangle((x0, y0), 4 * s, 4 * s, fc="none", ec=ec or col, lw=3, zorder=z + 1))


# ---------------------------------------------------------------- the eight icons, centred on (cx, cy)
def gap_relevant(c, cx, cy):
    heat(c, cx - 104, cy - 104, 52, PAT["one"], GREY)


def fix_heads(c, cx, cy):
    s = 40
    for k, p in enumerate(("first", "prev", "diag")):          # back to front
        dx, dy = (2 - k) * 52, -(2 - k) * 44
        x0, y0 = cx - 120 + dx - 40, cy - 40 + dy + 10
        c.ax.add_patch(Rectangle((x0 - 6, y0 - 6), 4 * s + 12, 4 * s + 12, fc="white", ec="none", zorder=4 + 3 * k))
        heat(c, x0, y0, s, PAT[p], C_ATT, z=5 + 3 * k)


def axes(c, cx, cy, w=200, h=170, color=GREY):
    arr(c, (cx - w / 2, cy + h / 2), (cx + w / 2, cy + h / 2), color=color, lw=2.6, head=16)
    arr(c, (cx - w / 2, cy + h / 2), (cx - w / 2, cy - h / 2), color=color, lw=2.6, head=16)


def gap_linear(c, cx, cy):
    axes(c, cx, cy)
    c.ax.plot([cx - 90, cx + 85], [cy + 70, cy - 70], color=GREY, lw=6, solid_capstyle="round", zorder=4)


def fix_mlp(c, cx, cy):
    # a tiny network 2 -> 4 -> 2 on the left, the bent curve (GELU) on the right
    xs, r = (cx - 190, cx - 120, cx - 50), 13
    ys = {0: (cy - 40, cy + 40), 1: (cy - 96, cy - 32, cy + 32, cy + 96), 2: (cy - 40, cy + 40)}
    for a in range(2):
        for y0 in ys[a]:
            for y1 in ys[a + 1]:
                line(c, (xs[a], y0), (xs[a + 1], y1), color=tint(C_MLP, .7), lw=2, z=3)
    for a in range(3):
        for y in ys[a]:
            c.ax.add_patch(Circle((xs[a], y), r, fc=tint(C_MLP, .35) if a == 1 else "white", ec=C_MLP if a == 1 else
                                  DARK, lw=2.6, zorder=5))
    ax, w, h = cx + 100, 170, 170
    axes(c, ax, cy, w, h, color=GREY)
    t = np.linspace(-3, 2.2, 120)
    g = t * 0.5 * (1 + np.tanh(0.7978845608 * (t + 0.044715 * t ** 3)))       # GELU
    px = ax - w / 2 + 8 + (t + 3) / 5.2 * (w - 20)
    py = cy + h / 2 - 50 - g * 50
    c.ax.plot(px, py, color=C_MLP, lw=6, solid_capstyle="round", zorder=5)


def stack(c, x0, cy, grey=False):
    """Five blocks, one per row: each an attention sub-layer (left) and an FFN sub-layer (right)."""
    ys = [cy - 115 + k * 48 for k in range(5)]
    for y in ys:
        c.ax.add_patch(Rectangle((x0, y), 80, 34, fc="#d4d4d4" if grey else tint(C_ATT, .45), ec="white", lw=2,
                                 zorder=4))
        c.ax.add_patch(Rectangle((x0 + 80, y), 80, 34, fc="#e4e4e4" if grey else tint(C_MLP, .45), ec="white", lw=2,
                                 zorder=4))
    return ys


def gap_deep(c, cx, cy):
    ys = stack(c, cx - 120, cy, grey=True)
    # the gradient going down: thinner and paler at every block
    for k in range(5):
        lw = 9 - 1.9 * k
        col = tint(DARK, 1 - .19 * k)
        y0, y1 = ys[k] - 6, ys[k] + 40
        if k < 4:
            line(c, (cx + 90, y0), (cx + 90, y1), color=col, lw=lw, z=4)
        else:
            arr(c, (cx + 90, y0), (cx + 90, y1 + 8), color=col, lw=max(lw, 1.2), head=14, z=4)


def fix_residual(c, cx, cy):
    xs = cx - 150                                               # the stream, a straight line on the left
    ys = stack(c, cx - 60, cy)
    for y in ys:
        line(c, (xs, y + 17), (cx - 60, y + 17), color=C_RES, lw=3.4, z=3)
        plus(c, xs, y + 17, r=11, color=C_RES, lw=2.4, z=6)
    arr(c, (xs, ys[0] - 30), (xs, ys[-1] + 60), color=C_RES, lw=8, head=26, z=4)
    # layer norm: a short bar of equal height at each branch's entry
    for y in ys:
        c.ax.add_patch(Rectangle((cx - 104, y + 4), 18, 26, fc=tint(DARK, .25), ec=DARK, lw=1.6, zorder=5))


def chips(c, words, x0, y, color=INK, ec="#9a9a9a", fs=25, w=118, gap=10):
    for k, wd in enumerate(words):
        rbox(c, x0 + k * (w + gap) + w / 2, y, w, 52, ec=ec, fc="#f1f1f1", lw=2.2, r=8)
        c.text(x0 + k * (w + gap) + w / 2, y, rf"$\mathit{{{wd}}}$", fs=fs, color=color)


def gap_order(c, cx, cy):
    x0 = cx - 210
    chips(c, ["dog", "bites", "man"], x0, cy - 66)
    chips(c, ["man", "bites", "dog"], x0, cy + 66)
    c.text(x0 + 1.5 * 128 - 5, cy + 2, r"$=$", fs=36, color=DARK)     # between the two rows, centred on them


def fix_position(c, cx, cy):
    x0 = cx - 210
    chips(c, ["man", "bites", "dog"], x0, cy - 62)
    for k in range(3):
        xc = x0 + k * 128 + 59
        plus(c, xc, cy + 2, r=16, color=DARK, lw=2.4)
        rbox(c, xc, cy + 68, 118, 52, ec=DARK, fc="#f1f1f1", lw=3.2, r=8)
        c.text(xc, cy + 68, rf"$P_{k + 1}$", fs=26, color=INK)


ROWS = [(["one notion", "of $relevant$"], gap_relevant, ["multi-head", "attention"], fix_heads, C_ATT),
        (["a weighted average:", "no non-linearity"], gap_linear, ["an FFN on", "every token"], fix_mlp, C_MLP),
        (["deep stacks are", "hard to train"], gap_deep, ["residual stream", "and layer norm"], fix_residual, DARK),
        (["order-blind: a set,", "not a sequence"], gap_order, ["position", "vectors"], fix_position, DARK)]


def label(c, x, cy, lines, color, fs=30, ha="left"):
    for m, s in enumerate(lines):
        c.text(x, cy + (m - (len(lines) - 1) / 2) * 60, T(s), fs=fs, ha=ha, color=color)


CW, CH = 2600, 1480
YR = [290, 630, 970, 1310]
XG, XGI, XFI, XF = 50, 880, 1520, 1790


def draw(k):
    c = Canvas(CW, CH)
    c.text(XG, 70, W("gap", bf=True), fs=32, ha="left")
    c.text(1300, 70, W("fix", bf=True), fs=32, ha="left")
    c.ax.plot([40, CW - 40], [120, 120], color="#bdbdbd", lw=2.4)
    for r, (gl, gi, fl, fi, col) in enumerate(ROWS[:k + 1]):
        cy = YR[r]
        if r:
            c.ax.plot([40, CW - 40], [cy - 170, cy - 170], color="#e2e2e2", lw=2)
        label(c, XG, cy, gl, DARK)
        gi(c, XGI, cy)
        arr(c, (1150, cy), (1260, cy), color="#6a6a6a", lw=4, head=26)
        fi(c, XFI, cy)
        label(c, XF + 34, cy, fl, INK, fs=31)
        c.ax.plot([XF, XF], [cy - 56, cy + 56], color=col, lw=9, solid_capstyle="butt")
    return c


def alt():
    """2 x 2: each quadrant a gap icon -> fix icon, the gap above, the fix below."""
    cw, ch = 2600, 1300
    c = Canvas(cw, ch)
    c.ax.plot([cw / 2, cw / 2], [40, ch - 40], color="#e2e2e2", lw=2.4)
    c.ax.plot([40, cw - 40], [ch / 2, ch / 2], color="#e2e2e2", lw=2.4)
    for r, (gl, gi, fl, fi, col) in enumerate(ROWS):
        qx, qy = (r % 2) * cw / 2, (r // 2) * ch / 2
        mx = qx + cw / 4
        c.text(mx, qy + 60, T(" ".join(gl)), fs=29, color=DARK)
        gi(c, qx + 330, qy + 320)
        arr(c, (mx - 40, qy + 320), (mx + 40, qy + 320), color="#6a6a6a", lw=4, head=24)
        fi(c, qx + cw / 2 - 330, qy + 320)
        c.text(mx, qy + 570, T(" ".join(fl)), fs=31, color=col if col != DARK else INK)
    return c


if __name__ == "__main__":
    name = "d2-s7-four-gaps"
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(4)]
    write_gif(frames, [2200, 2200, 2200, 4500], f"{name}.gif")
    draw(3).save(name, OUT)
    alt().save(f"{name}-alt", OUT)
