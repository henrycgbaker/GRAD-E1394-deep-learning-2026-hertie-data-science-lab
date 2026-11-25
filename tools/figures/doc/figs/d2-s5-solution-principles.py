"""d2-s5-solution-principles: the three ideas a sequence model needs, one small panel each, no equations
(S5, "The Solution? Read in order, reuse, remember").
  -1  read in order: the tokens are taken one at a time, left to right (two read, one being read, two to come);
      below, a longer sequence is the same procedure with more steps (any T)
  -2  + reuse: Day 1's kernel slides over an image with the same weights at every position (ochre window, as in
      s4-kernel-slide); the sequence gets the same update box at every step (W_xh blue, W_hh terracotta icons)
  -3  + remember: a state of 4 numbers passed along from h_0 to h_5; its shades are the real states of
      d2-s5-rnn-hidden-state-run (imported), on that figure's plum-white-sage scale
Panels are PW wide with GAP between them (separators centred in the gaps).
d2-s5-solution-principles.gif plays them; d2-s5-solution-principles.png = frame 3.
build.py does not see the import of d2-s5-rnn-hidden-state-run.py (a hyphenated script loaded by path): rebuild this
one too after changing that script.
C3 style (c3_style.py): the states in -3 are c3 data blocks (square cells, greyscale light shading on a fixed
-1..1 scale, blank). The read and reuse panels (chips, the Day 1 image, the update icons) are unchanged."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon
from c3_style import block as c3block
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, W, rbox, arr, snap, write_gif, BLUE, TERRA, OCHRE,
                          SENT)

_spec = importlib.util.spec_from_file_location("hsr", Path(__file__).with_name("d2-s5-rnn-hidden-state-run.py"))
HSR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HSR)                     # no drawing on import (__main__ guard)

NAME = "d2-s5-solution-principles"
GAP = 170                                         # space between panels, so they line up with the slide's 3 columns
PW = 800                                          # panel width
PX = [0, PW + GAP, 2 * (PW + GAP)]                # panel left edges
CW, CH = 3 * PW + 2 * GAP, 820
Y_TITLE = 70
FS_T = 38
PALE = "#c8c8c8"


def measure(words, fs):
    c = Canvas(1000, 400)
    r = c.fig.canvas.get_renderer()
    out = [c.ax.text(0, 0, W(w), fontsize=fs).get_window_extent(r).width for w in words]
    plt.close(c.fig)
    return out


FS_W = 25
WW = measure(SENT, FS_W)


def chips(x0, y, state):
    """Word chips from x0; state(i) in 'done', 'now', 'next'. Returns the chip centres."""
    xs, x = [], x0
    for i, (w, ww) in enumerate(zip(SENT, WW)):
        bw = ww + 26
        xs.append(x + bw / 2)
        x += bw + 10
    return xs


def title(c, p, s):
    c.text(PX[p] + PW / 2, Y_TITLE, W(s, bf=True), fs=FS_T)


def panel_read(c):
    p0 = PX[0]
    title(c, 0, "read in order")
    bws = [ww + 26 for ww in WW]
    x0 = p0 + (PW - (sum(bws) + 10 * 4)) / 2
    xs = chips(x0, 0, None)
    y = 250
    for i, (w, xc, bw) in enumerate(zip(SENT, xs, bws)):
        st = "done" if i < 2 else ("now" if i == 2 else "next")
        rbox(c, xc, y, bw, 66, W(w), ec=INK if st == "now" else ("#8a8a8a" if st == "done" else "#d0d0d0"),
             lw=4.4 if st == "now" else 2.2, fs=FS_W, r=10, color=INK if st != "next" else "#b0b0b0",
             fc="#ececec" if st == "done" else "white")
        c.text(xc, y - 66, rf"${i + 1}$", fs=24, color=INK if st != "next" else "#b8b8b8")
    for i in range(4):
        col = "#8a8a8a" if i < 2 else "#d0d0d0"
        arr(c, (xs[i] + 22, y - 66), (xs[i + 1] - 22, y - 66), color=col, lw=2.6, head=18)
    # the reading head under the current word
    c.ax.add_patch(Polygon([(xs[2] - 22, y + 82), (xs[2] + 22, y + 82), (xs[2], y + 48)], closed=True, fc=INK,
                           ec="none", zorder=5))
    c.text(xs[2], y + 118, W("one at a time"), fs=27, color=DARK)
    # a longer sequence: the same procedure, more steps
    y2, n, s = 560, 26, 25
    xl = p0 + (PW - n * s) / 2 - 40
    for k in range(n):
        st = "done" if k < 17 else ("now" if k == 17 else "next")
        c.ax.add_patch(Rectangle((xl + k * s + 2, y2 - 26), s - 5, 52,
                                 fc={"done": "#bdbdbd", "now": "#555555", "next": "#f0f0f0"}[st],
                                 ec="#9a9a9a" if st != "next" else "#dddddd", lw=1.2, zorder=3))
    c.text(xl + n * s + 22, y2, r"$\cdots$", fs=26, color=DARK, ha="left")
    xh = xl + 17 * s + s / 2 - 1
    c.ax.add_patch(Polygon([(xh - 18, y2 + 62), (xh + 18, y2 + 62), (xh, y2 + 34)], closed=True, fc=INK,
                           ec="none", zorder=5))
    c.text(p0 + PW / 2, y2 + 122, W("any length: just more steps"), fs=27, color=DARK)


def update_box(c, x, y, w=92, h=92, faded=False):
    rbox(c, x, y, w, h, None, ec=INK if not faded else "#bbbbbb", lw=3.4, r=14, z=4)
    for k, col in enumerate((BLUE, TERRA)):
        c.ax.add_patch(Rectangle((x - 30 + k * 34, y - 16), 26, 32, fc=col, ec="none", zorder=6))


def panel_reuse(c):
    p0 = PX[1]
    title(c, 1, "reuse")
    # Day 1: an image, one kernel at every position
    g, n = 42, 6
    gx, gy = p0 + 40, 150
    img = np.zeros((n, n))
    img[:, 1] = 1
    img[3, 3:] = 1
    for i in range(n):
        for j in range(n):
            c.ax.add_patch(Rectangle((gx + j * g, gy + i * g), g, g, fc="white" if img[i, j] else "#222222",
                                     ec="#9aa3ad", lw=1.2, zorder=2))
    for (i, j), ls in (((0, 0), "--"), ((2, 3), "-")):
        c.ax.add_patch(Rectangle((gx + j * g, gy + i * g), 3 * g, 3 * g, fc="none", ec=OCHRE, lw=5, ls=ls,
                                 zorder=5))
    c.text(gx + n * g + 40, gy + 85, W("Day 1: one kernel,"), fs=26, color=DARK, ha="left")
    c.text(gx + n * g + 40, gy + 140, W("every position"), fs=26, color=DARK, ha="left")
    # Day 2: one update, every step
    y, dx = 560, 128
    x0 = p0 + PW / 2 - 2 * dx
    for t in range(5):
        x = x0 + t * dx
        update_box(c, x, y)
        c.text(x, y + 100, rf"$x_{t + 1}$", fs=28, color=DARK)
        arr(c, (x, y + 70), (x, y + 50), color="#9a9a9a", lw=2.4, head=16)
        if t < 4:
            arr(c, (x + 48, y), (x + dx - 50, y), color=TERRA, lw=3.2, head=20)
    c.text(p0 + PW / 2, y - 95, W("Day 2: one update, every step"), fs=27, color=DARK)


def panel_remember(c):
    p0 = PX[2]
    title(c, 2, "remember")
    s = sw = 66                                   # C3: square cells
    dx = 128
    y0 = 250
    x0 = p0 + PW / 2 - 2.5 * dx
    for t in range(6):
        x = x0 + t * dx
        c3block(c, x - sw / 2, y0, np.asarray(HSR.HS[t])[:, None], S=s, scale=1.0, z=3)
        if t == 5:
            c.ax.add_patch(Rectangle((x - sw / 2, y0), sw, 4 * s, fc="none", ec=INK, lw=4, zorder=6))
        c.text(x, y0 - 40, rf"$h_{t}$", fs=28)
        if t:
            arr(c, (x - dx + sw / 2 + 6, y0 + 2 * s), (x - sw / 2 - 8, y0 + 2 * s), color=TERRA, lw=3.6, head=22)
            c.text(x, y0 + 4 * s + 66, rf"$x_{t}$", fs=28, color=DARK)
            arr(c, (x, y0 + 4 * s + 34), (x, y0 + 4 * s + 8), color="#9a9a9a", lw=2.4, head=16)
    xa, xb = x0 + dx - sw / 2, x0 + 5 * dx + sw / 2
    yb = y0 + 4 * s + 118
    c.ax.plot([xa, xa, xb, xb], [yb, yb + 16, yb + 16, yb], color=INK, lw=2.4, zorder=4)
    c.text((xa + xb) / 2, yb + 66, W("all read so far ") + r"$\to\ h_5$", fs=27, color=DARK)


def draw(k):
    c = Canvas(CW, CH)
    panel_read(c)
    if k >= 2:
        panel_reuse(c)
    if k >= 3:
        panel_remember(c)
    for x in (PX[1], PX[2]):
        if (x == PX[1] and k >= 2) or (x == PX[2] and k >= 3):
            xs = x - GAP / 2                       # the separator in the middle of the gap
            c.ax.plot([xs, xs], [40, CH - 40], color="#e2e2e2", lw=2, zorder=0)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3)]
    draw(3).save(NAME, OUT)
    write_gif(frames, [2400, 2400, 4500], f"{NAME}.gif")
    print(NAME, "states", [list(h) for h in HSR.HS])
