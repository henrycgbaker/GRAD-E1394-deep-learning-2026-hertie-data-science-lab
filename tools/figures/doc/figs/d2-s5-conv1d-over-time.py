"""S5 fold "convolutions over time": three panels on one time series, built panel by panel.
  1  ordinary 1-D kernel, k = 3, weights (2, 0, 1) on (x_{j-1}, x_j, x_{j+1}); x = (1, 3, 3, 0, 1, 2) as in the fold's
     worked example; outputs (5, 6, 7, 2). h_4 = 2*3 + 0*0 + 1*1 = 7 uses x_5: a FUTURE value.
  2  causal kernel: left-pad with k - 1 = 2 zeros, same weights on (x_{t-2}, x_{t-1}, x_t); outputs (1, 3, 5, 6, 7, 2).
     h_5 = 7 uses x_3, x_4, x_5: the same numbers, now read off at the present step, never the future.
  3  dilated causal stack, k = 2, dilation 1, 2, 4: the last output sees 1 + (2 - 1)(1 + 2 + 4) = 8 steps.
Frames d2-s5-conv1d-over-time-1..3.png (+ .gif); d2-s5-conv1d-over-time.png = frame 3.
Colours: data grey/black; the kernel (weights) blue; a future value ochre."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import os
import numpy as np
from PIL import Image
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
from d2_common import Canvas, OUT, BLUE, OCHRE, MUTED, EDGE, INK, GREY, tint

x = np.array([1, 3, 3, 0, 1, 2])
w = np.array([2, 0, 1])
h_ord = {j: int(w @ x[j - 2:j + 1]) for j in range(2, 6)}            # centred, valid: j = 2..5
xp = np.concatenate([[0, 0], x])                                     # causal: left-pad with k - 1 zeros
h_cau = {t: int(w @ xp[t - 1:t + 2]) for t in range(1, 7)}          # weights on x_{t-2}, x_{t-1}, x_t
assert list(h_ord.values()) == [5, 6, 7, 2] and list(h_cau.values()) == [1, 3, 5, 6, 7, 2]

S, GAP = 92, 112                                                     # cell size, cell pitch
XC = lambda j: 760 + (j - 1) * GAP                                   # centre of position j


def cellbox(c, j, y, val, ec=EDGE, fc="white", lw=3.0, ls="-", color=INK):
    c.ax.add_patch(Rectangle((XC(j) - S / 2, y - S / 2), S, S, fc=fc, ec=ec, lw=lw, ls=ls, zorder=3))
    c.text(XC(j), y, f"${val}$", fs=28, color=color, z=6)


def window(c, j0, j1, y):
    c.ax.add_patch(FancyBboxPatch((XC(j0) - S / 2 - 12, y - S / 2 - 12), XC(j1) - XC(j0) + S + 24, S + 24,
                                  boxstyle="round,pad=0,rounding_size=14", fc="none", ec=BLUE, lw=4.5, zorder=4))


def kernel_to(c, js, y_in, out_j, y_out):
    """The kernel as a strip of weight cells under the window, each wired to the output it makes."""
    yk, sk = y_in + S / 2 + 52, 54
    for j, wk in zip(js, w):
        c.ax.plot([XC(j), XC(out_j)], [yk + sk / 2, y_out - S / 2 - 4], color=BLUE, lw=2.6, zorder=2)
        c.ax.add_patch(Rectangle((XC(j) - sk / 2, yk - sk / 2), sk, sk, fc=tint(BLUE, 0.15), ec=BLUE, lw=2.6, zorder=3))
        c.text(XC(j), yk, rf"${wk}$", fs=22, color=BLUE, z=6)
    c.text(XC(js[0]) - sk / 2 - 16, yk, r"$w$", fs=24, color=BLUE, ha="right")


def panel_ordinary(c, y0):
    yi, yo = y0, y0 + 230
    c.text(40, yi - 70, r"$\mathrm{ordinary},\ k = 3$", fs=26, ha="left")
    c.text(XC(-1) - 90, yi, r"$x$", fs=28, ha="right")
    c.text(XC(-1) - 90, yo, r"$h$", fs=28, ha="right")
    for j in range(1, 7):
        c.text(XC(j), yi - S / 2 - 40, rf"${j}$", fs=20, color=MUTED)
        fut = j == 5
        cellbox(c, j, yi, x[j - 1], ec=OCHRE if fut else EDGE, lw=5 if fut else 3, fc=tint(OCHRE, 0.25) if fut else "white")
    c.text(XC(5), yi - S / 2 - 84, r"$\mathrm{future}$", fs=22, color=OCHRE)
    window(c, 3, 5, yi)
    kernel_to(c, [3, 4, 5], yi, 4, yo)
    for j, v in h_ord.items():
        hot = j == 4
        cellbox(c, j, yo, v, ec=EDGE if hot else GREY, lw=4 if hot else 2.4, color=INK if hot else GREY)


def panel_causal(c, y0):
    yi, yo = y0, y0 + 230
    c.text(40, yi - 70, r"$\mathrm{causal},\ k = 3$", fs=26, ha="left")
    c.text(XC(-1) - 90, yi, r"$x$", fs=28, ha="right")
    c.text(XC(-1) - 90, yo, r"$h$", fs=28, ha="right")
    for j in (-1, 0):
        cellbox(c, j, yi, 0, ec=GREY, ls=(0, (3, 3)), color=GREY)
    c.text((XC(-1) + XC(0)) / 2, yi - S / 2 - 40, r"$\mathrm{pad}$", fs=20, color=MUTED)
    for j in range(1, 7):
        c.text(XC(j), yi - S / 2 - 40, rf"${j}$", fs=20, color=MUTED)
        cellbox(c, j, yi, x[j - 1])
    window(c, 3, 5, yi)
    kernel_to(c, [3, 4, 5], yi, 5, yo)
    for t, v in h_cau.items():
        hot = t == 5
        cellbox(c, t, yo, v, ec=EDGE if hot else GREY, lw=4 if hot else 2.4, color=INK if hot else GREY)


def panel_dilated(c, y0):
    n, pitch, r = 12, 96, 20
    X = lambda t: XC(1) - 60 + (t - 1) * pitch
    rows = [("x", 0), ("d = 1", 1), ("d = 2", 2), ("d = 4", 4)]
    ys = [y0 + 420 - 135 * i for i in range(4)]                     # input at the bottom, data flows up
    c.text(40, ys[-1] - 75, r"$\mathrm{dilated\ causal},\ k = 2$", fs=26, ha="left")
    # which nodes feed the last output
    need = [set() for _ in rows]
    need[3] = {n}
    for i in (3, 2, 1):
        d = rows[i][1]
        need[i - 1] = {u for t in need[i] for u in (t, t - d) if u >= 1}
    lo = min(need[0])
    c.ax.add_patch(FancyBboxPatch((X(lo) - 40, ys[0] - 42), X(n) - X(lo) + 80, 84,
                                  boxstyle="round,pad=0,rounding_size=20", fc=tint(BLUE, 0.18), ec="none", zorder=0))
    c.text((X(lo) + X(n)) / 2, ys[0] + 72, rf"$\mathrm{{sees}}\ {len(need[0])}\ \mathrm{{steps}}$", fs=22, color=BLUE)
    for i in (1, 2, 3):
        d = rows[i][1]
        for t in range(1, n + 1):
            for u in (t, t - d):
                if u < 1:
                    continue
                hot = t in need[i] and u in need[i - 1]
                c.ax.plot([X(u), X(t)], [ys[i - 1] - r, ys[i] + r], color=BLUE if hot else "#dedede",
                          lw=3.4 if hot else 1.6, zorder=2 if hot else 1, solid_capstyle="round")
    for i, (lab, _) in enumerate(rows):
        c.text(X(1) - 70, ys[i], rf"${lab}$", fs=22, color=INK if i == 0 else MUTED, ha="right")
        for t in range(1, n + 1):
            hot = t in need[i]
            c.ax.add_patch(Circle((X(t), ys[i]), r, fc=INK if hot else "white", ec=INK if hot else GREY,
                                  lw=2.6, zorder=3))


def frame(k):
    c = Canvas(1880, 1750)
    panel_ordinary(c, 190)
    if k >= 2:
        panel_causal(c, 690)
    if k >= 3:
        panel_dilated(c, 1180)
    return c


stems = []
for k in (1, 2, 3):
    stems.append(f"d2-s5-conv1d-over-time-{k}")
    frame(k).save(stems[-1], OUT)
frame(3).save("d2-s5-conv1d-over-time", OUT)
ims = [Image.open(os.path.join(OUT, s + ".png")).convert("RGB") for s in stems]
ims = [im.resize((1300, round(1300 * im.height / im.width)), Image.LANCZOS) for im in ims]
ims[0].save(os.path.join(OUT, "d2-s5-conv1d-over-time.gif"), save_all=True, append_images=ims[1:],
            duration=[2500, 2500, 5000], loop=0, optimize=True)
