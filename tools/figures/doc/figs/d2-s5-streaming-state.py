"""d2-s5-streaming-state: why recurrence suits streams (S5, "Where recurrence is still the right tool").

A synthetic hourly load series (GW; daily and weekly cycle plus noise, seed 3), standardised as x = (load - 50) / 8,
read one reading at a time by a small RNN (d_x = 1, d_h = 4, weights drawn with seed 1, h_0 = 0):
h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h). Every number shown is computed here.

d2-s5-streaming-state-1..4 (+ .gif, .png = frame 4): reading t arrives, updates the one state in place, and is dropped.
  frames t = 1, 2, 3, 1000; the memory panel compares the state (always 4 numbers) with keeping every reading (t).
d2-s5-streaming-state-alt-1..3 (+ .gif, .png = frame 3): the same RNN with a linear readout x_hat_{t+1} = h_t W_hy + b_y
  fitted by least squares on hours 1-800 (test RMSE 1.4 GW against 1.9 GW for "same as last hour"). The last 48 hours
  before "now" (hours 900..947, then 948, 949), the one-step-ahead forecast as a hollow point; each frame the forecast
  hour arrives and the next forecast is made from the updated state.
Colours: readings and states grey/black, the state on the plum-white-sage scale of d2-s5-rnn-hidden-state-run;
W_xh blue, W_hh terracotta (the loop), the readout W_hy ochre.
C3 style (c3_style.py): the state h_t is a c3 data block (1 x 4 square cells, greyscale light shading on a fixed
-1..1 scale, blank cells: decision 3a). The cell node, the reading tape and the memory bars are unchanged."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, FancyArrowPatch
from c3_style import block as c3block
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, W, rbox, arr, snap, write_gif, BLUE, TERRA, OCHRE, PLUM,
                          SAGE)

NAME = "d2-s5-streaming-state"
# ---------------------------------------------------------------- data and the RNN
T = 1000
_t = np.arange(T + 2)
_rng = np.random.default_rng(3)
LOAD = np.round(50 + 8 * np.sin(2 * np.pi * (_t - 6) / 24) + 3 * np.sin(2 * np.pi * _t / 168)
                + _rng.normal(0, 0.8, T + 2), 1)
X = (LOAD - 50) / 8
_r = np.random.default_rng(1)
W_XH, W_HH, B_H = _r.normal(0, 1.0, 4), _r.normal(0, 0.5, (4, 4)), _r.normal(0, 0.1, 4)
H = [np.zeros(4)]
for x in X:
    H.append(np.tanh(x * W_XH + H[-1] @ W_HH + B_H))
H = np.array(H)                                    # H[t] = state after reading t (1-based), H[0] = h_0
A = np.c_[H[1:801], np.ones(800)]                  # h_t -> x_{t+1}, t = 1..800
W_HY, *_ = np.linalg.lstsq(A, X[1:801], rcond=None)


def forecast(t):
    """Forecast of the load at hour t + 1 from the state after hour t (GW)."""
    return float(np.r_[H[t], 1] @ W_HY) * 8 + 50


_test = [forecast(t) for t in range(801, T)]
RMSE = float(np.sqrt(np.mean((np.array(_test) - LOAD[801:T]) ** 2)))
RMSE_NAIVE = float(np.sqrt(np.mean((LOAD[800:T - 1] - LOAD[801:T]) ** 2)))
DIV = LinearSegmentedColormap.from_list("plum-white-sage", [PLUM, "white", SAGE])


def hcell(v):
    """Data (the state) in greyscale: 0 = mid grey, negative lighter, positive darker; weights keep colours."""
    g = 0.55 - 0.40 * float(np.clip(v, -1, 1))
    return (g, g, g)


SQ = 96                                             # C3: square state cells


def state_strip(c, x0, y, h, S=SQ, hl=True):
    """The state as a c3 data block, 1 x 4, centred on y (blank cells); returns its centre x."""
    c3block(c, x0, y - S / 2, np.asarray(h)[None], S=S, scale=1.0)
    if hl:
        c.ax.add_patch(Rectangle((x0, y - S / 2), 4 * S, S, fc="none", ec=INK, lw=4.2, zorder=5))
    return x0 + 2 * S


def cell(c, x, y, r=74):
    c.node((x, y), r=r, icon="tanh", lw=5)
    for k in c.ax.lines[-1:]:
        k.set_color("#b3302f")


# ---------------------------------------------------------------- main: one state, updated in place
CW, CH = 2300, 760
TS = [1, 2, 3, 4, 5, 6, T]                          # the frames: six steps in a row, then t = 1000
SLOTS = {**{i: 150 + 160 * (i - 1) for i in range(1, 7)}, T: 1140}   # x of each reading on the tape
Y_TAPE, Y_CELL = 140, 440
XC = 820                                            # the cell


def draw(k):
    t = TS[k - 1]
    c = Canvas(CW, CH)
    c.text(40, 40, W("readings arrive one at a time"), fs=27, color=DARK, ha="left", va="top")
    for s, x in SLOTS.items():
        if s > t:
            continue
        now = s == t
        rbox(c, x, Y_TAPE, 150, 78, rf"${LOAD[s - 1]:.1f}$", ec=INK if now else "#d0d0d0", fc="#e6e6e6" if now else
             "white", lw=4 if now else 2, fs=30, color=INK if now else "#b8b8b8", r=10)
        c.text(x, Y_TAPE + 66, rf"$t = {s}$", fs=24, color=DARK if now else "#bdbdbd")
    if t == T:
        c.text((SLOTS[6] + SLOTS[T]) / 2, Y_TAPE, r"$\cdots$", fs=34, color="#b8b8b8")
    for s_ in SLOTS:
        if s_ < t:
            c.text(SLOTS[s_], Y_TAPE + 104, W("dropped"), fs=17, color="#a8a8a8")
    # the current reading into the cell
    # the reading points at the CENTRE of the unit and stops at its edge
    p0 = np.array([SLOTS[t], Y_TAPE + 96.0])
    cen = np.array([XC, Y_CELL * 1.0])
    u_ = (cen - p0) / np.linalg.norm(cen - p0)
    arr(c, tuple(p0), tuple(cen - u_ * 88), color=BLUE, lw=4.4, head=28)
    cell(c, XC, Y_CELL)
    # W_hh: a full, wide loop out of the unit and back in; a soft glow behind it flashes at every step
    r_ = 80                                         # the loop: a circle below the unit, drawn as a polyline
    cx_, cy_ = XC, Y_CELL + 74 + 44
    th = np.radians(np.linspace(-72, 236, 80))
    lx, ly = cx_ + r_ * np.cos(th), cy_ + r_ * np.sin(th)
    for lw_, al in ((24, .14), (14, .22)):          # the glow that flashes at every step
        c.ax.plot(lx, ly, color=TERRA, lw=lw_, alpha=al, solid_capstyle="round", zorder=1)
    c.ax.plot(lx[:-6], ly[:-6], color=TERRA, lw=4, zorder=2)
    c.ax.add_patch(FancyArrowPatch((lx[-7], ly[-7]), (lx[-1], ly[-1]), arrowstyle="-|>", mutation_scale=28, lw=4,
                                   color=TERRA, zorder=2, shrinkA=0, shrinkB=0))
    c.text(XC - 110, Y_CELL + 170, r"$W_{hh}$", fs=28, color=TERRA, ha="right")
    c.text(XC + 40, Y_CELL - 130, r"$W_{xh}$", fs=28, color=BLUE, ha="left")
    # the state, overwritten each step
    xs = XC + 170
    arr(c, (XC + 80, Y_CELL), (xs - 10, Y_CELL), color="#8a8a8a", lw=3.4, head=24)
    xc_ = state_strip(c, xs, Y_CELL, H[t])
    c.text(xc_, Y_CELL - 96, rf"$h_{{{t}}}$", fs=32)
    c.text(xs, Y_CELL + 96, W("one state, overwritten each step"), fs=26, color=DARK, ha="left")
    # memory: constant vs growing
    xm, ym, u = 1640, 210, 48
    c.text(xm, ym - 110, W("memory", bf=True), fs=28, ha="left")
    c.text(xm, ym - 40, W("the state"), fs=26, ha="left", color=DARK)
    c.ax.add_patch(Rectangle((xm, ym - 10), 4 * u, 46, fc="#555555", ec="none", zorder=3))
    c.text(xm + 4 * u + 16, ym + 13, W("4 numbers"), fs=26, ha="left")
    c.text(xm, ym + 110, W("keeping every reading"), fs=26, ha="left", color=DARK)
    if t < T:
        c.ax.add_patch(Rectangle((xm, ym + 140), t * u, 46, fc="#bdbdbd", ec="none", zorder=3))
        c.text(xm + t * u + 16, ym + 163, rf"${t}$" + W(" numbers" if t > 1 else " number"), fs=26, ha="left")
    else:
        c.ax.add_patch(Rectangle((xm, ym + 140), 560, 46, fc="#bdbdbd", ec="none", zorder=3))
        for dx in (0, 22):
            c.ax.plot([xm + 470 + dx, xm + 490 + dx], [ym + 196, ym + 130], color="white", lw=6, zorder=4)
        c.text(xm, ym + 230, r"$1000\ \mathrm{numbers,\ growing}$", fs=26, ha="left")
    return c


# ---------------------------------------------------------------- alt: a one-step-ahead forecast from the state
CWA, CHA = 2300, 860
NOW0 = 947                                         # hour index (0-based) of "now" in frame 1
PX0, PX1, PY0, PY1 = 150, 1440, 120, 700           # plot area (canvas units)
LO, HI = 36, 66


def px(i, now):
    return PX0 + (i - (NOW0 - 47)) * (PX1 - 120 - PX0) / 49


def py(v):
    return PY1 - (v - LO) / (HI - LO) * (PY1 - PY0)


def draw_alt(k):
    now = NOW0 + (k - 1)
    c = Canvas(CWA, CHA)
    # axes
    c.ax.plot([PX0, PX1], [PY1, PY1], color=INK, lw=2.4, zorder=2)
    c.ax.plot([PX0, PX0], [PY1, PY0 - 30], color=INK, lw=2.4, zorder=2)
    for v in (40, 50, 60):
        c.ax.plot([PX0 - 10, PX0], [py(v), py(v)], color=INK, lw=2, zorder=2)
        c.text(PX0 - 20, py(v), rf"${v}$", fs=24, ha="right")
    c.ax.text(PX0 - 95, (PY0 + PY1) / 2, W("load (GW)"), fontsize=26, rotation=90, ha="center", va="center",
              color=DARK)
    c.text((PX0 + PX1) / 2, PY1 + 100, W("hour"), fs=26, color=DARK)
    for d in range(0, 50, 12):
        i = NOW0 - 47 + d
        c.ax.plot([px(i, now), px(i, now)], [PY1, PY1 + 10], color=INK, lw=2, zorder=2)
        c.text(px(i, now), PY1 + 34, rf"${i + 1}$", fs=22, color=MUTED)
    # observed hours up to now
    idx = np.arange(NOW0 - 47, now + 1)
    c.ax.plot([px(i, now) for i in idx], [py(LOAD[i]) for i in idx], color="#555555", lw=3, zorder=3)
    c.ax.scatter([px(i, now) for i in idx], [py(LOAD[i]) for i in idx], s=26, color="#555555", zorder=4)
    xn = px(now, now)
    c.ax.plot([xn, xn], [PY0 - 20, PY1], color="#9a9a9a", lw=2, ls=(0, (5, 4)), zorder=1)
    c.text(xn, PY0 - 50, W("now"), fs=26, color=DARK)
    # past forecasts (frames 2, 3): hollow grey; the current forecast: ochre
    for j in range(NOW0, now):
        c.ax.scatter([px(j + 1, now)], [py(forecast(j + 1))], s=150, facecolors="none", edgecolors="#a8a8a8",
                     linewidths=2.4, zorder=5)
    f = forecast(now + 1)
    c.ax.plot([xn, px(now + 1, now)], [py(LOAD[now]), py(f)], color=OCHRE, lw=3, ls=(0, (4, 3)), zorder=4)
    c.ax.scatter([px(now + 1, now)], [py(f)], s=230, facecolors="white", edgecolors=OCHRE, linewidths=4, zorder=6)
    c.text(px(now + 1, now) + 34, py(f) + 6, rf"$\hat{{x}}_{{t+1}}$", fs=28, color=INK, ha="left")
    # the state that made it
    xs, ys = 1600, 300
    c.text(xs + 100 + 2 * SQ, ys - 120, rf"$h_t$" + W(" after hour ") + rf"${now + 1}$", fs=27)
    xs += 100                                       # the narrower square-cell block, centred as before
    xc_ = state_strip(c, xs, ys - 40, H[now + 1])
    c.text(xc_, ys + 50, W("4 numbers, whatever t"), fs=24, color=DARK)
    arr(c, (xc_, ys + 100), (xc_, ys + 200), color=OCHRE, lw=4, head=26)
    c.text(xc_ + 30, ys + 150, r"$W_{hy}$", fs=28, color=OCHRE, ha="left")
    c.text(xc_, ys + 250, rf"$\hat{{x}}_{{t+1}} = {f:.1f}\ \mathrm{{GW}}$", fs=30)
    if k > 1:
        prev = forecast(now)
        c.text(xc_, ys + 340, W("last forecast ") + rf"${prev:.1f}$" + W(", actual ") + rf"${LOAD[now]:.1f}$",
               fs=24, color=DARK)
    c.text(CWA - 30, CHA - 60, W("test error ") + rf"${RMSE:.1f}$" + W(" GW; last hour as forecast: ") +
           rf"${RMSE_NAIVE:.1f}$", fs=22, color=MUTED, ha="right")
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in range(1, len(TS) + 1)]
    draw(len(TS)).save(NAME, OUT)
    write_gif(frames, [1600] * (len(TS) - 1) + [4500], f"{NAME}.gif")
    fa = [snap(draw_alt(k), f"{NAME}-alt-{k}") for k in (1, 2, 3)]
    draw_alt(3).save(f"{NAME}-alt", OUT)
    write_gif(fa, [2600, 2600, 4500], f"{NAME}-alt.gif")
    print(NAME, "h_1..3", np.round(H[1:4], 2).tolist(), "h_1000", np.round(H[T], 2).tolist(),
          "rmse", round(RMSE, 2), "naive", round(RMSE_NAIVE, 2))
