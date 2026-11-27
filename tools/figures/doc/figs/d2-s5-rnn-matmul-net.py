"""d2-s5-rnn-matmul-net: one RNN step as network + matrices with real numbers, in the pattern of Day 1 S2 section D
(network diagram beside its matrix form, operation-level click-through).
    h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h),   d = 3, d_h = 4, row vectors.
The numbers are those of d2-s5-rnn-step-matmul (x_t = embedding of "court", h_{t-1} = the state after "the"),
rounded to 2 decimals at every stage so each printed sum adds up.
Left: 3 x_t nodes and 4 h_{t-1} nodes, their values beside them, wired to 4 units (blue W_xh edges, terracotta W_hh
edges, line width ~ |weight|), each unit with its bias stub. Right: the matrix products with every cell's number.
Frames (one per click, one fixed canvas):
  -1  inputs and weights; results empty
  -2  x_t W_xh: x_t, W_xh and the product row outlined; the blue edges lit
  -3  h_{t-1} W_hh: the same for the old state; the terracotta edges lit
  -4  + b_h = z_t: bias row and z_t outlined; the bias stubs lit, the units show Sigma and their z
  -5  tanh -> h_t: z_t and h_t outlined; the units show the tanh icon and their h
Colours: data grey; W_xh blue, W_hh terracotta; bias neutral grey; tanh red."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, MUTED, INK, tint
from d2_s6_common import snap, write_gif

NAME = "d2-s5-rnn-matmul-net"

# ---------------------------------------------------------------- the numbers (as d2-s5-rnn-step-matmul)
W_XH = np.array([[0.8, -0.5, 0.3, 0.6],
                 [-0.4, 0.9, 0.2, -0.7],
                 [0.5, 0.3, -0.8, 0.4]])
W_HH = np.array([[0.5, -0.3, 0.4, 0.2],
                 [0.3, 0.6, -0.2, -0.5],
                 [-0.4, 0.2, 0.7, 0.3],
                 [0.2, -0.4, 0.3, 0.6]])
B_H = np.array([0.1, -0.2, 0.0, 0.1])
EMB = {"the": [0.3, 0.5, -0.4], "court": [0.9, -0.6, 0.7]}
r2 = lambda v: np.round(np.asarray(v, float), 2) + 0.0                     # noqa: E731


def step(x, h):
    p1 = r2(np.asarray(x) @ W_XH)
    p2 = r2(h @ W_HH)
    z = r2(p1 + p2 + B_H)
    return p1, p2, z, r2(np.tanh(z))


_, _, _, H1 = step(EMB["the"], np.zeros(4))
X = np.array(EMB["court"])
P1, P2, Z, HT = step(X, H1)

# ---------------------------------------------------------------- style
S, GAP = 100, 26
XG, HG, ZG = "#d6d6d6", "#bdbdbd", "#d6d6d6"
WB, WT = tint(BLUE, 0.32), tint(TERRA, 0.32)
BC, WBIAS = MUTED, tint(MUTED, 0.2)
DARK = "#555555"
FAINT = "#e2e2e2"
FS = 17


def num(v, dec=2):
    return f"${v:.{dec}f}$"


def cells(c, x0, y0, vals, fc, dec=2, show=True):
    vals = np.atleast_2d(vals)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if show:
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc, ec="#8a8a8a", lw=1.6, zorder=2))
                c.text(x0 + (j + 0.5) * S, y0 + (i + 0.5) * S, num(vals[i, j], dec), fs=FS, color=INK, z=6)
            else:
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc="#fbfbfb", ec="#dddddd", lw=1.2,
                                         ls=(0, (3, 3)), zorder=2))


def box(c, x0, y0, rows, cols, color, lw=4.5, z=5):
    c.ax.add_patch(Rectangle((x0, y0), cols * S, rows * S, fc="none", ec=color, lw=lw, zorder=z))


# ---------------------------------------------------------------- geometry
CW, CH = 3080, 1250
# network (left)
XN, XU = 300, 630                          # input nodes, units
RN, RU = 30, 44
YN_X = [210, 320, 430]                     # x_t nodes
YN_H = [600, 710, 820, 930]                # h_{t-1} nodes
YU = [300, 500, 700, 900]                  # the 4 units
# matrices (right): the layout of d2-s5-rnn-step-matmul, shifted right
XW = 1480
YW = 150
YHH = YW + 3 * S + GAP
XX = XW - 120 - 3 * S
XH = XW - 120 - 4 * S
YX = YW + S
YH = YHH + 1.5 * S
XP = XW + 4 * S + 110
YB = YHH + 4 * S + 40
YRULE = YB + S + 22
YZ = YRULE + 22
XT = XP + 4 * S + 210


def network(c, k):
    lit_x, lit_h, lit_b = k == 2, k == 3, k == 4
    # edges: width ~ |w|; faint until their product is computed, lit on the click that computes it
    for j in range(4):
        for i in range(3):
            w = W_XH[i, j]
            col = BLUE if k >= 2 else FAINT
            c.line((XN, YN_X[i]), (XU, YU[j]), RN, RU, color=col, lw=1.2 + 4.5 * abs(w),
                   z=2 if lit_x else 1)
            if k >= 2 and not lit_x:
                c.ax.lines[-1].set_alpha(0.35)
        for i in range(4):
            w = W_HH[i, j]
            col = TERRA if k >= 3 else FAINT
            c.line((XN, YN_H[i]), (XU, YU[j]), RN, RU, color=col, lw=1.2 + 4.5 * abs(w),
                   z=2 if lit_h else 1)
            if k >= 3 and not lit_h:
                c.ax.lines[-1].set_alpha(0.35)
    # input nodes with their values
    for i, y in enumerate(YN_X):
        c.ax.add_patch(Circle((XN, y), RN, fc=XG, ec=INK, lw=4.5 if lit_x else 2.5, zorder=3))
        c.text(XN - RN - 14, y, num(X[i], 1), fs=19, ha="right", color=INK if lit_x else DARK)
    for i, y in enumerate(YN_H):
        c.ax.add_patch(Circle((XN, y), RN, fc=HG, ec=INK, lw=4.5 if lit_h else 2.5, zorder=3))
        c.text(XN - RN - 14, y, num(H1[i]), fs=19, ha="right", color=INK if lit_h else DARK)
    c.text(20, YN_X[1], r"$\mathbf{x}_t$", fs=30, ha="left")
    c.text(20, (YN_H[1] + YN_H[2]) / 2, r"$\mathbf{h}_{t-1}$", fs=30, ha="left")
    # bias stubs: a dot under each unit, a short arrow up into it
    for j, y in enumerate(YU):
        col = BC if lit_b else ("#bdbdbd" if k >= 4 else FAINT)
        by = y + RU + 52
        c.ax.plot([XU], [by], "o", ms=8, color=col, zorder=3)
        c.ax.annotate("", xy=(XU, y + RU + 4), xytext=(XU, by),
                      arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6, mutation_scale=16), zorder=3)
        if k >= 4:
            c.text(XU + 14, by + 2, rf"$+{B_H[j]:.1f}$" if B_H[j] >= 0 else num(B_H[j], 1), fs=16,
                   ha="left", color=INK if lit_b else MUTED)
    # units
    for j, y in enumerate(YU):
        if k >= 5:
            c.node((XU, y), r=RU, icon="tanh", fc="white", lw=4.5 if k == 5 else 3.5, icon_color=ACT)
        else:
            c.node((XU, y), r=RU, lw=4.5 if lit_b else 3.5, label=r"$\Sigma$" if k >= 4 else None, fs=24)
        if k == 4:
            c.text(XU + RU + 16, y, rf"$z = {Z[j]:.2f}$", fs=19, ha="left", color=INK)
        if k >= 5:
            c.text(XU + RU + 16, y, rf"$h = {HT[j]:.2f}$", fs=19, ha="left", color=INK)
    c.text(XU, YU[0] - 86, r"$\mathbf{h}_t$" if k >= 5 else r"$4\ \mathrm{units}$", fs=30 if k >= 5 else 24,
           color=INK if k >= 5 else MUTED)


def matrices(c, k):
    cells(c, XX, YX, X[None], XG, dec=1)
    cells(c, XH, YH, H1[None], HG)
    c.text(XX + 1.5 * S, YX + S + 34, r"$1 \times 3$", fs=22, color=MUTED)
    c.text(XX + 3 * S, YX - 36, r"$\mathbf{x}_t\mathrm{:\ embedding\ of\ }\mathit{court}$", fs=24, color=DARK, ha="right")
    c.text(XH + 2 * S, YH + S + 34, r"$1 \times 4$", fs=22, color=MUTED)
    c.text(XH + 4 * S, YH - 36, r"$\mathbf{h}_{t-1}\mathrm{:\ state\ after\ }\mathit{the}$", fs=24, color=DARK, ha="right")
    c.text(XW - 60, YX + S / 2, r"$\times$", fs=34, color=DARK)
    c.text(XW - 60, YH + S / 2, r"$\times$", fs=34, color=DARK)
    cells(c, XW, YW, W_XH, WB, dec=1)
    cells(c, XW, YHH, W_HH, WT, dec=1)
    c.text(XW + 2 * S, YW - 44, r"$\mathbf{W}_{xh}$", fs=32, color=BLUE)
    c.text(XW + 2 * S + 75, YW - 40, r"$3 \times 4$", fs=22, color=MUTED, ha="left")
    c.text(XW + 2 * S, YHH + 4 * S + 44, r"$\mathbf{W}_{hh}$", fs=32, color=TERRA)
    c.text(XW + 2 * S + 75, YHH + 4 * S + 48, r"$4 \times 4$", fs=22, color=MUTED, ha="left")
    c.text(XP - 65, YX + S / 2, r"$=$", fs=34, color=DARK)
    c.text(XP - 65, YH + S / 2, r"$=$", fs=34, color=DARK)
    cells(c, XP, YX, P1[None], ZG, show=k >= 2)
    cells(c, XP, YH, P2[None], ZG, show=k >= 3)
    cells(c, XP, YB, B_H[None], WBIAS, dec=1)
    c.ax.plot([XP - 70, XP + 4 * S + 10], [YRULE, YRULE], color=DARK, lw=2.6, zorder=3)
    cells(c, XP, YZ, Z[None], ZG, show=k >= 4)
    lx = XP + 4 * S + 26
    c.text(lx, YX + S / 2, r"$\mathbf{x}_t\mathbf{W}_{xh}$", fs=27, ha="left", color=DARK)
    c.text(lx, YH + S / 2, r"$+\ \mathbf{h}_{t-1}\mathbf{W}_{hh}$", fs=27, ha="left", color=DARK)
    c.text(lx, YB + S / 2, r"$+\ \mathbf{b}_h$", fs=27, ha="left", color=BC)
    c.text(XP + 2 * S, YZ + S + 40, r"$\mathbf{z}_t\ \ \ 1 \times 4$", fs=26, color=DARK)
    ax0, ax1 = XP + 4 * S + 40, XT - 40
    c.ax.annotate("", xy=(ax1, YZ + S / 2), xytext=(ax0, YZ + S / 2),
                  arrowprops=dict(arrowstyle="-|>", color=ACT if k >= 5 else "#c8c8c8", lw=4, mutation_scale=34),
                  zorder=4)
    c.text((ax0 + ax1) / 2, YZ + S / 2 - 50, r"$\tanh$", fs=30, color=ACT if k >= 5 else "#c8c8c8")
    cells(c, XT, YZ, HT[None], HG, show=k >= 5)
    c.text(XT + 2 * S, YZ + S + 40, r"$\mathbf{h}_t\ \ \ 1 \times 4$", fs=26, color=DARK)
    # the operation of this click
    if k == 2:
        box(c, XX, YX, 1, 3, INK); box(c, XW, YW, 3, 4, BLUE, lw=5); box(c, XP, YX, 1, 4, INK)
    elif k == 3:
        box(c, XH, YH, 1, 4, INK); box(c, XW, YHH, 4, 4, TERRA, lw=5); box(c, XP, YH, 1, 4, INK)
    elif k == 4:
        for y in (YX, YH, YZ):
            box(c, XP, y, 1, 4, INK)
        box(c, XP, YB, 1, 4, BC)
    elif k == 5:
        box(c, XP, YZ, 1, 4, INK); box(c, XT, YZ, 1, 4, INK)


def draw(k):
    c = Canvas(CW, CH)
    network(c, k)
    matrices(c, k)
    return c


def check():
    assert np.allclose(P1, r2(X @ W_XH))
    assert np.allclose(Z, r2(P1 + P2 + B_H))
    assert np.allclose(HT, r2(np.tanh(Z)))
    assert np.allclose(HT, [0.81, -0.66, -0.17, 0.87])


if __name__ == "__main__":
    check()
    ims = [snap(draw(k), f"{NAME}-{k}") for k in range(1, 6)]
    draw(5).save(NAME, OUT)
    write_gif(ims, [1600] * 4 + [3000], f"{NAME}.gif")
    print("h_{t-1} =", H1, " p1 =", P1, " p2 =", P2, " z =", Z, " h_t =", HT)
