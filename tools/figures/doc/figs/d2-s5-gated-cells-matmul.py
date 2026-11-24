"""d2-s5-gated-cells-matmul: the LSTM and GRU cells as node diagrams beside their gate equations as matrix products
with real numbers (the pattern of Day 1 S2 section D), built gate by gate.  d_h = 2, d = 2, row vectors.
Left: the cell, with distinct sigma (range 0..1, axis at the bottom) and tanh (range -1..1, axis through the middle)
icons, each labelled, the gate names under the input bus and each gate's value once computed.
Right: the operation of the current click, every cell a number (rounded to 2 decimals at every stage, so each
printed sum adds up).
LSTM frames (d2-s5-lstm-matmul-1..7): inputs | forget f | input i | candidate c~ (tanh) | c_t = f.c + i.c~ |
  output o | h_t = o . tanh(c_t)
GRU frames (d2-s5-gru-matmul-1..5): inputs | update z | reset r | candidate h~ (tanh, on [r.h, x]) |
  h_t = (1 - z).h + z.h~
Colours: each gate and its weight matrix one colour (f / z ochre, i / r sage, candidate plum, o terracotta);
cell state teal, hidden state blue (as d2-s5-gated-cells); sigma and tanh red; data grey."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle
from nn_style import Canvas, EDGE, ARROW, ARROW_LIGHT, ARROW_DARK, DOT, MUTED, BLUE, TEAL, PLUM, OCHRE, TERRA, SAGE
from d2_common import ACT, INK, tint
from d2_s6_common import snap, write_gif

OUT = os.path.dirname(os.path.abspath(__file__))
r2 = lambda v: np.round(np.asarray(v, float), 2) + 0.0                     # noqa: E731
sig = lambda v: 1 / (1 + np.exp(-np.asarray(v, float)))                    # noqa: E731

# ---------------------------------------------------------------- the numbers
H0 = np.array([0.3, -0.5])                 # h_{t-1}
X = np.array([0.9, -0.6])                  # x_t
C0 = np.array([0.8, -0.4])                 # c_{t-1}
U = np.concatenate([H0, X])                # [h_{t-1}, x_t]


def gate(u, W, b, f=sig):
    pre = r2(u @ W + b)
    return pre, r2(f(pre))


L = dict(
    f=(np.array([[0.4, -0.3], [-0.2, 0.5], [0.9, 0.2], [-0.6, 0.4]]), np.array([0.5, 0.1])),
    i=(np.array([[0.2, 0.6], [0.3, -0.4], [0.7, -0.5], [0.1, 0.8]]), np.array([0.0, -0.2])),
    g=(np.array([[0.5, -0.2], [-0.3, 0.6], [0.8, 0.4], [-0.5, -0.7]]), np.array([0.1, 0.0])),
    o=(np.array([[-0.3, 0.4], [0.2, 0.1], [0.6, -0.3], [-0.4, 0.5]]), np.array([0.2, 0.1])),
)
LV = {k: gate(U, *L[k], f=np.tanh if k == "g" else sig) for k in L}
F, I, G, O = (LV[k][1] for k in "figo")
FC, IG = r2(F * C0), r2(I * G)
C1 = r2(FC + IG)
TC = r2(np.tanh(C1))
H1 = r2(O * TC)

GR = dict(
    z=(np.array([[0.5, -0.4], [0.3, 0.2], [-0.6, 0.7], [0.4, -0.3]]), np.array([0.0, 0.1])),
    r=(np.array([[0.2, 0.5], [-0.4, 0.3], [0.6, -0.2], [0.3, 0.6]]), np.array([0.1, 0.0])),
    g=(np.array([[0.6, -0.3], [-0.2, 0.5], [0.7, 0.3], [-0.4, -0.6]]), np.array([0.0, 0.1])),
)
GZ = gate(U, *GR["z"])
GRr = gate(U, *GR["r"])
Z, R = GZ[1], GRr[1]
RH = r2(R * H0)
U2 = np.concatenate([RH, X])
GG = gate(U2, *GR["g"], f=np.tanh)
HC = GG[1]
OMZ = r2(1 - Z)
P1, P2 = r2(OMZ * H0), r2(Z * HC)
HG1 = r2(P1 + P2)

# ---------------------------------------------------------------- style
S = 90
FS = 17
DARK = "#555555"
DATA, DATA2 = "#d6d6d6", "#bdbdbd"
COL = dict(f=OCHRE, i=SAGE, g=PLUM, o=TERRA, z=OCHRE, r=SAGE)
CW, CH = 2620, 900
Yc, Ym, Yg, Ybus = 150, 370, 590, 730
Yname, Yval = Ybus + 62, Ybus + 112
rg, ro, rs = 50, 32, 58
XR = 1360                                  # left edge of the matrix panel
XIN = 118                                  # the incoming state node


def num(v, dec=2):
    return f"${v:.{dec}f}$"


def vec(v, dec=2):
    return "$(" + ",\\ ".join(f"{x:.{dec}f}".replace("-", "{-}") for x in v) + ")$"


def cells(c, x0, y0, vals, fc, dec=2, show=True, edge=None):
    vals = np.atleast_2d(vals)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if show:
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc, ec="#8a8a8a", lw=1.6, zorder=2))
                c.text(x0 + (j + 0.5) * S, y0 + (i + 0.5) * S, num(vals[i, j], dec), fs=FS, color=INK, z=6)
            else:
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc="#fbfbfb", ec="#dddddd", lw=1.2,
                                         ls=(0, (3, 3)), zorder=2))
    if edge:
        c.ax.add_patch(Rectangle((x0, y0), vals.shape[1] * S, vals.shape[0] * S, fc="none", ec=edge, lw=4.5,
                                 zorder=5))


def icon_node(c, p, r, kind, ec=EDGE, lw=4.5, label=True):
    """sigma: range (0, 1), the horizontal axis at the bottom; tanh: range (-1, 1), the axis through the middle."""
    x0, y0 = p
    c.ax.add_patch(Circle(p, r, fc="white", ec=ec, lw=lw, zorder=3))
    L = 0.8 * r
    t = np.linspace(-0.72 * r, 0.72 * r, 120)
    if kind == "sigmoid":
        base = y0 + 0.42 * r
        c.ax.plot([x0 - L, x0 + L], [base, base], ls=(0, (1, 3)), lw=1.6, color=DOT, zorder=4)
        c.ax.plot([x0, x0], [y0 - L, base], ls=(0, (1, 3)), lw=1.6, color=DOT, zorder=4)
        yy = base - 0.95 * r * sig(t / (0.17 * r))
    else:
        c.ax.plot([x0 - L, x0 + L], [y0, y0], ls=(0, (1, 3)), lw=1.6, color=DOT, zorder=4)
        c.ax.plot([x0, x0], [y0 - L, y0 + L], ls=(0, (1, 3)), lw=1.6, color=DOT, zorder=4)
        yy = y0 - 0.48 * r * np.tanh(t / (0.25 * r))
    c.ax.plot(x0 + t, yy, color=ACT, lw=3.2, zorder=5, solid_capstyle="round")
    if label:
        c.text(x0 - 0.78 * r, y0 - 0.98 * r, r"$\sigma$" if kind == "sigmoid" else r"$\tanh$", fs=22, color=ACT,
               ha="right")


def op_node(c, p, sym, ec=EDGE, lw=4):
    c.node(p, ro, label=sym, fs=26, lw=lw, ec=ec)


def bus(c, xs, labels=None, lit=False):
    col = ARROW_DARK if lit else ARROW
    c.text(16, Ybus, r"$[\mathbf{h}_{t-1},\,\mathbf{x}_t]$", fs=22, ha="left", color=INK)
    c.ax.plot([238, max(xs)], [Ybus, Ybus], color=col, lw=3.4 if not lit else 4.4, zorder=1,
              solid_capstyle="round")
    for x in xs:
        c.ax.annotate("", xy=(x, Yg + rg + 6), xytext=(x, Ybus),
                      arrowprops=dict(arrowstyle="-|>", color=col, lw=3.4 if not lit else 4.4, mutation_scale=24),
                      zorder=1)
    for (x, lab) in (labels or []):
        c.text(x + 20, (Yg + Ybus) / 2 + 30, lab, fs=20, ha="left", color=MUTED)


def names(c, items, k_of, k):
    """items: (key, x, name); a gate's value appears from the click that computes it."""
    for key, x, name, val in items:
        c.text(x, Yname, name, fs=21, color=COL[key])
        if k >= k_of[key]:
            c.text(x, Yval, vec(val), fs=18, color=INK if k == k_of[key] else DARK)


# ---------------------------------------------------------------- the matrix panel
YU = 300                                   # the input row
YG2 = YU + S + 200                         # the gate row (below the pre-activation)


def panel_gate(c, key, u, ulab, W, b, pre, out, fn, head, name, wname, bname, u_dec=(1, 1, 1, 1)):
    col = COL[key]
    c.text(XR, 70, head, fs=27, ha="left", color=INK)
    # [h, x]
    x = XR
    for j in range(4):
        cells(c, x + j * S, YU, np.array([[u[j]]]), DATA if j >= 2 else DATA2, dec=u_dec[j])
    c.ax.add_patch(Rectangle((x, YU), 4 * S, S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.text(x + 2 * S, YU - 36, ulab, fs=23)
    c.text(x + 2 * S, YU + S + 34, r"$1 \times 4$", fs=21, color=MUTED)
    x += 4 * S + 80
    c.text(x - 40, YU + S / 2, r"$\times$", fs=32, color=DARK)
    cells(c, x, YU + S / 2 - 2 * S, W, tint(col, 0.32), dec=1, edge=col)
    c.text(x + S, YU + 2.5 * S + 36, wname + r"$\ \ 4 \times 2$", fs=23, color=col)
    x += 2 * S + 70
    c.text(x - 35, YU + S / 2, r"$+$", fs=34, color=DARK)
    cells(c, x, YU, b[None], tint(col, 0.18), dec=1)
    c.text(x + S, YU - 36, bname, fs=23, color=col)
    x += 2 * S + 70
    c.text(x - 35, YU + S / 2, r"$=$", fs=34, color=DARK)
    cells(c, x, YU, pre[None], DATA)
    c.text(x + S, YU - 36, r"$\mathrm{pre\text{-}activation}$", fs=20, color=MUTED)
    # the squash, down to the gate's value
    c.ax.annotate("", xy=(x + S, YG2 - 14), xytext=(x + S, YU + S + 14),
                  arrowprops=dict(arrowstyle="-|>", color=ACT, lw=4, mutation_scale=30), zorder=4)
    c.text(x + S + 26, (YU + S + YG2) / 2, r"$\sigma$" if fn == "sigmoid" else r"$\tanh$", fs=30, color=ACT,
           ha="left")
    cells(c, x, YG2, out[None], tint(col, 0.45), edge=INK)
    c.text(x - 24, YG2 + S / 2, name, fs=28, color=col, ha="right")
    c.text(x + S, YG2 + S + 34, r"$1 \times 2$", fs=21, color=MUTED)


def panel_inputs(c, state_lab, state):
    c.text(XR, 70, r"$\mathrm{the\ inputs\ of\ step}\ t$", fs=27, ha="left")
    x = XR
    for j in range(4):
        cells(c, x + j * S, YU, np.array([[U[j]]]), DATA if j >= 2 else DATA2, dec=1)
    c.text(x + 2 * S, YU - 36, r"$[\mathbf{h}_{t-1},\,\mathbf{x}_t]$", fs=23)
    c.text(x + 2 * S, YU + S + 34, r"$1 \times 4$", fs=21, color=MUTED)
    c.text(x + 4 * S + 30, YU + S / 2, r"$\mathrm{feeds\ every\ gate}$", fs=22, ha="left", color=DARK)
    cells(c, x, YG2, state[None], DATA2, dec=1)
    c.text(x + S, YG2 - 36, state_lab, fs=23)
    c.text(x + S, YG2 + S + 34, r"$1 \times 2$", fs=21, color=MUTED)
    c.text(x + 2 * S + 30, YG2 + S / 2, r"$\mathrm{the\ state\ carried\ in}$", fs=22, ha="left", color=DARK)


def panel_blend(c, head, rows, result, res_lab, res_col, res_note):
    """rows: [(a, a_lab, a_col, op, b, b_lab, b_col, prod, prod_lab)]: a op b = prod, then the prods summed."""
    c.text(XR, 70, head, fs=27, ha="left")
    ys = [210, 400]
    xa, xb, xp = XR + 60, XR + 60 + 2 * S + 90, XR + 60 + 4 * S + 180
    for y, (a, al, ac, op, b, bl, bc, p, pl) in zip(ys, rows):
        cells(c, xa, y, a[None], tint(ac, 0.45) if ac != INK else DATA)
        c.text(xa + S, y - 34, al, fs=23, color=ac)
        c.text(xa + 2 * S + 45, y + S / 2, op, fs=30, color=DARK)
        cells(c, xb, y, b[None], tint(bc, 0.45) if bc != INK else DATA2, dec=2)
        c.text(xb + S, y - 34, bl, fs=23, color=bc)
        c.text(xb + 2 * S + 45, y + S / 2, r"$=$", fs=32, color=DARK)
        cells(c, xp, y, p[None], DATA)
        c.text(xp + 2 * S + 24, y + S / 2, pl, fs=22, ha="left", color=DARK)
    yr = ys[1] + S + 24
    c.ax.plot([xp - 60, xp + 2 * S + 10], [yr, yr], color=DARK, lw=2.6, zorder=3)
    c.text(xp - 40, ys[1] + S / 2 - S / 2 - 46, "", fs=10)
    yres = yr + 24
    cells(c, xp, yres, result[None], tint(res_col, 0.3), edge=INK)
    c.text(xp - 24, yres + S / 2, res_lab, fs=28, color=res_col, ha="right")
    c.text(xp + 2 * S + 24, yres + S / 2, res_note, fs=22, ha="left", color=DARK)


def panel_out(c):
    c.text(XR, 70, r"$\mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)$", fs=27, ha="left")
    xa, xb, xp = XR + 60, XR + 60 + 2 * S + 90, XR + 60 + 4 * S + 180
    y1, y2 = 210, 460
    cells(c, xa, y1, C1[None], tint(TEAL, 0.3))
    c.text(xa + S, y1 - 34, r"$\mathbf{c}_t$", fs=23, color=TEAL)
    c.ax.annotate("", xy=(xp - 16, y1 + S / 2), xytext=(xa + 2 * S + 16, y1 + S / 2),
                  arrowprops=dict(arrowstyle="-|>", color=ACT, lw=4, mutation_scale=30), zorder=4)
    c.text((xa + 2 * S + xp) / 2, y1 + S / 2 - 40, r"$\tanh$", fs=28, color=ACT)
    cells(c, xp, y1, TC[None], DATA)
    c.text(xp + 2 * S + 24, y1 + S / 2, r"$\tanh(\mathbf{c}_t)$", fs=22, ha="left", color=DARK)
    cells(c, xa, y2, O[None], tint(TERRA, 0.45))
    c.text(xa + S, y2 - 34, r"$\mathbf{o}_t$", fs=23, color=TERRA)
    c.text(xa + 2 * S + 45, y2 + S / 2, r"$\odot$", fs=30, color=DARK)
    cells(c, xb, y2, TC[None], DATA)
    c.text(xb + S, y2 - 34, r"$\tanh(\mathbf{c}_t)$", fs=23)
    c.text(xb + 2 * S + 45, y2 + S / 2, r"$=$", fs=32, color=DARK)
    cells(c, xp, y2, H1[None], tint(BLUE, 0.3), edge=INK)
    c.text(xp + 2 * S + 24, y2 + S / 2, r"$\mathbf{h}_t\mathrm{:\ the\ output}$", fs=22, ha="left", color=DARK)


# ---------------------------------------------------------------- LSTM
LX = dict(f=270, i=500, g=730, o=990)
XPLUS, XBR, XEND = 615, 860, 1190
LK = dict(f=2, i=3, g=4, o=6)                 # the click that computes each gate


def lstm(k):
    c = Canvas(CW, CH)
    gx = LX
    lit_c, lit_h = k == 5, k == 7
    # the cell-state highway
    c.node((XIN, Yc), rs, label=r"$\mathbf{c}_{t-1}$", fs=22, lw=4, ec=TEAL)
    c.node((XEND, Yc), rs, label=r"$\mathbf{c}_t$", fs=26, lw=6 if lit_c else 4, ec=TEAL)
    hw = 7.5 if lit_c else 5.5
    c.arrow((XIN, Yc), (gx["f"], Yc), rs, ro, color=TEAL, lw=hw, head=30)
    c.arrow((gx["f"], Yc), (XPLUS, Yc), ro, ro, color=TEAL, lw=hw, head=30)
    c.arrow((XPLUS, Yc), (XEND, Yc), ro, rs, color=TEAL, lw=hw, head=30)
    c.text(XIN, Yc + rs + 34, vec(C0, 1), fs=18, color=DARK)
    if k >= 5:
        c.text(XEND, Yc + rs + 34, vec(C1), fs=18, color=INK if lit_c else DARK)
    # gates
    for key in "figo":
        on = k == LK[key]
        done = k >= LK[key]
        acol = COL[key] if on else ARROW
        alw = 5 if on else 3.4
        if key == "f":
            c.arrow((gx["f"], Yg), (gx["f"], Yc), rg, ro, color=acol, lw=alw)
        if key == "i":
            c.arrow((gx["i"], Yg), (XPLUS, Ym), rg, ro, color=acol, lw=alw)
        if key == "g":
            c.arrow((gx["g"], Yg), (XPLUS, Ym), rg, ro, color=acol, lw=alw)
        if key == "o":
            c.arrow((gx["o"], Yg), (gx["o"], Ym), rg, ro, color=acol, lw=alw)
        icon_node(c, (gx[key], Yg), rg, "tanh" if key == "g" else "sigmoid", ec=COL[key] if on else EDGE,
                  lw=7 if on else 4.5)
        del done
    c.arrow((XPLUS, Ym), (XPLUS, Yc), ro, ro, color=TEAL if lit_c else ARROW, lw=5 if lit_c else 3.4)
    # output path
    c.ax.plot([XBR], [Yc], "o", ms=11, color=ARROW_DARK, zorder=4)
    oc = BLUE if lit_h else ARROW
    c.arrow((XBR, Yc), (XBR, Ym), 0, 44, color=oc, lw=5 if lit_h else 3.4)
    c.arrow((XBR, Ym), (gx["o"], Ym), 44, ro, color=oc, lw=5 if lit_h else 3.4)
    c.arrow((gx["o"], Ym), (XEND, Ym), ro, rs, color=oc, lw=5 if lit_h else 3.4)
    icon_node(c, (XBR, Ym), 44, "tanh", ec=BLUE if lit_h else EDGE, lw=6 if lit_h else 4)
    c.node((XEND, Ym), rs, label=r"$\mathbf{h}_t$", fs=26, lw=6 if lit_h else 4, ec=BLUE)
    if k >= 7:
        c.text(XEND, Ym + rs + 34, vec(H1), fs=18, color=INK)
    for p, sym, e in [((gx["f"], Yc), r"$\times$", TEAL if lit_c else EDGE), ((XPLUS, Yc), r"$+$", TEAL),
                      ((XPLUS, Ym), r"$\times$", TEAL if lit_c else EDGE),
                      ((gx["o"], Ym), r"$\times$", BLUE if lit_h else EDGE)]:
        op_node(c, p, sym, ec=e, lw=6 if e != EDGE and (lit_c or lit_h) else 4)
    bus(c, [gx[q] for q in "figo"], lit=k in LK.values())
    names(c, [("f", gx["f"], r"$\mathrm{forget}\ \mathbf{f}_t$", F), ("i", gx["i"], r"$\mathrm{input}\ \mathbf{i}_t$", I),
              ("g", gx["g"], r"$\mathrm{candidate}\ \tilde{\mathbf{c}}_t$", G),
              ("o", gx["o"], r"$\mathrm{output}\ \mathbf{o}_t$", O)], LK, k)
    # the panel
    hx = r"$[\mathbf{h}_{t-1},\,\mathbf{x}_t]$"
    if k == 1:
        panel_inputs(c, r"$\mathbf{c}_{t-1}$", C0)
    for key, head, nm, wn, bn in [
            ("f", r"$\mathrm{forget\ gate:}\ \ \mathbf{f}_t = \sigma([\mathbf{h}_{t-1},\,\mathbf{x}_t]\,\mathbf{W}_f + \mathbf{b}_f)$",
             r"$\mathbf{f}_t$", r"$\mathbf{W}_f$", r"$\mathbf{b}_f$"),
            ("i", r"$\mathrm{input\ gate:}\ \ \mathbf{i}_t = \sigma([\mathbf{h}_{t-1},\,\mathbf{x}_t]\,\mathbf{W}_i + \mathbf{b}_i)$",
             r"$\mathbf{i}_t$", r"$\mathbf{W}_i$", r"$\mathbf{b}_i$"),
            ("g", r"$\mathrm{candidate:}\ \ \tilde{\mathbf{c}}_t = \tanh([\mathbf{h}_{t-1},\,\mathbf{x}_t]\,\mathbf{W}_c + \mathbf{b}_c)$",
             r"$\tilde{\mathbf{c}}_t$", r"$\mathbf{W}_c$", r"$\mathbf{b}_c$"),
            ("o", r"$\mathrm{output\ gate:}\ \ \mathbf{o}_t = \sigma([\mathbf{h}_{t-1},\,\mathbf{x}_t]\,\mathbf{W}_o + \mathbf{b}_o)$",
             r"$\mathbf{o}_t$", r"$\mathbf{W}_o$", r"$\mathbf{b}_o$")]:
        if k == LK[key]:
            panel_gate(c, key, U, hx, *L[key], *LV[key], "tanh" if key == "g" else "sigmoid", head, nm, wn, bn)
    if k == 5:
        panel_blend(c, r"$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$",
                    [(F, r"$\mathbf{f}_t$", OCHRE, r"$\odot$", C0, r"$\mathbf{c}_{t-1}$", TEAL, FC,
                      r"$\mathrm{what\ is\ kept}$"),
                     (I, r"$\mathbf{i}_t$", SAGE, r"$\odot$", G, r"$\tilde{\mathbf{c}}_t$", PLUM, IG,
                      r"$+\ \mathrm{what\ is\ written}$")],
                    C1, r"$\mathbf{c}_t$", TEAL, r"$\mathrm{the\ new\ cell\ state}$")
    if k == 7:
        panel_out(c)
    return c


# ---------------------------------------------------------------- GRU
GX = dict(z=270, r=520, m=710, g=900)
GK = dict(z=2, r=3, g=4)
XPL = 900


def gru(k):
    c = Canvas(CW, CH)
    gx = GX
    lit = k == 5
    c.node((XIN, Yc), rs, label=r"$\mathbf{h}_{t-1}$", fs=22, lw=4, ec=BLUE)
    c.node((XEND, Yc), rs, label=r"$\mathbf{h}_t$", fs=26, lw=6 if lit else 4, ec=BLUE)
    hw = 7.5 if lit else 5.5
    c.arrow((XIN, Yc), (gx["z"], Yc), rs, ro, color=BLUE, lw=hw, head=30)
    c.arrow((gx["z"], Yc), (XPL, Yc), ro, ro, color=BLUE, lw=hw, head=30)
    c.arrow((XPL, Yc), (XEND, Yc), ro, rs, color=BLUE, lw=hw, head=30)
    c.text(XIN, Yc + rs + 34, vec(H0, 1), fs=18, color=DARK)
    if k >= 5:
        c.text(XEND, Yc + rs + 34, vec(HG1), fs=18, color=INK)
    zon, ron, gon = k == 2, k == 3, k == 4
    zc = OCHRE if zon else ARROW
    # update gate: up to (1 - z) x old h, and across to z x candidate
    c.arrow((gx["z"], Yg), (gx["z"], Yc), rg, ro, color=zc, lw=5 if zon else 3.4)
    c.ax.plot([gx["z"]], [Ym], "o", ms=11, color=zc, zorder=4)
    c.arrow((gx["z"], Ym), (XPL, Ym), 0, ro, color=zc, lw=5 if zon else 3.4)
    c.text(gx["z"] + 18, (Yc + Ym) / 2 - 10, r"$1 - \mathbf{z}_t$", fs=22, color=MUTED, ha="left")
    c.text((gx["z"] + XPL) / 2, Ym - 30, r"$\mathbf{z}_t$", fs=22, color=MUTED)
    # reset gate -> (x) with h_{t-1} -> candidate
    rc = SAGE if ron else ARROW
    c.arrow((gx["r"], Yg), (gx["m"], Yg), rg, ro, color=rc, lw=5 if ron else 3.4)
    c.arrow((gx["m"], Yg), (gx["g"], Yg), ro, rg, color=PLUM if gon else ARROW, lw=5 if gon else 3.4)
    c.arrow((gx["g"], Yg), (XPL, Ym), rg, ro, color=PLUM if gon else ARROW, lw=5 if gon else 3.4)
    c.arrow((XPL, Ym), (XPL, Yc), ro, ro, color=BLUE if lit else ARROW, lw=5 if lit else 3.4)
    for key in "zrg":
        on = k == GK[key]
        icon_node(c, (gx[key], Yg), rg, "tanh" if key == "g" else "sigmoid", ec=COL[key] if on else EDGE,
                  lw=7 if on else 4.5)
    op_node(c, (gx["m"], Yg), r"$\times$", ec=PLUM if gon else EDGE, lw=6 if gon else 4)
    op_node(c, (gx["z"], Yc), r"$\times$", ec=BLUE if lit else EDGE, lw=6 if lit else 4)
    op_node(c, (XPL, Ym), r"$\times$", ec=BLUE if lit else EDGE, lw=6 if lit else 4)
    op_node(c, (XPL, Yc), r"$+$", ec=BLUE, lw=6 if lit else 4)
    bus(c, [gx["z"], gx["r"], gx["m"], gx["g"]],
        labels=[(gx["m"], r"$\mathbf{h}_{t-1}$"), (gx["g"], r"$\mathbf{x}_t$")], lit=k in (2, 3, 4))
    names(c, [("z", gx["z"], r"$\mathrm{update}\ \mathbf{z}_t$", Z), ("r", gx["r"], r"$\mathrm{reset}\ \mathbf{r}_t$", R),
              ("g", gx["g"], r"$\mathrm{candidate}\ \tilde{\mathbf{h}}_t$", HC)], GK, k)
    hx = r"$[\mathbf{h}_{t-1},\,\mathbf{x}_t]$"
    if k == 1:
        panel_inputs(c, r"$\mathbf{h}_{t-1}$", H0)
    if k == 2:
        panel_gate(c, "z", U, hx, *GR["z"], *GZ, "sigmoid",
                   r"$\mathrm{update\ gate:}\ \ \mathbf{z}_t = \sigma([\mathbf{h}_{t-1},\,\mathbf{x}_t]\,\mathbf{W}_z + \mathbf{b}_z)$",
                   r"$\mathbf{z}_t$", r"$\mathbf{W}_z$", r"$\mathbf{b}_z$")
    if k == 3:
        panel_gate(c, "r", U, hx, *GR["r"], *GRr, "sigmoid",
                   r"$\mathrm{reset\ gate:}\ \ \mathbf{r}_t = \sigma([\mathbf{h}_{t-1},\,\mathbf{x}_t]\,\mathbf{W}_r + \mathbf{b}_r)$",
                   r"$\mathbf{r}_t$", r"$\mathbf{W}_r$", r"$\mathbf{b}_r$")
    if k == 4:
        panel_gate(c, "g", U2, r"$[\mathbf{r}_t \odot \mathbf{h}_{t-1},\,\mathbf{x}_t]$", *GR["g"], *GG, "tanh",
                   r"$\mathrm{candidate:}\ \ \tilde{\mathbf{h}}_t = \tanh([\mathbf{r}_t \odot \mathbf{h}_{t-1},\,"
                   r"\mathbf{x}_t]\,\mathbf{W}_h + \mathbf{b}_h)$",
                   r"$\tilde{\mathbf{h}}_t$", r"$\mathbf{W}_h$", r"$\mathbf{b}_h$", u_dec=(2, 2, 1, 1))
    if k == 5:
        panel_blend(c, r"$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$",
                    [(OMZ, r"$1 - \mathbf{z}_t$", OCHRE, r"$\odot$", H0, r"$\mathbf{h}_{t-1}$", BLUE, P1,
                      r"$\mathrm{what\ is\ kept}$"),
                     (Z, r"$\mathbf{z}_t$", OCHRE, r"$\odot$", HC, r"$\tilde{\mathbf{h}}_t$", PLUM, P2,
                      r"$+\ \mathrm{what\ is\ written}$")],
                    HG1, r"$\mathbf{h}_t$", BLUE, r"$\mathrm{the\ new\ state}$")
    return c


def check():
    assert np.allclose(C1, r2(r2(F * C0) + r2(I * G)))
    assert np.allclose(HG1, r2(r2((1 - Z) * H0) + r2(Z * HC)))


if __name__ == "__main__":
    check()
    ims = [snap(lstm(k), f"d2-s5-lstm-matmul-{k}") for k in range(1, 8)]
    write_gif(ims, [1800] * 6 + [3000], "d2-s5-lstm-matmul.gif")
    ims = [snap(gru(k), f"d2-s5-gru-matmul-{k}") for k in range(1, 6)]
    write_gif(ims, [1800] * 4 + [3000], "d2-s5-gru-matmul.gif")
    print("LSTM f", F, "i", I, "c~", G, "o", O, "c_t", C1, "h_t", H1)
    print("GRU z", Z, "r", R, "h~", HC, "h_t", HG1)
