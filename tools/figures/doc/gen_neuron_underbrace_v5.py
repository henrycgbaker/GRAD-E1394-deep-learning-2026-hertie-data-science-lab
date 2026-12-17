"""s1-neuron (full) v3: dims removed from the picture; the formula at the bottom carries them as underbraces.
Run: python gen_neuron_underbrace_v5.py [outdir]"""
import sys
import numpy as np
from matplotlib.path import Path
from matplotlib.patches import PathPatch
import gen_neuron_xor as G0
from gen_neuron_xor import Canvas, BLUE, MUTED, ACT, EDGE, PALE
OUT = sys.argv[1] if len(sys.argv) > 1 else "."

def brace(ax, x0, x1, y, h=14, col="#555555", lw=1.8):
    xm = (x0 + x1) / 2; q = (x1 - x0) / 4
    verts = [(x0, y), (x0, y + h), (x0 + q, y + h), (xm - 6, y + h), (xm, y + h), (xm, y + 2 * h),
             (xm, y + h), (xm + 6, y + h), (x1 - q, y + h), (x1 - q, y + h), (x1, y + h), (x1, y)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3,
             Path.CURVE3, Path.CURVE3, Path.LINETO, Path.LINETO, Path.CURVE3, Path.CURVE3]
    ax.add_patch(PathPatch(Path(verts, codes), fc="none", ec=col, lw=lw, zorder=6))

def neuron_v3():
    c = Canvas(1500, 1080)
    # draw the simple picture (no shape labels) by reusing the original code path with full=False pieces
    R = 62
    xs = [(140, 140), (140, 380), (140, 620)]
    S, Gp, Hn = (640, 380), (980, 380), (1330, 380)
    for p in xs:
        c.arrow(p, S, R, 78, color=BLUE, lw=3.6, head=26)
    for k, (p, dy) in enumerate(zip(xs, (-58, -42, 30))):
        m = (np.array(p) + np.array(S)) / 2
        c.text(m[0] + 10, m[1] + dy, [r"$w_1$", r"$w_j$", r"$w_d$"][k], fs=34, color=BLUE)
        c.text(m[0] - 48, m[1] + dy + 2, r"$\times$", fs=24, color=PALE)
    for ya, yb in ((140, 380), (380, 620)):
        c.text(140, (ya + yb) / 2, r"$\vdots$", fs=30, color="#555555")
    b0 = (640, 640)
    c.arrow(b0, S, 0, 78, color=BLUE, lw=3.6, head=26)
    c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=BLUE)
    c.text(640, 700, r"$b$", fs=36, color=BLUE)
    c.text(596, 702, r"$+$", fs=26, color=PALE)
    c.arrow(S, Gp, 78, R, lw=3.6, head=26)
    c.text((S[0] + Gp[0]) / 2, 330, r"$z$", fs=36)
    c.arrow(Gp, Hn, R, R, lw=3.6, head=26)
    for k, p in enumerate(xs):
        c.node(p, R, label=[r"$x_1$", r"$x_j$", r"$x_d$"][k], fs=38)
    c.node(S, 78, label=r"$\Sigma$", fs=44)
    c.node(Gp, R, icon="sigmoid", icon_color=ACT)
    c.text(Gp[0], Gp[1] + 100, r"$g(\cdot)$", fs=32, color=ACT)
    c.node(Hn, R, label=r"$h$", fs=40)
    c.text(140, 745, r"$\mathrm{inputs}$", fs=26, color=MUTED)
    c.text(1330, 480, r"$\mathrm{output}$", fs=26, color=MUTED)
    # the same picture without the formula (same canvas, so a click can swap one for the other)
    c.fig.savefig(f"{OUT}/s1-neuron-v5-noeq.png", dpi=250, facecolor="white")
    # formula with underbraces
    rend = c.fig.canvas.get_renderer(); inv = c.ax.transData.inverted()
    pieces = [(r"$\mathbf{x}$", EDGE, r"1\times d"),
              (r"$\;\;\;\;$", EDGE, None), (r"$\mathbf{w}$", BLUE, r"d\times 1"), (r"$\;\;+\;\;$", BLUE, None),
              (r"$b$", BLUE, r"1\times 1"), (r"$\;\;=\;\;$", EDGE, None), (r"$z$", EDGE, r"1\times 1"),
              (r"$,\qquad\quad$", EDGE, None), (r"$g(z)$", ACT, None),
              (r"$\;\;=\;\;$", EDGE, None), (r"$h$", EDGE, r"1\times 1")]
    y = 900; x0 = 0; ts = []
    for s_, col, dim in pieces:
        t = c.ax.text(x0, y, s_, fontsize=34, color=col, ha="left", va="baseline", zorder=7)
        bb = t.get_window_extent(rend); (ax0, _), (ax1, _) = inv.transform([(bb.x0, 0), (bb.x1, 0)])
        ts.append((t, dim, ax0, ax1)); x0 = ax1
    shift = 750 - x0 / 2
    for t, dim, a0, a1 in ts:
        px, py = t.get_position(); t.set_position((px + shift, py))
        if dim:
            xm = (a0 + a1) / 2 + shift; half = 42
            brace(c.ax, xm - half, xm + half, y + 20, h=14)
            c.text(xm, y + 80, rf"${dim}$", fs=20, color=MUTED)
    c.save("s1-neuron-v5", OUT)

neuron_v3()
