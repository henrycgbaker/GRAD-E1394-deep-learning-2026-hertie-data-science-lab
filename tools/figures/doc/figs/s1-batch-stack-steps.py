"""s1-batch-stack-step1/4 (replaces s1-batch-step1/4 in the doc): the layer diagram with the input column stacked
NDEEP deep (one copy per observation in the batch), receding up-left and fading to grey; each copy sends its own
(fainter) blue arrows into the hidden layer.  Originally s1-batch-step1/4: the layer diagram for 'a batch (n observations), all units in the layer'.
Same network as s1-layer-steps; the whole batch (n rows) flows through it at once:
  X W + b = Z,  g(Z) = H   (b broadcast to every row).  step1: plain   step4: shapes in diagram + underbraces
The neuron figure with H units stacked: inputs x_1..x_d -> units 1..H (each a weighted sum + g) -> h_1..h_H.
Unit j's incoming weights (column j of W) are labelled w_j. Equation in the diagram's order:
  x W + b = z,   g(z) = h
  step1: plain   step2: underbraces with words   step3: underbraces with shapes   step4: + shapes in the diagram
Run: python s1-layer-steps.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from nn_style import Canvas, MUTED, BLUE

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, EDGE = "#b3302f", "#111111"
LIGHTB = "#b9cbdc"
NDEEP, DX, DY = 5, 24, 20                             # 5 observations shown; each copy steps up-left


def mix(c1, c2, a):
    """Blend hex colour c1 towards c2 by fraction a."""
    p = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    q = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * a):02x}" for x, y in zip(p, q))


def frame(step):
    c = Canvas(1500, 1080 if step == 4 else 1020)
    c.ax.set_xlim(c.ax.get_xlim()[0] - 120, c.ax.get_xlim()[1] + 50)
    c.ax.set_ylim(c.ax.get_ylim()[0], -60)
    R = 58
    XI, XU, XH = 170, 760, 1300
    ys = [130, 380, 630]
    for depth in range(NDEEP - 1, 0, -1):             # the receding copies (other rows of the batch), back first
        t = depth / (NDEEP - 1)
        ox, oy = -DX * depth, -DY * depth
        edge = mix(EDGE, "#ffffff", 0.40 + 0.45 * t)
        for k, ya in enumerate(ys):
            for j, yb in enumerate(ys):
                base = BLUE if j == 1 else LIGHTB
                c.arrow((XI + ox, ya + oy), (XU, yb), R, R, color=mix(base, "#ffffff", 0.50 + 0.40 * t),
                        lw=(2.4 if j == 1 else 1.8) * (1 - 0.35 * t), head=16, z=0.5 - 0.05 * depth)
        for k, ya in enumerate(ys):
            c.node((XI + ox, ya + oy), R, ec=edge, lw=6 * (1 - 0.3 * t), z=2 - 0.1 * depth)
    for k, ya in enumerate(ys):                      # front copy: all weights pale, unit j's (column j) strong
        for j, yb in enumerate(ys):
            c.arrow((XI, ya), (XU, yb), R, R, color=BLUE if j == 1 else LIGHTB, lw=3.4 if j == 1 else 2.6,
                    head=22, z=1)
    c.text(520, 22, r"$\mathbf{w}_j\ \ (\mathrm{column}\ j\ \mathrm{of}\ \mathbf{W})$", fs=26, color=BLUE)
    for yb in ys:                                     # bias stubs and the output arrows
        p0 = (XU + 1.5 * R, yb + 1.3 * R)
        c.arrow(p0, (XU, yb), 0, R, color=BLUE, lw=2.6, head=18)
        c.ax.plot([p0[0]], [p0[1]], "o", ms=8, color=BLUE, zorder=2)
        c.arrow((XU, yb), (XH, yb), R, R, lw=3.2, head=22)
    for k, y in enumerate(ys):
        c.node((XI, y), R, label=[r"$x_1$", r"$x_k$", r"$x_d$"][k], fs=34)
        c.node((XU, y), R, icon="sigmoid", icon_color=ACT)
        c.node((XH, y), R, label=[r"$h_1$", r"$h_j$", r"$h_H$"][k], fs=34)
    for x in (XI, XU, XH):
        for ya, yb in ((ys[0], ys[1]), (ys[1], ys[2])):
            c.text(x, (ya + yb) / 2, r"$\vdots$", fs=28, color="#555555")
    c.text(XU + 75, 50, r"$g(\cdot)$", fs=28, color=ACT, ha="left")
    c.text(XU + 1.5 * R + 18, ys[2] + 1.3 * R + 14, r"$\mathbf{b}$", fs=30, color=BLUE, ha="left")
    c.text(XI, 730, r"$\mathrm{inputs\ (}n\mathrm{\ rows)}$", fs=24, color=MUTED)
    c.text(XU, 730, r"$\mathrm{H\ units}$", fs=24, color=MUTED)
    c.text(XH, 730, r"$\mathrm{outputs\ (}n\mathrm{\ rows)}$", fs=24, color=MUTED)
    if step == 4:
        f = 20
        c.text(XI, 772, r"$\mathbf{X}\!:\ n \times d$", fs=f, color=EDGE)
        c.text(520, -18, r"$\mathbf{w}_j\!:\ d \times 1,\ \ \mathbf{W}\!:\ d \times H$", fs=f, color=BLUE)
        c.text(XU + 1.5 * R + 62, ys[2] + 1.3 * R + 14, r"$\!:\ 1 \times H$", fs=f, color=BLUE, ha="left")
        c.text(XU, 772, r"$\mathbf{Z}\!:\ n \times H$", fs=f, color=EDGE)
        c.text(XH, 772, r"$\mathbf{H}\!:\ n \times H$", fs=f, color=EDGE)

    y = 880 if step < 4 else 920
    rend = c.fig.canvas.get_renderer()
    inv = c.ax.transData.inverted()
    pieces = [("x", r"$\mathbf{X}$", EDGE), (None, r"$\quad\ $", EDGE), ("W", r"$\mathbf{W}$", BLUE),
              (None, r"$\ \ +\ \ $", BLUE), ("b", r"$\mathbf{b}$", BLUE), (None, r"$\ =\ $", EDGE),
              ("z", r"$\mathbf{Z}$", EDGE), (None, r"$,\qquad\quad$", EDGE), (None, r"$g($", ACT),
              ("z2", r"$\mathbf{Z}$", EDGE), (None, r"$)$", ACT), (None, r"$\ =\ $", EDGE), ("h", r"$\mathbf{H}$", EDGE)]
    ts, spans, x0 = [], {}, 0
    for key, s_, col in pieces:
        t = c.ax.text(x0, y, s_, fontsize=34, color=col, ha="left", va="baseline", zorder=7)
        bb = t.get_window_extent(rend)
        a, b_ = inv.transform((bb.x0, 0))[0], inv.transform((bb.x1, 0))[0]
        if key:
            spans[key] = (a, b_)
        ts.append(t)
        x0 = b_
    shift = 750 - x0 / 2
    for t in ts:
        px, py = t.get_position()
        t.set_position((px + shift, py))
    if step == 1:
        c.save("s1-batch-stack-step1", OUT)
        return
    words = {"x": "vector", "W": "matrix", "b": "vector", "z": "vector", "z2": "vector", "h": "vector"}
    dims = {"x": r"n\times d", "W": r"d\times H", "b": r"1\times H", "z": r"n\times H", "z2": r"n\times H",
            "h": r"n\times H"}
    cols = {"x": EDGE, "W": BLUE, "b": BLUE, "z": EDGE, "z2": EDGE, "h": EDGE}
    for key, (a, b_) in spans.items():
        a, b_ = a + shift - 4, b_ + shift + 4
        yb = y + 22
        c.ax.plot([a, a, b_, b_], [yb, yb + 12, yb + 12, yb], color=cols[key], lw=1.8, zorder=6)
        c.ax.plot([(a + b_) / 2] * 2, [yb + 12, yb + 22], color=cols[key], lw=1.8, zorder=6)
        lab = rf"$\mathrm{{{words[key]}}}$" if step == 2 else rf"${dims[key]}$"
        c.text((a + b_) / 2, yb + 52, lab, fs=20, color=cols[key])
    c.save(f"s1-batch-stack-step{step}", OUT)


for s in (1, 4):
    frame(s)
print("wrote", OUT)
