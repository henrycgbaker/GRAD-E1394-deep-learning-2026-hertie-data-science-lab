"""s1-neuron-step1/2/3/4 (step1: plain equation, no underbraces): click-through frames for the one-unit slide (after s1-neuron-simple).
Equation written in the diagram's order:  x w + b = z,   g(z) = h
  step2: underbraces with words (vector / vector / scalar / scalar / scalar)
  step3: underbraces with shapes (1 x d, d x 1, 1 x 1, ...)
  step4: step3 + the shapes in the diagram itself
Colours as the neuron figure: vectors black, w and b layer-1 blue, g red. Run: python s1-neuron-steps.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
from nn_style import Canvas, MUTED, BLUE

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, EDGE, PALE = "#b3302f", "#111111", "#9fb6ca"


def frame(step):
    full = step == 4
    H_ = 1080 if full else 1000
    c = Canvas(1500, H_)
    R = 62
    xs = [(140, 140), (140, 380), (140, 620)]
    S, G, Hn = (640, 380), (980, 380), (1330, 380)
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
    c.arrow(S, G, 78, R, lw=3.6, head=26)
    c.text((S[0] + G[0]) / 2, 330, r"$z$", fs=36)
    c.arrow(G, Hn, R, R, lw=3.6, head=26)
    for k, p in enumerate(xs):
        c.node(p, R, label=[r"$x_1$", r"$x_j$", r"$x_d$"][k], fs=38)
    c.node(S, 78, label=r"$\Sigma$", fs=44)
    c.node(G, R, icon="sigmoid", icon_color=ACT)
    c.text(G[0], G[1] + 100, r"$g(\cdot)$", fs=32, color=ACT)
    c.node(Hn, R, label=r"$h$", fs=40)
    c.text(140, 745, r"$\mathrm{inputs}$", fs=26, color=MUTED)
    c.text(1330, 480, r"$\mathrm{output}$", fs=26, color=MUTED)
    if full:
        f = 20
        c.text(140, 790, r"$\mathbf{x}\!:\ 1 \times d$", fs=f, color=EDGE)
        c.text(420, 595, r"$\mathbf{w}\!:\ d \times 1$", fs=f, color=BLUE)
        c.text(640, 745, r"$b\!:\ 1 \times 1$", fs=f, color=BLUE)
        c.text((S[0] + G[0]) / 2, 285, r"$z\!:\ 1 \times 1$", fs=f, color=EDGE)
        c.text(1330, 525, r"$h\!:\ 1 \times 1$", fs=f, color=EDGE)

    # equation in the diagram's order, each term placed so it can carry an underbrace
    y = 860 if not full else 900
    rend = c.fig.canvas.get_renderer()
    inv = c.ax.transData.inverted()
    pieces = [("x", r"$\mathbf{x}$", EDGE), (None, r"$\quad\cdot\quad$", EDGE), ("w", r"$\mathbf{w}$", BLUE),
              (None, r"$\ +\ $", BLUE), ("b", r"$b$", BLUE), (None, r"$\ =\ $", EDGE), ("z", r"$z$", EDGE),
              (None, r"$,\qquad\quad$", EDGE), (None, r"$g($", ACT), ("z2", r"$z$", EDGE), (None, r"$)$", ACT),
              (None, r"$\ =\ $", EDGE), ("h", r"$h$", EDGE)]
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
        c.save("s1-neuron-step1", OUT)
        return
    words = {"x": "vector", "w": "vector", "b": "scalar", "z": "scalar", "z2": "scalar", "h": "scalar"}
    dims = {"x": r"1\times d", "w": r"d\times 1", "b": r"1\times 1", "z": r"1\times 1", "z2": r"1\times 1",
            "h": r"1\times 1"}
    cols = {"x": EDGE, "w": BLUE, "b": BLUE, "z": EDGE, "z2": EDGE, "h": EDGE}
    for key, (a, b_) in spans.items():
        a, b_ = a + shift - 4, b_ + shift + 4
        yb = y + 22
        c.ax.plot([a, a, b_, b_], [yb, yb + 12, yb + 12, yb], color=cols[key], lw=1.8, zorder=6)
        c.ax.plot([(a + b_) / 2] * 2, [yb + 12, yb + 22], color=cols[key], lw=1.8, zorder=6)
        lab = rf"$\mathrm{{{words[key]}}}$" if step == 2 else rf"${dims[key]}$"
        c.text((a + b_) / 2, yb + 52, lab, fs=20, color=cols[key])
    c.save(f"s1-neuron-step{step}", OUT)


for s in (1, 2, 3, 4):
    frame(s)
print("wrote", OUT)
