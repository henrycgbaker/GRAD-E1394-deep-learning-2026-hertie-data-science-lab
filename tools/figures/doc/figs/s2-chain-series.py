"""s2-chain-*: the backprop click-through, house style.
  s2-chain-0-path      the single-hidden network with ONE path coloured (x_j -> unit i -> y_hat), the rest grey
  s2-chain-1-forward   that path flattened: x -> z -> h -> y_hat   (room left for L, so later frames line up)
  s2-chain-2-loss      ... -> L; the loss step is dashed (it is not part of the network)
  s2-chain-3-backward  + the backward pass: each local derivative under the step it comes from (no numbers)
  s2-chain-4-numbers   + the worked example's numbers (x=2, w1=0.5, w2=1, y=1), every factor evaluated
  s2-chain-5-reuse     the backward pass again, with every factor that the forward pass already computed boxed
  s2-chain-5-reuse-v2  the same without the dashed boxes (the notes underneath do the work)
  s2-chain-6-binary    the same chain for binary classification (sigmoid output, binary cross-entropy)
  s2-chain-7-multiclass  ... and for K classes (softmax output, cross-entropy)
Colours: x w1 layer-1 blue, the activation red, x w2 layer-2 teal, the loss ochre (dashed); vectors black.
Run: python s2-chain-series.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
from matplotlib.patches import FancyBboxPatch
from nn_style import Canvas, MUTED, BLUE, TEAL, OCHRE

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, EDGE, GHOSTC = "#b3302f", "#111111", "#cfcfcf"
R = 58
YF, YB = 230, 470

# worked example (same numbers as the Go deeper box)
x, w1, w2, y = 2.0, 0.5, 1.0, 1.0
z = w1 * x
h = 1 / (1 + np.exp(-z))
yh = w2 * h
L = (y - yh) ** 2
dL = -2 * (y - yh)
sp = h * (1 - h)
g_w1, g_w2 = dL * w2 * sp * x, dL * h


def loss_node(c, p, label=r"$\mathcal{L}$", ec=EDGE):
    c.ax.add_patch(FancyBboxPatch((p[0] - R, p[1] - R), 2 * R, 2 * R, boxstyle="round,pad=0,rounding_size=18",
                                  fc="white", ec=ec, lw=4.0, zorder=3))
    c.text(p[0], p[1], label, fs=40, color=ec)


def chain(stem, nodes, steps, upto=None, back=False, numbers=None, reuse=None, notes=None, width=None, boxes=True, height=None):
    """nodes: [(label, icon)], icon in (None, 'sigmoid', 'identity', 'exp', 'loss').
    steps: [(fwd label, bwd label, colour, dashed)] between consecutive nodes."""
    n = len(nodes)
    XS = [150 + k * 455 for k in range(n)]
    W_ = width or XS[-1] + 150
    c = Canvas(W_, height or ((840 if notes else 700) if (back or numbers) else 420))
    m = n if upto is None else upto
    for k in range(m - 1):
        a, b = XS[k], XS[k + 1]
        fl, bl, col, dashed = steps[k]
        c.arrow((a, YF), (b, YF), R, R, color=col, lw=4.2, head=28, ls=(0, (6, 4)) if dashed else "-")
        c.text((a + b) / 2, YF - 52, fl, fs=30, color=col)
        if numbers and numbers.get("step") and numbers["step"][k]:
            c.text((a + b) / 2, YF - 112, numbers["step"][k], fs=22, color=col)
        if back:
            c.arrow((b - R - 20, YB), (a + R + 20, YB), 0, 0, color=col, lw=4.2, head=28,
                    ls=(0, (6, 4)) if dashed else "-")
            c.text((a + b) / 2, YB + 64, bl, fs=27, color=col)
            if numbers and numbers.get("bwd"):
                c.text((a + b) / 2, YB + 128, numbers["bwd"][k], fs=22, color=col)
            if reuse and k in reuse and boxes:
                c.ax.add_patch(FancyBboxPatch(((a + b) / 2 - 195, YB + 18), 390, 96,
                                              boxstyle="round,pad=0,rounding_size=14", fc="none", ec=EDGE,
                                              lw=2.6, ls=(0, (4, 3)), zorder=8))
            if reuse and k in reuse:
                c.text((a + b) / 2, YB + 145, reuse[k], fs=19, color=MUTED)
    for k in range(m):
        lab, icon = nodes[k]
        if icon == "loss":
            loss_node(c, (XS[k], YF))
        elif icon:
            c.node((XS[k], YF), R, icon=icon, icon_color=ACT)
            c.text(XS[k], YF - R - 46, lab, fs=32)
        else:
            c.node((XS[k], YF), R, label=lab, fs=38)
        if numbers:
            c.text(XS[k], YF + R + 40, numbers["fwd"][k], fs=22, color=MUTED)
    if notes:
        for xx, yy, s_, col in notes:
            c.text(xx, yy, s_, fs=26, color=col)
    c.ax.set_xlim(0, W_)
    c.save(stem, OUT)


REG_NODES = [(r"$x$", None), (r"$z$", None), (r"$h$", "sigmoid"), (r"$\hat{y}$", None), (r"$\mathcal{L}$", "loss")]
REG_STEPS = [(r"$\times\, w_1$", r"$\frac{\partial z}{\partial w_1} = x$", BLUE, False),
             (r"$\sigma(\cdot)$", r"$\frac{\partial h}{\partial z} = \sigma'(z)$", ACT, False),
             (r"$\times\, w_2$", r"$\frac{\partial \hat{y}}{\partial h} = w_2$", TEAL, False),
             (r"$(y - \hat{y})^2$", r"$\frac{\partial \mathcal{L}}{\partial \hat{y}} = -2(y - \hat{y})$", OCHRE, True)]

if __name__ == "__main__":
    # 0: one path through the single-hidden network
    c = Canvas(1300, 1060)
    rows = [900, 540, 170]
    xs_in, xs_h = [350, 650, 950], [350, 650, 950]
    PI, PH = 0, 1                                      # the path: input 1 -> hidden unit 2 -> output
    for i, xa in enumerate(xs_in):
        for j, xb in enumerate(xs_h):
            on = i == PI and j == PH
            c.arrow((xa, rows[0]), (xb, rows[1]), R, R, color=BLUE if on else GHOSTC, lw=4.2 if on else 2.4,
                    head=26 if on else 18, z=3 if on else 1)
    for j, xb in enumerate(xs_h):
        on = j == PH
        c.arrow((xb, rows[1]), (650, rows[2]), R, R, color=TEAL if on else GHOSTC, lw=4.2 if on else 2.4,
                head=26 if on else 18, z=3 if on else 1)
    for i, xa in enumerate(xs_in):
        on = i == PI
        c.node((xa, rows[0]), R, label=[r"$x_1$", r"$x_j$", r"$x_d$"][i], fs=36, ec=EDGE if on else GHOSTC,
               label_color=EDGE if on else GHOSTC)
    for j, xb in enumerate(xs_h):
        on = j == PH
        c.node((xb, rows[1]), R, icon="sigmoid", icon_color=ACT if on else GHOSTC, ec=EDGE if on else GHOSTC)
    c.node((650, rows[2]), R, icon="identity", icon_color=ACT)
    c.text(430, 720, r"$w_1$", fs=34, color=BLUE)
    c.text(700, 360, r"$w_2$", fs=34, color=TEAL)
    c.text(650 + R + 30, rows[1] - 70, r"$z \rightarrow h$", fs=28, ha="left")
    c.text(650 + R + 30, rows[2], r"$\hat{y}$", fs=34, ha="left")
    c.text(120, rows[0], r"$\mathrm{inputs}$", fs=24, color=MUTED, ha="left")
    c.text(120, rows[1], r"$\mathrm{hidden}$", fs=24, color=MUTED, ha="left")
    c.text(120, rows[2], r"$\mathrm{output}$", fs=24, color=MUTED, ha="left")
    c.save("s2-chain-0-path", OUT)

    chain("s2-chain-1-forward", REG_NODES, REG_STEPS, upto=4)
    chain("s2-chain-2-loss", REG_NODES, REG_STEPS)
    chain("s2-chain-3-backward", REG_NODES, REG_STEPS, back=True)
    num = {"fwd": [r"$x = 2$", rf"$z = {z:.0f}$", rf"$h = {h:.3f}$", rf"$\hat{{y}} = {yh:.3f}$", rf"$\mathcal{{L}} = {L:.3f}$"],
           "bwd": [rf"$= {x:.0f}$", rf"$= {sp:.3f}$", rf"$= {w2:.0f}$", rf"$= {dL:.3f}$"]}
    chain("s2-chain-4-numbers", REG_NODES, REG_STEPS, back=True, numbers=num,
          notes=[(1060, 780, rf"$\frac{{\partial \mathcal{{L}}}}{{\partial w_1}} = ({dL:.3f})({w2:.0f})({sp:.3f})({x:.0f}) = {g_w1:.3f}"
                             rf"\qquad \frac{{\partial \mathcal{{L}}}}{{\partial w_2}} = ({dL:.3f})({h:.3f}) = {g_w2:.3f}$", EDGE)])
    # the three number frames for the slide click-through, all the height of s2-chain-4-numbers so they line up
    chain("s2-chain-4a-fwd-numbers", REG_NODES, REG_STEPS, back=True, numbers={"fwd": num["fwd"]}, height=840)
    chain("s2-chain-4b-bwd-numbers", REG_NODES, REG_STEPS, back=True, numbers=num, height=840)
    # v2: the step values (w1, w2 and the target y) above each forward step, in that step's colour
    step = [rf"$w_1 = {w1}$", None, rf"$w_2 = {w2:.0f}$", rf"$y = {y:.0f}$"]
    chain("s2-chain-4a-fwd-numbers-v3", REG_NODES, REG_STEPS, back=True, numbers={"fwd": num["fwd"], "step": step}, height=840)
    chain("s2-chain-4b-bwd-numbers-v2", REG_NODES, REG_STEPS, back=True, numbers={**num, "step": step}, height=840)
    chain("s2-chain-4-numbers-v2", REG_NODES, REG_STEPS, back=True, numbers={**num, "step": step},
          notes=[(1060, 780, rf"$\frac{{\partial \mathcal{{L}}}}{{\partial w_1}} = ({dL:.3f})({w2:.0f})({sp:.3f})({x:.0f}) = {g_w1:.3f}"
                             rf"\qquad \frac{{\partial \mathcal{{L}}}}{{\partial w_2}} = ({dL:.3f})({h:.3f}) = {g_w2:.3f}$", EDGE)])
    chain("s2-chain-5-reuse", REG_NODES, REG_STEPS, back=True,
          reuse={0: r"$\mathrm{stored\ input}$", 1: r"$\mathrm{from\ stored}\ h\!:\ h(1-h)$",
                 2: r"$\mathrm{a\ weight\ we\ have}$", 3: r"$\mathrm{computed\ once,\ reused}$"})
    chain("s2-chain-5-reuse-v2", REG_NODES, REG_STEPS, back=True, boxes=False,      # v2: no dashed boxes
          reuse={0: r"$\mathrm{stored\ input}$", 1: r"$\mathrm{from\ stored}\ h\!:\ h(1-h)$",
                 2: r"$\mathrm{a\ weight\ we\ have}$", 3: r"$\mathrm{computed\ once,\ reused}$"})
    BIN_NODES = [(r"$x$", None), (r"$z_1$", None), (r"$h$", "sigmoid"), (r"$z_2$", None), (r"$\hat{y}$", "sigmoid"),
                 (r"$\mathcal{L}$", "loss")]
    BIN_STEPS = REG_STEPS[:3] + [
        (r"$\sigma(\cdot)$", r"$\frac{\partial \hat{y}}{\partial z_2} = \hat{y}(1-\hat{y})$", ACT, False),
        (r"$\mathrm{BCE}$", r"$\frac{\partial \mathcal{L}}{\partial \hat{y}} = \frac{\hat{y} - y}{\hat{y}(1-\hat{y})}$", OCHRE, True)]
    BIN_STEPS[0] = (r"$\times\, w_1$", r"$\frac{\partial z_1}{\partial w_1} = x$", BLUE, False)
    BIN_STEPS[1] = (r"$\sigma(\cdot)$", r"$\frac{\partial h}{\partial z_1} = \sigma'(z_1)$", ACT, False)
    BIN_STEPS[2] = (r"$\times\, w_2$", r"$\frac{\partial z_2}{\partial h} = w_2$", TEAL, False)
    chain("s2-chain-6-binary", BIN_NODES, BIN_STEPS, back=True,
          notes=[(150 + 4.5 * 455, 760, r"$\mathrm{together}\!:\ \frac{\partial \mathcal{L}}{\partial z_2} = \hat{y} - y$", OCHRE)])
    MC_NODES = [(r"$x$", None), (r"$z_1$", None), (r"$h$", "sigmoid"), (r"$\mathbf{z}_2$", None),
                (r"$\hat{\mathbf{y}}$", "exp"), (r"$\mathcal{L}$", "loss")]
    MC_STEPS = [BIN_STEPS[0], BIN_STEPS[1],
                (r"$\times\, \mathbf{w}_2$", r"$\frac{\partial \mathbf{z}_2}{\partial h} = \mathbf{w}_2$", TEAL, False),
                (r"$\mathrm{softmax}(\cdot)$", r"$\frac{\partial \hat{\mathbf{y}}}{\partial \mathbf{z}_2}$", ACT, False),
                (r"$\mathrm{CE}$", r"$\frac{\partial \mathcal{L}}{\partial \hat{\mathbf{y}}}$", OCHRE, True)]
    chain("s2-chain-7-multiclass", MC_NODES, MC_STEPS, back=True,
          notes=[(150 + 4.2 * 455, 770, r"$\mathrm{together}\!:\ \frac{\partial \mathcal{L}}{\partial \mathbf{z}_2} = \hat{\mathbf{y}} - \mathbf{y}\ \ (K\ \mathrm{numbers})$", OCHRE),
                 (150 + 1.6 * 455, 770, r"$\frac{\partial \mathcal{L}}{\partial h} = \sum_k (\hat{y}_k - y_k)\, w_{2,k}$", TEAL)])
    print("wrote", OUT, round(g_w1, 3), round(g_w2, 3), round(dL, 3), round(sp, 3))
