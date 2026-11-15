"""s4-units-{fc,conv}-step{1,2,3} (+ .gif): the layer drawn as units, built up in three clicks, the same for both.
  step 1  linear: inputs x_1..x_7 -> Sigma nodes (z_j), every arrow blue, the weight's size shown by thickness
  step 2  + bias: one blue bias stub into each Sigma (FC: b_1..b_4, one per unit; conv: the same b for every unit)
  step 3  + activation: Sigma -> g (ReLU, red) -> h_j, exactly as in the one-neuron figure above
FC: 7 inputs fully connected to 4 units, 28 weights with very different sizes (seeded) -> very different thicknesses.
Conv: 5 units, each wired to a window of 3 neighbouring inputs with the SAME three weights (-1, +2, -1) -> the same
thin-thick-thin pattern repeats. Bias and activation are drawn identically in both: only the wiring differs."""
import os
from s4_web_common import *

ACT = "#b3302f"
n, R = 7, 46
XS = [170 + i * 225 for i in range(n)]
YI, YS, YG, YH = 1010, 650, 390, 130
W_CAN, H_CAN = 2120, 1120


def lw_of(w, wmax):
    return 1.0 + 9.0 * abs(w) / wmax


def frame(kind, step):
    c = Canvas(W_CAN, H_CAN)
    if kind == "fc":
        rng = np.random.default_rng(11)
        k = 4
        HX = [XS[1] + j * (XS[5] - XS[1]) / (k - 1) for j in range(k)]
        Wm = rng.choice([0.15, 0.3, 0.6, 1.0, 1.6, 2.4, 3.0], size=(n, k))
        wmax = Wm.max()
        for i, x in enumerate(XS):
            for j, hx in enumerate(HX):
                c.arrow((x, YI), (hx, YS), rp=R, rq=R, color=BLUE, lw=lw_of(Wm[i, j], wmax), head=12)
        blab = [rf"$b_{j + 1}$" for j in range(k)]
    else:
        kern = [-1, 2, -1]
        k = n - 2
        HX = [XS[j + 1] for j in range(k)]
        for j, hx in enumerate(HX):
            for d in range(3):
                c.arrow((XS[j + d], YI), (hx, YS), rp=R, rq=R, color=BLUE, lw=lw_of(kern[d], 2), head=14)
        blab = [r"$b$"] * k
    for i, x in enumerate(XS):
        c.node((x, YI), r=R, label=rf"$x_{i + 1}$", fs=28)
    for j, hx in enumerate(HX):
        c.node((hx, YS), r=R, label=r"$\Sigma$", fs=32)
        c.text(hx + 62, YS - 62, rf"$z_{j + 1}$", fs=26, ha="left")
        if step >= 2:
            b0 = (hx - 120, YS - 120)
            c.arrow(b0, (hx, YS), 0, R, color=BLUE, lw=3.2, head=18)
            c.ax.plot([b0[0]], [b0[1]], "o", ms=9, color=BLUE)
            c.text(b0[0] - 8, b0[1] - 40, blab[j], fs=26, color=BLUE)
        if step >= 3:
            c.arrow((hx, YS), (hx, YG), R, R, lw=3.2, head=20)
            c.node((hx, YG), r=R, icon="relu", icon_color=ACT)
            c.arrow((hx, YG), (hx, YH), R, R, lw=3.2, head=20)
            c.node((hx, YH), r=R, label=rf"$h_{j + 1}$", fs=28)
    lx = XS[-1] + 110
    c.text(lx, YI, T("inputs"), fs=26, color=MUTED, ha="left")
    c.text(lx, YS, T("weighted sums") if step == 1 else T("pre-activations").replace("-", "") if False else r"$\mathrm{pre}$-$\mathrm{activations}$" if step >= 2 else "", fs=26, color=MUTED, ha="left")
    if step >= 3:
        c.text(lx, YG, r"$g = \mathrm{ReLU}$", fs=26, color=ACT, ha="left")
        c.text(lx, YH, T("activations"), fs=26, color=MUTED, ha="left")
    name = f"s4-units-{kind}-step{step}"
    c.save(name, OUT)
    return f"{OUT}/{name}.png"


for kind in ("fc", "conv"):
    pngs = [frame(kind, s) for s in (1, 2, 3)]
    ims = [Image.open(p).convert("RGB") for p in pngs]
    w = 1300
    ims = [im.resize((w, int(w * im.height / im.width)), Image.LANCZOS) for im in ims]
    ims[0].save(f"{OUT}/s4-units-{kind}-steps.gif", save_all=True, append_images=ims[1:], duration=[1800, 1800, 3000],
                loop=0)
