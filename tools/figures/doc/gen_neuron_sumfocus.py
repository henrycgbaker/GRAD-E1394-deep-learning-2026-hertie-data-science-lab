"""s1-neuron-simple-sumfocus: step 1 of zfocus: only the weighted sum (inputs, weights, Sigma, xw) highlighted; the bias, z and
everything after greyed out. (zfocus then adds + b -> z.)
zfocus note: s1-neuron-simple-v2 with everything after z (g, h, the h = g(z) formula) greyed out, so only
the weighted sum + bias -> z is highlighted (for S4: the conv so far only computes z).
v2 note: s1-neuron(-simple)-v2: as s1-neuron, plus labels 'pre-activation' on z and 'activation (output)' on h."""
import sys
sys.argv=[sys.argv[0]]+sys.argv[1:]
from gen_neuron_xor import *
from gen_neuron_xor import seq, ACT, EDGE, PALE
LG = "#cfcfcf"
def neuron_v2(full=False):
    """One artificial neuron: inputs -> weighted sum (z) -> activation g (red) -> h.
    full=True adds the two formulas (only g in red; w, b in the layer-1 blue) and every shape (z's in red)."""
    c = Canvas(1500, 1000 if full else 880)
    R = 62
    xs = [(140, 140), (140, 380), (140, 620)]
    S, G, Hn = (640, 380), (980, 380), (1330, 380)
    for p in xs:
        c.arrow(p, S, R, 78, color=BLUE, lw=3.6, head=26)
    for k, (p, dy) in enumerate(zip(xs, (-58, -42, 30))):
        m = (np.array(p) + np.array(S)) / 2
        c.text(m[0] + 10, m[1] + dy, [r"$w_1$", r"$w_j$", r"$w_d$"][k], fs=34, color=BLUE)
        c.text(m[0] - 48, m[1] + dy + 2, r"$\times$", fs=24, color=PALE)        # each input is multiplied by its weight
    for ya, yb in ((140, 380), (380, 620)):
        c.text(140, (ya + yb) / 2, r"$\vdots$", fs=30, color="#555555")
    b0 = (640, 640)                                   # bias stub, as in the network figures
    c.arrow(b0, S, 0, 78, color=LG, lw=3.6, head=26)
    c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=LG)
    c.text(640, 700, r"$b$", fs=36, color=LG)
    c.text(596, 702, r"$+$", fs=26, color=LG)                                  # ... and the bias is added
    c.arrow(S, G, 78, R, lw=3.6, head=26, color=LG)
    c.text((S[0] + G[0]) / 2, 330, r"$z$", fs=36, color=LG)
    c.arrow(G, Hn, R, R, lw=3.6, head=26, color=LG)
    for k, p in enumerate(xs):
        c.node(p, R, label=[r"$x_1$", r"$x_j$", r"$x_d$"][k], fs=38)
    c.node(S, 78, label=r"$\Sigma$", fs=44)
    c.node(G, R, icon="sigmoid", icon_color=LG, ec=LG)
    c.text(G[0], G[1] + 100, r"$g(\cdot)$", fs=32, color=LG)
    c.node(Hn, R, label=r"$h$", fs=40, ec=LG, label_color=LG)
    c.text(140, 745, r"$\mathrm{inputs}$", fs=26, color=MUTED)
    c.text(1330, 480, r"$\mathrm{activation}$", fs=26, color=LG)
    c.text(1330, 530 if not full else 520, r"$\mathrm{(output)}$", fs=22, color=LG)
    c.text((S[0] + G[0]) / 2, 235 if full else 262, r"$\mathrm{pre\text{-}activation}$", fs=24, color=LG)
    if full:
        f = 20                                         # shapes, small, next to what they describe
        c.text(140, 790, r"$\mathbf{x}\!:\ 1 \times d$", fs=f, color=EDGE)
        c.text(420, 595, r"$\mathbf{w}\!:\ d \times 1$", fs=f, color=BLUE)
        c.text(640, 745, r"$b\!:\ 1 \times 1$", fs=f, color=BLUE)
        c.text((S[0] + G[0]) / 2, 285, r"$z\!:\ 1 \times 1$", fs=f, color=EDGE)
        c.text(1330, 568, r"$h\!:\ 1 \times 1$", fs=f, color=EDGE)

    # both formulas on one row (vectors black, w and b blue, the activation g(z) red)
    seq(c, 750, 940 if full else 815, [(r"$z\,=\,$", LG), (r"$\mathbf{x}$", EDGE), (r"$\mathbf{w}$", BLUE), (r"$\,+\,b,$", LG),
                                        (r"$\qquad h\,=\,$", LG), (r"$g(z)$", LG)], fs=34, ha="center")
    c.save("s1-neuron-simple-sumfocus", OUT)



if __name__ == "__main__":
    neuron_v2(False)
