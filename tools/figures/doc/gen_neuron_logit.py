"""s1-neuron-logit(-simple): the neuron figure in classical logistic-regression notation (beta, beta_0, eta, p-hat)."""
"""s1-neuron(-simple)-v2: as s1-neuron, plus labels 'pre-activation' on z and 'activation (output)' on h."""
import sys
sys.argv=[sys.argv[0]]+sys.argv[1:]
from gen_neuron_xor import *
from gen_neuron_xor import seq, ACT, EDGE, PALE
def neuron_logit(full=False):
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
        c.text(m[0] + 10, m[1] + dy, [r"$\beta_1$", r"$\beta_j$", r"$\beta_p$"][k], fs=34, color=BLUE)
        c.text(m[0] - 48, m[1] + dy + 2, r"$\times$", fs=24, color=PALE)        # each input is multiplied by its weight
    for ya, yb in ((140, 380), (380, 620)):
        c.text(140, (ya + yb) / 2, r"$\vdots$", fs=30, color="#555555")
    b0 = (640, 640)                                   # bias stub, as in the network figures
    c.arrow(b0, S, 0, 78, color=BLUE, lw=3.6, head=26)
    c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=BLUE)
    c.text(660, 700, r"$\beta_0$", fs=36, color=BLUE)
    c.text(588, 702, r"$+$", fs=26, color=PALE)                                  # ... and the bias is added
    c.arrow(S, G, 78, R, lw=3.6, head=26)
    c.text((S[0] + G[0]) / 2, 330, r"$\eta$", fs=36)
    c.arrow(G, Hn, R, R, lw=3.6, head=26)
    for k, p in enumerate(xs):
        c.node(p, R, label=[r"$x_1$", r"$x_j$", r"$x_p$"][k], fs=38)
    c.node(S, 78, label=r"$\Sigma$", fs=44)
    c.node(G, R, icon="sigmoid", icon_color=ACT)
    c.text(G[0], G[1] + 100, r"$\sigma(\cdot)$", fs=32, color=ACT)
    c.node(Hn, R, label=r"$\hat{p}$", fs=40)
    c.text(140, 745, r"$\mathrm{predictors}$", fs=26, color=MUTED)
    c.text(1330, 480, r"$\mathrm{probability}$", fs=26, color=MUTED)
    c.text(1330, 530 if not full else 520, r"$P(y = 1 \mid \mathbf{x})$", fs=22, color=MUTED)
    c.text((S[0] + G[0]) / 2, 235 if full else 262, r"$\mathrm{linear\ predictor\ (log\text{-}odds)}$", fs=24, color=MUTED)
    if full:
        f = 20                                         # shapes, small, next to what they describe
        c.text(140, 790, r"$\mathbf{x}\!:\ 1 \times d$", fs=f, color=EDGE)
        c.text(420, 595, r"$\mathbf{w}\!:\ d \times 1$", fs=f, color=BLUE)
        c.text(640, 745, r"$b\!:\ 1 \times 1$", fs=f, color=BLUE)
        c.text((S[0] + G[0]) / 2, 285, r"$z\!:\ 1 \times 1$", fs=f, color=EDGE)
        c.text(1330, 568, r"$h\!:\ 1 \times 1$", fs=f, color=EDGE)

    # both formulas on one row (vectors black, w and b blue, the activation g(z) red)
    seq(c, 750, 940 if full else 815, [(r"$\eta\,=\,$", EDGE), (r"$\beta_0$", BLUE), (r"$\,+\,\mathbf{x}$", EDGE), (r"$\boldsymbol{\beta},$", BLUE),
                                        (r"$\qquad \hat{p}\,=\,$", EDGE), (r"$\sigma(\eta)$", ACT)], fs=34, ha="center")
    c.save("s1-neuron-logit" + ("" if full else "-simple"), OUT)



if __name__ == "__main__":
    neuron_logit(False)
