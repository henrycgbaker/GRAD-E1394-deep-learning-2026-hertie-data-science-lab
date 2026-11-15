"""s1-mlp-two-hidden-dims-v2: one observation flowing up the network, with the matrices of each layer.
v3: one output unit with identity activation (was K softmax outputs).
v2: the activation reads g(.) (softmax(.) at the output), and a pale dashed arrow carries each layer's
output (after g) up to become the next layer's input. Run: python s1-mlp-dims-v2.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from matplotlib.patches import Rectangle, FancyArrowPatch
from nn_style import Canvas, MUTED
from gen_net_layers import LAYER, tint, ACT

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
c = Canvas(1400, 1300)
S = 44
dims = [(r"$\mathbf{x}$", 5, r"$1\times d$"), (r"$\mathbf{h}^{(1)}$", 4, r"$1\times H_1$"),
        (r"$\mathbf{h}^{(2)}$", 3, r"$1\times H_2$"), (r"$\hat{y}$", 1, r"$1\times 1$")]
rows = [1170, 850, 530, 190]
XV = 330
for (name, n, shape), y in zip(dims, rows):
    x0 = XV - n * S / 2
    for j in range(n):
        c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc="#eeeeee", ec="#777777", lw=1.6, zorder=3))
    c.text(70, y, name, fs=32, ha="left")
    c.text(XV, y + 58, shape, fs=24, color=MUTED)
for l in range(3):
    y0, y1 = rows[l], rows[l + 1]
    ym = (y0 + y1) / 2
    n_in, n_out = dims[l][1], dims[l + 1][1]
    c.ax.add_patch(FancyArrowPatch((XV, y0 - S / 2 - 50), (XV, y1 + S / 2 + 72), arrowstyle="-|>",
                                   mutation_scale=26, lw=3.4, color=LAYER[l], zorder=2))
    xw, SM = 640, 34
    c.text(xw - 45, ym, r"$\times$", fs=30, color="#555555")
    for i in range(n_in):
        for j in range(n_out):
            c.ax.add_patch(Rectangle((xw + j * SM, ym - n_in * SM / 2 + i * SM), SM, SM, fc=tint(LAYER[l], 0.28),
                                     ec="#8a8a8a", lw=1.4, zorder=3))
    c.text(xw + n_out * SM / 2, ym - n_in * SM / 2 - 32, (rf"$\mathbf{{W}}^{{({l + 1})}}$" if l < 2 else r"$\mathbf{w}^{(3)}$"), fs=28, color=LAYER[l])
    c.text(xw + n_out * SM / 2, ym + n_in * SM / 2 + 28, [r"$d\times H_1$", r"$H_1\times H_2$", r"$H_2\times 1$"][l],
           fs=22, color=MUTED)
    xb = xw + n_out * SM + 90
    c.text(xb - 45, ym, r"$+$", fs=30, color="#555555")
    for j in range(n_out):
        c.ax.add_patch(Rectangle((xb + j * SM, ym - SM / 2), SM, SM, fc=tint(LAYER[l], 0.28), ec="#8a8a8a", lw=1.4,
                                 zorder=3))
    c.text(xb + n_out * SM / 2, ym - 46, (rf"$\mathbf{{b}}^{{({l + 1})}}$" if l < 2 else r"$b^{(3)}$"), fs=28, color=LAYER[l])
    c.text(xb + n_out * SM / 2, ym + 46, [r"$1\times H_1$", r"$1\times H_2$", r"$1\times 1$"][l], fs=22, color=MUTED)
    xg = xb + n_out * SM + 50
    c.text(xg, ym, r"$\rightarrow$", fs=30, color="#555555", ha="left")
    act = r"$g(\cdot)$" if l < 2 else r"$\mathrm{id}(\cdot)$"
    c.text(xg + 80, ym, act, fs=30, color=ACT, ha="left")
    # the output of g becomes the next layer's input: pale dashed path up to that row, then left to the vector
    xc = xg + 80 + (45 if l < 2 else 55)
    xe = XV + dims[l + 1][1] * S / 2 + 18
    c.ax.plot([xc, xc], [ym - 34, y1], color="#c4c4c4", lw=2.4, ls=(0, (5, 4)), zorder=1)
    c.ax.add_patch(FancyArrowPatch((xc, y1), (xe, y1), arrowstyle="-|>", mutation_scale=22, lw=2.4,
                                   color="#c4c4c4", ls=(0, (5, 4)), zorder=1))
c.save("s1-mlp-two-hidden-dims-v3", OUT)
print("wrote", OUT)
