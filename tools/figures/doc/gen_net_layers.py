"""
Layer-coloured network figures (standard NN style, nn_style.py).

Colour = layer: everything that belongs to layer l (its weight arrows W^(l) and its bias b^(l)) is drawn in
that layer's colour; nodes, inputs and activations stay black/grey. Biases are short stub arrows into each unit
(no "1" nodes). Rows are named on the left and sized on the right. The matrix view uses pale tints of the same
colours, so each arrow bundle matches its box.

  python gen_net_layers.py [outdir]
writes
  s1-net-single-hidden.png/.svg      d inputs -> H hidden -> 1 output
  s1-net-single-hidden-k.png/.svg    d inputs -> H hidden -> K outputs (classification head)
  s1-mlp-two-hidden.png/.svg         d -> H1 -> H2 -> K
  s1-net-matrices.png/.svg           the matrix view of the single-hidden net (pale layer tints)
  s1-net-and-matrices.png            network and matrices side by side
  s1-net-build.gif + s1-net-build-frames/step-NN.png   progressive build (for the doc / Quarto fragments)
"""
import os
import sys
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle
from nn_style import Canvas, EDGE, MUTED, BLUE, TEAL, PLUM

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
LAYER = [BLUE, TEAL, PLUM]          # colour of layer 1, 2, 3
GHOST = "#e4e4e4"                   # not-yet-revealed elements in the build
ACT = "#b3302f"                     # the activation function g (red, inside each unit)


def tint(hexcol, t):
    h = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((255 + (h - 255) * t).astype(int))


# ------------------------------------------------------------------ generic network
def draw_net(c, rows, xs_rows, names, sizes, labels, step=None, steps=None, hi_unit=None, pdims=None, zinfo=None, full=True, dx=0, ftitle=None, out_act="sigmoid"):
    """rows: y of each row (bottom = inputs). xs_rows: node xs per row. names: left row names. sizes: right size tags.
    labels: per layer (W label, b label, W label position). step/steps: progressive build (None = everything).
    pdims: per layer (W dims, b dims) shown on the right between the rows, in that layer's colour.
    zinfo: per layer (z symbol, input symbol, W symbol, b symbol, z dims): the pre-activation, small, under the
    row names (z in red, xW + b in the layer colour) and its shape under the right-hand size tag (red).
    full: False = simple version (network and row names only). dx: shift of the whole network (x)."""
    xs_rows = [[x + dx for x in xs] for xs in xs_rows]
    labels = [(w, b, (p[0] + dx, p[1])) for w, b, p in labels]
    R, RB = 62, 9
    L = len(rows) - 1

    def on(key):
        return step is None or steps.index(key) <= step

    def col(key, colour):
        return colour if on(key) else GHOST

    # weights (drawn first, nodes cover their ends)
    for l in range(L):
        y0, y1 = rows[l], rows[l + 1]
        key = f"W{l + 1}"
        for i, xt in enumerate(xs_rows[l + 1]):
            for xs in xs_rows[l]:
                k2 = key
                if hi_unit is not None and l == 0 and step is not None and steps[step] == "W1-one":
                    k2 = "W1-one" if i == hi_unit else key
                c.arrow((xs, y0), (xt, y1), R, R, color=col(k2 if k2 == "W1-one" else key, LAYER[l]),
                        lw=3.0, head=22)
        # bias stubs
        for xt in xs_rows[l + 1]:
            p0 = (xt + 1.55 * R, y1 + 1.25 * R)
            c.arrow(p0, (xt, y1), 0, R, color=col(f"b{l + 1}", LAYER[l]), lw=3.0, head=20)
            c.ax.plot([p0[0]], [p0[1]], "o", ms=RB, color=col(f"b{l + 1}", LAYER[l]), zorder=2)
        wl, bl, wpos = labels[l]
        c.text(*wpos, wl, fs=34, color=col(key, LAYER[l]))
        xr = xs_rows[l + 1][-1]
        c.text(xr + 1.55 * R + 22, y1 + 1.25 * R + 18, bl, fs=30, color=col(f"b{l + 1}", LAYER[l]), ha="left")
    # nodes
    for l, (y, xs) in enumerate(zip(rows, xs_rows)):
        for k, x in enumerate(xs):
            if l == 0:
                lab = [r"$x_1$", r"$x_j$", r"$x_d$"][k] if len(xs) == 3 else None
                c.node((x, y), R, label=lab, fs=38, ec=EDGE if on("x") else GHOST,
                       label_color=EDGE if on("x") else GHOST)
            else:
                # unit first appears blank (weighted sum + bias), then its activation is applied (red curve)
                there, act = on(f"z{l}"), on(f"g{l}")
                if act:
                    ic = out_act if l == len(rows) - 1 else "sigmoid"
                    c.node((x, y), R, icon=ic, icon_color=ACT)
                else:
                    c.node((x, y), R, ec=EDGE if there else GHOST)
        # ellipses between the drawn nodes (rows of 3 only)
        if len(xs) == 3:
            for a, b in ((0, 1), (1, 2)):
                c.dots((xs[a] + xs[b]) / 2, y, fs=26, color="#555555" if on("x" if l == 0 else f"z{l}") else GHOST)
        # the row's name and size describe the activation h, so they appear with g (after the blank units)
        key = "x" if l == 0 else f"g{l}"
        c.text(70, y, names[l], fs=32, ha="left", color=EDGE if on(key) else GHOST)
        if full:
            c.text(c.W - 40, y, sizes[l], fs=24, ha="right", fontweight="bold", color=EDGE if on(key) else GHOST)
        if l > 0:          # the activation function, marked like W and b: red g(.) left of the row
            glab = {"identity": r"$\mathrm{id}(\cdot)$", "exp": r"$\mathrm{softmax}(\cdot)$"}.get(
                out_act, r"$g(\cdot)$") if l == len(rows) - 1 else r"$g(\cdot)$"
            c.text(xs[0] - R - 22, y, glab, fs=28, ha="right", color=ACT if on(f"g{l}") else GHOST)
    # the whole network is the function f: a muted overall label centred above it (not a row)
    if ftitle:
        c.text(float(np.mean(xs_rows[-1])), rows[-1] - 135, ftitle, fs=26, color=MUTED)
    if not full:
        return
    # parameter shapes, right column, centred between the rows they connect (b above W, as in the diagram)
    if pdims:
        for l, (wd, bd) in enumerate(pdims):
            ym = (rows[l] + rows[l + 1]) / 2
            c.text(c.W - 40, ym + 22, bd, fs=20, ha="right", color=col(f"b{l + 1}", LAYER[l]))
            c.text(c.W - 40, ym + 66, wd, fs=20, ha="right", color=col(f"W{l + 1}", LAYER[l]))
    # activation and pre-activation formulas under the row names: vectors black, W and b in the layer colour,
    # only g in red (as inside the units); z's shape under the size tag (black)
    if zinfo:
        rend = c.fig.canvas.get_renderer()
        inv = c.ax.transData.inverted()

        def seq(x, y, pieces):
            for s_, colr in pieces:
                t = c.ax.text(x, y, s_, fontsize=17, color=colr, ha="left", va="baseline", zorder=7)
                x = inv.transform((t.get_window_extent(rend).x1, 0))[0]

        for l, (zs, xs_, ws, bs, zd, hs) in enumerate(zinfo):
            ga, za = on(f"g{l + 1}"), on(f"z{l + 1}")
            k_g, k_z = (EDGE if ga else GHOST), (EDGE if za else GHOST)
            k_r = ACT if ga else GHOST
            fn = r"$g($"
            if l == len(zinfo) - 1:
                fn = {"identity": r"$\mathrm{id}($", "exp": r"$\mathrm{softmax}($"}.get(out_act, r"$g($")
            seq(70, rows[l + 1] + 76, [(hs + r"$\,=\,$", k_g), (fn + zs + r"$)$", k_r)])
            seq(70, rows[l + 1] + 118, [(zs + r"$\,=\,$" + xs_, k_z),
                                        (ws + r"$\,+\,$" + bs, LAYER[l] if za else GHOST)])
            # right: the activation's shape (black) above the pre-activation's (red), level with the formulas
            c.text(c.W - 40, rows[l + 1] + 70, hs + r"$\!:\ $" + zd, fs=17, ha="right", color=k_g, va="baseline")
            c.text(c.W - 40, rows[l + 1] + 112, zs + r"$\!:\ $" + zd, fs=17, ha="right", color=k_z,
                   va="baseline")
    # column headers over the two label columns
    yh = rows[-1] - 115
    c.text(70, yh - 15, r"$\mathit{Activation\ vector\ at\ layer}\ \ell$", fs=17, ha="left", color=MUTED)
    c.text(c.W - 40, yh - 15, r"$\mathit{Dimension\ at\ layer}\ \ell$", fs=17, ha="right", color=MUTED)


# layout: full = room for the formula / shape columns, network centred; simple = network and row names only
DX1 = {True: 180, False: -100}           # single-hidden figures: shift of the network
W1 = {True: 1880, False: 1320}
DX2 = {True: 180, False: -100}           # two-hidden figures
W2 = {True: 1920, False: 1360}
SUF = {True: "", False: "-simple"}


def single(c, step=None, steps=None, hi_unit=None, full=True):
    dx = DX1[full]
    xs = [460, 760, 1060]
    draw_net(c, rows=[860, 520, 175], xs_rows=[xs, xs, [760]],
             names=[r"$\mathbf{x}$", r"$\mathbf{h}^{(1)}$", r"$\hat{y}$"],
             sizes=[r"$\mathbf{Inputs}\!:\ 1 \times d$", r"$\mathbf{Hidden\ units}\!:\ 1 \times H$", r"$\mathbf{Output}\!:\ 1 \times 1$"],
             labels=[(r"$\mathbf{W}^{(1)}$", r"$\mathbf{b}^{(1)}$", (335, 690)),
                     (r"$\mathbf{w}^{(2)}$", r"$b^{(2)}$", (510, 330))],
             pdims=[(r"$\mathbf{W}^{(1)}\!:\, d \times H$", r"$\mathbf{b}^{(1)}\!:\, 1 \times H$"),
                    (r"$\mathbf{w}^{(2)}\!:\, H \times 1$", r"$b^{(2)}\!:\, 1 \times 1$")],
             zinfo=[(r"$\mathbf{z}^{(1)}$", r"$\mathbf{x}$", r"$\mathbf{W}^{(1)}$", r"$\mathbf{b}^{(1)}$", r"$1 \times H$", r"$\mathbf{h}^{(1)}$"), (r"$z^{(2)}$", r"$\mathbf{h}^{(1)}$", r"$\mathbf{w}^{(2)}$", r"$b^{(2)}$", r"$1 \times 1$", r"$\hat{y}$")],
             step=step, steps=steps, hi_unit=hi_unit, full=full, dx=dx, ftitle=r"$f(\mathbf{x})$", out_act="identity")


def single_fig(full=True):
    c = Canvas(W1[full], 1000)
    single(c, full=full)
    c.save("s1-net-single-hidden" + SUF[full], OUT)


def k_class_fig(full=True):
    dx = DX1[full]
    c = Canvas(W1[full], 1000)
    xs = [460, 760, 1060]
    draw_net(c, rows=[860, 520, 175], xs_rows=[xs, xs, [610, 910]],
             names=[r"$\mathbf{x}$", r"$\mathbf{h}^{(1)}$", r"$\hat{\mathbf{y}}$"],
             sizes=[r"$\mathbf{Inputs}\!:\ 1 \times d$", r"$\mathbf{Hidden\ units}\!:\ 1 \times H$", r"$\mathbf{Outputs}\!:\ 1 \times K$"],
             labels=[(r"$\mathbf{W}^{(1)}$", r"$\mathbf{b}^{(1)}$", (335, 690)),
                     (r"$\mathbf{W}^{(2)}$", r"$\mathbf{b}^{(2)}$", (440, 330))],
             pdims=[(r"$\mathbf{W}^{(1)}\!:\, d \times H$", r"$\mathbf{b}^{(1)}\!:\, 1 \times H$"),
                    (r"$\mathbf{W}^{(2)}\!:\, H \times K$", r"$\mathbf{b}^{(2)}\!:\, 1 \times K$")],
             zinfo=[(r"$\mathbf{z}^{(1)}$", r"$\mathbf{x}$", r"$\mathbf{W}^{(1)}$", r"$\mathbf{b}^{(1)}$", r"$1 \times H$", r"$\mathbf{h}^{(1)}$"), (r"$\mathbf{z}^{(2)}$", r"$\mathbf{h}^{(1)}$", r"$\mathbf{W}^{(2)}$", r"$\mathbf{b}^{(2)}$", r"$1 \times K$", r"$\hat{\mathbf{y}}$")],
             full=full, dx=dx, ftitle=r"$\mathbf{f}(\mathbf{x})$", out_act="exp")
    c.dots(760 + dx, 175, fs=26)
    for x, s in ((610, r"$\hat{y}_1$"), (910, r"$\hat{y}_K$")):
        c.text(x + dx + 100, 175 - 62, s, fs=30)
    c.save("s1-net-single-hidden-k" + SUF[full], OUT)


def two_hidden(c, step=None, steps=None, full=True):
    dx = DX2[full]
    xs = [480, 780, 1080]
    draw_net(c, rows=[1170, 850, 530, 190], xs_rows=[xs, xs, xs, [630, 930]],
             names=[r"$\mathbf{x}$", r"$\mathbf{h}^{(1)}$", r"$\mathbf{h}^{(2)}$", r"$\hat{\mathbf{y}}$"],
             sizes=[r"$\mathbf{Inputs}\!:\ 1 \times d$", r"$\mathbf{Hidden\ units}\!:\ 1 \times H_1$", r"$\mathbf{Hidden\ units}\!:\ 1 \times H_2$",
                    r"$\mathbf{Outputs}\!:\ 1 \times K$"],
             labels=[(r"$\mathbf{W}^{(1)}$", r"$\mathbf{b}^{(1)}$", (365, 1010)),
                     (r"$\mathbf{W}^{(2)}$", r"$\mathbf{b}^{(2)}$", (365, 690)),
                     (r"$\mathbf{W}^{(3)}$", r"$\mathbf{b}^{(3)}$", (470, 345))],
             pdims=[(r"$\mathbf{W}^{(1)}\!:\, d \times H_1$", r"$\mathbf{b}^{(1)}\!:\, 1 \times H_1$"),
                    (r"$\mathbf{W}^{(2)}\!:\, H_1 \times H_2$", r"$\mathbf{b}^{(2)}\!:\, 1 \times H_2$"),
                    (r"$\mathbf{W}^{(3)}\!:\, H_2 \times K$", r"$\mathbf{b}^{(3)}\!:\, 1 \times K$")],
             zinfo=[(r"$\mathbf{z}^{(1)}$", r"$\mathbf{x}$", r"$\mathbf{W}^{(1)}$", r"$\mathbf{b}^{(1)}$", r"$1 \times H_1$", r"$\mathbf{h}^{(1)}$"), (r"$\mathbf{z}^{(2)}$", r"$\mathbf{h}^{(1)}$", r"$\mathbf{W}^{(2)}$", r"$\mathbf{b}^{(2)}$", r"$1 \times H_2$", r"$\mathbf{h}^{(2)}$"), (r"$\mathbf{z}^{(3)}$", r"$\mathbf{h}^{(2)}$", r"$\mathbf{W}^{(3)}$", r"$\mathbf{b}^{(3)}$", r"$1 \times K$", r"$\hat{\mathbf{y}}$")],
             step=step, steps=steps, full=full, dx=dx, ftitle=r"$\mathbf{f}(\mathbf{x})$", out_act="exp")
    c.dots(780 + dx, 190, fs=26, color="#555555" if step is None or steps.index("z3") <= step else GHOST)


def two_hidden_fig(full=True):
    c = Canvas(W2[full], 1300)
    two_hidden(c, full=full)
    c.save("s1-mlp-two-hidden" + SUF[full], OUT)


STEPS2 = ["x", "W1", "b1", "z1", "g1", "W2", "b2", "z2", "g2", "W3", "b3", "z3", "g3"]


def build_two(full=True):
    """Progressive build of the two-hidden-layer net: per layer weights, biases, blank units, then red activation."""
    import matplotlib.pyplot as plt
    fdir = f"{OUT}/s1-mlp-two-hidden-build{SUF[full]}-frames"
    os.makedirs(fdir, exist_ok=True)
    paths = []
    for k in range(len(STEPS2)):
        c = Canvas(W2[full], 1300)
        two_hidden(c, step=k, steps=STEPS2, full=full)
        p = f"{fdir}/step-{k + 1:02d}.png"
        c.fig.savefig(p, dpi=150, facecolor="white")
        plt.close(c.fig)
        paths.append(p)
    pal = [Image.open(p).convert("RGB").convert("P", palette=Image.ADAPTIVE, colors=96) for p in paths]
    pal[0].save(f"{OUT}/s1-mlp-two-hidden-build{SUF[full]}.gif", save_all=True, append_images=pal[1:],
                duration=[1200] * (len(pal) - 1) + [3000], loop=0)


# ------------------------------------------------------------------ matrix view
def matrices_fig():
    c = Canvas(1500, 1000)
    S = 46                                         # cell size

    def mat(x0, yc, r, k, fc, title, shape):
        y0 = yc - r * S / 2
        for i in range(r):
            for j in range(k):
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc, ec="#8a8a8a", lw=1.6, zorder=2))
        c.text(x0 + k * S / 2, y0 - 50, title, fs=30)
        c.text(x0 + k * S / 2, yc + r * S / 2 + 45, shape, fs=22, color=MUTED)
        return x0 + k * S

    def op(x, y, s):
        if s == "g":                               # "apply g" arrow
            c.text(x, y, r"$\longrightarrow$", fs=34, color="#555555")
            c.text(x, y - 38, r"$g$", fs=28, color="#555555")
        else:
            c.text(x, y, s, fs=34, color="#555555")

    grey = "#f1f1f1"
    p1, p2 = tint(LAYER[0], 0.28), tint(LAYER[1], 0.28)
    # layer 1:  x (1xd) . W1 (dxH) + b1 (1xH) -> g -> h (1xH)
    y = 300
    e = mat(60, y, 1, 4, grey, r"$\mathbf{x}$", r"$1\times d$")
    op(e + 45, y, r"$\times$")
    e = mat(e + 90, y, 4, 3, p1, r"$\mathbf{W}^{(1)}$", r"$d\times H$")
    op(e + 45, y, r"$+$")
    e = mat(e + 90, y, 1, 3, p1, r"$\mathbf{b}^{(1)}$", r"$1\times H$")
    op(e + 70, y, "g")
    mat(e + 140, y, 1, 3, grey, r"$\mathbf{h}^{(1)}$", r"$1\times H$")
    # layer 2:  h (1xH) . w2 (Hx1) + b2 -> g -> f
    y = 760
    e = mat(60, y, 1, 3, grey, r"$\mathbf{h}^{(1)}$", r"$1\times H$")
    op(e + 45, y, r"$\times$")
    e = mat(e + 90, y, 3, 1, p2, r"$\mathbf{w}^{(2)}$", r"$H\times 1$")
    op(e + 45, y, r"$+$")
    e = mat(e + 90, y, 1, 1, p2, r"$b^{(2)}$", r"$1$")
    op(e + 70, y, "g")
    mat(e + 140, y, 1, 1, grey, r"$\hat{y}$", r"$1$")
    c.save("s1-net-matrices", OUT)


def combo_fig():
    a = Image.open(f"{OUT}/s1-net-single-hidden.png").convert("RGB")
    b = Image.open(f"{OUT}/s1-net-matrices.png").convert("RGB")
    b = b.resize((int(b.width * a.height / b.height), a.height), Image.LANCZOS)
    w = Image.new("RGB", (a.width + b.width, a.height), "white")
    w.paste(a, (0, 0))
    w.paste(b, (a.width, 0))
    w.save(f"{OUT}/s1-net-and-matrices.png")


# ------------------------------------------------------------------ progressive build
STEPS = ["x", "W1-one", "W1", "b1", "z1", "g1", "W2", "b2", "z2", "g2"]


def build(full=True):
    fdir = f"{OUT}/s1-net-build{SUF[full]}-frames"
    os.makedirs(fdir, exist_ok=True)
    paths = []
    for k in range(len(STEPS)):
        c = Canvas(W1[full], 1000)
        single(c, step=k, steps=STEPS, hi_unit=1, full=full)
        if STEPS[k] == "W1-one":               # one unit's weights: row i of W^(1)
            c.text(760 + DX1[full] + 130, 520 - 95, r"$h_i$", fs=30, color=LAYER[0])
        stem = f"step-{k + 1:02d}"
        c.fig.savefig(f"{fdir}/{stem}.png", dpi=150, facecolor="white")
        import matplotlib.pyplot as plt
        plt.close(c.fig)
        paths.append(f"{fdir}/{stem}.png")
    frames = [Image.open(p).convert("RGB") for p in paths]
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=96) for f in frames]
    dur = [500] + [1400] * (len(pal) - 2) + [3000]  # the opening frame (inputs only) is short
    pal[0].save(f"{OUT}/s1-net-build{SUF[full]}.gif", save_all=True, append_images=pal[1:], duration=dur, loop=0)


# ------------------------------------------------------------------ same body, three heads
def heads_fig():
    """Regression / yes-no / K classes: the body (layer 1, blue) is identical; only the head (layer 2, green) changes."""
    c = Canvas(2100, 1000)
    R = 34
    panels = [(360, "regression", 1, None, r"$\hat{y} \in \mathbb{R}$"),
              (1050, "yes/no", 1, "sigmoid", r"$P(y = 1)$"),
              (1740, r"one\ of\ K\ classes", 3, "softmax", r"$p_1 \dots p_K\ \ (\mathrm{sum} = 1)$")]
    for cx, title, k, squash, out in panels:
        xin = [cx - 120, cx, cx + 120]
        xh = [cx - 195, cx - 65, cx + 65, cx + 195]
        xo = [cx] if k == 1 else [cx - 130, cx, cx + 130]
        Yi, Yh, Yo = 860, 600, 330
        for a in xin:
            for b in xh:
                c.arrow((a, Yi), (b, Yh), R, R, color=LAYER[0], lw=2.2, head=16)
        for a in xh:
            for b in xo:
                c.arrow((a, Yh), (b, Yo), R, R, color=LAYER[1], lw=2.6, head=18)
        for a in xin:
            c.node((a, Yi), R, lw=4)
        for a in xh:
            c.node((a, Yh), R, icon="sigmoid", lw=4, icon_color=ACT)
        for a in xo:
            ic = {"sigmoid": "sigmoid", "softmax": "exp", None: "identity"}[squash]
            c.node((a, Yo), R + 6, icon=ic, lw=4.5, ec=LAYER[1], icon_color=ACT)
        head_lab = {None: r"$\mathrm{identity}$", "sigmoid": r"$\mathrm{sigmoid}\ \sigma$",
                    "softmax": r"$\mathrm{softmax}$"}[squash]
        c.text(cx, Yo - 85, head_lab, fs=26, color=LAYER[1])     # the output squash, in the head colour
        c.text(cx, Yo - 155, out, fs=28)
        c.text(cx, 70, rf"$\mathbf{{{title.replace('/', '/')}}}$" if "\\" in title else rf"$\mathbf{{{title}}}$", fs=32)
    for xd in (705, 1395):
        c.ax.plot([xd, xd], [130, 920], ls=(0, (2, 4)), color="#cccccc", lw=2)
    c.save("s1-three-heads", OUT)


# ------------------------------------------------------------------ shapes through the two-hidden-layer net
def dims_fig():
    """One observation flowing up the network: the vector at each layer (grey) and the matrices that map
    one to the next (pale layer colour). Example sizes d=5, H1=4, H2=3, K=2; same rows as s1-mlp-two-hidden."""
    from matplotlib.patches import Rectangle, FancyArrowPatch
    c = Canvas(1400, 1300)
    S = 44
    dims = [("x", r"$\mathbf{x}$", 5, r"$1\times d$"), ("h1", r"$\mathbf{h}^{(1)}$", 4, r"$1\times H_1$"),
            ("h2", r"$\mathbf{h}^{(2)}$", 3, r"$1\times H_2$"), ("f", r"$\hat{\mathbf{y}}$", 2, r"$1\times K$")]
    rows = [1170, 850, 530, 190]
    XV = 330                                            # centre of the vectors
    for (key, name, n, shape), y in zip(dims, rows):
        x0 = XV - n * S / 2
        for j in range(n):
            c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc="#eeeeee", ec="#777777", lw=1.6, zorder=3))
        c.text(70, y, name, fs=32, ha="left")
        c.text(XV, y + 58, shape, fs=24, color=MUTED)
    for l in range(3):
        y0, y1 = rows[l], rows[l + 1]
        ym = (y0 + y1) / 2
        n_in, n_out = dims[l][2], dims[l + 1][2]
        c.ax.add_patch(FancyArrowPatch((XV, y0 - S / 2 - 50), (XV, y1 + S / 2 + 72), arrowstyle="-|>",
                                       mutation_scale=26, lw=3.4, color=LAYER[l], zorder=2))
        # W^(l): n_in x n_out, and b^(l): 1 x n_out, pale tint of the layer colour
        xw = 640
        SM = 34                                     # matrix cell size
        c.text(xw - 45, ym, r"$\times$", fs=30, color="#555555")
        for i in range(n_in):
            for j in range(n_out):
                c.ax.add_patch(Rectangle((xw + j * SM, ym - n_in * SM / 2 + i * SM), SM, SM, fc=tint(LAYER[l], 0.28),
                                         ec="#8a8a8a", lw=1.4, zorder=3))
        c.text(xw + n_out * SM / 2, ym - n_in * SM / 2 - 32, rf"$\mathbf{{W}}^{{({l + 1})}}$", fs=28, color=LAYER[l])
        c.text(xw + n_out * SM / 2, ym + n_in * SM / 2 + 28, [r"$d\times H_1$", r"$H_1\times H_2$", r"$H_2\times K$"][l],
               fs=22, color=MUTED)
        xb = xw + n_out * SM + 90
        c.text(xb - 45, ym, r"$+$", fs=30, color="#555555")
        for j in range(n_out):
            c.ax.add_patch(Rectangle((xb + j * SM, ym - SM / 2), SM, SM, fc=tint(LAYER[l], 0.28), ec="#8a8a8a", lw=1.4, zorder=3))
        c.text(xb + n_out * SM / 2, ym - 46, rf"$\mathbf{{b}}^{{({l + 1})}}$", fs=28, color=LAYER[l])
        c.text(xb + n_out * SM / 2, ym + 46, [r"$1\times H_1$", r"$1\times H_2$", r"$1\times K$"][l], fs=22, color=MUTED)
        xg = xb + n_out * SM + 60
        c.text(xg, ym, r"$\rightarrow\ g(\cdot)$", fs=30, color=ACT, ha="left")
    c.save("s1-mlp-two-hidden-dims", OUT)


if __name__ == "__main__":
    for full in (True, False):
        single_fig(full); k_class_fig(full); two_hidden_fig(full); build(full); build_two(full)
    matrices_fig()
    combo_fig()
    heads_fig()
    dims_fig()
    print("wrote", OUT)
