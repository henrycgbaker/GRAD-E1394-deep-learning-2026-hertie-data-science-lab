"""s1-matmul-v4-*: one layer as matrices, house style v2 (row-vector convention).
Static:  -1 one observation, one unit   -2 one observation, all units   -3 a batch
Dynamic: -1-dot.gif   element-wise products of row i and column j, then summed (+ b, then g)
         -2-scan.gif  the columns of W in turn, each time with all of x
         -3-batch.gif row i x column j, filling z_ij and h_ij cell by cell
Colours: data and activations are grey (x, z, h are vectors -> black/grey); W and b layer-1 blue
(one shade per unit); only g(.) is red.
Run: python s1-matmul-v4.py [outdir]
"""
import sys, os, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s1_common import Canvas, grid, outline, tint, BLUE, MUTED, INK, ACT
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
n, d, H = 5, 8, 3
S = 46
I, J = 2, 1
UNIT = [tint(BLUE, t) for t in (0.25, 0.5, 0.8)]
XG, XLITE, ZG, HG = "#d6d6d6", "#ededed", "#d6d6d6", "#bdbdbd"
DARK = "#555555"
CANVAS_W = 2300


def g_arrow(c, x, y, fs=34):
    c.text(x, y, r"$\longrightarrow$", fs=fs, color=DARK)
    c.text(x, y - 40, r"$g(\cdot)$", fs=fs - 6, color=ACT)


def opx(c, x, y, s, fs=34):
    c.text(x, y, s, fs=fs, color=DARK)


def draw(mode, st=None, strip=False):
    """st: dynamic state dict or None for the static figure."""
    st = st or {}
    extra = 300 if strip else 0
    c = Canvas(CANVAS_W, 900 + extra)
    yc = 430
    yX = yc - (I + 0.5) * S
    yW = yc - d * S / 2

    def head(x, w, s):
        c.text(x + w / 2, yW - (115 if mode < 3 else 48), s, fs=30)

    def shape(x, w, s, sym=None, col=None):
        if sym and mode < 3:                            # the indexed piece, just under the full name
            c.text(x + w / 2, yW - 52, sym, fs=27, color=col or INK)
        c.text(x + w / 2, yW + d * S + 58 + (95 if mode == 3 else 0), s, fs=22, color=MUTED)

    # ---------------- X
    x0 = 330
    if mode == 3:
        fx = lambda i, j: XG if i == I else XLITE                                   # noqa: E731
    else:
        fx = lambda i, j: XG if i == I else None                                    # noqa: E731
    grid(c, x0, yX, n, d, S, fx)
    if mode == 3:                                       # the rest of the dataset, fading out below the batch
        for r, a in enumerate((0.55, 0.32, 0.15)):
            for j in range(d):
                c.ax.add_patch(Rectangle((x0 + j * S, yX + (n + r) * S), S, S, fc=XLITE, ec="#bbbbbb",
                                         lw=1.2, alpha=a, zorder=1))
        c.text(x0 - 22, yX + (n + 1.5) * S, r"$\mathrm{rest\ of\ the\ dataset}$", fs=18, ha="right",
               color="#aaaaaa")
    rowcol = st.get("row", I)
    hl_row = st.get("hl_row", True)
    if hl_row:
        outline(c, x0, yX + rowcol * S, 1, d, S, INK if st.get("flash") else DARK, lw=5 if st.get("flash") else 4)
    if mode == 1 and "k" in st:                         # the pair being multiplied
        k = st["k"]
        outline(c, x0 + k * S, yX + I * S, 1, 1, S, INK, lw=5, z=6)
    head(x0, d * S, r"$\mathbf{X}$")
    left = {1: r"$\mathrm{row}\ \mathbf{x}_i$", 2: r"$\mathrm{row}\ \mathbf{x}_i$",
            3: r"$\mathrm{matrix}\ \mathbf{X}$"}[mode]
    c.text(x0 - 22, yX + (I + 0.5) * S if mode < 3 else yX + n * S / 2, left, fs=24, ha="right", color=DARK)
    shape(x0, d * S, r"$1 \times d$" if mode < 3 else r"$n \times d$",
          r"$\mathbf{x}_i$" if mode < 3 else r"$\mathbf{X}$", DARK)
    opx(c, x0 + d * S + 60, yc, r"$\times$")

    # ---------------- W
    xw = x0 + d * S + 120
    if mode == 1:
        fw = lambda i, j: UNIT[1] if j == J else None                               # noqa: E731
    else:
        fw = lambda i, j: UNIT[j]                                                   # noqa: E731
    grid(c, xw, yW, d, H, S, fw)
    col = st.get("col", J if mode == 1 else None)
    if col is not None:
        outline(c, xw + col * S, yW, d, 1, S, BLUE, lw=5)
    if mode == 1:
        if "k" in st:
            outline(c, xw + J * S, yW + st["k"] * S, 1, 1, S, INK, lw=5, z=6)
    head(xw, H * S, r"$\mathbf{W}$")
    shape(xw, H * S, r"$d \times 1$" if mode == 1 else r"$d \times H$",
          r"$\mathbf{w}_j$" if mode == 1 else r"$\mathbf{W}$", BLUE)
    opx(c, xw + H * S + 60, yc, r"$+$")

    # ---------------- b
    xb = xw + H * S + 120
    fb = (lambda i, j: UNIT[1] if j == J else None) if mode == 1 else (lambda i, j: UNIT[j])   # noqa: E731
    grid(c, xb, yc - S / 2, 1, H, S, fb)
    if col is not None:                                 # the bias entry that goes with the highlighted column
        outline(c, xb + col * S, yc - S / 2, 1, 1, S, BLUE, lw=5)
    head(xb, H * S, r"$\mathbf{b}$")
    shape(xb, H * S, r"$1 \times 1$" if mode == 1 else r"$1 \times H$",
          r"$b_j$" if mode == 1 else r"$\mathbf{b}$", BLUE)
    opx(c, xb + H * S + 60, yc, r"$=$")

    # ---------------- Z, H
    xz = xb + H * S + 120
    xh = xz + H * S + 170
    zf = st.get("z", None)      # set of (i, j) filled; None = static default
    hf = st.get("h", None)
    if zf is None:
        zf = {(I, J)} if mode == 1 else ({(I, j) for j in range(H)} if mode == 2 else
                                         {(i, j) for i in range(n) for j in range(H)})
    if hf is None:
        hf = zf
    grid(c, xz, yX, n, H, S, lambda i, j: ZG if (i, j) in zf else None)
    grid(c, xh, yX, n, H, S, lambda i, j: HG if (i, j) in hf else None)
    if mode == 1:
        pass
    elif mode == 2:
        outline(c, xz, yX + I * S, 1, H, S, DARK)
        outline(c, xh, yX + I * S, 1, H, S, DARK)
    else:
        if "row" in st:                                 # dynamic batch: the cell being filled
            outline(c, xz + st["col"] * S, yX + st["row"] * S, 1, 1, S, INK, lw=4.5, z=6)
            outline(c, xh + st["col"] * S, yX + st["row"] * S, 1, 1, S, INK, lw=4.5, z=6)
        if hl_row:
            outline(c, xz, yX + rowcol * S, 1, H, S, DARK, lw=3)
            outline(c, xh, yX + rowcol * S, 1, H, S, DARK, lw=3)
    head(xz, H * S, r"$\mathbf{Z}$")
    head(xh, H * S, r"$\mathbf{H}$")
    g_arrow(c, xz + H * S + 85, yc)
    right = {1: r"$\mathrm{element}\ h_{ij}$", 2: r"$\mathrm{row}\ \mathbf{h}_i$",
             3: r"$\mathrm{matrix}\ \mathbf{H}$"}[mode]
    c.text(xh + H * S + 20, yX + (I + 0.5) * S if mode < 3 else yX + n * S / 2, right, fs=24, ha="left", color=DARK)
    zs = {1: r"$1 \times 1$", 2: r"$1 \times H$", 3: r"$n \times H$"}[mode]
    shape(xz, H * S, zs, {1: r"$z_{ij}$", 2: r"$\mathbf{z}_i$", 3: r"$\mathbf{Z}$"}[mode], DARK)
    shape(xh, H * S, zs, {1: r"$h_{ij}$", 2: r"$\mathbf{h}_i$", 3: r"$\mathbf{H}$"}[mode], DARK)

    # ---------------- product strip (dot-product animation)
    if strip:
        ys = yW + d * S + 190
        xs0 = x0
        P = 66
        c.text(xs0 - 22, ys + P / 2, r"$x_{ik}\,w_{kj}$", fs=24, ha="right", color=DARK)
        kk = st.get("k", -1)
        done = st.get("done", -1)
        for k in range(d):
            fc = tint(BLUE, 0.18) if k <= done else None
            c.ax.add_patch(Rectangle((xs0 + k * (P + 10), ys), P, P, fc=fc or "#fbfbfb",
                                     ec=INK if k == kk else ("#8a8a8a" if fc else "#dddddd"),
                                     lw=4 if k == kk else 1.4, ls="-" if fc else (0, (3, 3)), zorder=3))
            if k <= done:
                c.text(xs0 + k * (P + 10) + P / 2, ys + P / 2, rf"${k + 1}$", fs=18, color=DARK, z=6)
        xe = xs0 + d * (P + 10) + 30
        stage = st.get("stage", "")
        if stage in ("sum", "bias", "g"):
            c.text(xe + 10, ys + P / 2, r"$\sum_k$", fs=30, color=DARK, ha="left")
            c.text(xe + 130, ys + P / 2, r"$\rightarrow\ z_{ij}$", fs=28, color=INK, ha="left")
        if stage in ("bias", "g"):
            c.text(xe + 360, ys + P / 2, r"$+\ b_j$", fs=28, color=BLUE, ha="left")
        if stage == "g":
            c.text(xe + 530, ys + P / 2, r"$\rightarrow$", fs=28, color=DARK, ha="left")
            c.text(xe + 610, ys + P / 2, r"$g(\cdot)$", fs=28, color=ACT, ha="left")
            c.text(xe + 780, ys + P / 2, r"$\rightarrow\ h_{ij}$", fs=28, color=INK, ha="left")

    W_, y_top, y_bot = max(xh + H * S + 300, 1500 if strip else 0), yW - (205 if mode < 3 else 140), yW + d * S + 110 + extra + (95 if mode == 3 else 0)
    c.ax.set_xlim(0, W_)
    c.ax.set_ylim(y_bot, y_top)
    c.fig.set_size_inches(W_ / 150, (y_bot - y_top) / 150)
    return c


def png(c):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=100, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def gif(frames, durs, name):
    w = max(f.width for f in frames)
    h = max(f.height for f in frames)
    fr = []
    for f in frames:
        b = Image.new("RGB", (w, h), "white")
        b.paste(f, (0, 0))
        fr.append(b.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    fr[0].save(f"{OUT}/{name}", save_all=True, append_images=fr[1:], duration=durs, loop=0, optimize=True)


if __name__ == "__main__":
    for m in (1, 2, 3):
        draw(m).save(f"s1-matmul-v4-{m}", OUT)

    # 1: dot product, element by element, then sum, + b, g
    fr, du = [], []
    fr.append(png(draw(1, {"z": set(), "h": set()}, strip=True))); du.append(1200)
    for k in range(d):
        fr.append(png(draw(1, {"z": set(), "h": set(), "k": k, "done": k}, strip=True))); du.append(650)
    fr.append(png(draw(1, {"z": {(I, J)}, "h": set(), "done": d - 1, "stage": "sum"}, strip=True))); du.append(1200)
    fr.append(png(draw(1, {"z": {(I, J)}, "h": set(), "done": d - 1, "stage": "bias"}, strip=True))); du.append(1200)
    fr.append(png(draw(1, {"done": d - 1, "stage": "g"}, strip=True))); du.append(2600)
    gif(fr, du, "s1-matmul-v4-1-dot.gif")

    # 2: scan the columns, each time with all of x
    fr, du = [], []
    fr.append(png(draw(2, {"z": set(), "h": set(), "col": None}))); du.append(1000)
    for j in range(H):
        z = {(I, jj) for jj in range(j)}
        fr.append(png(draw(2, {"z": z, "h": z, "col": j, "flash": True}))); du.append(500)
        fr.append(png(draw(2, {"z": z | {(I, j)}, "h": z | {(I, j)}, "col": j}))); du.append(1000)
    fr.append(png(draw(2, {"col": None}))); du.append(2400)
    gif(fr, du, "s1-matmul-v4-2-scan.gif")

    # 3: batch, cell by cell
    fr, du = [], []
    fr.append(png(draw(3, {"z": set(), "h": set(), "hl_row": False}))); du.append(1000)
    done = set()
    for i in range(n):
        for j in range(H):
            done = done | {(i, j)}
            fr.append(png(draw(3, {"z": set(done), "h": set(done), "row": i, "col": j}))); du.append(380)
    fr.append(png(draw(3, {"hl_row": False}))); du.append(2400)
    gif(fr, du, "s1-matmul-v4-3-batch.gif")
    print("wrote", OUT)
