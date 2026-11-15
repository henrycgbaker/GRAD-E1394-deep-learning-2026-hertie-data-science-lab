"""s4-new-figs: the new S4 v2 figures (house style, s34_common).
  s4-image-numbers     a EuroSAT tile -> a zoomed patch -> the same patch as numbers (the road is a band of high numbers)
  s4-image-channels    the tile split into its R, G, B grids: shape (C, H, W)
  s4-shuffled-pair     the tile and the same pixels shuffled by one fixed permutation
  s4-local-reuse       one small window on the tile, and the same window somewhere else
  s4-kernel-worked     first position of the sliding kernel with the nine products written out
  s4-hand-kernels      four hand-designed kernels and what each does to the tile
  s4-stride            a 3x3 kernel at stride 2 on a 5x5 image: four positions, a 2x2 map
  s4-smallcnn-blocks   SmallCNN as blocks: channels go up, resolution goes down
  s4-shift-demo        shift the input: the feature map shifts, the pooled value does not
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from s34_common import (Canvas, grid, grey_cells, rect, tint, harrow, slab, box, BLUE, TEAL, OCHRE, TERRA,
                        PLUM, SAGE, MUTED, TEXT, OUT)

T = lambda s: r"$\mathrm{" + s.replace(" x ", r" \times ").replace(" ", r"\ ") + "}$"                    # noqa: E731  upright label
TILE = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("RGB"))
GREY = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("L"))
DIV = LinearSegmentedColormap.from_list("div", [BLUE, "white", TERRA])
WK = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
SIGN = lambda v: f"{v:+d}" if v else "0"                                     # noqa: E731


def show(c, img, x, y, s, lw=2.5, **kw):
    c.ax.imshow(img, extent=(x, x + s, y + s, y), zorder=2, interpolation="nearest", **kw)
    rect(c, x, y, s, s, fc="none", lw=lw, z=3)


PMAP = LinearSegmentedColormap.from_list("plum", ["white", PLUM])   # feature maps: one hue, deeper = larger


def kgrey(K, shared=True):
    """Kernel cells in ONE hue (blue = weights, as in S2): smallest weight pale, largest deep."""
    lo, hi = float(np.min(K)), float(np.max(K))
    f = (lambda v: 0.5) if hi == lo else (lambda v: (v - lo) / (hi - lo))
    return ([[tint(BLUE, 0.12 + 0.72 * f(v)) for v in row] for row in K], None)


def ydiv(Y, m):
    """Feature-map cells in ONE hue (plum): 0 white, m deep (non-negative maps)."""
    return [[tint(PLUM, 0.75 * max(v, 0) / m) for v in row] for row in Y]


def labels(c, x, y_top, y_bot, title, sym, dims):
    c.text(x, y_top - 50, T(title), fs=32)
    c.text(x, y_bot + 70, sym, fs=40)
    c.text(x, y_bot + 132, dims, fs=25, color=MUTED)


# ---------------------------------------------------------------- 1a image -> patch -> numbers
def image_numbers():
    r0, c0, n = 17, 20, 8                       # the patch: the road crossing the top-left corner
    P = GREY[r0:r0 + n, c0:c0 + n]
    c = Canvas(2100, 800)
    S = 600
    show(c, TILE, 50, 80, S)
    k = S / 64
    rect(c, 50 + c0 * k, 80 + r0 * k, n * k, n * k, fc="none", ec=OCHRE, lw=6, z=6)
    PX = 760
    show(c, P, PX, 80, S, cmap="gray", vmin=0, vmax=255)
    rect(c, PX, 80, S, S, fc="none", ec=OCHRE, lw=6, z=6)
    cell = S / n
    NX = 1450
    fcs, tcs = grey_cells(P, 0, 255)
    grid(c, NX, 80, P, cell, fcs=fcs, tc=tcs, fmt="{:d}", fs=19)
    harrow(c, (50 + S + 22, 80 + S / 2), (PX - 22, 80 + S / 2), lw=4)
    harrow(c, (PX + S + 22, 80 + S / 2), (NX - 22, 80 + S / 2), lw=4)
    c.text(50 + S / 2, 80 + S + 55, T("one tile: 64 x 64 pixels"), fs=28)
    c.text(PX + S / 2, 80 + S + 55, T("zoom in: 8 x 8 pixels"), fs=28)
    c.text(NX + S / 2, 80 + S + 55, T("the window as numbers"), fs=28)
    c.save("s4-image-numbers", OUT)


# ---------------------------------------------------------------- 1b channels
def image_channels():
    c = Canvas(2100, 720)
    S = 520
    show(c, TILE, 50, 90, S)
    c.text(50 + S / 2 + 30, 90 + S + 55, r"$X:\ (C, H, W) = (3, 64, 64)$", fs=25)
    harrow(c, (50 + S + 25, 90 + S / 2), (690, 90 + S / 2), lw=4)
    for i, (name, col) in enumerate((("R", TERRA), ("G", SAGE), ("B", BLUE))):
        x = 720 + i * 460
        cm = LinearSegmentedColormap.from_list(name, ["#111111", tint(col, 0.9), "white"])
        show(c, TILE[:, :, i], x, 90, 420, cmap=cm, vmin=0, vmax=255)
        rect(c, x, 90, 420, 420, fc="none", ec=col, lw=5, z=5)
        c.text(x + 210, 90 + 420 + 55, T(name) + r"$:\ (64, 64)$", fs=30, color=col)
    c.save("s4-image-channels", OUT)


# ---------------------------------------------------------------- 2 shuffled pair
def shuffled_pair():
    rng = np.random.default_rng(0)
    perm = rng.permutation(64 * 64)
    SH = TILE.reshape(-1, 3)[perm].reshape(64, 64, 3)
    c = Canvas(1900, 800)
    S = 600
    show(c, TILE, 60, 80, S)
    show(c, SH, 1240, 80, S)
    harrow(c, (60 + S + 40, 80 + S / 2), (1240 - 40, 80 + S / 2), lw=4)
    c.text(950, 80 + S / 2 - 50, T("same pixels,"), fs=26, color=MUTED)
    c.text(950, 80 + S / 2 + 50, T("one fixed shuffle"), fs=26, color=MUTED)
    c.text(60 + S / 2, 80 + S + 55, r"$X$", fs=40)
    c.text(1240 + S / 2, 80 + S + 55, r"$X$" + T(" shuffled"), fs=40)
    c.save("s4-shuffled-pair", OUT)


# ---------------------------------------------------------------- wishes: local, reused
def local_reuse():
    c = Canvas(1700, 800)
    S = 600
    k = S / 64
    show(c, TILE, 60, 80, S)
    rect(c, 60 + 6 * k, 80 + 2 * k, 10 * k, 10 * k, fc="none", ec=OCHRE, lw=7, z=6)
    c.text(60 + S / 2, 80 + S + 55, T("1. look locally"), fs=34)
    show(c, TILE, 1040, 80, S)
    for (r, q) in ((2, 6), (2, 44), (30, 24), (48, 6), (46, 46)):
        rect(c, 1040 + q * k, 80 + r * k, 10 * k, 10 * k, fc="none", ec=OCHRE, lw=7, z=6)
    c.text(1040 + S / 2, 80 + S + 55, T("2. reuse it everywhere"), fs=34)
    c.save("s4-local-reuse", OUT)


# ---------------------------------------------------------------- 3 worked numbers
def kernel_worked():
    X = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0]])
    Y = np.array([[(X[i:i + 3, j:j + 3] * WK).sum() for j in range(3)] for i in range(3)])
    CELL = 110
    XX, XY, WX, WY, YX, YY = 60, 110, 860, 220, 1440, 220
    c = Canvas(1930, 1130)
    fx, tx = grey_cells(X, 0, 1)
    grid(c, XX, XY, X, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=34)
    grid(c, WX, WY, WK, CELL, fcs=kgrey(WK)[0], tc=kgrey(WK)[1], fmt=SIGN, fs=27)
    gy = ydiv(Y, 3)
    fy = [[gy[i][j] if (i, j) == (0, 0) else "white" for j in range(3)] for i in range(3)]
    grid(c, YX, YY, Y, CELL, fcs=fy, fs=34, outline="#9aa3ad", outline_lw=1.6,
         tc=[[TEXT if (i, j) == (0, 0) else "white" for j in range(3)] for i in range(3)])
    rect(c, XX, XY, 3 * CELL, 3 * CELL, fc="none", ec=OCHRE, lw=8, z=8)
    rect(c, YX, YY, CELL, CELL, fc="none", ec=OCHRE, lw=8, z=8)
    labels(c, XX + 2.5 * CELL, XY, XY + 5 * CELL, "image", r"$X$", r"$5 \times 5$")
    labels(c, WX + 1.5 * CELL, WY, WY + 3 * CELL, "kernel", r"$W$", r"$3 \times 3$")
    labels(c, YX + 1.5 * CELL, YY, YY + 3 * CELL, "feature map", r"$X \star W$", r"$3 \times 3$")
    c.text((XX + 5 * CELL + WX) / 2, WY + 1.5 * CELL, r"$\star$", fs=56)
    c.text((WX + 3 * CELL + YX) / 2, WY + 1.5 * CELL, r"$=$", fs=56)
    # the nine products, one row of the window per term, in the kernel's colours
    y = 990
    rows = [(TEXT, r"0{\cdot}(-1) + 0{\cdot}(-1) + 0{\cdot}(-1)"), (TEXT, r"0{\cdot}0 + 0{\cdot}0 + 0{\cdot}0"),
            (TEXT, r"1{\cdot}(+1) + 1{\cdot}(+1) + 1{\cdot}(+1)")]
    xs = [290, 815, 1300]
    for (col, s), x, lab in zip(rows, xs, ("top row of the window", "middle row", "bottom row")):
        c.text(x, y, f"${s}$", fs=22, color=col)
        c.text(x, y + 62, T(lab), fs=20, color=MUTED)
    c.text(612, y, r"$+$", fs=22)
    c.text(1010, y, r"$+$", fs=22)
    c.text(1640, y, r"$=\ 3$", fs=32)
    c.save("s4-kernel-worked", OUT)


# ---------------------------------------------------------------- 4 hand-designed kernels on the tile
def hand_kernels():
    Ks = [("blur", np.ones((3, 3)) / 9, lambda v: r"\frac{1}{9}"),
          ("horizontal edges", WK.astype(float), None),
          ("vertical edges", WK.T.astype(float), None),
          ("sharpen", np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float), None)]
    g = GREY.astype(float) / 255
    c = Canvas(2100, 900)
    S, CELL = 440, 70
    for i, (name, K, f) in enumerate(Ks):
        x = 60 + i * 510
        out = np.array([[(g[a:a + 3, b:b + 3] * K).sum() for b in range(62)] for a in range(62)])
        grid(c, x + (S - 3 * CELL) / 2, 70, K, CELL, fcs=kgrey(K, shared=False)[0], fs=22,
             fmt=f if f else (lambda v: f"{int(v):+d}" if v else "0"))
        harrow(c, (x + S / 2, 70 + 3 * CELL + 18), (x + S / 2, 370 - 14), lw=3.5)
        if K.sum() < 0.5:
            m = np.abs(out).max()
            show(c, out, x, 370, S, cmap=PMAP, vmin=-m, vmax=m)
        else:
            show(c, out, x, 370, S, cmap="gray", vmin=0, vmax=1)
        c.text(x + S / 2, 370 + S + 50, T(name), fs=30)
    c.save("s4-hand-kernels", OUT)


# ---------------------------------------------------------------- 5 stride
def stride():
    X = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0]])
    CELL = 110
    XX, XY, WX, WY = 60, 110, 860, 220
    YX, YY = 1440, 220 + CELL / 2
    c = Canvas(1930, 860)
    fx, tx = grey_cells(X, 0, 1)
    grid(c, XX, XY, X, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=34)
    grid(c, WX, WY, WK, CELL, fcs=kgrey(WK)[0], tc=kgrey(WK)[1], fmt=SIGN, fs=27)
    cols = [[OCHRE, TEAL], [TERRA, SAGE]]
    Y = np.array([[(X[2 * i:2 * i + 3, 2 * j:2 * j + 3] * WK).sum() for j in range(2)] for i in range(2)])
    gy, ty = ydiv(Y, 3), None
    grid(c, YX, YY, Y, CELL, fcs=gy, tc=ty, fs=34, outline="#9aa3ad", outline_lw=1.6)
    for i in range(2):
        for j in range(2):
            o = (i * 2 + j) * 5 - 7           # small offsets so overlapping outlines stay visible
            rect(c, XX + 2 * j * CELL + o, XY + 2 * i * CELL + o, 3 * CELL, 3 * CELL, fc="none", ec=cols[i][j],
                 lw=7, z=8)
            rect(c, YX + j * CELL, YY + i * CELL, CELL, CELL, fc="none", ec=cols[i][j], lw=7, z=8)
    labels(c, XX + 2.5 * CELL, XY, XY + 5 * CELL, "image", r"$X$", r"$5 \times 5$")
    labels(c, WX + 1.5 * CELL, WY, WY + 3 * CELL, "kernel", r"$W$", r"$3 \times 3$")
    labels(c, YX + CELL, YY, YY + 2 * CELL, "feature map", r"$X \star W,\ \ s = 2$", r"$2 \times 2$")
    c.text((XX + 5 * CELL + WX) / 2, WY + 1.5 * CELL, r"$\star$", fs=56)
    c.text((WX + 3 * CELL + YX) / 2, WY + 1.5 * CELL, r"$=$", fs=56)
    c.save("s4-stride", OUT)


# ---------------------------------------------------------------- 6 SmallCNN as blocks
def smallcnn_blocks():
    c = Canvas(2780, 840)
    blocks = [(r"3 \times 32 \times 32", 260, 12, MUTED, None),
              (r"32 \times 32 \times 32", 260, 60, BLUE, ("conv 3 x 3", "+ ReLU")),
              (r"32 \times 16 \times 16", 140, 60, BLUE, ("max pool 2",)),
              (r"64 \times 16 \times 16", 140, 110, TEAL, ("conv 3 x 3", "+ ReLU")),
              (r"64 \times 8 \times 8", 74, 110, TEAL, ("max pool 2",))]
    GAP, mid = 210, 420

    def link(x0, x1, lines):
        harrow(c, (x0 + 25, mid), (x1 - 25, mid), lw=4)
        for k, s in enumerate(lines):
            c.text((x0 + x1) / 2, mid - 45 - 34 * (len(lines) - 1 - k), T(s), fs=21, color=MUTED)

    x, prev_right = 70, None
    for lab, s, d, col, op in blocks:
        if prev_right is not None:
            x = prev_right + GAP
            link(prev_right, x, op)
        slab(c, x, mid - s / 2 + d / 2, s, s, d, fc=tint(col, 0.22), ec=col)
        c.text(x + (s + d) / 2, 700, f"${lab}$", fs=26, color=col if col != MUTED else TEXT)
        prev_right = x + s + d
    x = prev_right + GAP
    link(prev_right, x, ("global", "avg pool"))
    rect(c, x, mid - 150, 36, 300, fc=tint(PLUM, 0.25), ec=PLUM, lw=2.6)
    c.text(x + 18, 700, r"$64$", fs=26, color=PLUM)
    x2 = x + 36 + GAP
    link(x + 36, x2, ("linear",))
    rect(c, x2, mid - 60, 36, 120, fc=tint(OCHRE, 0.3), ec=OCHRE, lw=2.6)
    c.text(x2 + 18, 700, T("classes"), fs=26, color=OCHRE)
    c.text(70, 780, T("channels x height x width"), fs=22, color=MUTED, ha="left")
    c.save("s4-smallcnn-blocks", OUT)


# ---------------------------------------------------------------- 7 shift demo
def shift_demo():
    N = 16
    c = Canvas(1900, 1120)
    S = 420
    for r, (i0, j0) in enumerate(((3, 3), (9, 8))):
        X = np.zeros((N, N))
        X[i0:i0 + 4, j0:j0 + 5] = 1
        M = np.array([[(X[i:i + 3, j:j + 3] * WK).sum() for j in range(N - 2)] for i in range(N - 2)])
        y = 90 + r * 520
        show(c, X, 60, y, S, cmap="gray", vmin=0, vmax=1)
        show(c, M, 760, y, S, cmap=PMAP, vmin=-3, vmax=3)
        harrow(c, (60 + S + 30, y + S / 2), (760 - 30, y + S / 2), lw=4)
        c.text((60 + S + 760) / 2, y + S / 2 - 42, r"$\star\ W$", fs=30, color=MUTED)
        harrow(c, (760 + S + 30, y + S / 2), (1460 - 30, y + S / 2), lw=4)
        c.text((760 + S + 1460) / 2, y + S / 2 - 50, T("global max"), fs=24, color=MUTED)
        rect(c, 1460, y + S / 2 - 70, 140, 140, fc=tint(PLUM, 0.75), ec=TEXT, lw=3)
        c.text(1530, y + S / 2, f"${int(M.max())}$", fs=44)
    c.text(60 + S / 2, 50, T("input"), fs=30)
    c.text(760 + S / 2, 50, T("feature map: moves"), fs=30)
    c.text(1560, 50, T("pooled: stays"), fs=30)
    c.text(1740, 90 + S / 2 + 260, T("same"), fs=30, color=OCHRE)
    harrow(c, (1700, 90 + S / 2 + 200), (1620, 90 + S / 2 + 30), color=OCHRE, lw=3)
    harrow(c, (1700, 90 + S / 2 + 320), (1620, 90 + 520 + S / 2 - 30), color=OCHRE, lw=3)
    c.save("s4-shift-demo", OUT)


for f in (image_numbers, image_channels, shuffled_pair, local_reuse, kernel_worked, hand_kernels, stride,
          smallcnn_blocks, shift_demo):
    f()
    print("ok", f.__name__)
