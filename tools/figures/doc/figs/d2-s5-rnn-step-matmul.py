"""d2-s5-rnn-step-matmul: one RNN update as matrix products with real numbers, in the style of s1-matmul-v4.
    h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h),   d_x = 3, d_h = 4, row vectors (PyTorch convention).
The step shown is t = 2 of "the court overturned the ban": x_t = embedding of "court", h_{t-1} = the state after "the".
Every number is computed here; the figure rounds each intermediate to 2 decimals and computes the next quantity from
the rounded values, so every printed sum adds up. The same weights and embeddings drive d2-s5-rnn-hidden-state-run.
Layout: the two products stacked (W_xh directly above W_hh), their results added in a column with b_h, then tanh.
Frames -1..-5 (click-through): inputs | x_t W_xh | + h_{t-1} W_hh | + b_h = z_t | tanh -> h_t.
GIF d2-s5-rnn-step-matmul.gif: the same, filling cell by cell (column j of each W in turn, with the arithmetic in a
strip underneath), ending on the single-matrix view.
Also: -concat.png  [x_t, h_{t-1}] (1 x 7) times the stacked W (7 x 4): one dense layer whose input is token + state.
      -batch.png   the batch version, shapes only: X_t (n x 3), H_{t-1} (n x 4) -> H_t (n x 4).
Colours: data and activations grey; W_xh blue, W_hh terracotta; the bias b_h neutral grey (it belongs to
neither product); only tanh red."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, MUTED, INK, tint

# ---------------------------------------------------------------- the numbers (shared with d2-s5-rnn-hidden-state-run)
W_XH = np.array([[0.8, -0.5, 0.3, 0.6],
                 [-0.4, 0.9, 0.2, -0.7],
                 [0.5, 0.3, -0.8, 0.4]])
W_HH = np.array([[0.5, -0.3, 0.4, 0.2],
                 [0.3, 0.6, -0.2, -0.5],
                 [-0.4, 0.2, 0.7, 0.3],
                 [0.2, -0.4, 0.3, 0.6]])
B_H = np.array([0.1, -0.2, 0.0, 0.1])
EMB = {"the": [0.3, 0.5, -0.4], "court": [0.9, -0.6, 0.7], "overturned": [-0.5, 1.0, 0.8], "ban": [0.6, 0.4, -1.0]}
r2 = lambda v: np.round(np.asarray(v, float), 2) + 0.0                     # noqa: E731  (+0.0 turns -0.0 into 0.0)


def step(x, h):
    p1 = r2(np.asarray(x) @ W_XH)
    p2 = r2(h @ W_HH)
    z = r2(p1 + p2 + B_H)
    return p1, p2, z, r2(np.tanh(z))


H0 = np.zeros(4)
_, _, _, H1 = step(EMB["the"], H0)
X = np.array(EMB["court"])
P1, P2, Z, HT = step(X, H1)

# ---------------------------------------------------------------- style
S, GAP = 100, 26
XG, HG, ZG = "#d6d6d6", "#bdbdbd", "#d6d6d6"
WB, WT = tint(BLUE, 0.32), tint(TERRA, 0.32)
BC, WBIAS = MUTED, tint(MUTED, 0.2)        # the bias: neutral grey, not the colour of either weight
DARK = "#555555"
FS = 17                                   # numbers in cells


def num(v, dec=2):
    s = f"{v:.{dec}f}"
    return "$" + s.replace("-", "-") + "$"


def cells(c, x0, y0, vals, fc, dec=2, show=None, ec="#8a8a8a", fs=FS, ghost_all=False):
    """vals: 2-D array. show(i, j) -> bool: filled with its number; otherwise a ghost cell."""
    vals = np.atleast_2d(vals)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            on = (not ghost_all) and (show is None or show(i, j))
            if on:
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc, ec=ec, lw=1.6, zorder=2))
                c.text(x0 + (j + 0.5) * S, y0 + (i + 0.5) * S, num(vals[i, j], dec), fs=fs, color=INK, z=6)
            else:
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc="#fbfbfb", ec="#dddddd", lw=1.2,
                                         ls=(0, (3, 3)), zorder=2))


def box(c, x0, y0, rows, cols, color, lw=4.5, z=5):
    c.ax.add_patch(Rectangle((x0, y0), cols * S, rows * S, fc="none", ec=color, lw=lw, zorder=z))


def op(c, x, y, s, fs=34, color=DARK):
    c.text(x, y, s, fs=fs, color=color)


def snap(c, stem=None, dpi_gif=90):
    """Write the numbered still (250 dpi, fixed canvas) and return a small copy for the GIF."""
    if stem:
        c.fig.savefig(f"{OUT}/{stem}.png", dpi=250, facecolor="white")
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi_gif, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def write_gif(frames, durs, name):
    w = max(f.width for f in frames)
    h = max(f.height for f in frames)
    out = []
    for f in frames:
        b = Image.new("RGB", (w, h), "white")
        b.paste(f, ((w - f.width) // 2, (h - f.height) // 2))
        out.append(b.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    out[0].save(f"{OUT}/{name}", save_all=True, append_images=out[1:], duration=durs, loop=0, optimize=True)


# ---------------------------------------------------------------- geometry of the main figure
CW, CH = 2460, 1250
XW = 820                                  # left edge of the W stack
YW = 150                                  # top of W_xh
YHH = YW + 3 * S + GAP                    # top of W_hh
XX = XW - 120 - 3 * S                     # x_t row (right-aligned with h_{t-1})
XH = XW - 120 - 4 * S
YX = YW + S                               # x_t row sits on the middle row of W_xh
YH = YHH + 1.5 * S                        # h_{t-1} row sits on the middle of W_hh
XP = XW + 4 * S + 130                     # the addition column
YB = YHH + 4 * S + 40                     # b_h row
YRULE = YB + S + 22
YZ = YRULE + 22                           # z_t row
XT = XP + 4 * S + 250                     # h_t, right of z_t
BAND = 150
YSTRIP = CH + 45


def draw(st, band=False):
    """st keys: p1 / p2 / z / h: number of filled cells (0..4); focus: 'p1' | 'p2' | 'z' | 'h' | None;
    col: the column being computed (or None); strip: text for the arithmetic strip."""
    band = band or st.get("band", False)
    c = Canvas(CW, CH + (BAND if band else 0))     # band: room for the arithmetic strip (GIF only)
    f = st.get("focus")
    col = st.get("col")
    # ---- inputs
    cells(c, XX, YX, X[None], XG, dec=1)
    cells(c, XH, YH, H1[None], HG)
    c.text(XX - 30, YX + S / 2, r"$\mathbf{x}_t$", fs=32, ha="right")
    c.text(XX + 1.5 * S, YX + S + 34, r"$1 \times 3$", fs=22, color=MUTED)
    c.text(XX + 1.5 * S, YX - 36, r"$\mathrm{embedding\ of\ }\mathit{court}$", fs=22, color=MUTED)
    c.text(XH - 30, YH + S / 2, r"$\mathbf{h}_{t-1}$", fs=32, ha="right")
    c.text(XH + 2 * S, YH + S + 34, r"$1 \times 4$", fs=22, color=MUTED)
    c.text(XH + 2 * S, YH - 36, r"$\mathrm{state\ after\ }\mathit{the}$", fs=22, color=MUTED)
    op(c, XW - 60, YX + S / 2, r"$\times$")
    op(c, XW - 60, YH + S / 2, r"$\times$")
    # ---- weights
    cells(c, XW, YW, W_XH, WB, dec=1)
    cells(c, XW, YHH, W_HH, WT, dec=1)
    c.text(XW + 2 * S, YW - 44, r"$\mathbf{W}_{xh}$", fs=32, color=BLUE)
    c.text(XW + 2 * S + 75, YW - 40, r"$3 \times 4$", fs=22, color=MUTED, ha="left")
    c.text(XW + 2 * S, YHH + 4 * S + 44, r"$\mathbf{W}_{hh}$", fs=32, color=TERRA)
    c.text(XW + 2 * S + 75, YHH + 4 * S + 48, r"$4 \times 4$", fs=22, color=MUTED, ha="left")
    op(c, XP - 65, YX + S / 2, r"$=$")
    op(c, XP - 65, YH + S / 2, r"$=$")
    # ---- addition column
    n1, n2, nz, nh = st.get("p1", 0), st.get("p2", 0), st.get("z", 0), st.get("h", 0)
    cells(c, XP, YX, P1[None], ZG, show=lambda i, j: j < n1)
    cells(c, XP, YH, P2[None], ZG, show=lambda i, j: j < n2)
    cells(c, XP, YB, B_H[None], WBIAS, dec=1)
    c.ax.plot([XP - 70, XP + 4 * S + 10], [YRULE, YRULE], color=DARK, lw=2.6, zorder=3)
    cells(c, XP, YZ, Z[None], ZG, show=lambda i, j: j < nz)
    lx = XP + 4 * S + 26
    c.text(lx, YX + S / 2, r"$\mathbf{x}_t\mathbf{W}_{xh}$", fs=27, ha="left", color=DARK)
    c.text(lx, YH + S / 2, r"$+\ \mathbf{h}_{t-1}\mathbf{W}_{hh}$", fs=27, ha="left", color=DARK)
    c.text(lx, YB + S / 2, r"$+\ \mathbf{b}_h$", fs=27, ha="left", color=BC)
    c.text(XP + 2 * S, YZ + S + 40, r"$\mathbf{z}_t\ \ \ 1 \times 4$", fs=26, color=DARK)
    # ---- tanh, h_t
    ax0, ax1 = XP + 4 * S + 40, XT - 40
    c.text((ax0 + ax1) / 2, YZ + S / 2, r"$\longrightarrow$", fs=40, color=DARK)
    c.text((ax0 + ax1) / 2, YZ + S / 2 - 50, r"$\tanh$", fs=30, color=ACT)
    cells(c, XT, YZ, HT[None], HG, show=lambda i, j: j < nh)
    c.text(XT + 2 * S, YZ + S + 40, r"$\mathbf{h}_t\ \ \ 1 \times 4$", fs=26, color=DARK)
    # ---- highlights
    if f == "p1":
        box(c, XX, YX, 1, 3, INK)
        if col is not None:
            box_col(c, XW + col * S, YW, 3, BLUE)
            box(c, XP + col * S, YX, 1, 1, INK, lw=5, z=6)
        else:
            box(c, XW, YW, 3, 4, BLUE, lw=5)
            box(c, XP, YX, 1, 4, INK)
    elif f == "p2":
        box(c, XH, YH, 1, 4, INK)
        if col is not None:
            box_col(c, XW + col * S, YHH, 4, TERRA)
            box(c, XP + col * S, YH, 1, 1, INK, lw=5, z=6)
        else:
            box(c, XW, YHH, 4, 4, TERRA, lw=5)
            box(c, XP, YH, 1, 4, INK)
    elif f == "z":
        if col is not None:
            for y in (YX, YH, YB, YZ):
                box(c, XP + col * S, y, 1, 1, INK if y != YB else BC, lw=5, z=6)
        else:
            for y in (YX, YH, YZ):
                box(c, XP, y, 1, 4, INK)
            box(c, XP, YB, 1, 4, BC)
    elif f == "h":
        box(c, XP, YZ, 1, 4, INK)
        box(c, XT, YZ, 1, 4, INK)
    if band:
        c.ax.plot([200, CW - 200], [CH + 2, CH + 2], color="#e4e4e4", lw=1.5, zorder=1)
    if st.get("strip"):
        c.text(CW / 2, YSTRIP, st["strip"], fs=28, color=INK)
    return c


def box_col(c, x0, y0, rows, color):
    c.ax.add_patch(Rectangle((x0, y0), S, rows * S, fc="none", ec=color, lw=5.5, zorder=6))


def par(v, dec):
    s = f"{v:.{dec}f}"
    return f"({s})" if v < 0 else s


def prod_strip(a, w, res, dec_a, approx=False):
    terms = [rf"{par(ai, dec_a)}\times{par(wi, 1)}" for ai, wi in zip(a, w)]
    eq = r"\approx" if approx else "="
    return "$" + " + ".join(terms) + rf"\ {eq}\ {res:.2f}$"


def add_strip(j):
    return rf"${par(P1[j], 2)} + {par(P2[j], 2)} + {par(B_H[j], 1)} = {Z[j]:.2f}$"


# ---------------------------------------------------------------- frames
KEYS = [
    dict(),                                                     # 1 inputs and weights
    dict(p1=4, focus="p1"),                                     # 2 x_t W_xh
    dict(p1=4, p2=4, focus="p2"),                               # 3 + h_{t-1} W_hh
    dict(p1=4, p2=4, z=4, focus="z"),                           # 4 + b_h = z_t
    dict(p1=4, p2=4, z=4, h=4, focus="h"),                      # 5 tanh -> h_t
]


def check():
    """The printed arithmetic must add up."""
    assert np.allclose(P1, r2(X @ W_XH))
    assert np.allclose(Z, r2(P1 + P2 + B_H))
    assert np.allclose(HT, r2(np.tanh(Z)))


# ---------------------------------------------------------------- the single-matrix view
def draw_concat(ch=1060):
    """ch > 1060: drawn on the GIF's canvas (same size as the other GIF frames), content centred vertically."""
    S2 = S
    c = Canvas(CW, ch)
    y0 = 190 + (ch - 1060) / 2
    xr = 80
    yr = y0 + 3 * S2 + GAP / 2 - S2 / 2                       # the row sits on the seam between the two blocks
    xcat = np.concatenate([X, H1])
    for j in range(7):
        xx = xr + j * S2 + (GAP if j >= 3 else 0)
        fc = XG if j < 3 else HG
        c.ax.add_patch(Rectangle((xx, yr), S2, S2, fc=fc, ec="#8a8a8a", lw=1.6, zorder=2))
        c.text(xx + S2 / 2, yr + S2 / 2, num(xcat[j], 1 if j < 3 else 2), fs=FS, z=6)
    c.text(xr + 1.5 * S2, yr - 40, r"$\mathbf{x}_t$", fs=30)
    c.text(xr + 3 * S2 + GAP + 2 * S2, yr - 40, r"$\mathbf{h}_{t-1}$", fs=30)
    c.text(xr + 3.5 * S2 + GAP / 2, yr + S2 + 44, r"$[\mathbf{x}_t,\ \mathbf{h}_{t-1}]\ \ \ 1 \times 7$", fs=26,
           color=DARK)
    xw = xr + 7 * S2 + GAP + 110
    op(c, xw - 60, yr + S2 / 2, r"$\times$")
    cells(c, xw, y0, W_XH, WB, dec=1)
    cells(c, xw, y0 + 3 * S2 + GAP, W_HH, WT, dec=1)
    c.text(xw + 4 * S2 + 18, y0 + 1.5 * S2, r"$\mathbf{W}_{xh}$", fs=28, color=BLUE, ha="left")
    c.text(xw + 4 * S2 + 18, y0 + 3 * S2 + GAP + 2 * S2, r"$\mathbf{W}_{hh}$", fs=28, color=TERRA, ha="left")
    c.text(xw + 2 * S2, y0 - 44, r"$\mathbf{W}\ \ \ 7 \times 4$", fs=28, color=DARK)
    xb = xw + 4 * S2 + 175
    op(c, xb - 70, yr + S2 / 2, r"$+$")
    cells(c, xb, yr, B_H[None], WBIAS, dec=1)
    c.text(xb + 2 * S2, yr - 40, r"$\mathbf{b}_h$", fs=30, color=BC)
    xz = xb + 4 * S2 + 110
    op(c, xz - 60, yr + S2 / 2, r"$=$")
    cells(c, xz, yr, Z[None], ZG)
    c.text(xz + 2 * S2, yr - 40, r"$\mathbf{z}_t$", fs=30)
    yh = yr + S2 + 170
    c.text(xz + 2 * S2, (yr + S2 + yh) / 2, r"$\downarrow$", fs=40, color=DARK)
    c.text(xz + 2 * S2 + 34, (yr + S2 + yh) / 2, r"$\tanh$", fs=28, color=ACT, ha="left")
    cells(c, xz, yh, HT[None], HG)
    c.text(xz + 2 * S2, yh + S2 + 40, r"$\mathbf{h}_t\ \ \ 1 \times 4$", fs=26, color=DARK)
    c.text(CW / 2, y0 + 800, r"$\mathrm{one\ dense\ layer\ whose\ input\ is\ the\ new\ token\ plus\ the\ old\ state}$",
           fs=30, color=INK)
    return c


# ---------------------------------------------------------------- the batch version, shapes only
def draw_batch():
    s = 50
    n = 5
    c = Canvas(CW, 820)
    yc = 400
    ytop = yc - 2 * s                                          # W_hh is 4 tall, centred on yc
    I = 2

    def ghost(x0, y0, rows, cols, fc=None, hl_row=None, col=INK):
        for i in range(rows):
            for j in range(cols):
                if fc:
                    c.ax.add_patch(Rectangle((x0 + j * s, y0 + i * s), s, s, fc=fc, ec="#8a8a8a", lw=1.4, zorder=2))
                else:
                    c.ax.add_patch(Rectangle((x0 + j * s, y0 + i * s), s, s, fc="#fbfbfb", ec="#cfcfcf", lw=1.2,
                                             ls=(0, (3, 3)), zorder=2))
        if hl_row is not None:
            c.ax.add_patch(Rectangle((x0, y0 + hl_row * s), cols * s, s, fc="none", ec=col, lw=3.5, zorder=5))

    def lab(x0, cols, y0, rows, name, shape, color=INK):
        c.text(x0 + cols * s / 2, ytop - 70 if rows <= 4 else y0 - 50, name, fs=30, color=color)
        c.text(x0 + cols * s / 2, ytop + 5 * s + 60, shape, fs=24, color=MUTED)

    yX = yc - n * s / 2
    x = 140
    ghost(x, yX, n, 3, XG, I, DARK); lab(x, 3, yX, 5, r"$\mathbf{X}_t$", r"$n \times 3$")
    x += 3 * s + 90; op(c, x - 45, yc, r"$\times$")
    ghost(x, yc - 1.5 * s, 3, 4, WB); lab(x, 4, yc - 1.5 * s, 3, r"$\mathbf{W}_{xh}$", r"$3 \times 4$", BLUE)
    x += 4 * s + 90; op(c, x - 45, yc, r"$+$")
    ghost(x, yX, n, 4, HG, I, DARK); lab(x, 4, yX, 5, r"$\mathbf{H}_{t-1}$", r"$n \times 4$")
    x += 4 * s + 90; op(c, x - 45, yc, r"$\times$")
    ghost(x, yc - 2 * s, 4, 4, WT); lab(x, 4, yc - 2 * s, 4, r"$\mathbf{W}_{hh}$", r"$4 \times 4$", TERRA)
    x += 4 * s + 90; op(c, x - 45, yc, r"$+$")
    ghost(x, yc - s / 2, 1, 4, WBIAS); lab(x, 4, yc - s / 2, 1, r"$\mathbf{b}_h$", r"$1 \times 4$", BC)
    x += 4 * s + 150
    c.text(x - 75, yc, r"$\longrightarrow$", fs=36, color=DARK)
    c.text(x - 75, yc - 46, r"$\tanh$", fs=26, color=ACT)
    ghost(x, yX, n, 4, HG, I, DARK); lab(x, 4, yX, 5, r"$\mathbf{H}_t$", r"$n \times 4$")
    c.text(x + 4 * s + 24, yX + (I + 0.5) * s, r"$\mathrm{row}\ i\mathrm{:\ sentence}\ i\mathrm{\ at\ step}\ t$",
           fs=24, ha="left", color=DARK)
    c.text(CW / 2, 760, r"$\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{xh} + \mathbf{H}_{t-1}\mathbf{W}_{hh}"
                        r" + \mathbf{b}_h)\mathrm{:\ \ the\ whole\ batch\ advances\ one\ step\ at\ once}$", fs=28)
    return c


if __name__ == "__main__":
    check()
    draw(KEYS[-1]).save("d2-s5-rnn-step-matmul", OUT)
    draw_concat().save("d2-s5-rnn-step-matmul-concat", OUT)
    draw_batch().save("d2-s5-rnn-step-matmul-batch", OUT)
    frames, durs = [], []
    for k, st in enumerate(KEYS, 1):
        snap(draw(st), f"d2-s5-rnn-step-matmul-{k}")
        im = snap(draw(st, band=True))
        if k == 1:
            frames.append(im); durs.append(1800)
        if k == 2:                                             # x_t W_xh, column by column
            for j in range(4):
                frames.append(snap(draw(dict(p1=j + 1, focus="p1", col=j,
                                             strip=prod_strip(X, W_XH[:, j], P1[j], 1), band=True))))
                durs.append(1300)
            frames.append(im); durs.append(1400)
        if k == 3:                                             # h_{t-1} W_hh, column by column
            for j in range(4):
                frames.append(snap(draw(dict(p1=4, p2=j + 1, focus="p2", col=j,
                                             strip=prod_strip(H1, W_HH[:, j], P2[j], 2, approx=True), band=True))))
                durs.append(1500)
            frames.append(im); durs.append(1400)
        if k == 4:                                             # add, cell by cell
            for j in range(4):
                frames.append(snap(draw(dict(p1=4, p2=4, z=j + 1, focus="z", col=j, strip=add_strip(j), band=True))))
                durs.append(1100)
            frames.append(im); durs.append(1400)
        if k == 5:
            s = r"$\tanh$: " + ",  ".join(rf"${Z[j]:.2f} \to {HT[j]:.2f}$" for j in range(4))
            frames.append(snap(draw(dict(p1=4, p2=4, z=4, h=4, focus="h", strip=s), band=True))); durs.append(2200)
            frames.append(im); durs.append(1600)
    frames.append(snap(draw_concat(CH + BAND))); durs.append(4000)
    write_gif(frames, durs, "d2-s5-rnn-step-matmul.gif")
    print("h_{t-1} =", H1, " p1 =", P1, " p2 =", P2, " z =", Z, " h_t =", HT)
