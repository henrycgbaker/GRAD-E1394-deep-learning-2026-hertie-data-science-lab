"""d2-s7-layer-norm: what layer norm does, with the toy model's numbers (d2_s6_common.py).
X is the embedding rows of "the court overturned the ban" (E[ids], 5 x 4, as in d2-s6-order-blind-1).
Main build, one token's row (the "court" row, x = 0.8 0.5 -0.2 0.3), one canvas:
  -1  the row, picked out of X, and its four numbers on a number line
  -2  its mean mu = 0.35 and spread sigma = 0.36 (population standard deviation over the d = 4 numbers)
  -3  x_hat = (x - mu) / sigma = 1.24 0.41 -1.51 -0.14: the same pattern, now mean 0, spread 1
  -4  y = gamma * x_hat + beta, a learned scale and shift per feature (gamma 1.2 0.8 1.0 1.5, beta 0.1 0 -0.2 0.3,
      hand-picked; they start at 1 and 0); faintly, every other row gets its own mu and sigma.
  (epsilon = 1e-5 inside the square root is left out: it changes nothing at two decimals.)
d2-s7-layer-norm-rows (one canvas, 3 frames): -1 layer norm over the whole X, one mu and sigma per row;
  -2 batch norm on the same X for contrast: one mu and sigma per column, across the rows of the batch;
  -3 why it helps: rows deep in a stack drift to very different sizes (H: a fixed-seed 5 x 4 matrix with its rows
     scaled by 0.05, 1, 12, 0.4, 40); after layer norm every row has spread 1.
d2-s7-layer-norm-alt: the same idea as distributions: 6 token rows of d = 64 numbers (fixed seed, rows of very
  different offset and scale) as dot strips, before (axis -40..40) and after layer norm (axis -4..4).
Colours (S6 grammar): data grey, layer norm grey (gamma, beta in grey-outlined cells); no part colour is needed."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, tint, W, T, arr, line, cells, outline, snap,
                          write_gif, num, r2, E_TOY, IDS, SENT)

X = E_TOY[IDS]                                   # 5 x 4
ROW = 1                                          # "court"
x = X[ROW]
MU, SD = x.mean(), x.std()
XH = r2((x - MU) / SD)                           # shown, and used for y so the arithmetic on the figure adds up
GAM = np.array([1.2, 0.8, 1.0, 1.5])
BET = np.array([0.1, 0.0, -0.2, 0.3])
Y = r2(GAM * XH + BET)
MUS, SDS = X.mean(1), X.std(1)
XH_ALL = r2((X - MUS[:, None]) / SDS[:, None])

GREYN = "#8a8a8a"
WFILL = "#f7f7f7"
CW, CH = 2400, 1230
SX, SY = 108, 86                                  # X cells
X0, Y0 = 300, 300
SR, SRY = 150, 100                                # row cells on the right
XR = 960                                          # row cells: left edge
YR1, YR2 = 250, 600                               # top of the x and x_hat rows
YG = 860                                          # top of the gamma / beta / y rows
NL0, NLS = 1640, 165                              # number line: x of value -2, px per unit


def tok(w):
    return rf"$\mathit{{{w}}}$"


def nl_x(v):
    return NL0 + (v + 2) * NLS


def number_line(c, y, vals, col="#4a4a4a"):
    line(c, (nl_x(-2.2), y), (nl_x(2.2), y), color="#9a9a9a", lw=3, z=2)
    for t in range(-2, 3):
        line(c, (nl_x(t), y - 9), (nl_x(t), y + 9), color="#9a9a9a", lw=2.4, z=2)
        c.text(nl_x(t), y + 42, rf"${t}$", fs=24, color=MUTED)
    for v in vals:
        c.ax.plot([nl_x(v)], [y], "o", ms=18, color=col, zorder=6, mec="white", mew=1.5)


def mark(c, y, mu, sd, mu_lab, sd_lab):
    """mean tick above the line, a +-sigma bracket below the tick labels."""
    line(c, (nl_x(mu), y - 58), (nl_x(mu), y + 18), color=INK, lw=3.6, z=7)
    c.text(nl_x(mu), y - 86, mu_lab, fs=27)
    yb = y + 88
    line(c, (nl_x(mu - sd), yb), (nl_x(mu + sd), yb), color=INK, lw=3, z=7)
    for v in (mu - sd, mu + sd):
        line(c, (nl_x(v), yb - 14), (nl_x(v), yb + 14), color=INK, lw=3, z=7)
    c.text(nl_x(mu + sd) + 18, yb, sd_lab, fs=26, ha="left")


def matrix_X(c, k):
    cells(c, X0, Y0, X, SX, DATA, dec=1, fs=24, ec="#8a8a8a", Sy=SY,
          color=lambda i, j, v: INK if i == ROW else "#7a7a7a")
    for i, w in enumerate(SENT):
        c.text(X0 - 16, Y0 + (i + .5) * SY, tok(w), fs=26, ha="right", color=INK if i == ROW else "#6a6a6a")
    outline(c, X0, Y0 + ROW * SY, 1, 4, SX, color=INK, lw=5, z=8, Sy=SY)
    c.text(X0 + 2 * SX, Y0 - 45, r"$X$", fs=32)
    c.text(X0 + 2 * SX, Y0 + 5 * SY + 40, r"$n \times d = 5 \times 4$", fs=25, color=MUTED)


def vec(c, y0, vals, name, fc=DATA, ec="#8a8a8a", dec=2, sy=SRY, fs=26, lw=2):
    cells(c, XR, y0, np.atleast_2d(vals), SR, fc, dec=dec, fs=fs, ec=ec, lw=lw, Sy=sy)
    c.text(XR - 22, y0 + sy / 2, name, fs=31, ha="right")


def draw(k):
    """k = 1..4: frames of the one-row build."""
    c = Canvas(CW, CH)
    caps = ["layer norm works on one token's row: $x$, the row of court, $d = 4$ numbers",
            "the row's mean $\\mu$ and spread $\\sigma$, over its own $d$ numbers only",
            "subtract the mean, divide by the spread: same pattern, mean 0, spread 1",
            "then a learned scale $\\gamma$ and shift $\\beta$ per feature; each row on its own"]
    c.text(CW / 2, 70, T(caps[k - 1]), fs=30)
    matrix_X(c, k)
    arr(c, (X0 + 4 * SX + 14, Y0 + 1.5 * SY), (XR - 75, YR1 + SRY / 2), color="#6a6a6a", lw=3.6, head=26)
    vec(c, YR1, x, r"$x$", dec=1)
    yl1 = YR1 + SRY / 2
    number_line(c, yl1, x)
    if k >= 2:
        mark(c, yl1, MU, SD, rf"$\mu = {MU:.2f}$", rf"$\sigma = {SD:.2f}$")
        ya = Y0 + 5 * SY + 120
        gaps = ",\\ ".join("{" + num(v - MU, 2)[1:-1] + "}" for v in x)
        for m, txt in enumerate([r"$\mu = (0.8 + 0.5 - 0.2 + 0.3)\,/\,4 = 0.35$",
                                 rf"$x - \mu = {gaps}$",
                                 r"$\sigma^2 = $" + W("mean of") + rf"$\ (x - \mu)^2 = {SD ** 2:.2f}$",
                                 rf"$\sigma = \sqrt{{{SD ** 2:.2f}}} = {SD:.2f}$"]):
            c.text(40, ya + 66 * m, txt, fs=24, ha="left")
    if k >= 3:
        vec(c, YR2, XH, r"$\hat{x}$")
        c.text(XR + 2 * SR, YR2 + SRY + 40, r"$\hat{x} = (x - \mu)\,/\,\sigma$", fs=26, color=DARK)
        yl2 = YR2 + SRY / 2
        number_line(c, yl2, XH)
        mark(c, yl2, 0, 1, r"$\mu = 0$", r"$\sigma = 1$")
        for a, b in zip(x, XH):                               # each dot moves: shift, then stretch
            arr(c, (nl_x(a), yl1 + 14), (nl_x(b), yl2 - 16), color="#b0b0b0", lw=2.2, head=16, z=3,
                ls=(0, (4, 3)))
    if k >= 4:
        sy = 78
        vec(c, YG, GAM, r"$\gamma$", fc=WFILL, ec=GREYN, dec=1, sy=sy, fs=25, lw=2.8)
        vec(c, YG + sy + 14, BET, r"$\beta$", fc=WFILL, ec=GREYN, dec=1, sy=sy, fs=25, lw=2.8)
        vec(c, YG + 2 * sy + 52, Y, r"$y$", sy=sy, fs=25)
        line(c, (XR, YG + 2 * sy + 33), (XR + 4 * SR, YG + 2 * sy + 33), color=DARK, lw=2.4)
        c.text(XR + 4 * SR + 30, YG + sy / 2, W("learned scale, starts at 1"), fs=24, color=MUTED, ha="left")
        c.text(XR + 4 * SR + 30, YG + 1.5 * sy + 14, W("learned shift, starts at 0"), fs=24, color=MUTED, ha="left")
        c.text(XR + 4 * SR + 30, YG + 2.5 * sy + 52, r"$y = \gamma \odot \hat{x} + \beta$", fs=26, color=DARK,
               ha="left")
    return c


# ---------------------------------------------------------------- rows vs columns, and why
RNG = np.random.default_rng(7)
H_SCALES = np.array([0.05, 1.0, 12.0, 0.4, 40.0])
_H = (RNG.normal(0, 1, (5, 4)) + RNG.normal(0, .5, (5, 1))) * H_SCALES[:, None]
H = np.where(np.abs(_H) < 1, np.round(_H, 2), np.round(_H, 1)) + 0.0     # 2 decimals below 1, else 1
H_MU, H_SD = H.mean(1), H.std(1)
H_N = r2((H - H_MU[:, None]) / H_SD[:, None])
C_MU, C_SD = X.mean(0), X.std(0)
X_BN = r2((X - C_MU) / C_SD)

CW2, CH2 = 2400, 900
SM, SMY = 135, 92
XL, YT = 290, 280                     # left matrix
XS_ = XL + 4 * SM                     # stats columns start
XRM = 1500                            # right matrix
FAINT = "#9a9a9a"


def draw_rows(k):
    """k = 0 layer norm over X; 1 batch norm over X; 2 why: H with rows of very different size."""
    c = Canvas(CW2, CH2)
    caps = ["layer norm: one mean and spread per row, each token on its own",
            "batch norm, for contrast: one mean and spread per column, across the batch",
            "why: deep rows drift to very different sizes; after layer norm they are comparable"]
    c.text(CW2 / 2, 70, T(caps[k]), fs=29)
    M = H if k == 2 else X
    fmt = (lambda v: num(v, 2 if abs(v) < 1 else 1)) if k == 2 else (lambda v: num(v, 1))
    cells(c, XL, YT, M, SM, DATA, fs=24, ec="#8a8a8a", Sy=SMY, fmt=fmt)
    for i, w in enumerate(SENT):
        c.text(XL - 16, YT + (i + .5) * SMY, tok(w), fs=26, ha="right")
    c.text(XL + 2 * SM, YT - 45, r"$H$" if k == 2 else r"$X$", fs=32)
    if k in (0, 2):
        mu, sd = (H_MU, H_SD) if k == 2 else (MUS, SDS)
        for i in range(5):                           # an arrow along each row: the direction of the statistics
            arr(c, (XL + 10, YT + (i + .86) * SMY), (XL + 4 * SM - 10, YT + (i + .86) * SMY), color=FAINT, lw=2.2,
                head=13, z=8)
        c.text(XS_ + 95, YT - 30, r"$\mu_i$", fs=28)
        c.text(XS_ + 245, YT - 30, r"$\sigma_i$", fs=28)
        for i in range(5):
            c.text(XS_ + 95, YT + (i + .5) * SMY, num(mu[i], 2), fs=24, color=DARK)
            c.text(XS_ + 245, YT + (i + .5) * SMY, num(sd[i], 2), fs=24, color=DARK)
        out = H_N if k == 2 else XH_ALL
        oname = r"$\mathrm{LN}(H)$" if k == 2 else r"$\mathrm{LN}(X)$"
        osub = W("every row: mean 0, spread 1")
    else:
        for j in range(4):
            arr(c, (XL + (j + .9) * SM, YT + 10), (XL + (j + .9) * SM, YT + 5 * SMY - 10), color=FAINT, lw=2.2,
                head=13, z=8)
        c.text(XL - 24, YT + 5 * SMY + 48, r"$\mu_j$", fs=28, ha="right")
        c.text(XL - 24, YT + 5 * SMY + 110, r"$\sigma_j$", fs=28, ha="right")
        for j in range(4):
            c.text(XL + (j + .5) * SM, YT + 5 * SMY + 48, num(C_MU[j], 2), fs=24, color=DARK)
            c.text(XL + (j + .5) * SM, YT + 5 * SMY + 110, num(C_SD[j], 2), fs=24, color=DARK)
        out, oname, osub = X_BN, r"$\mathrm{BN}(X)$", W("every column: mean 0, spread 1")
    arr(c, (XS_ + 340, YT + 2.5 * SMY), (XRM - 40, YT + 2.5 * SMY), color="#6a6a6a", lw=3.6, head=26)
    cells(c, XRM, YT, out, SM, DATA, fs=24, ec="#8a8a8a", Sy=SMY)
    c.text(XRM + 2 * SM, YT - 45, oname, fs=32)
    c.text(XRM + 2 * SM, YT + 5 * SMY + 48, osub, fs=25, color=MUTED)
    if k == 1:
        c.text(XRM + 2 * SM, YT + 5 * SMY + 104, W("a token's result depends on the other rows"), fs=25, color=MUTED)
    if k == 2:
        c.text(XL + 2 * SM, YT + 5 * SMY + 48, W(f"row spreads from {H_SD.min():.2f} to {H_SD.max():.0f}"), fs=25,
               color=MUTED)
    return c


# ---------------------------------------------------------------- alternate: distributions
def draw_alt():
    rng = np.random.default_rng(3)
    offs = np.array([0.5, -6.0, 2.0, 15.0, -1.0, 4.0])
    scales = np.array([0.6, 3.0, 12.0, 6.0, 0.25, 14.0])
    toks = ["the", "court", "overturned", "the", "ban", "because"]
    R = offs[:, None] + scales[:, None] * rng.normal(0, 1, (6, 64))
    RN = (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True)
    c = Canvas(2400, 1120)
    c.text(1200, 70, T("each row of $d = 64$ numbers, before and after layer norm"), fs=31)
    panels = [(330, 1080, R, 40, W("before: rows of very different centre and spread")),
              (1500, 2250, RN, 4, W("after: every row centred at 0, spread 1"))]
    y0, dy = 260, 120
    for p, (xa, xb, M, lim, title) in enumerate(panels):
        c.text((xa + xb) / 2, 170, title, fs=25, color=DARK)
        sc = (xb - xa) / (2 * lim)
        for i in range(6):
            y = y0 + i * dy
            line(c, (xa, y), (xb, y), color="#e2e2e2", lw=2, z=1)
            jit = rng.uniform(-22, 22, 64)
            vals = np.clip(M[i], -lim, lim)
            c.ax.scatter(xa + (vals + lim) * sc, y + jit, s=34, color="#6a6a6a", alpha=.75, zorder=4, lw=0)
            mu = M[i].mean()
            line(c, (xa + (mu + lim) * sc, y - 34), (xa + (mu + lim) * sc, y + 34), color=INK, lw=3, z=5)
            if p == 0:
                c.text(xa - 20, y, tok(toks[i]), fs=25, ha="right")
        ya = y0 + 5 * dy + 70
        line(c, (xa, ya), (xb, ya), color="#4a4a4a", lw=2.6, z=2)
        for t in np.linspace(-lim, lim, 5):
            line(c, (xa + (t + lim) * sc, ya), (xa + (t + lim) * sc, ya + 12), color="#4a4a4a", lw=2.4)
            c.text(xa + (t + lim) * sc, ya + 45, rf"${t:g}$", fs=23, color=MUTED)
    arr(c, (1120, y0 + 2.5 * dy), (1390, y0 + 2.5 * dy), color="#6a6a6a", lw=3.6, head=26)
    c.text(1255, y0 + 2.5 * dy - 45, r"$\mathrm{LN}$", fs=30, color=DARK)
    c.text(1200, 1060, W("dark tick: the row's mean; note the two axes differ by a factor of 10"), fs=23, color=MUTED)
    return c


if __name__ == "__main__":
    name = "d2-s7-layer-norm"
    frames, durs = [], []
    for k in range(1, 5):
        frames.append(snap(draw(k), f"{name}-{k}"))
        durs.append(2600 if k < 4 else 5000)
    draw(4).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    frames, durs = [], []
    for k in range(3):
        frames.append(snap(draw_rows(k), f"{name}-rows-{k + 1}"))
        durs.append(3200 if k < 2 else 5000)
    draw_rows(0).save(f"{name}-rows", OUT)
    write_gif(frames, durs, f"{name}-rows.gif")
    draw_alt().save(f"{name}-alt", OUT)
    print("x", x, "mu", MU, "sd", SD, "\nx_hat", XH, "\ny", Y, "\nH\n", H, "\nLN(H)\n", H_N)
