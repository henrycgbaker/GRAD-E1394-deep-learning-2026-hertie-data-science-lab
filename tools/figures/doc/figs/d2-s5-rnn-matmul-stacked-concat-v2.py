"""d2-s5-rnn-matmul-stacked-concat-v2 (Henry, 2026-11-26, S6 doc note on "Under the hood: only one weight matrix"):
the one-weight-matrix figure of d2-s5-rnn-matmul-stacked (imported, same data and style) with no jump between its
two frames. In the original, W (and z_t, h_t after it) sat further right in frame 2, to make room for the centred
'd + 1 + d_h' rows label, and the row sat lower in frame 1 by half the detaching gaps. Here:
  - W, z_t and h_t sit on the same canvas x in both frames, and the input row on the same y;
  - W's rows label 'd + 1 + d_h' is de-centred: on W's left at the height of the d rows, clear of the times sign;
  - a vector's size reads 'rows, columns' in one label below it ('1, d_h'), not '1' on its left and 'd_h' below
    (frame 1: '1, d' under x_t, '+1' under the trailing 1, '1, d_h' under h_{t-1}; frame 2: '1, d + 1 + d_h').
    Matrices keep rows on the left, columns below.
Writes d2-s5-rnn-matmul-stacked-concat-v2-1..2.png, .gif, and -1..2-crop.png (both frames cut to one shared box:
the union of their ink plus a pad, as tools/figures/day2_s6_frames.py does for the original)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from PIL import Image

spec = importlib.util.spec_from_file_location("rmstacked", os.path.join(HERE, "d2-s5-rnn-matmul-stacked.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

NAME = m.NAME + "-concat-v2"
GAP_APART = 26                                  # the gap between [x_t, 1] and h_{t-1} (and W_xh, W_hh) in frame 1


def concat(joined, nums=False):
    B, ST, c3 = m.B, m.ST, None
    S2 = 46
    D, DX, DH = ST.D, ST.DX, ST.DH
    X, H = ST.XB[0], ST.HB[0]
    Z = X @ ST.WXH + H @ ST.WHH
    HT = np.tanh(Z)
    f = m.Fig(2800, 1270, S2)
    c = f.c
    NG = 62
    y0 = 200
    xr = 150
    G0 = m.gap(S2)                              # frame 1's detaching gap (option B)
    gap = 0 if joined else GAP_APART
    G = 0 if joined else G0
    yr = y0 + (DX + DH) * S2 / 2 - S2 / 2 + (GAP_APART + G0) / 2     # one row height for both frames
    if joined:
        m.vec(f, xr, yr, np.r_[X, H][None], True, nums)
    else:
        m.vec1(f, xr, yr, X[None], True, nums)
        m.vec(f, xr + DX * S2 + G + gap, yr, H[None], True, nums)
    wr = xr + (DX + DH) * S2 + gap + G          # the row's right end (frame 2 is shorter by the gaps)
    if not joined:
        c.text(xr + (DX * S2 + G) / 2, yr - NG, r"$[\mathbf{x}_t,\ 1]$", fs=28)
        c.text(xr + DX * S2 + G + gap + DH * S2 / 2, yr - NG, r"$\mathbf{h}_{t-1}$", fs=28)
    else:
        B.brace(c, xr, xr + DX * S2, yr - 22, m.BLUE, r"$[\mathbf{x}_t,\ 1]$", up=True)
        B.brace(c, xr + DX * S2, wr, yr - 22, m.TERRA, r"$\mathbf{h}_{t-1}$", up=True)
    c.text((xr + wr) / 2, yr + S2 + 100, r"$[\mathbf{x}_t,\ 1,\ \mathbf{h}_{t-1}]$", fs=26, color=m.DARK)
    yc = yr + S2 + 40                           # a vector's size below it: 'rows, columns'
    if joined:
        m.mlab(c, (xr + wr) / 2, yc, "1,\\ d + 1 + d_h")
    else:
        m.mlab(c, xr + D * S2 / 2, yc, "1,\\ d")
        m.mlab(c, xr + D * S2 + G + S2 / 2, yc, "+1")
        m.mlab(c, xr + DX * S2 + G + gap + DH * S2 / 2, yc, "1,\\ d_h")
    xw = xr + (DX + DH) * S2 + GAP_APART + G0 + 220   # W on the same x in both frames
    c.text(wr + 55, yr + S2 / 2, r"$\times$", fs=34, color=m.DARK)
    if joined:                                  # de-centred: level with the d rows, above the times sign
        m.mlab(c, xw - 22, y0 + D * S2 / 2, "d + 1 + d_h", "right")
    else:
        m.mlab(c, xw - 22, y0 + D * S2 / 2, "d", "right")
        m.mlab(c, xw - 22, y0 + D * S2 + G + S2 / 2, "+1", "right")
        m.mlab(c, xw - 22, y0 + DX * S2 + G + gap + DH * S2 / 2, "d_h", "right")
    if joined:
        m.wmat(f, xw, y0, np.zeros((DX + DH, DH)), m.MUTED)
        B.brace_v(c, y0, y0 + DX * S2, xw + DH * S2 + 18, m.BLUE, r"$\mathbf{W}_{xh}$")
        B.brace_v(c, y0 + DX * S2, y0 + (DX + DH) * S2, xw + DH * S2 + 18, m.TERRA, r"$\mathbf{W}_{hh}$")
    else:
        m.wmat(f, xw, y0, ST.WXH, m.BLUE, bias=True)
        m.wmat(f, xw, y0 + DX * S2 + G + gap, ST.WHH, m.TERRA)
        c.text(xw + DH * S2 + 22, y0 + DX * S2 / 2, r"$\mathbf{W}_{xh}$", fs=28, color=m.BLUE, ha="left")
        c.text(xw + DH * S2 + 22, y0 + D * S2 + G + S2 / 2, r"$\mathbf{b}_h$", fs=24, color=m.BLUE, ha="left")
        c.text(xw + DH * S2 + 22, y0 + DX * S2 + G + gap + DH * S2 / 2, r"$\mathbf{W}_{hh}$", fs=28,
               color=m.TERRA, ha="left")
    c.text(xw + DH * S2 / 2, y0 - NG + 10, r"$\mathbf{W}$", fs=28)
    m.mlab(c, xw + DH * S2 / 2, y0 + (DX + DH) * S2 + gap + G + 40, "d_h")
    xz = xw + DH * S2 + 330
    c.text(xz - 95, yr + S2 / 2, r"$=$", fs=34, color=m.DARK)
    m.vec(f, xz, yr, Z[None], True, nums)
    c.text(xz + DH * S2 / 2, yr - NG, r"$\mathbf{z}_t$", fs=28)
    m.mlab(c, xz + DH * S2 / 2, yc, "1,\\ d_h")
    xh = xz + DH * S2 + 260
    m.act(c, xz + DH * S2 + 40, xh - 60, yr + S2 / 2, True)
    m.vec(f, xh, yr, HT[None], True, nums)
    c.text(xh + DH * S2 / 2, yr - NG, r"$\mathbf{h}_t$", fs=28)
    m.mlab(c, xh + DH * S2 / 2, yc, "1,\\ d_h")
    return c


def crop_chain(stem, n, pad=50):
    frames = [Image.open(os.path.join(m.OUT, f"{stem}-{k}.png")).convert("RGB") for k in range(1, n + 1)]
    assert len({im.size for im in frames}) == 1, f"one chain, one canvas: {stem}"
    ink = np.zeros(np.asarray(frames[0].convert("L")).shape, bool)
    for im in frames:
        ink |= np.asarray(im.convert("L")) < 245
    rows, cols = np.nonzero(ink.any(axis=1))[0], np.nonzero(ink.any(axis=0))[0]
    box = (max(cols.min() - pad, 0), max(rows.min() - pad, 0), min(cols.max() + pad, frames[0].width),
           min(rows.max() + pad, frames[0].height))
    for k, im in enumerate(frames, 1):
        im.crop(box).save(os.path.join(m.OUT, f"{stem}-{k}-crop.png"), optimize=True)


if __name__ == "__main__":
    ims = [m.snap(concat(j), f"{NAME}-{k}") for k, j in ((1, False), (2, True))]
    m.write_gif(ims, [2200, 3000], f"{NAME}.gif")
    crop_chain(NAME, 2)
