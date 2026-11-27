"""Shared inset for the per-row ("as a sum") blend frames (d2-s6-attn-unpacked-blend-v5/-v6): a small box at the top
right that shows the one operation of the current step j, as two lines:
    alpha_ij  x  v_j            =  alpha_ij v_j        (the weight scales the value row)
    sum so far  +  alpha_ij v_j  =  new sum so far      (the scaled row is added to the running total)
Purely additional: the main figure's layout is untouched."""
import numpy as np
from matplotlib.patches import FancyBboxPatch


def inset(c, u, j, PART, x0=1770, y0=24, PURPLE="#8f739b"):
    S = 56
    W, H = 905, 300
    c.ax.add_patch(FancyBboxPatch((x0, y0), W, H, boxstyle="round,pad=0,rounding_size=14", fc="white",
                                  ec="#cfcfcf", lw=1.6, zorder=0.5))
    a = u.A[u.IT, j]
    v = u.V[j][None]
    sc = (a * u.V[j])[None]
    prev = (PART[j - 1] if j > 0 else np.zeros(u.dk))[None]
    new = PART[j][None]
    fP = u.dg(PART)
    y1, y2 = y0 + 52, y0 + 52 + S + 88
    # line 1: alpha_ij x v_j = alpha_ij v_j
    x = x0 + 28
    c.text(x, y1 + S / 2, f"{a:.2f}", fs=20, color=PURPLE, ha="left", z=10)
    x += 92
    c.text(x, y1 + S / 2, r"$\times$", fs=20, color=u.DARK, z=10)
    x += 26
    u.mat(c, x, y1, v, S, u.fV, dec=1, fs=14, Sy=S, glowc=None)
    c.text(x + 2 * S, y1 - 20, rf"$\mathbf{{v}}_{{{j + 1}}}$ ({u.SENT[j]})", fs=15, color=u.TEAL, z=10)
    x += 4 * S + 24
    c.text(x, y1 + S / 2, r"$=$", fs=20, color=u.DARK, z=10)
    x += 26
    u.mat(c, x, y1, sc, S, u.dg(sc), dec=2, fs=13, Sy=S)
    c.text(x + 2 * S, y1 - 20, r"$\alpha_{ij}\,\mathbf{v}_j$", fs=15, color=u.DARK, z=10)
    xs = x                                                  # column where the scaled row sits
    # line 2: sum so far + scaled = new sum
    x = x0 + 28
    u.mat(c, x, y2, prev, S, fP, dec=2, fs=13, Sy=S)
    c.text(x + 2 * S, y2 + S + 18, "so far", fs=14, color="#8a8a8a", z=10)
    x += 4 * S + 16
    c.text(x + 12, y2 + S / 2, r"$+$", fs=20, color=u.DARK, z=10)
    c.ax.annotate("", xy=(x + 10, y2 + S / 2 - 16), xytext=(xs + 2 * S, y1 + S + 6),
                  arrowprops=dict(arrowstyle="-|>", lw=1.4, ls=(0, (2, 2)), color="#9a9a9a",
                                  connectionstyle="arc3,rad=0.25"), zorder=10)
    x += 34
    u.mat(c, x, y2, sc, S, u.dg(sc), dec=2, fs=13, Sy=S)
    x += 4 * S + 16
    c.text(x + 12, y2 + S / 2, r"$=$", fs=20, color=u.DARK, z=10)
    x += 34
    u.mat(c, x, y2, new, S, fP, dec=2, fs=13, Sy=S)
    c.text(x + 2 * S, y2 + S + 18, "new total", fs=14, color="#8a8a8a", z=10)
