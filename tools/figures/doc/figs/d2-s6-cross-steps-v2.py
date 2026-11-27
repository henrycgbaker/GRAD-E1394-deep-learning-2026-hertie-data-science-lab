"""S7 part E, cross-attention step by step, v2 (Henry, 2026-11-27: the old figure "has all the matrices and is going to
add the changing histogram on click throughs"): d2-s6-cross-steps redrawn at the running example's sizes (d_k = d_v = 4)
with the v2 numbers (d2_s6_xattn_nums_v2: X_encoder = the running example's English rows, position included; X_decoder
the German), names X_decoder / X_encoder, generic index i (q_i, z_i, with 'i = <word>' beside them), and the highlight
template (the live row of A shaded and boxed in plum, lw 5; the live row of Q in blue). Same frames: 1..6 the step
writing das, Gericht, hob, das, Verbot, auf (q_i, its weights as a histogram over the English words, z_i; the row is
deposited in Q, A, Z below); 7 the finished Q, A, Z, nothing highlighted but the two cells on overturned (hob, auf)
ringed in ink. Writes d2-s6-cross-steps-v2-1..7.png, -final.png and .gif."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from d2_common import ACT
from c3_style import block, glow, shade as c3shade, GRID as C3GRID, FRAME as C3FRAME
from d2_s6_xattn_nums_v2 import K_X, V_X, A_X, Z_X as C_X, Q_X
from d2_s5_attn_common import (Canvas, QC, KC, VC, AC, INK, OUTG, OUT, W, it, num, ghost, cell, frame_box, matrix,
                               softmax, wfill, wtext, tint, SRC, TGT, ENC, DEC)

K_C = K_X
V_C = V_X
A = A_X
C = C_X
assert A[2].argmax() == 2 and A[5].argmax() == 2

# 2026-11-25 C3 restyle (c3_style.py): square cells everywhere (one size S), so K^T, A and the bars share one column
# grid; data grey by value (A on the nonnegative prob scale); q / Q glow blue (W_Q), K^T ochre (W_K), V teal (W_V),
# A plum; the live row of A (one token's weights) in a plum box; words over K^T rotated as in the other S7 figures.
S = 72
WD, HT = 1720, 1340
QX = 200
AX = QX + 4 * S + 130
CX = [AX + (j + .5) * S for j in range(5)]
XC = AX + 5 * S + 130
Y_K = 190
Y_BASE = 720
Y_HM = Y_BASE + 100
BAR_W, BAR_SCALE = 54, 210
FN = 18
MK, MV, MQ, MZ = (float(np.abs(M).max()) for M in (K_C, V_C, Q_X, C))   # per-matrix grey scaling


def cmat(c, x, y, M, vmax=None, rows=None, nd=1, fs=FN, glowc=None, prob=False):
    """A C3 block of M (or a slice; vmax = max |v| of the whole matrix). rows: rows filled (None: all), the others
    dashed placeholders. glowc: halo in the colour of the W that made it (Q, K, V) or plum for A."""
    M = np.atleast_2d(np.asarray(M, float))
    R, Cn = M.shape
    shown = list(range(R)) if rows is None else [r for r in range(R) if r in rows]
    if glowc and shown:
        glow(c, x, y, Cn * S, R * S, glowc)
    if len(shown) in (0, R):
        block(c, x, y, M, S=S, scale=None if prob else vmax, prob=prob, show=bool(shown))
    else:
        for i in range(R):
            for j in range(Cn):
                if i in shown:
                    fc = c3shade(M[i, j], prob=True) if prob else c3shade(float(np.clip(M[i, j] / vmax, -1, 1)))
                    c.ax.add_patch(Rectangle((x + j * S, y + i * S), S, S, fc=fc, ec=C3GRID, lw=1.6, zorder=2))
                else:
                    c.ax.add_patch(Rectangle((x + j * S, y + i * S), S, S, fc="white", ec="#c9c9c9", lw=1.2,
                                             ls=(0, (3, 3)), zorder=2))
        c.ax.add_patch(Rectangle((x, y), Cn * S, R * S, fc="none", ec=C3FRAME, lw=1.9, zorder=4, joinstyle="miter"))
    for i in shown:
        for j in range(Cn):
            c.text(x + (j + .5) * S, y + (i + .5) * S, num(M[i, j], nd), fs=fs, z=6)


def draw(c, t, final=False):
    for j, w in enumerate(SRC):
        c.ax.text(AX + (j + .5) * S - 6, Y_K - 26, it(w), fontsize=22, color=KC, ha="left", va="bottom",
                  rotation=40, rotation_mode="anchor", zorder=7)
    cmat(c, AX, Y_K, K_C.T, MK, nd=1, fs=FN - 2, glowc=KC)
    c.text(AX - 34, Y_K + 2 * S, r"$\mathbf{K}^{\top}$", fs=30, color=KC, ha="right")
    # V, top right: one row per English word
    yv = Y_K - 50
    cmat(c, XC, yv, V_C, MV, nd=1, fs=FN - 2, glowc=VC)
    for j, w in enumerate(SRC):
        c.text(XC + 4 * S + 28, yv + (j + .5) * S, it(w), fs=21, color=VC, ha="left")
    c.text(XC + 2 * S, yv - 44, r"$\mathbf{V}$", fs=30, color=VC)
    # the live step
    c.ax.plot([AX - 20, AX + 5 * S + 20], [Y_BASE, Y_BASE], color="#bbbbbb", lw=1.6, zorder=2)
    if t >= 1 and not final:
        i = t - 1
        cmat(c, QX, Y_BASE - S, Q_X[i][None, :], MQ, nd=1, fs=FN - 2, glowc=QC)
        c.text(QX + 2 * S, Y_BASE - S - 54, r"$\mathbf{q}_i$", fs=28, color=QC)
        c.text(QX, Y_BASE - S - 110, rf"$i = \mathit{{{TGT[i]}}}$", fs=24, color=QC, ha="left")
        for j, x in enumerate(CX):
            h = A[i, j] * BAR_SCALE
            cell(c, x - BAR_W / 2, Y_BASE - h, BAR_W, h, tint(AC, 0.75), ec="none", z=3)
            c.text(x, Y_BASE - h - 22, num(A[i, j], 2), fs=FN, color=AC, z=7)
        c.text(AX + 2.5 * S, Y_BASE + 40, r"$\mathrm{softmax}(\mathbf{q}_i\,\mathbf{K}^{\top} / \sqrt{d_k})$", fs=24,
               color=ACT)
        cmat(c, XC, Y_BASE - S, C[i][None, :], MZ, nd=1, fs=FN - 2)
        c.text(XC + 2 * S, Y_BASE - S - 40, r"$\mathbf{z}_i$", fs=28)
    else:
        for x in CX:
            ghost(c, x - BAR_W / 2, Y_BASE - 30, BAR_W, 30)
    done = set(range(t))
    for i in range(6):
        c.text(QX - 30, Y_HM + (i + .5) * S, it(TGT[i]), fs=24, ha="right", color=QC if i < t else "#c8c8c8")
    cmat(c, QX, Y_HM, Q_X, MQ, rows=done, nd=1, fs=FN - 2, glowc=QC)
    cmat(c, AX, Y_HM, A, rows=done, nd=2, fs=FN - 2, prob=True, glowc=AC)
    cmat(c, XC, Y_HM, C, MZ, rows=done, nd=1, fs=FN - 2)
    if 1 <= t and not final:                          # template: live rows shaded and boxed in their colour
        for x0, ncol, col in ((QX, 4, QC), (AX, 5, AC)):
            c.ax.add_patch(Rectangle((x0, Y_HM + (t - 1) * S), ncol * S, S, fc=col, ec="none", alpha=0.22, zorder=5))
            c.ax.add_patch(Rectangle((x0, Y_HM + (t - 1) * S), ncol * S, S, fc="none", ec=col, lw=5, zorder=6))
    if final:
        for i in (2, 5):
            frame_box(c, AX + 2 * S, Y_HM + i * S, S, S, INK, lw=4.5)
    yb = Y_HM + 6 * S + 50
    c.text(QX + 2 * S, yb, r"$\mathbf{Q}$", fs=28, color=QC)
    c.text(AX + 2.5 * S, yb, r"$\mathbf{A}$", fs=28, color=AC)
    c.text(XC + 2 * S, yb, r"$\mathbf{Z}$", fs=28)


if __name__ == "__main__":
    import shutil
    from PIL import Image
    frames = []
    for t in range(1, 8):
        c = Canvas(WD, HT)
        draw(c, min(t, 6), final=t == 7)
        f = os.path.join(OUT, f"d2-s6-cross-steps-v2-{t}.png")
        c.fig.savefig(f, dpi=200, facecolor="white")
        plt.close(c.fig)
        im = Image.open(f).convert("RGB")
        im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=180, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(OUT, "d2-s6-cross-steps-v2-7.png"), os.path.join(OUT, "d2-s6-cross-steps-v2-final.png"))
    frames[0].save(os.path.join(OUT, "d2-s6-cross-steps-v2.gif"), save_all=True, append_images=frames[1:],
                   duration=[2200] * 6 + [5000], loop=0, optimize=True)
    print(A.round(2))
