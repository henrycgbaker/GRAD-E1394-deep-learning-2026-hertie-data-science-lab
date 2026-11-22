"""d2-s6-causal-mask: the causal mask as a step-by-step computation, then why it lets a decoder train on every
position at once.  Sentence "the court overturned the ban"; queries are rows, keys run along the top.
Scores S = Q K^T / sqrt(d_k) come from head 2 of the toy model in d2-s6-multi-head (the verb-and-object head), so
the mask visibly changes the pattern: without it "overturned" looks ahead at "ban"; with it, it cannot.
  -1      the scores S (n x n)
  -2      add the mask M: 0 on and below the diagonal, -inf above it (the future)
  -3..-7  softmax, one row at a time: e^s for the visible entries (e^-inf = 0), divided by their sum
  -8      the result A: lower-triangular, every row sums to 1
  d2-s6-causal-mask-training.png  the same A read as training data: row i has seen tokens 1..i and is scored on
                                  token i+1, so one forward pass gives n training examples.
Colours: scores grey (data), masked cells pale grey with -inf, weights A plum (as in the S5 attention figures)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_A, C_Q, C_K, tint, W, T, arr, rbox, cells,
                          outline, snap, write_gif, softmax, r2, rows1, num, SENT, X0_TOY)

WQ2 = np.array([[-2.5, -0.1], [1.4, -0.4], [-1.5, -2.4], [0.3, 2.1]])      # head 2 of d2-s6-multi-head
WK2 = np.array([[2.1, 2.3], [0.7, 0.9], [-1.8, 1.8], [-1.5, -1.0]])
SC = r2((X0_TOY @ WQ2) @ (X0_TOY @ WK2).T / np.sqrt(2))
n = 5
FUT = np.triu(np.ones((n, n), bool), 1)
EXP = np.where(FUT, 0.0, np.exp(SC))
A = rows1(np.where(FUT, 0.0, EXP / EXP.sum(1, keepdims=True)))
A_NOMASK = rows1(softmax(SC))
S = 100
CW, CH = 2400, 1300
XS, XA, Y0 = 330, 1540, 330
MASKC = "#f0f0f0"


def tok(w):
    return rf"$\mathit{{{w}}}$"


def efmt(v):
    return "$0$" if v == 0 else (f"${v:.2f}$" if v < 10 else f"${v:.1f}$")


def axes_labels(c, x0, y0):
    for i, w in enumerate(SENT):
        c.text(x0 - 16, y0 + (i + .5) * S, tok(w), fs=23, ha="right")
        c.ax.text(x0 + (i + .5) * S - 8, y0 - 14, tok(w), fontsize=22, ha="left", va="bottom", rotation=50,
                  rotation_mode="anchor", color=MUTED, zorder=7)


def scores(c, masked, hl_row=None):
    def fc(i, j, v):
        return MASKC if (masked and FUT[i, j]) else DATA

    cells(c, XS, Y0, SC, S, fc, fs=21, fmt=lambda v: num(v, 2),
          color=lambda i, j, v: MASKC if (masked and FUT[i, j]) else INK, ec="white", lw=3)
    if masked:                                    # -inf over the future cells
        for i in range(n):
            for j in range(n):
                if FUT[i, j]:
                    c.ax.add_patch(Rectangle((XS + j * S + 2, Y0 + i * S + 2), S - 4, S - 4, fc=MASKC, ec="none",
                                             zorder=5))
                    c.text(XS + (j + .5) * S, Y0 + (i + .5) * S, r"$-\infty$", fs=22, color="#9a9a9a", z=7)
    axes_labels(c, XS, Y0)
    if hl_row is not None:
        outline(c, XS, Y0 + hl_row * S, 1, n, S, color=INK, lw=4.5, z=9)
    name = r"$S + M$" if masked else r"$S = QK^{\top}/\sqrt{d_k}$"
    c.text(XS + n * S / 2, Y0 + n * S + 45, name, fs=26)
    c.text(XS + n * S / 2, Y0 + n * S + 92, r"$n \times n$" + W(", one score per pair"), fs=21, color=MUTED)


def weights(c, rows_done, hl_row=None):
    cells(c, XA, Y0, A, S, lambda i, j, v: MASKC if FUT[i, j] else tint(C_A, .06 + .9 * v), fs=21,
          color=lambda i, j, v: "#a8a8a8" if FUT[i, j] else ("white" if v > .5 else INK), ec="white", lw=3,
          show=lambda i, j: i < rows_done)
    axes_labels(c, XA, Y0)
    if hl_row is not None:
        outline(c, XA, Y0 + hl_row * S, 1, n, S, color=INK, lw=4.5, z=9)
    c.text(XA + n * S / 2, Y0 + n * S + 45, r"$A = \mathrm{softmax}(S + M)$", fs=26, color=C_A)
    c.text(XA + n * S / 2, Y0 + n * S + 92, W("rows sum to 1"), fs=21, color=MUTED)


def draw(k):
    """k = 0 scores; 1 masked; 2..6 softmax of row k-2; 7 all done."""
    c = Canvas(CW, CH)
    caps = ["the scores: every query (row) against every key (column), the future included",
            "add the mask: $-\\infty$ wherever the key comes later than the query",
            None, None, None, None, None,
            "the result is lower-triangular: each token attends only to itself and the past"]
    row = k - 2 if 2 <= k <= 6 else None
    if row is not None:
        cap = (f"row {row + 1}, $\\mathit{{{SENT[row]}}}$: exponentiate what it may see, divide by the sum"
               if row else "row 1, $\\mathit{the}$: it may see only itself, so its weight is 1")
    else:
        cap = caps[k]
    c.text(CW / 2, 60, T(cap), fs=26)
    scores(c, masked=k >= 1, hl_row=row)
    arr(c, (XS + n * S + 40, Y0 + 2.5 * S), (XA - 275, Y0 + 2.5 * S), color="#6a6a6a", lw=3.6, head=26)
    c.text((XS + n * S + XA) / 2 - 90, Y0 + 2.5 * S - 40, W("softmax") + r"$\ $" + W("row by row"), fs=22, color=DARK)
    done = 0 if k < 2 else (row + 1 if row is not None else n)
    weights(c, done, hl_row=row)
    if k == 1:                                     # the mask itself, small
        x0, y0, s = (XS + n * S + XA) / 2 - 220, Y0 + 3.2 * S, 52
        for i in range(n):
            for j in range(n):
                f = FUT[i, j]
                c.ax.add_patch(Rectangle((x0 + j * s, y0 + i * s), s, s, fc=MASKC if f else "white", ec="#bdbdbd",
                                         lw=1.2, zorder=3))
                c.text(x0 + (j + .5) * s, y0 + (i + .5) * s, r"$-\infty$" if f else r"$0$", fs=13,
                       color="#8a8a8a" if f else INK)
        c.text(x0 + n * s / 2, y0 + n * s + 34, r"$M$", fs=24)
    if row is not None:                            # the arithmetic for this row, aligned under the columns
        ys = Y0 + n * S + 170
        c.text(XS - 16, ys + S / 2, r"$e^{s}$", fs=24, ha="right")
        for j in range(n):
            vis = not FUT[row, j]
            c.ax.add_patch(Rectangle((XS + j * S, ys), S, S, fc="#f7f7f7" if vis else MASKC, ec="#bdbdbd", lw=1.5,
                                     zorder=3))
            c.text(XS + (j + .5) * S, ys + S / 2, efmt(EXP[row, j]), fs=20, color=INK if vis else "#a8a8a8")
        tot = EXP[row].sum()
        c.text((XS + n * S + XA) / 2 - 90, ys + S / 2, r"$\div\ $" + efmt(tot) + r"$\ \ =$", fs=26, color=DARK)
        for j in range(n):
            v = A[row, j]
            c.ax.add_patch(Rectangle((XA + j * S, ys), S, S, fc=MASKC if FUT[row, j] else tint(C_A, .06 + .9 * v),
                                     ec="white", lw=3, zorder=3))
            c.text(XA + (j + .5) * S, ys + S / 2, num(v, 2), fs=20,
                   color="#a8a8a8" if FUT[row, j] else ("white" if v > .5 else INK))
        c.text(XA + n * S + 20, ys + S / 2, W("sum ") + r"$= 1$", fs=21, color=MUTED, ha="left")
    return c


def training():
    """The masked weights read as training data: row i predicts token i+1."""
    c = Canvas(2300, 1080)
    x0, y0 = 420, 340
    tgt = SENT[1:] + ["."]
    cells(c, x0, y0, A, S, lambda i, j, v: MASKC if FUT[i, j] else tint(C_A, .06 + .9 * v), fs=21,
          color=lambda i, j, v: "#a8a8a8" if FUT[i, j] else ("white" if v > .5 else INK), ec="white", lw=3)
    axes_labels(c, x0, y0)
    c.text(x0 + n * S / 2, y0 + n * S + 45, W("what each position may see"), fs=22, color=MUTED)
    xt = x0 + n * S + 330
    c.text(xt, y0 - 40, W("is scored on"), fs=23, color=MUTED)
    for i in range(n):
        y = y0 + (i + .5) * S
        arr(c, (x0 + n * S + 25, y), (xt - 95, y), color="#7a7a7a", lw=3, head=22)
        rbox(c, xt, y, 250, 66, tok(tgt[i]), ec="#8a8a8a", fc="#f4f4f4", lw=2.6, fs=24, r=10)
        seen = " ".join(SENT[:i + 1])
        c.text(xt + 150, y, W("after ") + rf"$\mathit{{{seen.replace(' ', chr(92) + ' ')}}}$", fs=20, color=MUTED,
               ha="left")
    c.text(1150, 70, T("one forward pass, $n = 5$ training examples: row $i$ sees tokens $1..i$ and is scored on token $i+1$"),
           fs=25)
    return c


if __name__ == "__main__":
    name = "d2-s6-causal-mask"
    frames, durs = [], []
    for k in range(8):
        frames.append(snap(draw(k), f"{name}-{k + 1}"))
        durs.append([2600, 2600, 2000, 2000, 2000, 2000, 2000, 4500][k])
    draw(7).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    training().save(f"{name}-training", OUT)
    print("S\n", SC, "\nA\n", A, "\nA without the mask\n", A_NOMASK)
