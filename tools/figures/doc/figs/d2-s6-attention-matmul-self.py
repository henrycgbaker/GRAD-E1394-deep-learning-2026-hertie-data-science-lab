"""S6: self-attention as matrix products, cell by cell, on the square case n = m = 4 (in the style of
d2-s5-attention-matmul, which stays as the n != m cross case).
Four words of the running sentence, "court", "ban", "it", "unlawful", with the SAME token vectors and W_Q, W_K, W_V as
d2-s5-self-attention-it (d2_s5_attn_common.X9, WQ, WK, WV; d = 4, d_k = d_v = 2), so row "it" of the scores is exactly the
scores of the one-token walk-through (2.86, 4.30, 0.75, 2.05), and its weights (over four keys, not nine) again put
most on "ban".
X (n x d) -> Q = X W_Q, K = X W_K, V = X W_V -> S = Q K^T (n x n) -> divide by sqrt(d_k) -> softmax row by row -> A
(n x n) -> Z = A V (n x d_v).  Row i of X, Q, S, A and Z sit on the same line: row i is token i all the way through.
Colours: Q blue, K ochre, V teal, A plum tints; X, scores and outputs grey.
Stills (d2-s6-attention-matmul-self-N.png):
   1  X placed, W_Q, W_K, W_V beside it; everything else empty
   2  Q = X W_Q            3  K = X W_K, written on its side as K^T          4  V = X W_V (Q, K^T, V all placed)
   5  first score (court . court)      6  s_it,ban = 4.30 (row "it", the walk-through's number)
   7  all 16 scores
   8  divide by sqrt(2)
   9  softmax, row 1      10  row "it" (0.22, 0.61, 0.05, 0.12)      11  all four rows, each sums to 1
  12  first output cell   13  z_it (both cells)      14  every row of Z
  15  final: row "it" striped through X, Q, S, A, Z
GIFs: d2-s6-attention-matmul-self.gif (everything), -proj.gif (frames 1-4), -scores.gif (cell by cell),
-softmax.gif (scale + row by row), -output.gif (Z cell by cell); static d2-s6-attention-matmul-self.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s5_attn_common import (Anim, QC, KC, VC, AC, INK, MUTED, DARK, OUTG, W, it, num, tup, ghost, cell,
                               frame_box, progress, softmax, wfill, arr, tint, SENT, X9, WQ, WK, WV)

IDX = [SENT.index(w) for w in ("court", "ban", "it", "unlawful")]
TOK = [SENT[i] for i in IDX]
X = X9[IDX]
Q, K, V = X @ WQ, X @ WK, X @ WV
n, d = X.shape
dk = 2
S = Q @ K.T
ST = S / np.sqrt(dk)
EX = np.exp(ST)
A = softmax(ST)
Z = A @ V
I = TOK.index("it")
assert np.allclose(A.round(2).sum(1), 1)
assert np.allclose(S[I], X9[6] @ WQ @ (X9[IDX] @ WK).T) and A[I].argmax() == TOK.index("ban")
assert np.allclose((EX.round(2) / EX.round(2).sum(1, keepdims=True)).round(2), A.round(2))

CS = 118                                   # cell size
FN = 25                                    # numbers in cells
WD, HT = 3165, 1480
BY = 700                                   # top of the query band (X, Q, S, A, Z share rows)
XX = 250                                   # X
QX = XX + d * CS + 170                     # Q
SX = QX + dk * CS + 100                    # scores
AX = SX + n * CS + 340                     # weights
ZX = AX + n * CS + 175                     # output
KY = BY - 40 - dk * CS
VY = BY - 40 - n * CS
LAB_Y = BY + n * CS + 46
WORK_X, WORK_Y = (SX + ZX - 250) / 2, 62
WC, WH = 78, 56                            # cells of the small W matrices
WX0, WYT = SX + n * CS + 70, 380           # where they sit (between K^T and V, frames 1-4)
STEPS = ["X → Q, K, V", "scores QKᵀ", "scale", "softmax, row by row", "weights × V"]


def g(v):
    """Up to two decimals, trailing zeros dropped (2.5, 0.25, 1.0)."""
    s = f"{v:.2f}".rstrip("0")
    s = s + "0" if s.endswith(".") else s
    return num(float(s), len(s.split(".")[1]))


def mat(c, x, y, M, color=None, t=0.3, fmt=g, shown=None, fs=FN, cw=CS, ch=None, fill=None):
    ch = ch or cw
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if shown is not None and (i, j) not in shown:
                ghost(c, x + j * cw, y + i * ch, cw, ch)
                continue
            fc = fill(i, j) if fill else (tint(color, t) if color else "#e6e6e6")
            cell(c, x + j * cw, y + i * ch, cw, ch, fc)
            c.text(x + (j + 0.5) * cw, y + (i + 0.5) * ch, fmt(M[i, j]), fs=fs, z=7)


def below(c, x, w, name, shape, reading, col=INK):
    c.text(x + w / 2, LAB_Y, name, fs=29, color=col)
    c.text(x + w / 2, LAB_Y + 60, shape, fs=24, color=MUTED)
    c.text(x + w / 2, LAB_Y + 104, W(reading), fs=23, color=MUTED)


def allc(r, k):
    return {(i, j) for i in range(r) for j in range(k)}


def draw(c, step, st):
    """st keys: p (projections done: 0..3), s (filled score cells), t (scaled), a (rows of A filled), o (filled Z cells),
    cur (('p', k) | ('s', i, j) | ('t',) | ('row', i) | ('o', i, j)), work (lines), stripe (row), wmat (show W's)."""
    p = st.get("p", 0)
    s_fill, a_rows, o_fill = st.get("s", set()), st.get("a", set()), st.get("o", set())
    cur = st.get("cur")
    if st.get("stripe") is not None:
        i = st["stripe"]
        c.ax.add_patch(Rectangle((XX - 210, BY + i * CS - 8), ZX + dk * CS + 180 - XX + 210, CS + 16, fc="#f1eef3",
                                 ec="none", zorder=1))
    # X with the token labels (one row per token, all the way through)
    mat(c, XX, BY, X, fmt=lambda v: num(v, 1))
    for i, w in enumerate(TOK):
        c.text(XX - 20, BY + (i + 0.5) * CS, it(w), fs=27, ha="right", color=QC if (cur and cur[0] == "row"
                                                                                    and cur[1] == i) else INK)
    below(c, XX, d * CS, r"$\mathbf{X}$", r"$n \times d = 4 \times 4$", "one row per token")
    # Q
    mat(c, QX, BY, Q, QC, 0.3, shown=allc(n, dk) if p >= 1 else set())
    arr(c, (XX + d * CS + 22, BY + n * CS / 2), (QX - 22, BY + n * CS / 2), color="#808080")
    c.text((XX + d * CS + QX) / 2, BY + n * CS / 2 - 40, r"$\times W_Q$", fs=27, color=QC)
    below(c, QX, dk * CS, r"$\mathbf{Q}$", r"$4 \times 2$", "one row per query", QC)
    # K^T (one column per key), token words on top
    mat(c, SX, KY, K.T, KC, 0.32, shown=allc(dk, n) if p >= 2 else set())
    for j, w in enumerate(TOK):
        c.ax.text(SX + (j + 0.5) * CS - 10, KY - 14, it(w), fontsize=25, rotation=40, ha="left", va="bottom",
                  rotation_mode="anchor", color=KC if p >= 2 else "#bdbdbd", zorder=6)
    c.text(SX - 26, KY + 0.38 * CS, r"$\mathbf{K}^{\top}$", fs=31, color=KC, ha="right")
    c.text(SX - 26, KY + 1.08 * CS, r"$2 \times 4$", fs=24, color=MUTED, ha="right")
    c.text(SX - 26, KY + 1.6 * CS, W("one column per key"), fs=23, color=MUTED, ha="right")
    # V (one row per key)
    mat(c, ZX, VY, V, VC, 0.32, shown=allc(n, dk) if p >= 3 else set())
    for j, w in enumerate(TOK):
        c.text(ZX - 18, VY + (j + 0.5) * CS, it(w), fs=25, ha="right", color=VC if p >= 3 else "#bdbdbd")
    c.text(ZX + dk * CS + 26, VY + 1.2 * CS, r"$\mathbf{V}$", fs=31, color=VC, ha="left")
    c.text(ZX + dk * CS + 26, VY + 1.85 * CS, r"$4 \times 2$", fs=24, color=MUTED, ha="left")
    c.text(ZX + dk * CS + 26, VY + 2.4 * CS, W("one row"), fs=23, color=MUTED, ha="left")
    c.text(ZX + dk * CS + 26, VY + 2.8 * CS, W("per key"), fs=23, color=MUTED, ha="left")
    # scores
    mat(c, SX, BY, S, fmt=lambda v: num(v, 2), fill=lambda i, j: "#ececec", shown=s_fill)
    below(c, SX, n * CS, r"$\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top}$", r"$n \times n = 4 \times 4$", "query vs key")
    # weights
    mat(c, AX, BY, A, fmt=lambda v: num(v, 2), fill=lambda i, j: wfill(A[i, j], 0.75),
        shown={(i, j) for i in a_rows for j in range(n)})
    for i in a_rows:
        c.text(AX + n * CS + 14, BY + (i + 0.5) * CS, r"$\Sigma{=}1$", fs=24, color=AC, ha="left")
    below(c, AX, n * CS, W("weights") + r" $\mathbf{A}$", r"$n \times n = 4 \times 4$", "who looks at whom", AC)
    arr(c, (SX + n * CS + 25, BY + n * CS / 2), (AX - 25, BY + n * CS / 2), color="#808080")
    mx = (SX + n * CS + AX) / 2
    c.text(mx, BY + n * CS / 2 - 118, r"$\div \sqrt{d_k}$", fs=29, color=DARK if st.get("t") else "#bdbdbd")
    c.text(mx, BY + n * CS / 2 - 42, W("softmax"), fs=27, color=DARK)
    c.text(mx, BY + n * CS / 2 + 44, W("each row"), fs=24, color=MUTED)
    # output Z
    mat(c, ZX, BY, Z, fmt=lambda v: num(v, 2), fill=lambda i, j: OUTG, shown=o_fill)
    for i, w in enumerate(TOK):
        c.text(ZX + dk * CS + 16, BY + (i + 0.5) * CS, r"$z_{\mathit{" + w + "}}$", fs=26, ha="left")
    below(c, ZX, dk * CS, r"$\mathbf{Z} = \mathbf{A}\mathbf{V}$", r"$n \times d_v = 4 \times 2$", "a new vector per word")
    # the three W's (projection frames only)
    if st.get("wmat"):
        for k, (Wm, nm, col) in enumerate([(WQ, r"$W_Q$", QC), (WK, r"$W_K$", KC), (WV, r"$W_V$", VC)]):
            x0 = WX0 + k * (2 * WC + 56)
            on = cur is not None and cur[0] == "p" and cur[1] == k
            mat(c, x0, WYT, Wm, col, 0.22 if not on else 0.4, fmt=lambda v: f"${v:g}$", fs=22, cw=WC, ch=WH)
            c.text(x0 + WC, WYT - 30, nm, fs=26, color=col)
            if on:
                frame_box(c, x0, WYT, 2 * WC, 4 * WH, col, lw=5)
        c.text(WX0 + 3 * WC + 56, WYT + 4 * WH + 38, W("each") + r" $4 \times 2$" + W(", learned"), fs=22,
               color=MUTED)
    # highlights
    if cur and cur[0] == "p":
        k = cur[1]
        frame_box(c, XX, BY, d * CS, n * CS, DARK, lw=4)
        if k == 0:
            frame_box(c, QX, BY, dk * CS, n * CS, QC, lw=5.5)
        if k == 1:
            frame_box(c, SX, KY, n * CS, dk * CS, KC, lw=5.5)
        if k == 2:
            frame_box(c, ZX, VY, dk * CS, n * CS, VC, lw=5.5)
    if cur and cur[0] == "s":
        _, i, j = cur
        frame_box(c, QX, BY + i * CS, dk * CS, CS, QC, lw=5.5)
        frame_box(c, SX + j * CS, KY, CS, dk * CS, KC, lw=5.5)
        frame_box(c, SX + j * CS, BY + i * CS, CS, CS, INK, lw=5)
    if cur and cur[0] == "t":
        frame_box(c, SX, BY, n * CS, n * CS, INK, lw=4.5)
    if cur and cur[0] == "row":
        i = cur[1]
        frame_box(c, SX, BY + i * CS, n * CS, CS, DARK, lw=5)
        frame_box(c, AX, BY + i * CS, n * CS, CS, AC, lw=5.5)
    if cur and cur[0] == "o":
        _, i, j = cur
        frame_box(c, AX, BY + i * CS, n * CS, CS, AC, lw=5.5)
        frame_box(c, ZX + j * CS, VY, CS, n * CS, VC, lw=5.5)
        frame_box(c, ZX + j * CS, BY + i * CS, CS, CS, INK, lw=5)
    for k, line in enumerate(st.get("work", [])):
        c.text(WORK_X, WORK_Y + k * 60, line, fs=27 if k == 0 else 26, color=INK if k == 0 else DARK)
    if step is not None:
        progress(c, STEPS, step, HT - 102, w=560, fs=23)


def sub(w):
    return r"\mathit{" + w + "}"


def dot_lines(i, j):
    terms = " + ".join(f"({g(Q[i, k])[1:-1]})({g(K[j, k])[1:-1]})" for k in range(dk))
    return [rf"$s_{{{sub(TOK[i])},\,{sub(TOK[j])}}} = q_{{{sub(TOK[i])}}} \cdot k_{{{sub(TOK[j])}}}$",
            rf"$= {terms} = {S[i, j]:.2f}$"]


def row_lines(i):
    e = ", ".join(f"{v:.2f}" for v in EX[i])
    return [W("row") + " " + it(TOK[i]) + rf"$:\ \ s / \sqrt{{2}} = {tup(ST[i], 2)}$",
            rf"$e^{{(\cdot)}} = ({e}),\ \ \Sigma = {EX[i].round(2).sum():.2f}$",
            rf"$\div\, \Sigma\ \rightarrow\ {tup(A[i], 2)}$" + W(": sums to 1")]


def out_lines(i, j):
    terms = " + ".join(f"{A[i, k]:.2f}({g(V[k, j])[1:-1]})" for k in range(n))
    eq = "=" if np.isclose(sum(round(A[i, k], 2) * V[k, j] for k in range(n)), round(Z[i, j], 2), atol=0.006) \
        else r"\approx"
    return [rf"$z_{{{sub(TOK[i])},{j + 1}}} = \Sigma_j\, \alpha_{{{sub(TOK[i])},j}}\, v_{{j,{j + 1}}}$",
            rf"$= {terms} {eq} {Z[i, j]:.2f}$"]


if __name__ == "__main__":
    name = "d2-s6-attention-matmul-self"
    an = Anim(name, WD, HT)
    cuts = {}
    first = [r"$\mathbf{Z} = \mathrm{softmax}\left(\mathbf{Q}\mathbf{K}^{\top} / \sqrt{d_k}\right)\mathbf{V}$",
             W("four words of the sentence:") + r" $n = 4$" + W(", and every word is a query and a key")]
    an.add(lambda c: draw(c, 0, {"wmat": True, "work": first}), 2600)
    proj = [(r"$\mathbf{Q} = \mathbf{X} W_Q$" + W(": one query per word"),
             r"$q_{\mathit{it}} = x_{\mathit{it}} W_Q = " + tup(Q[I], 2).replace(".50", ".5").replace(".80", ".8") + "$"),
            (r"$\mathbf{K} = \mathbf{X} W_K$" + W(", drawn on its side as") + r" $\mathbf{K}^{\top}$",
             r"$k_{\mathit{ban}} = x_{\mathit{ban}} W_K = (1, 1)$" + W(": one column per key")),
            (r"$\mathbf{V} = \mathbf{X} W_V$" + W(": one value per word"),
             r"$v_{\mathit{ban}} = x_{\mathit{ban}} W_V = (1.15, 2)$")]
    for k in range(3):
        an.add(lambda c, k=k: draw(c, 0, {"p": k + 1, "wmat": True, "cur": ("p", k), "work": list(proj[k])}), 2600)
    cuts["scores"] = len(an.gif)
    done = set()
    for i in range(n):
        for j in range(n):
            done = done | {(i, j)}
            stt = {"p": 3, "s": set(done), "cur": ("s", i, j), "work": dot_lines(i, j)}
            key = (i, j) in {(0, 0), (I, 1)}
            an.add(lambda c, stt=stt: draw(c, 1, stt), 2600 if key else 900, still=key)
    allS = allc(n, n)
    an.add(lambda c: draw(c, 1, {"p": 3, "s": allS, "work": [W("all 16 scores: row") + " " + it("it") +
                                                             W(" is the row of the walk-through"),
                                                             r"$(2.86,\ 4.30,\ 0.75,\ 2.05)$"]}), 2400)
    cuts["softmax"] = len(an.gif)
    an.add(lambda c: draw(c, 2, {"p": 3, "s": allS, "t": True, "cur": ("t",),
                                 "work": [r"$\div \sqrt{d_k} = \div \sqrt{2}$" + W(", every score"),
                                          rf"$\mathrm{{e.g.}}\ \ 4.30 / \sqrt{{2}} = {ST[I, 1]:.2f}$"]}), 2200)
    rows = set()
    for i in range(n):
        rows = rows | {i}
        stt = {"p": 3, "s": allS, "t": True, "a": set(rows), "cur": ("row", i), "work": row_lines(i)}
        an.add(lambda c, stt=stt: draw(c, 3, stt), 2800, still=i in (0, I, n - 1))
    cuts["output"] = len(an.gif)
    done = set()
    for i in range(n):
        for j in range(dk):
            done = done | {(i, j)}
            stt = {"p": 3, "s": allS, "t": True, "a": set(range(n)), "o": set(done), "cur": ("o", i, j),
                   "work": out_lines(i, j)}
            key = (i, j) in {(0, 0), (I, 1), (n - 1, 1)}
            an.add(lambda c, stt=stt: draw(c, 4, stt), 2600 if key else 1300, still=key)
    final = {"p": 3, "s": allS, "t": True, "a": set(range(n)), "o": allc(n, dk), "stripe": I,
             "work": [r"$z_{\mathit{it}} = \Sigma_j\, \alpha_{\mathit{it},j}\, v_j$" + W(": a weighted average of the rows of")
                      + r" $\mathbf{V}$",
                      W("row") + " " + it("it") + W(" is") + " " + it("it") + W(" all the way through,"),
                      W("written over the words, then over value features")]}
    an.add(lambda c: draw(c, 4, final), 4200)
    an.write_gif()
    gi, du = an.gif, an.durs
    an.write_gif(f"{name}-proj.gif", gi[:cuts["scores"]], du[:cuts["scores"]], 2600)
    an.write_gif(f"{name}-scores.gif", gi[cuts["scores"]:cuts["softmax"]], du[cuts["scores"]:cuts["softmax"]], 2400)
    an.write_gif(f"{name}-softmax.gif", gi[cuts["softmax"]:cuts["output"]], du[cuts["softmax"]:cuts["output"]], 3000)
    an.write_gif(f"{name}-output.gif", gi[cuts["output"]:], du[cuts["output"]:], 4200)
    an.static(lambda c: draw(c, None, {k: v for k, v in final.items() if k not in ("stripe", "work")}))
    print("stills", len(an.stills), "\nS", S.round(2), "\nA", A.round(2), "\nZ", Z.round(2), sep="\n")
