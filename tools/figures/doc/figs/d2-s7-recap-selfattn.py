"""d2-s7-recap-selfattn: the S6 recap at the start of S7: self-attention on "the court overturned the ban",
n x d = 5 x 4 in, 5 x 4 contextual rows out. Same toy numbers as d2-s6-order-blind-1 (E rows from d2_s6_common.py,
one head with the hand-picked W^Q, W^K, W^V of that script, Y = softmax(Q K^T / 2) V), redrawn here without the title
and on a tight canvas, so the slide does not have to crop it (S6 keeps its own figure).
Colours: data grey; the attention arrow plum."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s6_common import Canvas, OUT, MUTED, DATA, C_A, W, arr, cells, softmax, r2, E_TOY, VOCAB, SENT

WQ = np.array([[0.9, -0.4, 0.3, 0.5], [0.2, 0.8, -0.6, 0.1], [-0.5, 0.3, 0.7, 0.4], [0.4, 0.1, 0.2, -0.8]])
WK = np.array([[0.6, 0.3, -0.2, 0.7], [-0.4, 0.9, 0.5, 0.1], [0.3, -0.2, 0.8, -0.5], [0.1, 0.6, 0.3, 0.9]])
WV = np.array([[0.7, 0.2, -0.3, 0.4], [-0.1, 0.8, 0.4, -0.2], [0.5, -0.4, 0.6, 0.3], [0.2, 0.3, -0.5, 0.9]])
X = E_TOY[[VOCAB.index(w) for w in SENT]]
Y = r2(softmax((X @ WQ) @ (X @ WK).T / 2.0) @ (X @ WV))

S, SY = 112, 80
CW, CH = 2300, 660
XL, XY, Y0 = 330, 1480, 110


def draw():
    c = Canvas(CW, CH)
    cells(c, XL, Y0, X, S, DATA, dec=1, fs=24, Sy=SY)
    for i, w in enumerate(SENT):
        c.text(XL - 16, Y0 + (i + .5) * SY, rf"$\mathit{{{w}}}$", fs=26, ha="right")
    c.text(XL + 2 * S, Y0 - 45, r"$X$", fs=32)
    c.text(XL + 2 * S, Y0 + 5 * SY + 40, r"$n \times d = 5 \times 4$", fs=25, color=MUTED)
    arr(c, (XL + 4 * S + 50, Y0 + 2.5 * SY), (XY - 50, Y0 + 2.5 * SY), color="#6a6a6a", lw=4, head=28)
    c.text((XL + 4 * S + XY) / 2, Y0 + 2.5 * SY - 45, W("self-attention"), fs=28, color=C_A)
    cells(c, XY, Y0, Y, S, DATA, dec=2, fs=24, Sy=SY)
    c.text(XY + 2 * S, Y0 - 45, r"$\mathrm{SelfAttn}(X)$", fs=32)
    c.text(XY + 2 * S, Y0 + 5 * SY + 40, r"$n \times d = 5 \times 4$", fs=25, color=MUTED)
    return c


if __name__ == "__main__":
    draw().save("d2-s7-recap-selfattn", OUT)
