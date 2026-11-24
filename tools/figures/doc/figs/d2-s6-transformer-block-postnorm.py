"""S6: one transformer block, post-norm (as in the original transformer): multi-head attention, add & layer norm,
then the per-token MLP, add & layer norm; N of them stack. Maps X (n x d) to X' (n x d).
Plum = attention (the only place tokens exchange information), dark thick line = residual paths."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from d2_common import Canvas, OUT, MUTED, tint, box, seg
from d2_s6_common import C_ATT, C_RES

c = Canvas(1300, 1660)
X = 680
Y = dict(inp=1600, dot1=1460, att=1290, add1=1100, n1=960, dot2=835, mlp=690, add2=520, n2=380, out=200)
BW, BH, NW, NH, RA = 640, 130, 400, 100, 44
XR = 1080
seg(c, (X, Y["inp"] - 40), (X, Y["att"] + BH / 2), head=True)
seg(c, (X, Y["att"] - BH / 2), (X, Y["add1"] + RA), head=True)
seg(c, (X, Y["add1"] - RA), (X, Y["n1"] + NH / 2), head=True)
seg(c, (X, Y["n1"] - NH / 2), (X, Y["mlp"] + BH / 2), head=True)
seg(c, (X, Y["mlp"] - BH / 2), (X, Y["add2"] + RA), head=True)
seg(c, (X, Y["add2"] - RA), (X, Y["n2"] + NH / 2), head=True)
seg(c, (X, Y["n2"] - NH / 2), (X, Y["out"] + 20), head=True)
for d, a in (("dot1", "add1"), ("dot2", "add2")):
    seg(c, (X, Y[d]), (XR, Y[d]), color=C_RES, lw=7)
    seg(c, (XR, Y[d]), (XR, Y[a]), color=C_RES, lw=7)
    seg(c, (XR, Y[a]), (X + RA, Y[a]), color=C_RES, lw=7, head=True)
    c.ax.plot([X], [Y[d]], "o", ms=13, color=C_RES, zorder=4)
box(c, X, Y["att"], BW, BH, r"$\mathrm{multi\text{-}head\ attention}$", ec=C_ATT, fc=tint(C_ATT, 0.14))
box(c, X, Y["mlp"], BW, BH, r"$\mathrm{FFN,\ per\ token}$")
for k in ("n1", "n2"):
    box(c, X, Y[k], NW, NH, r"$\mathrm{layer\ norm}$", ec="#9a9a9a", lw=3.6, fs=26)
for k in ("add1", "add2"):
    c.node((X, Y[k]), RA, label=r"$+$", fs=30, lw=4.5)
c.text(X - 55, Y["dot2"], r"$Z$", fs=28, color=MUTED)
c.text(X, Y["inp"] + 20, r"$X\ \ (n \times d)$", fs=32)
c.text(X, Y["out"] - 45, r"$X'\ \ (n \times d)$", fs=32)
yb0, yb1, xb = Y["dot1"] + 50, Y["n2"] - 90, 250
c.ax.plot([xb + 45, xb, xb, xb + 45], [yb0, yb0, yb1, yb1], color="#555555", lw=4.5, zorder=1)
c.text(xb - 95, (yb0 + yb1) / 2, r"$\times N$", fs=40, color="#333333")
c.save("d2-s6-transformer-block-postnorm", OUT)
