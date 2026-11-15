"""s3-residual-block: x -> W(1) -> g -> W(2) gives F(x); the identity skip carries x round;
the two are added and passed through g:  h = g(x + F(x))  (He et al. 2016)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from s34_common import (Canvas, harrow, BLUE, TEAL, TERRA, MUTED, EDGE, RED, ARROW, OUT)

c = Canvas(1760, 600)
Y = 340
r, rs = 70, 44
X_IN, X_U1, X_ADD, X_U2, X_OUT = 120, 520, 900, 1210, 1540
# main path
c.arrow((X_IN, Y), (X_U1, Y), r, r, color=BLUE, lw=5.0, head=30)
c.arrow((X_U1, Y), (X_ADD, Y), r, rs, color=TEAL, lw=5.0, head=30)
c.arrow((X_ADD, Y), (X_U2, Y), rs, r, lw=3.6)
c.arrow((X_U2, Y), (X_OUT, Y), r, 30, lw=3.6)
# identity skip: arcs over the top from x to the +
c.arrow((X_IN, Y), (X_ADD, Y), r, rs, color=TERRA, lw=5.0, head=30, rad=-0.58, z=2)
# biases as stub arrows
for x, lab, col in [(X_U1, r"$b^{(1)}$", BLUE), (X_ADD, r"$b^{(2)}$", TEAL)]:
    rr = r if x == X_U1 else rs
    harrow(c, (x, Y + rr + 95), (x, Y + rr + 8), color=col, lw=3.4, head=24)
    c.text(x + 18, Y + rr + 112, lab, fs=26, color=col, ha="left")
# units
c.node((X_IN, Y), r, label=r"$x$", fs=40)
c.node((X_U1, Y), r, icon="sigmoid", icon_color=RED)
c.node((X_ADD, Y), rs, label=r"$+$", fs=36, lw=4.5)
c.node((X_U2, Y), r, icon="sigmoid", icon_color=RED)
# labels
c.text((X_IN + X_U1) / 2 - 15, Y + 58, r"$W^{(1)}$", fs=30, color=BLUE)
c.text((X_U1 + X_ADD) / 2 - 15, Y + 58, r"$W^{(2)}$", fs=30, color=TEAL)
c.text((X_U1 + X_ADD) / 2 - 15, Y - 62, r"$F(x)$", fs=32, color=TEAL)
c.text((X_IN + X_ADD) / 2, Y - 285, r"$x$", fs=34, color=TERRA)
c.text(X_OUT + 18, Y, r"$h$", fs=36, ha="left")
c.save("s3-residual-block", OUT)
