"""
s2-backprop-chain (house style): the chain x -> z -> h -> y_hat -> L for one weight path.
Forward edges and backward factors share a colour, so each local derivative matches the step it comes from:
  x w1 (layer-1 blue)   sigma(.) (red, the activation)   x w2 (layer-2 teal)   (y - y_hat)^2 (ochre, the loss)
The same colours are used in the LaTeX below the figure in the doc.
Run:  python gen_backprop_chain.py [outdir]
"""
import sys
import numpy as np
from nn_style import Canvas, MUTED, BLUE, TEAL, OCHRE

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
ACT = "#b3302f"
EDGE = "#111111"
COL = [BLUE, ACT, TEAL, OCHRE]          # one colour per step (forward edge = backward factor)

# worked numbers: x = 2, w1 = 0.5, w2 = 1, y = 1
x, w1, w2, y = 2.0, 0.5, 1.0, 1.0
z = w1 * x
h = 1 / (1 + np.exp(-z))
yh = w2 * h
L = (y - yh) ** 2
dL_dyh = -2 * (y - yh)
g_w2 = dL_dyh * h
g_w1 = dL_dyh * w2 * h * (1 - h) * x

c = Canvas(2120, 680)
R = 58
XS = [150, 605, 1060, 1515, 1970]
YF, YB = 230, 450
names = [r"$x$", r"$z$", r"$h$", r"$\hat{y}$", r"$\mathcal{L}$"]
vals = [r"$x = 2$", r"$z = %.0f$" % z, r"$h = %.3f$" % h, r"$\hat{y} = %.3f$" % yh, r"$\mathcal{L} = %.3f$" % L]
fwd = [r"$\times\, w_1$", r"$\sigma(\cdot)$", r"$\times\, w_2$", r"$(y - \hat{y})^2$"]
bwd = [r"$\frac{\partial z}{\partial w_1} = x$", r"$\frac{\partial h}{\partial z} = \sigma'(z)$",
       r"$\frac{\partial \hat{y}}{\partial h} = w_2$", r"$\frac{\partial \mathcal{L}}{\partial \hat{y}} = -2(y - \hat{y})$"]

for k in range(4):
    a, b = XS[k], XS[k + 1]
    c.arrow((a, YF), (b, YF), R, R, color=COL[k], lw=4.2, head=28)                  # forward
    c.text((a + b) / 2, YF - 50, fwd[k], fs=30, color=COL[k])
    c.arrow((b - R - 20, YB), (a + R + 20, YB), 0, 0, color=COL[k], lw=4.2, head=28)  # backward, right to left
    c.text((a + b) / 2, YB + 62, bwd[k], fs=28, color=COL[k])
for k, (px, nm, v) in enumerate(zip(XS, names, vals)):
    if k == 2:
        c.node((px, YF), R, icon="sigmoid", icon_color=ACT)      # h: the unit after its activation
        c.text(px, YF - R - 48, nm, fs=34)
    else:
        c.node((px, YF), R, label=nm, fs=40)
    c.text(px, YF + R + 38, v, fs=22, color=MUTED)

# the two gradients, under the weight each one belongs to
c.text((XS[0] + XS[1]) / 2, 620, r"$\frac{\partial \mathcal{L}}{\partial w_1} = %.3f$" % g_w1, fs=30, color=EDGE)
c.text((XS[2] + XS[3]) / 2, 620,
       r"$\frac{\partial \mathcal{L}}{\partial w_2} = \frac{\partial \mathcal{L}}{\partial \hat{y}}\, h = %.3f$" % g_w2,
       fs=30, color=EDGE)
c.save("s2-backprop-chain", OUT)
print("wrote", OUT, round(g_w1, 3), round(g_w2, 3), round(dL_dyh, 3))
