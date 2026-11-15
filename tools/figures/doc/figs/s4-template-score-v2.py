"""s4-template-numbers: 'a kernel is a template', in numbers.
Top row: one template W (a vertical bright line, written as numbers) and three 3x3 patches. Patch times template,
summed, is large when the patch looks like the template (a vertical line: 6), zero for a flat patch, and zero for the wrong
pattern (a horizontal line: the +2 column and the -1 columns cancel).
Bottom row: slide the same template over a small image holding one vertical and one horizontal line: the feature map
(after ReLU) lights up on the vertical line only.
Colours: image/patches grey, template blue, scores and map plum, the best match gold."""
from s4_web_common import *

W = np.array([[-1, 2, -1]] * 3)
patches = [("vertical line", np.array([[0, 1, 0]] * 3)),
           ("flat", np.ones((3, 3), int)),
           ("horizontal line", np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]]))]
X = np.zeros((7, 7), int)
X[:, 1] = 1                       # a vertical line
X[4, 3:] = 1                      # a horizontal line
Y = np.maximum(corr(X, W), 0)

c = Canvas(2450, 760)
CELL = 70
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731
# --- top: the template and three patches ---------------------------------------------------------
TX, TY = 120, 290
grid(c, TX, TY, W, CELL, fcs=kcol(W), fmt=SG, fs=21)
labels(c, TX + 1.5 * CELL, TY, TY + 3 * CELL, "template", r"$W$", T("the weights"))
for k, (name, P) in enumerate(patches):
    x = 620 + k * 610
    fx, tx = grey_cells(P, 0, 1)
    grid(c, x, TY, P, CELL, fcs=fx, tc=tx, fmt="{:d}", fs=24)
    s = int((P * W).sum())
    c.text(x + 3 * CELL + 90, TY + 1.5 * CELL, r"$\to$", fs=40)
    sx = x + 3 * CELL + 200
    best = s == max(int((p * W).sum()) for _, p in patches)
    rect(c, sx - 55, TY + 1.5 * CELL - 55, 110, 110, fc=pcol([[max(s, 0)]], 6)[0][0], ec=OCHRE if best else GRIDC,
         lw=6 if best else 2, z=3)
    c.text(sx, TY + 1.5 * CELL, rf"${s}$", fs=36, z=6)
    c.text(sx, TY + 1.5 * CELL + 95, T("score"), fs=23, color=MUTED)
    c.text(x + 1.5 * CELL, TY + 3 * CELL + 45, r"$\mathrm{window\ of}\ X$", fs=24, color=MUTED)
    c.text(x + 1.5 * CELL + 100, TY - 48, T(name), fs=27)
c.text(1430, TY - 160, T("three windows of the image") + r"$\ X$", fs=30)
c.ax.plot([620, 2240], [TY - 115, TY - 115], color=MUTED, lw=2)
c.text(1430, TY + 3 * CELL + 150, T("score: multiply entry by entry, then add up"), fs=28, color=MUTED)
c.save("s4-template-score-v2", OUT)
