"""s4-template-tile: 'a kernel is a template' on the real tile. Two 7x7 templates: a bright line running top-left to
bottom-right (the road's direction) and the same line turned 90 degrees. Each is slid over the tile; the feature map
(after ReLU) lights up where the tile looks like the template: the first finds the road, the second barely responds.
Templates zero-mean (bright line +, surroundings -), drawn blue, deeper = larger; maps plum, same scale for both."""
from s4_web_common import *

n = 7
D = np.eye(n) + 0.5 * (np.eye(n, k=1) + np.eye(n, k=-1))
D = D - D.mean()
T1, T2 = D, np.fliplr(D)
X = G - G.mean()
M1, M2 = np.maximum(corr(X, T1), 0), np.maximum(corr(X, T2), 0)
vmax = float(np.percentile(np.concatenate([M1.ravel(), M2.ravel()]), 99.5))

c = Canvas(2350, 1200)
S = 420
TY = 1200 / 2 - S / 2 + 20
c.ax.imshow(G, cmap="gray", vmin=0, vmax=1, extent=(80, 80 + S, TY + S, TY), zorder=2, interpolation="nearest")
rect(c, 80, TY, S, S, fc="none", lw=2.5, z=3)
labels(c, 80 + S / 2, TY, TY + S, "image", r"$X$", r"$64 \times 64$")
CELL, MS = 30, 380
for r, (Tm, M, name) in enumerate(((T1, M1, "template: line ↘"), (T2, M2, "template: line ↗"))):
    y = 140 + r * 540
    kx = 820
    grid(c, kx, y + (MS - n * CELL) / 2, Tm, CELL, fcs=kcol(Tm), show=False)
    c.text(kx + n * CELL / 2, y - 40 + (MS - n * CELL) / 2, T(name.replace("↘", "").replace("↗", "")) if False
           else T(name.split(":")[0] + ":") + (r"$\ \searrow$" if "↘" in name else r"$\ \nearrow$"), fs=27)
    c.text(kx + n * CELL / 2, y + (MS + n * CELL) / 2 + 45, rf"$W_{r + 1}$", fs=32)
    harrow(c, (80 + S + 30, TY + S / 2), (kx - 40, y + MS / 2), lw=3)
    c.text(kx + n * CELL + 120, y + MS / 2, r"$\to$", fs=48)
    mx = kx + n * CELL + 230
    c.ax.imshow(M, cmap=PMAP, vmin=0, vmax=vmax, extent=(mx, mx + MS, y + MS, y), zorder=2, interpolation="nearest")
    rect(c, mx, y, MS, MS, fc="none", lw=2.5, z=3)
    c.text(mx + MS + 30, y + MS / 2, rf"$\mathrm{{ReLU}}(X \star W_{r + 1})$", fs=28, ha="left")
c.text(820 + n * CELL + 230 + MS / 2, 90, T("feature map: where it matches"), fs=28)
c.save("s4-template-tile", OUT)
