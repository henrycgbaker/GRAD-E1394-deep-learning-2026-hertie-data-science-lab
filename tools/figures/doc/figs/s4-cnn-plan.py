"""s4-cnn-plan: what a CNN does, zoomed out, no numbers. The "plan" figure for the end of part A, and the same figure
with one stage highlighted as the "you are here" strip for parts B-G.
  image -> detect (small detectors, slid everywhere) -> maps (where is each pattern) -> shrink -> detect again
  (patterns of patterns) -> shrink -> a short list of features (whether) -> the MLP from S2 -> y-hat.
Everything is computed for real on a 12 x 12 image (a vertical line meeting a horizontal line): layer 1 has a
vertical, a horizontal and a diagonal detector (the diagonal finds nothing); max-pool 2; layer 2 has four detectors
reading the three maps (vertical strokes, horizontal strokes, the junction of both, diagonals); global max gives the
4-number feature list. Maps are white (0) to red (strong), image grey, detectors on the blue-white-red scale.
Outputs: s4-cnn-plan (all on), s4-cnn-here-{B,C,D,E,F,G}."""
from s4_web_common import *
from matplotlib.patches import Circle

ARROW = "#808080"
GREY = "#d9d9d9"
LGREY = "#ededed"
X = np.zeros((12, 12), int)
X[:, 4] = 1
X[7, 4:] = 1
V = np.array([[-1, 2, -1]] * 3)
Hk = V.T
Dg = np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]])
K1 = [V, Hk, Dg]
relu = lambda a: np.maximum(a, 0)   # noqa: E731


def pool(a, k=2):
    n = a.shape[0] // k
    return a[:n * k, :n * k].reshape(n, k, n, k).max(axis=(1, 3))


M1 = [relu(corr(X, k)) for k in K1]                 # 3 x 10 x 10
P1 = [pool(m) for m in M1]                          # 3 x 5 x 5
ones = np.ones((3, 3))
zero = np.zeros((3, 3))
K2 = [([ones, zero, zero], 0), ([zero, ones, zero], 0), ([ones, ones, zero], -26), ([zero, zero, ones], 0)]
M2 = [relu(sum(corr(p, k) for p, k in zip(P1, ks)) + b) for ks, b in K2]   # 4 x 3 x 3
F = np.array([m.max() for m in M2])


def mcol(M, lim, on):
    lim = lim or 1
    return [[(tint(RED, 0.85 * min(v / lim, 1)) if on else (LGREY if v > 0 else "white")) for v in row] for row in M]


def draw(stem, hi=None, strip=False):
    on = lambda k: hi is None or k in hi   # noqa: E731
    ec = lambda k: EDGE if on(k) else GREY   # noqa: E731
    tc = lambda k: TEXT if on(k) else "#bdbdbd"   # noqa: E731
    ac = lambda k: ARROW if on(k) else GREY   # noqa: E731
    c = Canvas(3460, 1000)
    MID, TY, off = 520, 90, 60

    def stack(key, x, mats, cell, lim):
        n = mats[0].shape[0]
        K = len(mats)
        y = MID - n * cell / 2 + (K - 1) * off / 2
        for k in range(K - 1, -1, -1):
            grid(c, x + k * off, y - k * off, mats[k], cell, fcs=mcol(mats[k], lim, on(key)), show=False,
                 ec=(GRIDC if on(key) else LGREY), lw=1.0, z=20 - 3 * k, outline=ec(key), outline_lw=2.6)
        return x + n * cell + (K - 1) * off

    def kern(key, x, W, cell=24):
        fc = dcol(W, 2) if on(key) else [[LGREY if v > 0 else "white" for v in r] for r in W]
        grid(c, x - 1.5 * cell, MID - 150 - 3 * cell, W, cell, fcs=fc, show=False, ec=(GRIDC if on(key) else LGREY),
             lw=1.0, outline=ec(key), outline_lw=2.4)

    def step(key, x0, x1, title, W=None):
        harrow(c, (x0, MID), (x1, MID), color=ac(key), lw=3.4)
        c.text((x0 + x1) / 2, TY, T(title), fs=30, color=tc(key))
        if W is not None:
            kern(key, (x0 + x1) / 2, W)

    # image
    IC = 26
    ix = 110
    fx, _ = grey_cells(X, 1, 0)
    if not on("img"):
        fx = [[LGREY if v else "white" for v in r] for r in X]
    grid(c, ix, MID - 6 * IC, X, IC, fcs=fx, show=False, ec=(GRIDC if on("img") else LGREY), lw=1.0, outline=ec("img"),
         outline_lw=2.6)
    if on("win"):
        rect(c, ix + 3 * IC, MID - 6 * IC + 6 * IC, 3 * IC, 3 * IC, fc="none", ec=OCHRE, lw=5, z=9)
    c.text(ix + 6 * IC, TY, T("image"), fs=30, color=tc("img"))
    r = ix + 12 * IC
    G1 = 270
    step("det1", r + 40, r + G1 - 20, "detect", V)
    x = r + G1
    r = stack("maps1", x, M1, 26, max(m.max() for m in M1))
    if on("win"):
        rect(c, x + 3 * 26, MID - 5 * 26 + off + 6 * 26, 26, 26, fc="none", ec=OCHRE, lw=5, z=30)
    c.text((x + r) / 2, TY, T("maps"), fs=30, color=tc("maps1"))
    step("shr1", r + 40, r + 250, "shrink")
    x = r + 270
    r = stack("pool1", x, P1, 32, max(m.max() for m in P1))
    step("det2", r + 40, r + G1 - 20, "detect", ones)
    x = r + G1
    r = stack("maps2", x, M2, 40, max(m.max() for m in M2))
    c.text((x + r) / 2, TY, T("maps"), fs=30, color=tc("maps2"))
    step("shr2", r + 40, r + 320, "shrink")
    x = r + 400
    # feature list
    FC = 62
    fy = MID - 2 * FC
    fcs = [[tint(RED, 0.85 * v / F.max()) if on("vec") else (LGREY if v else "white")] for v in F]
    grid(c, x, fy, F.reshape(-1, 1), FC, fcs=fcs, show=False, ec=(GRIDC if on("vec") else LGREY), lw=1.2,
         outline=ec("vec"), outline_lw=2.6)
    c.text(x + FC / 2, TY, T("features"), fs=30, color=tc("vec"))
    xv = x + FC
    # MLP
    c.text(xv + 300, TY, T("decide"), fs=30, color=tc("mlp"))
    L1 = [(xv + 230, MID + d) for d in (-110, 0, 110)]
    L2 = [(xv + 420, MID + d) for d in (-60, 60)]
    for i in range(4):
        for p in L1:
            c.ax.plot([xv + 14, p[0] - 28], [fy + (i + .5) * FC, p[1]], color=ac("mlp"), lw=1.6, zorder=1)
    for p in L1:
        for q in L2:
            c.ax.plot([p[0] + 28, q[0] - 28], [p[1], q[1]], color=ac("mlp"), lw=1.6, zorder=1)
    for p in L1 + L2:
        c.ax.add_patch(Circle(p, 28, fc="white", ec=ec("mlp"), lw=3.2, zorder=3))
    harrow(c, (xv + 470, MID), (xv + 590, MID), color=ac("mlp"), lw=3.4)
    c.text(xv + 640, MID, r"$\hat{y}$", fs=40, color=tc("mlp"))
    # where -> whether
    wy = MID + 300
    a0, a1 = ix + 12 * IC + G1, xv
    harrow(c, (a0, wy), (a1, wy), color=(MUTED if on("ww") else GREY), lw=2.6)
    c.text(a0, wy + 55, T("where is it?"), fs=28, color=(MUTED if on("ww") else "#bdbdbd"), ha="left")
    c.text(a1, wy + 55, T("is it there?"), fs=28, color=(MUTED if on("ww") else "#bdbdbd"), ha="right")
    c.save(stem, OUT)


ALL = None
draw("s4-cnn-plan", ALL)
draw("s4-cnn-here-B", {"img", "win", "det1", "maps1"})
draw("s4-cnn-here-C", {"img", "det1", "maps1", "det2", "maps2", "pool1"})
draw("s4-cnn-here-D", {"det1", "maps1", "det2", "maps2"})
draw("s4-cnn-here-E", {"det1", "det2"})
draw("s4-cnn-here-F", {"shr1", "pool1", "shr2", "vec", "ww", "maps1", "maps2"})
draw("s4-cnn-here-G", ALL)
print(F, [m.max() for m in M1], [m.max() for m in P1], [m for m in M2])
