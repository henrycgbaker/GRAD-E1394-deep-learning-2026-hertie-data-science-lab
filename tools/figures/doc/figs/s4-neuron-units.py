"""s4-conv-neuron-nodes / s4-dense-neuron-nodes: s4-conv-neuron-unit and s4-dense-neuron-unit redrawn with the inputs
as units (nodes), exactly in the look of the S2 neuron figure (s1-neuron-simple): input nodes on the left, one weighted
arrow each into Sigma, + b from below, z, the squash g (ReLU), h.
conv: the 9 pixels of the 3x3 window, flattened (x_1..x_9), with the 9 kernel weights (-1, +2, -1 per row); z = 5.
dense: all 49 pixels of the 7x7 image (x_1..x_49; first three and last two drawn, dots between), each with its own
weight (the same seeded weights as s4-dense-neuron-unit); z = 5.
Arrows coloured by weight on the shared diverging scale (red +, white 0, blue -); weight values written by each arrow;
b blue, g red, as in the S2 figure."""
from s4_web_common import *

ACT = "#b3302f"
X = np.zeros((7, 7), int)
X[:, 1] = 1
X[4, 3:] = 1
SG = lambda v: f"${int(v):+d}$" if v else "$0$"   # noqa: E731


def neuron(name, xs_lab, xvals, ws, title, dims, z, dots_after=None):
    n = len(xs_lab)
    R = 40
    IX = 420
    sp = 100
    H = 220 + n * sp + (sp if dots_after is not None else 0) + 60
    c = Canvas(2360, H)
    ys, y = [], 170
    for k in range(n):
        ys.append(y)
        y += sp
        if dots_after is not None and k == dots_after:
            c.text(IX, y - 10, r"$\vdots$", fs=34, color="#555555")
            y += sp
    SX, SY = 1210, (ys[0] + ys[-1]) / 2
    lim = 2
    for k, (yy, w) in enumerate(zip(ys, ws)):
        col = dcol(np.array([[w]]), lim)[0][0] if w else "#cfcfcf"
        c.arrow((IX, yy), (SX, SY), R, 78, color=col if w else "#bbbbbb", lw=3.2, head=20)
        # weight value next to the arrow, a third of the way along
        t = 0.30
        c.text(IX + t * (SX - IX), yy + t * (SY - yy) - 22, SG(w), fs=20,
               color=(RED if w > 0 else BLUE) if w else MUTED)
    for yy, lab, v in zip(ys, xs_lab, xvals):
        fx, tx = grey_cells(np.array([[v]]), 0, 1)
        c.node((IX, yy), R, label=lab, fs=24, fc=fx[0][0], label_color=tx[0][0])
    c.text(IX, ys[0] - 95, T(title), fs=28)
    c.text(IX, ys[-1] + 85, T(dims), fs=22, color=MUTED)
    c.node((SX, SY), 78, label=r"$\Sigma$", fs=44)
    b0 = (SX, SY + 260)
    c.arrow(b0, (SX, SY), 0, 78, color=BLUE, lw=3.6, head=26)
    c.ax.plot([b0[0]], [b0[1]], "o", ms=11, color=BLUE)
    c.text(SX, b0[1] + 55, r"$b = -1$", fs=30, color=BLUE)
    G, Hn = (1660, SY), (2110, SY)
    c.arrow((SX, SY), G, 78, 62, lw=3.6, head=26)
    c.text((SX + G[0]) / 2, SY - 48, rf"$z = {z}$", fs=32)
    c.node(G, 62, icon="relu", icon_color=ACT)
    c.text(G[0], G[1] + 100, r"$g = \mathrm{ReLU}$", fs=28, color=ACT)
    c.arrow(G, Hn, 62, 62, lw=3.6, head=26)
    c.node(Hn, 62, label=r"$h$", fs=40)
    c.text(Hn[0], Hn[1] + 100, rf"$h = {max(z, 0)}$", fs=28)
    c.save(name, OUT)


# conv: the window
Wk = np.array([[-1, 2, -1]] * 3)
P = X[0:3, 0:3].ravel()
neuron("s4-conv-neuron-nodes", [rf"$x_{{{k + 1}}}$" for k in range(9)], P, Wk.ravel(),
       "window of X, flattened", "9 inputs, 9 weights (the kernel)", int((P * Wk.ravel()).sum()) - 1)

# dense: the whole image, with the same weights as s4-dense-neuron-unit
rng = np.random.default_rng(3)
while True:
    W = rng.integers(-2, 3, size=(7, 7))
    if 4 <= int((X * W).sum()) <= 9:
        break
xf, wf = X.ravel(), W.ravel()
idx = [0, 1, 2, 47, 48]
neuron("s4-dense-neuron-nodes", [rf"$x_{{{i + 1}}}$" for i in idx], xf[idx], wf[idx],
       "the whole image X, flattened", "49 inputs, 49 weights of its own", int((X * W).sum()) - 1, dots_after=2)
