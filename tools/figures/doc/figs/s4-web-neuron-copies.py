"""s4-web-neuron-copies (after Olah, 'Conv Nets: A Modular Perspective'): a convolution is one small unit, A,
copied at every position. Each copy sees three neighbouring inputs and uses the SAME three weights (the same three
blues, in the same order). A second layer, B, does the same on the A's, so each B sees five inputs."""
from s4_web_common import *

c = Canvas(3050, 1000)
n = 9
xs = [260 + i * 250 for i in range(n)]
YX, YA, YB = 820, 510, 190
SH_A = [tint(BLUE, t) for t in (0.35, 0.65, 0.95)]
SH_B = [tint(TEAL, t) for t in (0.35, 0.65, 0.95)]


def box(x, y, label, col, w=120, h=90):
    c.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=14",
                                  fc=tint(col, 0.15), ec=col, lw=4, zorder=6))
    c.text(x, y, label, fs=32, z=8)


vals = 0.25 + 0.6 * np.abs(np.sin(np.arange(n) * 1.3))
for i, x in enumerate(xs):
    c.ax.add_patch(Circle((x, YX), 44, fc=tint("#777777", vals[i]), ec=EDGE, lw=3, zorder=6))
    c.text(x, YX + 85, rf"$x_{{{i + 1}}}$", fs=28)
# layer A: one copy per window of 3
xa = xs[1:-1]
for j, x in enumerate(xa):
    for d in range(3):
        c.ax.plot([xs[j + d], x], [YX - 44, YA + 45], color=SH_A[d], lw=4, zorder=2, solid_capstyle="round")
    box(x, YA, r"$A$", BLUE)
# layer B: one copy per window of 3 A's
xb = xa[1:-1]
for j, x in enumerate(xb):
    for d in range(3):
        c.ax.plot([xa[j + d], x], [YA - 45, YB + 45], color=SH_B[d], lw=4, zorder=2, solid_capstyle="round")
    box(x, YB, r"$B$", TEAL)
# follow one B down to the 5 inputs it sees
jb = 2
rect(c, xs[jb] - 64, YX - 60, xs[jb + 4] - xs[jb] + 128, 120, fc="none", ec=OCHRE, lw=5, z=9)
rect(c, xb[jb] - 80, YB - 65, 160, 130, fc="none", ec=OCHRE, lw=5, z=9)
c.text(xs[-1] + 170, YX, T("input"), fs=28, ha="left")
c.text(xs[-1] + 170, YA, T("layer 1: copies of A"), fs=28, ha="left")
c.text(xs[-1] + 170, YB, T("layer 2: copies of B"), fs=28, ha="left")
c.text(xs[-1] + 170, YA + 50, T("3 weights, shared"), fs=23, color=MUTED, ha="left")
c.text(xs[-1] + 170, YB + 50, T("3 weights, shared"), fs=23, color=MUTED, ha="left")
c.save("s4-web-neuron-copies", OUT)
