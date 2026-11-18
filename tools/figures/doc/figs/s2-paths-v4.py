"""s2-four-paths-v3: as s2-four-paths-v2 (w in layer 0 reaches the output along four routes; h-notation, per-layer
colours), but each route now ends at the loss L: L floats above y-hat (dashed ochre step, as in the s2-chain-* figures),
every written-out chain ends ... -> y-hat -> L, and every product starts with the shared ochre factor dL/dy-hat.
Imports the helpers of s2-paths-v3.py.  Run: python s2-paths-v4.py [outdir]"""
import sys, os, importlib.util
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from matplotlib.patches import FancyBboxPatch
from nn_style import Canvas, OCHRE
spec = importlib.util.spec_from_file_location("pv3", os.path.join(HERE, "s2-paths-v3.py"))
pv3 = importlib.util.module_from_spec(spec)
_argv = sys.argv[:]; sys.argv = [sys.argv[0], "/tmp"]          # run v3's module body into a throwaway dir
spec.loader.exec_module(pv3); sys.argv = _argv
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
H, Y, d, seq, unit, edge, mini, R, EDGE, GH = pv3.H, pv3.Y, pv3.d, pv3.seq, pv3.unit, pv3.edge, pv3.mini, pv3.R, pv3.EDGE, pv3.GH
B1, B2, B3 = pv3.B1, pv3.B2, pv3.B3
LS = r"\mathcal{L}"


def loss_box(c, p, r=R, fs=40):
    c.ax.add_patch(FancyBboxPatch((p[0] - r, p[1] - r), 2 * r, 2 * r, boxstyle="round,pad=0,rounding_size=18",
                                  fc="white", ec=OCHRE, lw=4.0, zorder=3))
    c.text(p[0], p[1], rf"${LS}$", fs=fs, color=OCHRE)


c = Canvas(3150, 1000)
Wn, S1, S2, A, B, U, V, F = [(200, 190), (200, 480), (200, 770), (560, 330), (560, 640), (900, 330), (900, 640), (1220, 485)]
LP = (1220, 130)
edge(c, Wn, A, B1); edge(c, Wn, B, B1)
for s in (S1, S2):
    edge(c, s, A, None); edge(c, s, B, None)
for s in (A, B):
    edge(c, s, U, B2); edge(c, s, V, B2)
edge(c, U, F, B3); edge(c, V, F, B3)
c.node(Wn, R, label=r"$w$", fs=38)
for s in (S1, S2):
    c.node(s, R, ec=GH)
for p, lab in ((A, H(1, 1)), (B, H(1, 2)), (U, H(2, 1)), (V, H(2, 2))):
    unit(c, p, lab, side="above")
c.node(F, R, icon="identity", icon_color=pv3.ACT, ec=EDGE)
c.text(F[0] + R + 22, F[1], rf"${Y}$", fs=30, ha="left")
c.arrow(F, LP, R, R, color=OCHRE, lw=4.2, head=26, ls=(0, (6, 4)))
loss_box(c, LP)
for x, s_ in ((200, r"layer\ 0"), (560, r"layer\ 1"), (900, r"layer\ 2"), (1220, "output")):
    c.text(x, 900, rf"$\mathrm{{{s_}}}$", fs=24, color=pv3.MUTED)
X0, Y0, DY = 1450, 150, 165
for k, (j1, j2) in enumerate(((1, 1), (1, 2), (2, 1), (2, 2))):
    y = Y0 + k * DY
    xs_end = mini(c, X0, y, ["w", H(1, j1), H(2, j2), Y], [B1, B2, B3], gap=165)
    # append the loss to the mini chain: dashed ochre step into a small rounded box
    lx = xs_end - 50 + 165
    c.arrow((xs_end - 50, y), (lx, y), 50, 50, color=OCHRE, lw=3.4, head=20, ls=(0, (5, 3)), z=3)
    loss_box(c, (lx, y), r=50, fs=24)
    seq(c, lx + 50 + 50, y, [(d(LS, Y), OCHRE), (d(Y, H(2, j2)), B3), (d(H(2, j2), H(1, j1)), B2),
                             (d(H(1, j1), "w"), B1)], fs=30)
seq(c, X0, 860, [(d(LS, "w"), EDGE), (r"$= \mathrm{the\ sum\ of\ the\ four}$", EDGE)], fs=34)
c.save("s2-four-paths-v3", OUT)
print("wrote", OUT)
