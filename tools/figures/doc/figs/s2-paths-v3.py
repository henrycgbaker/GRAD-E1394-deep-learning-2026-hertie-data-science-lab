"""Multi-path (multivariate chain rule) figures, v3: one notation and one colouring for all of them.
Notation (house): units are h^{(l)}_j (layer l, unit j); the output is y_hat; the parameter w sits in layer 0.
Colouring (house, per layer): an edge takes the colour of the layer it feeds (into layer 1 BLUE, into layer 2 TEAL,
into the output PLUM); each local factor d(out)/d(in) takes its edge's colour, in the network, the written-out
chains and the formulae. Off-route units and edges (the siblings) are grey.
  s2-paths-net-2-v3   house style (bottom to top): h1_1 reaches y_hat through h2_1 and h2_2; sibling h1_2 grey
  s2-paths-net-4-v3   house style: w (layer 0) reaches y_hat along four routes; sibling parameters grey
  s2-two-paths-v2     the original left-to-right layout, same notation and colours
  s2-four-paths-v2    the original left-to-right layout, same notation and colours
Run: python s2-paths-v3.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from nn_style import Canvas, MUTED
from gen_net_layers import LAYER

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, EDGE, GH = "#b3302f", "#111111", "#cfcfcf"
B1, B2, B3 = LAYER
R = 60


def H(l, j):
    return rf"h^{{({l})}}_{{{j}}}"


Y = r"\hat{y}"


def d(o, i):
    return rf"$\frac{{\partial {o}}}{{\partial {i}}}$"


def seq(c, x, y, pieces, fs=30):
    rend = c.fig.canvas.get_renderer(); inv = c.ax.transData.inverted()
    for s_, col in pieces:
        t = c.ax.text(x, y, s_, fontsize=fs, color=col, ha="left", va="center", zorder=7)
        x = inv.transform((t.get_window_extent(rend).x1, 0))[0] + 4
    return x


def unit(c, p, lab, on=True, icon="sigmoid", side="left"):
    c.node(p, R, icon=icon, icon_color=ACT if on else GH, ec=EDGE if on else GH)
    if lab and side == "above":
        c.text(p[0], p[1] - R - 66, rf"${lab}$", fs=30, color=EDGE if on else GH)
    elif lab:
        c.text(p[0] - R - 18, p[1], rf"${lab}$", fs=30, ha="right", color=EDGE if on else GH)


def mini(c, x, y, names, cols, gap=175, r=50):
    xs = [x + k * gap for k in range(len(names))]
    for k in range(len(names) - 1):
        c.arrow((xs[k], y), (xs[k + 1], y), r, r, color=cols[k], lw=3.4, head=20, z=3)
    for xx, nm in zip(xs, names):
        c.node((xx, y), r, label=rf"${nm}$", fs=21, lw=3.0)
    return xs[-1] + r


def edge(c, s, t, col, r1=R, r2=R):
    c.arrow(s, t, r1, r2, color=col or GH, lw=4.2 if col else 2.4, head=26 if col else 16, z=3 if col else 1)


# ---------- the two-route example: h1_1 -> {h2_1, h2_2} -> y_hat
def two_routes(c, P, labels_xy, X0, Ys, Ysum, horizontal=False):
    A, B, U, V, F = P
    for s, t, col in ((A, U, B2), (A, V, B2), (B, U, None), (B, V, None), (U, F, B3), (V, F, B3)):
        edge(c, s, t, col)
    side = "above" if horizontal else "left"
    unit(c, A, H(1, 1), side=side); unit(c, B, H(1, 2), on=False, side=side)
    unit(c, U, H(2, 1), side=side); unit(c, V, H(2, 2), side=side); unit(c, F, Y, icon="identity", side=side)
    for (x, y), s_ in labels_xy:
        c.text(x, y, s_, fs=24, color=MUTED, ha="left" if not horizontal else "center")
    for y, j in zip(Ys, (1, 2)):
        xe = mini(c, X0, y, [H(1, 1), H(2, j), Y], [B2, B3])
        seq(c, xe + 60, y, [(d(Y, H(2, j)), B3), (d(H(2, j), H(1, 1)), B2)], fs=32)
    seq(c, X0 - 40, Ysum, [(d(Y, H(1, 1)), EDGE), (r"$=$", EDGE), (d(Y, H(2, 1)), B3), (d(H(2, 1), H(1, 1)), B2),
                           (r"$+$", EDGE), (d(Y, H(2, 2)), B3), (d(H(2, 2), H(1, 1)), B2)], fs=34)


def four_routes(c, P, labels_xy, X0, Y0, DY, Ysum, horizontal=False):
    Wn, S1, S2, A, B, U, V, F = P
    for s in (Wn,):
        edge(c, s, A, B1); edge(c, s, B, B1)
    for s in (S1, S2):
        edge(c, s, A, None); edge(c, s, B, None)
    for s in (A, B):
        edge(c, s, U, B2); edge(c, s, V, B2)
    edge(c, U, F, B3); edge(c, V, F, B3)
    c.node(Wn, R, label=r"$w$", fs=38)
    for s in (S1, S2):
        c.node(s, R, ec=GH)
    side = "above" if horizontal else "left"
    unit(c, A, H(1, 1), side=side); unit(c, B, H(1, 2), side=side); unit(c, U, H(2, 1), side=side)
    unit(c, V, H(2, 2), side=side); unit(c, F, Y, icon="identity", side=side)
    for (x, y), s_ in labels_xy:
        c.text(x, y, s_, fs=24, color=MUTED, ha="left" if not horizontal else "center")
    for k, (j1, j2) in enumerate(((1, 1), (1, 2), (2, 1), (2, 2))):
        y = Y0 + k * DY
        xe = mini(c, X0, y, ["w", H(1, j1), H(2, j2), Y], [B1, B2, B3], gap=165)
        seq(c, xe + 50, y, [(d(Y, H(2, j2)), B3), (d(H(2, j2), H(1, j1)), B2), (d(H(1, j1), "w"), B1)], fs=30)
    seq(c, X0, Ysum, [(d(Y, "w"), EDGE), (r"$= \mathrm{the\ sum\ of\ the\ four}$", EDGE)], fs=34)


L = lambda s: rf"$\mathrm{{{s}}}$"  # noqa: E731

# house style (bottom to top), layer names on the left
c = Canvas(2450, 1000); DX = 420
P = [(330 + DX, 820), (730 + DX, 820), (330 + DX, 480), (730 + DX, 480), (530 + DX, 150)]
two_routes(c, P, [((60, 820), L(r"layer\ 1")), ((60, 480), L(r"layer\ 2")), ((60, 150), L("output"))],
           1500, (330, 520), 760)
c.save("s2-paths-net-2-v3", OUT)

c = Canvas(2600, 1250); DX = 420
P = [(330 + DX, 1090), (530 + DX, 1090), (730 + DX, 1090), (330 + DX, 790), (730 + DX, 790), (330 + DX, 470),
     (730 + DX, 470), (530 + DX, 150)]
four_routes(c, P, [((60, 1090), L(r"layer\ 0\ (parameters)")), ((60, 790), L(r"layer\ 1")), ((60, 470), L(r"layer\ 2")),
                   ((60, 150), L("output"))], 1450, 300, 150, 940)
c.save("s2-paths-net-4-v3", OUT)

# the original left-to-right layout
c = Canvas(2250, 860)
P = [(240, 250), (240, 600), (620, 250), (620, 600), (980, 425)]
two_routes(c, P, [((240, 780), L(r"layer\ 1")), ((620, 780), L(r"layer\ 2")), ((980, 780), L("output"))],
           1250, (250, 470), 690, horizontal=True)
c.save("s2-two-paths-v2", OUT)

c = Canvas(2750, 1000)
P = [(200, 190), (200, 480), (200, 770), (560, 330), (560, 640), (900, 330), (900, 640), (1220, 485)]
four_routes(c, P, [((200, 900), L(r"layer\ 0")), ((560, 900), L(r"layer\ 1")), ((900, 900), L(r"layer\ 2")),
                   ((1220, 900), L("output"))], 1450, 150, 165, 860, horizontal=True)  # noqa
c.save("s2-four-paths-v2", OUT)
print("wrote", OUT)
