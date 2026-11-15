"""s2-paths-net-2 / s2-paths-net-4: the multi-path (multivariate chain rule) figures redrawn in the house
network style (bottom-to-top, units with their activation in red), as a mock-up for comparison.
  -2: a and b in one layer, u and v in the next, f on top. The routes from a are coloured; b is grey.
  -4: w feeds a and b, which both feed u and v: four routes from w to f.
Routes are ochre (the gradient colour of the chain figures); everything off-route is grey.
Run: python s2-paths-network.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from nn_style import Canvas, MUTED, OCHRE

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, EDGE, GH = "#b3302f", "#111111", "#cfcfcf"
R = 60


def unit(c, p, lab, on=True, icon="sigmoid"):
    c.node(p, R, icon=icon, icon_color=ACT if on else GH, ec=EDGE if on else GH)
    c.text(p[0] - R - 22, p[1], lab, fs=34, ha="right", color=EDGE if on else GH)


def fig2():
    c = Canvas(2000, 1000)
    A, B, U, V, F = (330, 820), (730, 820), (330, 480), (730, 480), (530, 150)
    for s, t, on in ((A, U, 1), (A, V, 1), (B, U, 0), (B, V, 0), (U, F, 1), (V, F, 1)):
        c.arrow(s, t, R, R, color=OCHRE if on else GH, lw=4.2 if on else 2.6, head=26 if on else 18, z=3 if on else 1)
    unit(c, A, r"$a$"); unit(c, B, r"$b$", on=False); unit(c, U, r"$u$"); unit(c, V, r"$v$")
    unit(c, F, r"$f$", icon="identity")
    for y, s_ in ((820, r"$\mathrm{one\ layer}$"), (480, r"$\mathrm{the\ next\ layer}$"), (150, r"$\mathrm{output}$")):
        c.text(890, y, s_, fs=24, color=MUTED, ha="left")
    c.text(1530, 420, r"$\frac{\partial f}{\partial a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a}"
                      r" + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}$", fs=34, color=EDGE)
    c.text(1530, 520, r"$\mathrm{one\ term\ per\ route\ from}\ a$", fs=22, color=MUTED)
    c.save("s2-paths-net-2", OUT)


def fig4():
    c = Canvas(1900, 1250)
    Wn, A, B, U, V, F = (530, 1090), (330, 790), (730, 790), (330, 470), (730, 470), (530, 150)
    for s, t in ((Wn, A), (Wn, B), (A, U), (A, V), (B, U), (B, V), (U, F), (V, F)):
        c.arrow(s, t, R, R, color=OCHRE, lw=4.0, head=26, z=3)
    c.node(Wn, R, label=r"$w$", fs=38)
    unit(c, A, r"$a$"); unit(c, B, r"$b$"); unit(c, U, r"$u$"); unit(c, V, r"$v$")
    unit(c, F, r"$f$", icon="identity")
    for y, s_ in ((1090, r"$\mathrm{a\ parameter}$"), (790, r"$\mathrm{layer}\ 1$"), (470, r"$\mathrm{layer}\ 2$"),
                  (150, r"$\mathrm{output}$")):
        c.text(890, y, s_, fs=24, color=MUTED, ha="left")
    rows = [r"$w \to a \to u \to f\!:\ \ \frac{\partial f}{\partial u}\frac{\partial u}{\partial a}\frac{\partial a}{\partial w}$",
            r"$w \to a \to v \to f\!:\ \ \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}\frac{\partial a}{\partial w}$",
            r"$w \to b \to u \to f\!:\ \ \frac{\partial f}{\partial u}\frac{\partial u}{\partial b}\frac{\partial b}{\partial w}$",
            r"$w \to b \to v \to f\!:\ \ \frac{\partial f}{\partial v}\frac{\partial v}{\partial b}\frac{\partial b}{\partial w}$"]
    for k, s_ in enumerate(rows):
        c.text(1180, 380 + k * 120, s_, fs=26, ha="left", color=EDGE)
    c.text(1180, 380 + 4 * 120, r"$\frac{\partial f}{\partial w} = \mathrm{the\ sum\ of\ the\ four}$", fs=28, ha="left",
           color=EDGE)
    c.save("s2-paths-net-4", OUT)


fig2()
fig4()
print("wrote", OUT)
