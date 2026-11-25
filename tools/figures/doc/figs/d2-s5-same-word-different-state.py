"""d2-s5-same-word-different-state: a second view of "The hidden state / Run over a sentence".
The two "the" of "the court overturned the ban" get the same input vector x = (0.3, 0.5, -0.4), but the states after
them differ: h_1 = (-0.06, -0.02, 0.47, -0.23), h_4 = (0.13, -0.10, 0.57, -0.07). Every number is imported from
d2-s5-rnn-hidden-state-run.py (EMB, HS, its plum-white-sage colour scale), so the two figures always agree.
  -1  after the first "the": its input vector and h_1 as a bar chart (one bar per hidden unit)
  -2  + after the second "the": the same input vector, h_4 as bars, h_1 dashed behind it for comparison
d2-s5-same-word-different-state.gif plays them; d2-s5-same-word-different-state.png = frame 2.
build.py does not see the import of d2-s5-rnn-hidden-state-run.py (loaded by path): rebuild this one too after
changing that script."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, W, snap, write_gif

_spec = importlib.util.spec_from_file_location("hsr", Path(__file__).with_name("d2-s5-rnn-hidden-state-run.py"))
HSR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HSR)

NAME = "d2-s5-same-word-different-state"
TOK = HSR.TOKENS
X_THE = HSR.EMB["the"]
H1, H4 = HSR.HS[1], HSR.HS[4]
CW, CH = 2060, 900
PX = [40, 1060]                       # panel left edges
PW = 960
Y_SENT, Y_X, Y0 = 70, 205, 600         # sentence, input vector, zero line of the bars
U = 330                               # canvas units per 1.0
BW, BD = 120, 190                     # bar width, spacing
XS = 112                               # input cell width


def _widths():
    import matplotlib.pyplot as plt
    c = Canvas(1000, 400)
    r = c.fig.canvas.get_renderer()
    out = [c.ax.text(0, 0, rf"$\mathbf{{{w}}}$", fontsize=FS_S).get_window_extent(r).width for w in TOK]
    plt.close(c.fig)
    return out


FS_S = 32
WS = _widths()


def sentence(c, p, upto):
    """Words of the sentence across panel p; word `upto` (0-based) is the current one, earlier ones read."""
    gap = 26
    x = PX[p] + PW / 2 + 40 - (sum(WS) + gap * (len(TOK) - 1)) / 2
    for i, (w, wd) in enumerate(zip(TOK, WS)):
        cur = i == upto
        col = INK if i <= upto else "#c4c4c4"
        c.text(x + wd / 2, Y_SENT, rf"$\mathit{{{w}}}$" if not cur else rf"$\mathbf{{{w}}}$", fs=FS_S, color=col)
        if cur:
            c.ax.plot([x - 4, x + wd + 4], [Y_SENT + 34] * 2, color=INK, lw=3, zorder=4)
        x += wd + gap


def xvec(c, p):
    x0 = PX[p] + PW / 2 - 1.5 * XS + 40
    c.text(x0 - 20, Y_X, rf"$x_{{{1 if p == 0 else 4}}} =$", fs=30, ha="right")
    for j, v in enumerate(X_THE):
        c.ax.add_patch(Rectangle((x0 + j * XS, Y_X - 38), XS, 76, fc=HSR.hcell(X_THE[j]), ec="#8a8a8a", lw=1.6, zorder=3))
        c.text(x0 + (j + .5) * XS, Y_X, rf"${v:.1f}$", fs=26, z=6, color=HSR.ink(v))


def bars(c, p, h, ghost=None):
    xb0 = PX[p] + PW / 2 - 1.5 * BD + 40
    c.ax.plot([xb0 - BW, xb0 + 3 * BD + BW], [Y0, Y0], color="#7a7a7a", lw=2.4, zorder=2)
    for v in (-0.5, 0.5):
        c.ax.plot([xb0 - BW, xb0 + 3 * BD + BW], [Y0 - v * U] * 2, color="#e4e4e4", lw=1.6, zorder=1)
        c.text(xb0 - BW - 14, Y0 - v * U, rf"${v:+.1f}$".replace("+", "+") if v > 0 else rf"${v:.1f}$", fs=22,
               color=MUTED, ha="right")
    c.text(xb0 - BW - 14, Y0, r"$0$", fs=22, color=MUTED, ha="right")
    for j, v in enumerate(h):
        x = xb0 + j * BD
        c.ax.add_patch(Rectangle((x - BW / 2, Y0), BW, -v * U, fc=HSR.hcell(v), ec="#6a6a6a", lw=2, zorder=3))
        c.text(x, Y0 - v * U + (-34 if v >= 0 else 34), rf"${v:.2f}$", fs=26, z=6)
        if ghost is not None:
            g = ghost[j]
            c.ax.add_patch(Rectangle((x - BW / 2 - 10, Y0), BW + 20, -g * U, fc="none", ec="#555555", lw=2.4,
                                     ls=(0, (4, 3)), zorder=5))
    c.text(PX[p] + PW / 2 + 40, CH - 60, rf"$h_{{{1 if p == 0 else 4}}}$" + W(", the state after it"), fs=30)


def draw(k):
    c = Canvas(CW, CH)
    sentence(c, 0, 0)
    xvec(c, 0)
    bars(c, 0, H1)
    if k >= 2:
        sentence(c, 1, 3)
        xvec(c, 1)
        bars(c, 1, H4, ghost=H1)
        c.text(PX[1] - 10, Y_X, r"$=$", fs=44)
        c.text(PX[1] - 10, Y0 - 60, r"$\neq$", fs=48)
        c.ax.add_patch(Rectangle((PX[1] + PW - 150, Y0 - 300), 44, 36, fc="none", ec="#555555", lw=2.4,
                                 ls=(0, (4, 3)), zorder=5))
        c.text(PX[1] + PW - 92, Y0 - 282, r"$= h_1$", fs=26, color=DARK, ha="left")
        c.ax.plot([PX[1] - 10, PX[1] - 10], [Y_X + 70, Y0 - 120], color="#e6e6e6", lw=2, zorder=0)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2)]
    draw(2).save(NAME, OUT)
    write_gif(frames, [2600, 4500], f"{NAME}.gif")
    print(NAME, "x_the", X_THE, "h1", H1, "h4", H4)
