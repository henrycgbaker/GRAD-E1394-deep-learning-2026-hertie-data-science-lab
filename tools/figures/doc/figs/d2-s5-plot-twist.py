"""d2-s5-plot-twist: the 'Plot twist' slide of S5 Part B -- what changes when a classifier is turned on the data itself.
Three click-through frames on one canvas (each replaces the last):
  -1  before: a table; the features X (grey headers) and a separate target column y (ochre), chosen and often
      annotated; X -> f -> y-hat
  -2  a language model: one text, 'the court overturned the ban <eos>', read as a staircase of examples; in row t the
      tokens x_1 .. x_t are the input (grey) and x_{t+1} is the label (ochre); right of each row its p(x_t | x_<t),
      under a header p(label | input) (no colour key)
  -3  the same, with one token ('overturned') followed down its column: the label in one row, part of the input in
      every row after it -- every token is both
d2-s5-plot-twist.gif plays 1-3; d2-s5-plot-twist.png = frame 3. Colours: data grey, label ochre (the selection)."""
import io
import os
import sys
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
from s34_common import Canvas, rect, tint, OCHRE, MUTED, OUT

spec = importlib.util.spec_from_file_location("sd", os.path.join(HERE, "d2-s5-sequence-different.py"))
sd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sd)
T, B, INK, width = sd.T, sd.B, sd.INK, sd.width
TOKF, TOKE = sd.TOKF, sd.TOKE

NAME = "d2-s5-plot-twist"
CW, CH = 1880, 640

# ---- frame 1: the table
COLS = ["age", "income", "district", "votes"]
ROWS = [["34", "52{,}000", "Mitte", "yes"], ["61", "38{,}500", "Pankow", "no"],
        ["27", "44{,}000", "Neukölln", "yes"], ["45", "71{,}000", "Spandau", "no"]]
TW, TH, X0, Y0 = 220, 72, 260, 150


def draw_table(c):
    for k, col in enumerate(COLS):
        tgt = k == 3
        x = X0 + k * TW
        rect(c, x, Y0, TW, TH, fc=tint(OCHRE, 0.25) if tgt else "#ececec", lw=2)
        c.text(x + TW / 2, Y0 + TH / 2, T(col), fs=22)
        for r, row in enumerate(ROWS):
            rect(c, x, Y0 + (r + 1) * TH, TW, TH, fc="white", lw=2)
            c.text(x + TW / 2, Y0 + (r + 1.5) * TH, T(row[k]), fs=22)
    xt, yb = X0 + 3 * TW, Y0 + 5 * TH
    c.ax.add_patch(Rectangle((xt - 6, Y0 - 6), TW + 12, 5 * TH + 12, fc="none", ec=OCHRE, lw=5, zorder=6))
    c.text(X0 + 1.5 * TW, Y0 - 48, r"$\mathbf{X}$" + T(": features"), fs=26)
    c.text(xt + TW / 2, Y0 - 48, r"$y$" + T(": target"), fs=26, color=OCHRE)
    c.text(xt + TW / 2, yb + 44, T("a separate column, chosen"), fs=19, color=MUTED)
    c.text(xt + TW / 2, yb + 80, T("(often annotated)"), fs=19, color=MUTED)
    # X -> f -> y-hat
    ym = Y0 + 3 * TH
    xa = xt + TW + 60
    c.ax.add_patch(FancyArrowPatch((xa, ym), (xa + 170, ym), arrowstyle="-|>", mutation_scale=26, lw=3,
                                   color="#808080", zorder=4))
    rect(c, xa + 180, ym - 40, 100, 80, fc="white", lw=2.6, z=4)
    c.text(xa + 230, ym, r"$f$", fs=30)
    c.ax.add_patch(FancyArrowPatch((xa + 290, ym), (xa + 440, ym), arrowstyle="-|>", mutation_scale=26, lw=3,
                                   color="#808080", zorder=4))
    c.text(xa + 470, ym, r"$\hat{y}$", fs=32, ha="left", color=OCHRE)
    c.text(xa + 230, ym + 80, r"$p_\theta(y \mid \mathbf{x})$", fs=24, color=MUTED)


# ---- frames 2, 3: one text as a staircase of examples
WORDS = ["the", "court", "overturned", "the", "ban", r"\langle \mathrm{eos}\rangle"]
XL, YR0, DY, BH, GAP = 400, 150, 88, 58, 14


def label(w):
    return rf"${w}$" if w.startswith("\\") else T(w)


def draw_stairs(c, follow=None):
    c.fig.canvas.draw()
    ws = [width(c, label(w), 22) + 44 for w in WORDS]
    xs = [XL]
    for w in ws[:-1]:
        xs.append(xs[-1] + w + GAP)
    xend = xs[-1] + ws[-1]
    for i in range(6):                                          # positions on top
        c.text(xs[i] + ws[i] / 2, YR0 - 62, rf"$x_{{{i + 1}}}$", fs=22, color=MUTED)
    if follow is not None:                                      # the followed token's column, from its label row down
        y0 = YR0 + (follow - 1) * DY - BH / 2 - 12
        c.ax.add_patch(Rectangle((xs[follow] - 12, y0), ws[follow] + 24, YR0 + 4 * DY + BH / 2 + 12 - y0,
                                 fc="#e8e8e8", ec="none", zorder=1))
    for r in range(5):                                          # row r: input x_1..x_{r+1}, label x_{r+2}
        y = YR0 + r * DY
        c.text(XL - 30, y, T(f"example {r + 1}"), fs=20, ha="right", color=MUTED)
        for i in range(r + 2):
            lab = i == r + 1
            hot = follow is not None and i == follow
            c.ax.add_patch(FancyBboxPatch((xs[i], y - BH / 2), ws[i], BH, boxstyle="round,pad=0,rounding_size=8",
                                          fc=tint(OCHRE, 0.28) if lab else TOKF,
                                          ec=INK if hot else (OCHRE if lab else TOKE),
                                          lw=3.8 if (hot or lab) else 2.2, zorder=3))
            c.text(xs[i] + ws[i] / 2, y, label(WORDS[i]), fs=22, color=INK)
        c.text(xend + 70, y, rf"$p_\theta(x_{{{r + 2}}} \mid x_{{<{r + 2}}})$", fs=23, ha="left", color=MUTED)
    c.text(xend + 70, YR0 - 62, r"$p_\theta(\mathrm{label} \mid \mathrm{input})$", fs=23, ha="left", color=MUTED)


def draw(k):
    c = Canvas(CW, CH)
    if k == 1:
        draw_table(c)
    else:
        draw_stairs(c, follow=2 if k == 3 else None)
    return c


def small(c, dpi=90):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    fr = []
    for k in (1, 2, 3):
        draw(k).save(f"{NAME}-{k}", OUT)
        fr.append(small(draw(k)))
    draw(3).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in fr]
    q[0].save(os.path.join(OUT, f"{NAME}.gif"), save_all=True, append_images=q[1:], duration=[3000, 3000, 4500],
              loop=0, optimize=True)
