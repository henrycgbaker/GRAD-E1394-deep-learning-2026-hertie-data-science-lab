"""d2-s5-sequence-rows: what makes a sequence different, one idea per figure (splits d2-s5-sequence-different).
The slide shows them click by click in one spot, so each click chain shares one canvas and one geometry: what
stays on screen sits on the same pixels in every frame, and only what changes differs.

Tabular chain (one canvas, one table geometry):
  -table   a table of observations, and the same table with its rows shuffled: the same data, nothing lost
  -table-n any number of rows: the table, each row read on its own by the same f into its own y-hat; then the same
           table with a row dropped (faded, struck through) and a new row added (outlined ochre): the other rows
           go through f unchanged and keep the same y-hat
Sequential chain, token view (one canvas; the sentence 'the court overturned the ban' on the same pixels in all three):
  -order-tokens  the sentence as tokens, not equal to the same tokens reordered: 'court' and 'ban' swap
  -length        any length: a sentence of T = 5 tokens and one of T = 50
  -far           far-apart dependencies: 'it' at position 45 refers back 40 tokens to 'ban' at position 5
Sequential chain, X view (one canvas, as wide as the token view and drawn at the same scale, so it sits under it;
X's rows for the sentence on the same pixels in all three, its right edge under the token row's right edge):
  -order     X = E[ids] for the sentence (T x d, rows labelled by token), not equal to the same rows reordered
  -length-X  the two sequences as matrices: X^(1), T_1 x d, and X^(2), T_2 x d (cut in the middle: same d, more rows)
  -far-X     the same dependency inside X: row 45 ('it') reaches back 40 rows to row 5 ('ban')
In -order-tokens and -order the not-equal sign sits at the same x, the same tight gap either side of it.
tools/figures/day2_s5_frames.py crops each chain to a shared box (the two sequential views to one shared width).
No titles or sentences inside the figures: those are slide text. Tokens grey (data), the moved rows outlined."""
import os
import sys
import importlib.util
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from s34_common import Canvas, rect, tint, OCHRE, MUTED, OUT

spec = importlib.util.spec_from_file_location("seqdiff", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                     "d2-s5-sequence-different.py"))
sd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sd)
T, B, INK = sd.T, sd.B, sd.INK
NAME = "d2-s5-sequence-rows"
D = 8
rng = np.random.default_rng(5)
EMB = {w: rng.uniform(-1, 1, 10)[:D] for w in ("the", "court", "overturned", "ban")}
RAND = np.random.default_rng(11)
SENT = ["the", "court", "overturned", "the", "ban"]
SWAP = ["the", "ban", "overturned", "the", "court"]

# ---------------------------------------------------------------- tabular chain: one canvas, one table geometry
ROWS = [["34", "52{,}000", "Mitte", "3"], ["61", "38{,}500", "Pankow", "1"], ["27", "44{,}000", "Neukölln", "2"],
        ["45", "71{,}000", "Spandau", "4"], ["52", "29{,}000", "Mitte", "2"]]
COLS = ["age", "income", "district", "household"]
PERM = [3, 0, 4, 2, 1]
NEW = ["38", "56{,}000", "Wedding", "2"]
TCW, TCH = 2440, 760                   # canvas
TW, TH = 225, 88                       # cell
TX_L, TX_R, TY = 50, 1250, 100         # the left table, the right table, the top of both header rows
ZONE = 230                             # room right of a table for its arrow -> f -> y-hat


def table(c, x0, rows):
    """rows: list of (values, state, label), state in {'', 'drop', 'new', 'plain'}; every row but 'plain' and
    'drop' goes through its own f into y-hat_label."""
    for k, col in enumerate(COLS):
        rect(c, x0 + k * TW, TY, TW, TH, fc=tint(OCHRE, 0.18), lw=2)
        c.text(x0 + k * TW + TW / 2, TY + TH / 2, T(col), fs=20)
    xe = x0 + 4 * TW
    fx = xe + 92
    for r, (vals, state, lab) in enumerate(rows):
        y = TY + (r + 1) * TH
        drop = state == "drop"
        for k in range(4):
            rect(c, x0 + k * TW, y, TW, TH, fc="#f1f1f1" if drop else "white", lw=2)
            c.text(x0 + k * TW + TW / 2, y + TH / 2, T(vals[k]), fs=21, color="#b0b0b0" if drop else INK)
        yc = y + TH / 2
        if drop:
            c.ax.plot([x0 - 10, xe + 10], [yc, yc], color="#8a8a8a", lw=2.6, zorder=6)
            continue
        if state == "new":
            c.ax.add_patch(Rectangle((x0 - 5, y - 5), 4 * TW + 10, TH + 10, fc="none", ec=OCHRE, lw=4.5, zorder=6))
        if state == "plain":
            continue
        c.ax.annotate("", xy=(fx - 32, yc), xytext=(xe + 12, yc),
                      arrowprops=dict(arrowstyle="-|>", color="#808080", lw=2.2, mutation_scale=18), zorder=4)
        rect(c, fx - 30, yc - 22, 60, 44, fc="white", lw=2.2, z=4)
        c.text(fx, yc, r"$f$", fs=22)
        c.ax.annotate("", xy=(fx + 82, yc), xytext=(fx + 32, yc),
                      arrowprops=dict(arrowstyle="-|>", color="#808080", lw=2.2, mutation_scale=18), zorder=4)
        c.text(fx + 90, yc, rf"$\hat{{y}}_{{{lab}}}$", fs=22, ha="left",
               color=OCHRE if state == "new" else INK)


def draw_table():
    c = Canvas(TCW, TCH)
    table(c, TX_L, [(ROWS[i], "plain", "") for i in range(5)])
    table(c, TX_R, [(ROWS[i], "plain", "") for i in PERM])
    c.text((TX_L + 4 * TW + TX_R) / 2, TY + 3 * TH, r"$=$", fs=50)
    return c


def draw_table_n():
    c = Canvas(TCW, TCH)
    table(c, TX_L, [(ROWS[i], "", str(i + 1)) for i in range(5)])
    table(c, TX_R, [(ROWS[0], "", "1"), (ROWS[1], "drop", ""), (ROWS[2], "", "3"), (ROWS[3], "", "4"),
                    (ROWS[4], "", "5"), (NEW, "new", "6")])
    c.text(TX_L + 2 * TW, TY - 48, r"$n$" + T(" rows"), fs=24, color=MUTED)
    c.text(TX_R + 2 * TW, TY - 48, T("drop one, add one"), fs=24, color=MUTED)
    return c


# ---------------------------------------------------------------- sequential chain: token view over X view
SCW, STH, SXH = 2600, 330, 600         # one width for both views; token-view height; X-view height
XT, Y1, Y2 = 180, 95, 205              # token row: left edge, centre of the sentence row, centre of the second row
NE_FS, NE_GAP = 44, 44                 # the not-equal sign: size, and the gap either side of it
S, Y0 = 54, 80                         # X: cell size, top of the first row


def geometry():
    """The shared x positions: the sentence row's right edge (= X^(1)'s right edge), the not-equal sign's centre,
    and the left edge of whatever stands right of it (the reordered row, the second matrix)."""
    c = Canvas(SCW, STH)
    c.fig.canvas.draw()
    xr = XT + sum(sd.width(c, T(w), sd.TOK_FS) + 36 for w in SENT) + 4 * sd.GAP
    half = sd.width(c, r"$\neq$", NE_FS) / 2
    xn = xr + NE_GAP + half
    return xr, xn, xn + half + NE_GAP


XR, XN, XM2 = geometry()
X0 = XR - D * S                        # X^(1): left edge of its cells


def neq(c, y):
    c.text(XN, y, r"$\neq$", fs=NE_FS)


def draw_order_tokens():
    c = Canvas(SCW, STH)
    c.fig.canvas.draw()
    sd.token_boxes(c, XT, Y1, SENT, bold=(1, 4))
    neq(c, Y1)
    sd.token_boxes(c, XM2, Y1, SWAP, bold=(1, 4))
    return c


def draw_length():
    c = Canvas(SCW, STH)
    c.fig.canvas.draw()
    _, xe = sd.token_boxes(c, XT, Y1, SENT)
    c.text(xe + 30, Y1, r"$T = 5$", fs=24, ha="left")
    xe = sd.blanks(c, XT, Y2, 50, 30, 6)
    c.text(xe + 30, Y2, r"$T = 50$", fs=24, ha="left")
    return c


def draw_far():
    c = Canvas(SCW, STH)
    c.fig.canvas.draw()
    xs, xe = sd.token_boxes(c, XT, Y1, SENT, bold=(4,))
    xe = sd.blanks(c, xe + sd.GAP, Y1, 39, 18, 5)
    xit, _ = sd.token_boxes(c, xe + sd.GAP, Y1, ["it"], bold=(0,))
    xb, xi = xs[4], xit[0]
    y = Y1 + sd.TOK_H / 2 + 8
    rad = 0.15
    c.ax.add_patch(FancyArrowPatch((xi, y), (xb, y), arrowstyle="-|>", mutation_scale=28, lw=3.6,
                                   color="#4a4a4a", zorder=4, connectionstyle=f"arc3,rad=-{rad}"))
    c.text((xb + xi) / 2, y + rad * (xi - xb) / 2 + 34, T("40 tokens back"), fs=24)
    for x, n in ((xb, 5), (xi, 45)):
        c.text(x, Y1 - sd.TOK_H / 2 - 24, rf"${n}$", fs=21, color=MUTED)
    return c


def rowcells(c, x0, y, vals):
    for j, v in enumerate(vals):
        g = 0.88 - 0.55 * abs(v)
        c.ax.add_patch(Rectangle((x0 + j * S, y), S, S, fc=(g, g, g), ec="#8a8a8a", lw=1.2, zorder=2))


def matrix(c, x0, words, labels="left", hot=()):
    """The sentence's rows of X from Y0 down, labelled by token (left or right), outlined; hot rows outlined bold."""
    for r, w in enumerate(words):
        y = Y0 + r * S
        rowcells(c, x0, y, EMB[w])
        if labels == "left":
            c.text(x0 - 14, y + S / 2, rf"$\mathit{{{w}}}$", fs=20, ha="right")
        else:
            c.text(x0 + D * S + 14, y + S / 2, rf"$\mathit{{{w}}}$", fs=20, ha="left")
        if r in hot:
            c.ax.add_patch(Rectangle((x0, y), D * S, S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.ax.add_patch(Rectangle((x0, Y0), D * S, len(words) * S, fc="none", ec=INK, lw=2.6, zorder=4))


def head(c, x0, s):
    c.text(x0 + D * S / 2, Y0 - 34, s, fs=24)


def foot(c, x0, y, s):
    c.text(x0 + D * S / 2, y + 30, s, fs=20, color=MUTED)


def draw_order():
    c = Canvas(SCW, SXH)
    matrix(c, X0, SENT, hot=(1, 4))
    neq(c, Y0 + 2.5 * S)
    matrix(c, XM2, SWAP, labels="right", hot=(1, 4))
    for x in (X0, XM2):
        head(c, x, r"$\mathbf{X} = E[\mathrm{ids}]$")
        foot(c, x, Y0 + 5 * S, r"$T \times d$")
    return c


def cut(c, x0, top, bot):
    """A tall matrix from Y0: top rows, a gap of one row with a vertical ellipsis, bottom rows; returns the y of
    the first bottom row and the bottom edge."""
    yb = Y0 + (top + 1) * S
    for r in range(top):
        rowcells(c, x0, Y0 + r * S, RAND.uniform(-1, 1, D))
    for r in range(bot):
        rowcells(c, x0, yb + r * S, RAND.uniform(-1, 1, D))
    c.ax.add_patch(Rectangle((x0, yb), D * S, bot * S, fc="none", ec=INK, lw=2.6, zorder=4))
    c.text(x0 + D * S / 2, Y0 + (top + 0.5) * S, r"$\vdots$", fs=26, color=MUTED)
    return yb, yb + bot * S


def draw_length_x():
    c = Canvas(SCW, SXH)
    matrix(c, X0, SENT)
    head(c, X0, r"$\mathbf{X}^{(1)}$")
    foot(c, X0, Y0 + 5 * S, r"$T_1 \times d$")
    top = 4
    _, ye = cut(c, XM2, top, 3)
    c.ax.add_patch(Rectangle((XM2, Y0), D * S, top * S, fc="none", ec=INK, lw=2.6, zorder=4))
    head(c, XM2, r"$\mathbf{X}^{(2)}$")
    foot(c, XM2, ye, r"$T_2 \times d$")
    return c


def draw_far_x():
    c = Canvas(SCW, SXH)
    matrix(c, X0, SENT, hot=(4,))
    yb = Y0 + 6 * S
    for r, w in enumerate(["the", "it"]):
        rowcells(c, X0, yb + r * S, RAND.uniform(-1, 1, D))
        c.text(X0 - 14, yb + (r + .5) * S, rf"$\mathit{{{w}}}$", fs=20, ha="right")
    c.ax.add_patch(Rectangle((X0, yb), D * S, 2 * S, fc="none", ec=INK, lw=2.6, zorder=4))
    c.ax.add_patch(Rectangle((X0, yb + S), D * S, S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.text(X0 + D * S / 2, Y0 + 5.5 * S, r"$\vdots$", fs=26, color=MUTED)
    for i, y in [(i + 1, Y0 + i * S) for i in range(5)] + [(44, yb), (45, yb + S)]:
        c.text(X0 + D * S + 14, y + S / 2, rf"${i}$", fs=18, ha="left", color=MUTED)
    xa, y_it, y_ban = XR + 80, yb + 1.5 * S, Y0 + 4.5 * S
    c.ax.add_patch(FancyArrowPatch((xa, y_it), (xa, y_ban), arrowstyle="-|>", mutation_scale=26,
                                   lw=3.4, color="#4a4a4a", zorder=4, connectionstyle="arc3,rad=0.5"))
    c.text(xa + 0.25 * (y_it - y_ban) + 24, (y_it + y_ban) / 2, T("40 rows back"), fs=24, ha="left")
    head(c, X0, r"$\mathbf{X}$")
    foot(c, X0, yb + 2 * S, r"$T \times d$")
    return c


if __name__ == "__main__":
    for tag, fn in (("table", draw_table), ("table-n", draw_table_n), ("length", draw_length), ("order", draw_order),
                    ("far", draw_far), ("order-tokens", draw_order_tokens), ("length-X", draw_length_x),
                    ("far-X", draw_far_x)):
        fn().save(f"{NAME}-{tag}", OUT)
