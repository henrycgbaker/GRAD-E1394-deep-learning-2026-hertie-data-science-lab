"""S9 LLMs in use: Cohen's kappa, agreement beyond chance, on the session's own example.

The labels are those of d2-s7-llm-eval-design (imported from it): coder A and the model on 100 held-out
sentences, confusion [[6, 4], [2, 88]]; coder B against A, [[8, 2], [1, 89]].
  observed agreement  p_o = (6 + 88) / 100 = 0.94
  chance agreement    p_e = 0.10 x 0.08 + 0.90 x 0.92 = 0.836  (each coder's own label shares, multiplied)
  kappa = (p_o - p_e) / (1 - p_e) = 0.104 / 0.164 = 0.63;  coder B vs A: p_o 0.97, p_e 0.828, kappa 0.83.
Every number is computed here and checked against sklearn's cohen_kappa_score.

Main figure: one horizontal 0-1 bar per pair. Agreement is SAGE (the diagonal of the confusion matrix):
the part chance alone would give is hatched, the part beyond chance solid; brackets for p_o - p_e and 1 - p_e.
Frames: 1 observed agreement  2 chance agreement inside it  3 the two brackets and kappa as their ratio
4 the same arithmetic for two human coders.
Alternate (-alt): where p_e comes from, as areas. Two unit squares, columns = the model's label shares,
rows = coder A's. Left: if the two labelled independently at their own rates, the agreeing cells have areas
0.10 x 0.08 and 0.90 x 0.92, total 0.836. Right: what they actually did (the confusion matrix as areas),
agreeing cells 0.06 + 0.88 = 0.94. Frames: 1 chance square  2 observed square  3 the kappa bar beneath.
Outputs: d2-s9-kappa-1..4.png, .gif, .png/.svg; d2-s9-kappa-alt-1..3.png, .gif, .png/.svg."""
import importlib.util
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from d2_s7_llm_common import Canvas, INK, MUTED, SAGE, GHOST, BF, txt, progress, render, tint

_spec = importlib.util.spec_from_file_location("evd", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                   "d2-s7-llm-eval-design.py"))
evd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evd)                     # its drawing code only runs under __main__
A, M, Bc, ENV, OTH = evd.A, evd.M, evd.Bc, evd.ENV, evd.OTH

NAME = "d2-s9-kappa"


def parts(a, b):
    """p_o, p_e and kappa for two label vectors; label shares of each."""
    cm = confusion_matrix(a, b, labels=[ENV, OTH]) / len(a)
    sa, sb = cm.sum(1), cm.sum(0)                  # shares: rows = a, columns = b
    po, pe = np.trace(cm), float(sa @ sb)
    k = (po - pe) / (1 - pe)
    assert abs(k - cohen_kappa_score(a, b)) < 1e-12
    return dict(cm=cm, sa=sa, sb=sb, po=po, pe=pe, k=k)


PM = parts(A, M)                                   # model vs coder A
PB = parts(A, Bc)                                  # coder B vs coder A
assert round(PM["pe"], 3) == 0.836 and round(PM["k"], 2) == 0.63 and round(PB["k"], 2) == 0.83

AGREE, AGREE_LT = SAGE, tint(SAGE, 0.32)
HATCH_EC = "#7d8f6a"


def bar(c, x0, x1, y, h, P, chance=True, solid_label=None):
    """One 0-1 agreement bar: chance part hatched, beyond-chance solid, disagreement white."""
    X = lambda v: x0 + (x1 - x0) * v               # noqa: E731
    c.ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc="white", ec="#9a9a9a", lw=2.4, zorder=2))
    c.ax.add_patch(Rectangle((x0, y), X(P["po"]) - x0, h, fc=AGREE, ec="none", zorder=3))
    if chance:
        c.ax.add_patch(Rectangle((x0, y), X(P["pe"]) - x0, h, fc=AGREE_LT, ec=HATCH_EC, lw=0, hatch="///",
                                 zorder=4))
        c.ax.plot([X(P["pe"])] * 2, [y, y + h], color=INK, lw=2.4, zorder=5)
    return X


def bracket(c, xa, xb, y, label, fs=26, up=True):
    d = 16 if up else -16
    c.ax.plot([xa, xa, xb, xb], [y + d, y, y, y + d], color=INK, lw=2.8, zorder=6, solid_joinstyle="miter")
    txt(c, xa - 22, y, label, fs=fs, ha="right")


# ---------------------------------------------------------------- main figure
CW, CH = 2600, 1260
XA, XB = 560, 2190
Y1, Y2, BH = 330, 500, 100
YAX = 650


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 50, 70, r"Cohen's $\kappa$: agreement beyond chance", fs=34, ha="left")
    txt(c, 50, 128, "model vs coder A on the 100 held-out sentences", fs=26, ha="left", color=MUTED)
    txt(c, XA - 30, Y1 + BH / 2, "model vs coder A", fs=27, ha="right")
    X = bar(c, XA, XB, Y1, BH, PM, chance=f >= 2)
    txt(c, XB + 28, Y1 + BH / 2 - 24, rf"$p_o = {PM['po']:.2f}$", fs=27, ha="left")
    if f >= 3:
        txt(c, XB + 28, Y1 + BH / 2 + 28, rf"$\kappa = {PM['k']:.2f}$", fs=27, ha="left", fam=BF)
    if f >= 2:
        txt(c, (XA + X(PM["pe"])) / 2, Y1 + BH / 2, rf"chance alone  $p_e = {PM['pe']:.3f}$", fs=26,
            bbox=dict(fc="white", ec="none", pad=4), z=8)
    # axis
    c.ax.plot([XA, XB], [YAX, YAX], color="#555555", lw=2.4, zorder=3)
    for v in np.linspace(0, 1, 6):
        c.ax.plot([X(v)] * 2, [YAX, YAX + 14], color="#555555", lw=2.2, zorder=3)
        txt(c, X(v), YAX + 44, f"{v:.1f}", fs=22, color=MUTED)
    # the text lines under the axis
    txt(c, XA, 790, "observed agreement", fs=26, ha="left", color=INK)
    txt(c, XA + 540, 790, r"$p_o = (6 + 88)\,/\,100 = 0.94$", fs=27, ha="left")
    if f >= 2:
        txt(c, XA, 870, "chance agreement", fs=26, ha="left")
        txt(c, XA + 540, 870, r"$p_e = 0.10 \times 0.08 + 0.90 \times 0.92 = 0.836$", fs=27, ha="left")
        txt(c, XA + 540, 925, "both say env. + both say other, each at their own rate, blind to the other",
            fs=21, ha="left", color=MUTED)
    if f >= 3:
        bracket(c, X(PM["pe"]), X(PM["po"]), Y1 - 40, r"achieved above chance  $p_o - p_e = 0.104$")
        bracket(c, X(PM["pe"]), X(1.0), Y1 - 120, r"possible above chance  $1 - p_e = 0.164$")
        txt(c, XA, 1035, r"$\kappa = \dfrac{p_o - p_e}{1 - p_e} = \dfrac{0.104}{0.164} = 0.63$", fs=32, ha="left")
    if f >= 4:
        txt(c, XA - 30, Y2 + BH / 2, "coder B vs coder A", fs=27, ha="right")
        bar(c, XA, XB, Y2, BH, PB)
        txt(c, (XA + X(PB["pe"])) / 2, Y2 + BH / 2, rf"$p_e = {PB['pe']:.3f}$", fs=26,
            bbox=dict(fc="white", ec="none", pad=4), z=8)
        txt(c, XB + 28, Y2 + BH / 2 - 24, rf"$p_o = {PB['po']:.2f}$", fs=27, ha="left")
        txt(c, XB + 28, Y2 + BH / 2 + 28, rf"$\kappa = {PB['k']:.2f}$", fs=27, ha="left", fam=BF)
        txt(c, XA + 1100, 1035, "94% agreement is only " + r"$\kappa = 0.63$", fs=27, ha="left", color=INK)
    progress(c, f - 1, ["observed", "chance", r"kappa", "two humans"], CW, CH, w=440, fs=20)
    return c


# ---------------------------------------------------------------- alternate: chance as areas
CW2, CH2 = 2600, 1560
SQ = 640
SX = [430, 1640]                                   # left edges of the two squares
SY = 310


def square(c, x0, P, observed):
    """Columns: the model's shares (env., other); rows: coder A's. Areas = proportions of the 100 items."""
    sb, sa = P["sb"], P["sa"]
    cw = [SQ * sb[0], SQ * sb[1]]
    xs = [x0, x0 + cw[0]]
    for j in range(2):
        if observed:                                # coder A's split within the model's column j
            col = P["cm"][:, j] / P["cm"][:, j].sum()
        else:
            col = sa
        rh = [SQ * col[0], SQ * col[1]]
        ys = [SY, SY + rh[0]]
        for i in range(2):
            diag = i == j
            area = (P["cm"][i, j] if observed else sa[i] * sb[j])
            if diag:
                kw = dict(fc=AGREE, ec="white", lw=3) if observed else dict(fc=AGREE_LT, ec=HATCH_EC, lw=0,
                                                                            hatch="///")
            else:
                kw = dict(fc="#f1f1f1", ec="white", lw=3)
            c.ax.add_patch(Rectangle((xs[j], ys[i]), cw[j], rh[i], zorder=3, **kw))
            if not diag or i == 1:
                pass
        # outline of each column
    c.ax.add_patch(Rectangle((x0, SY), SQ, SQ, fc="none", ec="#8a8a8a", lw=2.4, zorder=5))
    # labels: model shares along the top, coder A's along the left
    txt(c, xs[0] + cw[0], SY - 36, f"env.  {sb[0]:.2f}", fs=22, ha="right", color=MUTED)
    txt(c, xs[1] + cw[1] / 2, SY - 36, f"other  {sb[1]:.2f}", fs=22, color=MUTED)
    txt(c, x0 + SQ / 2, SY - 95, "model", fs=26)
    a0 = SQ * (P["cm"][0, 0] / P["cm"][:, 0].sum() if observed else sa[0])
    if not observed:
        txt(c, x0 - 20, SY + a0 / 2, f"env.  {sa[0]:.2f}", fs=22, ha="right", color=MUTED)
        txt(c, x0 - 20, SY + a0 + (SQ - a0) / 2, f"other  {sa[1]:.2f}", fs=22, ha="right", color=MUTED)
        txt(c, x0 - 280, SY + SQ / 2, "coder A", fs=26, rotation=90)
    # area values of the agreeing cells
    big = P["cm"][1, 1] if observed else sa[1] * sb[1]
    small = P["cm"][0, 0] if observed else sa[0] * sb[0]
    yb = SY + SQ * (P["cm"][0, 1] / P["cm"][:, 1].sum() if observed else sa[0])
    txt(c, xs[1] + cw[1] / 2, yb + (SY + SQ - yb) / 2, f"{big:.3f}" if not observed else f"{big:.2f}", fs=34,
        color=INK, bbox=dict(fc="white", ec="none", pad=3), z=8)
    # the small env.-env. cell: label to the right of the square's top-left, with a leader
    sx, sy = xs[0] + cw[0] / 2, SY + a0 / 2
    lx = xs[1] + 40
    c.ax.plot([sx, lx - 8], [sy, SY + 60], color=INK, lw=1.8, zorder=7)
    txt(c, lx, SY + 60, f"{small:.3f}" if not observed else f"{small:.2f}", fs=30, ha="left",
        bbox=dict(fc="white", ec="none", pad=3), z=8)
    tot = P["pe"] if not observed else P["po"]
    lab = rf"$p_e = {sa[0] * sb[0]:.3f} + {sa[1] * sb[1]:.3f} = {tot:.3f}$" if not observed else \
        rf"$p_o = {P['cm'][0, 0]:.2f} + {P['cm'][1, 1]:.2f} = {tot:.2f}$"
    txt(c, x0 + SQ / 2, SY + SQ + 60, lab, fs=29)


def bar_alt(c, y):
    XL, XR = 560, 1980
    txt(c, XL - 30, y + 45, "model vs coder A", fs=26, ha="right")
    X = bar(c, XL, XR, y, 90, PM)
    bracket(c, X(PM["pe"]), X(PM["po"]), y - 30, r"$p_o - p_e = 0.104$")
    bracket(c, X(PM["pe"]), X(1.0), y - 95, r"$1 - p_e = 0.164$")
    txt(c, XR + 28, y + 45, rf"$\kappa = \dfrac{{0.104}}{{0.164}} = {PM['k']:.2f}$", fs=28, ha="left")


def draw_alt(f):
    c = Canvas(CW2, CH2)
    c.fig.canvas.draw()
    txt(c, 50, 70, "where chance agreement comes from", fs=34, ha="left")
    square(c, SX[0], PM, observed=False)
    txt(c, SX[0] + SQ / 2, SY + SQ + 120, "if each labelled at its own rate, blind to the other", fs=24,
        color=MUTED)
    if f >= 2:
        square(c, SX[1], PM, observed=True)
        txt(c, SX[1] + SQ / 2, SY + SQ + 120, "what they actually did", fs=24, color=MUTED)
    if f >= 3:
        bar_alt(c, 1240)
    progress(c, f - 1, ["chance", "observed", "kappa"], CW2, CH2, w=440, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4], 2600, hold=5000)
    render(NAME + "-alt", draw_alt, [1, 2, 3], 2800, hold=5000)
    for n, P in (("model", PM), ("coder B", PB)):
        print(n, "p_o", round(P["po"], 3), "p_e", round(P["pe"], 3), "kappa", round(P["k"], 3),
              "shares A", P["sa"], "other", P["sb"])
