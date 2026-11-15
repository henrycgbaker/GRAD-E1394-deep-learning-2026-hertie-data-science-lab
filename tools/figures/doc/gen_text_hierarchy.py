"""
s1-text-hierarchy (house style): the text twin of s1-feature-hierarchy.
tokens -> words -> syntax -> concepts -> meaning -> head -> "positive".
Same layout, colours and fonts as gen_feature_hierarchy.py; each layer is a column of pills,
one learned feature each (text needs wider cells than the image icons).
Run:  python gen_text_hierarchy.py [outdir]
"""
import sys
from matplotlib.patches import FancyBboxPatch
from nn_style import Canvas, MUTED, BLUE, TEAL, PLUM, OCHRE

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
ACT = "#b3302f"
GRID = "#c9c9c9"
COLS = [BLUE, TEAL, PLUM, OCHRE]

c = Canvas(2200, 500)
ax = c.ax
YC = 330
XC = [120, 430, 760, 1090, 1420]
XH, XO = 1730, 2030
PW, PH, PG = 240, 50, 14             # pill width, height, gap


def m(s):
    return r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"


def pills(xc, items, col, fc="white", ec=GRID, w=PW, fs=18):
    y0 = YC - (len(items) * (PH + PG) - PG) / 2 + PH / 2
    for i, s in enumerate(items):
        y = y0 + i * (PH + PG)
        ax.add_patch(FancyBboxPatch((xc - w / 2, y - PH / 2), w, PH, boxstyle="round,pad=0,rounding_size=10",
                                    fc=fc, ec=ec, lw=2.2, zorder=2))
        c.text(xc, y, s, fs=fs, color=col)


# ---- column titles
titles = [(m("input"), m("tokens"), "#777777")] + \
         [(m(f"layer {k + 1}"), m(w), COLS[k])
          for k, w in enumerate(["words", "syntax", "concepts", "meaning"])]
for x, (t, w, col) in zip(XC, titles):
    c.text(x, 72, t, fs=22, color=MUTED)
    c.text(x, 140, w, fs=30, color=col)
c.text(XH, 72, m("head"), fs=22, color=MUTED)
c.text(XO, 72, m("prediction"), fs=22, color=MUTED)

# ---- arrows, coloured by the layer they feed
half = PW / 2 + 12
for k in range(4):
    x0 = XC[k] + (70 if k == 0 else half)
    x1 = XC[k + 1] - half
    c.arrow((x0, YC), (x1, YC), 0, 0, color=COLS[k], lw=4, head=24)
c.arrow((XC[4] + half, YC), (XH - 62, YC), 0, 0, color="#808080", lw=4, head=24)
c.arrow((XH + 62, YC), (XO - 110, YC), 0, 0, color="#808080", lw=4, head=24)

# ---- input: grey token chips (word pieces)
pills(XC[0], [m(t) for t in ("New", "York", "not", "bad")], "#777777", fc="#e6e6e6", ec="none", w=110)

# ---- layers
pills(XC[1], [m("New York"), m("not bad"), m("rate cut"), m("river bank")], BLUE)
pills(XC[2], [m("who did what"), r"$\mathrm{it} \rightarrow \mathrm{the\ Fed}$", m("negation"), m("plural")], TEAL)
pills(XC[3], [m("economy"), m("praise"), m("risk"), m("conflict")], PLUM)
pills(XC[4], [m("sentiment"), m("topic"), m("stance"), m("intent")], OCHRE)

# ---- head and prediction
c.node((XH, YC), 62, icon="sigmoid", icon_color=ACT)
c.text(XO - 95, YC, m("positive"), fs=34, ha="left")
c.save("s1-text-hierarchy", OUT)
print("wrote", OUT)
