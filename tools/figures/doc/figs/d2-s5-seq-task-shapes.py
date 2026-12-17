"""S5: what you can ask of a sequence, as input/output shapes, in the visual grammar of d2-s5-rnn-unrolled
(inputs below, recurrent units with tanh in the middle, outputs above; W_xh blue, W_hh terracotta, W_hy ochre).

  many-to-one          sequence -> one label          classify a speech by topic
  many-to-many         one output per step            tag each word
  one-to-many          one input -> a sequence        photo -> caption
  seq2seq              sequence -> new sequence       the court overturned the ban -> das Gericht hob das Verbot auf
  next-step            predict what comes next        tomorrow's load / the next word

Frames d2-s5-seq-task-shapes-1..6.png (one shape per frame, earlier ones greyed; 6 = all, with next-step alone
boxed as where Day 2 is heading), d2-s5-seq-task-shapes.gif, d2-s5-seq-task-shapes.png (= frame 6)."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, INK, tint

NAME = "d2-s5-seq-task-shapes"
CW, CH = 3080, 1040
Y_T, Y_SUB, Y_O, Y_H, Y_X, Y_E1, Y_E2 = 200, 262, 400, 580, 760, 890, 945
RX, RH, RO = 34, 40, 36
D = 135
GREY_E = "#bdbdbd"
HL_FC = tint(BLUE, 0.1)

# name, subtitle, example lines, steps: list of (has_input, has_output, input label, output label), panel width
PANELS = [
    ("many-to-one", r"sequence \to label", [r"speech \to topic"],
     [(1, 0, "x_1", ""), (1, 0, "x_2", ""), (1, 1, "x_3", r"\hat{y}")]),
    ("many-to-many", r"one\ output\ per\ step", [r"tag\ each\ word"],
     [(1, 1, "x_1", r"\hat{y}_1"), (1, 1, "x_2", r"\hat{y}_2"), (1, 1, "x_3", r"\hat{y}_3")]),
    ("one-to-many", r"one\ input \to sequence", [r"photo \to caption"],
     [(1, 1, "x", r"\hat{y}_1"), (0, 1, "", r"\hat{y}_2"), (0, 1, "", r"\hat{y}_3")]),
    ("seq2seq", r"sequence \to new\ sequence", [r"the\ court\ overturned\ the\ ban",
                                                 r"\to\ das\ Gericht\ hob\ das\ Verbot\ auf"],
     [(1, 0, "x_1", ""), (1, 0, "x_2", ""), (1, 0, "x_3", ""),
      (0, 1, "", r"\hat{y}_1"), (0, 1, "", r"\hat{y}_2"), (0, 1, "", r"\hat{y}_3"), (0, 1, "", r"\hat{y}_4")]),
    ("next-step", r"predict\ the\ next\ value", [r"load \to next\ hour", r"words \to next\ word"],
     [(1, 1, "x_1", r"\hat{x}_2"), (1, 1, "x_2", r"\hat{x}_3"), (1, 1, "x_3", r"\hat{x}_4")]),
]
PAD, GAP = 55, 36
WIDTHS = [(len(p[3]) - 1) * D + 2 * RH + 2 * PAD for p in PANELS]
X_LEFT = [(CW - sum(WIDTHS) - GAP * 4) / 2]
for w in WIDTHS[:-1]:
    X_LEFT.append(X_LEFT[-1] + w + GAP)


def panel(c, i, on=True, boxed=False):
    name, sub, ex, steps = PANELS[i]
    x0, w = X_LEFT[i], WIDTHS[i]
    xm = x0 + w / 2
    if boxed:
        c.ax.add_patch(FancyBboxPatch((x0, 140), w, 860 - 20, boxstyle="round,pad=0,rounding_size=26",
                                      fc=HL_FC, ec=BLUE, lw=4.5, zorder=0))
    ink = INK if on else "#b5b5b5"
    col = (lambda k: k) if on else (lambda k: tint(k, 0.3))                   # noqa: E731
    c.text(xm, Y_T, "$\\mathbf{" + name.replace("-", "}\\text{-}\\mathbf{") + "}$", fs=26, color=ink)
    c.text(xm, Y_SUB, rf"$\mathrm{{{sub}}}$", fs=20, color=MUTED if on else "#c8c8c8")
    for j, line in enumerate(ex):
        c.text(xm, Y_E1 + j * (Y_E2 - Y_E1), rf"$\mathit{{{line}}}$", fs=20, color=MUTED if on else "#c8c8c8")
    xs = [x0 + PAD + RH + k * D for k in range(len(steps))]
    kw = dict(lw=4.0, head=22)
    edge = EDGE_ON if on else GREY_E
    for k, (hx, hy, lx, ly) in enumerate(steps):
        x = xs[k]
        if k:
            c.arrow((xs[k - 1], Y_H), (x, Y_H), RH, RH, color=col(TERRA), **kw)
        if hx:
            c.arrow((x, Y_X), (x, Y_H), RX, RH, color=col(BLUE), **kw)
            c.node((x, Y_X), RX, label=rf"${lx}$", fs=19, lw=3.6, ec=edge, label_color=ink)
        if hy:
            c.arrow((x, Y_H), (x, Y_O), RH, RO, color=col(OCHRE), **kw)
            c.node((x, Y_O), RO, label=rf"${ly}$", fs=19, lw=3.6, ec=edge, label_color=ink)
        c.node((x, Y_H), RH, icon="sigmoid", icon_color=ACT if on else tint(ACT, 0.3), lw=3.6, ec=edge)
    if name == "seq2seq":                       # encoder / decoder halves and the context between them
        c.text((xs[0] + xs[2]) / 2, Y_O, r"$\mathrm{encoder}$", fs=20, color=MUTED if on else "#c8c8c8")
        c.text((xs[3] + xs[6]) / 2, Y_X, r"$\mathrm{decoder}$", fs=20, color=MUTED if on else "#c8c8c8")
        c.text((xs[2] + xs[3]) / 2, Y_H - 38, r"$c$", fs=22, color=ink)


EDGE_ON = INK


def draw(k):
    """k = 1..5: panels 1..k, panel k in colour, earlier ones greyed. k = 6: all in colour, 5 boxed."""
    c = Canvas(CW, CH)
    for i in range(5):
        if k == 6:
            panel(c, i, on=True, boxed=(i == 4))
        elif i < k:
            panel(c, i, on=i == k - 1)
    if k == 6:
        xa, xb = X_LEFT[4], X_LEFT[4] + WIDTHS[4]
        c.ax.plot([xa + 20, xa + 20, xb - 20, xb - 20], [112, 92, 92, 112], color=BLUE, lw=3.5)
        c.text(xb, 52, r"$\mathbf{where\ S5\ to\ S8\ are\ heading}$", fs=26, color=BLUE, ha="right")  # wider than one panel: end at its edge
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    frames = []
    for k in range(1, 7):
        c = draw(k)
        c.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(png(c))
    draw(6).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2200] * 5 + [5000], loop=0,
              optimize=True)
    print("widths", WIDTHS, "left", [round(x) for x in X_LEFT])
