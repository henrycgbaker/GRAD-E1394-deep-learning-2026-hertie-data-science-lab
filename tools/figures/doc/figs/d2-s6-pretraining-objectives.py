"""d2-s6-pretraining-objectives: "the label is the data". The same sentence, two self-supervised objectives.
  top     next-token prediction (decoder): input the court overturned the ban, every position is scored on the
          token after it (targets = the input shifted left by one), each position sees only its left
  bottom  masked-token prediction (encoder): one token is hidden ([MASK]), only that position is scored, and it
          sees both sides
For position 3 the context it may use is underlined, so the difference in what is visible is explicit.
Frames -1..-2: next token | + masked token. Colours: data/ink grey, scored targets with a dark outline and a dot,
unscored positions pale; the model boxes in the block colours (attention plum, MLP sage) as a thin band."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, LIGHT, C_ATT, C_MLP, tint, W, T, rbox, arr, line, snap,
                          write_gif)

SENT = ["the", "court", "overturned", "the", "ban"]
NEXT = SENT[1:] + ["."]
MASKED = 2
CW, CH = 2500, 1300
XS = [480 + 300 * i for i in range(5)]
BW = 270


def tok(w):
    if w.startswith("["):
        return W(w.replace("[", "{[}").replace("]", "{]}"))
    return rf"$\mathit{{{w}}}$" if w != "." else r"$.$"


def panel(c, y0, kind):
    yin, ymod, ytg = y0 + 330, y0 + 200, y0 + 70
    dec = kind == "next"
    c.text(90, ytg, W("targets"), fs=22, color=MUTED, ha="left")
    c.text(90, ymod, W("model"), fs=22, color=MUTED, ha="left")
    c.text(90, yin, W("input"), fs=22, color=MUTED, ha="left")
    # model band
    x0, x1 = XS[0] - BW / 2 - 20, XS[-1] + BW / 2 + 20
    rbox(c, (x0 + x1) / 2, ymod, x1 - x0, 80, ec="#8a8a8a", fc="white", lw=3, r=14)
    c.ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
        (x0 + 8, ymod + 22), (x1 - x0) / 2 - 8, 10, fc=tint(C_ATT, .5), ec="none", zorder=5))
    c.ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
        ((x0 + x1) / 2, ymod + 22), (x1 - x0) / 2 - 8, 10, fc=tint(C_MLP, .5), ec="none", zorder=5))
    c.text((x0 + x1) / 2, ymod - 8, W("decoder, causal mask" if dec else "encoder, no mask"), fs=22, color=DARK)
    for i, x in enumerate(XS):
        w = SENT[i] if (dec or i != MASKED) else "[MASK]"
        hidden = (not dec) and i == MASKED
        rbox(c, x, yin, BW, 66, tok(w), ec=INK if hidden else "#8a8a8a", fc="#e6e6e6" if hidden else "white",
             lw=3.6 if hidden else 2.4, fs=24, r=10)
        arr(c, (x, yin - 34), (x, ymod + 42), color="#9a9a9a", lw=2.4, head=18)
        scored = dec or i == MASKED
        tgt = NEXT[i] if dec else (SENT[i] if i == MASKED else "")
        if scored:
            arr(c, (x, ymod - 42), (x, ytg + 36), color="#6a6a6a", lw=2.8, head=20)
            rbox(c, x, ytg, BW, 66, tok(tgt), ec=INK, fc="white", lw=3.6, fs=24, r=10)
        else:
            rbox(c, x, ytg, BW, 66, W("no loss"), ec="#dddddd", fc="#fafafa", lw=2, fs=20, r=10, color="#b5b5b5")
    # what position 3 may use: underline its visible inputs
    yu = yin + 52
    vis = range(0, 3) if dec else [j for j in range(5) if j != MASKED]
    for j in vis:
        c.ax.plot([XS[j] - BW / 2, XS[j] + BW / 2], [yu, yu], color=C_ATT, lw=5, solid_capstyle="butt", zorder=4)
    c.text(XS[-1] + BW / 2 + 40, yu, W("visible to position 3"), fs=20, color=C_ATT, ha="left")
    n_sc = 5 if dec else 1
    c.text(XS[-1] + BW / 2 + 40, ytg, rf"${n_sc}$" + W(f" of 5 positions scored"), fs=22, ha="left")
    if not dec:
        c.text(XS[-1] + BW / 2 + 40, ytg + 40, W("(about 15% in BERT)"), fs=19, color=MUTED, ha="left")


def draw(k):
    c = Canvas(CW, CH)
    panel(c, 170, "next")
    if k >= 1:
        c.ax.plot([80, CW - 80], [650, 650], color="#dddddd", lw=2, zorder=0)
        panel(c, 760, "mask")
    return c

def _crop(fn, y0, y1=None):
    """Same drawing, canvas cut to y0..y1 (layout units, same scale): the sentence that used to run across the top is
    gone (it is on the slide), so the empty band goes with it. Every frame gets the same cut: one canvas."""
    def wrapped(*a, **kw):
        c = fn(*a, **kw)
        bot = c.H if y1 is None else y1
        c.ax.set_ylim(bot, y0)
        c.fig.set_size_inches(c.W / 150, (bot - y0) / 150)
        return c
    return wrapped


draw = _crop(draw, 180)


if __name__ == "__main__":
    name = "d2-s6-pretraining-objectives"
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(2)]
    draw(1).save(name, OUT)
    write_gif(frames, [3500, 5000], f"{name}.gif")
    print(name, "2 frames")
