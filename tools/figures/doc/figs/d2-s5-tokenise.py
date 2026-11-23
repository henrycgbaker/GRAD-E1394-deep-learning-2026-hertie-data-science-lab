"""d2-s5-tokenise: how a computer sees text, the S5 version (whole words, no special tokens, no subwords).

"the court overturned the ban" -> 5 whole-word tokens -> ids 0 1 2 0 3, the row numbers of the toy vocabulary of
d2_s6_common.py (the, court, overturned, ban, minister, resigned, river, bank), so the ids are the ones the embedding
figures (d2-s6-embedding-lookup-table, d2-s5-embedding-lookup) look up.
  -1  the sentence as a reader sees it (who: court, what: ban)
  -2  split into tokens (one per word)
  -3  each token replaced by its row number in the vocabulary (shown on the right); T = 5
d2-s5-tokenise.gif plays them; d2-s5-tokenise.png = frame 3.
Colours: the tokeniser runs before the model and has no weights, so everything is ink and grey."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, W, rbox, arr, snap, write_gif, VOCAB, SENT, IDS

NAME = "d2-s5-tokenise"
CW, CH = 2250, 660
FS = 37                                  # words and tokens
Y_TXT, Y_TOK, Y_ID = 120, 340, 545
X_LAB = 40
GAP = 34                                 # between token boxes
PAD = 44                                 # box width beyond the word
XV = 1725                                # vocabulary panel, left edge


def widths():
    """Measured ink widths of the words at FS (canvas units = pixels at the canvas dpi)."""
    c = Canvas(CW, CH)
    r = c.fig.canvas.get_renderer()
    out = []
    for w in SENT:
        t = c.ax.text(0, 0, W(w), fontsize=FS)
        out.append(t.get_window_extent(r).width)
    __import__("matplotlib.pyplot").pyplot.close(c.fig)
    return out


WW = widths()
BW = [w + PAD for w in WW]
X0 = 250
XC = []
x = X0
for b in BW:
    XC.append(x + b / 2)
    x += b + GAP
X1 = x - GAP


def draw(k):
    c = Canvas(CW, CH)
    labs = [("text", Y_TXT), ("tokens", Y_TOK), ("ids", Y_ID)]
    for i, (lab, y) in enumerate(labs):
        c.text(X_LAB, y, W(lab), fs=28, color=MUTED if i < k else "#d0d0d0", ha="left")
    # ---- the sentence: what a reader sees
    rbox(c, (X0 + X1) / 2, Y_TXT, X1 - X0 + 40, 100, None, ec="#7a7a7a", lw=3, r=16)
    for w, xc in zip(SENT, XC):
        c.text(xc, Y_TXT, W(w), fs=FS)
    if k == 1:
        for i, tag in ((1, "who"), (4, "what")):
            c.text(XC[i], Y_TXT + 92, W(tag, it=True), fs=28, color=MUTED)
            c.ax.plot([XC[i] - WW[i] / 2, XC[i] + WW[i] / 2], [Y_TXT + 58, Y_TXT + 58], color=MUTED, lw=2.4,
                      zorder=4)
    # ---- tokens
    if k >= 2:
        for i, (w, xc) in enumerate(zip(SENT, XC)):
            arr(c, (xc, Y_TXT + 54), (xc, Y_TOK - 44), color="#8a8a8a", lw=3, head=22)
            rbox(c, xc, Y_TOK, BW[i], 80, W(w), ec=INK if k == 2 else "#7a7a7a", lw=3.6 if k == 2 else 2.6, fs=FS,
                 r=12)
    # ---- ids and the vocabulary they index
    if k >= 3:
        for i, xc in enumerate(XC):
            arr(c, (xc, Y_TOK + 42), (xc, Y_ID - 44), color="#8a8a8a", lw=3, head=22)
            rbox(c, xc, Y_ID, BW[i], 80, rf"${IDS[i]}$", ec=INK, fc="#ececec", lw=3.6, fs=FS + 2, r=12)
        c.text(X1 + 30, Y_ID, r"$T = 5$", fs=30, color=MUTED, ha="left")
        # vocabulary: id -> token, the four used rows dark
        yv0, dy = 60, 70
        c.text(XV + 245, yv0, W("vocabulary"), fs=28, color=DARK)
        rows = [(str(j), VOCAB[j]) for j in range(5)] + [(None, None)] + [(r"V{-}1", r"\ldots")]
        for r_, (j, w) in enumerate(rows):
            y = yv0 + 78 + r_ * dy
            if j is None:
                c.text(XV + 130, y - 8, r"$\vdots$", fs=26, color=MUTED)
                continue
            on = w in SENT
            col = INK if on else "#a8a8a8"
            c.text(XV + 130, y, rf"${j}$", fs=28, color=col, ha="right")
            c.text(XV + 170, y, W(w) if w != r"\ldots" else r"$\ldots$", fs=28, color=col, ha="left")
        rbox(c, XV + 245, yv0 + 78 + 3 * dy, 490, 7.4 * dy, None, ec="#b0b0b0", lw=2.4, r=14, z=1)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3)]
    draw(3).save(NAME, OUT)
    write_gif(frames, [2200, 2200, 4500], f"{NAME}.gif")
    print(NAME, "ids", IDS)
