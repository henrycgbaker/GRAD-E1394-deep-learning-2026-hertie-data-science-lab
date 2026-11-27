"""d2-s5-bag-of-words: a fixed-length trick and what it throws away (S5, "The limits of fixed-length tricks").

Vocabulary (the, court, overturned, ban). Counts are computed here.
  -1  "the court overturned the ban" -> word counts (2, 1, 1, 1), drawn as a bar chart
  -2  "the ban overturned the court" -> the same counts: the two sentences differ, the vectors do not
  -3  bigrams instead: each sentence as a V x V table of adjacent pairs (first word = row, second = column);
      the tables differ in one pair each (court->overturned vs ban->overturned), but there are V^2 cells:
      16 here, 4 x 10^8 for V = 20,000; a centred '≠' between the two grids (and one between the sentences, as in frame 2); a green tick after 'tell them
      apart' (it works) and a red cross by the size (V^2 cells: it does not scale)
  (frame 2's '=' sits centred between the two histograms)
d2-s5-bag-of-words.gif plays them; d2-s5-bag-of-words.png = frame 2 (the main point: order is lost).
Colours: no weights here, so ink and grey; the words that swap places have a dark outline."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from collections import Counter
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, SAGE, W, rbox, arr, snap, write_gif
RED = "#b3302f"

NAME = "d2-s5-bag-of-words"
VOC = ["the", "court", "overturned", "ban"]
A = "the court overturned the ban".split()
B = "the ban overturned the court".split()
CNT = {k: [Counter(s)[w] for w in VOC] for k, s in (("A", A), ("B", B))}
BIG = {k: Counter(zip(s, s[1:])) for k, s in (("A", A), ("B", B))}
assert CNT["A"] == CNT["B"] == [2, 1, 1, 1]
DIFF = {k: set(BIG[k]) - set(BIG["B" if k == "A" else "A"]) for k in BIG}

CH = 910
YR = {"A": 262, "B": 690}                  # row centres
FS = 31
X_S = 40                                   # sentences start
DH, BWID, U = 220, 130, 100                # histogram: bar spacing, bar width, units per count
GW, GH = 150, 68                           # bigram grid: cell width, cell height


def measure(words):
    c = Canvas(2000, CH)
    r = c.fig.canvas.get_renderer()
    out = [c.ax.text(0, 0, W(w), fontsize=FS).get_window_extent(r).width for w in words]
    plt.close(c.fig)
    return out


WID = dict(zip(VOC, measure(VOC)))
SE = X_S + sum(WID[w] + 40 for w in A) + 14 * (len(A) - 1)      # sentence right edge
XA0, XA1 = SE + 24, SE + 124               # arrow
XH = XA1 + 150                             # first bar centre
XV = XH + 3 * DH + 150                     # the count vector, as text
XG = XA1 + 300                             # bigram grid, left edge
CW = max(XV + 360, XG + 4 * GW + 680)          # (room for the red cross)


def sentence(c, words, y, swap_hl):
    x = X_S
    for w in words:
        bw = WID[w] + 40
        hl = swap_hl and w in ("court", "ban")
        rbox(c, x + bw / 2, y, bw, 78, W(w), ec=INK if hl else "#8a8a8a", lw=4.2 if hl else 2.4, fs=FS, r=12)
        x += bw + 14
    return x - 14


def histogram(c, counts, y):
    base = y + 120
    c.ax.plot([XH - BWID, XH + 3 * DH + BWID], [base, base], color="#8a8a8a", lw=2.4, zorder=2)
    for j, (w, v) in enumerate(zip(VOC, counts)):
        x = XH + j * DH
        c.ax.add_patch(Rectangle((x - BWID / 2, base - v * U), BWID, v * U, fc="#bdbdbd", ec="#7a7a7a", lw=2,
                                 zorder=3))
        c.text(x, base - v * U - 30, rf"${v}$", fs=30)
        c.text(x, base + 34, W(w, it=True), fs=27, color=DARK)
    c.text(XV, y + 20, rf"$({', '.join(map(str, counts))})$", fs=36, ha="left")


def grid(c, key, y, col_labels):
    y0 = y - 2 * GH + 52
    for i, a in enumerate(VOC):
        c.text(XG - 16, y0 + (i + .5) * GH, W(a, it=True), fs=25, color=DARK, ha="right")
        for j, b in enumerate(VOC):
            v = BIG[key][(a, b)]
            hl = (a, b) in DIFF[key]
            c.ax.add_patch(Rectangle((XG + j * GW, y0 + i * GH), GW, GH, fc="#bdbdbd" if v else "#f6f6f6",
                                     ec="#9a9a9a", lw=1.6, zorder=2))
            if v:
                c.text(XG + (j + .5) * GW, y0 + (i + .5) * GH, rf"${v}$", fs=27)
            if hl:
                c.ax.add_patch(Rectangle((XG + j * GW, y0 + i * GH), GW, GH, fc="none", ec=INK, lw=4.5, zorder=5))
    if col_labels:
        for j, b in enumerate(VOC):
            c.ax.text(XG + (j + .5) * GW - 10, y0 - 12, W(b, it=True), fontsize=25, color=DARK, rotation=28,
                      ha="left", va="bottom", rotation_mode="anchor", zorder=7)
    return y0


def draw(k):
    c = Canvas(CW, CH)
    rows = [("A", A)] + ([("B", B)] if k >= 2 else [])
    for key, words in rows:
        y = YR[key]
        sentence(c, words, y, swap_hl=k >= 2)
        arr(c, (XA0, y), (XA1, y), color="#8a8a8a", lw=3.4, head=26)
        if k <= 2:
            histogram(c, CNT[key], y - 40)
        else:
            grid(c, key, y, col_labels=key == "A")
    if k == 2:
        ym = (YR["A"] + YR["B"]) / 2
        c.text((X_S + SE) / 2, ym, r"$\neq$", fs=56)
        # '=' centred between the two histograms: under the middle of the bars
        yq = ym                                            # on one line with the left-hand '≠' (in the gap)
        c.text(XH + 1.5 * DH, yq, r"$=$", fs=56)
        c.text(XV, yq, W("order lost"), fs=30, color=INK, ha="left")
    if k == 3:
        xr = XG + 4 * GW + 40
        ym = (YR["A"] + YR["B"]) / 2
        yga = YR["A"] - 2 * GH + 52 + 4 * GH                  # bottom of the top grid
        ygb = YR["B"] - 2 * GH + 52                           # top of the bottom grid
        c.text(XG + 2 * GW, (yga + ygb) / 2, r"$\neq$", fs=56)  # centred between the two grids
        c.text((X_S + SE) / 2, (yga + ygb) / 2, r"$\neq$", fs=56)  # and between the sentences, as in frame 2
        c.text(xr, YR["A"] - 2, W("adjacent pairs"), fs=28, color=INK, ha="left")
        c.text(xr, YR["A"] + 58, W("tell them apart"), fs=28, color=INK, ha="left")
        c.text(xr, YR["B"] - 2, r"$V^2 = 16\ \mathrm{cells}$", fs=28, color=INK, ha="left")
        c.text(xr, YR["B"] + 58, r"$V = 20{,}000\!:\ 4 \times 10^8$", fs=28, color=INK, ha="left")
        # the verdicts: a green tick after 'tell them apart' (it works), a red cross by the size (it is huge)
        c.fig.canvas.draw()
        r = c.fig.canvas.get_renderer()
        inv = c.ax.transData.inverted()

        def right(s, fs):
            t = c.ax.text(xr, 0, s, fontsize=fs)
            bb = t.get_window_extent(r)
            t.remove()
            return xr + abs(inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0])
        c.text(right(W("tell them apart"), 28) + 22, YR["A"] + 58, r"$\checkmark$", fs=36, color=SAGE, ha="left")
        xx = max(right(r"$V^2 = 16\ \mathrm{cells}$", 28), right(r"$V = 20{,}000\!:\ 4 \times 10^8$", 28)) + 26
        c.text(xx, YR["B"] + 28, r"$\times$", fs=44, color=RED, ha="left")
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3)]
    draw(2).save(NAME, OUT)
    write_gif(frames, [2400, 3600, 4500], f"{NAME}.gif")
    print(NAME, CNT, {k: sorted(v) for k, v in DIFF.items()})
