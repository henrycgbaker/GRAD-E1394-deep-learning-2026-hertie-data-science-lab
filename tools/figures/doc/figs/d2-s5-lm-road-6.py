"""d2-s5-lm-road-6: the six-step version of d2-s5-lm-road (which is kept, unchanged, for comparison): the LLM and
the chat model split, and the agent step reworded. "From next token to generative AI" (S5 part B): one idea, extended
one step at a time. A staircase of six boxes rising left to right; each has a bold name, a muted line with the ONE
thing added at that step, and a small italic example:
  1 next-token classifier · predict one token
  2 text generator · + a loop
  3 sequence to sequence · + an input to condition on
  4 LLM · + scale
  5 chat model · + post-training: follows instructions
  6 agent · + tools, in a loop
('the task written as text' is dropped: prompting already works on a base LLM, and is its own point on the slide.)
Muted session tags in a header band (S5 over steps 1-3, S8 over 4-5, S9 over 6), each segment revealed with its step.
(The ochre "underneath every step: predict the next token" bar was removed; the slide text carries it.)
(ochre: the next-token head).
  -1..-6  steps 1..k
  -7      + a side branch down from step 1: reuse what it learned (classify, tag, embed, fine-tune), no generation
          needed
d2-s5-lm-road-6.gif plays them; d2-s5-lm-road-6.png = frame 7. No title or notes inside the figure."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, OCHRE, W, rbox, arr, snap, write_gif

NAME = "d2-s5-lm-road-6"


def I(s):
    """A small italic example: plain words in mathit, with colon, arrow and ellipsis handled."""
    s = (s.replace(" ", r"\ ").replace(",", "{,}").replace(":", r"}\text{:}\mathit{")
         .replace(r"\ →\ ", "→").replace(r"→\ ", "→").replace("→", r"}\;\rightarrow\;\mathit{"))
    s = rf"$\mathit{{{s}}}$"
    return s.replace(r"$\mathit{}\;", "$", 1)        # an arrow that starts a line sits flush left


def M(s):
    """A muted upright line (the 'one thing added')."""
    return W(s)


STEPS = [
    ("next-token classifier", ["predict one token"], ["the court overturned the", "→ ban"]),
    ("text generator", ["+ a loop"], ["the court overturned", "the ban on …"]),
    ("sequence to sequence", ["+ an input to", "condition on"],
     ["the court overturned", "the ban → das Gericht", "hob das Verbot auf"]),
    ("LLM", ["+ scale"], ["The capital of France", "is → Paris"]),
    ("chat model", ["+ post-training:", "follows instructions"], ["Summarise this ruling:", "… → The court …"]),
    ("agent", ["+ tools, in a loop"], ["search, run code,", "check, repeat"]),
]
N = len(STEPS)
SESS = [("S5", 0, 2), ("S8", 3, 4), ("S9", 5, 5)]       # tag, first step, last step
FS_N, FS_A, FS_E = 28, 24, 23                         # name, added line, example
PAD = 34                                              # inside a box, left and right


def _widths():
    import matplotlib.pyplot as plt
    c = Canvas(1000, 400)
    r = c.fig.canvas.get_renderer()
    out = []
    for name, added, ex in STEPS:
        ws = [c.ax.text(0, 0, W(name, bf=True), fontsize=FS_N).get_window_extent(r).width]
        ws += [c.ax.text(0, 0, M(a), fontsize=FS_A).get_window_extent(r).width for a in added]
        ws += [c.ax.text(0, 0, I(e), fontsize=FS_E).get_window_extent(r).width for e in ex]
        out.append(max(ws))
    plt.close(c.fig)
    return out


BWS = [int(w + 2 * PAD + 6) for w in _widths()]      # each box fits its own text
GAP, MARGIN = 62, 36
CW = int(sum(BWS) + (N - 1) * GAP + 2 * MARGIN)
X0 = MARGIN
XS = [X0 + sum(BWS[:i]) + i * GAP for i in range(N)]  # left edge of each step
RISE = 80
TOP5 = 112                                           # top of the last step
Y_TAG, Y_TAGLINE = 38, 72
L_A, L_E = 50, 48                                    # line spacing: added lines, example lines
BHS = [52 + 62 + (len(a) - 1) * L_A + 64 + (len(e) - 1) * L_E + 46 for _, a, e in STEPS]   # fit the text
Y_LINK = 56                                          # links join the boxes level with the names
Y_BOT1 = TOP5 + (N - 1) * RISE + BHS[0]                    # bottom of step 1
BR_Y0, BR_Y1 = Y_BOT1 + 86, Y_BOT1 + 86 + 140        # the side branch box
CH = int(BR_Y1 + 40)                                 # the 'underneath every step' bar was removed


def step_box(i):
    return XS[i], TOP5 + (N - 1 - i) * RISE


def step(c, i):
    name, added, ex = STEPS[i]
    x0, y0 = step_box(i)
    BW, BH = BWS[i], BHS[i]
    rbox(c, x0 + BW / 2, y0 + BH / 2, BW, BH, None, ec="#8a8a8a", lw=2.6, r=16)
    xl = x0 + PAD
    y = y0 + 52
    c.text(xl, y, W(name, bf=True), fs=FS_N, ha="left")
    y += 62
    for s in added:
        c.text(xl, y, M(s), fs=FS_A, color=MUTED, ha="left")
        y += L_A
    y += 64 - L_A
    for s in ex:
        c.text(xl, y, I(s), fs=FS_E, color=INK, ha="left")
        y += L_E
    if i > 0:                                        # rising link from the previous step
        px, py = step_box(i - 1)
        arr(c, (px + BWS[i - 1] + 8, py + Y_LINK), (x0 - 10, y0 + Y_LINK), color="#8a8a8a", lw=3.4, head=24)


def tags(c, k):
    for lab, a, b in SESS:
        if k <= a:
            continue
        xa = XS[a]
        xb = XS[min(b, k - 1)] + BWS[min(b, k - 1)]
        c.text(xa + 4, Y_TAG, W(lab), fs=25, color="#9a9a9a", ha="left")
        c.ax.plot([xa, xb], [Y_TAGLINE, Y_TAGLINE], color="#bdbdbd", lw=2.2, zorder=1, solid_capstyle="butt")


def branch(c):
    x0, y0 = step_box(0)
    bx0, bx1 = x0, XS[2] + BWS[2] * 0.2
    by0, by1 = BR_Y0, BR_Y1
    arr(c, (x0 + BWS[0] / 2, y0 + BHS[0] + 8), (x0 + BWS[0] / 2, by0 - 10), color="#8a8a8a", lw=3.4, head=24)
    rbox(c, (bx0 + bx1) / 2, (by0 + by1) / 2, bx1 - bx0, by1 - by0, None, ec="#8a8a8a", lw=2.6, r=16)
    yc = (by0 + by1) / 2
    c.text(bx0 + PAD, yc - 27, W("reuse what it learned", bf=True), fs=28, ha="left")
    c.text(bx0 + PAD, yc + 29, r"$\mathrm{classify}\ \cdot\ \mathrm{tag}\ \cdot\ \mathrm{embed}\ \cdot\ "
           r"\mathrm{fine}\text{-}\mathrm{tune}$", fs=24, color=INK, ha="left")
    c.text(bx1 - PAD, yc + 29, W("no generation needed", it=True), fs=23, color=MUTED, ha="right")


def draw(k):
    c = Canvas(CW, CH)
    tags(c, min(k, N))
    for i in range(min(k, N)):
        step(c, i)
    if k >= N + 1:
        branch(c)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in range(1, N + 2)]
    draw(N + 1).save(NAME, OUT)
    write_gif(frames, [2400] * N + [4500], f"{NAME}.gif")
    print(NAME)
