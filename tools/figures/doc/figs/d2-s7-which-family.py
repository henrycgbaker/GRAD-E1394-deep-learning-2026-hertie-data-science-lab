"""d2-s7-which-family: the rule of thumb of slide "Three families, one table" as a picture.

"Labels and a fixed label set -> encoder. No labels, or open-ended output -> decoder." Each family carries its
attention pattern from d2-s6-three-families (full grid / causal triangle) so the choice ties back to
"who may see what"; the encoder-decoder is the decoder's variant for one text in, a different text out.
Frames (one canvas)
  -1  the question and the two answers
  -2  + the Try-it tasks sorted: (a) tag names in 10,000 speeches -> encoder; (c) find the five most similar past
       bills -> encoder (one vector per bill); (b) a one-paragraph summary per speech -> decoder (or enc-dec)
d2-s7-which-family.png = frame 2."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle, Polygon
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, C_ATT, tint, W, T, rbox, arr, snap, write_gif

CW, CH = 2600, 960
YE, YD = 245, 715                     # encoder / decoder rows


def grid(c, x0, y0, s, causal):
    n = 5
    for i in range(n):
        for j in range(n):
            blocked = causal and j > i
            c.ax.add_patch(Rectangle((x0 + j * s, y0 + i * s), s, s, fc="#efefef" if blocked else tint(C_ATT, .5),
                                     ec="white", lw=2.5, zorder=4))


def family(c, y, name, sub, causal, extra=None):
    x, w, h = 1320, 900, 250
    rbox(c, x, y, w, h, ec=INK, fc="white", lw=3.6, r=20)
    s = 30
    grid(c, x - w / 2 + 40, y - 2.5 * s, s, causal)
    c.text(x - w / 2 + 250, y - 52, W(name, bf=True), fs=32, ha="left")
    c.text(x - w / 2 + 250, y + 8, W(sub), fs=25, ha="left", color=DARK)
    if extra:
        c.text(x - w / 2 + 250, y + 62, W(extra), fs=23, ha="left", color=MUTED)


def task(c, y, letter, text, sub=None):
    x0 = 1840
    c.ax.add_patch(Rectangle((x0, y - 46), 730, 92, fc="#f4f4f4", ec="#bdbdbd", lw=2, zorder=3))
    c.text(x0 + 40, y, T(f"({letter})"), fs=26, color=INK, ha="center")
    c.text(x0 + 88, y, W(text), fs=24, ha="left")
    arr(c, (x0 - 6, y), (1320 + 450 + 10, y), color="#9a9a9a", lw=2.8, head=22)


def draw(k):
    c = Canvas(CW, CH)
    # the question
    rbox(c, 330, (YE + YD) / 2, 560, 230, ec=DARK, fc="#f4f4f4", lw=3.2, r=20)
    c.text(330, (YE + YD) / 2 - 55, W("your output?"), fs=30)
    c.text(330, (YE + YD) / 2 + 5, W("a label from a fixed set"), fs=24, color=DARK)
    c.text(330, (YE + YD) / 2 + 52, W("or open-ended text"), fs=24, color=DARK)
    arr(c, (620, (YE + YD) / 2 - 40), (870, YE), color=DARK, lw=3.6, head=28)
    arr(c, (620, (YE + YD) / 2 + 40), (870, YD), color=DARK, lw=3.6, head=28)
    c.text(705, YE + 40, W("fixed labels"), fs=24, color=INK, ha="right", rotation=0)
    c.text(705, YD - 40, W("open-ended"), fs=24, color=INK, ha="right")
    family(c, YE, "encoder", "sees both ways", False, "classify, tag, embed, retrieve")
    family(c, YD, "decoder", "sees only the past", True, "write, summarise, answer")
    if k >= 2:
        task(c, YE - 62, "a", "tag parties and politicians")
        task(c, YE + 62, "c", "five most similar past bills")
        task(c, YD, "b", "one-paragraph summary")
        c.text(2205, YD + 82, W("or an encoder-decoder"), fs=22, color=MUTED)
    return c


if __name__ == "__main__":
    name = "d2-s7-which-family"
    frames = [snap(draw(k), f"{name}-{k}") for k in (1, 2)]
    write_gif(frames, [2500, 4000], f"{name}.gif")
    draw(2).save(name, OUT)
    print(name, "2 frames")
