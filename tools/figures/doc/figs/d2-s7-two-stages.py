"""d2-s7-two-stages: pretrain once, then fine-tune: Day 1's "big body, small head" (d1-s2-the-same-body-three-heads)
and S4's pretrained ResNet, for a transformer encoder. Drawn bottom-up like the Day 1 figure: data at the bottom,
a tall body of N blocks, a small head on top. Replaces assets/figures/d2-s6-two-stages-raw-text-feeds-pretraining.png.
  -1  stage 1, pretraining: raw text with hidden words -> body (12 blocks) -> masked-word head -> "[MASK] -> ban"
  -2  + stage 2, fine-tuning: the same body (download the checkpoint), the pretraining head thrown away, a new
      random head (768 x 7) trained on your labelled texts; one of 7 topics out
  -3  + how much of it learns: the gradient stops at the head (frozen body, 5,383 parameters) or runs on into the
      body (full fine-tune, 109.5M + 5,383)
Numbers: BERT-base: 12 blocks, d = 768, 109.5M parameters (109,482,240 in BertModel); pretrained on BooksCorpus
(800M words) and English Wikipedia (2,500M words) (Devlin et al. 2019); head 768 x 7 + 7 = 5,383 (the fine-tuning
slide's 7 classes). Colours (S6 grammar): blocks attention plum + MLP sage, heads ochre, data grey."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle, Arc
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, C_ATT, C_MLP, C_HEAD, tint, W, rbox, arr, snap,
                          write_gif)

CW, CH = 2600, 1230
FS_MIN = 24
XL, XR = 640, 1960                     # panel centres
XB2 = 1880                             # stage-2 body centre (room on the right for the gradient notes)
NB = 12
BW, BH, BGAP = 360, 30, 8              # one block strip
YB0 = 430                              # top of the body
YB1 = YB0 + NB * (BH + BGAP) - BGAP    # bottom of the body
YM = (YB0 + YB1) / 2
YH = 330                               # head centre
YOUT = 225                             # output line
YIN = 1035                             # input centre
NHEAD = 768 * 7 + 7
GRAD = "#555555"


def body(c, x):
    for b in range(NB):
        y = YB0 + b * (BH + BGAP)
        x0 = x - BW / 2
        c.ax.add_patch(Rectangle((x0, y), BW * .55, BH, fc=tint(C_ATT, .55), ec="white", lw=2, zorder=3))
        c.ax.add_patch(Rectangle((x0 + BW * .55, y), BW * .45, BH, fc=tint(C_MLP, .55), ec="white", lw=2, zorder=3))
    rbox(c, x, YM, BW + 36, YB1 - YB0 + 36, ec="#8a8a8a", fc="none", lw=3.6, r=16, z=4)
    xl = x - BW / 2 - 40
    c.text(xl, YM - 44, W("body"), fs=30, ha="right")
    c.text(xl, YM + 4, W("12 blocks"), fs=FS_MIN, ha="right", color=MUTED)
    c.text(xl, YM + 48, W("109.5M"), fs=FS_MIN, ha="right", color=MUTED)


def lock(c, x, y, col="#555555"):
    c.ax.add_patch(Arc((x, y - 16), 28, 44, theta1=180, theta2=360, ec=col, lw=4.4, zorder=9))
    c.ax.add_patch(Rectangle((x - 22, y - 16), 44, 34, fc=col, ec=col, lw=1, zorder=9))


def flow(c, x, wbox=820, xbox=None):
    arr(c, (x, YB0 - 22), (x, YH + 40), color="#6a6a6a", lw=3.4, head=22)
    arr(c, (x, YH - 40), (x, YOUT + 30), color="#6a6a6a", lw=3.4, head=22)
    arr(c, (x, YIN - 52), (x, YB1 + 22), color="#6a6a6a", lw=3.4, head=22)
    rbox(c, xbox or x, YIN, wbox, 90, ec="#9a9a9a", fc="#f2f2f2", lw=3, r=14)


def stage1(c, k):
    x = XL
    c.text(x, 75, W("1  pretraining", bf=True), fs=32)
    c.text(x, 125, W("once, by a lab, on raw text"), fs=FS_MIN, color=MUTED)
    gone = k >= 1                                     # the pretraining head is thrown away
    hc = "#b5b5b5" if gone else C_HEAD
    flow(c, x)
    rbox(c, x, YH, 500, 74, W("masked-word head"), ec=hc, fc=tint(hc, .22), lw=3.6, r=14, fs=26,
         color="#9a9a9a" if gone else INK)
    if gone:
        c.ax.plot([x - 255, x + 255], [YH + 40, YH - 40], color="#8a8a8a", lw=3, zorder=8)
        c.text(x + 272, YH, W("thrown away"), fs=FS_MIN, ha="left", color=DARK)
    c.text(x, YOUT, W("{[}MASK{]}") + r"$\ \to\ $" + r"$\mathit{ban}$", fs=28, color="#9a9a9a" if gone else INK)
    body(c, x)
    c.text(x, YIN, r"$\mathit{the\ court\ overturned\ the}\ $" + W("{[}MASK{]}"), fs=26)
    c.text(x, YIN + 90, W("3.3 billion words, no labels"), fs=FS_MIN, color=MUTED)


def stage2(c, k):
    x = XB2
    c.text(XR, 75, W("2  fine-tuning", bf=True), fs=32)
    c.text(XR, 125, W("by you, on your labelled texts"), fs=FS_MIN, color=MUTED)
    flow(c, x, 960, x + 10)
    rbox(c, x, YH, 500, 74, W("new head, ") + r"$768 \times 7$", ec=C_HEAD, fc=tint(C_HEAD, .3), lw=4.2, r=14,
         fs=26)
    c.text(x - 268, YH, W("new, random"), fs=FS_MIN, ha="right", color=C_HEAD)
    c.text(x, YOUT, W("one of 7 topics: ") + r"$\mathit{migration}$", fs=28)
    body(c, x)
    c.text(x - 125, YIN, r"$\mathit{asylum\ seekers\ wait\ months}$", fs=26)
    rbox(c, x + 340, YIN, 236, 58, W("migration"), ec=C_HEAD, fc="white", lw=2.6, r=10, fs=FS_MIN)
    c.text(x, YIN + 90, W("a few thousand labelled texts"), fs=FS_MIN, color=MUTED)
    # the same weights, downloaded
    arr(c, (XL + BW / 2 + 40, YM), (x - BW / 2 - 250, YM), color="#6a6a6a", lw=4, head=28, ls=(0, (7, 4)))
    xm = (XL + BW / 2 + x - BW / 2 - 210) / 2
    c.text(xm, YM - 44, W("same weights"), fs=FS_MIN, color=DARK)
    c.text(xm, YM + 42, W("download"), fs=FS_MIN, color=MUTED)
    if k >= 2:                                        # how far the gradient runs
        xg = x + BW / 2 + 70
        arr(c, (xg, YH + 10), (xg, YB0 + 7 * (BH + BGAP)), color=GRAD, lw=3.4, head=22, ls=(0, (5, 4)))
        c.text(xg + 24, YH - 6, W("gradient"), fs=FS_MIN, color=GRAD, ha="left")
        ly = YB0 - 22
        c.ax.plot([x + BW / 2 + 18, xg + 30], [ly, ly], color=DARK, lw=3.4, zorder=6)
        lock(c, xg + 70, ly + 4)
        c.text(xg + 110, ly - 2, W("stop here:"), fs=FS_MIN, ha="left", color=DARK)
        c.text(xg + 30, ly + 50, W("frozen body,"), fs=FS_MIN, ha="left", color=DARK)
        c.text(xg + 30, ly + 94, f"${NHEAD:,}$".replace(",", "{,}") + W(" learn"), fs=FS_MIN, ha="left", color=MUTED)
        yg = YB0 + 7 * (BH + BGAP)
        c.text(xg + 30, yg - 40, W("or go on:"), fs=FS_MIN, ha="left", color=DARK)
        c.text(xg + 30, yg + 4, W("full fine-tune,"), fs=FS_MIN, ha="left", color=DARK)
        c.text(xg + 30, yg + 48, W("109.5M learn"), fs=FS_MIN, ha="left", color=MUTED)


def draw(k):
    c = Canvas(CW, CH)
    stage1(c, k)
    if k >= 1:
        stage2(c, k)
    for y0, y1 in (((40, YM - 80), (YM + 80, CH - 40)) if k >= 1 else ((40, CH - 40),)):
        c.ax.plot([1300, 1300], [y0, y1], color="#d6d6d6", lw=2.4, ls=(0, (4, 6)), zorder=0)
    return c


if __name__ == "__main__":
    name = "d2-s7-two-stages"
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(3)]
    draw(2).save(name, OUT)
    write_gif(frames, [3000, 3000, 5000], f"{name}.gif")
    print(name, "3 frames")
