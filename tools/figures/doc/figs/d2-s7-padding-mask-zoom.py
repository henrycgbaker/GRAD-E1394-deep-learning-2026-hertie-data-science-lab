"""d2-s7-padding-mask-zoom: the padding mask, zoomed to one query row so it reads in a 604 x 440 px slot.
A tighter companion to d2-s7-padding-mask (same text, same numbers, loaded from that script, not recomputed):
  text 1 "the court overturned the ban" -> [CLS] the court overturned the ban [SEP] [PAD] [PAD]  (bert-base-uncased ids)
  attention_mask 1 1 1 1 1 1 1 0 0  ->  M = 0 ... 0 -inf -inf
  one query row, the first "the" (row 1, as in d2-s7-padding-mask-alt): its scores S = Q K^T / sqrt(2) (1 decimal),
  S + M, and A = softmax(S + M) (2 decimals, rows1 so the row sums to exactly 1, the two [PAD] keys exactly 0).
  Without the mask the two [PAD] keys would take 0.28 of this row (the -alt figure's number, recomputed here).
Frames (one canvas, 2000 x 1456 ~ 604 x 440; every persisting row stays on the same pixels):
  -1  text 1 padded to n = 9: tokens, input_ids, attention_mask; [PAD] has id 0 and mask 0
  -2  the mask becomes M: 1 -> 0, 0 -> -inf
  -3  one query row (the): its scores S, and S + M with -inf on the [PAD] keys
  -4  softmax: e^-inf = 0, so both [PAD] keys get weight 0 and the row still sums to 1
  -5  every query row gets the same M: the full 9 x 9 weights as a heat grid (no numbers), [PAD] columns 0 in every row
Colours (S6 grammar): data grey, masked cells hatched pale grey, attention weights plum tints."""
import sys
import os
import importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, DATA, C_A, tint, W, T, arr, snap, write_gif, num, softmax, rows1

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pm", os.path.join(HERE, "d2-s7-padding-mask.py"))
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)

TOK, IDS, MASK, SC, A, PADK = pm.TOK1, pm.IDS1, pm.MASK1, pm.SC, pm.A, pm.PADK
n = len(TOK)
ROW = 1                                             # the first "the"
UNMASKED = rows1(softmax(SC[ROW][None]))[0]         # what the [PAD] keys would take without M
MASKC, FAINT = pm.MASKC, pm.FAINT
hatch, tok = pm.hatch, pm.tok

CW, CH = 2000, 1456
X0, S = 430, 170                                    # first column's left edge, column width
RH = 84                                             # row height
Y_TOK = 352                                         # token labels (rotated) sit above this
ROWS = {"ids": 370, "mask": 470, "M": 600, "S": 750, "SM": 850, "A": 1000}
LX = X0 - 22                                        # row labels, right-aligned
FS = 30                                             # cell numbers
FL = 27                                             # row labels


def heatc(v):
    return tint(C_A, min(1.0, .07 + 1.1 * v))


def col(j):
    return X0 + j * S


def cell(c, j, y, fc, text, color=INK, ec="#9a9a9a", bold=False, fs=FS):
    if PADK[j] and fc is None:
        hatch(c, col(j) + 3, y + 3, S - 6, RH - 6)
    else:
        c.ax.add_patch(Rectangle((col(j) + 3, y + 3), S - 6, RH - 6, fc=fc, ec=ec, lw=1.8, zorder=3))
    lab = rf"$\mathbf{{{text}}}$" if bold else text
    c.text(col(j) + S / 2, y + RH / 2, lab, fs=fs, color=color, z=8)


def label(c, key, s, color=MUTED):
    c.text(LX, ROWS[key] + RH / 2, s, fs=FL, ha="right", color=color)


def tokens(c):
    for j, w in enumerate(TOK):
        c.ax.text(col(j) + S / 2 - 10, Y_TOK - 12, tok(w), fontsize=29, ha="left", va="bottom", rotation=36,
                  rotation_mode="anchor", color=FAINT if PADK[j] else INK, zorder=7)
    c.text(LX, Y_TOK - 40, W("tokens"), fs=FL, ha="right", color=MUTED)


def ids_mask(c):
    label(c, "ids", r"$\mathrm{input\_ids}$")
    label(c, "mask", r"$\mathrm{attention\_mask}$")
    for j in range(n):
        cell(c, j, ROWS["ids"], None if PADK[j] else DATA, rf"${IDS[j]}$", color=DARK if PADK[j] else INK, fs=26)
        cell(c, j, ROWS["mask"], None if PADK[j] else "white", f"{MASK[j]}", bold=True)


def m_row(c):
    label(c, "M", r"$M$", color=INK)
    for j in range(n):
        cell(c, j, ROWS["M"], MASKC if PADK[j] else "white", r"$-\infty$" if PADK[j] else r"$0$",
             color="#7a7a7a" if PADK[j] else INK)
    # 1 -> 0, 0 -> -inf: small arrows from the mask row into M, one real key and one padding key
    for j in (0, 7):
        arr(c, (col(j) + S / 2, ROWS["mask"] + RH + 2), (col(j) + S / 2, ROWS["M"] - 2), color="#8a8a8a", lw=2.6, head=18)


def s_rows(c):
    label(c, "S", T("$S$ of $\\mathit{the}$"), color=INK)
    label(c, "SM", r"$S + M$", color=INK)
    for j in range(n):
        cell(c, j, ROWS["S"], DATA, num(SC[ROW, j], 1))
        if PADK[j]:
            cell(c, j, ROWS["SM"], None, r"$-\infty$", color="#7a7a7a")
        else:
            cell(c, j, ROWS["SM"], DATA, num(SC[ROW, j], 1))


def a_row(c):
    label(c, "A", r"$\mathrm{softmax}$", color=C_A)
    for j in range(n):
        v = A[ROW, j]
        if PADK[j]:
            cell(c, j, ROWS["A"], None, r"$\mathbf{0}$")
        else:
            cell(c, j, ROWS["A"], heatc(v), num(v, 2), color="white" if v > .5 else INK, ec="white")
    y = ROWS["A"] + RH + 58
    c.text(X0, y, T("sum $= 1.00$"), fs=29, ha="left", color=INK)


def grid(c):
    """Frame 5: every query row, the same mask. Unnumbered heat grid, query 'the' outlined."""
    y0, rh = ROWS["S"] - 30, 64
    for i, w in enumerate(TOK):
        c.text(LX, y0 + (i + .5) * rh, tok(w), fs=26, ha="right", color=FAINT if PADK[i] else INK)
        for j in range(n):
            x, y = col(j), y0 + i * rh
            if PADK[j]:
                hatch(c, x + 2, y + 2, S - 4, rh - 4)
            else:
                v = A[i, j]
                fc = tint(C_A, .04 + .45 * v) if PADK[i] else heatc(v)
                c.ax.add_patch(Rectangle((x, y), S, rh, fc=fc, ec="white", lw=3, zorder=2))
    c.ax.add_patch(Rectangle((X0, y0 + ROW * rh), n * S, rh, fc="none", ec=INK, lw=3.2, zorder=6))
    c.text(X0 + n * S / 2, y0 + n * rh + 50, r"$A$", fs=30, color=C_A)


CAPS = ["text 1, padded to $n = 9$: [PAD] has id 0, mask 0",
        "the mask becomes $M$: 1 becomes $0$, 0 becomes $-\\infty$",
        "one query row: add $M$ to its scores",
        "softmax: $e^{-\\infty} = 0$, so [PAD] gets weight 0",
        "every query row gets the same $M$"]


def draw(k):
    c = Canvas(CW, CH)
    tokens(c)
    ids_mask(c)
    if k >= 1:
        m_row(c)
    if k in (2, 3):
        s_rows(c)
    if k == 3:
        a_row(c)
    if k == 4:
        grid(c)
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


draw = _crop(draw, 90)


if __name__ == "__main__":
    name = "d2-s7-padding-mask-zoom"
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(5)]
    write_gif(frames, [2600, 2600, 3000, 4000, 4000], f"{name}.gif")
    draw(3).save(name, OUT)
    print("row", TOK[ROW], "S", SC[ROW], "A", A[ROW], "sum", A[ROW].sum(), "unmasked PAD share", UNMASKED[PADK].sum())
