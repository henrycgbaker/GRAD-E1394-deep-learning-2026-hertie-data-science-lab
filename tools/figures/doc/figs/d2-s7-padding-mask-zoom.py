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
Colours (S6 grammar): data grey, masked cells hatched pale grey, attention weights plum tints.
C3 style (c3_style): every row is a C3 vector with square cells (so the canvas is taller than the old 604 x 440 slot:
2000 x 1710 after the crop), numbers kept (the figure is about them); the A row and the frame-5 grid are grey
non-negative data with a plum glow (decision 1b); the frame-5 grid has square cells of its own with its own key labels."""
import sys
import os
import importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, DATA, C_A, tint, W, T, arr, snap, write_gif, num, softmax, rows1
from c3_style import block, glow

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

CW, CH = 2000, 1800
X0, S = 430, 150                                    # first column's left edge, column width (= row height: square)
RH = S                                              # row height
Y_TOK = 352                                         # token labels (rotated) sit above this
ROWS = {"ids": 370, "mask": 530, "M": 720, "S": 920, "SM": 1080, "A": 1290}
LX = X0 - 22                                        # row labels, right-aligned
FS = 30                                             # cell numbers
FL = 27                                             # row labels


def heatc(v):
    return tint(C_A, min(1.0, .07 + 1.1 * v))


def col(j):
    return X0 + j * S


def vec(c, y, vals, texts, prob=False, color=INK, bold=False, fs=FS, scale=None):
    """One C3 row vector (square cells) with its numbers; [PAD] keys hatched over."""
    block(c, X0, y, np.atleast_2d(vals), S=S, prob=prob, scale=scale)
    for j in range(n):
        if PADK[j]:
            hatch(c, col(j) + 3, y + 3, S - 6, RH - 6, border=False)
        lab = rf"$\mathbf{{{texts[j]}}}$" if bold else texts[j]
        c.text(col(j) + S / 2, y + RH / 2, lab, fs=fs, color=color(j) if callable(color) else color, z=8)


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
    vec(c, ROWS["ids"], np.zeros(n), [rf"${v}$" for v in IDS], prob=True, fs=26,
        color=lambda j: DARK if PADK[j] else INK)
    vec(c, ROWS["mask"], 0.3 * np.array(MASK, float), [f"{v}" for v in MASK], prob=True, bold=True, scale=1)


def m_row(c):
    label(c, "M", r"$M$", color=INK)
    vec(c, ROWS["M"], np.zeros(n), [r"$-\infty$" if PADK[j] else r"$0$" for j in range(n)], prob=True,
        color=lambda j: "#7a7a7a" if PADK[j] else INK)
    # 1 -> 0, 0 -> -inf: small arrows from the mask row into M, one real key and one padding key
    for j in (0, 7):
        arr(c, (col(j) + S / 2, ROWS["mask"] + RH + 2), (col(j) + S / 2, ROWS["M"] - 2), color="#8a8a8a", lw=2.6, head=18)


def s_rows(c):
    label(c, "S", T("$S$ of $\\mathit{the}$"), color=INK)
    label(c, "SM", r"$S + M$", color=INK)
    m = float(np.abs(SC[ROW]).max())
    block(c, X0, ROWS["S"], SC[ROW][None], S=S)
    for j in range(n):
        c.text(col(j) + S / 2, ROWS["S"] + RH / 2, num(SC[ROW, j], 1), fs=FS, z=8)
    vec(c, ROWS["SM"], SC[ROW], [r"$-\infty$" if PADK[j] else num(SC[ROW, j], 1) for j in range(n)], scale=m,
        color=lambda j: "#7a7a7a" if PADK[j] else INK)


def a_row(c):
    label(c, "A", r"$\mathrm{softmax}$", color=C_A)
    glow(c, X0, ROWS["A"], n * S, RH, C_A)
    vec(c, ROWS["A"], A[ROW], [r"$\mathbf{0}$" if PADK[j] else num(A[ROW, j], 2) for j in range(n)], prob=True)
    y = ROWS["A"] + RH + 62
    c.text(X0, y, T("sum $= 1.00$"), fs=29, ha="left", color=INK)


def grid(c):
    """Frame 5: every query row, the same mask. Unnumbered C3 grid (square cells, its own key labels), query 'the'
    outlined, a plum glow (attention weights)."""
    g = 70
    x0, y0 = X0, ROWS["S"] + 170
    for j, w in enumerate(TOK):
        c.ax.text(x0 + (j + .5) * g - 6, y0 - 26, tok(w), fontsize=19, ha="left", va="bottom", rotation=50,
                  rotation_mode="anchor", color=FAINT if PADK[j] else MUTED, zorder=7)
    glow(c, x0, y0, n * g, n * g, C_A)
    block(c, x0, y0, A, S=g, prob=True)
    for i, w in enumerate(TOK):
        c.text(x0 - 30, y0 + (i + .5) * g, tok(w), fs=24, ha="right", color=FAINT if PADK[i] else INK)
        if PADK[i]:
            c.ax.add_patch(Rectangle((x0, y0 + i * g), n * g, g, fc="white", ec="none", alpha=.5, zorder=3))
        for j in range(n):
            if PADK[j]:
                hatch(c, x0 + j * g + 2, y0 + i * g + 2, g - 4, g - 4, border=False)
    c.ax.add_patch(Rectangle((x0, y0 + ROW * g), n * g, g, fc="none", ec=INK, lw=3.2, zorder=6))
    c.text(x0 + n * g / 2, y0 + n * g + 50, r"$A$", fs=30, color=C_A)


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
