"""d2-s6-three-families: encoder-only, decoder-only and encoder-decoder in one grammar.
Each column: who may see what (the attention pattern as a small matrix: queries are rows, keys along the top;
plum = allowed, pale with a cross = masked), what goes in, what comes out, one example model, one task.
The encoder-decoder column shows its cross-attention grid (German target rows x English source columns, all
allowed, as in the S5 cross-attention figures) and, small, its two self-attention patterns.
The decoder's continuation is GPT-2's actual top next token after "the court overturned the" (p = 0.11).
Frames -1..-3 add one family each; the static picture is frame 3."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, C_A, C_HEAD, tint, W, T, rbox, snap, write_gif, SENT)

SRC = SENT
TGT = ["das", "Gericht", "hob", "das", "Verbot", "auf"]
ON, OFF = tint(C_A, .45), "#f2f2f2"
CW, CH = 2860, 1060
XC = [450, 1410, 2380]


def tok(w, fs=None):
    return rf"$\mathit{{{w}}}$"


def grid(c, x0, y0, rows, cols, S, allowed, rlab=None, clab=None, fs=19):
    for i in range(rows):
        for j in range(cols):
            ok = allowed(i, j)
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=ON if ok else OFF, ec="white", lw=2.5,
                                     zorder=2))
            if not ok and S >= 30:
                d = S * .16
                cx, cy = x0 + (j + .5) * S, y0 + (i + .5) * S
                c.ax.plot([cx - d, cx + d], [cy - d, cy + d], color="#b5b5b5", lw=1.8, zorder=3)
                c.ax.plot([cx - d, cx + d], [cy + d, cy - d], color="#b5b5b5", lw=1.8, zorder=3)
    if rlab:
        for i, w in enumerate(rlab):
            c.text(x0 - 12, y0 + (i + .5) * S, tok(w), fs=fs, ha="right")
    if clab:
        for j, w in enumerate(clab):
            c.ax.text(x0 + (j + .5) * S - 6, y0 - 10, tok(w), fontsize=fs - 1, ha="left", va="bottom", rotation=55,
                      rotation_mode="anchor", color=MUTED, zorder=7)


def rows_block(c, x, items):
    """in / out / model / task, as label: value lines."""
    y = 760
    for lab, val in items:
        c.text(x - 360, y, W(lab), fs=20, color=MUTED, ha="left")
        c.text(x - 220, y, val, fs=21, ha="left")
        y += 64


def column(c, f):
    x = XC[f]
    S = 60
    if f == 0:
        c.text(x, 80, W("encoder-only", bf=True), fs=30)
        c.text(x, 128, W("reads: every token sees every token"), fs=21, color=MUTED)
        x0 = x - 2.5 * S + 40
        grid(c, x0, 340, 5, 5, S, lambda i, j: True, SENT, SENT)
        c.text(x0 + 2.5 * S, 340 + 5 * S + 40, W("no mask: both directions"), fs=21, color=MUTED)
        rows_block(c, x, [("in", tok(r"the\ court\ overturned\ the\ ban")),
                          ("out", W("a vector per token") + r"$\ \to\ $" + W("a label")),
                          ("model", W("BERT, RoBERTa, ModernBERT")),
                          ("task", W("classify, tag, embed, retrieve"))])
    elif f == 1:
        c.text(x, 80, W("decoder-only", bf=True), fs=30)
        c.text(x, 128, W("writes: each token sees only the past"), fs=21, color=MUTED)
        x0 = x - 2.5 * S + 40
        grid(c, x0, 340, 5, 5, S, lambda i, j: j <= i, SENT, SENT)
        c.text(x0 + 2.5 * S, 340 + 5 * S + 40, W("causal mask: left only"), fs=21, color=MUTED)
        rows_block(c, x, [("in", tok(r"the\ court\ overturned\ the")),
                          ("out", W("next token: ") + tok("conviction")),
                          ("model", W("GPT, Llama, Qwen, Claude")),
                          ("task", W("generate, answer, summarise"))])
    else:
        c.text(x, 80, W("encoder-decoder", bf=True), fs=30)
        c.text(x, 128, W("turns one text into another"), fs=21, color=MUTED)
        Sx = 48
        x0 = x - 2.5 * Sx + 20
        grid(c, x0, 330, 6, 5, Sx, lambda i, j: True, TGT, SRC, fs=18)
        c.text(x0 + 2.5 * Sx, 330 + 6 * Sx + 34, W("cross-attention: target reads all of the source"), fs=20,
               color=MUTED)
        # the two self-attention patterns, small, either side
        s = 16
        grid(c, x - 390, 400, 5, 5, s, lambda i, j: True)
        c.text(x - 390 + 2.5 * s, 400 + 5 * s + 28, W("encoder"), fs=17, color=MUTED)
        grid(c, x + 250, 392, 6, 6, s, lambda i, j: j <= i)
        c.text(x + 250 + 3 * s, 392 + 6 * s + 28, W("decoder"), fs=17, color=MUTED)
        c.text(x + 250 + 3 * s, 392 + 6 * s + 56, W("(causal)"), fs=17, color=MUTED)
        rows_block(c, x, [("in", tok(r"the\ court\ overturned\ the\ ban")),
                          ("out", tok(r"das\ Gericht\ hob\ das\ Verbot\ auf")),
                          ("model", W("T5, BART, Whisper")),
                          ("task", W("translate, summarise, transcribe"))])


def draw(k):
    c = Canvas(CW, CH)
    for f in range(k + 1):
        column(c, f)
    for xs in ((XC[0] + XC[1]) / 2 + 20, (XC[1] + XC[2]) / 2 + 20):
        c.ax.plot([xs, xs], [60, CH - 40], color="#d6d6d6", lw=2.4, ls=(0, (4, 6)), zorder=0)
    return c


if __name__ == "__main__":
    name = "d2-s6-three-families"
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(3)]
    draw(2).save(name, OUT)
    write_gif(frames, [2800, 2800, 5000], f"{name}.gif")
    print(name, "3 frames")
