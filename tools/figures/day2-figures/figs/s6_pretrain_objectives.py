"""S6 · The two pretraining objectives on one sentence, same layout so they can be compared.
Decoder (next-token): every position predicts the NEXT token, all at once, seeing only the
left. Encoder (masked-token): hidden positions predict their own token, seeing both sides.
Targets (the tokens that carry the loss) are GOLD. Writes png/s6_pretrain_next_token.png and
png/s6_pretrain_masked.png."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

W = {"the": 0.8, "committee": 1.55, "rejected": 1.4, "amendment": 1.65, "[MASK]": 1.4}
def chip(ax, x, y, word, *, target=False, masked=False):
    w = W[word]
    if target:
        box(ax, x, y, w, 0.5, word, edge=GOLD, fill=tint(GOLD, 0.22), lw=2.2, size=BASE)
    elif masked:
        box(ax, x, y, w, 0.5, word, edge=GOLD, fill=WHITE, lw=2.2, size=BASE, ls=(0, (4, 2)))
    else:
        box(ax, x, y, w, 0.5, word, edge="#a0a0a0", lw=1.5, size=BASE)

def row_xs(words, x0=1.7, slot=1.85):
    """one fixed-width slot per position, so input and target rows line up"""
    return [x0 + slot / 2 + k * slot for k in range(len(words))]

def next_token():
    fig, ax = canvas(11.6, 2.9)
    ins = ["the", "committee", "rejected", "the"]
    outs = ["committee", "rejected", "the", "amendment"]
    xs = row_xs(ins)
    yi, yo = 0.65, 2.1
    label(ax, 0.2, yi, "input", color=GREY, size=SMALL, ha="left")
    label(ax, 0.2, yo, "target", color=GREY, size=SMALL, ha="left")
    for x, a, b in zip(xs, ins, outs):
        chip(ax, x, yi, a)
        arrow(ax, (x, yi + 0.27), (x, yo - 0.27), color=GREY, lw=1.5, head=11)
        chip(ax, x, yo, b, target=True)
    label(ax, xs[-1] + 1.1, yi, r"sees only the left", color=GREY, size=SMALL, ha="left")
    label(ax, xs[-1] + 1.1, yo, r"loss at all $T$ positions", color=GREY, size=SMALL, ha="left")
    return save(fig, "s6_pretrain_next_token")

def masked():
    fig, ax = canvas(11.6, 2.9)
    ins = ["the", "committee", "[MASK]", "the", "amendment"]
    xs = row_xs(ins)
    yi, yo = 0.65, 2.1
    label(ax, 0.2, yi, "input", color=GREY, size=SMALL, ha="left")
    label(ax, 0.2, yo, "target", color=GREY, size=SMALL, ha="left")
    for k, (x, a) in enumerate(zip(xs, ins)):
        chip(ax, x, yi, a, masked=(a == "[MASK]"))
        if a == "[MASK]":
            arrow(ax, (x, yi + 0.27), (x, yo - 0.27), color=GREY, lw=1.5, head=11)
            box(ax, x, yo, 1.4, 0.5, "rejected", edge=GOLD, fill=tint(GOLD, 0.22), lw=2.2)
        else:
            label(ax, x, yo, r"$-$", color=RULE, size=BASE)
    label(ax, xs[-1] + 1.05, yi, r"sees both ways", color=GREY, size=SMALL, ha="left")
    label(ax, xs[-1] + 1.05, yo, r"loss at hidden positions only", color=GREY, size=SMALL, ha="left")
    return save(fig, "s6_pretrain_masked")

next_token(); masked()
