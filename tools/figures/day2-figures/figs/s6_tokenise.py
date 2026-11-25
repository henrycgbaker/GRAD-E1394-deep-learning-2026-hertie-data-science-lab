"""S6 · Subword tokenisation (BERT's WordPiece): four words become seven tokens.
'unexpectedly' splits into 'unexpected' + '##ly' (accent: blue); the tokenizer adds the
special tokens [CLS] and [SEP] (dashed). Each token maps to its id in BERT's vocabulary."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

toks = [("[CLS]", "101", "special"), ("the", "1996", None), ("minister", "2704", None),
        ("resigned", "8976", None), ("unexpected", "9223", "split"), ("##ly", "2135", "split"),
        ("[SEP]", "102", "special")]
widths = [0.95, 0.75, 1.25, 1.25, 1.5, 0.85, 0.95]
gap = 0.18
fig, ax = canvas(11.6, 3.9)
yt, yk, yi, h = 3.25, 2.0, 0.75, 0.55
x0 = 1.55
xs = []
x = x0
for w in widths:
    xs.append(x + w / 2)
    x += w + gap

for y, name in ((yt, "text"), (yk, "tokens"), (yi, "ids")):
    label(ax, 0.15, y, name, color=GREY, size=SMALL + 1, ha="left")

# the sentence spans the four word tokens + the split
left, right = xs[1] - widths[1] / 2, xs[5] + widths[5] / 2
box(ax, (left + right) / 2, yt, right - left, h, "The minister resigned unexpectedly",
    edge=GREY, lw=1.4, size=BASE + 1)

for (t, i, kind), cx, w in zip(toks, xs, widths):
    if kind == "split":
        accent_box(ax, cx, yk, w, h, t, color=BLUE, size=BASE + 1)
    elif kind == "special":
        box(ax, cx, yk, w, h, t, edge=GREY, lw=1.6, ls=(0, (3, 2.5)), size=BASE + 1)
    else:
        box(ax, cx, yk, w, h, t, edge=GREY, lw=1.4, size=BASE + 1)
    box(ax, cx, yi, w, h, i, edge=RULE, lw=1.2, size=BASE)
    if kind != "special":
        arrow(ax, (cx, yt - h / 2), (cx, yk + h / 2 + 0.02), color=GREY, lw=1.3, head=11)
    arrow(ax, (cx, yk - h / 2), (cx, yi + h / 2 + 0.02), color=GREY, lw=1.3, head=11)

save(fig, "s6_tokenise")
