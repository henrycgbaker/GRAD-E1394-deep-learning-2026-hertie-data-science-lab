"""S6.5 · RAG in two lanes: index the documents once; for every question, embed it,
retrieve the k nearest chunks and let the (unchanged) LLM answer from them.
Retrieval is the usual point of failure. Redraw of the widget 'RAG fetches your
documents into the prompt; the model never changes'."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(12.0, 4.9)
W, H = 2.45, 0.95
xs = [1.45, 4.45, 7.45, 10.45]
yA, yB = 3.55, 1.25

label(ax, 0.22, 4.55, "once: build the index", color=GREY, size=SMALL, ha="left")
label(ax, 0.22, 2.25, "every question", color=GREY, size=SMALL, ha="left")

top = [("documents", "e.g. 2,000 pages"), ("chunks", "about a paragraph"),
       ("embedding model", "chunk to vector"), ("vector store", "FAISS or Chroma")]
bot = [("question", "same embedding model"), (r"retrieve $k$ nearest", "cosine similarity"),
       ("LLM reads chunks", "weights never change"), ("answer", "cites its chunk")]

for i, (x, (t, s)) in enumerate(zip(xs, top)):
    box(ax, x, yA, W, H, edge="#a0a0a0", lw=1.8)
    label(ax, x, yA + 0.17, t, size=BASE + 1)
    label(ax, x, yA - 0.22, s, color=GREY, size=SMALL)
    if i < 3:
        arrow(ax, (x + W / 2, yA), (xs[i + 1] - W / 2, yA), color=GREY)
for i, (x, (t, s)) in enumerate(zip(xs, bot)):
    if i == 1:
        accent_box(ax, x, yB, W, H, color=RED, lw=2.6)
    elif i == 2:
        box(ax, x, yB, W, H, edge=INK, lw=2.6)
    else:
        box(ax, x, yB, W, H, edge="#a0a0a0", lw=1.8)
    label(ax, x, yB + 0.17, t, size=BASE + 1)
    label(ax, x, yB - 0.22, s, color=GREY, size=SMALL)
    if i < 3:
        arrow(ax, (x + W / 2, yB), (xs[i + 1] - W / 2, yB), color=GREY)

# vector store feeds retrieval
line(ax, [xs[3], xs[3], xs[1]], [yA - H / 2, 2.45, 2.45], color=GREY, lw=1.8)
arrow(ax, (xs[1], 2.45), (xs[1], yB + H / 2), color=GREY)

label(ax, xs[1], yB - H / 2 - 0.3, "the usual point of failure", color=RED, size=SMALL)

save(fig, "s65_rag_pipeline")
