"""S6.5 · New intuition figure: dense retrieval as angle in embedding space. Each chunk
is a vector (drawn in 2-D for the picture; real embeddings have hundreds of
dimensions). The question is embedded with the same model; the k = 3 chunks with the
highest cosine similarity (smallest angle) are retrieved. Chunks are hand-placed, so the figure is fixed."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from matplotlib.patches import Wedge
from dlstyle import *

# hand-placed chunks: (angle in radians, length); three topics plus a few strays
chunks = [(0.16, 0.80), (0.24, 0.62), (0.30, 0.95), (0.37, 0.72), (0.45, 0.88),
          (0.70, 0.78), (0.83, 0.95), (0.90, 0.60), (0.97, 0.82), (1.12, 0.70),
          (1.28, 0.92), (1.36, 0.66), (1.44, 0.85), (1.52, 0.74), (1.33, 1.0)]
ang = np.array([a for a, _ in chunks])
rad = np.array([r for _, r in chunks])
pts = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
q_ang = 0.90
q = np.array([np.cos(q_ang), np.sin(q_ang)]) * 0.45
cos = pts @ q / (np.linalg.norm(pts, axis=1) * np.linalg.norm(q))
top = np.argsort(-cos)[:3]
half = np.max(np.abs(ang[top] - q_ang)) + 0.04

fig, ax = canvas(5.6, 4.6)
o = np.array([0.6, 0.45])
s = 3.6
# wedge of the retrieved angular neighbourhood
ax.add_patch(Wedge(o, s * 1.08, np.degrees(q_ang - half), np.degrees(q_ang + half),
                   fc=tint(GOLD, 0.18), ec="none", zorder=0))
for i, p in enumerate(pts):
    P_ = o + s * p
    if i in top:
        line(ax, [o[0], P_[0]], [o[1], P_[1]], color=GOLD, lw=1.2, z=1)
        ax.plot(*P_, "o", ms=9, mfc=GOLD, mec=INK, mew=1.4, zorder=4)
    else:
        ax.plot(*P_, "o", ms=7, mfc=WHITE, mec=GREY, mew=1.4, zorder=3)
Q = o + s * q
arrow(ax, tuple(o), tuple(Q), color=INK, lw=2.2, head=16, z=5)
label(ax, Q[0] - 0.12, Q[1] + 0.05, "question", size=BASE, ha="right")
dot(ax, o[0], o[1], color=INK, r=0.05)
label(ax, o[0] + 3.45, o[1] + 1.15, "chunks", color=GREY, size=SMALL)
label(ax, o[0] + 2.85, o[1] + 3.15, r"$k = 3$ nearest" + "\nby angle", color=GOLD, size=SMALL, ha="left")

save(fig, "s65_retrieval")
