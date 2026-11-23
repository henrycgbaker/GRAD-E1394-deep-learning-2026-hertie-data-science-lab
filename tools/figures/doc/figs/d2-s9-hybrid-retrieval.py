"""S9 LLMs in use: hybrid retrieval. Dense retrieval misses an exact name; keyword scoring (BM25) catches it;
fusing the two rankings puts the right chunk in the top 2.

The six chunks and their 2-D embedding angles are those of d2-s7-llm-rag-pipeline (imported, not copied).
The query "Does the plan mention mangrove restoration?" is a toy dense vector at 105 degrees: the rare word
"mangrove" barely moves it, so it lands among the general plan sentences, and c6 (the mangrove chunk) ranks 3rd
by cosine. Everything shown is computed here:
  * dense score = q . c (all vectors of length 1, so this is the cosine), as in the parent figure;
  * BM25 (k1 = 1.5, b = 0.75) on the six chunks, lower-cased words, a plural "s" stripped, a short stopword list;
    only c6 contains a query word ("mangrove"), so it is the only non-zero score;
  * reciprocal rank fusion: score(c) = sum over the two lists of 1 / (60 + rank); a chunk with BM25 = 0 is not
    in the keyword list and gets nothing from it.
Top-2 cut as in the parent figure's frame 4.

Frames: 1 dense ranking (c6 3rd, below the cut); 2 BM25 ranking (c6 1st, the rest 0); 3 fused ranking (c6 1st).
Alt (-alt, 2 frames): the mechanism side by side. 1 dense: the query arrow in the 2-D embedding space, the top-2
wedge; 2 keyword: the query-word x chunk count table (exact words only), the idf of each word and the BM25 column.
Outputs: d2-s9-hybrid-retrieval-1.png ... -3.png, .gif, static .png/.svg (= last frame); the same for -alt."""
import importlib.util
import os
import re
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Circle, Rectangle, Wedge
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, BLUE, GHOST, BF, TT, txt, rbox, arr, progress, render,
                              tint, width)

_spec = importlib.util.spec_from_file_location(
    "rag", os.path.join(os.path.dirname(os.path.abspath(__file__)), "d2-s7-llm-rag-pipeline.py"))
rag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rag)

NAME = "d2-s9-hybrid-retrieval"
CHUNKS = rag.CHUNKS                                         # (id, page, text, angle)
IDS = [c[0] for c in CHUNKS]
TEXTS = [c[2].replace("\n", " ") for c in CHUNKS]
QUERY = "Does the plan mention mangrove restoration?"
Q_DEG = 105
K = 2
ANS = 5                                                     # c6, the mangrove chunk

# ---------------------------------------------------------------- dense: cosine of unit vectors
C = np.array([rag.unit(c[3]) for c in CHUNKS])
q = rag.unit(Q_DEG)
DENSE = C @ q

# ---------------------------------------------------------------- BM25 on the six chunks
STOP = {"the", "a", "an", "of", "to", "in", "on", "by", "and", "does", "will", "be", "we", "is", "half", "along"}


def words(s):
    out = []
    for w in re.findall(r"[a-z]+", s.lower()):
        if w in STOP:
            continue
        out.append(w[:-1] if w.endswith("s") and len(w) > 3 else w)   # mangroves -> mangrove
    return out


DOCS = [words(t) for t in TEXTS]
QW = words(QUERY)                                           # plan, mention, mangrove, restoration
N = len(DOCS)
AVGDL = np.mean([len(d) for d in DOCS])
K1, B = 1.5, 0.75
DF = {w: sum(w in d for d in DOCS) for w in QW}
IDF = {w: np.log((N - DF[w] + 0.5) / (DF[w] + 0.5) + 1) for w in QW}
TF = np.array([[d.count(w) for w in QW] for d in DOCS])     # 6 x 4
BM25 = np.array([sum(IDF[w] * TF[i, j] * (K1 + 1) / (TF[i, j] + K1 * (1 - B + B * len(DOCS[i]) / AVGDL))
                     for j, w in enumerate(QW)) for i in range(N)])

# ---------------------------------------------------------------- reciprocal rank fusion
R_DENSE = np.argsort(-DENSE)
R_BM = [i for i in np.argsort(-BM25, kind="stable") if BM25[i] > 0]   # the keyword list: chunks with a hit
RRF = np.zeros(N)
for lst in (R_DENSE, R_BM):
    for r, i in enumerate(lst, start=1):
        RRF[i] += 1 / (60 + r)
R_FUSED = np.argsort(-RRF, kind="stable")
assert list(R_DENSE).index(ANS) == 2 and R_BM[0] == ANS and list(R_FUSED[:K]).count(ANS) == 1

CW, CH = 2800, 1340
FS_MIN = 19
CARD_X, CARD_W, CARD_Y0, CARD_H, CARD_G = 50, 860, 330, 112, 18
COLS = [980, 1580, 2180]                                    # score columns, left edges
COL_W = 570
ROW0, RH = 500, 88
STEPS = ["dense (meaning)", "keyword (BM25)", "fused (RRF)"]


def query_box(c, x0=50, y0=150, w=1700):
    rbox(c, x0, y0, w, 96, ec=BLUE, fc=tint(BLUE, 0.10), lw=3.6, r=14)
    txt(c, x0 + 28, y0 + 48, "query", fs=22, ha="left", color=MUTED)
    txt(c, x0 + 150, y0 + 48, QUERY, fs=27, ha="left")


def chunk_cards(c, hot=None):
    txt(c, CARD_X, CARD_Y0 - 34, "the six chunks of the climate plan", fs=22, ha="left", color=MUTED)
    for i, (cid, page, text, _) in enumerate(CHUNKS):
        y = CARD_Y0 + i * (CARD_H + CARD_G)
        ans = i == ANS
        rbox(c, CARD_X, y, CARD_W, CARD_H, ec=INK if ans else "#9a9a9a", fc="white", lw=3.6 if ans else 2.2, r=12)
        txt(c, CARD_X + 20, y + CARD_H / 2, cid, fs=24, ha="left", fam=BF if ans else "cmr10")
        txt(c, CARD_X + 92, y + CARD_H / 2 + 1, text, fs=21, ha="left", linespacing=1.3)
    y = CARD_Y0 + ANS * (CARD_H + CARD_G)
    txt(c, CARD_X + 92, y + CARD_H + 32, "the answer to the query", fs=21, ha="left", color=INK, fam=BF)


def column(c, k, title, sub, scores, order, fmt, on=True, missing=()):
    x = COLS[k]
    ec = "#8a8a8a" if on else "#e2e2e2"
    rbox(c, x, 300, COL_W, 720, ec=ec, fc="white", lw=3, r=20, z=1)
    txt(c, x + COL_W / 2, 350, title, fs=28, color=INK if on else GHOST)
    txt(c, x + COL_W / 2, 400, sub, fs=20, color=MUTED if on else GHOST)
    if not on:
        return {}
    smax = max(scores.max(), 1e-9)
    L = 300
    xb = x + 100
    ypos = {}
    for r, i in enumerate(order):
        y = ROW0 + r * RH
        ypos[i] = y
        hit = r < K
        ans = i == ANS
        absent = i in missing
        col = OCHRE if hit else "#d4d4d4"
        txt(c, xb - 14, y, IDS[i], fs=24, ha="right", fam=BF if ans else "cmr10", color=INK if ans or hit else "#666666")
        if scores[i] > 0:
            c.ax.add_patch(Rectangle((xb, y - 17), L * scores[i] / smax, 34, fc=col, ec=INK if ans else "none",
                                     lw=2.6, zorder=3))
        v = "no hit" if absent else fmt.format(scores[i])
        txt(c, xb + L * max(scores[i], 0) / smax + 14, y, v, fs=20, ha="left",
            color=INK if ans or hit else "#8a8a8a")
    yk = ROW0 + (K - 0.5) * RH
    c.ax.plot([x + 20, x + COL_W - 20], [yk, yk], color=OCHRE, lw=2.4, ls=(0, (6, 4)), zorder=4)
    txt(c, x + COL_W - 30, yk, f"top {K}", fs=20, ha="right", color=OCHRE, bbox=dict(fc="white", ec="none", pad=2))
    return ypos


def draw_main(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 50, 70, "hybrid retrieval: dense finds the meaning, keywords find the name", fs=32, ha="left")
    query_box(c)
    chunk_cards(c)
    specs = [("dense", r"cosine $q \cdot c$", DENSE, R_DENSE, "{:.2f}", ()),
             ("keyword: BM25", "exact word matches", BM25, list(np.argsort(-BM25, kind="stable")),
              "{:.2f}", tuple(i for i in range(N) if BM25[i] == 0)),
             ("fused", r"$\Sigma\ 1 / (60 + \mathrm{rank})$", RRF, R_FUSED, "{:.4f}", ())]
    ys = []
    for k, (t, s, sc, order, fmt, miss) in enumerate(specs):
        ys.append(column(c, k, t, s, sc, order, fmt, on=f >= k + 1, missing=miss))
    # the answer's path across the columns
    for k in range(min(f, 3) - 1):
        y0, y1 = ys[k][ANS], ys[k + 1][ANS]
        x0 = COLS[k] + COL_W - 6
        x1 = COLS[k + 1] + 6
        c.ax.plot([x0, x1], [y0, y1], color=INK, lw=2.8, ls=(0, (2, 2)), zorder=5)
    notes = {1: "c6 holds the answer but ranks 3rd: one rare word barely moves the query vector",
             2: r"BM25 counts exact words: only c6 contains $\mathit{mangrove}$, the rest score 0",
             3: "fused: c6 first, and c5, found by meaning, stays in the top 2"}
    txt(c, COLS[0], 1110, notes[f], fs=24, ha="left", color=INK)
    progress(c, f - 1, STEPS, CW, CH, w=520, fs=FS_MIN)
    return c


# ---------------------------------------------------------------- alt: the two mechanisms
PX, PY, R = 560, 700, 300


def polar(r, deg):
    a = np.deg2rad(deg)
    return PX + r * np.cos(a), PY - r * np.sin(a)


def draw_alt(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 50, 70, "two ways to score a chunk against the query", fs=32, ha="left")
    query_box(c, w=1700)
    # ---- dense: angle in the embedding space
    txt(c, PX, 300, "dense: the angle between vectors", fs=27, color=INK)
    top = list(R_DENSE[:K])
    a_lo = min(CHUNKS[i][3] for i in top) - 4
    a_hi = max(CHUNKS[i][3] for i in top) + 4
    c.ax.add_patch(Wedge((PX, PY), R + 20, -a_hi, -a_lo, fc=tint(OCHRE, 0.12), ec="none", zorder=0))
    c.ax.add_patch(Circle((PX, PY), R, fc="none", ec="#dddddd", lw=2, ls=(0, (4, 4)), zorder=1))
    for i, (cid, _p, _t, deg) in enumerate(CHUNKS):
        p = polar(R, deg)
        hit = i in top
        col = OCHRE if hit else tint(OCHRE, 0.5)
        c.ax.plot([PX, p[0]], [PY, p[1]], color=col, lw=4.4 if hit else 2.4, zorder=3, solid_capstyle="round")
        c.ax.add_patch(Circle(p, 13 if hit else 10, fc=col, ec="white", lw=1.5, zorder=4))
        lab = rag.LBL.get(i, deg)
        txt(c, *polar(R + 50, lab), cid, fs=24, fam=BF if i == ANS or hit else "cmr10",
            color=INK if i == ANS or hit else "#777777")
    arr(c, (PX, PY), polar(R, Q_DEG), color=BLUE, lw=5.2, head=34, z=5)
    txt(c, *polar(R + 50, Q_DEG), r"$q$", fs=32, color=BLUE)
    yy = PY + R + 95
    for r_, i in enumerate(R_DENSE[:3]):
        txt(c, PX - 200 + r_ * 210, yy, f"{IDS[i]}  {DENSE[i]:.2f}", fs=23,
            fam=BF if i == ANS else "cmr10", color=OCHRE if r_ < K else INK)
    txt(c, PX, yy + 55, "c6 is 3rd: outside the top 2", fs=22, color=MUTED)
    # ---- keyword: query word x chunk counts
    if f >= 2:
        x0, y0 = 1290, 300
        cw_, rh = 230, 70
        xt = x0 + 120
        txt(c, xt + (len(QW) * cw_ + 200) / 2, y0, "keyword: exact words only", fs=27)
        yh = y0 + 90
        for j, w in enumerate(QW):
            txt(c, xt + j * cw_ + cw_ / 2, yh, w, fs=21, fam=TT)
            txt(c, xt + j * cw_ + cw_ / 2, yh + 42, f"in {DF[w]} chunk" + ("" if DF[w] == 1 else "s"), fs=19,
                color=MUTED)
        txt(c, xt + len(QW) * cw_ + 110, yh, "BM25", fs=23, fam=BF)
        for i in range(N):
            y = yh + 110 + i * rh
            ans = i == ANS
            txt(c, xt - 30, y, IDS[i], fs=24, ha="right", fam=BF if ans else "cmr10")
            for j in range(len(QW)):
                n = TF[i, j]
                fc = tint(OCHRE, 0.55) if n else "#f3f3f3"
                c.ax.add_patch(Rectangle((xt + j * cw_ + 6, y - rh / 2 + 6), cw_ - 12, rh - 12, fc=fc, ec="none",
                                         zorder=2))
                txt(c, xt + j * cw_ + cw_ / 2, y, f"{n}", fs=23, color=INK if n else "#b0b0b0")
            txt(c, xt + len(QW) * cw_ + 110, y, f"{BM25[i]:.2f}", fs=23, color=INK if ans else "#9a9a9a",
                fam=BF if ans else "cmr10")
        yb = yh + 110 + N * rh + 10
        txt(c, xt, yb, "counts of each query word in each chunk", fs=21, ha="left", color=MUTED)
        txt(c, xt, yb + 50, r"only c6 has $\mathit{mangrove}$ (from $\mathit{mangroves}$: plural stripped)", fs=21,
            ha="left", color=MUTED)
    progress(c, f - 1, ["dense", "keyword"], CW, CH, w=520, fs=FS_MIN)
    return c


if __name__ == "__main__":
    render(NAME, draw_main, [1, 2, 3], [2800, 2800, 3200], hold=5000)
    render(NAME + "-alt", draw_alt, [1, 2], [3000, 3000], hold=5000)
    np.set_printoptions(precision=3, suppress=True)
    print("query words", QW, "idf", {w: round(v, 2) for w, v in IDF.items()})
    print("dense", DENSE, "\nbm25 ", BM25, "\nrrf  ", RRF)
    print("ranks dense", [IDS[i] for i in R_DENSE], "bm25", [IDS[i] for i in R_BM], "fused",
          [IDS[i] for i in R_FUSED])
