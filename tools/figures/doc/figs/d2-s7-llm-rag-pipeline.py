"""S7 LLMs: retrieval-augmented generation (RAG), step by step, and what it does not fix.

One climate plan is cut into six chunks. Each chunk is embedded as a vector; here in 2-D and of length 1,
so the dot product q . c IS the cosine similarity (real embeddings have hundreds of dimensions; the angles
are hand-placed, the scores are computed from them). The question is embedded into the same space, the
k = 2 chunks with the largest q . c are retrieved, pasted into the context window, and the model answers
from them with a citation. Its weights never change.

Frames 7-8 (what RAG does not fix): "Is the 45% cut conditional?" lands next to the chunks that share its
words (c1, c2); the chunk that answers it (c4, "depends on international finance") scores low and is never
retrieved, so the model gives a fluent, cited, wrong answer.

Colours: the embeddings (query q, chunk vectors c) and the cosine bars are data, so greyscale (q ink, retrieved
chunks darker); the question's text BLUE; retrieved chunks' text OCHRE; the model TEAL; produced text
OCHRE-edged, as in the generation loop.

Outputs: d2-s7-llm-rag-pipeline-1.png ... -8.png, .gif, and the static .png/.svg (= frame 6, the success)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Circle, Rectangle
from d2_s9_frames import render_cropped
from d2_s7_llm_common import (Canvas, OUT, INK, MUTED, OCHRE, BLUE, TEAL, GHOST, DARK, BF, TT, txt, rbox, model_box, arr,
                              progress, render, tint)

NAME = "d2-s7-llm-rag-pipeline"
# (id, page, text with line break, angle of its 2-D embedding in degrees)
CHUNKS = [
    ("c1", 4, "We commit to a 45% cut in\nemissions by 2030.", 45),
    ("c2", 9, "Emissions fell 12% between\n2010 and 2020.", 52),
    ("c3", 22, "A carbon tax rises to 60 euros\na tonne by 2028.", 10),
    ("c4", 31, "Half of the reduction depends\non international finance.", -40),
    ("c5", 40, "Coastal defences will be raised\nalong the delta.", 140),
    ("c6", 41, "Mangroves will be restored on\n3,000 ha of coastline.", 163),
]
QUERIES = [("Does the plan mention\ncoastal adaptation?", 150),
           ("Is the 45% cut\nconditional?", 35)]
ANSWERS = ["Yes: coastal defences along the\ndelta [c5] and mangrove restoration\non 3,000 ha of coastline [c6].",
           "No. The plan commits to a firm\n45% cut in emissions by 2030 [c1]."]
K = 2
# data passing through the network (the embeddings q, c and their cosine scores) is greyscale (Henry, 2026-11-25);
# OCHRE stays for retrieved text (a concept), BLUE for the question's text
VEC_HIT, VEC_OTHER = "#8c8c8c", "#d2d2d2"     # softer (Henry: suggestive, not literal)
SCORE_HIT, SCORE_OTHER = "#8c8c8c", "#e0e0e0"


def unit(deg):
    a = np.deg2rad(deg)
    return np.array([np.cos(a), np.sin(a)])


C = np.array([unit(a) for *_, a in CHUNKS])                # 6 x 2, rows of length 1
Qv = np.array([unit(a) for _, a in QUERIES])               # 2 x 2
S = Qv @ C.T                                               # 2 x 6: q . c = cosine, since |q| = |c| = 1
TOP = [list(np.argsort(-s)[:K]) for s in S]
assert TOP[0] == [4, 5] and TOP[1] == [0, 1] and 3 not in TOP[1]

CW, CH = 2900, 1560
AX0, AW = 50, 800                    # column A: document and chunks
CY0, CHH, CGAP = 260, 140, 24
PX, PY, R = 1330, 545, 270           # column B: the embedding space
BX0, BX1 = 950, 1730
RX0, RX1 = 1880, 2850                # column C: context, model, answer
SY0, SRH, ZX, HALF = 1000, 50, 1310, 200    # similarity list
LBL = {0: 42, 1: 60, 4: 133, 5: 170}       # label angles nudged apart where chunks sit close together
STEPS = ["chunk", "embed", "embed question", "retrieve", "paste", "answer", "miss", "wrong answer"]


def card_y(i):
    return CY0 + i * (CHH + CGAP)


def polar(r, deg):
    a = np.deg2rad(deg)
    return PX + r * np.cos(a), PY - r * np.sin(a)          # y grows downward


def draw(f):
    """f = frame 1..8."""
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    qi = 0 if f <= 6 else 1
    top = TOP[qi] if f >= 4 else []
    answer_chunk = 3 if qi == 1 else None

    # ---------------- column A: one document, six chunks
    dx0, dy0 = AX0 + 60, 50
    rbox(c, dx0, dy0, 240, 130, ec=INK, fc="white", lw=3.4, r=12)
    for k in range(4):                                       # page lines
        c.ax.plot([dx0 + 34, dx0 + 206 - 50 * (k == 3)], [dy0 + 34 + 21 * k] * 2, color="#bbbbbb", lw=4,
                  solid_capstyle="round", zorder=4)
    txt(c, dx0 + 280, dy0 + 48, "one climate plan", fs=24, ha="left")
    txt(c, dx0 + 280, dy0 + 92, "60 pages", fs=21, ha="left", color=MUTED)
    arr(c, (dx0 + 120, dy0 + 140), (dx0 + 120, CY0 - 12), color="#8a8a8a", lw=3.2, head=22)
    txt(c, dx0 + 142, (dy0 + 140 + CY0) / 2, "cut into chunks", fs=20, color=MUTED, ha="left")
    for i, (cid, page, text, _) in enumerate(CHUNKS):
        y = card_y(i)
        hit = i in top
        miss = answer_chunk == i and f >= 7
        ec = OCHRE if hit else (INK if miss else "#9a9a9a")
        fc = tint(OCHRE, 0.16) if hit else "white"
        rbox(c, AX0, y, AW, CHH, ec=ec, fc=fc, lw=4.2 if hit or miss else 2.4, r=12,
             ls=(0, (5, 3)) if miss else "-")
        txt(c, AX0 + 22, y + CHH / 2 - 8, cid, fs=24, ha="left", fam=BF)
        txt(c, AX0 + 22, y + CHH / 2 + 30, f"p. {page}", fs=17, ha="left", color=MUTED)
        txt(c, AX0 + 118, y + CHH / 2 + 2, text, fs=21, ha="left", linespacing=1.35)

    # ---------------- column B: the embedding space
    if f >= 2:
        arr(c, (AX0 + AW + 12, PY + 40), (BX0 + 40, PY + 40), color="#8a8a8a", lw=3.2, head=22)
        txt(c, (AX0 + AW + BX0 + 40) / 2, PY + 2, "embed", fs=20, color=MUTED)
        c.ax.add_patch(Circle((PX, PY), R, fc="none", ec="#dddddd", lw=2, ls=(0, (4, 4)), zorder=1))
        c.ax.plot([PX - R - 30, PX + R + 30], [PY, PY], color="#e4e4e4", lw=1.6, zorder=1)
        c.ax.plot([PX, PX], [PY - R - 30, PY + R + 30], color="#e4e4e4", lw=1.6, zorder=1)
        for i, (cid, *_rest) in enumerate(CHUNKS):
            p = polar(R, CHUNKS[i][3])
            hit = i in top
            miss = answer_chunk == i and f >= 7
            col = VEC_HIT if hit else VEC_OTHER              # embeddings are data: greyscale
            c.ax.plot([PX, p[0]], [PY, p[1]], color=col, lw=4.4 if hit else 2.2, zorder=3, solid_capstyle="round")
            c.ax.add_patch(Circle(p, 13 if hit else 10, fc=col, ec="white", lw=1.5, zorder=4))
            txt(c, *polar(R + 46, LBL.get(i, CHUNKS[i][3])), cid, fs=23, fam=BF if hit or miss else "cmr10",
                color=INK if hit or miss else "#777777")
    if f >= 3:
        qtext, qdeg = QUERIES[qi]
        rbox(c, BX0 + 110, 45, BX1 - BX0 - 220, 120, ec=BLUE, fc=tint(BLUE, 0.10), lw=3.6, r=14)
        txt(c, (BX0 + BX1) / 2, 105, qtext, fs=23, linespacing=1.3)
        if qi == 1:                                          # the first question, faded
            arr(c, (PX, PY), polar(R, QUERIES[0][1]), color=VEC_OTHER, lw=3, head=22, z=4)
        arr(c, (PX, PY), polar(R, qdeg), color=INK, lw=5.2, head=34, z=5)
        txt(c, *polar(R + 46, qdeg), r"$q$", fs=32, color=INK)

    # ---------------- similarity list under the plot
    if f >= 4:
        txt(c, (BX0 + BX1) / 2, SY0 - 56, r"cosine similarity $q \cdot c$", fs=22)
        order = np.argsort(-S[qi])
        c.ax.plot([ZX, ZX], [SY0 - 24, SY0 + 5 * SRH + 22], color="#9a9a9a", lw=1.6, zorder=2)
        for r_, i in enumerate(order):
            yy = SY0 + r_ * SRH
            s_ = S[qi, i]
            hit = i in top
            miss = answer_chunk == i
            col = SCORE_HIT if hit else SCORE_OTHER                # the scores are data: greyscale
            x_a, x_b = sorted([ZX, ZX + HALF * s_])
            c.ax.add_patch(Rectangle((x_a, yy - 14), max(x_b - x_a, 2), 28, fc=col, ec="none", zorder=3))
            txt(c, ZX - HALF - 26, yy, CHUNKS[i][0], fs=21, ha="right",
                fam=BF if hit or miss else "cmr10", color=INK if hit or miss else "#777777")
            txt(c, ZX + HALF + 22, yy, f"${s_:.2f}$", fs=20, ha="left", color=INK if hit or miss else "#8a8a8a")
            if miss:
                txt(c, ZX + HALF + 110, yy, "the answer", fs=19, ha="left", color=INK)
        yk = SY0 + (K - 0.5) * SRH
        c.ax.plot([ZX - HALF - 80, ZX + HALF + 100], [yk, yk], color=OCHRE, lw=2.2, ls=(0, (5, 3)), zorder=2)
        txt(c, ZX - HALF - 90, yk, f"top {K}", fs=19, ha="right", color=OCHRE)

    # ---------------- column C: the context window, the model, the answer
    if f >= 5:
        y = 45
        txt(c, RX0, y, "context window", fs=23, ha="left", va="top", color=MUTED)
        y += 50
        segs = [("Answer only from the sources below. If they do not contain the answer, say so.", "#9a9a9a",
                 "white")]
        for i in TOP[qi]:
            cid, page, text, _ = CHUNKS[i]
            segs.append((f"[{cid}, p. {page}] " + text.replace("\n", " "), OCHRE, tint(OCHRE, 0.16)))
        segs.append(("Q: " + QUERIES[qi][0].replace("\n", " "), BLUE, tint(BLUE, 0.10)))
        src_mid = []
        for s_, ec, fc in segs:
            s_ = wrap_tt(s_, 37)
            n = s_.count("\n") + 1
            h = 26 + n * 33
            rbox(c, RX0, y, RX1 - RX0, h, ec=ec, fc=fc, lw=2.8, r=10)
            txt(c, RX0 + 22, y + h / 2 + 1, s_, fs=18, ha="left", fam=TT, linespacing=1.3)
            if ec == OCHRE:
                src_mid.append(y + h / 2)
            y += h + 12
        ctx_bottom = y
        # paste: from the top-k rows of the list, over and up into the sources
        ya, xv = SY0 + (K - 1) * SRH / 2, 1800
        yb = (src_mid[0] + src_mid[-1]) / 2
        c.ax.plot([ZX + HALF + 108, xv, xv], [ya, ya, yb], color=OCHRE, lw=3.4, zorder=2, solid_joinstyle="miter")
        arr(c, (xv - 1, yb), (RX0 - 10, yb), color=OCHRE, lw=3.4, head=24)
        txt(c, xv - 18, (ya + yb) / 2, "paste in", fs=20, color=MUTED, rotation=90)
    if f in (6, 8):
        my = ctx_bottom + 60
        arr(c, ((RX0 + RX1) / 2, ctx_bottom - 4), ((RX0 + RX1) / 2, my - 6), color="#8a8a8a", lw=3.2, head=22)
        model_box(c, RX0 + 140, my, RX1 - RX0 - 280, 220, label="model", sub="weights unchanged", fs=32)
        ay = my + 220 + 70
        arr(c, ((RX0 + RX1) / 2, my + 226), ((RX0 + RX1) / 2, ay - 8), color=TEAL, lw=4.2, head=28)
        a_ = ANSWERS[qi]
        n = a_.count("\n") + 1
        h = 40 + n * 44
        rbox(c, RX0, ay, RX1 - RX0, h, ec=OCHRE, fc=tint(OCHRE, 0.16), lw=3.6, r=12)
        txt(c, RX0 + 24, ay + h / 2, a_, fs=22, ha="left", linespacing=1.45)

    return c


def wrap_tt(s, n):
    """Greedy word wrap at n characters (typewriter text), keeping explicit line breaks."""
    out = []
    for para in s.split("\n"):
        line = ""
        for w in para.split(" "):
            if line and len(line) + 1 + len(w) > n:
                out.append(line)
                line = w
            else:
                line = (line + " " + w) if line else w
        out.append(line)
    return "\n".join(out)


if __name__ == "__main__":
    # notes, the step strip and the 2-of-hundreds-of-dimensions key are slide text (Henry, 2026-11-23)
    crops = render_cropped(NAME, draw, list(range(1, 9)), [1900, 1900, 1900, 2400, 2200, 3400, 2600, 2600],
                           hold=5000)
    crops[5].save(f"{OUT}/{NAME}.png", dpi=(250, 250))   # the static picture is the working pipeline
    np.set_printoptions(precision=2, suppress=True)
    print("q1 . c =", S[0], "top", TOP[0], "\nq2 . c =", S[1], "top", TOP[1])
