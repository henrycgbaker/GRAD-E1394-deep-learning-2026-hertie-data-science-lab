"""d2-s7-text-embeddings: a pretrained encoder without its head, as a source of one vector per text.
Left panel (the same in every frame): the body's output X_N for "patients wait for surgery" in a padded batch,
its attention mask, and the mean over the real rows (padding ignored) = the text vector. Right panel, per frame:
  -1  the pooling alone
  -2  eight short policy texts (4 migration, 4 health) as points: a 2-D PCA view of their 768-d text vectors, the
      pooled text ringed; a small cosine table (one close pair, one far pair)
  -3  a small head on top for labels: W (d x C) new and random, trained on your labels; frozen body (train W only)
      vs fine-tuned body (train everything)
  -4  why raw BERT vectors are a weak start: the cosine of every pair, computed, sits in a narrow band; a
      sentence-embedding model (trained so similar texts are close) spreads them out (SCHEMATIC, labelled so)
  -alt   the 8 x 8 cosine matrix of the same texts as a heat map (computed)
  -alt2  search: a query, the texts ranked by cosine to it (computed)
Numbers: bert-base-uncased (cached locally, HF_HUB_OFFLINE=1), last hidden state, mean over the tokens whose
attention_mask is 1 ([CLS] and [SEP] included), all 8 texts in one padded batch (the query in a batch with them).
X_N shows the first 6 of 768 columns rounded to 1 decimal; the pooled row is the mean of those shown numbers.
PCA on the 8 centred text vectors (PC 1 flipped so health sits on the left). Cosines on the full 768-d vectors.
Frame 3's probabilities: logistic regression (scikit-learn defaults) on the frozen vectors of the 7 other texts,
applied to "patients wait for surgery" (leave one out). The texts were picked from a pool of 20 for a clean 2-D view;
raw BERT does not separate topics this well in general (that is frame 4's point).
Run with --recompute to redo the model computation and print the constants below (needs the cached model).
Colours: data grey, head W ochre, migration teal, health terracotta (topic colours, used only here)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle, Arc
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_HEAD, TEAL, TERRA, tint, W, T, rbox, arr, line,
                          cells, outline, snap, write_gif, num)

SENTS = ["the asylum law was tightened", "border controls on migrants were extended",
         "the government tightened migration rules", "deportations of migrants rose",
         "patients wait for surgery", "hospitals report longer waiting times",
         "patients pay less for prescriptions", "doctors warn about rising obesity"]
SHORT = ["asylum law tightened", "border controls", "migration rules", "deportations rose",
         "wait for surgery", "waiting times", "prescriptions", "obesity"]
TOPIC = [0, 0, 0, 0, 1, 1, 1, 1]                       # 0 migration, 1 health
QUERY = "how long do people wait for an operation"
K = 4                                                  # the text pooled in the left panel
TOKS = ["[CLS]", "patients", "wait", "for", "surgery", "[SEP]", "[PAD]", "[PAD]"]
MASK = [1, 1, 1, 1, 1, 1, 0, 0]
ROWS = np.array([[0.1, 0.2, 0.2, -0.3, 0.1, -0.1], [-0.1, -0.2, -0.1, -0.2, 0.4, 0.2],
                 [0.8, 0.1, 0.5, -0.1, 0.6, -0.1], [0.1, -0.6, 0.3, -0.1, 0.5, 0.4],
                 [0.2, 0.0, 0.0, -0.6, 0.9, 0.5], [0.9, 0.1, -0.3, 0.6, -0.3, -0.5],
                 [0.3, -0.1, 0.2, 0.0, 0.3, 0.0], [0.1, -0.3, 0.1, -0.1, 0.3, 0.0]])
COS = np.array([[1.00, 0.78, 0.82, 0.78, 0.60, 0.58, 0.61, 0.66], [0.78, 1.00, 0.82, 0.78, 0.55, 0.61, 0.60, 0.62],
                [0.82, 0.82, 1.00, 0.77, 0.60, 0.64, 0.63, 0.68], [0.78, 0.78, 0.77, 1.00, 0.59, 0.62, 0.61, 0.69],
                [0.60, 0.55, 0.60, 0.59, 1.00, 0.76, 0.75, 0.71], [0.58, 0.61, 0.64, 0.62, 0.76, 1.00, 0.80, 0.74],
                [0.61, 0.60, 0.63, 0.61, 0.75, 0.80, 1.00, 0.72], [0.66, 0.62, 0.68, 0.69, 0.71, 0.74, 0.72, 1.00]])
PCA = np.array([[-2.81, 0.39], [-3.61, 2.29], [-2.30, 1.11], [-3.24, -2.99],
                [3.55, 0.24], [3.33, 0.61], [3.35, 1.38], [1.73, -3.03]])
LOO_P = [0.11, 0.89]                                   # P(migration), P(health) for "patients wait for surgery"
QCOS = [0.56, 0.52, 0.54, 0.55, 0.70, 0.69, 0.63, 0.64]
NBODY = 109_482_240                                    # parameters of bert-base-uncased (BertModel, incl. pooler)
C = 2
NHEAD = 768 * C + C                                    # 1,538
POOL = np.round(ROWS[np.array(MASK) == 1].mean(0), 2) + 0.0
TOPIC_COL = [TEAL, TERRA]
TOPIC_NAME = ["migration", "health"]
CLOSE, FAR = (0, 2), (1, 4)

CW, CH = 2600, 1200
FS_MIN = 24                                            # >= CW / 110
NC = 4                                                 # columns of X_N shown
XTOK, XMASK, X0, Y0, SX, SY = 290, 352, 420, 255, 160, 64
YP = 915                                               # pooled row (top edge)
GRAD = "#555555"
CAPS = ["pool: average the rows of the real tokens into one vector per text",
        "similar texts get nearby vectors: eight texts, BERT, mean-pooled",
        "or put a small head on top and train it on your labels",
        "raw BERT: every pair looks alike; a sentence-embedding model spreads them out"]


def tok(w):
    return W(w.replace("[", "{[}").replace("]", "{]}")) if w.startswith("[") else rf"$\mathit{{{w}}}$"


def it(s):
    return rf"$\mathit{{{s.replace(' ', chr(92) + ' ')}}}$"


def grey(v, vmax):
    g = int(236 - 60 * min(1, abs(v) / vmax))
    return "#%02x%02x%02x" % (g, g, g)


def left_panel(c):
    n = len(TOKS)
    xm = X0 + NC * SX / 2
    c.text(xm, 150, r"$X_N$" + W(", output of the body"), fs=30)
    c.text(xm, 207, W(f"first {NC} of 768 columns"), fs=FS_MIN, color=MUTED)
    c.text(XMASK, 222, W("mask"), fs=FS_MIN, color=MUTED)
    for i in range(n):
        y = Y0 + (i + .5) * SY
        pad = MASK[i] == 0
        c.text(XTOK, y, tok(TOKS[i]), fs=26, ha="right", color="#9a9a9a" if pad else INK)
        c.text(XMASK, y, rf"${MASK[i]}$", fs=26, color=INK)
        for j in range(NC):
            x = X0 + j * SX
            if pad:
                c.ax.add_patch(Rectangle((x, Y0 + i * SY), SX, SY, fc="#f3f3f3", ec="#c4c4c4", lw=0, hatch="//",
                                         zorder=2))
                c.ax.add_patch(Rectangle((x, Y0 + i * SY), SX, SY, fc="none", ec="white", lw=2.5, zorder=3))
                c.text(x + SX / 2, y, num(ROWS[i, j], 1), fs=FS_MIN, color="#b0b0b0", z=6)
            else:
                c.ax.add_patch(Rectangle((x, Y0 + i * SY), SX, SY, fc=grey(ROWS[i, j], .9), ec="white", lw=2.5,
                                         zorder=2))
                c.text(x + SX / 2, y, num(ROWS[i, j], 1), fs=FS_MIN, z=6)
        c.text(X0 + NC * SX + 34, y, r"$\cdots$", fs=FS_MIN, color=MUTED)
    yb = Y0 + n * SY
    xa = X0 + 2 * SX
    arr(c, (xa, yb + 14), (xa, YP - 14), color="#6a6a6a", lw=3.6, head=24)
    c.text(xa - 24, (yb + YP) / 2, W("average of the real rows"), fs=FS_MIN, color=DARK, ha="right")
    for j in range(NC):
        c.ax.add_patch(Rectangle((X0 + j * SX, YP), SX, SY, fc=grey(POOL[j], .5), ec="white", lw=2.5, zorder=2))
        c.text(X0 + (j + .5) * SX, YP + SY / 2, num(POOL[j], 2), fs=FS_MIN, z=6)
    outline(c, X0, YP, 1, NC, SX, Sy=SY, color=INK, lw=3.6)
    c.text(X0 + NC * SX + 34, YP + SY / 2, r"$\cdots$", fs=FS_MIN, color=MUTED)
    c.text(xm, YP + SY + 44, W("one vector per text, ") + r"$1 \times 768$", fs=27)


VEC_END = (X0 + NC * SX + 70, YP + SY / 2)            # where the dashed arrows to the right panel start

# ---------------------------------------------------------------- right panel: the map
MX0, MX1, MY0, MY1 = 1200, 2560, 200, 840


def mpos(i):
    x, y = -PCA[i, 0], PCA[i, 1]                       # health on the left, next to the pooled vector
    return 1880 + 150 * x, 522 - 98 * (y + 0.37)


# label placement: (dx, dy, ha)
LAB = {0: (-34, 0, "right"), 1: (-34, 0, "right"), 2: (-34, 0, "right"), 3: (-34, 0, "right"),
       4: (30, 64, "left"), 5: (34, 0, "left"), 6: (34, 0, "left"), 7: (34, 0, "left")}


def map_panel(c):
    c.ax.add_patch(Rectangle((MX0, MY0), MX1 - MX0, MY1 - MY0, fc="#fbfbfb", ec="#d0d0d0", lw=2, zorder=0))
    c.text((MX0 + MX1) / 2, MY1 + 34, W("2-D view (PCA) of the 768-d text vectors"), fs=FS_MIN, color=MUTED)
    c.text(1400, 165, rf"$\mathbf{{{TOPIC_NAME[1]}}}$", fs=28, color=TOPIC_COL[1])
    c.text(2380, 165, rf"$\mathbf{{{TOPIC_NAME[0]}}}$", fs=28, color=TOPIC_COL[0])
    for i in range(8):
        x, y = mpos(i)
        c.ax.add_patch(Circle((x, y), 17, fc=TOPIC_COL[TOPIC[i]], ec="white", lw=2, zorder=6))
        if i == K:
            c.ax.add_patch(Circle((x, y), 32, fc="none", ec=INK, lw=3.6, zorder=7))
        dx, dy, ha = LAB[i]
        c.text(x + dx, y + dy, it(SHORT[i]), fs=FS_MIN, ha=ha, z=8)
    x, y = mpos(K)
    arr(c, VEC_END, (x - 34, y + 14), color="#8a8a8a", lw=3, head=22, rad=-0.25, ls=(0, (6, 4)))
    # cosine table
    c.text(2160, 940, W("cosine"), fs=FS_MIN, color=MUTED)
    for r, ((a, b), lab) in enumerate(((CLOSE, "same topic"), (FAR, "other topic"))):
        y = 1000 + r * 76
        c.text(1650, y, it(SHORT[a]), fs=FS_MIN, ha="right", color=TOPIC_COL[TOPIC[a]])
        c.text(1688, y, r"$\leftrightarrow$", fs=FS_MIN, color=DARK)
        c.text(1735, y, it(SHORT[b]), fs=FS_MIN, ha="left", color=TOPIC_COL[TOPIC[b]])
        c.ax.add_patch(Rectangle((2100, y - 28), 120, 56, fc=DATA, ec="white", lw=2, zorder=3))
        c.text(2160, y, num(COS[a, b], 2), fs=26, z=6)
        c.text(2245, y, W(lab), fs=FS_MIN, color=MUTED, ha="left")


# ---------------------------------------------------------------- right panel: a head on top
def lock(c, x, y, s=1.0, col="#555555"):
    c.ax.add_patch(Arc((x, y - 16 * s), 28 * s, 44 * s, theta1=180, theta2=360, ec=col, lw=4.4, zorder=9))
    c.ax.add_patch(Rectangle((x - 22 * s, y - 16 * s), 44 * s, 34 * s, fc=col, ec=col, lw=1, zorder=9))


def head_panel(c):
    yc = 340
    xv = 1230
    for j in range(6):
        c.ax.add_patch(Rectangle((xv + j * 34, yc - 17), 34, 34, fc=grey(POOL[j % NC], .5), ec="white", lw=1.5,
                                 zorder=3))
    c.text(xv + 102, yc + 56, r"$1 \times 768$", fs=FS_MIN, color=MUTED)
    arr(c, VEC_END, (xv - 10, yc + 30), color="#8a8a8a", lw=3, head=22, rad=0.12, ls=(0, (6, 4)))
    c.text(xv + 250, yc, r"$\times$", fs=30, color=DARK)
    rng = np.random.default_rng(7)
    xw, s = 1520, 30
    cells(c, xw, yc - 4 * s, rng.uniform(-1, 1, (8, 2)), s, lambda i, j, v: tint(C_HEAD, .2 + .55 * abs(v)),
          ec="white", lw=1.2, numbers=False)
    outline(c, xw, yc - 4 * s, 8, 2, s, color=C_HEAD, lw=3)
    c.text(xw + s, yc - 4 * s - 40, r"$W$", fs=30, color=C_HEAD)
    c.text(xw + s, yc + 4 * s + 38, r"$768 \times 2$", fs=FS_MIN, color=MUTED)
    c.text(xw + s, yc + 4 * s + 82, W("new, random"), fs=FS_MIN, color=C_HEAD)
    arr(c, (xw + 2 * s + 26, yc), (1800, yc), color="#6a6a6a", lw=3.4, head=22)
    c.text(1705, yc - 38, W("softmax"), fs=FS_MIN, color=DARK)
    for r, t in enumerate((1, 0)):
        y = yc - 42 + r * 84
        c.text(2040, y, W(TOPIC_NAME[t]), fs=26, ha="right")
        p = LOO_P[t]
        c.ax.add_patch(Rectangle((2060, y - 22), 330 * p, 44, fc=tint(TOPIC_COL[t], .75), ec="none", zorder=3))
        c.text(2072 + 330 * p, y, num(p, 2), fs=26, ha="left")
    rows = [("frozen body: train only $W$", f"{NHEAD:,}".replace(",", "{,}") + r"\ \mathrm{parameters\ learn}", False),
            ("fine-tune: train the body too", r"109.5\mathrm{M} + 1{,}538\ \mathrm{parameters\ learn}", True)]
    for r, (lab, cnt, ft) in enumerate(rows):
        y = 700 + r * 250
        xb, xw2 = 1370, 1590
        rbox(c, xb, y, 180, 120, ec="#8a8a8a", fc=tint("#8a8a8a", .3) if ft else "#f4f4f4", lw=3.6, r=14)
        c.text(xb, y, W("body"), fs=27)
        if not ft:
            lock(c, xb + 66, y - 88, s=1.0)
        arr(c, (xb + 92, y), (xw2 - 52, y), color="#6a6a6a", lw=3, head=20)
        rbox(c, xw2, y, 100, 120, r"$W$", ec=C_HEAD, fc=tint(C_HEAD, .3), lw=3.6, r=14, fs=28)
        yg = y + 90
        x_end = xb - 90 if ft else xw2 - 40
        arr(c, (1695, yg), (x_end, yg), color=GRAD, lw=3, head=20, ls=(0, (5, 4)))
        c.text(1710, yg, W("gradient"), fs=FS_MIN, color=GRAD, ha="left")
        c.text(1710, y - 34, T(lab), fs=26, ha="left")
        c.text(1710, y + 22, "$" + cnt + "$", fs=FS_MIN, ha="left", color=MUTED)


# ---------------------------------------------------------------- right panel: raw BERT vs sentence embeddings
SX0, SX1 = 1280, 2480


def strip(c, y, same, diff, title, note, tag=None):
    X = lambda v: SX0 + (SX1 - SX0) * v                                       # noqa: E731
    line(c, (SX0, y), (SX1, y), color="#555555", lw=3)
    for v in (0, .25, .5, .75, 1):
        line(c, (X(v), y), (X(v), y + 14), color="#555555", lw=2.4)
        c.text(X(v), y + 46, rf"${v:g}$", fs=FS_MIN, color=MUTED)
    c.text(SX0 - 60, y - 290, title, fs=27, ha="left")
    c.text(SX0 - 60, y - 246, note, fs=FS_MIN, ha="left", color=MUTED)
    if tag:
        rbox(c, SX1 - 90, y - 280, 230, 58, W(tag), ec="#8a8a8a", fc="#f4f4f4", lw=2.6, r=12, fs=FS_MIN,
             color=DARK)
    stack, r = {}, 11
    for vals, filled in ((diff, False), (same, True)):
        for v in sorted(vals):
            b = int(round(v / .02))
            h = stack.get(b, 0)
            stack[b] = h + 1
            c.ax.add_patch(Circle((X(b * .02), y - 16 - h * (2 * r + 3)), r, fc="#4a4a4a" if filled else "white",
                                  ec="#4a4a4a", lw=2.4, zorder=5))
    return X


def compare_panel(c):
    iu = np.triu_indices(8, 1)
    t = np.array(TOPIC)
    same = [COS[i, j] for i, j in zip(*iu) if t[i] == t[j]]
    diff = [COS[i, j] for i, j in zip(*iu) if t[i] != t[j]]
    for k, (filled, lab) in enumerate(((True, "pair on the same topic"), (False, "pair on different topics"))):
        x = 1240 + k * 640
        c.ax.add_patch(Circle((x, 175), 13, fc="#4a4a4a" if filled else "white", ec="#4a4a4a", lw=2.4, zorder=5))
        c.text(x + 28, 175, W(lab), fs=FS_MIN, ha="left")
    X = strip(c, 560, same, diff, W("raw BERT, mean-pooled"), W("computed: cosine of all 28 pairs of the eight texts"))
    lo, hi = min(diff), max(same)
    yb = 560 + 92
    c.ax.plot([X(lo), X(lo), X(hi), X(hi)], [yb - 10, yb, yb, yb - 10], color=DARK, lw=2.6, zorder=4)
    c.text((X(lo) + X(hi)) / 2, yb + 34, T(f"every pair between ${lo:.2f}$ and ${hi:.2f}$"), fs=FS_MIN, color=DARK)
    rng = np.random.default_rng(11)                 # SCHEMATIC values for a model trained for similarity
    s_same = np.round(rng.uniform(.55, .85, len(same)), 2)
    s_diff = np.round(rng.uniform(.02, .28, len(diff)), 2)
    strip(c, 1060, s_same, s_diff, W("a sentence-embedding model"),
          W("trained so that similar texts are close"), tag="schematic")


def draw(k):
    c = Canvas(CW, CH)
    c.text(CW / 2, 70, T(CAPS[k]), fs=32)
    left_panel(c)
    if k == 1:
        map_panel(c)
    elif k == 2:
        head_panel(c)
    elif k == 3:
        compare_panel(c)
    return c


# ---------------------------------------------------------------- alternates
def alt_matrix():
    """The cosine matrix of the eight texts, computed: two blocks, but every cell is high."""
    c = Canvas(2100, 1420)
    S = 128
    x0, y0 = 780, 250
    lo = COS[np.triu_indices(8, 1)].min()
    cells(c, x0, y0, COS, S, lambda i, j, v: "#f2f2f2" if i == j else tint("#555555", .08 + .75 * (v - .5) / .35),
          fs=25, ec="white", lw=3, color=lambda i, j, v: "#a0a0a0" if i == j else ("white" if v > .72 else INK))
    for i in range(8):
        col = TOPIC_COL[TOPIC[i]]
        c.text(x0 - 24, y0 + (i + .5) * S, it(SHORT[i]), fs=26, ha="right", color=col)
        c.text(205, y0 + (i + .5) * S, rf"${i + 1}$", fs=24, color=MUTED, ha="right")
        c.text(x0 + (i + .5) * S, y0 - 32, rf"${i + 1}$", fs=24, color=col)
    outline(c, x0, y0, 4, 4, S, color=TEAL, lw=5)
    outline(c, x0 + 4 * S, y0 + 4 * S, 4, 4, S, color=TERRA, lw=5)
    c.text(1050, 75, T("eight policy texts, compared pair by pair"), fs=32)
    c.text(1050, 150, W("cosine of the BERT text vectors, mean-pooled, 768-d"), fs=25, color=MUTED)
    c.text(1050, y0 + 8 * S + 60, T(f"same topic (boxes) scores higher, yet unrelated texts still score ${lo:.2f}$ or more"),
           fs=25, color=DARK)
    return c


def alt_search():
    """Search: rank the eight texts by cosine to a query (computed)."""
    c = Canvas(2300, 1180)
    c.text(1150, 65, T("search: embed the query, rank the texts by cosine"), fs=32)
    rbox(c, 1150, 180, 1560, 92, ec="#555555", fc="#f4f4f4", lw=3.4, r=16)
    c.text(1150, 180, W("query: ") + it(QUERY), fs=29)
    order = np.argsort(QCOS)[::-1]
    xb, scale = 1310, 900
    for r, i in enumerate(order):
        y = 320 + r * 90
        c.text(60, y, rf"${r + 1}$", fs=26, color=MUTED, ha="left")
        c.text(120, y, it(SENTS[i]), fs=27, ha="left", color=TOPIC_COL[TOPIC[i]])
        v = QCOS[i]
        c.ax.add_patch(Rectangle((xb, y - 26), scale * v, 52, fc=tint(TOPIC_COL[TOPIC[i]], .7), ec="none", zorder=3))
        c.text(xb + scale * v + 14, y, num(v, 2), fs=26, ha="left")
    c.text(120, 320 + 8 * 90, W("cosine to the query, BERT mean-pooled: the right order, but close scores"), fs=25, color=MUTED, ha="left")
    return c


def recompute():
    """Redo the model computation (needs bert-base-uncased in the local Hugging Face cache) and print constants."""
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModel
    from sklearn.linear_model import LogisticRegression
    transformers.logging.set_verbosity_error()
    tk = AutoTokenizer.from_pretrained("bert-base-uncased")
    md = AutoModel.from_pretrained("bert-base-uncased").eval()

    def pooled(texts):
        b = tk(texts, padding=True, return_tensors="pt")
        with torch.no_grad():
            h = md(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        return b, h, ((h * m).sum(1) / m.sum(1)).double().numpy()

    b, h, V = pooled(SENTS)
    print("TOKS =", tk.convert_ids_to_tokens(b["input_ids"][K]))
    print("MASK =", b["attention_mask"][K].tolist())
    print("ROWS =", (np.round(h[K, :, :6].double().numpy(), 1) + 0.0).tolist())
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    print("COS =", np.round(Vn @ Vn.T, 2).tolist())
    vc = V - V.mean(0)
    _, s, Vt = np.linalg.svd(vc, full_matrices=False)
    P = vc @ Vt[:2].T
    P[:, 0] *= -1 if P[:4, 0].mean() > 0 else 1
    P[:, 1] *= -1 if P[:4, 1].mean() < 0 else 1
    print("PCA =", np.round(P, 2).tolist())
    y = np.array(TOPIC)
    tr = [i for i in range(8) if i != K]
    print("LOO_P =", np.round(LogisticRegression(max_iter=5000).fit(V[tr], y[tr]).predict_proba(V[K:K + 1])[0], 2))
    _, _, Vq = pooled(SENTS + [QUERY])
    qn = Vq[-1] / np.linalg.norm(Vq[-1])
    Vqn = Vq[:-1] / np.linalg.norm(Vq[:-1], axis=1, keepdims=True)
    print("QCOS =", np.round(Vqn @ qn, 2).tolist())
    print("NBODY =", sum(p.numel() for p in md.parameters()))


if __name__ == "__main__":
    if "--recompute" in sys.argv:
        recompute()
        sys.exit()
    name = "d2-s7-text-embeddings"
    frames, durs = [], []
    for k in range(4):
        frames.append(snap(draw(k), f"{name}-{k + 1}"))
        durs.append(3000 if k < 3 else 5000)
    draw(1).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    alt_matrix().save(f"{name}-alt", OUT)
    alt_search().save(f"{name}-alt2", OUT)
    print(name, len(frames), "frames + alt, alt2; pooled", POOL)
