"""d2-s7-head-patterns: what attention heads learn, on the BERT tokens of the running coreference sentence
"the court overturned the ban because it was unlawful" ([CLS] ... [SEP], 11 tokens). Queries are rows, keys columns,
weights in plum tints (0 white, 1 full plum), as in the S6 attention figures.

  d2-s7-head-patterns.png      CONSTRUCTED patterns (labelled so on the figure) of the four kinds of head reported for
                               trained encoders: previous token | [SEP] as a no-op | coreference (it -> ban) | diffuse.
                               Each row is built by hand (0.8 on the target, the rest spread evenly; the diffuse head is
                               a seeded Dirichlet draw) and rounded so it sums to 1.
  d2-s7-head-patterns-alt.png  REAL weights of bert-base-uncased on the same sentence: for each kind, the one head of
                               144 (12 layers x 12 heads, numbered from 1) that shows it most on this sentence:
                                 previous token  mean weight on the previous token     layer 4, head 6   (0.59)
                                 [SEP]           mean weight on [SEP]                  layer 10, head 10 (0.93)
                                 coreference     weight of "it" on "ban"               layer 9, head 11  (0.88)
                                 diffuse         highest mean row entropy              layer 1, head 1
                               Computed once with `--recompute` (needs the cached model; HF_HUB_OFFLINE=1) and written
                               below, rounded to 2 decimals, so the normal build does not need the model. Choosing the
                               best head of 144 on one sentence is a selection: the caption says so.
Serves S7 E "What the heads learn, and what they do not tell you".
C3 style (c3_style): each map is a grey C3 block of non-negative data (attention weights) with a plum glow (decision
1b); no colour key bar (C3: no in-figure keys); the it -> ban highlight boxes kept."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, C_A, tint, W, T, rows1, outline
from c3_style import block, glow

TOK = ["[CLS]", "the", "court", "overturned", "the", "ban", "because", "it", "was", "unlawful", "[SEP]"]
n = len(TOK)
IT, BAN, COURT, SEP, CLS = 7, 5, 2, 10, 0


def spread(row, rest):
    """Fill the zero entries of `row` evenly with what is left to make the row sum to 1."""
    free = row == 0
    row[free] = rest / free.sum()
    return row


def constructed():
    prev = np.zeros((n, n))
    sep = np.zeros((n, n))
    coref = np.zeros((n, n))
    for i in range(n):
        r = np.zeros(n)
        r[max(i - 1, 0)] = .8
        prev[i] = spread(r, .2)
        r = np.zeros(n)
        r[SEP], r[CLS] = (.9, 0.0) if i == SEP else (.8, .1)
        sep[i] = spread(r, 1 - r.sum())
        r = np.zeros(n)
        if i == IT:
            r[BAN], r[COURT] = .7, .1
        else:
            r[SEP] = .75
        coref[i] = spread(r, 1 - r.sum())
    diffuse = np.random.default_rng(7).dirichlet(np.full(n, 12.0), size=n)
    return [rows1(m) for m in (prev, sep, coref, diffuse)]


# ---- real bert-base-uncased weights (layer, head numbered from 1), written by --recompute
REAL_HEADS = [(4, 6), (10, 10), (9, 11), (1, 1)]
REAL = None  # filled below


def recompute():
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    m = AutoModel.from_pretrained("bert-base-uncased", output_attentions=True, attn_implementation="eager").eval()
    enc = tok("the court overturned the ban because it was unlawful", return_tensors="pt")
    assert tok.convert_ids_to_tokens(enc.input_ids[0]) == TOK
    with torch.no_grad():
        A = torch.stack(m(**enc).attentions)[:, 0].numpy()          # layers x heads x n x n
    prev = np.array([[np.mean([A[l, h, i, i - 1] for i in range(1, n - 1)]) for h in range(12)] for l in range(12)])
    scores = [prev, A[:, :, :, SEP].mean(-1), A[:, :, IT, BAN], -(A * np.log(A + 1e-12)).sum(-1).mean(-1)]
    heads = [tuple(int(v) + 1 for v in np.unravel_index(s.argmax(), s.shape)) for s in scores]
    print("REAL_HEADS =", heads)
    print("REAL_RAW = [")
    for (l, h) in heads:
        mat = np.round(A[l - 1, h - 1], 2)
        print("    [" + ",\n     ".join("[" + ", ".join(f"{v:.2f}" for v in row) + "]" for row in mat) + "],")
    print("]")


REAL_RAW = [
    [[0.75, 0.03, 0.02, 0.02, 0.03, 0.01, 0.02, 0.01, 0.02, 0.07, 0.03],
     [0.89, 0.04, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.07],
     [0.27, 0.69, 0.00, 0.01, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01],
     [0.93, 0.01, 0.03, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01],
     [0.02, 0.00, 0.00, 0.97, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
     [0.51, 0.00, 0.01, 0.05, 0.40, 0.01, 0.01, 0.00, 0.00, 0.00, 0.01],
     [0.59, 0.00, 0.00, 0.01, 0.02, 0.33, 0.02, 0.00, 0.00, 0.00, 0.03],
     [0.07, 0.00, 0.00, 0.00, 0.00, 0.00, 0.92, 0.00, 0.00, 0.00, 0.00],
     [0.06, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.90, 0.02, 0.00, 0.00],
     [0.75, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.20, 0.03, 0.01],
     [0.88, 0.01, 0.01, 0.01, 0.01, 0.01, 0.00, 0.01, 0.01, 0.04, 0.02]],
    [[0.02, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.96],
     [0.01, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.97],
     [0.01, 0.03, 0.01, 0.01, 0.01, 0.00, 0.00, 0.00, 0.00, 0.01, 0.91],
     [0.01, 0.01, 0.01, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.95],
     [0.01, 0.00, 0.00, 0.00, 0.00, 0.01, 0.00, 0.00, 0.00, 0.00, 0.96],
     [0.01, 0.02, 0.01, 0.01, 0.02, 0.01, 0.00, 0.01, 0.00, 0.02, 0.89],
     [0.02, 0.01, 0.00, 0.01, 0.00, 0.00, 0.01, 0.00, 0.00, 0.01, 0.93],
     [0.01, 0.00, 0.00, 0.01, 0.01, 0.01, 0.00, 0.00, 0.00, 0.02, 0.95],
     [0.01, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.98],
     [0.01, 0.00, 0.00, 0.00, 0.01, 0.01, 0.00, 0.01, 0.01, 0.01, 0.94],
     [0.05, 0.02, 0.02, 0.01, 0.02, 0.03, 0.01, 0.02, 0.01, 0.03, 0.78]],
    [[0.02, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.96],
     [0.01, 0.02, 0.20, 0.18, 0.00, 0.01, 0.01, 0.00, 0.00, 0.02, 0.53],
     [0.00, 0.00, 0.00, 0.03, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.96],
     [0.01, 0.02, 0.04, 0.02, 0.00, 0.01, 0.01, 0.00, 0.00, 0.02, 0.87],
     [0.03, 0.00, 0.00, 0.01, 0.00, 0.10, 0.00, 0.01, 0.01, 0.03, 0.82],
     [0.02, 0.00, 0.00, 0.00, 0.00, 0.01, 0.00, 0.01, 0.00, 0.03, 0.93],
     [0.01, 0.12, 0.26, 0.25, 0.02, 0.04, 0.01, 0.00, 0.00, 0.04, 0.24],
     [0.01, 0.00, 0.00, 0.00, 0.06, 0.88, 0.00, 0.00, 0.00, 0.03, 0.02],
     [0.00, 0.00, 0.00, 0.00, 0.18, 0.77, 0.00, 0.01, 0.00, 0.02, 0.01],
     [0.03, 0.01, 0.01, 0.01, 0.10, 0.35, 0.01, 0.03, 0.01, 0.09, 0.34],
     [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.01, 0.98]],
    [[0.05, 0.12, 0.05, 0.06, 0.13, 0.07, 0.06, 0.09, 0.04, 0.05, 0.28],
     [0.08, 0.09, 0.05, 0.10, 0.11, 0.14, 0.08, 0.09, 0.09, 0.09, 0.08],
     [0.06, 0.03, 0.09, 0.16, 0.04, 0.14, 0.08, 0.07, 0.08, 0.16, 0.08],
     [0.04, 0.04, 0.06, 0.12, 0.05, 0.13, 0.07, 0.13, 0.07, 0.13, 0.17],
     [0.07, 0.09, 0.06, 0.10, 0.10, 0.12, 0.08, 0.10, 0.10, 0.11, 0.07],
     [0.07, 0.02, 0.19, 0.20, 0.03, 0.07, 0.05, 0.04, 0.06, 0.19, 0.08],
     [0.10, 0.05, 0.06, 0.10, 0.06, 0.08, 0.08, 0.11, 0.17, 0.10, 0.09],
     [0.11, 0.04, 0.05, 0.14, 0.05, 0.11, 0.13, 0.06, 0.10, 0.11, 0.10],
     [0.12, 0.04, 0.03, 0.12, 0.05, 0.10, 0.10, 0.05, 0.21, 0.13, 0.05],
     [0.03, 0.08, 0.07, 0.13, 0.09, 0.18, 0.07, 0.11, 0.05, 0.09, 0.09],
     [0.10, 0.10, 0.06, 0.08, 0.12, 0.06, 0.10, 0.10, 0.07, 0.06, 0.15]],
]


def tok(w):
    return W(w.replace("[", "{[}").replace("]", "{]}")) if w.startswith("[") else rf"$\mathit{{{w}}}$"


CW, CH = 3090, 1250
S = 58
XP = [300 + k * (n * S + 64) for k in range(4)]   # panel left edges
Y0 = 270


def panel(c, x0, A, title, sub, labels_left, hl=None):
    glow(c, x0, Y0, n * S, n * S, C_A)
    block(c, x0, Y0, np.clip(A, 0, 1), S=S, prob=True)
    if hl:
        i, j = hl
        outline(c, x0, Y0 + i * S, 1, n, S, color=C_A, lw=4.5, z=7)          # one token's weights: a plum row box (C3)
        outline(c, x0 + j * S, Y0 + i * S, 1, 1, S, color=INK, lw=4.5, z=8)
    c.text(x0 + n * S / 2, Y0 - 112, title, fs=30)
    if sub:
        c.text(x0 + n * S / 2, Y0 - 60, T(sub), fs=27, color=MUTED)
    for k, w in enumerate(TOK):
        c.ax.text(x0 + (k + .5) * S, Y0 + n * S + 28, tok(w), fontsize=27, ha="center", va="top", rotation=90,
                  color=MUTED, zorder=7)
        if labels_left:
            c.text(x0 - 30, Y0 + (k + .5) * S, tok(w), fs=27, ha="right")


def legend(c, x, y):
    for k in range(11):
        c.ax.add_patch(Rectangle((x + k * 34, y), 34, 34, fc=tint(C_A, .03 + .95 * k / 10), ec="none", zorder=2))
    c.text(x - 12, y + 17, r"$0$", fs=27, ha="right", color=MUTED)
    c.text(x + 11 * 34 + 12, y + 17, r"$1$", fs=27, ha="left", color=MUTED)
    c.text(x + 11 * 34 + 60, y + 17, W("attention weight"), fs=27, ha="left",
           color=MUTED)


def figure(mats, titles, subs, foot):
    c = Canvas(CW, CH)
    for k, (x0, A, t, s) in enumerate(zip(XP, mats, titles, subs)):
        panel(c, x0, A, t, s, labels_left=k == 0, hl=(IT, BAN) if k == 2 else None)
    # `foot` (the sentence that used to run across the top) is on the slide, under the figure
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


figure = _crop(figure, 125)


if __name__ == "__main__":
    if "--recompute" in sys.argv:
        recompute()
        sys.exit()
    titles = [W("previous token", bf=True), W("[SEP] as a no-op".replace("[", "{[}").replace("]", "{]}"), bf=True),
              W("coreference:", bf=True) + r"$\ \mathbf{it} \to \mathbf{ban}$", W("diffuse", bf=True)]
    figure(constructed(), titles, ["", "", "", ""],
           "four kinds of head, constructed for illustration (not computed)").save("d2-s7-head-patterns", OUT)
    if REAL_RAW:
        subs = [f"layer {l}, head {h}" for l, h in REAL_HEADS]
        figure([np.array(m) for m in REAL_RAW], titles, subs,
               "bert-base-uncased, real weights: for each kind, the best of its 144 heads on this sentence"
               ).save("d2-s7-head-patterns-alt", OUT)
