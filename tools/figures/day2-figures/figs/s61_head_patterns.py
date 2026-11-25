"""S6.1 · Four kinds of attention head, as n x n weight maps on one sentence (rows = the
token doing the looking, columns = where it looks; each row sums to 1). CONSTRUCTED
illustrations of the patterns reported for BERT-base (Clark et al. 2019), not a trained
model's weights: previous-token, [SEP] as a 'no-op' sink, coreference (it -> amendment,
highlighted in GOLD), and a diffuse head. Weights use the SEQUENTIAL scale."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

toks = ["[CLS]", "the", "amendment", "failed", "because", "it", "was", "vague", "[SEP]"]
n = len(toks)
SEP, CLS, IT, AMD = n - 1, 0, toks.index("it"), toks.index("amendment")


def rows_norm(A):
    return A / A.sum(axis=1, keepdims=True)


eps = 0.03
# 1. previous token
A1 = np.full((n, n), eps)
for i in range(n):
    A1[i, max(i - 1, 0)] += 1.0
# 2. [SEP] sink (the "nowhere in particular" default)
A2 = np.full((n, n), eps)
A2[:, SEP] += 1.0
A2[:, CLS] += 0.25
# 3. coreference: "it" looks at "amendment"; the other rows fall back to [SEP]
A3 = np.full((n, n), eps)
A3[:, SEP] += 0.8
A3[IT, :] = eps
A3[IT, AMD] = 1.0
A3[IT, IT] = 0.15
# 4. diffuse
rng = np.random.default_rng(3)
A4 = np.exp(rng.normal(0, 0.35, (n, n)))

maps = [(rows_norm(A1), "previous token"),
        (rows_norm(A2), "[SEP] as no-op"),
        (rows_norm(A3), r"coreference: it $\rightarrow$ amendment"),
        (rows_norm(A4), "diffuse")]

fig, axs = plt.subplots(1, 4, figsize=(13.2, 4.0), gridspec_kw={"wspace": 0.12})
for k, (ax, (A, title)) in enumerate(zip(axs, maps)):
    ax.imshow(A, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_xticklabels(toks, rotation=90, fontsize=TINY + 0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels(toks if k == 0 else [], fontsize=TINY + 0.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_edgecolor(RULE)
    ax.set_title(title, fontsize=BASE, pad=8)
    if k == 2:
        ax.add_patch(Rectangle((AMD - 0.5, IT - 0.5), 1, 1, fc="none", ec=GOLD, lw=2.6))
        ax.add_patch(Rectangle((-0.5, IT - 0.5), n, 1, fc="none", ec=GOLD, lw=1.2,
                               ls=(0, (3, 2))))

save(fig, "s61_head_patterns")
