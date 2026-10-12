"""Figures for day 2 (blocks 06-07 and the extras rnn-lstm-gru, seq2seq-attention,
time-series-forecasting) that are generated rather than hand-drawn.

Writes into assets/figures/:
  06-attention-heatmap.svg      illustrative German->English alignment matrix (matplotlib)
  07-word2vec-projection.svg    constructed 2-D picture of word2vec-style regularities (matplotlib)
  07-attention-masks.svg        encoder (full) vs decoder (causal) n x n masks (plain SVG, regular grid)
  ts-wavenet-dilated.svg        dilated causal convolutions, dilations 1, 2, 4, 8 (plain SVG, regular grid)

The other day-2 figures (rnn-unrolled, rnn-lstm-cell, rnn-gru-cell, seq2seq-encoder-decoder,
06-self-attention-blend, 07-pipeline, 07-transformer-block, 07-skipgram) are hand-authored SVGs
in assets/figures/ and are not touched here.

numpy + matplotlib only, deterministic, no network.  Run from anywhere:
    python3 tools/figures/fig_day2.py
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parents[2] / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- house palette -------------------------------------------------------------------------
RED, BLUE, TEAL, AMBER, PURPLE, GREEN = "#a8001c", "#2f4b7c", "#1b7f79", "#b86e00", "#5a2a83", "#2e7d32"
INK, SOFT, G1, G2, G3 = "#1f2933", "#52606d", "#f5f7fa", "#e4e7eb", "#9aa5b1"
SANS = ["Source Sans 3", "Source Sans Pro", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
SVG_FONT = "'Source Sans 3', 'Source Sans Pro', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

plt.rcParams.update({
    "svg.hashsalt": "dl-workshop-2026-day2",
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": SANS,
    "font.size": 12,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": SOFT,
    "xtick.color": SOFT,
    "ytick.color": SOFT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / name, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    print("wrote", OUT / name)


# =============================================================================================
# 06 · attention heatmap — CONSTRUCTED example, not model output.
# Sentence pair from extras/seq2seq-attention §1: "Ich möchte Deutsch lernen" ↔ "I would like to
# learn German" (here German → English, the direction the slide describes).  The weights are
# hand-set to show the three patterns the slide names: near-diagonal runs, a one-to-many cell
# (möchte → "would like") and a jump where word order differs (the German verb "lernen" comes
# before its object in English order: learn → lernen, then German → Deutsch).  Rows sum to 1.
# =============================================================================================
def attention_heatmap():
    src = ["ich", "möchte", "Deutsch", "lernen", "."]
    tgt = ["I", "would", "like", "to", "learn", "German", "."]
    A = np.array([
        [0.85, 0.08, 0.03, 0.02, 0.02],  # I       ← ich
        [0.10, 0.78, 0.04, 0.06, 0.02],  # would   ← möchte
        [0.05, 0.80, 0.05, 0.08, 0.02],  # like    ← möchte (one source word, two outputs)
        [0.03, 0.25, 0.07, 0.62, 0.03],  # to      ← lernen (infinitive marker)
        [0.02, 0.06, 0.10, 0.80, 0.02],  # learn   ← lernen
        [0.02, 0.04, 0.86, 0.06, 0.02],  # German  ← Deutsch: the jump back to the left
        [0.02, 0.02, 0.03, 0.05, 0.88],  # .       ← .
    ])
    assert np.allclose(A.sum(1), 1.0)
    cmap = LinearSegmentedColormap.from_list("hb_red", ["#ffffff", "#f2c4cc", RED])
    fig, ax = plt.subplots(figsize=(5.4, 4.9))
    ax.imshow(A, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            v = A[i, j]
            ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=11,
                    color="white" if v > 0.55 else SOFT)
    ax.set_xticks(range(len(src)), src, fontsize=13, rotation=30, ha="left", rotation_mode="anchor")
    ax.set_yticks(range(len(tgt)), tgt, fontsize=13)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.set_xlabel("German source word  (t)", fontsize=12, labelpad=8)
    ax.set_ylabel("English output word  (t′)", fontsize=12)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(src)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(tgt)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.text(len(src) - 0.5, len(tgt) - 0.35, "constructed example, not model output",
            ha="right", va="top", fontsize=10, color=SOFT, style="italic")
    save(fig, "06-attention-heatmap.svg")


# =============================================================================================
# 07 · word2vec-style regularities — CONSTRUCTED 2-D coordinates, not real vectors.  Drawn to
# show the pattern Mikolov et al. (2013) reported: parallel country→capital offsets and the
# man/woman/king/queen parallelogram.
# =============================================================================================
def word2vec_projection():
    pairs = [("Germany", "Berlin", (0.4, 3.9)), ("France", "Paris", (1.5, 4.5)),
             ("Italy", "Rome", (2.6, 3.7)), ("Spain", "Madrid", (3.6, 4.4))]
    cap = np.array([1.1, -1.9])          # the shared "capital of" offset
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for c, k, (x, y) in pairs:
        p, q = np.array([x, y]), np.array([x, y]) + cap
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.4, shrinkA=6, shrinkB=6))
        ax.plot(*p, "o", color=BLUE, ms=6); ax.plot(*q, "o", color=BLUE, ms=6, mfc="white", mew=1.6)
        ax.text(p[0] - 0.08, p[1] + 0.18, c, color=BLUE, fontsize=11.5, ha="center")
        ax.text(q[0] + 0.02, q[1] - 0.42, k, color=BLUE, fontsize=11.5, ha="center")
    g = {"man": (6.4, 1.3), "woman": (7.3, 2.6), "king": (8.3, 0.7), "queen": (9.2, 2.0)}
    for w, (x, y) in g.items():
        ax.plot(x, y, "o", color=RED, ms=6)
        ax.text(x + 0.14, y - 0.06, w, color=RED, fontsize=11.5, va="center")
    for a, b, col, ls in [("man", "woman", RED, "-"), ("king", "queen", RED, "-"),
                          ("man", "king", SOFT, "--"), ("woman", "queen", SOFT, "--")]:
        ax.annotate("", g[b], g[a], arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, ls=ls, shrinkA=6, shrinkB=6))
    ax.text(2.4, 0.7, "country → capital:\nthe same offset each time", color=BLUE, fontsize=11, ha="center")
    ax.text(7.75, 3.45, "king − man + woman ≈ queen", color=RED, fontsize=11, ha="center")
    ax.set_xlim(-0.6, 10.4); ax.set_ylim(0.0, 4.9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("projected dimension 1"); ax.set_ylabel("projected dimension 2")
    save(fig, "07-word2vec-projection.svg")


# =============================================================================================
# Plain-SVG helpers for the two grid diagrams
# =============================================================================================
def svg_open(w, h, title):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="{SVG_FONT}" '
            f'font-size="17" fill="{INK}">', f"  <title>{title}</title>",
            f'  <rect width="{w}" height="{h}" fill="#ffffff"/>']


def write_svg(lines, name):
    (OUT / name).write_text("\n".join(lines + ["</svg>"]) + "\n", encoding="utf-8")
    print("wrote", OUT / name)


# ---- 07 · encoder vs decoder attention masks -------------------------------------------------
def attention_masks():
    toks = ["the", "court", "overturned", "the", "ban", "."]
    n, cell = len(toks), 38
    W, H = 900, 440
    L = svg_open(W, H, "Encoder and decoder attention masks")
    panels = [(150, "Encoder: full (bidirectional)", False), (590, "Decoder: causal", True)]
    top = 150
    for x0, title, causal in panels:
        L.append(f'  <text x="{x0 + n * cell / 2}" y="34" text-anchor="middle" font-weight="600" '
                 f'fill="{RED if causal else BLUE}">{title}</text>')
        # column labels (keys), rotated
        for j, t in enumerate(toks):
            cx = x0 + j * cell + cell / 2
            L.append(f'  <text transform="translate({cx + 5},{top - 8}) rotate(-50)" font-size="15" fill="{SOFT}">{t}</text>')
        for i, t in enumerate(toks):
            cy = top + i * cell + cell / 2
            L.append(f'  <text x="{x0 - 8}" y="{cy + 5}" text-anchor="end" font-size="15" fill="{SOFT}">{t}</text>')
            for j in range(n):
                x, y = x0 + j * cell, top + i * cell
                masked = causal and j > i
                fill = G1 if masked else ("#dfe5ef" if not causal else "#f2c4cc")
                L.append(f'  <rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="#ffffff" stroke-width="2"/>')
                if masked:
                    d = 11
                    L.append(f'  <path d="M{x + d},{y + d} L{x + cell - d},{y + cell - d} M{x + cell - d},{y + d} '
                             f'L{x + d},{y + cell - d}" stroke="{G3}" stroke-width="1.6"/>')
        L.append(f'  <rect x="{x0}" y="{top}" width="{n * cell}" height="{n * cell}" fill="none" stroke="{G3}" stroke-width="1.5" rx="2"/>')
        L.append(f'  <text x="{x0 + n * cell / 2}" y="{top + n * cell + 30}" text-anchor="middle" font-size="15" fill="{SOFT}">'
                 + ("token i sees j ≤ i only; × = −∞, weight 0" if causal else "every token sees every token")
                 + "</text>")
    # axis hints
    L.append(f'  <text x="20" y="{top + n * cell / 2}" font-size="14" fill="{SOFT}" transform="rotate(-90 20 {top + n * cell / 2})" text-anchor="middle">query i (attending)</text>')
    for x0, _, _ in panels:
        L.append(f'  <text x="{x0 + n * cell / 2}" y="58" font-size="14" fill="{SOFT}" text-anchor="middle">key j (attended to)</text>')
    write_svg(L, "07-attention-masks.svg")


# ---- extras/time-series-forecasting · WaveNet-style dilated causal convolutions ---------------
def wavenet():
    T, dil = 16, [1, 2, 4, 8]
    x0, dx = 210, 46
    ys = [430, 340, 250, 160, 70]          # input, hidden d=1, hidden d=2, hidden d=4, output d=8
    names = ["input", "hidden · dilation 1", "hidden · dilation 2", "hidden · dilation 4", "output · dilation 8"]
    W, H = 960, 500
    L = svg_open(W, H, "Dilated causal convolutions, dilations 1, 2, 4, 8")
    L.insert(2, '  <defs><marker id="a-red" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{RED}"/></marker></defs>')
    X = lambda t: x0 + t * dx
    # receptive field of the last output node, layer by layer
    active = [set() for _ in ys]
    active[4] = {T - 1}
    for l in range(4, 0, -1):
        d = dil[l - 1]
        for t in active[l]:
            active[l - 1] |= {t, t - d}
    # faint edges for every node, then the red tree on top
    for l in range(1, 5):
        d = dil[l - 1]
        for t in range(T):
            for s in (t, t - d):
                if s >= 0:
                    L.append(f'  <line x1="{X(s)}" y1="{ys[l - 1]}" x2="{X(t)}" y2="{ys[l]}" stroke="{G2}" stroke-width="1.3"/>')
    for l in range(1, 5):
        d = dil[l - 1]
        for t in sorted(active[l]):
            for s in (t, t - d):
                # stop the arrow at the node's edge
                x1, y1, x2, y2 = X(s), ys[l - 1], X(t), ys[l]
                v = np.array([x2 - x1, y2 - y1], float); v /= np.hypot(*v)
                L.append(f'  <line x1="{x1 + 9 * v[0]:.1f}" y1="{y1 + 9 * v[1]:.1f}" x2="{x2 - 10 * v[0]:.1f}" '
                         f'y2="{y2 - 10 * v[1]:.1f}" stroke="{RED}" stroke-width="2" marker-end="url(#a-red)"/>')
    for l, y in enumerate(ys):
        L.append(f'  <text x="{x0 - 26}" y="{y + 5}" text-anchor="end" font-size="15" fill="{SOFT}">{names[l]}</text>')
        for t in range(T):
            on = t in active[l]
            if l == 0:
                fill, stroke = (BLUE if on else "#ffffff"), BLUE
            elif l == 4:
                fill, stroke = (RED if on else "#ffffff"), (RED if on else G3)
            else:
                fill, stroke = ("#f2c4cc" if on else "#ffffff"), (RED if on else G3)
            r = 9 if (l == 4 and on) else 7
            L.append(f'  <circle cx="{X(t)}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.8"/>')
    L.append(f'  <text x="{X(0)}" y="{ys[0] + 32}" text-anchor="middle" font-size="16" fill="{BLUE}" font-style="italic">'
             f'x<tspan baseline-shift="sub" font-size="70%">t−15</tspan></text>')
    L.append(f'  <text x="{X(T - 1)}" y="{ys[0] + 32}" text-anchor="middle" font-size="16" fill="{BLUE}" font-style="italic">'
             f'x<tspan baseline-shift="sub" font-size="70%">t</tspan></text>')
    L.append(f'  <text x="{(X(0) + X(T - 1)) / 2}" y="{ys[0] + 32}" text-anchor="middle" font-size="15" fill="{SOFT}">'
             f'past  ←  time  →  now</text>')
    L.append(f'  <text x="{X(T - 1) + 12}" y="{ys[4] - 26}" text-anchor="end" font-size="15" fill="{RED}">'
             f'sees all 16 inputs, none from the future</text>')
    write_svg(L, "ts-wavenet-dilated.svg")


if __name__ == "__main__":
    attention_heatmap()
    word2vec_projection()
    attention_masks()
    wavenet()
