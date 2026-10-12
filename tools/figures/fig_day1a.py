"""Data plots for Day 1, blocks 01-03 (group day1a).

Writes into assets/figures/:
  02-xor-two-panel.svg      XOR in input space vs hidden space (ML L10 construction)
  02-training-compute.svg   training compute of ~12 landmark models, log scale

The diagrams for this group (01-map-layers, 02-representation-hierarchy,
03-training-loop, 03-network-layers, 03-dependency-graph) are hand-authored SVGs
in assets/figures/ and are not generated here.

numpy + matplotlib only; deterministic (svg.hashsalt fixed, text kept as text).
Run:  python3 tools/figures/fig_day1a.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "assets" / "figures"

RED, BLUE, TEAL, AMBER = "#a8001c", "#2f4b7c", "#1b7f79", "#b86e00"
INK, INK_SOFT, G100, G200, G400 = "#1f2933", "#52606d", "#f5f7fa", "#e4e7eb", "#9aa5b1"

plt.rcParams.update({
    "svg.hashsalt": "dl-workshop-2026",
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Source Sans 3", "Source Sans Pro", "Segoe UI",
                        "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 13,
    "axes.edgecolor": INK_SOFT,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "text.color": INK,
    "axes.titlesize": 14,
    "axes.titlecolor": INK,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, format="svg", bbox_inches="tight",
                metadata={"Date": None})
    plt.close(fig)


# --------------------------------------------------------------------------- XOR
def xor_two_panel():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0])
    relu = lambda z: np.maximum(0, z)  # noqa: E731
    H = np.stack([relu(X[:, 0] + X[:, 1]), relu(X[:, 0] + X[:, 1] - 1)], axis=1)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.3))
    style = {0: dict(marker="o", color=BLUE, label="class 0"),
             1: dict(marker="s", color=RED, label="class 1")}

    # Panel 1: input space — no single line separates the classes.
    for c in (0, 1):
        m = y == c
        a.scatter(X[m, 0], X[m, 1], s=140, zorder=3, edgecolor="white",
                  linewidth=1.5, **style[c])
    xs = np.linspace(-0.4, 1.4, 2)
    for slope, icpt in [(-1, 0.5), (-1, 1.5)]:
        a.plot(xs, slope * xs + icpt, color=G400, lw=1.5, ls="--", zorder=1)
    a.text(0.5, 0.5, "no line\nworks", ha="center",
           va="center", color=INK_SOFT, fontsize=12)
    a.set(xlim=(-0.4, 1.4), ylim=(-0.4, 1.4), xticks=[0, 1], yticks=[0, 1])
    a.set_xlabel("$x_1$")
    a.set_ylabel("$x_2$")
    a.set_title("input space", loc="left")

    # Panel 2: hidden space — separable by h1 - 2 h2 = 0.5.
    for c in (0, 1):
        m = y == c
        b.scatter(H[m, 0], H[m, 1], s=140, zorder=3, edgecolor="white",
                  linewidth=1.5, **style[c])
    hs = np.linspace(-0.3, 2.4, 2)
    b.plot(hs, (hs - 0.5) / 2, color=TEAL, lw=2.2, zorder=2)
    b.text(1.0, 1.15, "$h_1 - 2h_2 = 0.5$", color=TEAL, fontsize=13,
           rotation=0, ha="left")
    b.annotate("both red\npoints", xy=(1, 0), xytext=(0.45, 0.75),
               fontsize=11, color=INK_SOFT, ha="center",
               arrowprops=dict(arrowstyle="->", color=INK_SOFT, lw=1.2))
    b.set(xlim=(-0.3, 2.4), ylim=(-0.4, 1.4), xticks=[0, 1, 2], yticks=[0, 1])
    b.set_xlabel("$h_1 = \\mathrm{ReLU}(x_1 + x_2)$", fontsize=12)
    b.set_ylabel("$h_2 = \\mathrm{ReLU}(x_1 + x_2 - 1)$", fontsize=12)
    b.set_title("hidden space", loc="left")
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncol=2,
               frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=2.5)
    save(fig, "02-xor-two-panel.svg")


# ---------------------------------------------------------------- training compute
# Approximate training compute (FLOP). Values as recalled from Epoch AI's
# "Notable AI Models" database (2024) unless noted; all should be right to within
# a factor of ~2-3. Orders of magnitude, not exact figures.
#   AlexNet (Krizhevsky et al., Sep 2012)        ~4.7e17  Epoch AI
#   Transformer, big (Vaswani et al., Jun 2017)  ~2.3e19  paper, Table 2
#   AlphaGo Zero (Silver et al., Oct 2017)       ~3.4e23  Epoch AI
#   BERT-Large (Devlin et al., Oct 2018)         ~2.9e20  Epoch AI
#   GPT-2 (Radford et al., Feb 2019)             ~1.5e21  Epoch AI
#   GPT-3 175B (Brown et al., May 2020)          ~3.1e23  paper (3.14e23)
#   Chinchilla (Hoffmann et al., Mar 2022)       ~5.8e23  paper / Epoch AI
#   PaLM 540B (Chowdhery et al., Apr 2022)       ~2.5e24  paper / Epoch AI
#   GPT-4 (OpenAI, Mar 2023)                     ~2e25    Epoch AI estimate (undisclosed)
#   Llama 2 70B (Touvron et al., Jul 2023)       ~8e23    6 * 70e9 params * 2e12 tokens
#   Gemini 1.0 Ultra (Google, Dec 2023)          ~5e25    Epoch AI estimate (undisclosed)
#   Llama 3.1 405B (Meta, Jul 2024)              ~3.8e25  Meta model card
MODELS = [
    # name,               decimal year, FLOP,   label dx, dy (points), ha, on-slide table?
    ("AlexNet",           2012.70, 4.7e17, (8, -4), "left", True),
    ("Transformer",       2017.45, 2.3e19, (-8, 4), "right", False),
    ("AlphaGo Zero",      2017.80, 3.4e23, (-8, 6), "right", False),
    ("BERT-Large",        2018.80, 2.9e20, (8, -6), "left", False),
    ("GPT-2",             2019.12, 1.5e21, (-8, 4), "right", False),
    ("GPT-3",             2020.40, 3.1e23, (8, -10), "left", True),
    ("Chinchilla",        2022.20, 5.8e23, (-8, 4), "right", False),
    ("PaLM",              2022.28, 2.5e24, (-8, 4), "right", False),
    ("GPT-4",             2023.20, 2.0e25, (-8, 4), "right", False),
    ("Llama 2 70B",       2023.55, 8.0e23, (8, -10), "left", False),
    ("Gemini 1.0 Ultra",  2023.95, 5.0e25, (-8, 6), "right", False),
    ("Llama 3.1 405B",    2024.55, 3.8e25, (8, -4), "left", False),
]


def training_compute():
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    yrs = np.array([m[1] for m in MODELS])
    fl = np.array([m[2] for m in MODELS])
    # Fitted trend line (least squares in log10), purely as a guide for the eye.
    k, c = np.polyfit(yrs, np.log10(fl), 1)
    xs = np.array([2011.8, 2025.2])
    ax.plot(xs, 10 ** (k * xs + c), color=G400, lw=1.5, ls="--", zorder=1)
    for name, yr, f, (dx, dy), ha, hl in MODELS:
        col = RED if hl else BLUE
        ax.scatter([yr], [f], s=70, color=col, zorder=3, edgecolor="white",
                   linewidth=1.2)
        ax.annotate(name, (yr, f), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=12, color=col,
                    fontweight="bold" if hl else "normal")
    ax.text(2019.6, 2e18, f"trend: ×{10 ** k:.0f} per year\n(≈ doubling every "
            f"{12 * np.log10(2) / k:.0f} months)", color=INK_SOFT, fontsize=12,
            va="center")
    ax.set_yscale("log")
    ax.set(xlim=(2011.8, 2025.4), ylim=(1e17, 3e26))
    ax.set_yticks([1e17, 1e19, 1e21, 1e23, 1e25])
    ax.set_xticks(range(2012, 2026, 2))
    ax.set_xlabel("publication date")
    ax.set_ylabel("training compute (FLOP, log scale)")
    ax.grid(axis="y", color=G200, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "02-training-compute.svg")


if __name__ == "__main__":
    xor_two_panel()
    training_compute()
