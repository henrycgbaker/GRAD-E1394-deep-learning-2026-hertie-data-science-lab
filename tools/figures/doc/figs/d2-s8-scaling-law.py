"""S8 A.4 "Why bigger keeps working: scaling laws". The loss falls smoothly and predictably with parameters and data.

Source (verified against the paper, arXiv 2203.15556): Hoffmann et al. 2022, "Training Compute-Optimal Large Language
Models" (Chinchilla). Section 3.3 fits the parametric loss L(N, D) = E + A / N^alpha + B / D^beta; Appendix D.2,
eq. (10), gives the fitted values E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28 (N = parameters,
D = training tokens). Chinchilla itself: 70B parameters on 1.4T tokens. "About 20 tokens per parameter" is read off
the paper's Table 3 (Approach 1: 1B -> 20.2B tokens, 10B -> 205.1B, 1T -> 21.2T); the paper's three approaches
disagree, and the eq. (10) fit on its own puts the compute-optimal ratio higher (about 50-100 tokens per parameter
for 1e21-1e24 FLOPs, computed here). The figure therefore marks the D = 20 N points as the paper's rule of thumb
and does not claim they are the minimum of eq. (10).
Every curve is eq. (10) evaluated as printed; the fit was made on models up to 16B parameters, so the right half of
the plot (and D = 15T) is extrapolation of the published formula, said in the footnote.
The 8B / 15T point: Llama 3.1 8B, pretrained on "~15 trillion tokens" (Llama 3.1 model card, github.com/meta-llama/
llama-models, models/llama3_1/MODEL_CARD.md); 15e12 / 8e9 = 1,875, about 1,900 tokens per parameter.

Frames (one fixed canvas):
  1  L against N at fixed data D = 0.1T tokens, and the floor E = 1.69 (dashed)
  2  + the curves for D = 1T and 15T tokens: more data lowers the whole curve
  3  + the points D = 20 N on each curve (5B, 50B, 750B): Chinchilla's rule of thumb
  4  + the 8B model on 15T tokens: far left of its 20-tokens point, trained longer on purpose
The -alt figure: the loss of three models split into its three terms (floor E, model-limited A/N^alpha,
data-limited B/D^beta), computed from eq. (10).
Outputs d2-s8-scaling-law-1..4.png, .gif, .png/.svg (= frame 4); d2-s8-scaling-law-alt.png/.svg."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from plot_style import arrow_axes, LW
from d2_common import OUT, BLUE, TEAL, OCHRE, TERRA, PLUM, MUTED, INK, tint

NAME = "d2-s8-scaling-law"
E, A, B, ALPHA, BETA = 1.69, 406.4, 410.7, 0.34, 0.28


def loss(N, D):
    return E + A / N ** ALPHA + B / D ** BETA


N = np.logspace(8, 12, 400)                                  # 0.1B .. 1000B parameters
DATA = [(1e11, "0.1T", tint(BLUE, 0.45)), (1e12, "1T", tint(BLUE, 0.72)), (15e12, "15T", BLUE)]
N8, D8 = 8e9, 15e12
TPP8 = D8 / N8                                               # 1,875 tokens per parameter


def m(s):
    return (r"$\mathrm{" + s.replace(" ", r"\ ").replace(",", "{,}").replace("%", r"\%")
            .replace("-", r"}\text{-}\mathrm{") + "}$")


def draw(f):
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_axes([0.09, 0.17, 0.70, 0.74])
    ax.set_xscale("log")
    arrow_axes(ax, (1e8, 1.4e12), (1.55, 3.05), xticks=[1e8, 1e9, 1e10, 1e11, 1e12],
               xticklabels=["0.1B", "1B", "10B", "100B", "1000B"], yticks=[1.69, 2.0, 2.5, 3.0],
               yticklabels=["1.69", "2.0", "2.5", "3.0"], fs_tick=15)
    ax.set_xlabel(m("parameters N (log scale)"), fontsize=19)
    ax.set_ylabel(m("loss per token"), fontsize=19)
    ax.minorticks_off()
    ax.axhline(E, color="#8a8a8a", lw=2.4, ls=(0, (6, 4)), zorder=1)
    ax.text(1.15e8, E + 0.04, m("floor E: the text's own unpredictability"), fontsize=16, color=MUTED, va="bottom")
    shown = DATA[:1] if f == 1 else DATA
    for D, lab, col in shown:
        ax.plot(N, loss(N, D), color=col, lw=LW, zorder=3)
        ax.text(1.55e12, loss(1.4e12, D), m(f"D = {lab} tokens"), fontsize=17, color=col, va="center")
    if f >= 3:
        Nopt = np.array([D / 20 for D, _, _ in DATA])
        ax.plot(N, loss(N, 20 * N), color=TERRA, lw=2.4, ls=(0, (2, 3)), zorder=2)
        for (D, _, _), n in zip(DATA, Nopt):
            ax.plot([n], [loss(n, D)], "o", ms=12, color=TERRA, mec="white", mew=2, zorder=5)
        ax.text(4.2e8, 2.99, r"$D = 20\,N$", fontsize=18, color=TERRA, ha="left")
    if f >= 4:
        l8 = loss(N8, D8)
        ax.plot([N8], [l8], "o", ms=14, color=INK, mec="white", mew=2, zorder=6)
        ax.annotate("", xy=(N8 * 1.15, l8 + 0.02), xytext=(2.4e9, 2.33),
                    arrowprops=dict(arrowstyle="-|>", lw=2.0, color=INK, mutation_scale=16))
        ax.text(2.2e9, 2.37, m("8B on 15T tokens"), fontsize=17, color=INK, ha="center", va="bottom")
    # notes in the empty upper right of the plot
    xn = 1.6e10
    ax.text(xn, 3.0, m("Hoffmann et al. 2022, eq. 10"), fontsize=16, color=MUTED, va="top")
    ax.text(xn, 2.84, r"$L = 1.69 + \dfrac{406.4}{N^{\,0.34}} + \dfrac{410.7}{D^{\,0.28}}$", fontsize=19,
            color=INK, va="center")
    notes = []
    if f >= 2:
        notes.append(("more data: the whole curve moves down", BLUE))
    if f >= 3:
        notes.append(("about 20 tokens per parameter:", TERRA))
        notes.append(("the best size for a fixed budget", TERRA))
    if f >= 4:
        notes.append((f"8B on 15T: {round(TPP8, -2):,.0f} tokens per parameter,", INK))
        notes.append(("trained longer: cheaper to run", INK))
    for k, (s_, col) in enumerate(notes):
        ax.text(xn, 2.66 - 0.075 * k, m(s_), fontsize=16, color=col, va="center")
    fig.text(0.09, 0.015, m("the fit used models up to 16B parameters; further right is the formula extrapolated"),
             fontsize=14, color=MUTED)
    return fig


def draw_alt():
    """The loss of three models split into floor, model-limited and data-limited terms."""
    models = [("1B on 20B tokens", 1e9, 2e10), ("Chinchilla: 70B on 1.4T", 70e9, 1.4e12),
              ("Llama 3.1 8B: 15T tokens", 8e9, 15e12)]
    fig = plt.figure(figsize=(11, 4.4))
    ax = fig.add_axes([0.27, 0.20, 0.38, 0.60])
    cols = [0.68, 0.765, 0.85, 0.935]                       # number columns: E, model, data, = L
    heads = [("floor", "#6a6a6a"), ("model", BLUE), ("data", OCHRE), ("loss", INK)]
    for x, (h, col) in zip(cols, heads):
        fig.text(x, 0.86, m(h), fontsize=17, color=col, ha="center")
    for i, (lab, n, d) in enumerate(models):
        y = 2 - i
        parts = [(E, "#bdbdbd"), (A / n ** ALPHA, BLUE), (B / d ** BETA, OCHRE)]
        x0 = 0
        for v, col in parts:
            ax.barh(y, v, left=x0, height=0.56, color=col, edgecolor="white", lw=2)
            x0 += v
        ax.text(-0.06, y, m(lab), fontsize=17, color=INK, ha="right", va="center")
        yf = 0.20 + 0.60 * (y + 0.6) / 3.2
        for k, ((v, col), x) in enumerate(zip(parts, cols)):
            fig.text(x, yf, f"${v:.2f}$", fontsize=18, color=col if k else "#6a6a6a", ha="center", va="center")
            fig.text(x + 0.0425, yf, "$+$" if k < 2 else "$=$", fontsize=18, color=MUTED, ha="center", va="center")
        fig.text(cols[3], yf, f"${x0:.2f}$", fontsize=19, color=INK, ha="center", va="center")
    ax.set_xlim(0, 2.65)
    ax.set_ylim(-0.6, 2.6)
    ax.axis("off")
    fig.text(0.27, 0.86, r"$L = E\ +\ A/N^{\alpha}\ +\ B/D^{\beta}$", fontsize=18, color=INK)
    fig.text(0.27, 0.06, m("Hoffmann et al. 2022, eq. 10: only the model and data terms can be bought down"),
             fontsize=15, color=MUTED)
    return fig


def png(fig, dpi):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    frames = []
    for f in (1, 2, 3, 4):
        fig = draw(f)
        fig.savefig(f"{OUT}/{NAME}-{f}.png", dpi=250, facecolor="white")
        frames.append(png(fig, 110))
        if f == 4:
            fig.savefig(f"{OUT}/{NAME}.png", dpi=250, facecolor="white")
            fig.savefig(f"{OUT}/{NAME}.svg", facecolor="white")
        plt.close(fig)
    q = [fr.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2600, 2600, 3000, 5000], loop=0,
              optimize=True)
    fig = draw_alt()
    fig.savefig(f"{OUT}/{NAME}-alt.png", dpi=250, facecolor="white")
    fig.savefig(f"{OUT}/{NAME}-alt.svg", facecolor="white")
    plt.close(fig)
    print(NAME, "frames 4 | L(8B,15T) =", round(loss(N8, D8), 3), "| tokens/param", TPP8,
          "| L at D=20N:", [round(loss(D / 20, D), 3) for D, _, _ in DATA])
