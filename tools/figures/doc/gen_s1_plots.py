"""
S1 plots in the standard plot style (plot_style.py):
  s1-steps-bumps      sigmoid steps -> a bump -> many bumps approximate any curve
  s1-activations      sigmoid and ReLU with their derivatives
  s1-tent             the tent function composed 1, 2, 3 times
  s1-compute          training compute of landmark models, 2012-2024 (log scale)
Run:  python gen_s1_plots.py [outdir]
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, BLUE, TEAL, RED, GREY, LW, SANS

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
sig = lambda z: 1 / (1 + np.exp(-z))


def steps_bumps():
    x = np.linspace(-3, 3, 600)
    f = lambda x: 0.6 * np.sin(1.6 * x) + 0.25 * x            # the target curve
    edges = np.linspace(-3, 3, 13)
    approx = np.zeros_like(x)
    for a, b in zip(edges[:-1], edges[1:]):
        approx += f((a + b) / 2) * (sig(12 * (x - a)) - sig(12 * (x - b)))
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
    fig.subplots_adjust(wspace=0.32)
    panels = [(sig(8 * (x + 1)), BLUE, r"$h_1 = \sigma(8(x + 1))$"),
              (sig(8 * (x - 1)), BLUE, r"$h_2 = \sigma(8(x - 1))$"),
              (sig(8 * (x + 1)) - sig(8 * (x - 1)), TEAL, r"$h_1 - h_2:\ \mathrm{a\ bump}$")]
    for ax, (y, col, t) in zip(axs, panels):
        arrow_axes(ax, (-3, 3.2), (-0.1, 1.2), xticks=(-2, 0, 2), yticks=(0, 1), xlabel=r"$x$", title=t)
        ax.plot(x, y, color=col, lw=LW)
    ax = axs[3]
    arrow_axes(ax, (-3, 3.2), (-1.4, 1.4), xticks=(-2, 0, 2), yticks=(-1, 0, 1), xlabel=r"$x$",
               title=r"$\mathrm{many\ bumps:\ any\ curve}$")
    ax.plot(x, f(x), color=GREY, lw=LW * 2.2, alpha=0.6, solid_capstyle="round")
    ax.plot(x, approx, color=TEAL, lw=LW * 0.8)
    save(fig, "s1-steps-bumps", OUT)


def activations(derivs=True):
    z = np.linspace(-6, 6, 600)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.subplots_adjust(wspace=0.25)
    ax = axs[0]
    arrow_axes(ax, (-6, 6.3), (-0.05, 1.12), xticks=(-5, 0, 5), yticks=(0, 0.25, 0.5, 1),
               yticklabels=["0", "0.25", "0.5", "1"], xlabel=r"$z$", title=r"$\mathrm{sigmoid}$")
    ax.plot(z, sig(z), color=BLUE, lw=LW, label=r"$\sigma(z)$")
    if derivs:
        ax.plot(z, sig(z) * (1 - sig(z)), color=RED, lw=LW, ls=(0, (5, 3)), label=r"$\sigma'(z)$")
    ax.legend(frameon=False, fontsize=20, loc="upper left")
    ax = axs[1]
    arrow_axes(ax, (-6, 6.3), (-0.2, 3.3), xticks=(-5, 0, 5), yticks=(0, 1, 2, 3), xlabel=r"$z$",
               title=r"$\mathrm{ReLU}$")
    ax.plot(z, np.maximum(0, z), color=BLUE, lw=LW, label=r"$\mathrm{ReLU}(z)$")
    if derivs:
        ax.plot(z[z < 0], 0 * z[z < 0], color=RED, lw=LW, ls=(0, (5, 3)), label=r"$\mathrm{ReLU}'(z)$")
        ax.plot(z[z > 0], 1 + 0 * z[z > 0], color=RED, lw=LW, ls=(0, (5, 3)))
    ax.legend(frameon=False, fontsize=20, loc="upper left")
    save(fig, "s1-activations" if derivs else "s1-activations-plain", OUT)


def tent():
    t = lambda x: np.where(x < 0.5, 2 * x, 2 - 2 * x)
    x = np.linspace(0, 1, 2001)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.subplots_adjust(wspace=0.2)
    y = x
    for k, ax in enumerate(axs, start=1):
        y = t(y)
        arrow_axes(ax, (0, 1.05), (0, 1.12), xticks=(0, 1), yticks=(0, 1), title=rf"$t^{{\circ {k}}}$")
        ax.plot(x, y, color=TEAL, lw=LW * 0.8)
    save(fig, "s1-tent", OUT)


def compute():
    # (name, year, FLOP), read off the original figure (Epoch AI data); highlighted = landmarks named in the text
    M = [("AlexNet", 2012.7, 4.7e17, True), ("Transformer", 2017.45, 2.3e19, False),
         ("BERT-Large", 2018.8, 2.9e20, False), ("GPT-2", 2019.1, 1.5e21, False),
         ("AlphaGo Zero", 2017.8, 3.4e23, False), ("GPT-3", 2020.4, 3.1e23, True),
         ("Chinchilla", 2022.2, 5.8e23, False), ("PaLM", 2022.3, 2.5e24, False),
         ("Llama 2 70B", 2023.55, 8.1e23, False), ("GPT-4", 2023.2, 2.1e25, False),
         ("Gemini 1.0 Ultra", 2023.95, 5.0e25, False), ("Llama 3.1 405B", 2024.55, 3.8e25, False)]
    off = {"AlexNet": (0.25, 0, "left"), "Transformer": (-0.25, 0.35, "right"), "BERT-Large": (0.3, -0.2, "left"),
           "GPT-2": (-0.25, 0.25, "right"), "AlphaGo Zero": (-0.25, 0.3, "right"), "GPT-3": (0.3, -0.35, "left"),
           "Chinchilla": (-0.25, 0.3, "right"), "PaLM": (-0.25, 0.25, "right"), "Llama 2 70B": (0.3, -0.3, "left"),
           "GPT-4": (-0.25, 0.25, "right"), "Gemini 1.0 Ultra": (-0.25, 0.25, "right"),
           "Llama 3.1 405B": (0.3, -0.15, "left")}
    fig, ax = plt.subplots(figsize=(10, 7.4))
    arrow_axes(ax, (2011.8, 2025.6), (1e17, 1e26), xticks=range(2012, 2026, 2), yticks=[1e17, 1e19, 1e21, 1e23, 1e25],
               yticklabels=[r"$10^{17}$", r"$10^{19}$", r"$10^{21}$", r"$10^{23}$", r"$10^{25}$"],
               xlabel=r"$\mathrm{publication\ date}$", ylabel=r"$\mathrm{training\ compute\ (FLOP,\ log\ scale)}$",
               log_y=True)
    yrs = np.array([2011.8, 2025.3])
    ax.plot(yrs, 4.7e17 * 5.0 ** (yrs - 2012.7), ls=(0, (5, 3)), color=GREY, lw=2.4)   # x5 per year
    for name, yr, fl, hi in M:
        col = RED if hi else BLUE
        ax.plot(yr, fl, "o", ms=11, color=col, zorder=5)
        dx, dy, ha = off[name]
        ax.text(yr + dx, fl * 10 ** dy, name, color=col, fontsize=16, ha=ha, va="center", family=SANS,
                fontweight="bold" if hi else "normal")
    ax.text(2020.2, 2e18, r"$\mathrm{trend:}\ \times 5\ \mathrm{per\ year}$", fontsize=20, color="#555555")
    save(fig, "s1-compute", OUT)


if __name__ == "__main__":
    steps_bumps(); activations(); activations(derivs=False); tent(); compute()
    print("wrote", OUT)
