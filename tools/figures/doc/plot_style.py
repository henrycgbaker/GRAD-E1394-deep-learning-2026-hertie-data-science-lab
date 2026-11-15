"""
plot_style.py - the standard look for line/scatter plots in the DL workshop (matches the network figures).

  * Computer-Modern maths for titles and axis labels; plain sans tick labels
  * black axes drawn as arrows (no box, no grid), ticks as short marks
  * palette shared with nn_style.py: BLUE (inputs / first quantity), RED (second quantity / class 1),
    TEAL (what the next layer builds), GREY (reference / target), PLUM, OCHRE for extra series
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nn_style import BLUE, TEAL, PLUM, OCHRE, TERRA

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["svg.fonttype"] = "path"
RED = "#b3302f"
GREY = "#9a9a9a"
SANS = "DejaVu Sans"
LW = 3.4          # data lines
AX_LW = 2.6       # axes


def arrow_axes(ax, xlim, ylim, xticks=(), yticks=(), xlabel=None, ylabel=None, title=None,
               xticklabels=None, yticklabels=None, fs_tick=17, fs_label=24, fs_title=24, log_y=False):
    """Arrowed x and y axes at the lower-left corner of (xlim, ylim)."""
    if log_y:
        ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, labelsize=fs_tick)
    kw = dict(arrowstyle="-|>", mutation_scale=20, lw=AX_LW, color="black", shrinkA=0, shrinkB=0, clip_on=False)
    ax.annotate("", xy=(1.03, 0), xytext=(0, 0), xycoords="axes fraction", arrowprops=kw)
    ax.annotate("", xy=(0, 1.04), xytext=(0, 0), xycoords="axes fraction", arrowprops=kw)
    ax.set_xticks(list(xticks))
    ax.set_yticks(list(yticks))
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels)
    if yticklabels is not None:
        ax.set_yticklabels(yticklabels)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_family(SANS)
    # short tick marks drawn by hand so they sit on the arrow axes
    ax.tick_params(axis="both", which="both", length=6, width=AX_LW * 0.7, direction="out", pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=fs_label)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=fs_label)
    if title:
        ax.set_title(title, fontsize=fs_title, pad=12)
    return ax


def save(fig, stem, outdir="."):
    fig.savefig(f"{outdir}/{stem}.svg", facecolor="white", bbox_inches="tight")
    fig.savefig(f"{outdir}/{stem}.png", dpi=250, facecolor="white", bbox_inches="tight")
    plt.close(fig)
