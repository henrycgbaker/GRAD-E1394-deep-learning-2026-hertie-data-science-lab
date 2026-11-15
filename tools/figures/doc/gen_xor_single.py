"""s1-xor-single: the XOR problem on its own, styled like one panel of s1-linsep (title 'XOR (x1, x2)').
Two grey dashed candidate lines, as in the input-space panel of s1-xor: neither separates the classes.
Run: python gen_xor_single.py [outdir]"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines
from gen_neuron_xor import logic_axes, mark, dashed, CLS_COL

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
fig, ax = plt.subplots(1, 1, figsize=(6.8, 7.8), dpi=150)
fig.subplots_adjust(left=0.17, right=0.97, bottom=0.27, top=0.9)
logic_axes(ax, r"$\mathrm{XOR}\,(x_1, x_2)$")
dashed(ax, (-0.6, 0.95), (0.95, -0.6), "#9a9a9a")
dashed(ax, (0.05, 1.7), (1.7, 0.05), "#9a9a9a")
for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    mark(ax, a, b, a ^ b)
for x, cls, lab in ((0.22, 0, r"$\mathrm{class}\ 0$"), (0.57, 1, r"$\mathrm{class}\ 1$")):
    fig.lines.append(matplotlib.lines.Line2D([x], [0.038], marker="^" if cls else "o", ms=18, mfc="white",
                                             mec=CLS_COL[cls], mew=4, transform=fig.transFigure))
    fig.text(x + 0.045, 0.038, lab, fontsize=26, va="center")
fig.savefig(f"{OUT}/s1-xor-single.svg", facecolor="white")
fig.savefig(f"{OUT}/s1-xor-single.png", dpi=250, facecolor="white")
