"""S7 "What attention gives you" (Henry, 2026-11-27: "update this to the new visual style, also make the difference in
grey scale greater to demo the point"): v2 of the bank figure (v1: bank() in d2-s6-attn-unpacked).
Two sentences, 'the river bank' and 'the bank loan'. Left: the same static row x_bank (1 x d, C3 data cells with
their numbers, identical in both rows: same word, same vector). A translucent plum arrow labelled 'attention' (the
overview maps' branch style). Right: the two contextual rows z_bank (1 x d_v), chosen far apart -- near-opposite
signs -- so the grey shading differs at a glance. For that, this figure uses a STRONGER grey ramp than the
C3 default (white at -1 to near-black at +1, numbers white on the dark cells), keeping the C3 grid and frame. Names above (bold), dims below (symbolic), grey captions.
Illustrative numbers (not computed from the running example). Writes d2-s6-c-bank-v2.png."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from c3_style import GRID, FRAME

spec = importlib.util.spec_from_file_location("u", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)

XB = np.array([0.4, -0.3, 0.6, 0.1, -0.5, 0.2, -0.1, 0.3])      # x_bank, static
Z1 = np.array([0.9, -0.8, 0.7, -0.6, 0.4, 0.8, -0.9, 0.2])                            # z_bank in 'the river bank'
Z2 = np.array([-0.8, 0.9, -0.7, 0.8, -0.5, -0.7, 0.9, -0.3])                            # z_bank in 'the bank loan'
S = 66
W_, H_ = 2080, 700           # (Henry: "add more d to z") z_bank now 8 numbers, like x_bank
xX = 520
xZ = xX + 8 * S + 330
YS = [190, 430]
SENTS = [r"$\mathit{the\ river}\ \mathbf{bank}$", r"$\mathit{the}\ \mathbf{bank}\ \mathit{loan}$"]


def row(c, x, y, v):
    """One row vector, strong grey ramp: t = (v + 1) / 2 from #f7f7f7 to #5c5c5c (Henry: "slightly less dark"); C3 inner grid and outer frame."""
    for j, val in enumerate(v):
        t = (val + 1) / 2
        c.ax.add_patch(Rectangle((x + j * S, y), S, S, fc=u.mix("#f7f7f7", "#5c5c5c", 0.05 + 0.9 * t), ec=GRID,
                                 lw=1.6, zorder=2))
        c.text(x + (j + .5) * S, y + S / 2, u.fmt(val, 1), fs=16, color="white" if t > 0.7 else u.INK, z=5)
    c.ax.add_patch(Rectangle((x, y), len(v) * S, S, fc="none", ec=FRAME, lw=1.9, zorder=4, joinstyle="miter"))


def draw():
    c = u.Canvas(W_, H_)
    for k, (sent, z) in enumerate(zip(SENTS, (Z1, Z2))):
        y = YS[k]
        c.text(xX - 40, y + S / 2, sent, fs=32, color=u.INK, ha="right")
        row(c, xX, y, XB)
        row(c, xZ, y, z)
        c.ax.add_patch(FancyArrowPatch((xX + 8 * S + 24, y + S / 2), (xZ - 24, y + S / 2), arrowstyle="-|>",
                                       mutation_scale=30, lw=6, color=u.PLUM, alpha=0.45, shrinkA=0, shrinkB=0,
                                       zorder=2))
        c.text((xX + 8 * S + xZ) / 2, y + S / 2 - 36, r"$\mathrm{attention}$", fs=22, color=u.PLUM)
    u.name(c, xX + 4 * S, YS[0] - 60, r"$\mathbf{x}_{\mathit{bank}}$")
    u.name(c, xZ + 4 * S, YS[0] - 60, r"$\mathbf{z}_{\mathit{bank}}$")
    c.text(xX + 4 * S, YS[1] + S + 40, r"$1 \times d$", fs=22, color=u.MUTED)
    c.text(xZ + 4 * S, YS[1] + S + 40, r"$1 \times d_v$", fs=22, color=u.MUTED)
    c.text(xX + 4 * S, YS[1] + S + 90, r"$\mathrm{static:\ the\ same\ in\ both}$", fs=21, color="#9a9a9a")
    c.text(xZ + 4 * S, YS[1] + S + 90, r"$\mathrm{contextual:\ different\ in\ each}$", fs=21, color="#9a9a9a")
    u.save(c, "d2-s6-c-bank-v2", W_, H_)


if __name__ == "__main__":
    draw()
