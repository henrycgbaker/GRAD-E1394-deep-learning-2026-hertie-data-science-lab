"""d2-s7-finetune-recipe: what fine-tuning a pretrained encoder looks like over one run (slide "What fine-tuning needs").

Top: the learning rate over the training steps, as get_linear_schedule_with_warmup(opt, num_warmup_steps=100,
num_training_steps=2_000) with lr = 2e-5 (the go-deeper code on the same slide): linear warm-up over 100 steps
to 2 x 10^-5, then linear decay to 0 at step 2,000.
Bottom: training loss and held-out loss over the same steps, 3 epochs of ~667 steps. SCHEMATIC curves (labelled so
on the figure), not a real run: training loss keeps falling; held-out loss falls, flattens, and turns up slightly in
epoch 3 - the point to keep the best checkpoint (early stopping).
Colours as Day 1's training curves (s3-training-curves.py): training BLUE solid, held-out TERRA dashed; the
learning rate in dark grey.

Frames (one canvas)
  -1  the learning-rate schedule: short warm-up, then decay
  -2  + training loss over 3 epochs
  -3  + held-out loss, turning up in epoch 3; the best checkpoint marked
  d2-s7-finetune-recipe.png = frame 3; .gif plays 1-3."""
import io
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from plot_style import arrow_axes, LW, SANS
from d2_s6_common import OUT, MUTED, DARK, BLUE, TERRA, write_gif

STEPS, WARM, LR = 2000, 100, 2e-5
EPOCH = STEPS / 3
s = np.linspace(0, STEPS, 801)
lr = np.where(s < WARM, LR * s / WARM, LR * (STEPS - s) / (STEPS - WARM))
train = 0.50 + 1.40 * np.exp(-s / 230) + 0.10 * np.exp(-s / 1400)
held = 0.74 + 1.22 * np.exp(-s / 210) + 0.16 * np.clip((s - 1330) / 670, 0, None) ** 1.5
BEST = s[np.argmin(held)]
assert 1.6 * EPOCH < BEST < 2.2 * EPOCH and held[-1] > held.min() + 0.04, (BEST, held[-1] - held.min())

FS, FT = 17, 14


def draw(k):
    fig = plt.figure(figsize=(6.6, 4.8))
    a1 = fig.add_axes([0.15, 0.62, 0.78, 0.30])
    a2 = fig.add_axes([0.15, 0.13, 0.78, 0.38])
    xt = [0, WARM, EPOCH, 2 * EPOCH, STEPS]
    arrow_axes(a1, (0, 2100), (0, 2.35e-5), xticks=[], yticks=[0, LR], yticklabels=["0", r"$2\times10^{-5}$"],
               fs_tick=FT)
    a1.plot(s, lr, color=DARK, lw=LW, solid_capstyle="round", clip_on=False)
    a1.text(-0.02, 1.13, r"$\mathrm{learning\ rate}$", transform=a1.transAxes, fontsize=FS, ha="left")
    a1.annotate(r"$\mathrm{warm\text{-}up,\ 100\ steps}$", xy=(WARM, LR), xytext=(330, 2.05e-5), fontsize=FT + 1, color=MUTED,
                va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.4))
    a1.text(1150, 1.2e-5, r"$\mathrm{linear\ decay\ to\ 0}$", fontsize=FT + 1, color=MUTED, ha="left", va="center")
    a1.text(STEPS, -0.32e-5, r"$\mathrm{step\ 2{,}000}$", fontsize=FT, color=MUTED, ha="center", va="top")
    arrow_axes(a2, (0, 2100), (0, 2.1), xticks=xt[2:] + [0], xticklabels=["1", "2", "3", "0"], yticks=[],
               fs_tick=FT)
    a2.set_xlabel(r"$\mathrm{epoch}$", fontsize=FS, labelpad=2)
    a2.text(-0.02, 1.07, r"$\mathrm{loss}$", transform=a2.transAxes, fontsize=FS, ha="left")
    a2.text(0.10, 1.07, r"$\mathrm{(schematic)}$", transform=a2.transAxes, fontsize=FT, ha="left", color=MUTED)
    for ax in (a1, a2):
        for e in (EPOCH, 2 * EPOCH):
            ax.axvline(e, color="#dddddd", lw=1.3, zorder=0)
    if k >= 2:
        a2.plot(s, train, color=BLUE, lw=LW, solid_capstyle="round")
        a2.text(1960, train[-1] - 0.10, r"$\mathrm{training}$", fontsize=FT + 1, color=BLUE, ha="right", va="top")
    if k >= 3:
        a2.plot(s, held, color=TERRA, lw=LW, ls=(0, (4, 2.2)))
        a2.text(1960, held[-1] + 0.12, r"$\mathrm{held\text{-}out}$", fontsize=FT + 1, color=TERRA, ha="right",
                va="bottom")
        a2.plot([BEST], [held.min()], "o", ms=9, mfc="white", mec=TERRA, mew=2.4, zorder=5)
        a2.annotate(r"$\mathrm{best:\ keep\ this\ checkpoint}$", xy=(BEST, held.min() + 0.06), xytext=(BEST - 250, 1.55),
                    fontsize=FT + 1, color=DARK, ha="center",
                    arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.6, mutation_scale=14))
    for lab in a1.get_yticklabels() + a2.get_xticklabels():
        lab.set_family(SANS)
    return fig


def grab(fig, stem=None):
    if stem:
        fig.savefig(f"{OUT}/{stem}.png", dpi=250, facecolor="white")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    name = "d2-s7-finetune-recipe"
    frames = [grab(draw(k), f"{name}-{k}") for k in (1, 2, 3)]
    write_gif(frames, [2500, 2500, 4500], f"{name}.gif")
    f = draw(3)
    f.savefig(f"{OUT}/{name}.svg", facecolor="white")
    f.savefig(f"{OUT}/{name}.png", dpi=250, facecolor="white")
    plt.close(f)
    print(name, "best step", BEST, "held-out rise", round(held[-1] - held.min(), 3))
