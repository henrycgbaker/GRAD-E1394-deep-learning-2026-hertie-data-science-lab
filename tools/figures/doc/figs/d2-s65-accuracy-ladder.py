"""S6.5: illustrative macro-F1 ladder (values read off the original, which is itself illustrative --
the notebook produces the real numbers). Prompting rungs grey, LoRA fine-tune blue (the key idea),
human-human agreement as the ceiling (dashed line)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import matplotlib.pyplot as plt
from plot_style import arrow_axes, save, GREY
from d2_common import OUT, BLUE, MUTED, mtick

labels = [r"$\mathrm{zero\text{-}shot}$", r"$\mathrm{few\text{-}shot}$",
          r"$\mathrm{few\text{-}shot}$" + "\n" + r"$\mathrm{+\ structured}$",
          r"$\mathrm{LoRA}$" + "\n" + r"$(\approx 2\mathrm{k\ labels})$"]
vals = [0.58, 0.71, 0.74, 0.86]          # data read off the original
human = 0.90                             # data read off the original
cols = ["#c4c4c4", "#c4c4c4", "#c4c4c4", BLUE]
fig, ax = plt.subplots(figsize=(8.0, 4.8))
x = range(len(vals))
ax.bar(x, [v - 0.4 for v in vals], bottom=0.4, width=0.62, color=cols, zorder=2)
for xi, v in zip(x, vals):
    top = v == vals[-1]
    ax.text(xi, v - 0.012 if top else v + 0.012, f"${v:.2f}$", ha="center", va="top" if top else "bottom",
            fontsize=19, color="white" if top else MUTED)
ax.axhline(human, color=MUTED, lw=2.2, ls=(0, (5, 3)), zorder=1)
ax.text(3.45, human, r"$\mathrm{human}$" + "\n" + r"$\mathrm{agreement}$", fontsize=18, color=MUTED, va="center", ha="left")
arrow_axes(ax, (-0.55, 3.4), (0.4, 1.0), xticks=x, yticks=[0.4, 0.6, 0.8, 1.0],
           xticklabels=labels, yticklabels=mtick([0.4, 0.6, 0.8, 1.0], "{:.1f}"),
           ylabel=r"$\mathrm{macro\text{-}F}_1$", fs_tick=17)
ax.tick_params(axis="x", length=0)
save(fig, "d2-s65-accuracy-ladder", OUT)
