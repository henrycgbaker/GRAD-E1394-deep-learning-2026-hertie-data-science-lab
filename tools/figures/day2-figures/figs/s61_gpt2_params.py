"""S6.1 · Where GPT-2 small's 124,439,808 parameters live (d = 768, N = 12, V = 50,257).
One bar, drawn to scale: token embedding E (V x d), position embedding (1,024 x d), then the
12 blocks split into attention (4d^2 + biases per block) and MLP (8d^2 + biases per block).
Layer norms (38,400 parameters) are too thin to see. Output head is tied to E^T (0 extra).
Counts are exact for the Hugging Face 'gpt2' checkpoint."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

d, N, V, L = 768, 12, 50257, 1024
tok = V * d                                     # 38,597,376
pos = L * d                                     # 786,432
attn = N * ((d * 3 * d + 3 * d) + (d * d + d))  # 28,348,416
mlp = N * ((d * 4 * d + 4 * d) + (4 * d * d + d))  # 56,669,184
ln = N * 4 * d + 2 * d                          # 38,400
total = tok + pos + attn + mlp + ln
assert total == 124_439_808, total

W = 10.0                                        # bar length for the total
s = W / total
fig, ax = canvas(11.2, 2.75)
x0, y0, h = 0.6, 0.85, 0.75

segs = [
    ("token embedding", r"$\mathbf{E}$  ($V \times d$)", tok, tint(GREY, 0.35), GREY),
    ("position", "", pos, tint(GREY, 0.6), GREY),
    ("attention", r"$12 \times 4d^2$", attn, tint(TEAL, 0.55), TEAL),
    ("MLP", r"$12 \times 8d^2$", mlp, tint(BLUE, 0.55), BLUE),
]
x = x0
for name, sub, n, fc, ec in segs:
    w = n * s
    ax.add_patch(Rectangle((x, y0), w, h, fc=fc, ec=WHITE, lw=1.5, zorder=2))
    cx = x + w / 2
    if name == "position":
        # too thin for an inside label: call it out above
        line(ax, [cx, cx], [y0 + h, y0 + h + 0.42], color=GREY, lw=1.0)
        line(ax, [cx - 0.25, cx], [y0 + h + 0.42, y0 + h + 0.42], color=GREY, lw=1.0)
        label(ax, cx - 0.32, y0 + h + 0.42, "position  0.8M", size=SMALL, color=GREY,
              ha="right")
    else:
        label(ax, cx, y0 + h / 2, f"{n / 1e6:.1f}M", size=BASE + 1)
        label(ax, cx, y0 - 0.3, name, size=BASE, color=ec if ec != GREY else INK)
        if sub:
            label(ax, cx, y0 - 0.62, sub, size=SMALL, color=GREY)
    x += w

ax.add_patch(Rectangle((x0, y0), W, h, fc="none", ec=INK, lw=1.4, zorder=3))

# bracket over the 12 blocks
bx0 = x0 + (tok + pos) * s
bx1 = x0 + (tok + pos + attn + mlp) * s
yb = y0 + h + 0.22
ax.plot([bx0, bx0, bx1, bx1], [yb - 0.08, yb, yb, yb - 0.08], color=INK, lw=1.4)
label(ax, (bx0 + bx1) / 2, yb + 0.3, r"$N = 12$ blocks:  85.0M", size=BASE)

label(ax, x0, y0 + h + 1.1, "GPT-2 small:  124.4M parameters", size=BASE + 1, ha="left")

save(fig, "s61_gpt2_params")
