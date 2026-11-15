"""S6: encoder (full) vs decoder (causal) attention masks for 'the court overturned the ban .'.
Row i = query token, column j = key token. Teal = allowed; pale grey with a small cross = masked
(score set to -inf before the softmax, weight 0). The decoder keeps only j <= i."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from d2_common import Canvas, OUT, TEAL, MUTED, EDGE, tint, cell

toks = ["the", "court", "overturned", "the", "ban", "."]
n, s = 6, 105
c = Canvas(2050, 1080)


def grid(x0, y0, causal, name):
    for j, t in enumerate(toks):
        c.text(x0 + (j + .5) * s, y0 - 20, rf"$\mathit{{{t}}}$", fs=24, color=MUTED, ha="left", va="bottom",
               rotation=55, rotation_mode="anchor")
    for i, t in enumerate(toks):
        c.text(x0 - 25, y0 + (i + .5) * s, rf"$\mathit{{{t}}}$", fs=24, ha="right")
        for j in range(n):
            ok = (not causal) or j <= i
            cell(c, x0 + j * s, y0 + i * s, s, s, tint(TEAL, 0.55) if ok else "#f2f2f2", ec="white", lw=4)
            if not ok:
                d = s * 0.16
                cx, cy = x0 + (j + .5) * s, y0 + (i + .5) * s
                c.ax.plot([cx - d, cx + d], [cy - d, cy + d], color="#b0b0b0", lw=2.2, zorder=4)
                c.ax.plot([cx - d, cx + d], [cy + d, cy - d], color="#b0b0b0", lw=2.2, zorder=4)
    c.text(x0 + n * s / 2, y0 + n * s + 70, name, fs=30)


grid(330, 300, False, r"$\mathrm{encoder}$")
grid(1340, 300, True, r"$\mathrm{decoder}$")
c.save("d2-s6-attention-masks", OUT)
