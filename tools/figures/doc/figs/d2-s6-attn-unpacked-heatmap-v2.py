"""S7 (Henry, 2026-11-27): 'Reading A' heatmap, v2 of d2-s6-c-heatmap (d2-s6-attn-unpacked.heatmap).
Rows are queries, columns are keys, so the labels take their colours: the query words down the left and the
rotated 'queries: who asks' in blue (W_Q / Q), the key words across the top and 'keys: who is looked at' in ochre
(W_K / K), both axis labels bold (Henry), now ABOVE the key words, next to the tokens they name (no label under the matrix). A: prob grey with the
plum glow; row it outlined in plum, as before. Writes d2-s6-c-heatmap-v2.png. Numbers and helpers from
d2-s6-attn-unpacked (imported)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("u", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)
n, IT = u.n, u.IT


def heatmap():
    Sc = 78
    W_, H_ = 1260, 1060
    c = u.Canvas(W_, H_)
    x0, y0 = 390, 300
    u.words_left(c, x0 - 30, y0, Sc, fs=26, color=u.BLUE)
    u.words_top(c, x0, y0 - 24, Sc, fs=26, color=u.OCHRE)
    u.mat(c, x0, y0, u.A, Sc, u.fA, dec=2, fs=16, glowc=u.PLUM)
    u.box(c, x0, y0 + IT * Sc, 1, n, Sc, color=u.PLUM, lw=4.5)
    c.text(x0 + n * Sc / 2, 50, r"$\mathbf{keys:\ who\ is\ looked\ at}$", fs=26, color=u.OCHRE)
    c.ax.text(45, y0 + n * Sc / 2, r"$\mathbf{queries:\ who\ asks}$", fontsize=26, color=u.BLUE, rotation=90,
              ha="center", va="center")
    u.save(c, "d2-s6-c-heatmap-v2", W_, H_)


if __name__ == "__main__":
    heatmap()
