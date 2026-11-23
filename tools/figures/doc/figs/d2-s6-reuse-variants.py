"""S6 variants of three figures drawn for the transformer session, made with those scripts' own draw() functions
(the original scripts and their outputs are unchanged):
  d2-s6-order-blind-x-1..3.png (+ .gif)     d2-s6-order-blind with "E[ids]" relabelled X (S6 has not introduced the
                                            embedding E) and the P caption "P: one vector per position (built in S7)"
  d2-s6-causal-mask-trim-1, -2, -8.png      frames 1, 2 and 8 of d2-s6-causal-mask (scores; + mask; lower-triangular
                                            A) with the empty bottom of the canvas cut (1300 -> 1060 units tall), so
                                            at a fixed slide height the matrices come out about 23% larger;
                                            in frame 2 the small mask M is redrawn at a readable size
  d2-s6-quadratic-cost-trim-1..4.png        d2-s6-quadratic-cost with the empty top and bottom margins cut
                                            (1300 -> 1170 units tall, about 11% larger at a fixed height; the squares
                                            fill the rest of the canvas already)"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2_s6_common import OUT, Canvas, snap, write_gif


def load(stem):
    spec = importlib.util.spec_from_file_location(stem.replace("-", "_"), os.path.join(HERE, f"{stem}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Relabel(Canvas):
    """A Canvas whose text() swaps the transformer-session labels for the S6 ones."""
    SWAP = {r"$E[\mathrm{ids}]$": r"$X$"}

    def text(self, x, y, s, *a, **kw):
        s = self.SWAP.get(s, s)
        if s.startswith(r"$P$") and "position" in s and "(" in s:
            s = r"$P$" + r"$\mathrm{:\ one\ vector\ per\ position\ (built\ in\ S7)}$"
        super().text(x, y, s, *a, **kw)


def crop(c, y0, y1):
    """Keep canvas rows y0..y1 (layout units), same scale."""
    c.ax.set_ylim(y1, y0)
    c.fig.set_size_inches(c.W / 150, (y1 - y0) / 150)
    return c


if __name__ == "__main__":
    ob = load("d2-s6-order-blind")
    ob.Canvas = Relabel
    frames = [snap(ob.draw(k), f"d2-s6-order-blind-x-{k + 1}") for k in range(3)]
    write_gif(frames, [3000, 3500, 5000], "d2-s6-order-blind-x.gif")

    cm = load("d2-s6-causal-mask")
    for k in (0, 1, 7):
        c = cm.draw(k)
        if k == 1:                       # the mask M redrawn larger (the original's is too small to read)
            from matplotlib.patches import Rectangle
            c.ax.add_patch(Rectangle((955, 640), 290, 330, fc="white", ec="none", zorder=20))
            x0, y0, sm = 885, 630, 72
            for i in range(5):
                for j in range(5):
                    f = cm.FUT[i, j]
                    c.ax.add_patch(Rectangle((x0 + j * sm, y0 + i * sm), sm, sm, fc=cm.MASKC if f else "white",
                                             ec="#bdbdbd", lw=1.4, zorder=21))
                    c.text(x0 + (j + .5) * sm, y0 + (i + .5) * sm, r"$-\infty$" if f else r"$0$", fs=16,
                           color="#7a7a7a" if f else cm.INK, z=22)
            c.text(x0 + 2.5 * sm, y0 + 5 * sm + 36, r"$M$", fs=26, z=22)
        c = crop(c, 0, 1060)
        c.fig.savefig(f"{OUT}/d2-s6-causal-mask-trim-{k + 1}.png", dpi=250, facecolor="white")

    qc = load("d2-s6-quadratic-cost")
    for k in range(4):
        c = crop(qc.draw(k), 20, 1190)
        c.fig.savefig(f"{OUT}/d2-s6-quadratic-cost-trim-{k + 1}.png", dpi=250, facecolor="white")
    print("order-blind-x 3, causal-mask-trim 3, quadratic-cost-trim 4")
