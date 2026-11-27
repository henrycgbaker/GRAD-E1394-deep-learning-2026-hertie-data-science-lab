"""d2-s5-output-heads: 'Same state, different heads' for sequences, built on Day 1 S2's three-heads figure
(s2-three-heads-steps.py) as a template: three panels, the same body in each (here a recurrent layer: the token
x_t in, the state h_t with its loop back from h_{t-1}), a different head on top. The head's width and its
activation follow from what each output is:
  regression       width 1, identity   y-hat_t in R            e.g. next hour's electricity demand (GW)
  yes/no           width 1, sigmoid    P(y = 1)                e.g. is the review positive? (read at the last step)
  one of K         width K, softmax    p_1 .. p_K (sum = 1)    e.g. the next word: K = V, one probability per word
Colours as Day 2's stage figures: x_t -> h_t weights blue, the loop terracotta, the head (W_hy) ochre,
activations red. Frames (one GIF): 0 everything; 1 the body only (the same h_t in all three); 2, 3, 4 one head
each. Run: python d2-s5-output-heads.py [outdir]"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from matplotlib.colors import to_rgb, to_hex
from matplotlib.patches import Polygon, Circle, FancyBboxPatch, FancyArrowPatch
from nn_style import Canvas, EDGE, BLUE, TERRA, OCHRE
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, GH, MUTED = "#b3302f", "#d9d9d9", "#8a8a8a"
NAME = "d2-s5-output-heads"
# How the previous state h_{t-1} is drawn "behind" h_t. "" = the original (a paler row down-right of h_t);
#   "A" a receding floor: h_{t-1} smaller and paler up-right behind h_t, on a faint perspective plane, dense W_hh fan
#   "B" a ghost trail: h_{t-1}, h_{t-2}, ... fading copies of the row receding diagonally, soft dense W_hh fans
#   "C" stacked sheets: each state on its own card, earlier cards tucked behind, one W_hh ribbon arrow forward
# Set with the env var BEHIND=A|B|C (or BEHIND=all for all three); outputs get the suffix -A / -B / -C.
BEHIND = os.environ.get("BEHIND", "B")       # chosen: B (ghost trail)


def mix(c_, t, bg="#ffffff"):
    """Colour c_ faded towards bg: t = 1 is c_ itself, t = 0 is bg (distance haze for things further back)."""
    a, b = to_rgb(c_), to_rgb(bg)
    return to_hex([b[i] + (a[i] - b[i]) * t for i in range(3)])


def cased(c, p, q, rp, rq, color, lw, head, z=2.0):
    """A front-plane arrow with a white casing under it, so it visibly passes in front of what is behind."""
    c.arrow(p, q, rp, rq, color="white", lw=lw + 5.5, head=head, z=z - 0.1)
    c.arrow(p, q, rp, rq, color=color, lw=lw, head=head, z=z)


def behind(c, cx, xh, Yh, R, on, mode):
    """The recurrent input drawn in depth behind the h_t row (modes A, B, C; see BEHIND). on: body lit."""
    col = lambda c_: c_ if on else GH                                         # noqa: E731
    row = lambda dx, dy, s: [cx + dx + (a - cx) * s for a in xh]              # noqa: E731
    if mode == "A":
        dx, dy, s = 62, -150, 0.70
        xb, Yb, RB = row(dx, dy, s), Yh + dy, R * s
        # the floor both rows stand on: a plane receding to a vanishing point up-right, fading with distance
        fl, fr, bl, br = xh[0] - 62, xh[-1] + 62, xb[0] - 62 * s, xb[-1] + 62 * s
        N = 30
        for i in range(N):
            u0, u1 = i / N, (i + 1) / N + 0.004
            f = lambda u, a, b: a + (b - a) * u                               # noqa: E731
            ext = 1.42                                                        # the floor runs on past h_{t-1}
            ya, yb_ = f(u0 * ext - 0.24, Yh, Yb), f(u1 * ext - 0.24, Yh, Yb)
            pts = [(f(u0 * ext - 0.24, fl, bl), ya), (f(u0 * ext - 0.24, fr, br), ya), (f(u1 * ext - 0.24, fr, br), yb_), (f(u1 * ext - 0.24, fl, bl), yb_)]
            c.ax.add_patch(Polygon(pts, closed=True, fc=mix(col(TERRA), 0.17 * (1 - u0) ** 1.3 + 0.015), ec="none", zorder=0.1))
        for a in xb:
            for b in xh:
                c.arrow((a, Yb), (b, Yh), RB, R, color=mix(col(TERRA), 0.72), lw=1.5, head=12, z=0.6)
        for a in xb:
            c.node((a, Yb), RB, icon="tanh", lw=2.6, ec=col("#a9a9a9"), icon_color=col("#e2a3a2"), z=0.8)
        c.text(xb[-1] + RB + 12, Yb - 4, r"$\mathbf{h}_{t-1}$", fs=22, color=col(TERRA), ha="left")
    elif mode == "B":
        steps = [(58, -122, 0.74, 0.80), (102, -198, 0.52, 0.45)]             # dx, dy, scale, ink
        prev_x, prev_y, prev_r = xh, Yh, R
        for k, (dx, dy, s, ink) in enumerate(steps):
            xb, Yb, RB = row(dx, dy, s), Yh + dy, R * s
            for a in xb:
                for b in prev_x:
                    c.arrow((a, Yb), (b, prev_y), RB, prev_r, color=mix(col(TERRA), ink * (0.95 if k == 0 else 0.75)),
                            lw=1.6 * s ** 0.5 * (1 if k == 0 else 0.8), head=12 * s ** 0.5, z=0.6 - 0.1 * k, gap=4)
            for a in xb:
                c.node((a, Yb), RB, icon="tanh", lw=3.2 * s, ec=mix(col("#555555"), ink * 0.62),
                       icon_color=mix(col(ACT), ink * 0.55), z=0.8 - 0.1 * k)
            c.text(xb[-1] + RB + 10, Yb - 2, rf"$\mathbf{{h}}_{{t-{k + 1}}}$", fs=22 * s ** 0.45,
                   color=mix(col(TERRA), ink ** 0.6), ha="left")
            prev_x, prev_y, prev_r = xb, Yb, RB
    elif mode == "C":
        def card(x0, y0, hw, hh, ink, z):
            c.ax.add_patch(FancyBboxPatch((x0 - hw, y0 - hh), 2 * hw, 2 * hh, boxstyle=f"round,pad=0,rounding_size={hh * 0.3}",
                                          fc="#f9f8f6", ec=mix(col("#8f8f8f"), ink), lw=1.8, zorder=z))
        HW, HH = 195 + 48, 58
        steps = [(30, -92, 0.84, 0.85), (54, -168, 0.70, 0.45)]
        for k, (dx, dy, s, ink) in reversed(list(enumerate(steps))):
            xb, Yb, RB = row(dx, dy, s), Yh + dy, R * s
            zc = 0.5 - 0.15 * k
            card(cx + dx, Yb, HW * s, HH * s, ink, zc)
            for a in xb:
                c.node((a, Yb), RB, icon="tanh", lw=3.4 * s, ec=mix(col("#555555"), ink * 0.62),
                       icon_color=mix(col(ACT), ink * 0.55), z=zc + 0.02)
        c.ax.add_patch(FancyBboxPatch((cx - HW, Yh - HH), 2 * HW, 2 * HH, boxstyle=f"round,pad=0,rounding_size={HH * 0.3}",
                                      fc="white", ec=col("#8f8f8f"), lw=1.8, zorder=0.7))
        # one ribbon for W_hh: out of the card behind, round its right-hand end, forward into the h_t card
        (dx, dy, s, _) = steps[0]
        xr = cx + dx + HW * s
        c.ax.add_patch(FancyArrowPatch((xr + 3, Yh + dy + 14), (cx + HW + 5, Yh - 6), arrowstyle="-|>", mutation_scale=20,
                                       lw=3.2, color=col(TERRA), connectionstyle="arc3,rad=-1.0", zorder=0.9,
                                       joinstyle="miter", shrinkA=0, shrinkB=0, capstyle="round"))
        c.text(xr + 9, Yh + dy - 24, r"$\mathbf{h}_{t-1}$", fs=21, color=col(TERRA), ha="left")

PANELS = [  # cx, title, width (output units), squash, output, example
    (360, r"Regression", 1, None, r"$\hat{y}_t \in \mathbb{R}$", r"next hour's demand (GW)"),
    (1050, r"Binary\ classification", 1, "sigmoid", r"$P(y = 1)$", r"is the review positive?"),
    (1740, r"Multi-class\ classification", 3, "softmax", r"$p_1 \dots p_K\ \ (\mathrm{sum} = 1)$", r"the next word (K = V)")]
WIDTH = {1: r"$\mathrm{width}\ 1$", 3: r"$\mathrm{width}\ K$"}


def heads(lit, stem, mode=BEHIND):
    """lit: set of panel indices whose head is drawn in colour; 'body' in lit lights the bodies."""
    c = Canvas(2120, 1180)
    R = 34
    body = "body" in lit
    for p, (cx, title, k, squash, out, ex) in enumerate(PANELS):
        head = p in lit
        col = lambda on, c_: c_ if on else GH                                 # noqa: E731
        xin = [cx - 120, cx, cx + 120]
        xh = [cx - 195, cx - 65, cx + 65, cx + 195]
        xo = [cx] if k == 1 else [cx - 160, cx, cx + 160]
        Yi, Yh, Yo = 1010, 680, 410
        for a in xin:
            for b in xh:
                c.arrow((a, Yi), (b, Yh), R, R, color=col(body, BLUE), lw=2.2, head=16)
        for a in xh:
            for b in xo:
                if mode:    # the head passes in front of the states behind: a white casing under each arrow
                    cased(c, (a, Yh), (b, Yo), R, R, col(head, OCHRE), 2.6, 18)
                else:
                    c.arrow((a, Yh), (b, Yo), R, R, color=col(head, OCHRE), lw=2.6, head=18)
        if mode:
            behind(c, cx, xh, Yh, R, body, mode)
        else:
            # the recurrent input: the whole previous state h_{t-1}, a row of units set back at an angle behind
            # h_t (smaller, paler), every unit feeding every unit of h_t through W_hh (terracotta)
            DXB, DYB, RB = 40, 140, R * 0.74
            xb = [a + DXB for a in xh]
            Yb = Yh + DYB
            for a in xb:
                for b in xh:
                    c.arrow((a, Yb), (b, Yh), RB, R, color=col(body, TERRA), lw=1.7, head=13, z=1)
            for a in xb:
                c.node((a, Yb), RB, icon="tanh", lw=3, ec=col(body, "#b9b9b9"), icon_color=col(body, "#e2a3a2"), z=1)
            c.text(xb[-1] + RB + 10, Yb + RB + 14, r"$\mathbf{h}_{t-1}$", fs=22, color=col(body, TERRA), ha="left")
        for a in xin:
            c.node((a, Yi), R, lw=4, ec=col(body, EDGE))
        for a in xh:
            c.node((a, Yh), R, icon="tanh", lw=4, ec=col(body, EDGE), icon_color=col(body, ACT))
        for a in xo:
            ic = {"sigmoid": "sigmoid", "softmax": "exp", None: "identity"}[squash]
            c.node((a, Yo), R + 6, icon=ic, lw=4.5, ec=col(head, OCHRE), icon_color=col(head, ACT))
        if k > 1:
            c.text(cx + 80, Yo, r"$\cdots$", fs=22, color=col(head, EDGE))
        c.text(xin[0] - 70, Yi, r"$\mathbf{x}_t$", fs=26, color=col(body, EDGE), ha="right")
        c.text(xh[0] - 70, Yh, r"$\mathbf{h}_t$", fs=26, color=col(body, EDGE), ha="right")
        lab = {None: r"$\mathrm{identity}$", "sigmoid": r"$\mathrm{sigmoid}\ \sigma$", "softmax": r"$\mathrm{softmax}$"}
        c.text(cx, Yo - 85, lab[squash] + r"$,\ $" + WIDTH[k], fs=24, color=col(head, OCHRE))
        c.text(cx, Yo - 150, out, fs=28, color=col(head, EDGE))
        # (examples removed from the figure: they live in the slide text)
        ttl = "-".join(rf"$\mathbf{{{part}}}$" for part in title.split("-"))   # a real hyphen, not a maths minus
        c.text(cx, 60, ttl, fs=29, color=col(head or lit == {"body"}, EDGE), fontweight="bold")
    for xd in (705, 1395):
        c.ax.plot([xd, xd], [120, 1070], ls=(0, (2, 4)), color="#cccccc", lw=2)
    c.save(stem, OUT)
    return os.path.join(OUT, stem + ".png")


if __name__ == "__main__":
    FRAMES = [{"body", 0, 1, 2}, {"body"}, {"body", 0}, {"body", 1}, {"body", 2}]
    for mode in (["A", "B", "C"] if BEHIND.lower() == "all" else [BEHIND]):
        name = NAME + (f"-{mode}" if mode else "")
        paths = [heads(on, f"{name}-{i}", mode) for i, on in enumerate(FRAMES)]
        ims = [Image.open(p).convert("RGB") for p in paths]
        ims[0].save(os.path.join(OUT, f"{name}.gif"), save_all=True, append_images=ims[1:],
                    duration=[2500, 2000, 2200, 2200, 3000], loop=0)
        print("wrote", paths)
