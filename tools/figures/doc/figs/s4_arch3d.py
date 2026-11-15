"""s4_arch3d: inside-the-network drawings of LeNet, AlexNet, VGG-16, ResNet-18 and ViT, in the style of the
companion-notes LeNet figure (stacks of feature maps, one window traced to the next layer), redrawn in house style.
Colour rule: input image grey (the EuroSAT tile), feature maps plum (depth of colour alternates slice to slice),
the window a layer looks through gold, dense layers neutral grey bars, skip connections dark arrows.
Labels: operation above each stack, its shape (C x H x W) below in muted grey; the story goes in the caption."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.patches import Polygon, FancyArrowPatch, FancyBboxPatch
from s34_common import Canvas, rect, tint, harrow, PLUM, OCHRE, MUTED, TEXT, EDGE, BLUE, OUT

TILE = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("RGB"))
GREY = np.array(Image.open(f"{OUT}/s4-eurosat-highway-1.jpg").convert("L"))
DX, DY = 11, 8          # offset between slices of a stack (back slices sit up-left)
GAP = 110               # horizontal gap between stages
POS = [(0.32, 0.32), (0.62, 0.66)]


def T(s):
    s = s.replace(" ", r"\ ").replace("×", r"\times ")
    return r"$\mathrm{" + s + "}$"


def nslices(C):
    return int(np.clip(round(1.7 * np.log2(max(C, 1))), 1, 12))


class Arch:
    def __init__(self, W, H, s0, smax=330, smin=70, cy=None):
        self.c = Canvas(W, H)
        self.s0, self.smax, self.smin = s0, smax, smin
        self.x = 60
        self.cy = cy or H / 2 + 20
        self.prev = None          # (front-face x, y, side) of the last stack, for the window lines
        self.k = 0

    def side(self, s):
        return self.smin + (self.smax - self.smin) * (s / self.s0) ** 0.6

    def labels(self, xc, ytop, ybot, top, bot):
        if top:
            self.c.text(xc, ytop - 34, T(top), fs=24)
        if bot:
            self.c.text(xc, ybot + 34, bot, fs=21, color=MUTED)

    def stack(self, C, s, top="", bot=None, kind="map", window=None, gap=GAP):
        """Draw C maps of size s x s. window = kernel size k: trace a k x k window on the previous stack
        to one unit on this one."""
        c, n, a = self.c, nslices(C), self.side(s)
        x0, y0 = self.x, self.cy - a / 2 - (n - 1) * DY / 2 + (n - 1) * DY   # front face top-left
        for k in range(n - 1, -1, -1):        # back to front
            xs, ys = x0 + 0 * k, y0 - k * DY
            xs = self.x + (n - 1 - k) * 0 + (n - 1 - k) * 0
        for i in range(n):                    # i = 0 back ... n-1 front
            xs = self.x + i * DX
            ys = self.cy - a / 2 - (n - 1 - i) * DY + (n - 1) * DY / 2
            if kind == "input" and i == n - 1:
                img = TILE if C == 3 else GREY
                c.ax.imshow(img, cmap=None if C == 3 else "gray", extent=(xs, xs + a, ys + a, ys), zorder=2 + i,
                            interpolation="nearest")
                rect(c, xs, ys, a, a, fc="none", ec=EDGE, lw=2.2, z=2 + i)
            else:
                fc = (tint("#888888", 0.35 + 0.25 * ((n - 1 - i) % 2)) if kind == "input"
                      else tint(PLUM, 0.22 + 0.22 * ((n - 1 - i) % 2 == 0)))
                rect(c, xs, ys, a, a, fc=fc, ec=EDGE, lw=1.6, z=2 + i)
        fx, fy = self.x + (n - 1) * DX, self.cy - a / 2 + (n - 1) * DY / 2
        top_y = self.cy - a / 2 - (n - 1) * DY / 2
        if window and self.prev is not None:
            px, py, pa, ps = self.prev
            w = max(pa * window / ps, 10)
            pp = POS[self.k % 2]
            qq = POS[(self.k + 1) % 2]
            wx, wy = px + pa * pp[0] - w / 2, py + pa * pp[1] - w / 2
            rect(c, wx, wy, w, w, fc=tint(OCHRE, 0.35), ec=OCHRE, lw=3, z=40)
            u = max(a / s, 8)
            ux, uy = fx + a * qq[0] - u / 2, fy + a * qq[1] - u / 2
            self.k += 1
            rect(c, ux, uy, u, u, fc=tint(OCHRE, 0.6), ec=OCHRE, lw=3, z=40)
            for (p, q) in (((wx + w, wy), (ux, uy)), ((wx + w, wy + w), (ux, uy + u))):
                c.ax.plot([p[0], q[0]], [p[1], q[1]], color=OCHRE, lw=2.2, zorder=39)
        self.labels(self.x + ((n - 1) * DX + a) / 2, top_y, fy + a, top,
                    bot if bot is not None else rf"${C} \times {s} \times {s}$")
        self.prev = (fx, fy, a, s)
        left = self.x
        self.x += (n - 1) * DX + a + gap
        return left, self.x - gap

    def dense(self, units, top="dense", hmax=None, gap=70, first=False):
        c = self.c
        hmax = hmax or self.smax * 0.95
        h = 60 + (hmax - 60) * np.log10(units) / np.log10(4096)
        w = 36
        x0, y0 = self.x, self.cy - h / 2
        if self.prev is not None:
            px, py, pa, _ = self.prev
            pr = px + pa if not first else px + pa
            c.ax.plot([pr, x0], [py, y0], color=MUTED, lw=1.8, zorder=1)
            c.ax.plot([pr, x0], [py + (pa if first else pa), y0 + h], color=MUTED, lw=1.8, zorder=1)
        rect(c, x0, y0, w, h, fc=tint("#888888", 0.25), ec=EDGE, lw=2, z=5)
        self.labels(x0 + w / 2, y0, y0 + h, top, rf"${units:,}$".replace(",", "{,}"))
        self.prev = (x0 - (0), y0, w, None)
        self.prev = (x0, y0, w, None)
        self.prev = (x0 + 0, y0, w, None)
        self._dense_prev = (x0, y0, w, h)
        self.prev = (x0, y0, w, None)
        self.prev_h = h
        self.x += w + gap
        return x0, x0 + w

    def save(self, stem):
        self.c.save(stem, OUT)


def dense_chain(A, units, first_top="dense"):
    """Dense bars joined by trapezoids (the previous bar's top and bottom to the next one's)."""
    c = A.c
    for j, u in enumerate(units):
        if j == 0:
            # from the last feature-map stack: lines from its front face corners
            px, py, pa, _ = A.prev
            hmax = A.smax * 0.95
            h = 60 + (hmax - 60) * np.log10(u) / np.log10(4096)
            x0, y0 = A.x, A.cy - h / 2
            c.ax.plot([px + pa, x0], [py, y0], color=MUTED, lw=1.8, zorder=1)
            c.ax.plot([px + pa, x0], [py + pa, y0 + h], color=MUTED, lw=1.8, zorder=1)
        else:
            px, py, pw, ph = last
            hmax = A.smax * 0.95
            h = 60 + (hmax - 60) * np.log10(u) / np.log10(4096)
            x0, y0 = A.x, A.cy - h / 2
            c.ax.plot([px + pw, x0], [py, y0], color=MUTED, lw=1.8, zorder=1)
            c.ax.plot([px + pw, x0], [py + ph, y0 + h], color=MUTED, lw=1.8, zorder=1)
        w = 36
        rect(c, x0, y0, w, h, fc=tint("#888888", 0.25), ec=EDGE, lw=2, z=5)
        A.labels(x0 + w / 2, y0, y0 + h, first_top if j == 0 else "dense", rf"${u:,}$".replace(",", "{,}"))
        last = (x0, y0, w, h)
        A.x += w + 150
    return last


def skip_arc(A, x1, x2, ytop, label=None):
    c = A.c
    c.ax.add_patch(FancyArrowPatch((x1, ytop), (x2, ytop), arrowstyle="-|>", mutation_scale=22, lw=3,
                                   color="#4a4a4a", connectionstyle="arc3,rad=-0.35", zorder=50,
                                   shrinkA=0, shrinkB=0))


def lenet():
    A = Arch(2900, 640, 28, smax=300, smin=80)
    A.stack(1, 28, "input", kind="input")
    A.stack(6, 28, "conv 5×5", window=5)
    A.stack(6, 14, "pool", window=2)
    A.stack(16, 10, "conv 5×5", window=5)
    A.stack(16, 5, "pool", window=2)
    dense_chain(A, [120, 84, 10])
    A.save("s4-arch3d-lenet")


def alexnet():
    A = Arch(4200, 680, 224, smax=330, smin=70)
    A.stack(3, 224, "input", kind="input")
    A.stack(96, 55, "conv 11×11", window=11)
    A.stack(96, 27, "pool", window=3)
    A.stack(256, 27, "conv 5×5", window=5)
    A.stack(256, 13, "pool", window=3)
    A.stack(384, 13, "conv 3×3", window=3, gap=60)
    A.stack(384, 13, "conv 3×3", window=3, gap=60)
    A.stack(256, 13, "conv 3×3", window=3)
    A.stack(256, 6, "pool", window=3)
    dense_chain(A, [4096, 4096, 1000])
    A.save("s4-arch3d-alexnet")


def vgg():
    A = Arch(4900, 680, 224, smax=330, smin=70)
    A.stack(3, 224, "input", kind="input")
    for C, s in ((64, 224), (128, 112), (256, 56), (512, 28), (512, 14)):
        n = 2 if C <= 128 else 3
        A.stack(C, s, f"{n}× conv 3×3", window=3, gap=55)
        A.stack(C, s // 2, "pool", window=2)
    dense_chain(A, [4096, 4096, 1000])
    A.save("s4-arch3d-vgg")


def resnet():
    A = Arch(3400, 760, 224, smax=330, smin=70, cy=430)
    A.stack(3, 224, "input", kind="input")
    A.stack(64, 112, "conv 7×7", window=7)
    A.stack(64, 56, "pool", window=3)
    for C, s in ((64, 56), (128, 28), (256, 14), (512, 7)):
        l, r = A.stack(C, s, "residual ×2", window=3, gap=130)
        a = A.side(s)
        yt = A.cy - a / 2 - (nslices(C) - 1) * DY / 2 - 75
        skip_arc(A, l - 40, r + 40, yt)
    # global average pooling: one number per channel
    px, py, pa, _ = A.prev
    A.x += 40
    dense_chain(A, [512, 1000], first_top="avg pool")
    A.save("s4-arch3d-resnet")


def vit():
    c = Canvas(3700, 680)
    cy = 360
    S = 330
    x0, y0 = 150, cy - S / 2
    c.ax.imshow(TILE, extent=(x0, x0 + S, y0 + S, y0), zorder=2, interpolation="nearest")
    for k in range(1, 4):
        c.ax.plot([x0 + k * S / 4] * 2, [y0, y0 + S], color="white", lw=3, zorder=3)
        c.ax.plot([x0, x0 + S], [y0 + k * S / 4] * 2, color="white", lw=3, zorder=3)
    rect(c, x0, y0, S, S, fc="none", ec=EDGE, lw=2.5, z=4)
    rect(c, x0 + S / 4, y0 + S / 4, S / 4, S / 4, fc="none", ec=OCHRE, lw=4, z=5)
    c.text(x0 + S / 2, y0 - 34, T("input, in patches"), fs=24)
    c.text(x0 + S / 2, y0 + S + 34, r"$196\ \mathrm{patches\ of}\ 3 \times 16 \times 16$", fs=21,
           color=MUTED)
    # tokens: one vector per patch (+ the class token)
    tx = x0 + S + 260
    harrow(c, (x0 + S + 25, cy), (tx - 30, cy), lw=3.4)
    c.text((x0 + S + tx) / 2, cy - 36, T("embed"), fs=21)
    th, tw, tg = 220, 26, 14
    xs = []
    for j in range(10):
        x = tx + j * (tw + tg)
        if j == 7:
            c.text(x + tw / 2, cy, r"$\cdots$", fs=30)
            continue
        fc = tint(OCHRE, 0.55) if j == 0 else tint(PLUM, 0.22 + 0.22 * (j % 2))
        rect(c, x, cy - th / 2, tw, th, fc=fc, ec=EDGE, lw=1.8, z=5)
        xs.append(x)
    tend = tx + 10 * (tw + tg)
    c.text((tx + tend) / 2, cy - th / 2 - 34, T("tokens"), fs=24)
    c.text((tx + tend) / 2, cy + th / 2 + 34, r"$197 \times 768\ \ (\mathrm{class} + 196)$", fs=21, color=MUTED)
    # transformer encoder
    ex = tend + 120
    harrow(c, (tend + 10, cy), (ex - 15, cy), lw=3.4)
    ew, eh = 520, 300
    for k in (2, 1):
        c.ax.add_patch(FancyBboxPatch((ex + k * 14, cy - eh / 2 - k * 14), ew, eh,
                                      boxstyle="round,pad=0,rounding_size=18", fc=tint(BLUE, 0.08), ec=EDGE,
                                      lw=1.6, zorder=2))
    c.ax.add_patch(FancyBboxPatch((ex, cy - eh / 2), ew, eh, boxstyle="round,pad=0,rounding_size=18",
                                  fc=tint(BLUE, 0.16), ec=EDGE, lw=2.5, zorder=3))
    c.text(ex + ew / 2, cy - 30, T("transformer block"), fs=26, z=6)
    c.text(ex + ew / 2, cy + 30, T("attention + MLP"), fs=21, color=MUTED, z=6)
    c.text(ex + ew / 2 + 14, cy - eh / 2 - 28 - 34, T("12 blocks"), fs=24)
    c.text(ex + ew / 2, cy + eh / 2 + 34, r"$197 \times 768$", fs=21, color=MUTED)
    # class token out, then the head
    ox = ex + ew + 200
    harrow(c, (ex + ew + 40, cy), (ox - 15, cy), lw=3.4)
    rect(c, ox, cy - th / 2, tw, th, fc=tint(OCHRE, 0.55), ec=EDGE, lw=1.8, z=5)
    c.text(ox + tw / 2, cy - th / 2 - 34, T("class token"), fs=24)
    c.text(ox + tw / 2, cy + th / 2 + 34, r"$768$", fs=21, color=MUTED)
    hx = ox + tw + 300
    h = 60 + (330 * 0.95 - 60) * np.log10(1000) / np.log10(4096)
    c.ax.plot([ox + tw, hx], [cy - th / 2, cy - h / 2], color=MUTED, lw=1.8, zorder=1)
    c.ax.plot([ox + tw, hx], [cy + th / 2, cy + h / 2], color=MUTED, lw=1.8, zorder=1)
    rect(c, hx, cy - h / 2, 36, h, fc=tint("#888888", 0.25), ec=EDGE, lw=2, z=5)
    c.text(hx + 18, cy - h / 2 - 34, T("dense"), fs=24)
    c.text(hx + 18, cy + h / 2 + 34, r"$1{,}000$", fs=21, color=MUTED)
    c.save("s4-arch3d-vit", OUT)


if __name__ == "__main__":
    for f in (lenet, alexnet, vgg, resnet, vit):
        f()
