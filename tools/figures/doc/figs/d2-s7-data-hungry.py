"""d2-s7-data-hungry: little built in, so data hungry (slide "Limits / Little built in, so data hungry").
ImageNet top-1 accuracy (%) after pretraining on a small or a large image collection, from Dosovitskiy et al. 2021,
"An Image is Worth 16x16 Words" (ICLR 2021):
  Table 5 (ImageNet column, pretrained on ImageNet-1k, 1.3M images): ViT-B/16 77.9, ViT-L/16 76.5
  Table 2 (ImageNet column, pretrained on JFT-300M, 300M images):    ViT-L/16 87.76, BiT-L (ResNet152x4) 87.54
Only these four numbers are used. Read: on little data the bigger ViT does worse (it overfits); on a lot of data a
ViT edges past the best CNN trained on the same data.
Frames (one canvas):
  -1  ImageNet only: ViT-B/16 vs ViT-L/16, the bigger one loses
  -2  add JFT-300M: ViT-L/16 vs the CNN BiT-L, the ViT edges ahead
  -alt the same four points with ViT-L/16 joined across the two data sizes (the same model, 1.3M -> 300M images)
Colours: ViT plum (attention), CNN grey; the bigger ViT drawn with a bigger marker."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Circle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, C_ATT, tint, W, T, snap, write_gif

PTS = {  # (column, model, accuracy)
    "small": [("ViT-B/16", 77.9), ("ViT-L/16", 76.5)],
    "large": [("BiT-L (CNN)", 87.54), ("ViT-L/16", 87.76)],
}
CW, CH = 1900, 1180
Y_LO, Y_HI = 72.0, 91.0
YP0, YP1 = 1000, 170                 # pixel y of Y_LO, Y_HI
XA = 230                             # y axis
XC = {"small": 720, "large": 1440}   # column centres
DX = 120                             # the two models of a column sit left and right of the centre


def yp(v):
    return YP0 + (v - Y_LO) / (Y_HI - Y_LO) * (YP1 - YP0)


def style(model):
    if model.startswith("BiT"):
        return "#8a8a8a", 30
    return (tint(C_ATT, .55), 26) if "B/16" in model else (C_ATT, 40)


def point(c, col, k, model, v, below=False):
    x = XC[col] + (-DX if k == 0 else DX)
    fc, r = style(model)
    c.ax.add_patch(Circle((x, yp(v)), r, fc=fc, ec="white", lw=3, zorder=5))
    if below:
        c.text(x, yp(v) + r + 34, rf"${v:g}$", fs=34)
        c.text(x, yp(v) + r + 84, W(model), fs=27, color=MUTED)
        return x
    side, ha = (-1, "right") if k == 0 else (1, "left")
    xt = x + side * (r + 22)
    c.text(xt, yp(v) - 24, rf"${v:g}$", fs=34, ha=ha)
    c.text(xt, yp(v) + 26, W(model), fs=27, ha=ha, color=MUTED)
    return x


def axes(c, k=2):
    c.ax.plot([XA, XA], [YP0 + 20, YP1 - 30], color=INK, lw=2.6, zorder=2)
    for v in (75, 80, 85, 90):
        c.ax.plot([XA - 12, XA], [yp(v)] * 2, color=INK, lw=2.4)
        c.ax.plot([XA + 10, CW - 60], [yp(v)] * 2, color="#ececec", lw=1.6, zorder=0)
        c.text(XA - 24, yp(v), rf"${v}$", fs=28, ha="right")
    c.text(XA - 24, YP1 - 75, W("ImageNet top-1, %"), fs=27, ha="left", color=MUTED)
    for col, (l1, l2) in (("small", ("pretrained on ImageNet", "1.3M images")),
                          ("large", ("pretrained on JFT-300M", "300M images"))):
        ghost = col == "large" and k < 2
        c.text(XC[col], YP0 + 70, W(l1), fs=29, color="#c9c9c9" if ghost else INK)
        c.text(XC[col], YP0 + 122, W(l2), fs=27, color="#c9c9c9" if ghost else MUTED)
    c.text(CW - 40, 60, W("Dosovitskiy et al. 2021"), fs=23, ha="right", color="#9a9a9a")


def draw(k, joined=False):
    c = Canvas(CW, CH)
    axes(c, k)
    for j, (m, v) in enumerate(PTS["small"]):
        point(c, "small", j, m, v, below=j == 1)
    c.text(XC["small"] + DX - 60, yp(82.4), T("bigger ViT, worse:"), fs=28, ha="right", color=C_ATT)
    c.text(XC["small"] + DX - 60, yp(82.4) + 50, T("it overfits"), fs=28, ha="right", color=C_ATT)
    if k >= 2:
        for j, (m, v) in enumerate(PTS["large"]):
            point(c, "large", j, m, v)
        c.text(XC["large"], yp(89.9), T("ViT edges past the best CNN"), fs=28, color=C_ATT)
    if joined:
        x0, x1 = XC["small"] + DX, XC["large"] + DX
        c.ax.annotate("", xy=(x1 - 32, yp(87.76) + 24), xytext=(x0 + 30, yp(76.5) - 22),
                      arrowprops=dict(arrowstyle="-|>", mutation_scale=30, lw=3.4, color=DARK, ls=(0, (6, 4)),
                                      shrinkA=0, shrinkB=0), zorder=3)
        xm, ym = (x0 + x1) / 2, (yp(76.5) + yp(87.76)) / 2
        c.text(xm + 60, ym + 70, T("same ViT-L/16,"), fs=27, ha="left", color=DARK)
        c.text(xm + 60, ym + 120, T("230 times the data"), fs=27, ha="left", color=DARK)
    return c


if __name__ == "__main__":
    name = "d2-s7-data-hungry"
    frames = [snap(draw(k), f"{name}-{k}") for k in (1, 2)]
    write_gif(frames, [3000, 5000], f"{name}.gif")
    draw(2).save(name, OUT)
    draw(2, joined=True).save(f"{name}-alt", OUT)
    print(name, "done; ViT-L gain", round(87.76 - 76.5, 2), "data ratio", round(300 / 1.3))
