"""s0-map-days (+ .gif): the workshop map, then Day 1 in focus (MLP, images, the loop), then Day 2 (sequences & text,
pretrained models). Same drawing as s0-workshop-map, with the focus as a set of keys.
Based on: The workshop map as layers (house style), with an optional focus: everything outside the focus is greyed out.
  s0-workshop-map       all rows in colour (Intro tab)
  s1-map-mlp            only the MLP box (S1)
  s2-map-loop           only row 1, the training loop (S2)
Row 1 (the loop) TERRA, row 2 (architectures) BLUE, pretrained models TEAL, row 3 (practice) PLUM.
The 'sequences & text' column's boxes and names come from the generator (s0-workshop-map.py: seq_boxes)."""
import sys, io
import importlib.util
from pathlib import Path
from PIL import Image
from s1_common import Canvas, OUT as _OUT, W, box, arr, tint, BLUE, TEAL, PLUM, TERRA, INK

spec = importlib.util.spec_from_file_location("s0_workshop_map", Path(__file__).with_name("s0-workshop-map.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

OUT = sys.argv[1] if len(sys.argv) > 1 else _OUT
G_E, G_F, G_T = "#c9c9c9", "#f7f7f7", "#a8a8a8"     # greyed edge / fill / text


def draw(focus, stem, label=""):
    c = Canvas(2000, 1340 if label else 1260)
    keys = set(focus) if not isinstance(focus, str) else {focus}
    on = lambda k: focus == "all" or k in keys                              # noqa: E731
    E = lambda k, col: col if on(k) else G_E                                # edge colour
    F = lambda k, col, t=0.10: tint(col, t) if on(k) else G_F               # fill
    T = lambda k, col=INK: col if on(k) else G_T                            # text colour

    # row 3: the practice layer, around everything
    box(c, 1000, 630, 1940, 1200, ec=E("practice", PLUM), fc=F("practice", PLUM, 0.07), lw=3.6, r=30, z=1)
    c.text(80, 90, W("Row 3 · the practice layer", bf=True), fs=17, ha="left", color=T("practice", PLUM))
    for x, w, s in ((255, 400, "fine-tune · prompt · RAG"), (650, 300, "evaluation"), (990, 300, "uncertainty"),
                    (1360, 360, "interpretability"), (1750, 340, "responsible use")):
        box(c, x, 165, w, 76, ec=E("practice", PLUM), fc="white", lw=2.8, r=14, z=2)
        c.text(x, 165, W(s), fs=16, color=T("practice"))
    box(c, 1000, 715, 1840, 920, ec="#bdbdbd", fc="white", lw=2.4, r=24, z=2)
    # pretrained models
    box(c, 1000, 320, 1760, 92, ec=E("pretrained", TEAL), fc=F("pretrained", TEAL, 0.16), lw=3.4, r=14, z=3)
    c.text(1000, 320, W("pretrained models on top of all of these", bf=True), fs=17, color=T("pretrained", TEAL))
    # row 2: architectures by data type
    c.text(1000, 412, W("Row 2 · architectures as inductive biases, by data type", bf=True), fs=17,
           color=BLUE if (focus == "all" or keys & {"mlp", "cnn", "attn"}) else G_T)
    for x, head, inner, key, extra in ((390, "tabular", "MLP", "mlp", "sometimes not DL at all"),
                                       (1000, "spatial data & images", "CNN · ViT", "cnn", None),
                                       (1610, "sequences & text", None, "attn", None)):
        act = on(key)
        ec = BLUE if act else G_E
        box(c, x, 620, 560, 350, ec=ec, fc=tint(BLUE, 0.10) if act else G_F, lw=3.2,
            r=18, z=3)
        c.text(x, 488, W(head, bf=True), fs=19, color=BLUE if act else G_T)
        arr(c, (x, 515), (x, 562), color=ec, lw=3.0, head=22, z=4)
        if key == "attn":                           # the column's boxes and names, from the generator
            gen.seq_boxes(c, x, act)
            continue
        box(c, x, 605, 450, 76, ec=ec, fc="white", lw=3.0, r=14, z=4)
        c.text(x, 605, W(inner, bf=False), fs=17, color=INK if act else G_T)
        if extra:
            c.text(x, 712, rf"$\mathit{{{extra.replace(' ', chr(92) + ' ')}}}$", fs=15, color="#777777" if act else G_T)
    # row 1: the loop, shared by everything
    rk = "loop"
    for x, kk in ((390, "mlp"), (1000, "cnn"), (1610, "attn")):
        arr(c, (x, 858), (x, 800), color=BLUE if (on(rk) and on(kk)) else G_E, lw=3.2, head=26, z=4)
    box(c, 1000, 1000, 1760, 290, ec=E(rk, TERRA), fc=F(rk, TERRA, 0.12), lw=3.6, r=18, z=3)
    c.text(150, 890, W("Row 1 · one loop, shared by everything", bf=True), fs=17, ha="left", color=T(rk, TERRA))
    P = {"forward": (250, 1020), "loss": (560, 960), "backward": (870, 1020), "update": (560, 1090)}
    for s, (x, y) in P.items():
        box(c, x, y, 230, 64, ec=E(rk, TERRA), fc="white", lw=3.0, r=12, z=4)
        c.text(x, y, W(s), fs=17, color=T(rk))
    col = E(rk, TERRA)
    arr(c, (250, 988), (445, 960), color=col, rad=-0.25, z=5)
    arr(c, (675, 960), (870, 988), color=col, rad=-0.25, z=5)
    arr(c, (870, 1052), (675, 1090), color=col, rad=-0.25, z=5)
    arr(c, (445, 1090), (250, 1052), color=col, rad=-0.25, z=5)
    for y, s in ((965, "generalisation"), (1068, "optimisers · init · regularisation")):
        box(c, 1500, y, 620, 70, ec=E(rk, TERRA), fc="white", lw=3.0, r=12, z=4)
        c.text(1500, y, W(s), fs=17, color=T(rk))
    if label:
        c.text(1000, 1290, W(label), fs=19, color=INK)
    c.save(stem, OUT)
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=90, facecolor="white")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


frames = [draw("all", "s0-map-days-0", "The whole map"),
          draw(("mlp", "cnn", "loop"), "s0-map-days-1", "Day 1: the MLP, the training loop, spatial data & images"),
          draw(("attn", "pretrained"), "s0-map-days-2", "Day 2: sequences & text, pretrained models")]
q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
q[0].save(f"{OUT}/s0-map-days.gif", save_all=True, append_images=q[1:], duration=[2500, 3500, 3500], loop=0)
