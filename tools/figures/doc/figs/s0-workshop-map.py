"""The workshop map as layers (house style), with an optional focus: everything outside the focus is greyed out.
  s0-workshop-map       all rows in colour (Intro tab)
  s1-map-mlp            only the MLP box (S1)
  s3-map-practice       only the two practice boxes of row 1 (S3): generalisation; optimisers · init · regularisation
  s2-map-loop-v2        only row 1, the training loop (S2); the up-arrows to row 2 greyed too
Row 1 (the loop) TERRA, row 2 (architectures) BLUE, pretrained models TEAL, row 3 (practice) PLUM."""
from s1_common import Canvas, OUT, W, box, arr, tint, BLUE, TEAL, PLUM, TERRA, INK

G_E, G_F, G_T = "#c9c9c9", "#f7f7f7", "#a8a8a8"     # greyed edge / fill / text


def draw(focus, stem):
    c = Canvas(2000, 1260)
    on = lambda k: focus == "all" or focus == k                              # noqa: E731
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
           color=T("arch", BLUE) if focus in ("all", "arch") else (BLUE if focus == "mlp" else G_T))
    for x, head, inner, key, extra in ((390, "tabular", "MLP", "mlp", "sometimes not DL at all"),
                                       (1000, "spatial data & images", "CNN · ViT", "cnn", None),
                                       (1610, "sequences & text", "attention · transformers", "attn", "RNN/LSTM — history")):
        k = key if focus not in ("arch",) else "arch"
        act = on(k) or focus == "arch"
        ec = BLUE if act else G_E
        box(c, x, 620, 560, 350, ec=ec, fc=tint(BLUE, 0.10) if act else G_F, lw=4.4 if (act and focus != "all") else 3.2,
            r=18, z=3)
        c.text(x, 488, W(head, bf=True), fs=19, color=BLUE if act else G_T)
        arr(c, (x, 515), (x, 562), color=ec, lw=3.0, head=22, z=4)
        box(c, x, 605, 450, 76, ec=ec, fc="white", lw=3.0, r=14, z=4)
        c.text(x, 605, W(inner, bf=act and focus == "mlp"), fs=17, color=INK if act else G_T)
        if extra and key == "mlp":
            c.text(x, 712, rf"$\mathit{{{extra.replace(' ', chr(92) + ' ')}}}$", fs=15, color="#777777" if act else G_T)
        elif extra:
            box(c, x, 712, 450, 72, ec=G_E if not act else "#9a9a9a", fc="white", lw=2.4, r=14, z=4, ls=(0, (5, 4)))
            c.text(x, 712, W(extra), fs=15, color="#777777" if act else G_T)
    # row 1: the loop, shared by everything
    rk = "loop"
    for x in (390, 1000, 1610):
        arr(c, (x, 858), (x, 800), color=BLUE if focus == "all" else G_E, lw=3.2, head=26, z=4)
    row_on = focus in ("all", "loop", "s3")            # S3 lights the row frame and its practice boxes only
    cyc_on = focus in ("all", "loop")
    box(c, 1000, 1000, 1760, 290, ec=TERRA if row_on else G_E, fc=tint(TERRA, 0.12) if row_on else G_F, lw=3.6, r=18, z=3)
    c.text(150, 890, W("Row 1 · one loop, shared by everything", bf=True), fs=17, ha="left",
           color=TERRA if row_on else G_T)
    P = {"forward": (250, 1020), "loss": (560, 960), "backward": (870, 1020), "update": (560, 1090)}
    for s, (x, y) in P.items():
        box(c, x, y, 230, 64, ec=TERRA if cyc_on else G_E, fc="white", lw=3.0, r=12, z=4)
        c.text(x, y, W(s), fs=17, color=INK if cyc_on else G_T)
    col = TERRA if cyc_on else G_E
    arr(c, (250, 988), (445, 960), color=col, rad=-0.25, z=5)
    arr(c, (675, 960), (870, 988), color=col, rad=-0.25, z=5)
    arr(c, (870, 1052), (675, 1090), color=col, rad=-0.25, z=5)
    arr(c, (445, 1090), (250, 1052), color=col, rad=-0.25, z=5)
    for y, s in ((965, "generalisation"), (1068, "optimisers · init · regularisation")):
        box(c, 1500, y, 620, 70, ec=TERRA if row_on else G_E, fc=tint(TERRA, 0.18) if focus == "s3" else "white",
            lw=4.2 if focus == "s3" else 3.0, r=12, z=4)
        c.text(1500, y, W(s), fs=17, color=INK if row_on else G_T)
    c.save(stem, OUT)


draw("all", "s0-workshop-map")
draw("mlp", "s1-map-mlp")
draw("loop", "s2-map-loop-v2")
draw("s3", "s3-map-practice")         # S3: only generalisation + optimisers/init/regularisation in colour              # v2: the up-arrows greyed too (only the loop in colour)
draw("cnn", "s4-map-spatial")
