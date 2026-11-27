"""S7 · The EU AI Act regulates the use, not the technique. Four risk tiers (high-risk is
the accent: where many policy uses sit), general-purpose AI models alongside, and the
research exemption: the thesis model is outside the Act, a deployment built from it is not.
Application dates as amended by the 2026 AI Omnibus (European Commission, AI Act page)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from matplotlib.patches import Polygon
from dlstyle import *

fig, ax = canvas(11.0, 6.6)
cx, top, th = 2.5, 6.15, 0.78
hw = lambda y: 0.55 + (top - y) * 0.62
tiers = [
    ("prohibited", "social scoring, some biometric surveillance", "since Feb 2025"),
    ("high-risk", "employment, education, benefits, policing,\nmigration, justice, critical infrastructure", "Annex III: Dec 2027"),
    ("transparency", "chatbots and synthetic media\nmust say what they are", "Aug 2026"),
    ("the rest", "largely unregulated", ""),
]
label(ax, 5.15, top + 0.22, "examples", color=GREY, size=SMALL, ha="left")
label(ax, 10.9, top + 0.22, "applies from", color=GREY, size=SMALL, ha="right")
for i, (name, ex, when) in enumerate(tiers):
    a, b = top - th * i - 0.04, top - th * (i + 1) + 0.04
    m = (a + b) / 2
    main = i == 1
    ax.add_patch(Polygon([(cx - hw(a), a), (cx + hw(a), a), (cx + hw(b), b), (cx - hw(b), b)],
                 closed=True, fc=tint(BLUE, 0.15) if main else WHITE,
                 ec=BLUE if main else INK, lw=2.6 if main else 1.8, zorder=2))
    label(ax, cx, m, name, size=BASE + 1, zorder=3, **BOLD)
    line(ax, [cx + hw(m) + 0.12, 5.0], [m, m], color=RULE, lw=1.0, ls=(0, (2, 2)))
    label(ax, 5.15, m, ex, color=GREY, size=SMALL, ha="left", linespacing=1.2)
    if when:
        label(ax, 10.9, m, when, color=GREY, size=SMALL, ha="right")

# general-purpose AI models, alongside the tiers
box(ax, 5.5, 2.35, 10.8, 0.75, edge="#a0a0a0", fill=PANEL)
label(ax, 0.3, 2.5, "alongside: general-purpose AI models", ha="left", size=BASE, **BOLD)
label(ax, 0.3, 2.16, "documentation, copyright policy; more duties above a systemic-risk "
      "compute threshold", ha="left", color=GREY, size=SMALL)
label(ax, 10.7, 2.35, "since Aug 2025", color=GREY, size=SMALL, ha="right")

# research exemption
y = 0.85
box(ax, 1.3, y, 2.2, 0.8, "thesis model", edge=INK, lw=2.0, size=BASE)
arrow(ax, (2.4, y), (3.0, y), color=GREY)
box(ax, 4.15, y, 2.2, 0.56, "outside the Act", edge="#a0a0a0", radius=0.28, size=SMALL + 1)
box(ax, 6.65, y, 2.2, 0.8, "ministry pilot\nbuilt from it", edge=INK, lw=2.0, size=BASE,
    linespacing=1.2)
arrow(ax, (7.75, y), (8.35, y), color=GREY)
accent_box(ax, 9.6, y, 2.4, 0.56, "covered, often high-risk", color=BLUE, radius=0.28,
           size=SMALL + 1)
label(ax, 0.2, 1.5, "research exemption", color=GREY, size=SMALL, ha="left")

save(fig, "s7_ai_act")
