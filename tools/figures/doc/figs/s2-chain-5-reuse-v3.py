"""s2-chain-5-reuse-v3: s2-chain-5-reuse-v2 made dynamic. Base frame, then one frame per backward factor:
a ring (in the step's colour), joined by a dotted line, round the factor in the backward row AND round the forward-pass item it reuses
  blue  dz/dw1 = x            <-> the stored input x
  red   dh/dz = sigma'(z)     <-> the stored activation h  (h(1-h))
  teal  dyhat/dh = w2         <-> the weight w2 on the forward step
  ochre dL/dyhat = -2(y-yhat) <-> the stored output yhat
Final frame 5: all four matches ringed at once. In frame 5 every annotation (rings, boxes, dotted links) is one thin, pale bright red.
Also s2-chain-5-reuse-v3-blink.gif: the plain figure with frame 5's red annotations fading slowly on and off, holding ~2 s at full on.
Writes s2-chain-5-reuse-v3-0..5.png (click-through, slides) and s2-chain-5-reuse-v3.gif (doc).
Imports s2-chain-series.py.  Run: python s2-chain-5-reuse-v3.py [outdir]"""
import sys, os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from matplotlib.patches import Ellipse, FancyBboxPatch
spec = importlib.util.spec_from_file_location("cs", os.path.join(HERE, "s2-chain-series.py"))
cs = importlib.util.module_from_spec(spec)
_argv = sys.argv[:]; sys.argv = [sys.argv[0], "/tmp"]
spec.loader.exec_module(cs); sys.argv = _argv          # module body only (its __main__ block does not run)
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE

XS = [150 + k * 455 for k in range(5)]
R, YF, YB = cs.R, cs.YF, cs.YB
mid = lambda k: (XS[k] + XS[k + 1]) / 2
# (backward-label ring centre, w, h), (forward-item ring centre, w, h), colour
RINGS = [   # (box round the backward step: arrow + factor), (forward item), colour, forward-item shape
    ((mid(0), YB + 42, 320, 150), (XS[0], YF, 2 * R + 32, 2 * R + 32), cs.BLUE, "circle"),
    ((mid(1), YB + 42, 360, 150), (XS[2], YF, 2 * R + 32, 2 * R + 32), cs.ACT, "circle"),
    ((mid(2), YB + 42, 320, 150), (mid(2), YF - 30, 250, 144), cs.TEAL, "box"),
    ((mid(3), YB + 42, 480, 150), (XS[3], YF, 2 * R + 32, 2 * R + 32), cs.OCHRE, "circle"),
]
REUSE = {0: r"$\mathrm{stored\ input}$", 1: r"$\mathrm{from\ stored}\ h\!:\ h(1-h)$",
         2: r"$\mathrm{a\ weight\ we\ have}$", 3: r"$\mathrm{computed\ once,\ reused}$"}

LINK = "#ff2a1f"      # bright red for every dotted link (pale via alpha, thin)
LINKS_ON = True
_Base = cs.Canvas
frames = []
for f in range(6):                                     # 0 plain, 1-4 one factor each, 5 all matched
    class RingCanvas(_Base):
        def save(self, stem, out, _f=f):
            for ring in (RINGS if _f == 5 else RINGS[_f - 1:_f] if _f else []):
                col = ring[2] if _f != 5 else LINK
                lw_c, lw_b, al = (5, 4.5, 1.0) if _f != 5 else (2.6, 2.4, 0.6)
                (bx, by, bw, bh), (fx, fy, fw, fh) = ring[:2]
                if LINKS_ON:
                    self.ax.plot([bx, fx], [by - bh / 2 - 6, fy + fh / 2 + 6], color=LINK, lw=2, alpha=0.6,
                                 ls=(0, (1.5, 3)), solid_capstyle="round", dash_capstyle="round", zorder=7)  # dotted link
                for kind, (cx, cy, w, hh) in zip(("box", ring[3]), ring[:2]):
                    if kind == "circle":
                        self.ax.add_patch(Ellipse((cx, cy), w, hh, fc="none", ec=col, lw=lw_c, alpha=al, zorder=9))
                    else:   # rounded box round a label
                        self.ax.add_patch(FancyBboxPatch((cx - w / 2, cy - hh / 2), w, hh, fc="none", ec=col, lw=lw_b,
                                                         alpha=al, boxstyle="round,pad=0,rounding_size=22", zorder=9))
            return _Base.save(self, stem, out)
    cs.Canvas = RingCanvas
    cs.OUT = OUT
    stem = f"s2-chain-5-reuse-v3-{f}"
    cs.chain(stem, cs.REG_NODES, cs.REG_STEPS, back=True, boxes=False, reuse=REUSE)
    frames.append(os.path.join(OUT, stem + ".png"))
cs.Canvas = _Base


from PIL import Image
import math
on = Image.open(os.path.join(OUT, "s2-chain-5-reuse-v3-5.png")).convert("RGB")
off = Image.open(os.path.join(OUT, "s2-chain-5-reuse-v3-0.png")).convert("RGB")   # plain forward + backward
N = 24                                                     # one slow cycle = 24 x 125 ms = 3 s
blink = [Image.blend(off, on, 0.15 + 0.85 * (0.5 - 0.5 * math.cos(2 * math.pi * i / N))) for i in range(N)]
blink[0].save(os.path.join(OUT, "s2-chain-5-reuse-v3-blink.gif"), save_all=True, append_images=blink[1:],
              duration=[2000 if i == N // 2 else 125 for i in range(N)], loop=0)   # hold ~2 s at full on
ims = [Image.open(p).convert("RGB") for p in frames]
ims[0].save(os.path.join(OUT, "s2-chain-5-reuse-v3.gif"), save_all=True, append_images=ims[1:],
            duration=[1400, 2000, 2000, 2000, 2000, 3500], loop=0)
print("wrote", frames)
