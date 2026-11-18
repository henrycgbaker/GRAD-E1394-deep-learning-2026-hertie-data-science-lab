"""s2-chain-3b-times: s2-chain-3-backward with a times sign between neighbouring backward factors (under each
inner node), so the backward row reads as one product: the chain rule as 'multiply along the path'.
Click-through partner of s2-chain-3-backward (identical canvas; only the x signs are added).
Imports s2-chain-series.py.  Run: python s2-chain-3b-times.py [outdir]"""
import sys, os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("cs", os.path.join(HERE, "s2-chain-series.py"))
cs = importlib.util.module_from_spec(spec)
_argv = sys.argv[:]; sys.argv = [sys.argv[0], "/tmp"]
spec.loader.exec_module(cs); sys.argv = _argv
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
XS = [150 + k * 455 for k in range(5)]

_Base = cs.Canvas
class TimesCanvas(_Base):
    def save(self, stem, out):
        for k in (1, 2, 3):                       # between the four backward factors
            self.text(XS[k] - (22 if k == 3 else 0), cs.YB + 58, r"$\times$", fs=34, color=cs.EDGE)
        return _Base.save(self, stem, out)
cs.Canvas, cs.OUT = TimesCanvas, OUT
cs.chain("s2-chain-3b-times", cs.REG_NODES, cs.REG_STEPS, back=True)
cs.Canvas = _Base
print("wrote", OUT)
