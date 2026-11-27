"""S7 (Henry, 2026-11-27): the 'score' slide of d2-s6-attn-unpacked (q_it x K^T = s_it) with the word *it* written
on the left of the query row, so it is clear q_it is the query of the token 'it' (the keys already carry their words
above K^T). Everything else is the original figure, imported unchanged; the row is moved right to make room.
Writes d2-s6-c-score-v2-1..3.png and d2-s6-c-score-v2.gif."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from PIL import Image

spec = importlib.util.spec_from_file_location("u", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)

src = open(os.path.join(HERE, "d2-s6-attn-unpacked.py")).read()
body = src.split("def score(stage):")[1].split("\n\n\n")[0]
body = body.replace("W_, H_ = 2560, 800", "W_, H_ = 2700, 800").replace("xq = 120", "xq = 260")
body = body.replace('name(c, xq + dk * Sx / 2, yN, r"$\\mathbf{q}_{it}$", color=BLUE)',
                    'name(c, xq + dk * Sx / 2, yN, r"$\\mathbf{q}_{it}$", color=BLUE)\n'
                    '    c.text(xq - 28, yc, it("it"), fs=30, color=BLUE, ha="right")')
body = body.replace('f"d2-s6-c-score-{stage}"', 'f"d2-s6-c-score-v2-{stage}"')
assert 'it("it")' in body and "xq = 260" in body
exec("def score_v2(stage):" + body, u.__dict__)

if __name__ == "__main__":
    frames = []
    for s in (1, 2, 3):
        u.score_v2(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-score-v2-{s}.png")).convert("RGB")
        im = im.resize((1800, round(im.height * 1800 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(os.path.join(HERE, "d2-s6-c-score-v2.gif"), save_all=True, append_images=frames[1:],
                   duration=[2200, 2200, 5000], loop=0, optimize=True)
