"""Click-through frames for S5 cut from figures that already exist (the S5 counterpart of tools/figures/day1_s4_frames.py,
kept here so build.py runs it and its outputs stay build products like every other doc figure).

  d2-s5-rnn-unrolled-v2-1.png, -2.png (+ .gif)   B3: the rolled cell alone, then rolled + unrolled (= the original);
                                                 frame 1 is the original with everything right of the cell painted white,
                                                 so the cell sits on the same pixels in both frames
  d2-s5-sequential-parallel-rnn.png              E1: the last frame (tick 10) of d2-s5-sequential-parallel with only the
                                                 RNN row, cropped to that row (a strip under a table, full width kept)
  d2-s6-pipeline-tokenise-embed.png              B1: the destination figure with tokenise and embed in colour together,
                                                 redrawn with d2-s6-pipeline.py's own draw() (same canvas as its other
                                                 stage frames)

The first two read the built PNGs of d2-s5-rnn-unrolled-v2.py and d2-s5-path-length.py. build.py does not see that
dependency (it hashes imports, not pictures), so after changing either script rebuild this one too
(build.py --force, or delete its line from assets/figures/doc/.build-cache.json). On a fresh build it fails once
(pictures not there yet) and build.py's retry, run after the stage, makes it."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE

ROLLED_RIGHT = 500 / 2250      # d2-s5-rnn-unrolled-v2: canvas 2250 wide; the rolled cell and its labels end at x ~ 465
RNN_ROW_BOTTOM = 570 / 1100    # d2-s5-path-length clock frames: canvas 1100 high; RNN inputs end at y ~ 506,
                               # the attention title starts at ~ 610


def rnn_unrolled():
    full = Image.open(HERE / "d2-s5-rnn-unrolled-v2.png").convert("RGB")
    rolled = full.copy()
    w, h = rolled.size
    rolled.paste((255, 255, 255), (int(ROLLED_RIGHT * w), 0, w, h))
    rolled.save(OUT / "d2-s5-rnn-unrolled-v2-1.png", optimize=True)
    full.save(OUT / "d2-s5-rnn-unrolled-v2-2.png", optimize=True)
    small = [im.resize((im.width * 2 // 5, im.height * 2 // 5), Image.LANCZOS) for im in (rolled, full)]
    q = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in small]
    q[0].save(OUT / "d2-s5-rnn-unrolled-v2.gif", save_all=True, append_images=q[1:], duration=[2500, 5000], loop=0,
              optimize=True)


def sequential_rnn_only():
    im = Image.open(HERE / "d2-s5-sequential-parallel-11.png").convert("RGB")
    im.crop((0, 0, im.width, int(RNN_ROW_BOTTOM * im.height))).save(OUT / "d2-s5-sequential-parallel-rnn.png",
                                                                       optimize=True)


class Stages:
    """Passes for several d2-s6-pipeline stages at once: `stage in names` is true if any of them is named."""

    def __init__(self, *names):
        self.names = names

    def __eq__(self, other):
        return other in self.names

    __hash__ = None


def pipeline_tokenise_embed():
    spec = importlib.util.spec_from_file_location("d2_s6_pipeline", HERE / "d2-s6-pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                       # the script draws nothing on import (__main__ guard)
    mod.draw(Stages("tokenise", "embed")).save("d2-s6-pipeline-tokenise-embed", str(OUT))


if __name__ == "__main__":
    pipeline_tokenise_embed()
    rnn_unrolled()
    sequential_rnn_only()
    print("d2-s5 frames: rnn-unrolled-v2 x2 (+gif), sequential-parallel-rnn, pipeline-tokenise-embed")
