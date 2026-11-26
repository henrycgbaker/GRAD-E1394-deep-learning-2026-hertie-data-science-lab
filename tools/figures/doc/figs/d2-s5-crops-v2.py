"""Crops of today's (2026-11-26) S6 pictures for slides where the canvas leaves an empty band; a sibling of
d2-s5-crops.py that reuses its helpers, so the crops that script writes do not change.

  d2-s5-context-bottleneck-v2-tight-1, -2   frames 1, 2 of the v2 context picture (5 tokens; then 50 beside it),
                                            cut to the union of their ink, so the two frames click through in place
  d2-s5-context-bottleneck-v2-tight-3       frame 3 (both squeezes and the quality plot) cut to its ink
  d2-s5-autoencoder-special-case-1-tight    the seq2seq picture without the empty right half of its canvas
  d2-s5-static-context-tight-1, -2          the one-fixed-context frames cut to the union of their ink

Reads built PNGs of d2-s5-context-bottleneck.py, d2-s5-autoencoder-special-case.py and
d2-s5-static-context.py: after changing either,
rebuild this one too (build.py --force, or delete its line from assets/figures/doc/.build-cache.json)."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("d2_s5_crops", HERE / "d2-s5-crops.py")
crops = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crops)


if __name__ == "__main__":
    crops.tight([f"d2-s5-context-bottleneck-{k}" for k in (1, 2)],
                lambda s: s.replace("d2-s5-context-bottleneck", "d2-s5-context-bottleneck-v2-tight"))
    crops.tight(["d2-s5-context-bottleneck-3"], lambda s: "d2-s5-context-bottleneck-v2-tight-3")
    crops.tight(["d2-s5-autoencoder-special-case-1"], lambda s: s + "-tight")
    crops.tight([f"d2-s5-static-context-{k}" for k in (1, 2)],
                lambda s: s.replace("d2-s5-static-context", "d2-s5-static-context-tight"))
    print("d2-s5 crops v2: context v2 tight 1..3, autoencoder seq2seq tight, static context tight 1..2")
