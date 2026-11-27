"""Crops of today's (2026-11-26) S6 pictures for slides where the canvas leaves an empty band; a sibling of
d2-s5-crops.py that reuses its helpers, so the crops that script writes do not change.

  d2-s5-context-bottleneck-v2-tight-1..3    frames 1-3 of d2-s5-context-bottleneck-v2 (5 tokens; then 50 beside
                                            it; then both c ringed in red), cut to the union of their ink, so the
                                            three frames click through in place (the plot band, empty in these
                                            frames, is cut off)
  d2-s5-context-bottleneck-v2-tight-4       frame 4 (both squeezes, ringed, and the quality plot) cut to its ink
  d2-s5-autoencoder-special-case-1-tight    the seq2seq picture without the empty right half of its canvas
  d2-s5-static-context-v2-tight-1, -2       the fixed-values frames of d2-s5-static-context-v2, cut to the union
                                            of their ink

Reads built PNGs of d2-s5-context-bottleneck-v2.py, d2-s5-autoencoder-special-case.py and
d2-s5-static-context-v2.py: after changing either,
rebuild this one too (build.py --force, or delete its line from assets/figures/doc/.build-cache.json)."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("d2_s5_crops", HERE / "d2-s5-crops.py")
crops = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crops)


if __name__ == "__main__":
    crops.tight([f"d2-s5-context-bottleneck-v2-{k}" for k in (1, 2, 3)],
                lambda s: s.replace("d2-s5-context-bottleneck-v2", "d2-s5-context-bottleneck-v2-tight"))
    crops.tight(["d2-s5-context-bottleneck-v2-4"], lambda s: "d2-s5-context-bottleneck-v2-tight-4")
    crops.tight(["d2-s5-autoencoder-special-case-1"], lambda s: s + "-tight")
    crops.tight([f"d2-s5-static-context-v2-{k}" for k in (1, 2)],
                lambda s: s.replace("d2-s5-static-context-v2", "d2-s5-static-context-v2-tight"))
    print("d2-s5 crops v2: context v2 tight 1..4, autoencoder seq2seq tight, static context v2 tight 1..2")
