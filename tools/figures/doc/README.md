# Figure scripts

One script per figure (or figure family) the decks use. `build.py` runs them and copies the pictures to `assets/figures/doc/`. File prefixes are historical: `s0-` to `s4-` are the figures of S1 to S4, `d2-` those of S5 to S10.

## Layout

- `*.py` (top level): the early S1/S2 network figures (neuron, MLP, layers, activations, ladder, architectures).
  - `nn_style.py` and `plot_style.py` are their shared style modules.
- `figs/*.py`: everything else, one script per figure family. Script names match the figure file names (`s4-imagenet-error.py` makes `s4-imagenet-error.png/.svg`; `-vN` is a later version).
  - `figs/s1_common.py`: the shared module for the later S1 figures (grids, matrices).
- `figs/s34_common.py`: the shared module for S3/S4 (canvas, grids, house palette).
  - `figs/s4_web_common.py`: builds on `s34_common.py` and adds the blue-white-red kernel/map scale (`dcol`, `dkey`).
  - `figs/d2_common.py`: the shared module for the Day 2 figures.
  - `figs/s4_arch3d.py`, `figs/s4_arch_minis.py`: helpers for the S4 architecture drawings (LeNet, AlexNet, VGG, ResNet, ViT).
- Some `figs/` scripts also import `nn_style.py` from the top level.
- `figs/s4-eurosat-*.jpg`: the input tiles the S4 figures read (`s4-eurosat-highway-1.jpg` is EuroSAT `Highway/Highway_1.jpg`).

## Before running

The scripts were written for the session's workspace and hard-code its path. Replace it with the repo root once:

    grep -rl "/mnt/user-data/outputs" . | xargs sed -i 's#/mnt/user-data/outputs#'"$PWD"'#g'

(On macOS use `sed -i ''`.) After that:

- the top-level scripts write into the repo root;
- `figs/` scripts write into `figs/`;
- `figs/` scripts import the shared modules via the `sys.path` lines at their top.

Dependencies: numpy, matplotlib, pillow; a few `figs/` scripts (such as `figs/d2-s9-kappa.py`) also need scikit-learn.

Run with `python figs/s4-kernel-tensor-v5.py` etc.

## Colour rules (Day 2 figures)

Locked by Henry; the anchors live in `figs/d2_s6_common.py` (`C_ATT`, `C_MLP`, `C_P`, `C_HEAD`, `C_RES`, `C_E`, `C_NAVY`). Day 1 modules are untouched.

1. Each figure must make sense on its own first: distinct things get distinct colours, and a weight matrix takes the colour of what it produces (W_Q with Q, W_K with K, W_V with V, E with the embeddings).
2. Fixed anchors wherever these recur (block, pipeline, badges): attention PLUM; FFN BLUE; position P TERRA; head OCHRE; non-linearity, softmax and anything "wrong" RED; data, representations and plain structure grey/black; the residual stream dark ink (`C_RES`, `#3a3a3a`) as a thick line (`LW_RES`).
3. Inside attention figures: Q blue, K ochre, V teal, A plum; W_Q, W_K, W_V match Q, K, V.
4. Matrices still to be computed start as plain white cells; `???` appears only in tables and labels.

Conflicts: where FFN (BLUE) shares a figure with E or Q, the FFN keeps BLUE and E / Q use the navy `C_NAVY` (E is navy everywhere in S6-S8).
