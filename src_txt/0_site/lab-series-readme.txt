# Source: lab-series/README.md
# Edit freely. Keep every === anchor line. Notes for Claude: start a line with >>

=== 1 · LAB SERIES: THE FULL SELF-STUDY LABS ===

Ten notebooks that carry the complete lab programme of the 12-week Deep Learning course (the 2025 labs, plus the 2024 material placed here), reworked for self-study: every section of the original survives, bugs are fixed, every exercise has a collapsed worked solution, and each notebook runs top to bottom on a laptop CPU with `QUICK = True`.

The block notebooks in `labs/01_day-1/` and `labs/02_day-2/` are the short versions that are demonstrated in the workshop (30–60 minutes each). The labs here go further and take 1–3 hours each. Each one stands alone; the table says which block it extends.

| Lab | Notebook | What it covers | Extends block notebook |
|---|---|---|---|
| 01 | `lab-01_python-foundations.ipynb` | The Python the workshop assumes: type hints, idioms, NumPy broadcasting and views, pandas preprocessing and merges, classes and `nn.Module`, linear regression by gradient descent, uv-based project tooling (with the 2024 Python and pandas labs) | prerequisite for `02_from-ml-to-dl`, `03_training-loop-and-backprop` |
| 02 | `lab-02_feedforward-networks.ipynb` | Feed-forward networks from scikit-learn's `MLPRegressor` to a PyTorch training loop, standardisation and initialisation; optional appendix on TensorFlow/Keras and JAX | `02_from-ml-to-dl`, `03_training-loop-and-backprop` |
| 03 | `lab-03_training-diagnostics.ipynb` | TensorBoard, online vs mini-batch vs full-batch training, vanishing gradients and their fixes, weight heat maps, hyperparameter search with Optuna | `04_making-training-work` |
| 04 | `lab-04_cnns.ipynb` | Why convolutions suit images; output sizes and parameter counts; a convolutional layer and pooling from scratch, checked against PyTorch; a small CNN trained on CIFAR-10, on CPU and GPU; pretrained models from torchvision and Hugging Face. §11–15 are a complete camera-trap pipeline: annotations, long-tailed classes, per-class / micro / macro accuracy, ResNet-18 written by hand, a best-checkpoint trainer, from scratch vs pretrained (overlapping lab 05 by design, so each lab stands alone) | `05_cnns-and-vision` |
| 05 | `lab-05_modern-cnns-transfer.ipynb` | ResNet, transfer learning and fine-tuning, custom datasets, class imbalance on a long-tailed image set; §13 fine-tunes Mask R-CNN on Penn-Fudan (the runnable `extras/detection-segmentation/` walkthrough) | `05_cnns-and-vision` |
| 06 | `lab-06_rnn-foundations.ipynb` | Sequence data, a vanilla RNN from scratch, a character-level language model, `nn.RNN` | `06_sequences-to-attention` |
| 07 | `lab-07_lstm-gru.ipynb` | LSTM and GRU cells, the library layers, and comparison experiments | `06_sequences-to-attention` |
| 08 | `lab-08_seq2seq-attention.ipynb` | Encoder–decoder translation with Bahdanau attention, teacher forcing, attention maps | `06_sequences-to-attention` |
| 09 | `lab-09_transformers.ipynb` | Tokenisation, self-attention and multi-head attention, a Transformer block from scratch, pretrained encoders | `07_transformers` |
| 10 | `lab-10_finetuning-evaluation-mlops.ipynb` | Experiment tracking and deployment basics, fine-tuning (including parameter-efficient methods), evaluation metrics and agreement | `08_llms-in-practice`, `09_dl-for-your-thesis` |

The slides point to these labs from their Go deeper slides; the `extras/` handouts point to the lab that holds their full implementation.

=== 1.1 · Running them ===

Use the workshop environment (a uv project with the packages in `requirements.txt`; see `lab-01`, Part 1, or `extras/python-foundations/`), open a notebook in VS Code, select the project's `.venv` kernel and run all cells.

- `QUICK = True` (the default, in each notebook's setup cell) uses small subsets and few epochs so that the notebook finishes on a laptop CPU in the time stated in its first cell. Set `QUICK = False` on the Hertie GPU machine for full runs.
- Datasets and pretrained models are downloaded by code from public sources and cached in a `data/` folder next to the notebook (git-ignored). Where an original dataset is not public, the notebook says so and runs on a public fallback.
- Solutions are inline and collapsed (`<details>`); nothing depends on you completing an exercise.

Maintainers: `python tools/nbtest/run.py lab-series/*.ipynb` runs every lab offline against synthetic stand-ins for data and models, to catch code errors before release (see `tools/nbtest/README.md`).
