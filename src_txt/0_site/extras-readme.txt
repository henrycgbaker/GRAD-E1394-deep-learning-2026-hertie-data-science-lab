# Source: extras/README.md
# Edit freely. Keep every === anchor line. Notes for Claude: start a line with >>

=== 1 · EXTRAS/ — THE FULL VERSION OF WHAT WE SKIPPED ===

Some topics are deliberately not covered in the workshop (see the "we're skipping this" slides). This folder holds our own handouts on them — Quarto documents written for this workshop, at the depth those topics had in the full semester course — for anyone whose thesis needs them. Content is imported and reworked from the 2024 lectures and 2025 labs; nothing here links out to old decks.

Each handout is a Quarto document; open the rendered `index.html`.

| Handout | What it covers | Pointed to from |
|---|---|---|
| [`python-foundations/`](python-foundations/index.html) | What the workshop assumes: uv tooling and git, Python idioms, classes for PyTorch, NumPy, pandas, tensors, a maths refresher | blocks 01–04, 09 |
| [`rnn-lstm-gru/`](rnn-lstm-gru/index.html) | Vanilla RNNs, backpropagation through time, a character-level language model, LSTM and GRU, deep and bidirectional RNNs | block 06 (skipped box); 01, 09 |
| [`seq2seq-attention/`](seq2seq-attention/index.html) | Encoder–decoder translation, teacher forcing, greedy and beam search, Bahdanau attention, alignment heatmaps, BLEU | block 06 (skipped box); 01 |
| [`detection-segmentation/`](detection-segmentation/index.html) | Anchors, IoU, NMS, the R-CNN family, SSD/YOLO, mAP, semantic segmentation and U-Net, a Mask R-CNN walkthrough | block 05 (skipped box); 01, 09 |
| [`text-as-data/`](text-as-data/index.html) | Text in policy research, classical preprocessing, bag of words, tf-idf and a classical classifier baseline | blocks 06–09 |
| [`time-series-forecasting/`](time-series-forecasting/index.html) | Forecasting set-up, baselines, lag features, statistical and tree models, deep sequence models, leakage | blocks 06, 09 |
| [`uncertainty/`](uncertainty/index.html) | Aleatoric vs epistemic, calibration, MC dropout, ensembles, Laplace, conformal prediction, what to report | blocks 04, 09 |
| [`mlops-deployment/`](mlops-deployment/index.html) | Experiment tracking, versioning code, data and models, serving a model, monitoring and drift, a minimal MLOps for a thesis | blocks 08, 09 |
| [`policy-and-society/`](policy-and-society/index.html) | DL in the public sector, deepfakes, surveillance, labour, regulation (EU AI Act), responsible implementation, environmental cost, the 2024 seminar readings | blocks 01, 05, 09 |

Runnable code for most of these topics is in the full labs in `lab-series/`.
