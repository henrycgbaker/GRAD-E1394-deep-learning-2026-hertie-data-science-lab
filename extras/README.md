# extras/ — the full version of what we skipped

Some topics are deliberately not covered in the workshop (see the "we're skipping this" slides). This folder holds **our own handouts** on them — Quarto documents written for this workshop, in full depth — for anyone whose thesis needs them.

Each handout is a Quarto document; open the rendered `index.html`.

The last three rows are different: slide decks with a handout, drafts not taught in a session. Open the rendered `slides.html`; the handout is `handout.html` beside it.

| Handout | What it covers | Related sessions |
|---|---|---|
| [`python-foundations/`](python-foundations/index.html) | What the course assumes: uv tooling and git, Python idioms, classes for PyTorch, NumPy, pandas, tensors, a maths refresher | S1-S3, lab 03 (`labs/lab-03_training-diagnostics.ipynb`) |
| [`rnn-lstm-gru/`](rnn-lstm-gru/index.html) | Vanilla RNNs, backpropagation through time, a character-level language model, LSTM and GRU, deep and bidirectional RNNs | S6; S1 |
| [`seq2seq-attention/`](seq2seq-attention/index.html) | Encoder–decoder translation, teacher forcing, greedy and beam search, Bahdanau attention, alignment heatmaps, BLEU | S6-S7 |
| [`detection-segmentation/`](detection-segmentation/index.html) | Anchors, IoU, NMS, the R-CNN family, SSD/YOLO, mAP, semantic segmentation and U-Net, a Mask R-CNN walkthrough | S4; S1 |
| [`text-as-data/`](text-as-data/index.html) | Text in policy research, classical preprocessing, bag of words, tf-idf and a classical classifier baseline | S5-S10 |
| [`time-series-forecasting/`](time-series-forecasting/index.html) | Forecasting set-up, baselines, lag features, statistical and tree models, deep sequence models, leakage | S5-S6 |
| [`uncertainty/`](uncertainty/index.html) | Aleatoric vs epistemic, calibration, MC dropout, ensembles, Laplace, conformal prediction, what to report | lab 03 (`labs/lab-03_training-diagnostics.ipynb`) |
| [`mlops-deployment/`](mlops-deployment/index.html) | Experiment tracking, versioning code, data and models, serving a model, monitoring and drift, a minimal MLOps for a thesis | S10 |
| [`policy-and-society/`](policy-and-society/index.html) | DL in the public sector, deepfakes, surveillance, labour, regulation (EU AI Act), responsible implementation, environmental cost, a reading list | S1, S4 |
| [`transformers-practically/`](transformers-practically/slides.html) | Which transformer family for which job, what the numbers on a model card mean, pretraining and fine-tuning, what attention heads do and do not tell you, three thesis problems mapped | S8 |
| [`vision-transformers/`](vision-transformers/slides.html) | Images as sequences of patches: the vision transformer, and fine-tuning a pretrained ViT instead of training from scratch | S4, S8 |
| [`dl-for-your-thesis/`](dl-for-your-thesis/slides.html) | Whether DL earns its place, the thesis workflow and an honest comparison, compute, uncertainty and calibration, interpretability, responsible use and the EU AI Act, reading papers | S10 |

Runnable code for most of these topics is in the full labs in `labs/`.
