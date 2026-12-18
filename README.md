# GRAD-E1394: Deep Learning 2026

Teaching material for the Deep Learning course of the Master of Data Science at the Hertie School: ten sessions from a single neuron to large language models, each with slides, a full written handout and a self-study lab. It assumes an introductory machine learning course and working Python.

## Start here

![The course map: one training loop, architectures by data type, and the practice layer around every trained model.](assets/figures/01-map-layers.svg)

Everything hangs off this map. **[Open the course site](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/)**: its front page links every session to its slides, handout, labs, extras and reading. The rendered HTML lives on the [`gh-pages`](https://github.com/henrycgbaker/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/tree/gh-pages) branch, served by GitHub Pages; the sources are the `.qmd` files on `main`.

## Lectures

Each lecture is one folder under `lectures/` with a single source, `slides.qmd`, that renders to a slide deck and to a handout (the slides plus a full explanation of each).

| | Lecture | Slides | Handout | PDF | Source |
|---|---|---|---|---|---|
| S1 | Intro and what is deep learning? | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/01_intro-what-is-dl/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/01_intro-what-is-dl/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/01_intro-what-is-dl/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/01_intro-what-is-dl/handout.pdf) | [`01_intro-what-is-dl/`](lectures/01_intro-what-is-dl/) |
| S2 | The engine I: inference | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/02_engine-inference/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/02_engine-inference/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/02_engine-inference/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/02_engine-inference/handout.pdf) | [`02_engine-inference/`](lectures/02_engine-inference/) |
| S3 | The engine II: training | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/03_engine-training/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/03_engine-training/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/03_engine-training/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/03_engine-training/handout.pdf) | [`03_engine-training/`](lectures/03_engine-training/) |
| S4 | Spatial data and CNNs | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/04_spatial-data-cnns/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/04_spatial-data-cnns/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/04_spatial-data-cnns/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/04_spatial-data-cnns/handout.pdf) | [`04_spatial-data-cnns/`](lectures/04_spatial-data-cnns/) |
| S4b | Residual connections (bonus) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/04b_residual-connections/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/04b_residual-connections/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/04b_residual-connections/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/04b_residual-connections/handout.pdf) | [`04b_residual-connections/`](lectures/04b_residual-connections/) |
| S5 | Sequence data and language modelling | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/05_sequence-data-language-modelling/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/05_sequence-data-language-modelling/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/05_sequence-data-language-modelling/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/05_sequence-data-language-modelling/handout.pdf) | [`05_sequence-data-language-modelling/`](lectures/05_sequence-data-language-modelling/) |
| S6 | Recurrence: RNNs | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/06_recurrence-rnns/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/06_recurrence-rnns/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/06_recurrence-rnns/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/06_recurrence-rnns/handout.pdf) | [`06_recurrence-rnns/`](lectures/06_recurrence-rnns/) |
| S7 | Transformers I: attention | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/07_transformers-attention/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/07_transformers-attention/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/07_transformers-attention/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/07_transformers-attention/handout.pdf) | [`07_transformers-attention/`](lectures/07_transformers-attention/) |
| S8 | Transformers II: the architecture | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/08_transformers-architecture/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/08_transformers-architecture/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/08_transformers-architecture/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/08_transformers-architecture/handout.pdf) | [`08_transformers-architecture/`](lectures/08_transformers-architecture/) |
| S9 | LLMs I: the model *(work in progress)* | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/WIP_09_llms-the-model/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/WIP_09_llms-the-model/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/WIP_09_llms-the-model/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/WIP_09_llms-the-model/handout.pdf) | [`WIP_09_llms-the-model/`](lectures/WIP_09_llms-the-model/) |
| S10 | LLMs II: in use *(work in progress)* | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/WIP_10_llms-in-use/slides.html) | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/WIP_10_llms-in-use/handout.html) | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/WIP_10_llms-in-use/slides.pdf) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/lectures/WIP_10_llms-in-use/handout.pdf) | [`WIP_10_llms-in-use/`](lectures/WIP_10_llms-in-use/) |

## Labs

Ten self-study notebooks in [`labs/`](labs/README.md). Each stands alone, has a collapsed worked solution under every exercise, and runs on a laptop CPU with `QUICK = True`.

| | Lab |
|---|---|
| 01 | [Python foundations](labs/lab-01_python-foundations.ipynb) |
| 02 | [Feed-forward networks](labs/lab-02_feedforward-networks.ipynb) |
| 03 | [Training diagnostics](labs/lab-03_training-diagnostics.ipynb) |
| 04 | [Convolutional neural networks](labs/lab-04_cnns.ipynb) |
| 05 | [Modern CNNs and transfer learning](labs/lab-05_modern-cnns-transfer.ipynb) |
| 06 | [RNN foundations](labs/lab-06_rnn-foundations.ipynb) |
| 07 | [LSTM and GRU](labs/lab-07_lstm-gru.ipynb) |
| 08 | [Seq2seq and attention](labs/lab-08_seq2seq-attention.ipynb) |
| 09 | [Transformers](labs/lab-09_transformers.ipynb) |
| 10 | [Fine-tuning, evaluation and MLOps](labs/lab-10_finetuning-evaluation-mlops.ipynb) |

[`labs/labs-workshop-proposed/`](labs/labs-workshop-proposed/README.md) holds an earlier, shorter set of notebooks written for a two-day workshop format. They are kept for reference.

## Extras

Handouts on topics beyond the lectures, written for this course in full depth; the last three are draft decks with a handout. More in [`extras/`](extras/README.md).

| Extra | What it covers | Related | Open | Source |
|---|---|---|---|---|
| Python foundations | What the course assumes: uv and git, Python idioms, classes for PyTorch, NumPy, pandas, tensors, a maths refresher | S1-S3 | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/python-foundations/index.html) | [`python-foundations/`](extras/python-foundations/) |
| RNN, LSTM and GRU | Vanilla RNNs, backpropagation through time, LSTM and GRU, deep and bidirectional RNNs | S6 | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/rnn-lstm-gru/index.html) | [`rnn-lstm-gru/`](extras/rnn-lstm-gru/) |
| Seq2seq and attention | Encoder-decoder translation, teacher forcing, beam search, Bahdanau attention, BLEU | S6-S7 | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/seq2seq-attention/index.html) | [`seq2seq-attention/`](extras/seq2seq-attention/) |
| Detection and segmentation | Anchors, IoU, NMS, the R-CNN family, SSD/YOLO, mAP, U-Net, Mask R-CNN | S4 | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/detection-segmentation/index.html) | [`detection-segmentation/`](extras/detection-segmentation/) |
| Text as data | Text in policy research, classical preprocessing, bag of words, tf-idf, a classical baseline | S5-S10 | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/text-as-data/index.html) | [`text-as-data/`](extras/text-as-data/) |
| Time series forecasting | Forecasting set-up, baselines, lag features, statistical, tree and deep sequence models, leakage | S5-S6 | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/time-series-forecasting/index.html) | [`time-series-forecasting/`](extras/time-series-forecasting/) |
| Uncertainty | Aleatoric vs epistemic, calibration, MC dropout, ensembles, Laplace, conformal prediction | S3 | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/uncertainty/index.html) | [`uncertainty/`](extras/uncertainty/) |
| MLOps and deployment | Experiment tracking, versioning, serving, monitoring and drift, a minimal MLOps | S10 | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/mlops-deployment/index.html) | [`mlops-deployment/`](extras/mlops-deployment/) |
| Policy and society | DL in the public sector, deepfakes, surveillance, labour, the EU AI Act, environmental cost | S1, S4 | [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/policy-and-society/index.html) | [`policy-and-society/`](extras/policy-and-society/) |
| Transformers practically | Which transformer family for which job, model cards, pretraining and fine-tuning, attention heads | S8 | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/transformers-practically/slides.html) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/transformers-practically/handout.html) | [`transformers-practically/`](extras/transformers-practically/) |
| Vision transformers | Images as patch sequences: the vision transformer and fine-tuning a pretrained ViT | S4, S8 | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/vision-transformers/slides.html) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/vision-transformers/handout.html) | [`vision-transformers/`](extras/vision-transformers/) |
| DL for your thesis | Whether DL earns its place, workflow, compute, uncertainty, interpretability, responsible use | all | [slides](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/dl-for-your-thesis/slides.html) · [handout](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/extras/dl-for-your-thesis/handout.html) | [`dl-for-your-thesis/`](extras/dl-for-your-thesis/) |

## Further reading

Optional papers, chapters and documentation, grouped by lecture: [open the reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html) or the source [`readings/READINGS.md`](readings/READINGS.md). [`SYLLABUS.md`](SYLLABUS.md) has the audience, learning objectives and the lecture list.

| Section | Open |
|---|---|
| S1 orientation and map | [reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html#01) |
| S1-S2 from ML to DL: MLPs, depth and representations | [reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html#02) |
| S2-S3 training loop and backprop | [reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html#03) |
| Making training work | [reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html#04) |
| S4 CNNs and vision | [reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html#05) |
| S5-S7 sequences to attention | [reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html#06) |
| S7-S8 transformers | [reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html#07) |
| S9-S10 LLMs in practice | [reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html#08) |
| Beyond the sessions: deep learning for your own research | [reading list](https://henrycgbaker.github.io/GRAD-E1394-deep-learning-2026-hertie-data-science-lab/readings/READINGS.html#09) |

## Build it yourself

Needs [Quarto](https://quarto.org) and [uv](https://docs.astral.sh/uv/); the PDFs also need Google Chrome.

```bash
brew install quarto                                           # once
uv venv --python 3.12 && uv pip install -r requirements.txt   # once

make        # build the figures, then render everything into docs/ (about 10 minutes the first time)
make open   # open docs/index.html
make publish  # push docs/ to the gh-pages branch: the live site
```

Most figures are built by code, not committed: `tools/figures/doc/` holds one script per figure and `make` first runs the ones that changed and writes the pictures to `assets/figures/doc/` (about 3 minutes from a fresh clone, seconds afterwards).

Every rendered file goes to `docs/` (git-ignored). `make publish` pushes it to the `gh-pages` branch as a single fresh commit, so old renders never pile up in history. Nothing rendered sits next to its source. `make help` lists the other targets: `slides` (one or all decks), `deck-dev` and `deck-serve` (fast preview decks with live reload while editing), `check` (slides that overflow), `test` (offline smoke test of every notebook).

## Repo layout

| Folder | What |
|---|---|
| `lectures/NN_slug/` | one session: `slides.qmd`, the source of its deck and handout |
| `labs/` | the ten labs; `labs-workshop-proposed/` is the earlier short set |
| `extras/<slug>/` | handouts (`index.qmd`) and draft decks (`slides.qmd`) beyond the sessions |
| `readings/` | further reading |
| `assets/figures/` | committed figures; `assets/figures/doc/` is built |
| `_theme/` | the theme for slides and handouts |
| `tools/` | `figures/` (figure scripts), `review/` (deck preview and overflow check), `nbtest/` (notebook smoke test) |

## Licence

Course content (slides, handouts, notebook text, figures made for this course) is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); code is MIT. Third-party material is listed in [`CREDITS.md`](CREDITS.md) and remains under its owners' terms. See [`LICENSE`](LICENSE).

To cite: Henry Baker (2026). *GRAD-E1394: Deep Learning*. Hertie School Data Science Lab.
