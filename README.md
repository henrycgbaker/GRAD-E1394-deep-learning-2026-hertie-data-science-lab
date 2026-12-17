# Deep Learning (E1394) - Hertie School Data Science Lab, 2026

Teaching material for the Deep Learning course of the Master of Data Science at the Hertie School: ten sessions from a single neuron to large language models, each with slides, a full written handout and a self-study lab. It assumes an introductory machine learning course and working Python.

## Start here

![The course map: one training loop, architectures by data type, and the practice layer around every trained model.](assets/figures/01-map-layers.svg)

Everything hangs off this map. The front page of the course is [`index.qmd`](index.qmd): it links every session to its slides, handout, labs, extras and reading. The slides and handouts are Quarto sources; build them once (below) and open `_site/index.html`.

## Sessions

Each session is one folder under `lectures/` with a single source, `slides.qmd`, that renders to a slide deck and to a handout (the slides plus a full explanation of each).

| | Session |
|---|---|
| S1 | [Intro and what is deep learning?](lectures/01_intro-what-is-dl/) |
| S2 | [The engine I: inference](lectures/02_engine-inference/) |
| S3 | [The engine II: training](lectures/03_engine-training/) |
| S4 | [Spatial data and CNNs](lectures/04_spatial-data-cnns/) |
| S4b | [Residual connections (bonus)](lectures/04b_residual-connections/) |
| S5 | [Sequence data and language modelling](lectures/05_sequence-data-language-modelling/) |
| S6 | [Recurrence: RNNs](lectures/06_recurrence-rnns/) |
| S7 | [Transformers I: attention](lectures/07_transformers-attention/) |
| S8 | [Transformers II: the architecture](lectures/08_transformers-architecture/) |
| S9 | [LLMs I: the model](lectures/WIP_09_llms-the-model/) *(work in progress)* |
| S10 | [LLMs II: in use](lectures/WIP_10_llms-in-use/) *(work in progress)* |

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

## Extras and further reading

- [`extras/`](extras/README.md): handouts on topics beyond the sessions (object detection, time series, uncertainty, MLOps, policy and society, and more) and three draft decks.
- [`readings/READINGS.md`](readings/READINGS.md): optional papers, chapters and documentation per session.
- [`SYLLABUS.md`](SYLLABUS.md): audience, learning objectives and the session list.

## Build it yourself

Needs [Quarto](https://quarto.org) and [uv](https://docs.astral.sh/uv/); the PDFs also need Google Chrome.

```bash
brew install quarto                                           # once
uv venv --python 3.12 && uv pip install -r requirements.txt   # once

make        # build the figures, then render everything into _site/ (about 10 minutes the first time)
make open   # open _site/index.html
```

Most figures are built by code, not committed: `tools/figures/doc/` holds one script per figure and `make` first runs the ones that changed and writes the pictures to `assets/figures/doc/` (about 3 minutes from a fresh clone, seconds afterwards).

Every rendered file goes to `_site/` (git-ignored); nothing rendered sits next to its source. `make help` lists the other targets: `slides` (one or all decks), `deck-dev` and `deck-serve` (fast preview decks with live reload while editing), `check` (slides that overflow), `test` (offline smoke test of every notebook).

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

To cite: Henry Baker (2026). *Deep Learning (E1394)*. Hertie School Data Science Lab.

The material was first taught as a two-day workshop in November 2026.
