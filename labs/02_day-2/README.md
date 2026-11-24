# Day 2 notebooks - further work

Complementary, self-paced notebooks for the Day 2 sessions. Not required; bring questions to the ML Clinic.

| Session | Notebook | What it covers |
|---|---|---|
| S5 Sequence data & language modelling · S6 Recurrence: RNNs · S7 Transformers I: Attention | `06_sequences-to-attention.ipynb` | A character-level RNN from scratch and with `nn.RNN`, vanishing gradients on long windows, an attention translator's heatmap, attention in three lines |
| S8 Transformers II: The architecture | `07_transformers.ipynb` | Tokenisers, BERT's attention heads, GPT-2's parameter count, the causal mask, a tiny transformer with ablations, embeddings and hidden states, generation, perplexity, a small fine-tune |
| S10 LLMs II: In use | `08_llms-in-practice.ipynb` | Policy-text classification up the ladder: tf-idf, zero- and few-shot prompting, NLI, LoRA; agreement (Cohen's κ), logging, ROUGE and BLEU |
| Not covered in a session | `09_dl-for-your-thesis.ipynb` | Should I use DL at all, baselines, leakage, calibration and conformal prediction, interpretability, compute, reporting and a model card |

The full self-study labs (1–3 hours each) are in `lab-series/`; see `lab-series/README.md` for which lab extends which notebook.
