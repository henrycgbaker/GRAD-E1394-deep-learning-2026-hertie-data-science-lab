# Notebook style guide - Deep Learning E1394

Every notebook in `labs/labs-workshop-proposed/` (session notebooks) and `labs/` (the full self-study labs) must be **freestanding**: a student who missed the session, opens the notebook a month later with no one to ask, and runs it top to bottom must understand what each cell does, why it is there, and what to look for in its output.

## Two kinds of notebook

| | Session notebook `labs/labs-workshop-proposed/NN_slug.ipynb` | Full lab `labs/lab-NN_slug.ipynb` |
|---|---|---|
| Job | The notebook Henry demos in its session, extended for own-time practice | The complete reworked 2025 lab: every section of the original, rewritten for self-study |
| Length | 25–60 cells, 30–60 min | as long as the content needs, 1–3 h |
| Scope | exactly what the session's "Live demo" slide lists, plus the additions the audit assigned | everything in the 2025 lab (nothing dropped; bugs fixed; order improved) |
| Overlap | may share code with its full lab; that is fine - each must stand alone | |

## Fixed skeleton

1. **Title cell** (markdown)
   - `# NN · Title` (session notebook) or `# Lab NN · Title` (full lab), then one paragraph: what this notebook is for.
   - **Where this fits:** the session's slides (`lectures/NN_slug/slides.html`) and handout; which go-deeper folds it implements; the companion notebook (session notebook ↔ full lab).
   - **You will:** 3–5 bullets, each "you can …".
   - **Before you start:** the concepts you need and where they are taught (SN, the Machine Learning course, an earlier notebook).
   - **Time and compute:** honest estimate with `QUICK = True` on a laptop CPU; what changes with `QUICK = False` on the Hertie GPU.
   - **How to use this notebook:** run top to bottom; exercises are marked **Exercise**; each has a collapsed solution - try first; the notebook runs end-to-end without you filling anything in.
2. **Contents** - numbered list of the sections.
3. `## 0 · Setup` - one imports cell (only what is used, grouped, versions printed), then a config cell:
   ```python
   SEED = 0
   QUICK = True          # True: small subsets / few epochs so this runs on a laptop CPU in minutes.
                         # False: full data and epochs (use the Hertie GPU).
   DATA_DIR = Path("data")      # downloads are cached here (git-ignored)
   device = (torch.device("cuda") if torch.cuda.is_available()
             else torch.device("mps") if torch.backends.mps.is_available()
             else torch.device("cpu"))
   ```
   and a `set_seed(SEED)` helper that seeds `random`, `numpy`, `torch`.
4. **Numbered sections** `## 1 · …`, `## 2 · …`, subsections `### 1.1 · …`. Each section:
   - opens with a markdown cell: *why* this matters (2–5 sentences), the idea, and the formula if there is one (LaTeX, notation as in the slides: $W^{[\ell]}$, $H^{[\ell]}$, $\theta$, $\eta$, $\mathcal{L}$, $\hat y$). Link the concept to the slide/fold where it is taught ("S3 › *A small step downhill*").
   - code cells of ≤ ~25 lines, commented against the **concept**, not the syntax (`# the gradient accumulates: reset it every step`), with tensor shapes in comments where shapes matter (`# (B, C, H, W)`);
   - after any cell with a meaningful output: a short markdown **What to notice:** - what the student should see and what it means. Never claim an exact number you have not run; give ranges or qualitative expectations ("validation loss should flatten while training loss keeps falling").
5. **Exercises** - markdown cell:
   > **Exercise 3.2 - Swap the optimiser.** One or two sentences of task, with what a good answer shows.

   then a scaffold code cell that **runs harmlessly unfilled** (`# YOUR CODE HERE` with `pass`/`...` placeholders guarded so nothing breaks), then a markdown cell with the collapsed solution:
   ```
   <details>
   <summary><b>Show solution</b></summary>

   ```python
   ...solution code...
   ```

   Why: one to three sentences explaining the answer.
   </details>
   ```
   No later cell may depend on an exercise being completed. Conceptual questions get the same `<details>` answer.
6. `## Summary` - 4–6 takeaway bullets; **Check your understanding** (3–5 questions with `<details>` answers); **Go further** - the slide folds, `extras/<slug>/`, the companion full lab / session notebook, `readings/READINGS.md#NN`, companion notes week/section.

## Rules

- **Runs top to bottom** on a fresh kernel, CPU-only, with `QUICK = True`, in the time stated (aim ≤ 15 min; say so if longer). Device-agnostic (`.to(device)` everywhere). Seeded.
- **Data**: only public sources fetched by code (`torchvision.datasets(..., download=True)`, `datasets.load_dataset`, a direct HTTPS file URL with a cached download helper). No Google Drive, no Colab (`google.colab`, `IN_COLAB`, `!pip` in-notebook), no hand-placed files. If the 2025 lab used a dataset that is not publicly downloadable, keep a `DATA_URL` constant with a clear TODO for Henry *and* a public fallback that makes the notebook run (e.g. a long-tailed CIFAR-10 subset).
- **Model weights**: from the Hugging Face Hub / torchvision `weights=` API only. Never hard-code tokens. Never overwrite a downloaded artefact silently.
- **Packages**: only those in `requirements.txt` (torch, torchvision, numpy, pandas, matplotlib, seaborn, scikit-learn, tqdm, transformers, datasets, evaluate, accelerate, peft, optuna, tensorboard). Anything else is optional: import inside `try:` with a message, and the notebook must still run without it.
- **Voice**: first person plural, direct, British spelling (optimiser, regularisation). No filler, no emoji. Define every term the first time it appears, or point to where it is defined.
- **Ownership**: content from the 2024 course, the 2025 labs and third-party tutorials is rewritten in our own words, with a one-line credit where code or structure is adapted ("Adapted from the PyTorch TorchVision object-detection tutorial (BSD)"). Never link to the old decks or old notebooks.
- **Fix, don't inherit**: bugs flagged in the audit (`planning/audit/` in the parent workspace) are fixed; numbers and claims are re-derived or hedged.
- **Outputs stripped** in the committed file (`nbformat`-valid, `metadata.kernelspec` = python3).
- Plots: matplotlib, labelled axes, titles that state the point ("Training loss falls; validation loss turns up after epoch 6").
