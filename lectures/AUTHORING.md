# Authoring guide — Deep Learning Workshop 2026 slide blocks

Read `planning/01-design-brief.md` and `planning/02-ml-course-coverage.md` first (staged at `/mnt/user-data/uploads/dl-workshop-workspace/planning/`). Then read the finished block `03_training-loop-and-backprop.qmd` next to this file: it is the style sample. Match it.

## What a block is

One Quarto reveal.js *section* of a day-deck, in its own file `NN_slug.qmd`, included into `lectures/0D_day-D*/slides.qmd`. No YAML header. First line is the section opener:

```
# NN · Title {#sec-NN}
```

Every slide is `## Title`. Target **18–30 slides** including the demo, try-it and closing slides; a block is 60–75 minutes in the room (block 01 is 30 min; block 09 is ~90).

## Fixed slide sequence

1. `## Where we are on the map` — the `::: {.map}` block (copy from block 03, move the `.here` marker; blocks before this one get `.done`, core blocks keep `.core`, skipped topics could get `.skipped`), one sentence on why this block exists.
2. `## Learning objectives` — 3–4 "you can …" bullets, then the tier line: `[room]{.tier .room} … · [notebook]{.tier .notebook} \`NN_slug.ipynb\` · [depth]{.tier .depth} …`.
3. Concept slides — the substance, 10–20 slides.
4. `## Live demo — \`NN_slug.ipynb\` [notebook]{.tier .notebook}` — a numbered list of what Henry shows in 10 minutes, with the notebook named.
5. `## Try it [room]{.tier .room}` — one `::: {.callout-tip .try-it title="Try it — N minutes, in pairs"}` box; a short pen-and-paper or discussion exercise; answer revealed on a `::: {.fragment}`. Quarry the 2024 problem sets / midterm guide where they fit.
6. `## Where this sits` — two bullets on how later blocks build on this one, then a **Go deeper** line listing the folds, the notebook, the companion-notes chapter(s) by week and section, and `readings/0D_day-D/READINGS.md#NN`.

Blocks that *skip* a topic (05 detection/segmentation; 06 RNN/LSTM/GRU internals and seq2seq) must contain one `::: {.callout-note .skipped title="We're skipping this: …"}` box saying what is skipped, why (not what a 2026 thesis needs in the room), and that the full handout is in `extras/<slug>/`.

## Voice and depth

- Workshop, not semester course. **Overview with a mental model on the main slides; the formal mathematics complete but folded.** Main-slide maths: at most one displayed equation per slide, and only when it carries the idea. Every derivation, proof, shape table, or multi-line algebra goes in a fold.
- Fold syntax, placed *immediately after the slide it deepens*: `::: {.callout-note .go-deeper collapse="true" title="Go deeper: …"}` … `:::`. End each fold with a pointer *Companion notes: W? §?* where the material exists there.
- One `::: {.callout-important}` box per block, at most two: the sentence they should remember.
- Students have done the ML course (see coverage doc). Don't re-teach what they have (MLP, backprop concept, CNN on MNIST, PyTorch loop); refer to it ("in ML Lab 11 you built …") and go to what they lack: depth, practice, the modern workflow, and the map.
- Public-policy / social-science framing where it is natural (the 2024 decks have good examples: crop maps, deforestation, manifestos, climate-risk disclosure, policy text classification). Students are writing MDS theses; examples should look like thesis problems.
- Attention/transformers/pretrained workflow are promoted; RNN/LSTM internals, detection/segmentation are demoted to the skipped box + `extras/`.
- Plain, direct prose. No filler slides, no "any questions?" slides, no memes. Short bullets (one line each) — the speaker notes carry the argument.
- `::: {.notes}` on **every** slide: 2–5 sentences of what Henry says and why the slide is there. This is where the teaching lives.

## Formatting conventions (reveal.js + house theme)

- Emphasis: `[term]{.emph}` for the key term on a slide; `**bold**` sparingly (renders red).
- Two-column: `:::: {.columns}` / `::: {.column width="55%"}` … `::::`.
- Fragments: `::: {.fragment}` only for reveals (answers, punchlines), not decoration.
- Code: fenced ```` ```python ```` blocks, ≤ 12 lines, commented against the concept (see block 03's four-line loop).
- Tables: markdown tables, ≤ 5 rows on a main slide.
- Figures: **do not reference image files** — none exist yet. Where a figure is needed, leave `<!-- FIGURE: one-sentence description -->` and make the slide stand without it. For a simple plot that genuinely helps, a Python chunk is allowed:
  ```
  ```{python}
  #| echo: false
  #| fig-width: 5
  #| fig-height: 3.2
  import numpy as np, matplotlib.pyplot as plt
  ...
  ```
  ```
  numpy + matplotlib only, deterministic, no network, no torch. At most 3 per block.
- Math: `$…$` inline, `$$…$$` display; notation as in block 03 and the companion notes (`W^{[\ell]}`, `H^{[\ell]}`, $\theta$, $\eta$, $\mathcal{L}$, $\hat{y}$).
- No HTML, no raw reveal attributes, no external links on main slides (links go in `readings/`).

## Sources (all under `/mnt/user-data/uploads/dl-workshop-workspace/`)

| Block | Quarry these |
|---|---|
| 01 | `planning/01-design-brief.md` (the map = the spine), `..._extracts/2024_session1.txt` (DL in public policy framing), companion notes `week_1_intro_dl.tex`, ML-26 `lecture-01-what-is-ml.qmd` (how they were introduced to DL) |
| 02 | ML-26 `lecture-10-neural-networks.qmd` (what they saw), coverage doc, companion notes W1 (ML vs DL, representation learning, UAT, architectures), 2024 session1 |
| 04 | companion notes `week_3_dnn_training.tex`, 2024 `2024_session3.txt`, 2025 `lab_3_*.ipynb`, ML-26 L10 "Making training actually work" section, 2024 pset1 (overfitting questions) |
| 05 | companion notes W4 + W5, 2024 session4 + session5, 2025 `lab_4_*.ipynb` (+ lab 5 via inventory), ML-26 L11 CNN part, 2024 pset2 (kernels, dimensions) |
| 06 | companion notes W6 + W8 §1–2 (seq2seq, Bahdanau), 2024 session6, 2025 `lab_6_*`, `lab_8_*`, ML-26 L11 RNN/GRU part, L12 "Attention!" (attention as kernel regression) |
| 07 | companion notes W7 (transformer encoder) + W8 (MHA, self-attention, positional encoding, BERT, ViT), 2024 session8, 2025 `lab_9_*`, ML-26 L12 attention section |
| 08 | companion notes W9 (SFT, RLHF, RAG, PEFT/LoRA, structured outputs, tools, agents), 2025 `lab_10_*`, 2024 session7 (text as data, policy NLP), the PS3 idea (policy text classification with open LLMs) |
| 09 | companion notes W1 §policy context, W9; 2024 session1 (policy relevance); the brief's list: when not to use DL (tabular, small n, gradient boosting), compute, fine-tune vs prompt vs RAG decision, uncertainty (MC dropout, ensembles, conformal — they saw conformal in ML L09), interpretability (SHAP seen in ML L06; saliency, attention is not explanation), reading a DL paper, responsible use (2024 S10 readings list in `00-source-inventory`). Mostly new content — write it. |

Read what you need, not everything; the `.tex` files are long — grep section headings first.

## Output

Write exactly one file: `/mnt/user-data/outputs/blocks/NN_slug.qmd`. Then report in ≤ 150 words: slide count, what you cut, what you folded, and anything you were unsure about.

## Layering model (added after the first full draft)

Five places information can live. Each has one job; nothing essential lives in two.

| Layer | What goes there | Rule |
|---|---|---|
| **Slide surface** — what is visible at a glance | one idea; ≤ 1 displayed equation; a picture or ≤ 5-row table; ≤ 4 one-line bullets | must make sense alone when a student revisits it a month later: it states *what*, not *why* |
| **Temporal layer** — fragments, as the room clicks through | the *unpacking* of formalism and the build-up of an argument | every slide that introduces a formula gets a **three-stage build**: (1) what it computes, in words; (2) the symbols; (3) the pieces annotated (underbraces, a coloured term, or a one-line gloss per term). Problem → fix pairs are two fragments. Answers to try-its are a fragment. Nothing else is a fragment: no decorative bullet-by-bullet reveals |
| **Fold layer** — `.go-deeper`, collapsed by default, click the title | the complete formal detail: derivations, shape tables, proofs, algorithm boxes | never needed to follow the room; ends with a *Companion notes* pointer; opens in the handout |
| **Narration** — `::: {.notes}` | what Henry says: the connective argument, the analogy, the anticipated confusion, the one sentence that makes the formula obvious | written as **prose a student can read** (it is published as the narrated handout), never stage directions ("click", "pause", "ask them") — put timing/stagecraft in an HTML comment `<!-- 5 min; reveal answer on fragment -->` if needed. 3–6 sentences. Every slide has one |
| **Links** — notebook, `extras/`, `readings/` | implementation, skipped topics, further reading | named at the demo slide and the closing slide; not inline on concept slides |

Two renders from one source: `quarto render slides.qmd` gives the **deck** (`slides.html`: fragments play, folds collapsed, notes behind S) and the **narrated handout** (`handout.html`: everything visible, notes shown as "Narration" boxes under each slide). Write for both at once.

Fragment syntax: wrap each stage in `::: {.fragment}` … `:::` (block) or `[…]{.fragment}` (inline). For an equation built in stages, show the words first, then the equation as a fragment, then an annotated copy as a further fragment (or a fragment paragraph glossing each term) — prefer the gloss paragraph to re-displaying the equation. Keep the slide within the frame with every fragment shown: run `lectures/check_block.sh NN` (needs quarto + playwright; it reports slides that overflow and the fragment count).

Pop-ups: none. A projector and a PDF cannot show them.
