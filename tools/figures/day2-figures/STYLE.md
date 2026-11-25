# DL Workshop: figure and handout rules (Day 1, applied to Day 2)

Every figure is a script in `figs/` that imports `dlstyle.py`. To rebuild one, run `python figs/<name>.py`; to rebuild all, run `python render_all.py`. Output goes to `png/<name>.png` at 300 dpi.

## Figures

- **Font:** Computer Modern throughout (`dlstyle.setup()`). Maths goes in `$…$` mathtext, and no TeX install is needed.
- **Palette:** use only `dlstyle` names. Accents are BLUE, TEAL, PURPLE, RED, GOLD, SAGE and TERRA. Neutrals are INK (outlines and main text), GREY (secondary text), RULE (light lines), PANEL and CELL.
- **Colour use:** colour highlights each figure's key idea, and the rest stays black or grey.
  - The same thing gets the same colour across figures:
    - attention is TEAL;
    - residual paths are TERRA;
    - non-linearities and activations are RED;
    - layer-1 weights are BLUE;
    - the selection or window is GOLD.
  - Signed values use `DIVERGING` (blue for negative, white at 0, red for positive). Weights and probabilities use `SEQUENTIAL`.
- **Look:**
  - Nodes are white circles with heavy black outlines.
  - Components are rounded boxes. A heavy black outline marks a main block, a grey outline marks plumbing such as norms, and an accent tint marks the key part.
  - Plumbing arrows are grey.
  - Plots use black arrow-axes (`arrow_axes`) with no top or right spine.
- **Notation:**
  - Use row vectors: x is 1 × d, and a layer computes xW + b.
  - Use ŷ for the network output, f(x) for the whole network, h for activations and z for pre-activations.
  - In sequence figures, X (n × d) is the token matrix, d is the model width, n is the sequence length, b is the batch size and V is the vocabulary size.
  - Give generic dimensions first and numbers second.
- **Matrix labels:**
  - The full name goes on top, in black.
  - The indexed piece the figure picks out goes directly below it, in its colour.
  - Dimensions alone go at the bottom, in grey and smaller.
  - Vectors and matrices are bold where the surrounding figure family uses bold; scalars are italic.
- **Text in figures:** keep it minimal, with short labels and no sentences. The explanation belongs in the doc caption.
- **Simple and full versions:** when a figure has both, the simple one goes above the full one.
- **Sequences and animations:** in the doc, a sequence is one GIF. Also write the frames as `png/<name>-0.png`, `-1`, and so on, for the Quarto click-through.
- **Consistency:** a redraw of an existing figure keeps the conventions of its siblings, so pairs such as post-norm and pre-norm can be compared directly.
- **Check:** look at every PNG before placing it. Check for overlaps, clipped text, arrows through labels and cramped spacing.

## Placing in the doc

- A new figure REPLACES the old widget or image in place: insert it where the old one was, then delete the old block.
- Upload a figure as an artifact asset (copy it to a readable path first), then `create` a blob and insert `![alt](blob/…)`.
- New content (figures, snippets, Try-its, Go deepers) is written directly. Anything that rewords Henry's existing text is laid as a suggestion (`"suggest": true`).

## Handout conventions (as in Day 1)

- **Top of each session tab:**
  - Learning objectives ("By the end of this session you can: …").
  - "Location on the map": the workshop map with this session's column highlighted and the rest greyed out.
  - A Contents list of the parts.
- **Parts:** each part is `# A · …`, `# B · …`, and so on. Slides go under `##`, and each slide's handout-only material sits under `### Explanation` and `### Go deeper: …` (Go deeper is purely additional).
- **Markers:** `[caption: …]` sits under a figure and `<!--click through-->` marks a slide build. `[box: …]` marks a boxed aside, and `[TL;DR box: …]` a summary box.
- **Order and code:** each part opens with intuition and motivation, then moves to theory and formalism. A short PyTorch snippet follows each major concept, and "Try it:" exercises include their answers.
- **Formulas:** display formulas go in latex code blocks. Inline maths is `$…$` inside code spans.
- **Restating:** a part may restate a formula so it reads on its own. Don't re-teach the same material across sessions, and keep cross-references to a minimum.
- **Capitalisation:** always write "Deep Learning" with capitals.
- **Never drop content:** move material off the slides into Explanation or Go deeper instead.
- **Slides stay light:** no long sentences; the full prose goes in the Explanation.
