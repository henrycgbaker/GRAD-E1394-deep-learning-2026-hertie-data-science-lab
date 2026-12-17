> Superseded for notes/narration by `EXPLANATION_PASS.md` (2026-10-13). Kept for the fragment and slide-surface rules.

# Layering pass — agent brief

You are revising ONE block file in place: `/mnt/user-data/outputs/repo/lectures/<NN>_<slug>/slides.qmd`. Read `/mnt/user-data/outputs/repo/lectures/AUTHORING.md` fully first (the "Layering model" section is the brief for this pass), then your block.

Do, in this order:
1. **Fragments for formalism.** Find every slide that introduces a formula or a formal object (an equation, an update rule, a matrix expression, an algorithm, a loss, a parameter count). Give it the three-stage build: words → symbols → annotated pieces, using `::: {.fragment}` blocks. Where an argument is "problem → fix" or "naive → better", make the fix a fragment. Do not add fragments anywhere else. Remove any purely decorative fragments.
2. **Narration, not stage directions.** Rewrite every `::: {.notes}` as 3–6 sentences of prose a student could read a week later: the intuition, the analogy, the "why this and not that", the common confusion. Stage directions (click, pause, ask, poll, timing) move to an HTML comment `<!-- … -->` inside the notes block. Keep Henry's voice: first person plural, direct, no filler. Every slide must have a notes block.
3. **Slide surface discipline.** If a slide's visible content exceeds the layer-1 limits (one idea; ≤1 displayed equation; ≤4 one-line bullets or one small table), move the overflow into a fragment (if it is unpacking), a fold (if it is formal detail), or the narration (if it is argument). Do not delete substance; relocate it. Do not change the slide sequence, titles, folds' content, the try-it, the map, or the "Where this sits" slide except to apply these rules.
4. **Verify.** Run `cd /mnt/user-data/outputs/repo && MATHJAX_LOCAL="file:///tmp/claude-0/-home-claude/3708e001-5ba4-5dcb-8360-820a088f5dac/scratchpad/mj/package/tex-mml-chtml.js" bash lectures/check_block.sh NN`. It must report 0 overflowing (the check measures with all fragments present and folds collapsed). Fix and re-run until clean. Then open the rendered `handout.html` path it prints with Read on a screenshot? — no: just grep it for `class="notes"` count == slide count to confirm narration is present on every slide.

Report in ≤120 words: slides, fragments before→after, overflow result, anything you were unsure about. Use Read/Edit/Bash only; no mcp__remote-devices tools.
