# Explanation pass — agent brief (agreed with Henry, 2026-10-13)

You are rewriting ONE lecture block, `lectures/NN_slug/slides.qmd`, so that its **handout reads as a self-contained textbook chapter**. The slides are the reduced, presentation version of the same material. The handout is the full version: a student who never attended must be able to learn the block from the handout alone.

## What changes

1. **Delete every `::: {.notes}` block.** The deck will have no speaker notes. The old notes were written as narration (Henry speaking); use them as *raw material only*.
2. **After each slide's visible content, add one `::: {.explanation}` block.** It renders only in the handout (a Lua filter strips it from the deck), so it never affects slide overflow. Placement on each slide, in order:
   slide surface (title, bullets, tables, figures, fragments) → `::: {.explanation}` → any `.go-deeper` fold(s) that belong to the slide.
   Every `##` slide gets exactly one explanation block. Stage directions that were in the old notes as HTML comments (`<!-- … -->`) may stay as comments directly under the slide title (they are Henry's presenter cues and don't render). Don't put them inside the explanation.
3. **Remove precise references to the Machine Learning course.** Lecture/lab numbers and codes (e.g. "(ML L02)", "in ML Lab 11", "L10, Lab 10", "ML-26", "GRAD-C24") become simply "in the Machine Learning course", or are deleted when the sentence works without them. This applies everywhere in the block: slide surface, tables, folds, try-its. A table column that only held lecture/lab codes (e.g. a "Where" column) should be dropped, or replaced with topic-level wording if it carried meaning. Do **not** touch "Companion notes: W? §?" pointers. Those are the Deep Learning companion notes, not the Machine Learning course.

Leave everything else on the slide surface as it is: titles, bullets, maths, fragments, folds, try-its, figures, map strips and the slide order. The slide surface is out of scope for this pass, apart from the Machine Learning course references.

## What an explanation is

It explains the slide fully to a student reading on their own, in plain and intuitive language. It is student-facing **notes**, not a script.

- **Explain every element that is visible on the slide.** If a word, node, table row, bullet, figure, code line or equation appears on the slide, the reader should finish the explanation knowing what it is, why it is there, and how it relates to the other items on the slide. Henry's example: on the map slide, "generalisation" sits in the first row next to the loop and optimisers. The explanation must say what generalisation is, and why it belongs with the training loop (we optimise training loss but care about unseen data, and every row-one tool is about closing that gap).
- **Go from intuition to precision.** Start with the idea in words, give an example or analogy where one helps, and then connect it to the notation on the slide. When there's an equation, gloss each symbol in a sentence. Leave full derivations to the fold, and point to it ("The *Go deeper* box below derives this.").
- **Say why, not only what.** Why this method rather than the obvious alternative, what problem it solves, the common confusion and how to avoid it, and when it matters for a social-science or policy thesis.
- **Self-intelligible, with few pointers** (Henry, 2026-10-13). Every explanation must make sense on its own. When it relies on a concept from elsewhere, give a one-clause reminder inline (a short definition beats "(see …)"). Use a pointer only where it saves repeating something substantial (a derivation, a worked example, more than a couple of sentences): one short pointer, slide title or block number, never a chain. At most one forward pointer per explanation; forward links belong on "Where this sits". Mention the *Go deeper* box only when the reader needs to know the formal version exists, never "the second box". No companion-notes pointers in folds or explanations: each block lists its companion-notes chapters once, on the "Where this sits" Go deeper line. Define each concept once where it matters most, and don't restate the bullets.
- **Length is whatever the slide needs, with no padding.** Logistics, map-strip and closing slides: roughly 40–120 words. Concept slides: typically 250–600 words. A dense core slide can run longer if every sentence earns its place.

## Form

- Structured notes: short paragraphs (2–5 sentences). Use bullet lists for parallel items (the rows of a table, the steps of an algorithm, a list of options), and **bold lead-ins** where they help scanning. When an explanation runs past about 300 words, break it with `####` sub-headings. Never use `#`, `##` or `###` inside an explanation.
- Voice: address the reader as "you", use "we" for the shared work of the workshop. No Henry-as-speaker ("I'll show…", "as I said"), and no stage language ("click", "pause", "in the room", "on the next click", "let's see", "ask your neighbour"). "The table above" and "the figure" are fine, because the reader sees the slide content directly above.
- Maths: `$…$` inline, at most one short `$$…$$` display, and only if it helps the gloss. Use the notation already in the block.
- British spelling (generalisation, optimise). Always capitalise **Deep Learning** and **Machine Learning** (and "the Machine Learning course").
- Prefer social-science and policy examples that look like thesis problems where they fit naturally (the block already uses some, so reuse those rather than inventing many new ones).
- Accuracy: don't invent facts about the course (dates, rooms, assessment, tools). Use only what's on the slides or in the source material. Technical content must be correct. If you're unsure about a claim, leave it out.

## Sources you may use

The block's own notes, folds and slides; the block's notebook (`labs/labs-workshop-proposed/NN_*.ipynb`); the companion notes `.tex` (grep section headings first, since they're long); `planning/01-design-brief.md`; `planning/02-ml-course-coverage.md` (what students saw in the Machine Learning course, so you know what you can assume and what to re-explain briefly); `OUTLINE.md`.

## Check before you finish

- The number of `## ` slide headings equals the number of `::: {.explanation}` blocks, and there are 0 `{.notes}` left.
- `:::` fences balance (an explanation is a plain 3-colon div; don't break enclosing `::::` column or map fences).
- No match for: `ML L[0-9]`, `ML Lab`, `Lab [0-9]+` referring to the Machine Learning course, `L[0-9]{2}\b` course codes, `ML-26`, `GRAD-C24`.
- No `#`/`##`/`###` inside explanation blocks. No stage language. "Deep Learning" is capitalised.
- Read three of your explanations back as a student would, and ask of each one: does every visible element on the slide now make sense?
