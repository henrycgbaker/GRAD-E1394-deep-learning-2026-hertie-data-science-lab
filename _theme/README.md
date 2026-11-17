# _theme/

`henry_baker.scss` — house theme for the workshop decks (builds on the ML-26 lecture theme's structure; see header comment).
`include.html` — MathJax 4 config (Pagella math font, matches the ML-26 lectures), and the fit script: text stays one size; pictures grow into spare room or shrink so a slide fits (measured over every click step); no other automatic layout.
`vscode-light.theme` — code colours (VS Code Light+); give every code block its language.

Components the decks use:

| Syntax | What |
|---|---|
| `::: {.callout-note .go-deeper title="Go deeper: …"}` | the formal/technical tier; handout only (`explanation.lua` drops it from the deck), a collapsible box there |
| `::: {.callout-note .skipped title="We’re skipping this: …"}` | dropped topic → points to `extras/` |
| `::: {.callout-tip .try-it title="Try it"}` | the 10-minute active element |
| `::: {.callout-important}` | centred "key idea" box (same as ML-26) |
| `# Part title` (level-1 heading) | part divider / session opener: a dark slide in the deck (explanation.lua sets the background), any text on it in italics |
| `[workshop]{.tier .workshop}` `[notebook]{.tier .notebook}` `[depth]{.tier .depth}` | tier badges |
| `::: {.map}` with `[…]{.node .here}` `.done` `.core` `.skipped` | the map slide |
| `{.dim-past}` on a slide | past fragments dim as you advance |
| `<div class="hb-gap"></div>` / `<div class="hb-space"></div>` | flexible spacer (blocks spread over the slide) / fixed modest line break |
| `::: {.fragment .hb-li fragment-index=N}` around a one-item list | one bullet per click |
| `[…]{.hb-red}` `[…]{.hb-black}` `{.hb-centre}` `[…]{.hb-footnote}` | colour overrides (bold is red by default), centring, small grey note |
| `::: {.hb-mds}` (`.hb-small`), `::: {.hb-list-cols}` / `{.hb-list-row}`, `::: {.hb-ladder}` | box at body size (smaller), list in columns / on one line, bottom-up ladder |
| `::: {.hb-gifpause}` with a GIF and a `{.hb-still .hb-nofit}` image | animation that plays on arrival; click shows the still frame, click again restarts |
| `{.hb-nofit}` (`.hb-fill`, `.hb-thumb`, `.hb-float`) on an image | kept out of the fit script's scaling (fixed sizes) |
| `:::: {.columns .hb-top-align}`, `[…]{.hb-label}` | columns that don't re-centre on clicks; equal-height labels above swapped pictures |
| `::: {.hb-mathleft}`, `{.hb-float-note}` | display maths left-aligned so `=` line up across clicks; a note floated beside it |
| `::: {.hb-map-nav}` with `[…]{.hb-day}` `[…]{.hb-badge .hb-here}` | "location on the map" session badges |
