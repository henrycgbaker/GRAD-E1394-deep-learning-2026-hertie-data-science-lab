# _theme/

`henry_baker.scss` — house theme for the workshop decks (builds on the ML-26 lecture theme's structure; see header comment).
`include.html` — MathJax 4 config (Pagella math font, matches the ML-26 lectures).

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
