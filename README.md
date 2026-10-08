# Deep Learning Workshop 2026

Condensed two-day Deep Learning workshop for the Hertie School Master of Data Science (November 2026), supported by the ML Clinic drop-in sessions through the semester.

This repo is laid out as a [DSL teaching toolkit](https://github.com/hertie-data-science-lab/dsl-teaching-toolkit) materials repo (`lectures/NN_*`, `labs/NN_*`, `readings/NN_*`, `solutions/`, `SYLLABUS.md`, `publish.yml`, `.releaseignore`) with Quarto sources inside the session folders.

- `quarto preview` renders a standalone preview site (`_quarto.yml`); delivery to students goes through the toolkit.
- Design: see the workspace `planning/01-design-brief.md`.

Layout: `lectures/` holds the two decks (one per day; the nine blocks are sections within them). `labs/` and `readings/` hold the further-work notebooks and optional further reading; `extras/` holds previous-year material at full depth for the topics we skip, one session folder per day, one file per block.

| Day | Deck | Blocks |
|---|---|---|
| 1 | `lectures/01_day-1-foundations/` | 01 Orientation & the map · 02 Recap & what's different · 03 Training loop & backprop · 04 Making training work · 05 CNNs & vision |
| 2 | `lectures/02_day-2-sequences-to-practice/` | 06 Sequences to attention · 07 Transformers · 08 LLMs in practice · 09 DL for your thesis |
