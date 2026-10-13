SRC_TXT — the plain-text editing copy of the whole workshop
============================================================

Edit these files, not the .qmd / .ipynb. Claude carries your edits into the real sources.

Folders
  0_site/        landing page, syllabus, readings, READMEs
  1_lectures/    the nine blocks (slides + explanations + folds), per day; 00_ = the day wrapper
  2_extras/      the nine extras handouts

Notebooks (labs/, lab-series/) are NOT here: edit them directly in Jupyter, then tell Claude which ones changed.

How to edit
  - Change any text freely: rewrite, delete, add lines or whole new slides/sections.
  - Keep the === anchor lines (=== 03.04 · Title ===, === 2.1 · Title ===).
    To add a slide or section, write a new ===  New title  === line; leave the number off.
  - Notes or requests for Claude: start a line with >>   e.g.  >> too dense, split into two slides
  - Labels you'll see: --- EXPLANATION --- (the handout text under each slide), --- GO DEEPER --- (fold-outs), [KEY POINT], [TRY IT],
    [FIGURE file.svg: caption], [PLOT] (generated chart), (stage direction: …).
    Maths stays in $…$. Code sits indented between [code] and [end code].

Then tell Claude: "propagate" (everything) or "propagate block 04" / "propagate extras/uncertainty".
Claude diffs each file against src_txt/.baseline/, edits the sources, re-renders, and refreshes these files.
Don't touch .baseline/.
