# Deep Learning Workshop 2026 — build pipeline.
#
#   sources (edit these)                  build (never edit)
#   lectures/*/slides.qmd + NN_*.qmd  ->   _site/lectures/*/slides.html, handout.html (+ .pdf of each)
#   extras/*/index.qmd                ->   _site/extras/*/index.html
#   labs/, lab-series/ (*.ipynb)      ->   _site/labs/…, _site/lab-series/… (read-only pages)
#   tools/figures/fig_*.py            ->   assets/figures/*.svg (committed; a figure a fig_*.py writes is regenerated, the rest are hand-drawn SVGs)
#
# Everything rendered goes to _site/ (git-ignored). Requires Quarto (brew install quarto) and uv;
# the PDFs (tools/render_pdfs.sh, run by Quarto after every render) also need Google Chrome.
#
#   make            render the whole site into _site/
#   make open       open the rendered site in the browser
#   make preview    live preview while editing (re-renders on save)
#   make slides     render only the two decks (+ handouts)
#   make lectures   per-lecture wrapper decks (tools/lectures/make_wrappers.py) -> _site/lectures/L*/slides.html, handout.html
#   make export     copy the built lectures into ../course-materials-f2026, named and linked for students
#   make figures    regenerate the data-plot figures
#   make deck       the decks from the doc exports: changed sessions' dev decks + full deck/handout (skips what is up to date)
#   make deck-dev   dev decks only (one per session, seconds); make deck-serve to view them with live reload
#                   all three take DAY=1 or DAY=2 to do one day only
#   make check      overflow check: every slide of the rendered decks that runs past the bottom (needs Google Chrome)
#   make test       offline smoke test of every notebook (fake data; code paths only)
#   make test-online   real run of every notebook, executed copies kept in _executed/
#   make test-resume   rerun only the notebooks that failed or didn't run last time (online)
#   make clean      remove _site/, _freeze/ and other build output

QUARTO ?= uv run quarto
PY     ?= uv run python

.PHONY: lectures export all site open preview slides figures check test test-online test-resume clean help deck deck-dev deck-serve

all: site

site:
	$(QUARTO) render

open:
	open _site/index.html 2>/dev/null || xdg-open _site/index.html

preview:
	RENDER_PDFS=0 $(QUARTO) preview   # no PDF printing on every save

slides:
	$(QUARTO) render lectures/01_day-1-foundations/slides.qmd
	$(QUARTO) render lectures/02_day-2-sequences-to-practice/slides.qmd

lectures:
	$(PY) tools/lectures/make_wrappers.py
	for f in lectures/L*/slides.qmd; do RENDER_PDFS=0 $(QUARTO) render $$f || exit 1; done

export:
	$(PY) tools/lectures/export_student.py ../course-materials-f2026

figures:
	$(PY) tools/figures/make_figures.py

check:
	uv run -q --with playwright python tools/review/overflow.py

test:
	$(PY) tools/nbtest/run.py --all

test-online:
	$(PY) tools/nbtest/run.py --all --online --save-executed _executed/

test-resume:
	$(PY) tools/nbtest/run.py --failed --online --save-executed _executed/

clean:
	rm -rf _site _freeze .quarto _executed .nbtest-last*.json
	find . -name "*.quarto_ipynb" -delete

help:
	@sed -n '1,24p' Makefile

DAYFLAG = $(if $(DAY),--day $(DAY))

deck:
	$(PY) tools/review/deck.py $(DAYFLAG) sync --full

deck-dev:
	$(PY) tools/review/deck.py $(DAYFLAG) sync

deck-serve:
	$(PY) tools/review/deck.py $(DAYFLAG) serve
