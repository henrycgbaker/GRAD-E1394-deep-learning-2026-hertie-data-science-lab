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
#   make figures    regenerate the data-plot figures
#   make day1       Day 1 from the doc exports: changed sessions' dev decks + full deck/handout (skips what is up to date)
#   make day1-dev   Day 1 dev decks only (one per session, seconds); make day1-serve to view them with live reload
#   make check      overflow check of every slide block (needs playwright)
#   make test       offline smoke test of every notebook (fake data; code paths only)
#   make test-online   real run of every notebook, executed copies kept in _executed/
#   make test-resume   rerun only the notebooks that failed or didn't run last time (online)
#   make clean      remove _site/, _freeze/ and other build output

QUARTO ?= uv run quarto
PY     ?= uv run python
BLOCKS := 01 02 03 04 05 06 07 08 09

.PHONY: all site open preview slides figures check test test-online test-resume clean help day1 day1-dev day1-serve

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

figures:
	$(PY) tools/figures/make_figures.py

check:
	@for n in $(BLOCKS); do echo "block $$n: $$(bash lectures/check_block.sh $$n | grep -E 'slides,|OVERFLOW' | tr '\n' ' ')"; done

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
	@sed -n '1,23p' Makefile

day1:
	$(PY) tools/review/day1.py sync --full

day1-dev:
	$(PY) tools/review/day1.py sync

day1-serve:
	$(PY) tools/review/day1.py serve
