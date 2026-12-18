# GRAD-E1394: Deep Learning - build pipeline.
#
#   sources (edit these)                  build (never edit)
#   lectures/<NN_topic>/slides.qmd    ->   docs/lectures/<NN_topic>/slides.html, handout.html (+ .pdf of each)
#   extras/*/index.qmd, slides.qmd    ->   docs/extras/*/index.html, slides.html, handout.html
#   labs/ (*.ipynb)                   ->   docs/labs/... (read-only pages)
#   tools/figures/doc/**/*.py         ->   assets/figures/doc/ (built, git-ignored: the figures the decks use)
#   tools/figures/fig_*.py            ->   assets/figures/*.svg (committed; a figure a fig_*.py writes is regenerated, the rest are hand-drawn SVGs)
#
# Everything rendered goes to docs/ (git-ignored; `make publish` pushes it to gh-pages for GitHub Pages). Requires Quarto (brew install quarto) and uv;
# the PDFs (tools/render_pdfs.sh, run by Quarto after every render) also need Google Chrome.
#
#   make            build the figures that changed, then render the whole site into docs/
#   make open       open the rendered site in the browser
#   make publish    push docs/ to the gh-pages branch as one fresh commit (the live site)
#   make preview    live preview while editing (re-renders on save)
#   make slides     render every lecture (slides + handout); S=02_engine-inference for one lecture folder
#   make figures-doc   build the deck figures into assets/figures/doc/ (only scripts that changed; about 3 min from a fresh clone)
#   make figures    regenerate the committed data-plot figures
#   make deck       changed lectures' dev decks + full slides/handout (tools/review/deck.py; skips what is up to date)
#   make deck-dev   dev decks only (one per lecture, seconds); make deck-serve to view them with live reload
#   make check      overflow check: every slide of the rendered decks that runs past the bottom (needs Google Chrome)
#   make test       offline smoke test of every notebook (fake data; code paths only)
#   make test-online   real run of every notebook, executed copies kept in _executed/
#   make test-resume   rerun only the notebooks that failed or didn't run last time (online)
#   make clean      remove docs/, _freeze/ and other build output

QUARTO ?= uv run quarto
PY     ?= uv run python

.PHONY: all site open publish preview slides figures figures-doc check test test-online test-resume clean help deck deck-dev deck-serve

all: site

site: figures-doc
	$(QUARTO) render

open:
	open docs/index.html 2>/dev/null || xdg-open docs/index.html

publish:
	tools/publish_site.sh

preview:
	RENDER_PDFS=0 $(QUARTO) preview   # no PDF printing on every save

slides: figures-doc
	for f in lectures/$(or $(S),*)/slides.qmd; do $(QUARTO) render $$f || exit 1; done

figures-doc:
	$(PY) tools/figures/doc/build.py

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
	rm -rf docs _freeze .quarto _executed .nbtest-last*.json
	find . -name "*.quarto_ipynb" -delete

help:
	@sed -n '1,26p' Makefile

deck:
	$(PY) tools/review/deck.py sync --full

deck-dev:
	$(PY) tools/review/deck.py sync

deck-serve:
	$(PY) tools/review/deck.py serve
