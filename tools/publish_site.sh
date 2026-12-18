#!/usr/bin/env bash
# Publish the rendered site (docs/) to the gh-pages branch as ONE fresh commit, force-pushed,
# so old renders never pile up in history. GitHub Pages serves gh-pages. Run `make` first.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f docs/index.html ] || { echo "docs/ not rendered: run make first" >&2; exit 1; }
url=$(git remote get-url origin)
src=$(git rev-parse --short HEAD)
touch docs/.nojekyll
rm -rf docs/.git
trap 'rm -rf docs/.git' EXIT
git -C docs init -q -b gh-pages
git -C docs add -A
git -C docs commit -q --no-verify -m "chore(site): publish rendered site from $src"
git -C docs push -q -f "$url" gh-pages
echo "published $src to gh-pages"
