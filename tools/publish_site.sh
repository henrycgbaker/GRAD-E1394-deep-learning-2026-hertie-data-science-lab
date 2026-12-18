#!/usr/bin/env bash
# Publish the rendered site (docs/) to the gh-pages branch as ONE fresh commit, force-pushed,
# so old renders never pile up in history. GitHub Pages serves gh-pages. Run `make` first.
# The decks are self-contained (figures embedded), so assets/ files no page links to are left out:
# that keeps the site under the 1 GB GitHub Pages limit.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f docs/index.html ] || { echo "docs/ not rendered: run make first" >&2; exit 1; }
url=$(git remote get-url origin)
src=$(git rev-parse --short HEAD)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
rsync -a --exclude assets/ docs/ "$stage/"
# copy only the assets some page refers to (by file name)
names=$(grep -rhoE 'assets/[^"'"'"' )>]+' docs --include='*.html' --include='*.json' | xargs -n1 basename | sort -u)
(cd docs && find assets -type f) | while read -r f; do
  if grep -qxF "$(basename "$f")" <<<"$names"; then mkdir -p "$stage/$(dirname "$f")"; cp "docs/$f" "$stage/$f"; fi
done
touch "$stage/.nojekyll"
git -C "$stage" init -q -b gh-pages
git -C "$stage" add -A
git -C "$stage" commit -q --no-verify -m "chore(site): publish rendered site from $src"
echo "site size: $(du -sh "$stage" | cut -f1)"
git -C "$stage" push -q -f "$url" gh-pages
echo "published $src to gh-pages"
