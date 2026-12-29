#!/bin/sh
# Puts in place what the website is built from. build.sh runs this. The maps and the other weather
# grids are not needed: the page reads them from the address in the manifest.
# Usage: web/scripts/sync-data.sh [export_dir]
set -eu
cd "$(dirname "$0")/.."
from=${1:-../outputs/norway}
host=https://data.soppsted.com

mkdir -p public/data content
for f in norway_manifest.json backtest_report_v3.json; do cp "$from/$f" public/data/; done # both are in git

# The site publishes everything in public/data, so a report from an older model must not be left there.
rm -f public/data/backtest_report_v2.json

# Only read by the site builder and the tests. Too big for git, so a fresh clone downloads it once.
# It must be the export the manifest describes. The version in the address gets past older copies in the cache.
grid=timing_2026.bin
if [ -f "$from/$grid" ]; then
    cp "$from/$grid" content/
    rm -f "content/$grid.version"
else
    version=$(sed -n 's/.*"generated_at":"\([^"]*\)".*/\1/p' public/data/norway_manifest.json | sed 's/:/%3A/g; s/+/%2B/g')
    if [ -z "$version" ]; then echo "sync-data: the manifest has no generated_at" >&2; exit 1; fi
    if [ ! -f "content/$grid" ] || [ "$(cat "content/$grid.version" 2>/dev/null)" != "$version" ]; then
        echo "sync-data: downloading $grid from $host" >&2
        curl -fsSL --compressed "$host/$grid?v=$version" -o "content/$grid.part"
        mv "content/$grid.part" "content/$grid"
        echo "$version" > "content/$grid.version"
    fi
fi
