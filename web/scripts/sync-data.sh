#!/bin/sh
# Puts in place what the website is built from. build.sh runs this. The maps and the other weather
# grids are not needed: the page reads them from the address in the manifest.
# Usage: web/scripts/sync-data.sh [export_dir]
set -eu
cd "$(dirname "$0")/.."
from=${1:-../outputs/norway}
host=https://data.soppsted.com

mkdir -p public/data content
for f in norway_manifest.json backtest_report_v2.json; do cp "$from/$f" public/data/; done # both are in git

# Only read by the site builder and the tests. Too big for git, so a fresh clone downloads it once.
grid=timing_2026.bin
if [ -f "$from/$grid" ]; then
    cp "$from/$grid" content/
elif [ ! -f "content/$grid" ]; then
    echo "sync-data: downloading $grid from $host" >&2
    curl -fsSL --compressed "$host/$grid" -o "content/$grid.part"
    mv "content/$grid.part" "content/$grid"
fi
