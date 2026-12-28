#!/bin/sh
# Builds web/dist from the newest data. Usage: web/scripts/build.sh [out_dir] [origin]
# out_dir is relative to web/. Needs Blood 0.0.25, and wasm-ld from LLVM's lld.
set -eu
cd "$(dirname "$0")/.."
export PATH="$HOME/.blood/bin:$PATH"
# Homebrew does not always put these on the PATH.
for dir in /opt/homebrew/opt/lld/bin /opt/homebrew/opt/llvm/bin /usr/local/opt/lld/bin /usr/local/opt/llvm/bin; do
    if [ -d "$dir" ]; then PATH="$PATH:$dir"; fi
done
for tool in blood wasm-ld; do
    command -v "$tool" >/dev/null || { echo "build: $tool is missing, see web/README.md" >&2; exit 1; }
done

scripts/sync-data.sh

# One program at a time: two builds at once in a workspace stop each other.
mkdir -p target
wasm() { blood build "$1" -o "$2" --emit cdylib --target wasm32-unknown-unknown --opt z --lto full; }
wasm sopp_island.root target/soppsted.wasm
wasm sopp_probe.root target/probe.wasm # only used by verify.test.mjs
blood build sopp_site.main -o target/sopp-site

# The site builder never deletes, so old hashed assets and data would pile up.
[ "${1:-dist}" != dist ] || rm -rf dist
./target/sopp-site "$@"
