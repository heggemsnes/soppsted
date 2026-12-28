#!/bin/sh
# Builds the website, tests it and publishes it at https://soppsted.com.
# Usage: web/scripts/deploy-cf.sh
# Uses CLOUDFLARE_API_TOKEN (and CLOUDFLARE_ACCOUNT_ID) if set,
# otherwise reads from ${CLOUDFLARE_CONFIG:-$HOME/.config/soppsted/cloudflare.json}.
set -eu
cd "$(dirname "$0")/.."

config="${CLOUDFLARE_CONFIG:-$HOME/.config/soppsted/cloudflare.json}"
setting() { bun -e 'console.log((await Bun.file(process.argv[1]).json())[process.argv[2]] ?? "")' "$config" "$1"; }
if [ -z "${CLOUDFLARE_API_TOKEN:-}" ]; then
    [ -f "$config" ] || { echo "deploy-cf: set CLOUDFLARE_API_TOKEN, or put the key in $config" >&2; exit 1; }
    CLOUDFLARE_API_TOKEN=$(setting api_token)
    CLOUDFLARE_ACCOUNT_ID=${CLOUDFLARE_ACCOUNT_ID:-$(setting account_id)}
    export CLOUDFLARE_ACCOUNT_ID
fi
export CLOUDFLARE_API_TOKEN

scripts/build.sh dist https://soppsted.com
bun test ./scripts/verify.test.mjs
# `soppcast` is the name the Cloudflare Pages project was created with. It cannot be renamed there.
bunx wrangler@4 pages deploy dist --project-name soppcast --branch main --commit-dirty=true
