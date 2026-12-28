# blood-web

Unified web framework for [Blood](https://github.com/anomalyco/blood) — one small kernel from a 0 KB static landing page to a fast client-side SPA.

- **Design synthesis (20 tracks):** [`docs/research.md`](docs/research.md)
- **Landing-page migration guide:** [`docs/migrating-a-landing-page.md`](docs/migrating-a-landing-page.md)

## Measured sizes (Dec 26, 2026)

Built with `blood 0.0.23` (`--emit cdylib --target wasm32-unknown-unknown --opt z`), **zero host imports**, **zero `unsafe`**, and **no `wasm-opt`**:

| Artifact | Raw | Gzip (-9) | Brotli (-11) |
| --- | ---: | ---: | ---: |
| `blood-dom.min.js` (full Tier 1 + Tier 2 + SSE runtime) | 9,742 B | 3,694 B (3.6 KiB) | **3,328 B (3.3 KiB)** |
| `counter.wasm` (full keyed `Reconciler` + `IslandHost` + `std.hot`) | 57,259 B | 23,883 B (23.3 KiB) | **20,850 B (20.4 KiB)** |
| `counter.wasm` (initial flat-diff Spike #1, `3ddf5a7`) | 38,593 B | 16,267 B (15.9 KiB) | **13,843 B (13.5 KiB)** |
| `todo.wasm` (keyed list, `View.scope`, `form_parse`, events) | 74,540 B | 30,433 B (29.7 KiB) | **26,499 B (25.9 KiB)** |

Example multi-page build (`examples/landing` → `target/landing-dist`):

| Route | Tier | JS | WASM |
| --- | --- | --- | --- |
| `/` | `1 (ops)` | `blood-dom.<hash>.js` (3.2 KiB br) | **0 B** |
| `/demo` | `2 (wasm)` | `blood-dom.<hash>.js` (3.2 KiB br) | 2 lazy islands (`interact` + `visible`) |
| `/privacy` | `0 (static)` | **0 B** (no `<script>` tag) | **0 B** |
| `/404.html` | `0 (static)` | **0 B** (no `<script>` tag) | **0 B** |

## Packages & layout

- `pkg/web/` (`caps: []`, pure Blood, native + `wasm32`)
  - `op.blood` — `BWOP` v1 binary DOM-patch encoder (LEB128 operands, UTF-8 string arena, SVG, props, `ADOPT`, `base64_encode`)
  - `safe.blood` — sealed `SafeHtml`, `SafeUrl`, `Secret<T>`, HTML escaping, `escape_script_json`, safe attribute/URL checks (allows `:` in `data-*`)
  - `view.blood` — `Tier`, `Cell<T, E>`, `CellScope`, `Event`, `Cmds<Msg>` (+ `Cmds.scope`), `IslandSpec`, `View<Msg>` (+ `View.scope`, `View.island`, `View.hole`, `View.cell`, `key`, `rev`)
  - `html.blood` — HTML5 + SVG + attribute helpers, Tier 0 native browser helpers (`popover`, `command`), Tier 1 `ClientOp`s (`client_copy`, `client_tab`, `client_platform_tabs`, `client_theme_toggle`, `client_toggle_class`, `client_toggle_hidden`, `client_dialog_open`/`close`, `client_share`, `client_scroll_to`)
  - `diff.blood` — `render_html` (`.Static` / `.Resumable`), `mount_ops`, `resume_ops`, keyed `Reconciler<Msg>` with `rev` subtree memoization
  - `island.blood` — `IslandHost<State, Msg>` (`std.Storable` WASM host wrapper with retry-safe `flush`)
  - `doc.blood` — full HTML5 `Document` & SEO `Head` (OG, Twitter, JSON-LD, font preloads, favicons, import maps, View Transitions, no-FOUC theme init, automatic Tier 0/1/2 script emission)
  - `route.blood` — `Router` (static > `:param` > `*wildcard`, `base_path`), `join_base`, percent encode/decode, `form_parse`/`form_encode`, default-deny `check_csrf`
  - `stream.blood` — out-of-order streaming SSR (`stream_chunk`), `LiveSession<State, Msg>`, SSE frames (`sse_bwop`, `sse_resync`, `sse_keepalive`), BLAKE3 `content_hash`/`etag`, `mime_type`, `cloudflare_headers`
- `pkg/web_build/` (`caps: [.Fs, .Stdio]`) — pure Blood SSG (`Site`, plus `Site.for_subpath` for subfolders of an existing site): emits static build artifacts only (no deploy config) — BLAKE3 content-hashed assets, recursive `public/` copy, conditional `blood-dom.<hash>.js` emission, `sitemap.xml`, `robots.txt`, `_headers`, `build-manifest.json` (or `manifest_path` outside `out_dir`), and per-route `BuildReport` (tested in-memory with `std.sys.MemFs`).
- `js/` — `blood-dom.js` (and `blood-dom.min.js`), `test.mjs` (headless E2E + size report), `serve.mjs` (local preview server).
- `examples/` — `counter/` (Spike #1), `todo/` (Spike #2: one app across `service` load, SSG, no-JS form POST, streaming `Cell`, Live SSE, and WASM), `landing/` (Hex-style multi-page site).

## Build & test

```sh
# Check, lint, and run Blood unit & integration tests (17 tests)
blood check --all-errors
blood lint
blood test --engine native

# Build zero-import WASM islands
mkdir -p target
blood build counter.root -o target/counter.wasm --emit cdylib --target wasm32-unknown-unknown --opt z
blood build todo.root -o target/todo.wasm --emit cdylib --target wasm32-unknown-unknown --opt z

# Build example landing site -> target/landing-dist/ (or pass an optional output dir)
blood build landing.main -o target/landing-build
./target/landing-build

# Run JS/WASM E2E checks + size report (and optionally preview on 127.0.0.1)
bun js/test.mjs
bun js/serve.mjs target/landing-dist 4173
```

### Windows x64

Requires LLVM 16+ (`clang.exe`, `lld-link.exe`, and `wasm-ld.exe`), MSVC C++ Build Tools with the Windows SDK, and [Bun](https://bun.sh) for `js/test.mjs` and `js/serve.mjs` (pass `-SkipJs` to skip the JS step). `scripts/build-windows.ps1` works in Windows PowerShell 5.1 and PowerShell 7, downloads and SHA-256-verifies the official Blood `0.0.23` Windows x64 archive (unless `-BloodBin` or `BLOOD_BIN` is set), and keeps `BLOOD_CACHE_DIR` and `--db` outside the checkout:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build-windows.ps1
```

Pass `-LlvmBin <dir>` if LLVM is not in `C:\Program Files\LLVM\bin` or on `PATH`, or `-BloodZip <path>` to reuse a pre-downloaded `blood-0.0.23-windows-x86_64.zip` (still SHA-256-verified).
