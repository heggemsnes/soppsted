# Vendored: blood-web

- Upstream: <https://github.com/anomalyco/blood-web>, branch `dev`
- Commit: `08b8d5e008bb57994b90a7b05db58cc712f192f3`
- Licence: MIT, see [LICENSE](LICENSE)

Every file here is an unmodified copy, except this one. Only what the site is built from is kept:

| Kept | What it is |
|---|---|
| `pkg/web/` | The `web` package: views, islands, commands, diffing |
| `pkg/web_build/` | The `web_build` package: writes the static site |
| `js/blood-dom.min.js` | The browser runtime, served with the site |
| `LICENSE`, `README.md` | From upstream |

Left out: `docs/`, `examples/`, `scripts/`, `.github/`, `AGENTS.md`, `workspace.blood`, the git settings, the
readable sources and tests in `js/`, and the runtimes for audio, canvas, GPU and workers. Links to them in `README.md` therefore only work upstream.

To update, copy the same paths from a newer commit, change the commit above, and run the checks in
[web/README.md](../../README.md).
