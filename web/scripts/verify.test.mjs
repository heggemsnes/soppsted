// Checks a finished build: bun test ./web/scripts/verify.test.mjs
import { beforeAll, describe, expect, setDefaultTimeout, test } from "bun:test";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

// Without the maps in outputs/norway, the tests read them from the live site, which takes a while.
setDefaultTimeout(60_000);

const ROOT = join(import.meta.dir, "..");
const DIST = join(ROOT, "dist");
const read = (path) => readFileSync(join(DIST, path), "utf8");
const manifestText = read("data/norway_manifest.json"), manifest = JSON.parse(manifestText);
const home = read("index.html");
const asset = (stem, ext) => {
  const hit = home.match(new RegExp(`/assets/${stem}\\.[0-9a-f]{12}\\.${ext}`));
  if (!hit) throw new Error(`no hashed ${stem}.${ext} in index.html`);
  return hit[0].slice(1);
};
const runtime = asset("blood-dom", "js");
const wasmFile = asset("soppsted", "wasm");
const { mountWasm } = await import(join(DIST, runtime));
/** Where the build put each script, under the name it has in web/js. */
const published = Object.fromEntries(Object.entries(JSON.parse(read("build-manifest.json")).assets).map(([name, url]) => [name.replace("vendor/", ""), url.slice(1)]));
const script = (name) => import(join(DIST, published[name]));
const bridge = await script("map-bridge.js");
const rasters = await script("rasters.js");
const street = await script("street-map.js");
const norway = await script("norway.js");
const { cellAt, dataZoom, Forest, intensity, MAX_Z, MIN_Z, Recent, ruleFor, TileStore } = await script("tiles.js");
const mapStyle = await script("map-style.js");
const places = await script("places.js");
const sheet = await script("sheet.js");
const { PMTiles } = await script("pmtiles.js");
const { openArchive } = await script("archive.js");
const { parseHeaders } = await import("./preview.mjs");

// ── The national data: the export on this machine, or else the live copy ────

const EXPORT = join(ROOT, "../outputs/norway");
const onDisk = (file) => existsSync(join(EXPORT, file));

/** Lets PMTiles read a file on disk the way it reads one on the web. */
function archive(file) {
  if (!onDisk(file)) return openArchive(`${manifest.base_url}/${file}`);
  const blob = Bun.file(join(EXPORT, file));
  return new PMTiles({ getKey: () => file, getBytes: async (at, length) => ({ data: await blob.slice(at, at + length).arrayBuffer() }) });
}
const archives = new Map();
async function readTile(file, z, x, y) {
  if (!archives.has(file)) archives.set(file, archive(file));
  const tile = await archives.get(file).getZxy(z, x, y);
  return tile ? (await rasters.decodePng(tile.data)).data : null;
}
const gridBytes = new Map();
async function gridFile(run) {
  if (!gridBytes.has(run)) {
    const { file } = norway.runOf(manifest, run);
    gridBytes.set(run, onDisk(file) ? await Bun.file(join(EXPORT, file)).arrayBuffer() : await (await fetch(norway.timingUrl(manifest, run))).arrayBuffer());
  }
  return gridBytes.get(run);
}
const gridOf = async (run) => norway.parseGrid(await gridFile(run), manifest, run);
const dayOf = (run, date) => norway.runOf(manifest, run).dates.indexOf(date);

const at = (name) => { const [lon, lat, zoom] = manifest.bookmarks[name]; return { lat, lon, zoom }; };
const speciesAt = (slug) => manifest.species.findIndex((x) => x.slug === slug);
/** The forest as the page has it, on a day in 2024. */
async function forestOn(slug, rule = "0,15,0,0,0,256,191,230,242,0,0", look = "zones", day = dayOf("2024", "2024-09-29")) {
  const forest = new Forest(new TileStore(readTile), manifest);
  forest.show({ species: speciesAt(slug), run: "2024", day, grid: await gridOf("2024"), rule: ruleFor(rule, null), look });
  return forest;
}
/** What a map of 1010 × 844 px over a place shows. */
function viewOf({ lat, lon, zoom }) {
  const [x, y] = norway.project(zoom, lat, lon), w = 505 / 512, h = 422 / 512;
  const [north, west] = norway.unproject(zoom, x - w, y - h), [south, east] = norway.unproject(zoom, x + w, y + h);
  return [west, south, east, north];
}

const SCRIPTS = ["archive.js", "map-bridge.js", "map-style.js", "norway.js", "rasters.js", "tiles.js", "heat-layer.js", "panel.js", "places.js", "png-worker.js", "sheet.js", "street-map.js"];
const LIBRARIES = ["pmtiles.js", "maplibre-gl.js", "maplibre-gl.css"];
const HASHED = /^assets\/[a-z-]+\.[0-9a-f]{12}\.(js|css|wasm)$/;
const filesIn = (dir) => readdirSync(join(DIST, dir), { recursive: true, withFileTypes: true }).filter((f) => f.isFile()).map((f) => join(f.parentPath, f.name));

test("the archives are read past the browser cache, which would queue the tiles", async () => {
  const real = globalThis.fetch, asked = [];
  globalThis.fetch = async (url, init) => { asked.push([String(url), init.cache]); throw new Error("offline"); };
  try {
    await openArchive("https://example.no/a.pmtiles").getHeader().catch(() => {});
  } finally {
    globalThis.fetch = real;
  }
  expect(asked).toEqual([["https://example.no/a.pmtiles", "no-store"]]);
});

describe("dist", () => {
  test("has every route and file", () => {
    for (const f of [
      "index.html", "metode/index.html", "personvern/index.html", "404.html", "sitemap.xml", "robots.txt",
      "_headers", "build-manifest.json", ...[...SCRIPTS, ...LIBRARIES].map((f) => published[f]), "favicon.svg", "apple-touch-icon.png", "og-image.png", ...["archivo-latin", "archivo-latin-ext", "chivo-mono-latin"].map((f) => `fonts/${f}-wght-normal.woff2`), runtime, wasmFile, asset("styles", "css"),
      "vendor/maplibre-LICENSE.txt", "vendor/pmtiles-LICENSE.txt", "vendor/openfreemap/liberty.json",
      ...["sprite", "sprite@2x"].flatMap((f) => [`vendor/openfreemap/${f}.json`, `vendor/openfreemap/${f}.png`]), "data/norway_manifest.json", "data/backtest_report_v3.json",
    ]) expect(existsSync(join(DIST, f)), f).toBe(true);
  });

  test("is small, because the maps stay in the national archives", () => {
    expect(readdirSync(join(DIST, "data")).sort()).toEqual(["backtest_report_v3.json", "norway_manifest.json"]);
    const size = filesIn(".").reduce((sum, f) => sum + statSync(f).size, 0);
    console.log(`dist: ${(size / 1e6).toFixed(2)} MB`);
    expect(size).toBeLessThan(4e6);
  });

  test("no script comes from, or imports from, another server", () => {
    for (const f of filesIn(".").filter((f) => /\.(js|html)$/.test(f))) {
      expect(readFileSync(f, "utf8"), f).not.toMatch(/(?:<script[^>]*src=|\bimport\s*\(?|\bfrom\s*|importScripts\()\s*["'`]https?:/);
    }
  });

  test("every script and style has a hash of its content in its name", () => {
    expect(readdirSync(DIST).filter((f) => f.endsWith(".js"))).toEqual([]);
    const code = filesIn(".").map((f) => f.slice(DIST.length + 1)).filter((f) => /\.(js|css|wasm)$/.test(f));
    // The scripts, the libraries, the page's own styles, and blood-dom with its module.
    expect(code.length).toBe(SCRIPTS.length + LIBRARIES.length + 3);
    for (const f of code) expect(f).toMatch(HASHED);
  });

  test("the page and the scripts only load each other by hashed names", () => {
    const loads = new Map(), parser = new Bun.Transpiler({ loader: "js" });
    for (const f of SCRIPTS) {
      const text = read(published[f]), found = [];
      // Imports of both kinds, and the addresses of workers and of what loadScript() adds to the page.
      const imports = parser.scanImports(text).map((i) => i.path), addresses = [...text.matchAll(/new URL\("([^"]+)"/g)].map(([, name]) => name);
      for (const name of [...imports, ...addresses]) {
        const target = join("assets", name);
        expect(name, f).toStartWith("./");
        expect(target, f).toMatch(HASHED);
        expect(existsSync(join(DIST, target)), `${f} -> ${name}`).toBe(true);
        found.push(Object.keys(published).find((k) => published[k] === target));
      }
      // No other way to name a script: nothing with a plain name, and only the calls read above.
      expect(text.match(/["'`][^"'`\s]*\.m?js["'`]/g)?.filter((s) => !/\.[0-9a-f]{12}\.js.$/.test(s)) ?? [], f).toEqual([]);
      for (const [call] of text.matchAll(/new Worker\(.{0,30}/g)) expect(call, f).toMatch(/^new Worker\(new URL\("\.\//);
      for (const [call] of text.matchAll(/(?<!function )loadScript\(.{0,30}/g)) expect(call, f).toMatch(/^loadScript\(new URL\("\.\//);
      loads.set(f, found.sort());
    }
    expect(loads.get("map-bridge.js")).toEqual(["archive.js", "heat-layer.js", "map-style.js", "maplibre-gl.js", "norway.js", "places.js", "png-worker.js", "sheet.js", "street-map.js", "tiles.js"]);
    expect(loads.get("png-worker.js")).toEqual(["archive.js", "rasters.js"]);
    expect(loads.get("archive.js")).toEqual(["pmtiles.js"]);

    const linked = (pattern) => [...home.matchAll(pattern)].map(([, url]) => url.slice(1));
    expect(linked(/<script[^>]*\bsrc="([^"]+)"/g).sort()).toEqual([runtime, published["map-bridge.js"], published["panel.js"]].sort());
    expect(linked(/<link[^>]*rel="stylesheet"[^>]*href="([^"]+)"/g).sort()).toEqual([asset("styles", "css"), published["maplibre-gl.css"]].sort());
  });

  test("the scripts find the rest of the site from the folder they are in", () => {
    const text = read(published["map-bridge.js"]);
    const base = text.match(/const siteUrl = \(path\) => new URL\(`([^$]*)\$\{path\}`, import\.meta\.url\)/)[1];
    const paths = [...text.matchAll(/siteUrl\(["`]([^"`]+)["`]\)/g)].map(([, path]) => path);
    expect(paths.sort()).toEqual(["data/norway_manifest.json", "vendor/openfreemap/${file}.json", "vendor/openfreemap/sprite"]);
    for (const path of paths) {
      const { pathname } = new URL(base + path.replace("${file}", "liberty"), `https://soppsted.com/${published["map-bridge.js"]}`);
      expect(existsSync(join(DIST, path.endsWith("sprite") ? `${pathname}.json` : pathname)), pathname).toBe(true);
    }
  });

  test("browsers keep what has a hash in its name, and ask for the pages every time", () => {
    const rules = parseHeaders(read("_headers"));
    // Cloudflare joins the values when two rules set the same header, so there can only be one.
    const cached = (path) => rules.filter((r) => r.match.test(path)).flatMap((r) => r.headers).filter(([k]) => k === "Cache-Control").map(([, v]) => v);
    for (const f of ["", "index.html", "metode/", "personvern/"]) expect(cached(`/${f}`), f).toEqual([]); // Cloudflare's own is max-age=0
    for (const f of [...[...SCRIPTS, ...LIBRARIES].map((f) => published[f]), asset("styles", "css"), runtime, wasmFile, "fonts/archivo-latin-wght-normal.woff2"]) expect(cached(`/${f}`), f).toEqual(["public, max-age=31536000, immutable"]);
  });

  test("every script can be read, also those that need a browser to run", () => {
    const parser = new Bun.Transpiler({ loader: "js" });
    for (const f of SCRIPTS) expect(() => parser.transformSync(read(published[f])), f).not.toThrow();
  });

  test("reading pages ship no script and no wasm", () => {
    for (const page of ["metode/index.html", "personvern/index.html", "404.html"]) {
      expect(read(page)).not.toMatch(/<script|\.wasm|map-bridge/);
    }
  });

  test("the policy allows every host the page uses, and no others", () => {
    const csp = read("_headers").match(/Content-Security-Policy: (.*)/)[1];
    const directive = (name) => csp.split("; ").find((d) => d.startsWith(`${name} `)).split(" ").slice(1);
    const sources = [...Object.values(mapStyle.mapStyle().sources), mapStyle.norwayPhotos("key"), street.STREET_SOURCE];
    const hosts = new Set([...sources.flatMap((s) => s.tiles ?? [s.url]).map((t) => new URL(t.replace(/[{}]/g, "")).origin), ...mapStyle.REDIRECT_HOSTS, manifest.base_url]);
    expect(hosts.size).toBe(8);
    const listed = (name) => new Set(directive(name).filter((x) => x.startsWith("https:")));
    expect(listed("img-src")).toEqual(hosts);
    expect(listed("connect-src")).toEqual(new Set([...hosts, new URL(places.searchUrl("x")).origin]));
    expect(directive("worker-src")).toEqual(["'self'", "blob:"]);
    expect(directive("script-src")).toEqual(["'self'", "'wasm-unsafe-eval'"]);
    // Everyone in the policy is named where the visitor can read about it.
    const page = read("personvern/index.html");
    expect(page).toContain("kun på åpne kart- og satellittdata");
    for (const name of ["data.soppsted.com", "Cloudflare", "ws.geonorge.no", "Kartverket", "OpenFreeMap", "Esri", "Amazon Web Services", "Norge i bilder"]) expect(page).toContain(name);
  });

  test("a shared link shows the name, the text and the picture", () => {
    const png = readFileSync(join(DIST, "og-image.png"));
    expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([1200, 630]);
    for (const [page, path] of [["index.html", "/"], ["metode/index.html", "/metode/"], ["personvern/index.html", "/personvern/"]]) {
      const meta = Object.fromEntries([...read(page).matchAll(/<meta (?:property|name)="([^"]+)" content="([^"]*)"/g)].map(([, k, v]) => [k, v]));
      expect(meta["og:title"], page).toContain("Soppsted");
      expect(meta["og:description"].length).toBeGreaterThan(60);
      expect([meta["og:url"], meta["og:image"], meta["og:type"], meta["og:locale"], meta["twitter:card"]])
        .toEqual([`https://soppsted.com${path}`, "https://soppsted.com/og-image.png", "website", "nb_NO", "summary_large_image"]);
    }
  });

  test("nothing carries the old name or host, and no colour in the page is green", () => {
    for (const f of filesIn(".").filter((f) => /\.(js|html|css|svg|xml|txt)$/.test(f) && !/\/(vendor\/|assets\/(maplibre|pmtiles))/.test(f))) {
      const text = readFileSync(f, "utf8");
      expect(text, f).not.toMatch(/soppcast/i);
      if (!/\.(css|html|svg)$/.test(f)) continue;
      for (const [hex] of text.matchAll(/#[0-9a-f]{6}\b/gi)) {
        const [red, green, blue] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
        expect(green > red + 6 && green > blue + 6, `${f}: ${hex}`).toBe(false);
      }
    }
  });

  test("every local link and asset resolves", () => {
    for (const page of ["index.html", "metode/index.html", "personvern/index.html", "404.html"]) {
      for (const [, url] of read(page).matchAll(/(?:href|src|data-bw-src)="(\/[^"#?]*)(?:\?[^"#]*)?"/g)) {
        expect(existsSync(join(DIST, url.endsWith("/") ? `${url}index.html` : url)), `${page} -> ${url}`).toBe(true);
      }
    }
  });
});

// ── A DOM just large enough for blood-dom ───────────────────────────────────

class Node {
  constructor(tag, text = "") {
    Object.assign(this, { tag, nodeType: tag === "#text" ? 3 : 1, text, attrs: new Map(), children: [], parentNode: null, handlers: new Map(), value: "" });
  }
  get textContent() { return this.nodeType === 3 ? this.text : this.children.map((c) => c.textContent).join(""); }
  set textContent(v) {
    if (this.nodeType === 3) this.text = v;
    else this.children = v ? [new Node("#text", v)] : [];
  }
  setAttribute(k, v) { this.attrs.set(k, String(v)); }
  getAttribute(k) { return this.attrs.get(k) ?? null; }
  removeAttribute(k) { this.attrs.delete(k); }
  appendChild(c) { this.insertBefore(c, null); }
  insertBefore(c, ref) {
    c.parentNode?.removeChild(c);
    c.parentNode = this;
    this.children.splice(ref ? this.children.indexOf(ref) : this.children.length, 0, c);
  }
  removeChild(c) { this.children = this.children.filter((x) => x !== c); c.parentNode = null; }
  addEventListener(name, fn) { this.handlers.set(name, fn); }
  all(pick) { return this.children.flatMap((c) => [...(c.nodeType === 1 && pick(c) ? [c] : []), ...c.all(pick)]); }
  find(pick) {
    const hit = this.all(pick)[0];
    if (!hit) throw new Error(`nothing matches ${pick}`);
    return hit;
  }
}

function fakeBrowser(diary = "") {
  const stored = new Map(diary ? [["soppsted.dagbok", diary]] : []);
  const doc = {
    documentElement: new Node("html"),
    createElement: (t) => new Node(t),
    createElementNS: (_, t) => new Node(t),
    createTextNode: (t) => new Node("#text", t),
    defaultView: {
      setTimeout, clearTimeout,
      fetch() { throw new Error("the island must leave fetching to the map script"); },
      localStorage: { getItem: (k) => stored.get(k) ?? null, setItem: (k, v) => stored.set(k, v) },
    },
  };
  return { doc, stored };
}

const button = (label) => (n) => n.tag === "button" && n.textContent === label;

describe("wasm island", () => {
  const wasm = readFileSync(join(DIST, wasmFile));
  const seed = home.match(/data-bw-state="([^"]*)"/)[1].replaceAll("&quot;", '"').replaceAll("&amp;", "&");
  // A forest point with one habitat value per species.
  const forest = (count) => ["59.980000,10.750000,1,2,130,4,310,120,0.981,14", ...Array.from({ length: count }, (_, i) => 30 + i)].join(",");

  /** The island in a page, with what the map script does for it: the manifest, and weather cells. */
  async function mount(diary, served = manifest, grid = gridOf) {
    const { doc, stored } = fakeBrowser(diary);
    const root = new Node("div");
    const app = await mountWasm(wasm, root, { state: seed, doc });
    const html = doc.documentElement;
    const fire = (name, node, value) => {
      if (value !== undefined) node.value = value;
      root.handlers.get(name)({ target: node, preventDefault() {} });
    };
    const input = (id) => root.find((n) => n.getAttribute("id") === id);
    /** Gives the island the weather cells it asked for, and returns what that was. */
    const serve = async () => {
      const asked = html.getAttribute("data-sopp-cells");
      html.removeAttribute("data-sopp-cells");
      for (const one of asked?.split(";") ?? []) {
        const [run, cells] = one.split("|"), { slice } = await grid(run);
        fire("change", input("sopp-series"), `${run}|${cells.split(",").map((c) => slice(Number(c))).join(";")}`);
      }
      return asked;
    };
    const tell = (id, value) => { fire("change", input(id), value); return serve(); };
    await Bun.sleep(20); // the diary
    const press = (label) => { fire("click", root.find(button(label))); return serve(); };
    const pressArt = (slug) => { fire("click", root.find((n) => n.getAttribute("data-art") === slug)); return serve(); };
    await tell("sopp-country", JSON.stringify(served));
    return { app, root, fire, tell, press, pressArt, input, stored, html, view: () => html.getAttribute("data-sopp-view").split("|") };
  }

  test("instantiates with an empty import object", async () => {
    const { module, instance } = await WebAssembly.instantiate(wasm, {});
    expect(WebAssembly.Module.imports(module)).toEqual([]);
    expect(typeof instance.exports.bw_event).toBe("function");
  });

  test("opens on 19 September 2026 and shows the weather where the map is, from Kristiansand to Tromsø", async () => {
    const { root, fire, tell, press, pressArt, view, input } = await mount();
    const day = dayOf("2026", "2026-09-19");
    expect(view()).toEqual([manifest.species[0].slug, "2026", String(day)]);
    expect(root.textContent).toContain("Vær nær Oslomarka");
    await pressArt("rimsopp");
    const grid = await gridOf("2026"), shown = {};
    for (const [name, cell] of [["Kristiansand", 78], ["Tromsø", 535]]) {
      const { lat, lon, zoom } = at(name);
      expect(await tell("sopp-place", `${lat},${lon},${zoom},`)).toBe(`2026|${cell}`);
      expect(root.textContent).toContain(`Vær nær ${name}`);
      const want = grid.multiplier(cell, speciesAt("rimsopp"), 1, day).toFixed(2).replace(".", ",");
      expect(root.find((n) => n.getAttribute("class") === "line").textContent).toStartWith(`${want}×`);
      shown[name] = root.find((n) => n.getAttribute("class") === "curve__line").getAttribute("d");
    }
    expect(shown.Kristiansand).not.toBe(shown.Tromsø);
    // Only the year that is shown is asked for.
    expect(await press("Høst 2025")).toBe("2025|535");
    fire("input", root.find((n) => n.getAttribute("class") === "curve__range"), "20");
    expect(view()).toEqual(["rimsopp", "2025", "20"]);
    expect(await tell("dato", "2022-06-01")).toBe("2022|535");
    expect(view()).toEqual(["rimsopp", "2022", "0"]);
    expect(await press("Nå +9 d")).toBe("live_9d|535");
    // In February the closest day with a map is shown, and the page says so.
    await tell("dato", "2024-02-10");
    expect(root.textContent).toContain("Vi har ikke kart for 10. feb. 2024");
    expect(input("dato").value).toMatch(/^202[34]-/);
  });

  test("a trip from the map goes into the diary with what the model said, and is there after a reload", async () => {
    const { root, fire, tell, press, stored, html } = await mount();
    const point = forest(manifest.species.length).replace("59.980000,10.750000", "69.650000,18.950000");
    expect(await tell("sopp-pick", point)).toBe("2026|535");
    expect(html.getAttribute("data-sopp-pick")).toBe("69.650000,18.950000");
    expect(root.textContent).toContain("Avstand til sti");
    await press("Logg funn her");
    expect(html.getAttribute("data-sopp-form")).toBe("open");
    const date = "2025-09-20";
    expect(await tell("trip-date", date)).toBe("2025|535");
    const index = (await gridOf("2025")).multiplier(535, 0, 2, dayOf("2025", date)).toFixed(2).replace(".", ",");
    expect(root.textContent).toContain(`Soppsted vurderte stedet til under middels og ${index}× en vanlig sesongdag.`);
    await press("Bomtur");
    fire("input", root.find((n) => n.getAttribute("id") === "trip-name"), "Prestvannet");
    fire("submit", root.find((n) => n.tag === "form" && n.textContent.includes("Lagre bomtur")));
    expect(html.getAttribute("data-sopp-form")).toBeNull();
    expect(html.getAttribute("data-sopp-spots")).toBe("69.650000,18.950000,0,Prestvannet");
    const saved = stored.get("soppsted.dagbok");
    expect(saved).toStartWith("soppsted-dagbok 2");

    const again = await mount(saved);
    expect(again.root.textContent).toContain("Dagbok (1)");
    await again.press("Dagbok (1)");
    expect(again.root.textContent).toContain("Prestvannet");
  });

  const sheetOf = (root) => { const el = root.find((n) => n.getAttribute("class") === "sheet"); return [el.getAttribute("data-show"), el.getAttribute("data-sheet")]; };
  const by = (attr, value) => (n) => n.getAttribute(attr) === value;

  test("the open point goes away with ×, and when the sheet is let go of at the bottom", async () => {
    const { root, fire, tell, html } = await mount(), point = forest(manifest.species.length), clear = by("aria-label", "Fjern valgt sted");
    await tell("sopp-pick", point);
    expect(sheetOf(root)).toEqual(["spot", "peek"]);
    fire("click", root.find(clear));
    expect(html.getAttribute("data-sopp-pick")).toBeNull();
    expect(sheetOf(root)).toEqual(["season", "compact"]);
    expect(root.all(clear)).toEqual([]);
    // The weather follows the map again.
    const { lat, lon, zoom } = at("Tromsø");
    expect(await tell("sopp-place", `${lat},${lon},${zoom},`)).toBe("2026|535");

    await tell("sopp-pick", point);
    await tell("sopp-sheet", "full");
    expect(sheetOf(root)).toEqual(["spot", "full"]);
    await tell("sopp-sheet", "compact");
    expect(html.getAttribute("data-sopp-pick")).toBeNull();
    expect(sheetOf(root)).toEqual(["season", "compact"]);
  });

  test("the place can be taken out of the form, which stays open", async () => {
    const { root, tell, press, html, input } = await mount();
    await tell("sopp-pick", forest(manifest.species.length));
    await press("Logg funn her");
    expect(input("trip-place").textContent).toContain("59,98000° N");
    await press("Fjern");
    expect(html.getAttribute("data-sopp-pick")).toBeNull();
    expect(html.getAttribute("data-sopp-form")).toBe("open");
    expect(input("trip-place").textContent).toBe("Ikke valgt ennå");
    expect(root.all(button("Fjern"))).toEqual([]);
  });

  test("everything on a phone is one press away, with what there is of it", async () => {
    const { root, tell, press } = await mount(), dock = root.find(by("class", "dock"));
    expect(dock.children.map((b) => b.textContent)).toEqual(["Sesong", "Beste", "Filter", "Dagbok"]);
    await tell("sopp-hotspots", "59.98,10.75,34,97,120|59.97,10.7,12,95,0");
    await press("Filter");
    expect(sheetOf(root)).toEqual(["filters", "peek"]);
    expect(root.find(by("id", "filter-panel")).getAttribute("hidden")).toBeNull();
    await press("5 %");
    expect(dock.children.map((b) => b.textContent)).toEqual(["Sesong", "Beste (2)", "Filter · 1", "Dagbok"]);
    await press("Beste (2)");
    expect(sheetOf(root)).toEqual(["patches", "peek"]);
    await press("Dagbok");
    expect(sheetOf(root)).toEqual(["diary", "peek"]);
    await press("Sesong");
    expect(sheetOf(root)).toEqual(["season", "peek"]);
    await press("Sesong");
    expect(sheetOf(root)).toEqual(["season", "compact"]);
  });

  test("a crowded view leads to the local ranking and back, or to the top 2 %", async () => {
    const { root, tell, press, html } = await mount(), rule = () => html.getAttribute("data-sopp-filter").split(",").map(Number);
    const strip = () => root.all(by("class", "nudge")).map((n) => n.textContent);
    expect(strip()).toEqual([]);
    await tell("sopp-coverage", "412000,33,4");
    expect(strip()).toEqual([]);
    await tell("sopp-coverage", "412000,73,33");
    expect(strip()).toEqual(["Her er 73 % av skogen i topp 25 % for Norge.Rangér lokaltBare topp 2 %"]);
    // Right above «Beste flekker», where it shows on a phone too.
    const pane = root.find(by("class", "pane")).children.map((n) => n.getAttribute("class"));
    expect(pane.indexOf("nudge")).toBe(pane.indexOf("rows") - 1);
    await press("Rangér lokalt");
    expect(rule()[10]).toBe(1);
    expect(strip()).toEqual(["Viser beste skog i utsnittet (ikke hele Norge).Hele Norge"]);
    await press("Hele Norge");
    expect(rule()[10]).toBe(0);
    await press("Bare topp 2 %");
    expect([rule()[0], rule()[9], rule()[10]]).toEqual([250, 4, 0]);
    expect(strip()).toEqual([]);
    await tell("sopp-coverage", "412000,1,0");
    expect(strip()).toEqual(["Nesten ingen skog her når topp 25 % i Norge.Vis beste lokalt"]);
    await tell("sopp-coverage", "");
    expect(strip()).toEqual([]);
  });

  test("the best species for a point can be pressed, and the point stays", async () => {
    const { root, fire, tell, view, html } = await mount(), count = manifest.species.length;
    await tell("sopp-pick", forest(count));
    const best = root.all((n) => n.getAttribute("data-best"));
    expect(best.map((b) => b.getAttribute("data-best"))).toEqual([1, 2, 3].map((k) => manifest.species[count - k].slug));
    fire("click", best[1]);
    expect(view()[0]).toBe(manifest.species[count - 2].slug);
    expect(html.getAttribute("data-sopp-pick")).toBe("59.980000,10.750000");
    expect(sheetOf(root)).toEqual(["spot", "peek"]);
  });

  test("a manifest with 18 species works without rebuilding the island", async () => {
    const big = structuredClone(manifest), days = 3, cells = manifest.weather_cells.id.length;
    big.generated_at = "2030-01-01T00:00:00Z";
    while (big.species.length < 18) big.species.push({ ...big.species[1], slug: `art_${big.species.length}`, name: `Østersart ${big.species.length}` });
    for (const line of [...Object.values(big.timelines), ...Object.values(big.daily_seasons)]) line.dates = line.dates.slice(0, days);
    // The index of species n is n / 10 everywhere.
    const curves = cells * 18 * 4 * days, bytes = new Uint8Array(24 + curves + cells * days * 8), head = new DataView(bytes.buffer);
    [0x47544353, 1, cells, 18, 4, days].forEach((v, i) => head.setUint32(i * 4, v, true));
    for (let i = 0; i < curves; i++) bytes[24 + i] = (Math.floor(i / (4 * days)) % 18) * 4;
    const { root, tell, press, pressArt, view } = await mount("", big, async (run) => norway.parseGrid(bytes.buffer, big, run));
    await press("Høst 2025");
    expect(root.all((n) => n.getAttribute("data-art")).length).toBe(18);
    await pressArt("art_17");
    expect(view()[0]).toBe("art_17");
    expect(root.textContent).toContain("1,70×");
    await tell("sopp-pick", forest(18).replace(/47$/, "91"));
    expect(root.textContent).toContain("Topp 9 % i Norge");
    expect(root.textContent).toContain("Svært godt sted for østersart 17");
  });

  test("without a network the first place still has its numbers, and says what is missing elsewhere", async () => {
    const { root, fire, input } = await mount();
    fire("change", input("sopp-country"), "");
    expect(root.textContent).toContain("Vær nær Oslomarka");
    fire("click", root.find(button("Nå +9 d")));
    expect(root.textContent).toContain("Prøv igjen");
  });
});

describe("domain compiled to wasm32", () => {
  let probe;
  beforeAll(async () => {
    const { instance } = await WebAssembly.instantiate(readFileSync(join(ROOT, "target/probe.wasm")), {});
    probe = instance.exports;
  });

  /** Copies bytes to where the probe can read them. */
  const give = (bytes) => {
    const where = probe.blood_alloc(bytes.byteLength, 16) >>> 0;
    new Uint8Array(probe.memory.buffer, where, bytes.byteLength).set(new Uint8Array(bytes));
    return [where, bytes.byteLength];
  };

  test("the grids read the same, and hold the same Søndeled and Alta as the export", async () => {
    const bytes = await gridFile("2024"), grid = await gridOf("2024"), file = give(bytes);
    let different = 0;
    for (const cell of [0, 175, 273, 535, 571, 625]) for (let species = 0; species < grid.species; species += 3) for (const cls of [0, 3]) for (const day of [0, 110, grid.days - 1]) {
      if (probe.probe_grid(...file, cell, species, cls, day) !== grid.multiplier(cell, species, cls, day)) different++;
    }
    expect(different).toBe(0);
    expect(probe.probe_grid(...give(bytes.slice(0, -1)), 0, 0, 0, 0)).toBe(-1);
    expect(() => norway.parseGrid(bytes.slice(0, -1), manifest, "2024")).toThrow();
    expect(() => norway.parseGrid(bytes, manifest, "live_9d")).toThrow(); // the wrong run
  });

  test("the map gives each point the same weather as the domain", () => {
    const text = give(new TextEncoder().encode(manifestText)), cells = manifest.weather_cells;
    const points = [...Object.keys(manifest.bookmarks).map(at), { lat: cells.lat[40], lon: cells.lon[40] }, { lat: 71.1, lon: 25.8 }, { lat: 57.98, lon: 7.05 }, { lat: 69.7, lon: 30.9 }];
    for (const { lat, lon } of points) {
      expect(norway.nearestCell(cells, lat, lon)).toBe(probe.probe_cells(...text, lat, lon, 0));
      const shares = norway.blend(cells, lat, lon);
      shares.forEach(([cell, weight], k) => expect(cell * 2 + weight).toBeCloseTo(probe.probe_cells(...text, lat, lon, k + 1), 9));
      expect(probe.probe_cells(...text, lat, lon, shares.length + 1)).toBe(-1);
      expect(shares.reduce((sum, [, w]) => sum + w, 0)).toBeCloseTo(1, 12);
    }
    expect(norway.nearestCell(cells, 58.761, 9.075)).toBe(175);
    expect(norway.nearestCell(cells, 69.93, 23.25)).toBe(571);
  });

  test("the map filters exactly like the domain", () => {
    let different = 0, let_through = 0, n = 1;
    const next = (max) => ((n = (n * 48271) % 2147483647) % max);
    const through = [0, 0, 0, 0, 0]; // by tier
    // The island sends the national limits; those of the view are found on the map.
    const inView = [0, 1, 2, 3].map((i) => probe.probe_floor(i));
    expect(inView.slice(1)).toEqual([200, 221, 236]);
    for (let choice = 0; choice < 1500; choice++) {
      const rule = ruleFor(Array.from({ length: 13 }, (_, i) => probe.probe_view_rule(choice, i)).join(","), inView);
      for (let k = 0; k < 60; k++) {
        const c = { habitat: 100 + next(156), moisture: next(4), broadleaf: next(256), mapped: next(4) > 0, spruce: next(256), pine: next(256), deciduous: next(256), flag: [0, 128, 255, 255][next(4)], trail: next(3) ? next(80) : next(256) };
        if (!c.mapped) c.spruce = c.pine = c.deciduous = 0; // as in the archive
        const core = probe.probe_admits(choice, (c.habitat | c.moisture << 8 | c.broadleaf << 16 | c.flag << 24) >>> 0, c.trail, (c.pine | c.deciduous << 8 | c.spruce << 16 | (c.mapped ? 255 : 0) << 24) >>> 0) === 1;
        if (rasters.admits(rule, c) !== core) different++;
        if (core) { let_through++; through[choice % 5]++; }
      }
    }
    expect(different).toBe(0);
    expect(let_through).toBeGreaterThan(1000);
    through.forEach((n, tier) => expect(n, `tier ${tier}`).toBeGreaterThan(tier === 4 ? 50 : 100));
    for (let tier = 1; tier < 5; tier++) expect(through[tier]).toBeLessThan(through[tier - 1]);
  });

  test("the map draws with the domain's own colours", () => {
    let different = 0;
    for (const t of [-1, 0, 0.05, 0.3, 0.85, 1, 1.7, 2.5, 3, 4.2, 5.5]) {
      for (let h = 0; h < 256; h++) {
        const c = probe.probe_heat(h, t) >>> 0;
        if (String(rasters.heat(h, t)) !== String([c & 255, (c >> 8) & 255, (c >> 16) & 255, c >>> 24])) different++;
      }
    }
    expect(different).toBe(0);
  });
});

describe("the forest", () => {
  const facts = (forest, tile, i) => {
    const { meta, terrain, trees } = manifest.tiles.archives, { species } = forest.scene;
    const [site, land, worth, mix] = [meta, terrain, forest.habitatOf(species), trees].map((a) => forest.store.get(a, ...tile));
    return { pine: mix?.[i * 4], deciduous: mix?.[i * 4 + 1], spruce: mix?.[i * 4 + 2], mapped: mix?.[i * 4 + 3] > 0, habitat: worth[i * 4 + (species % 4)], moisture: site[i * 4], broadleaf: site[i * 4 + 1], flag: site[i * 4 + 3], trail: land[i * 4] };
  };
  const everything = ({ hab, meta, extra, terrain, trees }) => [...hab, meta, extra, terrain, trees];

  test("the archives cover the country at the zoom levels the map asks for", async () => {
    for (const file of everything(manifest.tiles.archives)) {
      const h = await archive(file).getHeader();
      expect([h.minZoom, h.maxZoom], file).toEqual([MIN_Z, MAX_Z]);
    }
    expect([2, 4.5, 5.4, 5.6, 10.4, 11, 13, 20].map(dataZoom)).toEqual([5, 5, 5, 6, 10, 11, 11, 11]);
    for (const name of ["Oslomarka", "Kristiansand", "Bergen", "Trondheim", "Tromsø", "Alta"]) {
      const { lat, lon } = at(name), [tile] = cellAt(MAX_Z, lat, lon);
      const site = await readTile(manifest.tiles.archives.meta, ...tile);
      expect(site.length, name).toBe(256 * 256 * 4);
      expect(site.some((v, i) => i % 4 === 3 && v > 0), name).toBe(true);
    }
  });

  test("all three styles show the same cells, with the weather of each cell", async () => {
    // Species 3 lives in the alpha channel. One tile far out, where the weather varies most, and one close in.
    for (const [z, name] of [[5, "Trondheim"], [11, "Tromsø"]]) {
      const [tile] = cellAt(z, at(name).lat, at(name).lon);
      for (const rule of ["0,15,0,0,0,256,191,230,242,0,0", "150,6,64,0,0,60,150,180,205,0,0", "0,15,0,115,0,256,191,230,242,0,0,0,0", "0,15,0,0,0,256,191,230,242,0,0,115,0", "0,15,0,0,0,256,191,230,242,0,0,0,115", "0,15,64,0,0,256,191,230,242,0,0,0,51"]) {
        const forest = await forestOn("blek_piggsopp", rule, "zones");
        await forest.load(everything(manifest.tiles.archives), [tile]);
        const [zones, smooth, cells] = ["zones", "smooth", "cells"].map((look) => forest.cells(...tile, look).values);
        const parsed = rasters.parseRule(rule), { grid, species, day } = forest.scene;
        let wrong = 0, painted = 0, off = 0;
        for (let i = 0; i < zones.length; i += 29) {
          const c = facts(forest, tile, i), cls = Math.min(3, c.moisture);
          const [lat, lon] = norway.unproject(z, tile[1] + ((i % 256) + 0.5) / 256, tile[2] + (Math.floor(i / 256) + 0.5) / 256);
          const timing = norway.blend(manifest.weather_cells, lat, lon).reduce((sum, [cell, w]) => sum + w * grid.multiplier(cell, species, cls, day), 0);
          const admitted = rasters.admits(parsed, c), s = rasters.score(c.habitat, timing), on = zones[i] !== 0;
          if ((cells[i] !== 0) !== on || (smooth[i] >>> 16 === 255) !== on || (on && !admitted)) wrong++;
          if (on && zones[i] !== (1 | (c.habitat >= parsed.floors[0]) << 8 | (c.habitat >= parsed.floors[1]) << 16 | (c.habitat >= parsed.floors[2]) << 24) >>> 0) wrong++;
          // The season is drawn out between the corners of a net, so it is a little off in between.
          const drawn = on ? (smooth[i] & 0xffff) / 255 : rasters.CUTOFF;
          if (on || (admitted && s > rasters.CUTOFF)) { painted++; if (Math.abs(drawn - Math.max(s, rasters.CUTOFF)) > 0.05) off++; }
        }
        expect(wrong, `${name} ${rule}`).toBe(0);
        expect(off, `${name} ${rule}`).toBeLessThanOrEqual(painted * 0.01);
        if (rule.endsWith("242,0,0")) expect(painted, name).toBeGreaterThan(20);
      }
    }
  });

  test("cells take the domain's colour", () => {
    const n = 256 * 256, habitat = new Uint8Array(n * 4), site = new Uint8Array(n * 4).fill(255), out = new Uint32Array(n);
    for (let i = 0; i < n; i++) habitat[i * 4] = i & 255;
    for (const timing of [0.3, 0.85, 1.7, 4.2]) {
      rasters.fuse({ habitat, channel: 0, site, trail: null }, { n: 1, ripe: new Float64Array(16).fill(rasters.ripeness(timing)) }, rasters.parseRule(""), "cells", out);
      for (let h = 0; h < 256; h++) {
        const got = [out[h] & 255, (out[h] >>> 8) & 255, (out[h] >>> 16) & 255, out[h] >>> 24];
        rasters.heat(h, timing).forEach((v, k) => expect(Math.abs(v - got[k])).toBeLessThanOrEqual(1));
      }
    }
  });

  test("tiles meet without a seam, in the weather and in the outlines", async () => {
    const forest = await forestOn("kantarell"), [[z, x, y]] = cellAt(10, 60.38, 5.4);
    const a = forest.season(z, x, y), b = forest.season(z, x + 1, y), side = a.n + 1;
    for (let j = 0; j < side; j++) for (let c = 0; c < 4; c++) expect(a.ripe[(j * side + a.n) * 4 + c]).toBeCloseTo(b.ripe[j * side * 4 + c], 12);

    const files = forest.drawnFrom();
    await forest.load(files, [[z, x, y]]);
    expect(forest.present(z, x, y)).toBe(1 << 4);
    await forest.load(files, [[z, x + 1, y]]);
    expect(forest.present(z, x, y)).toBe(1 << 4 | 1 << 5);
    // The last two cells of one tile and the first two of the next are the same cells in both.
    const [left, right] = [forest.picture(z, x, y).field, forest.picture(z, x + 1, y).field], { PAD, PADDED, SIZE } = rasters;
    let different = 0;
    for (let row = PAD + 4; row < PADDED - PAD - 4; row++) for (let k = -2; k < 2; k++) if (left[row * PADDED + PAD + SIZE + k] !== right[row * PADDED + PAD + k]) different++;
    expect(different).toBe(0);
  });

  test("a tile is padded with its neighbours, or with itself where there are none", () => {
    const { PAD, PADDED, SIZE } = rasters, tile = (v) => new Uint32Array(SIZE * SIZE).fill(v), out = new Uint32Array(PADDED * PADDED);
    const px = (x, y) => out[y * PADDED + x], last = PADDED - 1;
    rasters.pad([1, 2, 3, 4, 5, 6, 7, 8, 9].map(tile), out);
    expect([px(0, 0), px(PAD, 0), px(last, 0), px(0, PAD), px(PAD, PAD), px(last, PAD), px(0, last), px(PAD, last), px(last, last)]).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    rasters.pad([null, null, null, null, tile(5), tile(6), null, null, null], out);
    expect([px(0, 0), px(PAD, 0), px(last, PAD), px(0, last)]).toEqual([5, 5, 6, 5]);
  });

  test("a day on the slider has room to spare in the frame budget", async () => {
    const forest = await forestOn("kantarell"), [[z, x, y]] = cellAt(10, 60.38, 5.4);
    const tiles = [-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx) => [z, x + dx, y + dy]));
    await forest.load(forest.drawnFrom(), tiles);
    const times = Array.from({ length: 7 }, (_, day) => {
      forest.show({ ...forest.scene, day });
      const began = performance.now();
      for (const t of tiles) if (forest.present(...t)) forest.picture(...t);
      return performance.now() - began;
    });
    // The quickest run: the others also measure whatever else the machine is doing.
    const best = Math.min(...times);
    console.log(`nine tiles for a new day: ${best.toFixed(0)} ms`);
    expect(best).toBeLessThan(80);
  });

  test("a click in Bergen and Tromsø is answered with every fact, and first with the chosen species", async () => {
    for (const name of ["Bergen", "Tromsø"]) {
      const forest = await forestOn("rodskrubb"), species = speciesAt("rodskrubb"), count = manifest.species.length;
      const [tile] = cellAt(MAX_Z, at(name).lat, at(name).lon);
      await forest.load([manifest.tiles.archives.meta], [tile]);
      const site = forest.store.get(manifest.tiles.archives.meta, ...tile);
      const i = Array.from({ length: 65536 }, (_, k) => (k + 32768) % 65536).find((k) => site[k * 4 + 3] === 255);
      const [lat, lon] = norway.unproject(MAX_Z, tile[1] + ((i % 256) + 0.5) / 256, tile[2] + (Math.floor(i / 256) + 0.5) / 256);
      const { promise, resolve } = Promise.withResolvers();
      const first = (await forest.describe(species, lat, lon, undefined, resolve)).split(",").map(Number);
      expect(first.length).toBe(14 + count);
      expect([first[10 + species] >= 0, first[10 + ((species + 4) % count)]]).toEqual([true, -1]);
      const [, , flag, cls, depth, lime, height, trail, sun, old, ...rest] = (await promise).split(",").map(Number), habitat = rest.slice(0, count);
      expect(flag).toBe(1);
      for (const [v, max] of [[cls, 3], [depth, 510], [lime, 5], [height, 1020], [trail, 2550], [sun, 2], [old, 100]]) expect(v >= 0 && v <= max).toBe(true);
      const layer = await readTile(forest.habitatOf(species), ...tile);
      expect(habitat[species]).toBe(Math.round((layer[i * 4 + (species % 4)] / 255) * 100));
      expect(habitat.every((h) => h >= 0 && h <= 100)).toBe(true);
    }
    // Open sea, and outside the country.
    const forest = await forestOn("kantarell");
    expect(await forest.describe(0, 58, 4.6, undefined, () => {})).toBe("58.000000,4.600000,0");
    expect(await forest.describe(0, 50, 10, undefined, () => {})).toBe("50.000000,10.000000,0");
  });

  /** Every forest cell of a tile, with everything a filter looks at. */
  async function forestCells(name, z = 10) {
    const forest = await forestOn("kantarell"), [tile] = cellAt(z, at(name).lat, at(name).lon);
    await forest.load(everything(manifest.tiles.archives), [tile]);
    const cells = Array.from({ length: 65536 }, (_, i) => ({ i, ...facts(forest, tile, i) })).filter((c) => c.flag > 0);
    return { forest, tile, cells };
  }

  /** `data-sopp-filter` for each choice under Skogtype, as in core/filter_tests.blood. */
  const KINDS = {
    Gran: "0,15,0,115,0,256,191,230,242,0,0,0,0", Furu: "0,15,0,0,0,256,191,230,242,0,0,115,0",
    Lauv: "0,15,0,0,0,256,191,230,242,0,0,0,115", Edellauv: "0,15,64,0,0,256,191,230,242,0,0,0,51",
  };

  test("the trees are fetched when someone picks a kind of forest, and never before", async () => {
    const { trees } = manifest.tiles.archives;
    expect(trees).toBe("site_trees_sr16.pmtiles");
    for (const [rule, wanted] of [["", false], ["230,2,0,0,1,30,191,230,242,2,0,0,0", false], ...Object.values(KINDS).map((rule) => [rule, true])]) {
      const asked = new Set(), store = new TileStore((file, ...where) => { asked.add(file); return readTile(file, ...where); });
      const forest = new Forest(store, manifest), { lat, lon, zoom } = at("Kristiansand"), window = forest.window(zoom, viewOf({ lat, lon, zoom }));
      forest.show({ species: 0, run: "2024", day: dayOf("2024", "2024-09-29"), grid: await gridOf("2024"), rule: ruleFor(rule, null), look: "zones" });
      // What the page does with a view: draws it, ranks it and lists the best patches.
      await forest.load([...forest.drawnFrom(), manifest.tiles.archives.terrain], forest.tilesIn(window));
      if (!rule.startsWith("230")) expect(forest.patches(window)).not.toBe("");
      expect(asked.has(trees), rule).toBe(wanted);
    }
  });

  test("the shares of a forest cell add up to all of it, or SR16 is blank there", async () => {
    let blank = 0, mapped = 0;
    for (const name of ["Oslomarka", "Kristiansand", "Bergen", "Tromsø"]) for (const z of [5, 8, MAX_Z]) {
      const wrong = (await forestCells(name, z)).cells.filter((c) => { c.mapped ? mapped++ : blank++; return c.pine + c.deciduous + c.spruce !== (c.mapped ? 255 : 0); });
      expect(wrong.length, `${name} ${z}`).toBe(0);
    }
    expect(blank).toBeGreaterThan(0);
    expect(blank / (blank + mapped)).toBeLessThan(0.02);
  });

  test("each kind leaves the forest that has enough of it, and only that", async () => {
    const enough = {
      Gran: (c) => c.spruce >= 115, Furu: (c) => c.pine >= 115, Lauv: (c) => c.deciduous >= 115,
      Edellauv: (c) => c.broadleaf >= 64 && (!c.mapped || c.deciduous >= 51),
    };
    for (const [name, kind] of [["Oslomarka", "Gran"], ["Oslomarka", "Furu"], ["Bergen", "Lauv"], ["Kristiansand", "Edellauv"]]) {
      const { forest, tile, cells } = await forestCells(name);
      const all = forest.cells(...tile, "cells").values.slice();
      forest.show({ ...forest.scene, rule: ruleFor(KINDS[kind], null) });
      const some = forest.cells(...tile, "cells").values;
      let wrong = 0, kept = 0, gone = 0;
      for (const c of cells) {
        if (some[c.i] !== (enough[kind](c) ? all[c.i] : 0)) wrong++;
        if (all[c.i] !== 0) some[c.i] !== 0 ? kept++ : gone++;
      }
      expect(wrong, `${name} ${kind}`).toBe(0);
      expect(kept, `${name} ${kind}`).toBeGreaterThan(100);
      expect(gone, `${name} ${kind}`).toBeGreaterThan(100);
    }
  });

  test("the trees grow where they do in Norway", async () => {
    const share = async (name) => {
      const { cells } = await forestCells(name), known = cells.filter((c) => c.mapped);
      return Object.fromEntries(["spruce", "pine", "deciduous"].map((k) => [k, known.reduce((sum, c) => sum + c[k], 0) / known.length / 2.55]));
    };
    const [marka, tromso] = [await share("Oslomarka"), await share("Tromsø")];
    expect(marka.spruce).toBeGreaterThan(50);
    expect(tromso.deciduous).toBeGreaterThan(85);
    expect(tromso.spruce).toBeLessThan(5);
  });

  test("a manifest without the archive shows no pine rather than any forest, and still answers a click", async () => {
    const older = structuredClone(manifest);
    delete older.tiles.archives.trees;
    const forest = new Forest(new TileStore(readTile), older), { lat, lon } = at("Kristiansand"), [tile] = cellAt(10, lat, lon);
    const shown = async (rule) => {
      forest.show({ species: 0, run: "2024", day: dayOf("2024", "2024-09-29"), grid: await gridOf("2024"), rule: ruleFor(rule, null), look: "zones" });
      await forest.load(forest.drawnFrom(), [tile]);
      expect(forest.present(...tile)).toBeGreaterThan(0);
      return forest.cells(...tile).values.some((v) => v !== 0);
    };
    expect([await shown(KINDS.Gran), await shown(KINDS.Furu), await shown(KINDS.Lauv)]).toEqual([false, false, false]);
    expect(await shown(KINDS.Edellauv)).toBe(true); // the classifier's own is in site_meta
    const { cells: [{ i }], tile: close } = await forestCells("Oslomarka", MAX_Z);
    const where = norway.unproject(MAX_Z, close[1] + ((i % 256) + 0.5) / 256, close[2] + (Math.floor(i / 256) + 0.5) / 256);
    expect((await forest.describe(0, ...where, undefined, () => {})).split(",").slice(-4)).toEqual(["-1", "-1", "-1", "-1"]);
  });

  test("a report has the whole mix of trees, also when only that archive fails", async () => {
    const { trees } = manifest.tiles.archives;
    const middleOf = (tile, i) => norway.unproject(MAX_Z, tile[1] + ((i % 256) + 0.5) / 256, tile[2] + (Math.floor(i / 256) + 0.5) / 256);
    for (const name of ["Oslomarka", "Kristiansand", "Tromsø"]) {
      const { forest, tile, cells } = await forestCells(name, MAX_Z), blank = cells.find((c) => !c.mapped);
      for (const c of [...[0.1, 0.5, 0.9].map((share) => cells[Math.floor(cells.length * share)]), ...(blank ? [blank] : [])]) {
        const answer = (await forest.describe(0, ...middleOf(tile, c.i), undefined, () => {})).split(",").map(Number).slice(-4);
        expect(answer).toEqual([...[c.pine, c.deciduous, c.spruce].map(rasters.percent), c.mapped ? 1 : 0]);
        if (c.mapped) expect(Math.abs(answer[0] + answer[1] + answer[2] - 100)).toBeLessThanOrEqual(1);
      }
      const offline = new Forest(new TileStore((file, ...where) => (file === trees ? Promise.reject(new Error("offline")) : readTile(file, ...where))), manifest);
      const answer = (await offline.describe(0, ...middleOf(tile, cells[0].i), undefined, () => {})).split(",");
      expect([answer.length, ...answer.slice(-4)]).toEqual([14 + manifest.species.length, "-1", "-1", "-1", "-1"]);
    }
  });

  test("the best patches are shown forest in view, apart from each other, at any zoom from 8", async () => {
    for (const [name, zoom] of [["Bergen", 10.2], ["Trondheim", 12.5], ["Lillehammer", 8]]) {
      const rule = "191,15,0,0,1,60,191,230,242,1,0"; // top 25 %, not clear-cut, within 600 m
      const forest = await forestOn("kantarell", rule), view = { ...at(name), zoom }, bounds = viewOf(view), window = forest.window(zoom, bounds);
      await forest.load([...forest.drawnFrom(), manifest.tiles.archives.terrain], forest.tilesIn(window));
      const list = forest.patches(window).split("|").map((l) => l.split(",").map(Number));
      expect(list.length, name).toBeGreaterThan(3);
      expect(list.length).toBeLessThanOrEqual(8);
      const apart = Math.max(399, 5 * norway.metresPerPixel(dataZoom(zoom), view.lat) - 1);
      for (const [lat, lon, daa, habitat, trail] of list) {
        expect(lon > bounds[0] && lat > bounds[1] && lon < bounds[2] && lat < bounds[3], `${name} ${lat} ${lon}`).toBe(true);
        const c = facts(forest, ...cellAt(dataZoom(zoom), lat, lon));
        expect(rasters.admits(rasters.parseRule(rule), c)).toBe(true);
        expect([habitat, trail]).toEqual([Math.round((c.habitat / 255) * 100), c.trail * 10]);
        expect(daa).toBeGreaterThan(0);
        for (const other of list) if (other[0] !== lat || other[1] !== lon) expect(norway.kmBetween([lat, lon], other) * 1000).toBeGreaterThan(apart);
        // Seen from afar a patch is one big cell; the visitor is sent to shown forest inside it.
        const [toLat, toLon] = await forest.refine(lat, lon, zoom), close = cellAt(MAX_Z, toLat, toLon);
        expect(norway.kmBetween([lat, lon], [toLat, toLon]) * 1000).toBeLessThan(norway.metresPerPixel(dataZoom(zoom), lat) * 1.5);
        await forest.load(everything(manifest.tiles.archives), [close[0]]);
        expect(facts(forest, ...close).flag).toBeGreaterThan(0);
      }
      forest.show({ ...forest.scene, day: dayOf("2024", "2024-10-15"), rule: ruleFor("255,15,255,255,0,256,255,255,255,3,0", null) });
      expect(forest.patches(window)).toBe("");
    }
  });

  test("a patch is measured in daa", () => {
    // A 4 by 3 patch of good forest on an otherwise poor map: 12 cells of 40 × 40 m.
    const n = 3600, habitat = new Uint8Array(n), cells = new Uint32Array(n), near = new Uint32Array(n);
    for (let y = 20; y < 23; y++) for (let x = 30; x < 34; x++) { habitat[y * 60 + x] = 250; cells[y * 60 + x] = 240 | 255 << 16; }
    rasters.blur(cells, 60, 60, near);
    const [{ i, daa }, ...rest] = rasters.hotspots({ width: 60, height: 60, cell: 40 }, habitat, cells, near);
    expect(rest).toEqual([]);
    expect(daa).toBeCloseTo(19.2, 9);
    expect(habitat[i]).toBe(250);
  });

  test("ranking within the view lets through the share it promises", async () => {
    const counts = new Array(256).fill(0).map((_, h) => (h >= 100 && h < 200 ? 10 : 0));
    expect(rasters.floorsOf(counts)).toEqual([175, 190, 195, 198]);
    // Alta is poor for kantarell: hardly anything is in the national top 10 %, but a tenth of the view always is.
    const forest = await forestOn("kantarell"), { lat, lon, zoom } = at("Alta"), window = forest.window(zoom, viewOf({ lat, lon, zoom }));
    await forest.load(forest.drawnFrom(), forest.tilesIn(window));
    const [t25, t10, t5, t2] = forest.floors(window);
    expect(t25 <= t10 && t10 <= t5 && t5 <= t2 && t10 < 230).toBe(true);
    let inView = 0, best = 0;
    forest.eachRow(window, (tile, first, length) => {
      const site = forest.store.get(manifest.tiles.archives.meta, ...tile), worth = forest.store.get(forest.habitatOf(0), ...tile);
      for (let i = first; site && i < first + length; i++) if (site[i * 4 + 3]) { inView++; if (worth[i * 4] >= t10) best++; }
    });
    expect(best / inView).toBeLessThanOrEqual(0.1);
    expect(best / inView).toBeGreaterThan(0.07);
    expect(ruleFor("230,15,0,0,0,256,191,230,242,2,1", [1, 2, 3, 4]).minHabitat).toBe(2);
    // The top 2 % has a limit, and the same three outlines as the others.
    expect(ruleFor("250,15,0,0,0,256,191,230,242,4,1,0,0", [1, 2, 3, 4])).toMatchObject({ minHabitat: 4, floors: [1, 2, 3] });
    expect(ruleFor("250,15,0,0,0,256,191,230,242,4,0,0,0", [1, 2, 3, 4])).toMatchObject({ minHabitat: 250, floors: [191, 230, 242] });
    expect(ruleFor("230,15,0,0,0,256,191,230,242,2,1", null).minHabitat).toBe(230);
    expect(ruleFor("230,15,0,0,0,256,191,230,242,2,0", [1, 2, 3, 4]).floors).toEqual([191, 230, 242]);
  });

  /** What the page tells the island about a view, as numbers. */
  async function coverageOf(slug, name, rule) {
    const forest = await forestOn(slug, rule), { lat, lon, zoom } = at(name), window = forest.window(zoom, viewOf({ lat, lon, zoom }));
    await forest.load(forest.drawnFrom(), forest.tilesIn(window));
    return { forest, window, text: forest.coverage(window) };
  }

  test("a view is measured against all of Norway, whatever the map is set to", async () => {
    const seen = {};
    for (const [slug, name] of [["kantarell", "Oslomarka"], ["svart_trompetsopp", "Kristiansand"], ["kantarell", "Alta"]]) {
      const { forest, window, text } = await coverageOf(slug, name), [cells, top25, top5] = text.split(",").map(Number), channel = speciesAt(slug) % 4;
      let count = 0, good = 0, best = 0;
      forest.eachRow(window, (tile, first, length) => {
        const site = forest.store.get(manifest.tiles.archives.meta, ...tile), worth = forest.store.get(forest.habitatOf(speciesAt(slug)), ...tile);
        for (let i = first; site && worth && i < first + length; i++) if (site[i * 4 + 3]) { const h = worth[i * 4 + channel]; count++; if (h >= 191) good++; if (h >= 242) best++; }
      });
      expect([cells, top25, top5]).toEqual([count, Math.round((good / count) * 100), Math.round((best / count) * 100)]);
      for (const rule of ["250,15,0,0,0,256,191,230,242,4,1,0,0", "242,15,0,0,1,256,191,230,242,3,0,0,0"]) expect((await coverageOf(slug, name, rule)).text).toBe(text);
      seen[`${slug} ${name}`] = [top25, top5];
    }
    console.log(`in the top 25 and 5 %: ${JSON.stringify(seen)}`);
    const [normal, crowded, sparse] = Object.values(seen);
    expect(normal[0] >= 3 && normal[0] < 60 && normal[1] < 20).toBe(true);
    expect(crowded[0] >= 60 && crowded[1] >= 20).toBe(true);
    expect(sparse[0]).toBeLessThan(3);
  });

  test("a view with hardly any forest in it says nothing", async () => {
    const forest = await forestOn("kantarell"), window = forest.window(10, viewOf({ lat: 58, lon: 4.6, zoom: 10 }));
    await forest.load(forest.drawnFrom(), forest.tilesIn(window));
    expect(forest.coverage(window)).toBe("");
    const only = (n) => { forest.counts = () => new Array(256).fill(0).with(250, n); return forest.coverage(window); };
    expect([only(199), only(200)]).toEqual(["", "200,100,100"]);
  });

  test("the top 2 % shows no forest below its limit, in Norway and in the view", async () => {
    for (const relative of [0, 1]) {
      const { forest, window } = await coverageOf("svart_trompetsopp", "Kristiansand"), floors = forest.floors(window), species = speciesAt("svart_trompetsopp");
      const rule = ruleFor(`250,15,0,0,0,256,191,230,242,4,${relative},0,0`, floors), limit = relative ? floors[3] : 250;
      forest.show({ ...forest.scene, rule });
      let shown = 0, below = 0;
      for (const tile of forest.tilesIn(window)) {
        const values = forest.cells(...tile, "zones")?.values ?? []; // open sea has no tiles
        const worth = forest.store.get(forest.habitatOf(species), ...tile);
        for (let i = 0; i < values.length; i++) if (values[i] !== 0) { shown++; if (worth[i * 4 + (species % 4)] < limit || values[i] !== 0x01010101) below++; }
      }
      expect(shown).toBeGreaterThan(100);
      expect(below).toBe(0);
    }
  });

  test("blur spreads a cell evenly, and full lanes never spill over", () => {
    const one = new Uint32Array(49), out = new Uint32Array(49);
    one[24] = 0x01010101;
    rasters.blur(one, 7, 7, out);
    expect(out.map((v) => v & 255).reduce((a, b) => a + b)).toBe(rasters.BLUR_SUM);
    expect([out[24] & 255, out[24] >>> 24, out[0]]).toEqual([30, 30, 0]);
    expect(out[23]).toBe(out[25]);
    expect(out[17]).toBe(out[31]);
    for (const [full, want] of [[0x01010101, 0xf0f0f0f0], [0x00ff00ff, 0xef10ef10]]) {
      rasters.blur(new Uint32Array(49).fill(full), 7, 7, out);
      expect(out[24]).toBe(want);
    }
  });

  test("heat is empty in winter and still tells good from best in peak weeks", () => {
    for (let h = 0; h < 256; h++) {
      expect(rasters.heat(h, 0)).toEqual([0, 0, 0, 0]);
      expect(rasters.heat(h, -1)).toEqual([0, 0, 0, 0]);
    }
    expect(rasters.heat(255, 5)).toEqual([220, 38, 38, 224]);
    for (const t of [2.5, 5]) {
      const alpha = [0.5, 0.7, 0.85, 0.92].map((q) => rasters.heat(Math.round(q * 255), t)[3]);
      expect(new Set(alpha).size).toBe(4);
      // Fully red only for the top 10 % or so.
      expect(rasters.heat(Math.round(0.85 * 255), t)).not.toEqual([220, 38, 38, 224]);
    }
  });

  test("the zones glow with the weather, all the way from a dry week to a bumper one", async () => {
    const forest = await forestOn("kantarell"), scene = forest.scene, [tile] = cellAt(8, 58.46, 8.77);
    // The same weather everywhere, so what comes out only depends on the multiple.
    const glow = (...classes) => {
      forest.show({ ...scene, grid: { multiplier: (cell, species, c) => classes[c % classes.length] } });
      const { n, values } = forest.strength(forest.season(...tile));
      expect(values.length).toBe((n + 1) ** 2);
      expect(Math.max(...values) - Math.min(...values)).toBeLessThan(1e-6);
      return values[0];
    };
    const steps = Array.from({ length: 78 }, (_, i) => glow(0.15 + i * 0.05));
    steps.forEach((v, i) => { if (i > 0) expect(v).toBeGreaterThan(steps[i - 1] + 0.007); });
    for (const [timing, want] of [[0, 0], [0.12, 0], [0.5, 0.25], [1, 0.42], [1.5, 0.55], [2, 0.66], [3, 0.84], [4, 1], [5.5, 1]]) {
      expect(Math.abs(glow(timing) - want), String(timing)).toBeLessThan(0.01);
    }
    const [dry, normal, good, bumper] = [0.3, 1, 2, 3.5].map((t) => glow(t));
    expect(normal).toBeGreaterThan(dry * 2);
    expect(good).toBeGreaterThan(normal + 0.2);
    expect(bumper).toBeGreaterThan(good + 0.2);
    expect(bumper).toBeLessThan(1);
    // One wet hollow does not light up dry ridges.
    expect(glow(0.5, 0.5, 0.5, 2.5)).toBeCloseTo(intensity(1), 5);
  });

  test("the glow is that of the weather there, in Arendal and in two autumns", async () => {
    const [lat, lon] = [58.46, 8.77], [tile, i] = cellAt(8, lat, lon);
    const on = async (run, date) => {
      const forest = await forestOn("kantarell");
      forest.show({ ...forest.scene, run, grid: await gridOf(run), day: dayOf(run, date) });
      const { n, values } = forest.strength(forest.season(...tile));
      return values[Math.round((Math.floor(i / 256) / 256) * n) * (n + 1) + Math.round(((i % 256) / 256) * n)];
    };
    expect(await on("2025", "2025-08-01")).toBeLessThan(0.25);
    expect(await on("2025", "2025-10-01")).toBeGreaterThan(intensity(1.5)); // «Gode forhold» in words
    // Winter is dark, forecast included.
    for (const date of norway.runOf(manifest, "live_9d").dates) if (/-(12|01|02)-/.test(date)) expect(await on("live_9d", date)).toBe(0);
  });

  test("positions follow the web map both ways", () => {
    for (const [lat, lon] of [[58, 7], [60.38, 5.4], [71.1, 25.8]]) {
      const back = norway.unproject(11, ...norway.project(11, lat, lon));
      expect(back[0]).toBeCloseTo(lat, 10);
      expect(back[1]).toBeCloseTo(lon, 10);
    }
    expect(norway.project(0, 0, 0)).toEqual([0.5, 0.5]);
    expect(norway.metresPerPixel(11, 60)).toBeCloseTo(38.2, 1);
    expect(norway.kmBetween([60, 10], [61, 10])).toBeCloseTo(111.2, 6);
  });
});

describe("the tile store", () => {
  const slow = (log) => (file, z, x, y, signal) => new Promise((resolve, reject) => {
    log.push(`${file}/${z}/${x}/${y}`);
    signal.addEventListener("abort", () => { log.push("aborted"); reject(new Error("aborted")); });
    setTimeout(() => resolve(new Uint8Array([x])), 15);
  });

  test("fetches a tile once, however many wait for it, and gives up only when all of them do", async () => {
    const log = [], store = new TileStore(slow(log)), [a, b] = [new AbortController(), new AbortController()];
    const first = store.load("f", 5, 1, 1, a.signal), second = store.load("f", 5, 1, 1, b.signal);
    a.abort();
    await expect(first).rejects.toThrow();
    expect(await second).toEqual(new Uint8Array([1]));
    expect(log).toEqual(["f/5/1/1"]);
    const c = new AbortController(), third = store.load("f", 5, 2, 1, c.signal);
    c.abort();
    await expect(third).rejects.toThrow();
    expect(log.slice(1)).toEqual(["f/5/2/1", "aborted"]);
    expect(store.get("f", 5, 2, 1)).toBeUndefined();
  });

  test("a failed tile can be asked for again, and a missing one is remembered", async () => {
    let tries = 0;
    const store = new TileStore(async () => { if (tries++ === 0) throw new Error("no network"); return null; });
    await expect(store.load("f", 5, 1, 1)).rejects.toThrow("no network");
    expect(await store.load("f", 5, 1, 1)).toBeNull();
    await store.load("f", 5, 1, 1);
    expect(tries).toBe(2);
  });

  test("the least recently used tile goes first", () => {
    const kept = new Recent(2);
    kept.set("a", 1); kept.set("b", 2); kept.get("a");
    expect(kept.set("c", 3)).toBe(2);
    expect([kept.has("a"), kept.has("b"), kept.has("c")]).toEqual([true, false, true]);
  });
});

describe("place search", () => {
  test("asks Kartverket for what begins with the text, and lists exact names first", () => {
    const url = new URL(places.searchUrl("Ås & co"));
    expect(url.origin + url.pathname).toBe("https://ws.geonorge.no/stedsnavn/v1/navn");
    expect(Object.fromEntries(url.searchParams)).toEqual({ sok: "Ås & co*", treffPerSide: "6", utkoordsys: "4258" });
    const hit = (name, type, area) => ({ "skrivemåte": name, navneobjekttype: type, kommuner: [{ kommunenavn: area }], fylker: [{ fylkesnavn: "Buskerud" }], representasjonspunkt: { nord: 59.6, "øst": 9.6 } });
    const list = places.readPlaces({ navn: [hit("Kongsberg kommune", "Kommune", "Kongsberg"), { "skrivemåte": "uten punkt" }, hit("Kongsberg", "By", "Kongsberg")] }, "kongsberg");
    expect(list).toEqual([
      { name: "Kongsberg", detail: "By, Kongsberg", lat: 59.6, lon: 9.6, zoom: 13 },
      { name: "Kongsberg kommune", detail: "Kommune, Buskerud", lat: 59.6, lon: 9.6, zoom: 13 },
    ]);
    expect(places.readPlaces({}, "x")).toEqual([]);
  });

  test("a typed position is read as one, and nothing else is", () => {
    for (const text of ["59.98, 10.75", "59,98 10,75", "59.98,10.75", "59.98° N, 10.75° Ø"]) expect(places.readPosition(text), text).toEqual({ lat: 59.98, lon: 10.75 });
    for (const text of ["10.75 59.98", "Ås", "59.98", "Hytte 12", ""]) expect(places.readPosition(text), text).toBeNull();
  });

  test("every bookmark is in the page, so jumping to one asks nobody", () => {
    const listed = [...home.matchAll(/data-at="([^"]+)">([^<]+)</g)].map(([, where, name]) => [name, where.split(",").map(Number)]);
    expect(Object.fromEntries(listed)).toEqual(manifest.bookmarks);
    expect(home).toContain(`data-bounds="${manifest.tiles.bounds}"`);
  });
});

describe("the sheet on a phone", () => {
  const phone = (room, head = 172, report = false) => sheet.detents({ room, full: Math.min(room * 0.86, 740), head, report });

  test("leaves the map its room at the first two heights, on every phone", () => {
    for (const room of [568, 640, 740, 844, 932]) for (const report of [false, true]) {
      const { compact, peek, full } = phone(room, report ? 191 : 172, report);
      expect(compact < peek && peek < full, `${room}`).toBe(true);
      expect(peek).toBeLessThanOrEqual(room / 2);
      if (room >= 740) expect(compact / room).toBeLessThan(0.25);
    }
    // On its side there is hardly room for more than the header.
    const { compact, peek, full } = phone(360);
    expect(compact <= peek && peek <= full).toBe(true);
  });

  test("goes to the closest height when let go of, and further on a flick", () => {
    const stops = phone(844), { compact, peek, full } = stops;
    expect([compact + 20, peek - 20, peek + 60, full - 30].map((y) => sheet.snap(y, 0, stops))).toEqual(["compact", "peek", "peek", "full"]);
    expect(sheet.snap(compact + 15, 0.8, stops)).toBe("peek");
    expect(sheet.snap(peek + 15, 0.8, stops)).toBe("full");
    expect(sheet.snap(full - 15, -0.8, stops)).toBe("peek");
    expect(sheet.snap(peek - 15, -0.8, stops)).toBe("compact");
    expect([sheet.snap(full + 20, 2, stops), sheet.snap(compact - 20, -2, stops)]).toEqual(["full", "compact"]);
  });

  test("follows the finger, and gives a little past the ends", () => {
    const stops = phone(844);
    expect(sheet.stretch(400, stops)).toBe(400);
    const [some, more] = [30, 400].map((past) => sheet.stretch(stops.full + past, stops) - stops.full);
    expect(some > 0 && some < 30 && more > some && more < 40).toBe(true);
    expect(sheet.stretch(stops.compact - 400, stops)).toBeGreaterThan(stops.compact - 40);
  });

  test("a finger that has stopped has no speed", () => {
    const drag = [[0, 700], [16, 690], [32, 670], [48, 650]];
    expect(sheet.speedOf(drag, 50)).toBeCloseTo(50 / 48, 9);
    expect(sheet.speedOf(drag, 400)).toBe(0);
    expect(sheet.speedOf([[0, 700]], 0)).toBe(0);
  });
});

describe("map bridge", () => {
  test("only the active species' archive is read", async () => {
    const files = async (slug, rule) => (await forestOn(slug, rule)).drawnFrom();
    const { hab, meta, terrain, trees } = manifest.tiles.archives;
    expect(await files("kantarell")).toEqual([meta, hab[0]]);
    expect(await files(manifest.species[13].slug)).toEqual([meta, hab[3]]);
    expect(await files("kantarell", "0,15,0,0,0,30,191,230,242,0,0")).toEqual([meta, hab[0], terrain]);
    expect(await files("kantarell", "0,15,0,0,0,30,191,230,242,0,0,77,0")).toEqual([meta, hab[0], terrain, trees]);
  });

  test("the messages from the island are read", () => {
    expect(bridge.parseView("rimsopp|2025|20")).toEqual({ species: "rimsopp", run: "2025", day: 20 });
    expect(bridge.parseView(null)).toBeNull();
    expect(bridge.parseLook(null)).toEqual({ look: "zones", opacity: 0.9, roads: null, trails: null });
    expect(bridge.parseLook("cells|55|on|off")).toEqual({ look: "cells", opacity: 0.55, roads: true, trails: false });
    expect(bridge.parsePick("59.98,10.75")).toEqual({ lat: 59.98, lon: 10.75, zoom: null, best: false });
    expect(bridge.parsePick("59.98,10.75,15,best")).toEqual({ lat: 59.98, lon: 10.75, zoom: 15, best: true });
    expect(bridge.parsePick(null)).toBeNull();
    expect(bridge.parseSpots("59.98,10.75,1,Bekk, nord\n69.1,18,0,")).toEqual([{ lat: 59.98, lon: 10.75, found: true, name: "Bekk, nord" }, { lat: 69.1, lon: 18, found: false, name: "" }]);
  });

  test("a run is a year or the forecast, and its address follows the export", () => {
    const v = `?v=${encodeURIComponent(manifest.generated_at)}`;
    expect(norway.timingUrl(manifest, "2026")).toBe(`https://data.soppsted.com/timing_2026.bin${v}`);
    expect(norway.timingUrl(manifest, "live_9d")).toBe(`https://data.soppsted.com/timing_live.bin${v}`);
  });

  test("every base map has its layers, and photos go deeper around Oslo", () => {
    const style = mapStyle.mapStyle(), ids = style.layers.map((l) => l.id);
    for (const name of ["topo", "satellite", "sharp", "hybrid"]) for (const id of mapStyle.BASEMAPS[name]) expect(ids).toContain(id);
    expect(style.layers.filter((l) => l.layout.visibility === "visible").map((l) => l.id)).toEqual(["topo"]);
    expect(["satellite", "satellite-oslo", "sharp", "sharp-oslo"].map((s) => style.sources[s].maxzoom)).toEqual([18, 19, 17, 18]);
    expect(ids.indexOf("satellite-oslo")).toBeGreaterThan(ids.indexOf("satellite"));
    expect(mapStyle.norwayPhotos("a&b").tiles[0]).toEndWith("&token=a%26b");
  });

  test("OpenFreeMap is not part of the first style, so nothing is fetched from it until it is chosen", () => {
    expect(JSON.stringify(mapStyle.mapStyle())).not.toContain("openfreemap");
    expect(mapStyle.BASEMAPS.street).toEqual([]);
  });

  test("the street map goes under the zones, its roads over them, and its names over everything", () => {
    const style = JSON.parse(read("vendor/openfreemap/liberty.json"));
    const layers = street.streetLayers(style, "openfreemap", Object.keys(JSON.parse(read("vendor/openfreemap/sprite.json"))));
    const slot = Object.fromEntries(layers.map((l) => [l.layer.id.slice("street-".length), l.slot]));
    for (const id of ["background", "landcover_wood", "water", "waterway_river", "building"]) expect(slot[id], id).toBe("ground");
    for (const id of ["road_motorway", "road_minor", "road_minor_casing", "bridge_street", "tunnel_minor"]) expect(slot[id], id).toBe("streets");
    for (const { slot: s, layer } of layers) {
      expect(s === "names", layer.id).toBe(layer.type === "symbol");
      expect(layer.layout.visibility).toBe("none");
      if (layer.source) expect(layer.source).toBe("openfreemap");
      // MapLibre refuses a whole layer if one property belongs to another type.
      const own = { symbol: /^(text|icon|symbol)-/, line: /^line-/, fill: /^fill-/, background: /^background-/ }[layer.type];
      for (const key of Object.keys({ ...layer.paint, ...layer.layout })) if (key !== "visibility") expect(key, layer.id).toMatch(own);
      if (layer.layout["text-field"]) expect(layer.layout["text-font"]).toContain("Archivo");
    }
    // Our own trails replace the paths but not the streets.
    const paths = layers.map((l) => l.layer.id).filter((id) => id.startsWith(street.PATHS));
    expect(paths).toContain(`${street.PATHS}highway-name-path`);
    expect(paths).toContain(`${street.PATHS}road_service_track`);
    expect(slot.road_service_track).toBe("streets");

    // The style must name no other server: icons are ours, and names are drawn in the browser.
    expect(JSON.stringify(layers)).not.toContain("http");

    // The marks the slots go under, bottom first.
    const ids = mapStyle.mapStyle().layers.map((l) => l.id);
    const order = ["ground", "heat", "streets", "overlay", "names"].map((s) => ids.indexOf(mapStyle.MARKS[s]));
    expect(order).not.toContain(-1);
    expect(order).toEqual([...order].sort((a, b) => a - b));
  });

  test("trail layers cover every kind of trail in the archive, all over the country", async () => {
    const trails = archive(manifest.tiles.archives.trails), header = await trails.getHeader(), meta = await trails.getMetadata();
    expect([header.minZoom, header.maxZoom]).toEqual([7, 14]);
    expect(meta.vector_layers.map((l) => l.id)).toEqual(["trails"]);
    const kinds = new Set();
    for (const name of ["Oslomarka", "Bergen", "Tromsø"]) {
      const [[, x, y]] = cellAt(11, at(name).lat, at(name).lon), tile = await trails.getZxy(11, x, y);
      const text = new TextDecoder("latin1").decode(tile.data);
      for (const k of ["marked", "parking", "path", "road_local", "road_major", "track"]) if (text.includes(k)) kinds.add(k);
    }
    expect([...kinds].sort()).toEqual(["marked", "parking", "path", "road_local", "road_major", "track"]);
    const layers = mapStyle.trailLayers("trails");
    expect(new Set(layers.map((l) => l["source-layer"]))).toEqual(new Set(["trails"]));
    const buttons = (k) => new Set(layers.filter((l) => JSON.stringify(l.filter).includes(`"${k}"`)).flatMap((l) => l.metadata.shownWith));
    for (const k of ["road_major", "road_local"]) expect([...buttons(k)], k).toEqual(["roads"]);
    for (const k of ["track", "path", "marked"]) expect([...buttons(k)], k).toEqual(["trails"]);
    expect([...buttons("parking")].sort()).toEqual(["roads", "trails"]);
    const source = mapStyle.trailSource(manifest.base_url, manifest.tiles.archives.trails);
    expect(source.url).toBe("pmtiles://https://data.soppsted.com/trails.pmtiles");
    expect(source.attribution).toContain("OpenStreetMap");
  });
});
