// Connects the Blood island to the map and to the national data.
//
//   island -> here   `data-sopp-view`, `-filter`, `-look`, `-cells`, `-spots`, `-pick`, `-locate` and
//                    `-retry` on <html>
//   here -> island   the hidden inputs #sopp-country, -series, -place, -pick, -hotspots, -coverage,
//                    -overlays, -not-located and -diary, each followed by a `change` event
//
// The island owns everything about mushrooms, and the numbers and the diary work without a map. This
// file fetches for it, draws, and reports back. It owns where the map is and how it looks.
import { HeatTiles, registerHeat } from "./heat-layer.js";
import { BASEMAPS, HAS_ROADS, mapStyle, MARKS, norwayPhotos, PARKING_ICON, parkingIcon, PHOTOS, trailLayers, trailSource } from "./map-style.js";
import { kmBetween, loadManifest, parseGrid, timingUrl } from "./norway.js";
import { findVisitor, startPlaces } from "./places.js";
import { peekHeight } from "./sheet.js";
import { PATHS, STREET_SOURCE, streetLayers } from "./street-map.js";
import { Forest, ruleFor, TileStore } from "./tiles.js";

// ── Messages from the island ─────────────────────────────────────────────────

/** `data-sopp-view`: species, run and day. A run is a year or `live_9d`. */
export function parseView(attr) {
  const [species, run, day] = (attr ?? "").split("|");
  return species && run ? { species, run, day: Number(day) } : null;
}

/** `data-sopp-look`: style, strength in percent, and roads and trails, which are null until chosen. */
export function parseLook(attr) {
  const [look, percent, ...lines] = (attr ?? "zones|90|auto|auto").split("|");
  const [roads, trails] = lines.map((x) => (x === "auto" ? null : x === "on"));
  return { look, opacity: Number(percent) / 100, roads, trails };
}

/** `data-sopp-pick`: the open point. With a zoom level it is a place to go to first. */
export function parsePick(attr) {
  if (!attr) return null;
  const [lat, lon, zoom, best] = attr.split(",");
  return { lat: Number(lat), lon: Number(lon), zoom: zoom ? Number(zoom) : null, best: best === "best" };
}

/** `data-sopp-spots`: the places in the diary. */
export function parseSpots(attr) {
  if (!attr) return [];
  return attr.split("\n").map((line) => {
    const [lat, lon, found, ...name] = line.split(",");
    return { lat: Number(lat), lon: Number(lon), found: found === "1", name: name.join(",") };
  });
}

// ── Page wiring ──────────────────────────────────────────────────────────────

const TOKEN_KEY = "soppsted.norgeibilder";
const DIARY_KEY = "soppsted.dagbok"; // `DIARY_KEY` in island/state.blood
/** The address of a file on this site. This script is served from /assets/, one level down. */
const siteUrl = (path) => new URL(`../${path}`, import.meta.url).href;

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const el = document.createElement("script");
    el.src = src;
    el.onload = resolve;
    el.onerror = () => reject(new Error(`could not load ${src}`));
    document.head.append(el);
  });
}

/** Reads tiles in a worker, so that unpacking them never stalls the page. */
function tileReader(base) {
  const worker = new Worker(new URL("./png-worker.js", import.meta.url), { type: "module" }), waiting = new Map();
  let last = 0;
  worker.onmessage = ({ data: { id, data, error } }) => {
    const { resolve, reject } = waiting.get(id);
    waiting.delete(id);
    error ? reject(new Error(error)) : resolve(data);
  };
  worker.onerror = (e) => {
    for (const { reject } of waiting.values()) reject(new Error(e.message || "the tile worker stopped"));
    waiting.clear();
  };
  return (archive, z, x, y, signal) => new Promise((resolve, reject) => {
    const id = ++last;
    waiting.set(id, { resolve, reject });
    signal.addEventListener("abort", () => worker.postMessage({ abort: id }), { once: true });
    worker.postMessage({ id, url: `${base}/${archive}`, z, x, y });
  });
}

/** Hands the island an answer. */
function tell(id, value) {
  const input = document.getElementById(id);
  input.value = value;
  input.dispatchEvent(new Event("change", { bubbles: true }));
}

/** Calls back when one of the attributes on <html> is written. */
function listen(handlers) {
  new MutationObserver((changes) => {
    for (const name of new Set(changes.map((c) => c.attributeName))) handlers[name]();
  }).observe(document.documentElement, { attributeFilter: Object.keys(handlers) });
}

/** Resolves when the island is mounted, which is when it says what it wants to show. */
const islandReady = () => new Promise((resolve) => {
  if (document.documentElement.hasAttribute("data-sopp-view")) resolve();
  else listen({ "data-sopp-view": resolve });
});

/**
 * Fetches the manifest and the weather grids, and gives the island the weather cells it asks for.
 * `onManifest` runs for every manifest: the first, and a new one after a failure.
 */
function startFeed(base, onManifest) {
  const root = document.documentElement;
  let manifest = null, grids = new Map(), round = 0;

  /** Fetches a year the first time it is shown, and keeps it. */
  function grid(run) {
    if (!grids.has(run)) {
      const kept = grids, job = fetch(timingUrl(manifest, run)).then(async (res) => {
        if (!res.ok) throw new Error(`${run}: ${res.status}`);
        return parseGrid(await res.arrayBuffer(), manifest, run);
      });
      job.catch(() => kept.delete(run));
      kept.set(run, job);
    }
    return grids.get(run);
  }
  /** Answers one `run|cell,cell`. */
  async function giveCells(asked) {
    const [run, cells] = asked.split("|"), mine = round;
    try {
      const { slice } = await grid(run);
      if (mine === round) tell("sopp-series", `${run}|${cells.split(",").map((c) => slice(Number(c))).join(";")}`);
    } catch (err) {
      console.error(err);
      if (mine === round) tell("sopp-series", "");
    }
  }
  async function start() {
    const mine = ++round;
    try {
      const [loaded] = await Promise.all([loadManifest(base, siteUrl("data/norway_manifest.json")), islandReady()]);
      if (mine !== round) return;
      manifest = loaded.manifest;
      grids = new Map();
      onManifest(manifest);
      tell("sopp-country", loaded.text);
    } catch (err) {
      console.error(err);
      await islandReady();
      if (mine === round) tell("sopp-country", "");
    }
  }
  listen({
    "data-sopp-cells": () => { for (const asked of root.getAttribute("data-sopp-cells").split(";")) giveCells(asked); },
    // The grid may have been newer than the manifest, so fetch both again.
    "data-sopp-retry": start,
  });
  start();
  return { grid };
}

/** Closest zoom level where the best patches are listed. `HOTSPOT_MIN_ZOOM` in island/draw.blood. */
const PATCHES_FROM = 8;
/** Further out than this the middle of the map is no place in particular, so the weather stays put. */
const PLACE_FROM = 6;
const NAME_KM = 15; // how far from a place the map may be moved and still be there
const POINT_ZOOM = 13;
const TRAILS_FILE = "trails.pmtiles";
const EDGE = 12; // px to leave around the whole country
/** Room around the country, so it can be dragged clear of the controls, and seen whole on a phone. */
const DRAG_BOUNDS = [-25, 50, 60, 76];

async function start(container, base) {
  const root = document.documentElement;
  const status = document.getElementById("map-status");
  const stage = document.getElementById("stage");
  const say = (text) => { status.textContent = text; status.hidden = text === ""; };
  const norway = container.dataset.bounds.split(",").map(Number);
  const [startLon, startLat, startZoom] = container.dataset.view.split(",").map(Number);

  let forest = null, view = null, drawn = "";
  const store = new TileStore(tileReader(base));
  // Before the map, so the numbers beside it never wait for it.
  const feed = startFeed(base, (manifest) => { forest = new Forest(store, manifest); onForest(); });
  let onForest = () => {};

  await Promise.all([
    loadScript(new URL("./vendor/maplibre-gl.js", import.meta.url).href),
    // Names on the map are drawn with the page's font, so it has to be here first.
    document.fonts.load('600 16px Archivo').catch(() => {}),
  ]);
  const { maplibregl } = globalThis;
  const { archiveProtocol } = await import("./archive.js");
  maplibregl.addProtocol("pmtiles", archiveProtocol(`${base}/${TRAILS_FILE}`));

  // ── Heat ──
  const LOADING = "Laster skogdata …", LOOKING = "Slår opp stedet …";
  let loading = 0, loadingTimer = 0;
  const tiles = new HeatTiles(devicePixelRatio > 1 ? 640 : 384, () => map.refreshTiles("heat"));
  const heatSource = await registerHeat(maplibregl, tiles, (change, err) => {
    if (err) { say("Noen av skogdataene kunne ikke lastes. Flytt kartet for å prøve igjen."); return; }
    loading += change;
    clearTimeout(loadingTimer);
    if (loading > 0) loadingTimer = setTimeout(() => say(LOADING), 500);
    else if (status.textContent === LOADING) say("");
  });
  const map = new maplibregl.Map({
    container,
    center: [startLon, startLat],
    zoom: startZoom,
    minZoom: 2, // set for real by fitNorway()
    maxZoom: 20,
    maxBounds: DRAG_BOUNDS,
    attributionControl: { compact: true, customAttribution: "Modell: NIBIO · NGU · NVE · Miljødirektoratet · AlphaEarth" },
    maxPitch: 65, // much flatter and the empty sky shows
    style: mapStyle(),
    locale: {
      "Map.Title": "Kart", "NavigationControl.ZoomIn": "Zoom inn", "NavigationControl.ZoomOut": "Zoom ut",
      "NavigationControl.ResetBearing": "Snu kartet mot nord", "AttributionControl.ToggleAttribution": "Vis kartkilder",
    },
  });
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const wide = matchMedia("(min-width: 960px)");
  const ms = (duration) => (calm.matches ? 0 : duration);
  /**
   * Pixels at the top and bottom of the map that the search and the sheet cover on a phone. With
   * `report` it is what they cover once the report on a point is up, which it may not be yet.
   */
  function covered(report) {
    if (wide.matches) return [0, 0];
    return [72, report ? peekHeight(container.clientHeight) : parseFloat(getComputedStyle(stage).getPropertyValue("--sh")) || 0];
  }
  const room = () => { const [top, bottom] = covered(); return { top: top + EDGE, bottom: bottom + EDGE, left: EDGE, right: EDGE }; };
  /** Moves the target of a flight to the middle of what can be seen. */
  const offset = (report = false) => { const [top, bottom] = covered(report); return [0, (top - bottom) / 2]; };

  // The corner stack, bottom first: position, then zoom.
  const locateButton = Object.assign(document.createElement("button"), { type: "button", id: "my-position", title: "Min posisjon" });
  locateButton.setAttribute("aria-label", "Min posisjon");
  locateButton.innerHTML = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 1v4M10 15v4M1 10h4M15 10h4"/><circle cx="10" cy="10" r="5.2"/><circle class="dot" cx="10" cy="10" r="1.6"/></svg>';
  const locateControl = {
    onAdd() {
      this.box = Object.assign(document.createElement("div"), { className: "maplibregl-ctrl maplibregl-ctrl-group" });
      this.box.append(locateButton);
      return this.box;
    },
    onRemove() { this.box.remove(); },
  };
  map.addControl(locateControl, "bottom-right");
  const flatControl = new maplibregl.NavigationControl({ showCompass: false });
  const orbitControl = new maplibregl.NavigationControl({ showCompass: true, visualizePitch: true });
  const setOrbit = (on) => {
    for (const gesture of [map.dragRotate, map.touchPitch]) on ? gesture.enable() : gesture.disable();
    for (const gesture of [map.touchZoomRotate, map.keyboard]) on ? gesture.enableRotation() : gesture.disableRotation();
    if (map.hasControl(flatControl)) map.removeControl(flatControl);
    if (map.hasControl(orbitControl)) map.removeControl(orbitControl);
    map.addControl(on ? orbitControl : flatControl, "bottom-right");
  };
  setOrbit(false);
  // One plate holds both the colours and the scale.
  map.addControl(new maplibregl.ScaleControl({ maxWidth: 80 }), "bottom-left");
  document.getElementById("map-scale").append(container.querySelector(".maplibregl-ctrl-scale"));
  /** 4.5 is close enough for most screens, but a small one must be able to show the whole country. */
  function fitNorway() {
    const camera = map.cameraForBounds(norway, { padding: room() });
    if (camera) map.setMinZoom(Math.min(4.5, camera.zoom));
  }
  map.on("resize", fitNorway);
  await map.once("load");
  fitNorway();
  say("");
  map.addImage(PARKING_ICON, ...parkingIcon());
  // On a phone the credits would cover the map, so start with them folded behind the "i" button.
  if (container.clientWidth <= 640) {
    const credits = container.querySelector(".maplibregl-ctrl-attrib");
    credits.classList.remove("maplibregl-compact-show");
    credits.removeAttribute("open");
  }

  let style = parseLook(root.getAttribute("data-sopp-look"));
  map.addSource("heat", heatSource);
  map.addLayer({ id: "heat", type: "raster", source: "heat", paint: { "raster-fade-duration": 0, "raster-opacity": style.opacity } }, MARKS.heat);

  let refreshTimer = 0;
  const refreshHeat = () => { clearTimeout(refreshTimer); refreshTimer = 0; map.refreshTiles("heat"); };
  // Tiles borrow a few cells from those around them, so draw them again when one of those arrives.
  store.onTile = (archive, z, x, y) => {
    if (refreshTimer === 0 && tiles.borders(z, x, y)) refreshTimer = setTimeout(refreshHeat, 120);
  };

  const speciesIndex = (slug) => forest.manifest.species.findIndex((s) => s.slug === slug);
  let floors = null; // where the top 25, 10, 5 and 2 % of the forest in view start

  /** Draws what the island asks for. */
  async function showScene() {
    view = parseView(root.getAttribute("data-sopp-view"));
    if (!forest || !view) return;
    const now = view, species = speciesIndex(now.species);
    let grid = null;
    try {
      grid = await feed.grid(now.run);
    } catch { /* the island says so, next to the button that tries again */ }
    if (view !== now) return; // a newer one took over while we waited
    if (drawn !== now.species) floors = null;
    drawn = now.species;
    const filter = root.getAttribute("data-sopp-filter"), stamp = forest.scene?.stamp;
    forest.show(grid && species >= 0 ? { species, run: now.run, day: now.day, grid, rule: ruleFor(filter, floors), look: style.look } : null);
    tiles.forest = forest;
    if (forest.scene?.stamp !== stamp) refreshHeat();
    settleSoon(250);
  }

  // ── What the view says, once it has come to rest ──
  let settling = null, settleTimer = 0;
  function settleSoon(wait) {
    clearTimeout(settleTimer);
    settling?.abort();
    settleTimer = setTimeout(() => settle().catch((err) => { if (err.name !== "AbortError") console.error(err); }), wait);
  }
  async function settle() {
    const { signal } = (settling = new AbortController());
    tellPlace();
    const scene = forest?.scene, zoom = map.getZoom();
    if (!scene) return;
    const window = forest.window(zoom, map.getBounds().toArray().flat()), visible = forest.tilesIn(window);
    if (scene.rule.relative) {
      await forest.load(forest.drawnFrom(), visible, signal);
      const found = forest.floors(window);
      if (found && String(found) !== String(floors)) { floors = found; await showScene(); return; } // which settles again
    }
    if (zoom < PATCHES_FROM) { tell("sopp-coverage", ""); tell("sopp-hotspots", ""); return; }
    await forest.load([...forest.drawnFrom(), forest.manifest.tiles.archives.terrain], visible, signal);
    if (signal.aborted || forest.scene !== scene) return;
    tell("sopp-coverage", forest.coverage(window));
    const began = performance.now();
    tell("sopp-hotspots", forest.patches(window));
    root.dataset.soppPatchesMs = (performance.now() - began).toFixed(0);
  }
  map.on("moveend", () => settleSoon(200));

  let place = { lat: startLat, lon: startLon, name: "" }, searched = null, told = "";
  /** Tells the island where the map is, for the weather and the chart. */
  function tellPlace() {
    const { lat, lng: lon } = map.getCenter(), zoom = map.getZoom();
    if (zoom >= PLACE_FROM) {
      const there = searched && zoom >= PATCHES_FROM && kmBetween([lat, lon], [searched.lat, searched.lon]) < NAME_KM;
      place = { lat, lon, name: there ? searched.name : "" };
    }
    const text = [place.lat.toFixed(5), place.lon.toFixed(5), zoom.toFixed(2), place.name].join();
    if (text !== told) tell("sopp-place", text);
    told = text;
  }

  // ── Base map, roads and trails. The base maps are buttons in site/home.blood, the lines are switches in the island. ──
  const tools = document.getElementById("map-layers");
  const press = (attr, value) => {
    for (const b of tools.querySelectorAll(`[${attr}]`)) b.setAttribute("aria-pressed", String(b.getAttribute(attr) === value));
  };
  let basemap = "topo";
  /** Until a switch is used, lines follow the base map: a map that draws roads does not need ours. */
  const roadsOn = () => style.roads ?? !HAS_ROADS.includes(basemap);
  const trailsOn = () => style.trails ?? basemap !== "topo";
  const setVisible = (id, on) => map.setLayoutProperty(id, "visibility", on ? "visible" : "none");

  /** Makes the map match the chosen base map and overlays. */
  function showLayers() {
    const roads = roadsOn(), trails = trailsOn(), here = new Set(BASEMAPS[basemap]);
    if (roads) here.delete("roads"); // ours are sharper than the ones in the hybrid map
    for (const id of new Set(Object.values(BASEMAPS).flat())) if (map.getLayer(id)) setVisible(id, here.has(id));
    for (const id of streetIds) setVisible(id, basemap === "street" && !(trails && id.startsWith(PATHS)));

    if ((roads || trails) && !map.getSource("trails")) {
      map.addSource("trails", trailSource(base, TRAILS_FILE));
      for (const layer of trailLayers("trails")) map.addLayer(layer, layer.metadata.onTop ? undefined : MARKS.overlay);
    }
    if (map.getSource("trails")) {
      for (const layer of trailLayers("trails", PHOTOS.includes(basemap))) {
        const { shownWith, roadName } = layer.metadata;
        const wanted = (roads && shownWith.includes("roads")) || (trails && shownWith.includes("trails"));
        setVisible(layer.id, wanted && !(roadName && HAS_ROADS.includes(basemap)));
        for (const [key, value] of Object.entries(layer.paint)) if (key.endsWith("-color") || key === "line-opacity") map.setPaintProperty(layer.id, key, value);
      }
    }
    tell("sopp-overlays", `${Number(roads)},${Number(trails)}`);
    press("data-basemap", basemap);
  }

  let streetIds = [], streetJob = null;
  /** Fetches the street map the first time it is chosen. OpenFreeMap is not contacted before that. */
  function loadStreets() {
    return (streetJob ??= (async () => {
      const [style, icons] = await Promise.all(["liberty", "sprite"].map(async (file) => {
        const res = await fetch(siteUrl(`vendor/openfreemap/${file}.json`));
        if (!res.ok) throw new Error(`${file}: ${res.status}`);
        return res.json();
      }));
      const layers = streetLayers(style, "openfreemap", Object.keys(icons));
      map.setSprite(siteUrl("vendor/openfreemap/sprite"));
      map.addSource("openfreemap", STREET_SOURCE);
      for (const { slot, layer } of layers) map.addLayer(layer, MARKS[slot]);
      streetIds = layers.map(({ layer }) => layer.id);
    })().catch((err) => { streetJob = null; throw err; }));
  }
  async function showBasemap(name) {
    const before = basemap;
    basemap = name;
    press("data-basemap", name);
    if (name === "street") {
      try {
        await loadStreets();
      } catch (err) {
        console.error(err);
        say("Kartet kunne ikke lastes. Prøv igjen, eller velg et annet.");
        if (basemap === name) basemap = before;
      }
    }
    showLayers();
  }

  /** The key says what the zones are ranked against, and names the top 2 % when only that is drawn. */
  function showLegend() {
    const { relative, tier } = ruleFor(root.getAttribute("data-sopp-filter"), null);
    Object.assign(stage.dataset, { legend: style.look, rank: relative ? "local" : "national", tier });
    document.getElementById("legend-zones").setAttribute("aria-label", `Hvor god skogen er, mot resten av ${relative ? "utsnittet" : "landet"}`);
  }

  /** Style, strength, roads and trails, from the switches in the island. */
  function showLook() {
    const before = style;
    style = parseLook(root.getAttribute("data-sopp-look"));
    showLegend();
    map.setPaintProperty("heat", "raster-opacity", style.opacity);
    if (style.look !== before.look) showScene();
    if (style.roads !== before.roads || style.trails !== before.trails) showLayers();
  }

  // ── 2D/3D ──
  let tilted = false;
  async function showTerrain(on) {
    tilted = on;
    press("data-terrain", on ? "3d" : "2d");
    map.setLayoutProperty("hillshade", "visibility", on ? "visible" : "none");
    map.setTerrain(on ? { source: "terrain-dem", exaggeration: 1.5 } : null);
    setOrbit(on);
    if (on) {
      // MapLibre keeps the height it starts a move with. Tilting before the ground is known would
      // leave the camera aimed at sea level: off target, and inside the hill when zoomed in.
      await Promise.race([map.once("idle"), new Promise((done) => setTimeout(done, 4000))]);
      if (!tilted) return;
    }
    map.easeTo({ pitch: on ? 56 : 0, bearing: on ? -15 : 0, duration: ms(900) });
  }
  tools.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.getAttribute("aria-pressed") === "true") return;
    if (b.dataset.basemap) showBasemap(b.dataset.basemap);
    else if (b.dataset.terrain) showTerrain(b.dataset.terrain === "3d");
  });

  // ── Norge i bilder, with a key the user brings ──
  // The form is in the island, so it is looked up each time.
  const nibNote = (text) => { document.getElementById("nib-note").textContent = text; };
  const nibButton = tools.querySelector('[data-basemap="norway"]');
  const stored = {
    get() { try { return localStorage.getItem(TOKEN_KEY); } catch { return null; } },
    set(v) { try { v ? localStorage.setItem(TOKEN_KEY, v) : localStorage.removeItem(TOKEN_KEY); } catch { /* the key then lasts until the page closes */ } },
  };
  function useToken(token) {
    if (map.getLayer("norway")) map.removeLayer("norway");
    if (map.getSource("norway")) map.removeSource("norway");
    nibButton.hidden = !token;
    document.querySelector('[data-nib="clear"]').hidden = !token;
    if (!token) return;
    map.addSource("norway", norwayPhotos(token));
    map.addLayer({ id: "norway", type: "raster", source: "norway", layout: { visibility: "none" } }, MARKS.ground);
  }
  document.addEventListener("submit", (e) => {
    if (e.target.id !== "nib") return;
    e.preventDefault();
    const field = e.target.elements.token, token = field.value.trim();
    if (!token) { nibNote("Lim inn nøkkelen først."); field.focus(); return; }
    field.value = "";
    stored.set(token);
    useToken(token);
    showBasemap("norway");
    nibNote("Nøkkelen er lagret i denne nettleseren.");
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest('[data-nib="clear"]')) return;
    stored.set("");
    if (basemap === "norway") showBasemap("satellite");
    useToken("");
    nibNote("Nøkkelen er slettet.");
  });
  // What follows writes to the island, or to what it draws.
  await islandReady();
  useToken(stored.get());
  map.on("error", ({ error, sourceId }) => {
    if (sourceId === "norway") { nibNote("Norge i bilder svarte ikke som ventet. Nøkkelen kan være utløpt."); return; }
    if (sourceId === "openfreemap") say("OpenFreeMap svarte ikke som ventet. Prøv et annet kart.");
    console.error(error);
  });

  // ── Going places ──
  let hereMarker = null;
  function markHere(lat, lon) {
    const el = document.createElement("div");
    el.className = "here-pin";
    el.title = "Du er her";
    hereMarker?.remove();
    hereMarker = new maplibregl.Marker({ element: el }).setLngLat([lon, lat]).addTo(map);
  }
  const fly = (lat, lon, zoom, duration, report) => map.flyTo({ center: [lon, lat], zoom, offset: offset(report), duration: ms(duration) });
  startPlaces({
    bounds: norway,
    button: locateButton,
    go(to) {
      searched = to.name ? to : null;
      fly(to.lat, to.lon, to.zoom, 1800);
    },
    open: (lat, lon) => visit(lat, lon, POINT_ZOOM),
    showNorway() {
      searched = null;
      map.fitBounds(norway, { padding: room(), duration: ms(1200) });
    },
    here: markHere,
  });
  /** The form asks where the visitor is. The answer is the point, as if it had been clicked. */
  async function locateForForm() {
    try {
      const { lat, lon } = await findVisitor(norway);
      markHere(lat, lon);
      await visit(lat, lon, POINT_ZOOM);
    } catch (err) {
      tell("sopp-not-located", err.message);
    }
  }
  tools.hidden = false;

  // ── Points ──
  let answered = "", unknown = null, asking = null, lookingTimer = 0;
  const stopLooking = () => {
    clearTimeout(lookingTimer);
    if (status.textContent === LOOKING) say("");
  };
  const key = (lat, lon) => `${lat.toFixed(6)},${lon.toFixed(6)}`;
  /** Looks a point up and tells the island, which opens it. */
  async function answer(lat, lon) {
    asking?.abort();
    const { signal } = (asking = new AbortController());
    const reply = (text) => { if (!signal.aborted) tell("sopp-pick", text); };
    // Still a place, so a trip there can be saved, but nothing is known about it.
    const giveUp = () => { unknown = { lat, lon }; reply(`${key(lat, lon)},-1`); };
    answered = key(lat, lon);
    unknown = null;
    markPick(lat, lon); // at once, so a press is felt before the facts are here
    place = { lat, lon, name: "" };
    if (!forest || !view) { giveUp(); return; }
    // The facts about the last place stay up until the new ones are here, so say that it is working.
    clearTimeout(lookingTimer);
    lookingTimer = setTimeout(() => say(LOOKING), 400);
    try {
      reply(await forest.describe(Math.max(0, speciesIndex(view.species)), lat, lon, signal, reply));
    } catch (err) {
      if (signal.aborted) return;
      console.error(err);
      giveUp();
      say("Skogdataene for stedet kunne ikke lastes. Prøv igjen.");
    } finally {
      if (!signal.aborted) stopLooking();
    }
  }
  /** On a phone the report slides up over the map. Keeps the point in what is left of it. */
  function keepInView(lat, lon) {
    if (wide.matches) return;
    const { y } = map.project([lon, lat]), [top, bottom] = covered(true), margin = 48;
    if (y < top + margin || y > container.clientHeight - bottom - margin / 2) map.easeTo({ center: [lon, lat], offset: offset(true), duration: ms(300) });
  }
  async function open(lat, lon) {
    await answer(lat, lon);
    if (key(lat, lon) === answered) keepInView(lat, lon);
  }
  map.on("click", (e) => open(e.lngLat.lat, e.lngLat.lng));
  // The keyboard moves the map, and picks what is in the middle of it.
  map.getCanvas().addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const { lat, lng } = map.getCenter();
    open(lat, lng);
  });
  onForest = () => {
    showScene();
    if (unknown && root.hasAttribute("data-sopp-pick")) answer(unknown.lat, unknown.lon);
  };
  map.getCanvas().style.cursor = "crosshair";

  let pickMarker = null;
  /** Marks the open point. The marker is a button that takes it away again. */
  function markPick(lat, lon) {
    if (pickMarker) { pickMarker.setLngLat([lon, lat]); return; }
    const el = Object.assign(document.createElement("button"), { type: "button", className: "pick-pin", title: "Fjern valgt sted" });
    el.setAttribute("aria-label", "Fjern valgt sted");
    el.innerHTML = '<svg viewBox="0 0 30 40" aria-hidden="true"><path class="pick-pin__body" d="M15 39C12 31 2 25 2 14.500a13 13 0 0 1 26 0C28 25 18 31 15 39z"/><circle cx="15" cy="14.500" r="5"/><path class="pick-pin__cross" d="M10.500 10l9 9M19.500 10l-9 9"/></svg>';
    el.addEventListener("click", (e) => {
      e.stopPropagation(); // the map would open the point again
      const { lat, lng } = pickMarker.getLngLat();
      if (root.getAttribute("data-sopp-form") === "pointing") open(lat, lng); else clearPick();
    });
    pickMarker = new maplibregl.Marker({ element: el, anchor: "bottom" }).setLngLat([lon, lat]).addTo(map);
  }
  /** Asks the island to take the point away. One it has not heard of yet is only ours. */
  function clearPick() {
    const button = document.querySelector("[data-clear-pick]");
    if (button) button.click();
    else if (root.hasAttribute("data-sopp-pick")) root.removeAttribute("data-sopp-pick");
    else showPick();
  }
  /** Goes to a point and opens it. */
  async function visit(lat, lon, zoom) {
    const looked = answer(lat, lon); // the island makes room for the report first
    fly(lat, lon, Math.max(zoom, map.getZoom()), 1400, true);
    await looked;
  }
  async function showPick() {
    const pick = parsePick(root.getAttribute("data-sopp-pick"));
    if (!pick) {
      pickMarker?.remove();
      pickMarker = null;
      answered = "";
      unknown = null;
      asking?.abort();
      stopLooking();
      // The weather goes back to where the map is.
      told = "";
      settleSoon(0);
      return;
    }
    const { lat, lon, zoom, best } = pick;
    if (zoom) {
      // Seen from afar a patch is one big cell, so go to the best forest inside it.
      const [toLat, toLon] = best && forest ? await forest.refine(lat, lon, map.getZoom()).catch(() => [lat, lon]) : [lat, lon];
      await visit(toLat, toLon, zoom);
      return;
    }
    markPick(lat, lon);
    if (key(lat, lon) !== answered) open(lat, lon);
  }

  let spotMarkers = [];
  function showSpots() {
    for (const m of spotMarkers) m.remove();
    spotMarkers = parseSpots(root.getAttribute("data-sopp-spots")).map(({ lat, lon, found, name }) => {
      const el = Object.assign(document.createElement("button"), { type: "button", className: found ? "spot-pin spot-pin--find" : "spot-pin", title: name });
      el.setAttribute("aria-label", `${found ? "Funn" : "Bomtur"}: ${name}`);
      el.addEventListener("click", (e) => { e.stopPropagation(); open(lat, lon); });
      return new maplibregl.Marker({ element: el }).setLngLat([lon, lat]).addTo(map);
    });
  }

  listen({
    "data-sopp-view": showScene,
    "data-sopp-filter": () => { showLegend(); showScene(); },
    "data-sopp-spots": showSpots,
    "data-sopp-pick": showPick,
    "data-sopp-look": showLook,
    "data-sopp-locate": locateForForm,
  });
  addEventListener("storage", ({ key: name, newValue }) => { if (name === DIARY_KEY) tell("sopp-diary", newValue ?? ""); });
  showLayers();
  showLegend();
  showScene();
  showSpots();
  if (root.hasAttribute("data-sopp-pick")) showPick();
}

const container = typeof document === "undefined" ? null : document.getElementById("map");
if (container) {
  start(container, container.dataset.base).catch((err) => {
    console.error(err);
    const status = document.getElementById("map-status");
    status.textContent = "Kartet kunne ikke lastes. Tall og dagbok virker likevel.";
    status.hidden = false;
  });
}
