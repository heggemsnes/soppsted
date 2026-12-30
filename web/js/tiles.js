// The forest as tiles: which ones are here, what they look like on the chosen day, and what they say
// about the view. No DOM in here. The browser reads tiles through png-worker.js, the tests from disk.
import { blend, metresPerPixel, project, unproject } from "./norway.js";
import {
  blur, describePoint, floorsOf, forestMask, fuse, habitatGroup, hotspots, needsTrees, pad, PADDED, parseRule, percent, ripeness, SIZE, withFloors,
} from "./rasters.js";

/** The zoom levels in the archives. */
export const MIN_Z = 5, MAX_Z = 11;
/** The conditions, as a multiple of an average in-season day, where the zones start to show and where they
 * glow fully. In-season days reach 4 less than 1 % of the time, so a good September week still has room to grow. */
const QUIET = 0.15, BUMPER = 4.0;
/** Where the top 25 and 5 % of all Norwegian forest start, whatever the map is ranked against. */
const [NATIONAL_25, , NATIONAL_5] = parseRule("").floors;
/** Fewer forest cells than this say nothing about a view. */
const ENOUGH_FOREST = 200;

const aborted = () => Object.assign(new Error("not needed any more"), { name: "AbortError" });

/** Keeps the most recently used entries. */
export class Recent {
  constructor(limit) { this.limit = limit; this.map = new Map(); }
  get(key) {
    const value = this.map.get(key);
    if (value !== undefined) { this.map.delete(key); this.map.set(key, value); }
    return value;
  }
  has(key) { return this.map.has(key); }
  /** Returns what had to go. */
  set(key, value) {
    this.map.delete(key);
    this.map.set(key, value);
    if (this.map.size <= this.limit) return undefined;
    const [oldest, gone] = this.map.entries().next().value;
    this.map.delete(oldest);
    return gone;
  }
}

/** Raster tiles by archive and position. `read(archive, z, x, y, signal)` fetches one. */
export class TileStore {
  constructor(read, limit = 360) {
    this.read = read;
    this.kept = new Recent(limit); // 256 KB each
    this.jobs = new Map();
    this.onTile = () => {};
  }

  /** The bytes, null if the archive has no such tile, or undefined if it is not here. */
  get(archive, z, x, y) { return this.kept.get(`${archive}/${z}/${x}/${y}`); }

  /** Several can wait for the same tile. It is given up when the last of them is. */
  load(archive, z, x, y, signal) {
    const key = `${archive}/${z}/${x}/${y}`, here = this.kept.get(key);
    if (here !== undefined) return Promise.resolve(here);
    if (signal?.aborted) return Promise.reject(aborted());
    let job = this.jobs.get(key);
    if (!job) {
      const controller = new AbortController();
      job = { waiting: 0, controller };
      job.done = this.read(archive, z, x, y, controller.signal).then((data) => {
        this.kept.set(key, data);
        this.onTile(archive, z, x, y);
        return data;
      }).finally(() => { if (this.jobs.get(key) === job) this.jobs.delete(key); });
      this.jobs.set(key, job);
    }
    job.waiting++;
    return new Promise((resolve, reject) => {
      const leave = () => {
        reject(aborted());
        if (--job.waiting === 0) { this.jobs.delete(key); job.controller.abort(); }
      };
      signal?.addEventListener("abort", leave, { once: true });
      job.done.then(resolve, reject).finally(() => signal?.removeEventListener("abort", leave));
    });
  }
}

/**
 * How strongly the zones glow, 0..1. It keeps climbing in good weeks, unlike `ripeness`, which has done most of
 * its climbing by a normal one: 0.5 gives 0.25, 1 gives 0.42, 1.5 gives 0.55, 2 gives 0.66 and 3 gives 0.84.
 */
export const intensity = (timing) => Math.min(1, Math.max(0, (timing - QUIET) / (BUMPER - QUIET)) ** 0.57);

/** Corners in the net the season is known at. A tile far out covers many weather cells, and they are
 * some 20 km apart, so this keeps the net at 10 km or finer. */
const netOf = (z) => (z === 5 ? 64 : z <= 7 ? 32 : z === 8 ? 16 : 8);

export class Forest {
  /** `archives` is `manifest.tiles.archives`. */
  constructor(store, manifest) {
    this.store = store;
    this.manifest = manifest;
    this.scene = null;
    this.weather = new Recent(400);
    this.fused = new Recent(120);
    this.flags = new Recent(120);
  }

  /** What to show: `{ species, run, day, grid, rule, look }`, or null for nothing. */
  show(scene) {
    this.scene = scene && { ...scene, stamp: `${scene.run}|${scene.species}|${scene.day}|${scene.look}|${JSON.stringify(scene.rule)}` };
  }

  habitatOf(species) { return this.manifest.tiles.archives.hab[habitatGroup(species)]; }

  /** The archives the map itself is drawn from. Trails, and the trees from SR16, are only fetched for
   * a rule that asks for them. An older manifest has no `trees`. */
  drawnFrom({ species, rule } = this.scene) {
    const { meta, terrain, trees } = this.manifest.tiles.archives;
    return [meta, this.habitatOf(species), ...(rule.trailBelow < 256 ? [terrain] : []), ...(trees && needsTrees(rule) ? [trees] : [])];
  }

  load(archives, tiles, signal) {
    return Promise.all(tiles.flatMap(([z, x, y]) => archives.map((a) => this.store.load(a, z, x, y, signal))));
  }

  /** How ripe the season is over a tile, in the shape `fuse` reads, and `timing`, the multiple of an
   * average in-season day behind it. That is the mean of the moisture classes, so no single one decides. */
  season(z, x, y, { grid, species, day } = this.scene) {
    const n = netOf(z), key = `${z}/${x}/${y}`;
    let shares = this.weather.get(key);
    if (!shares) {
      shares = [];
      for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) shares.push(blend(this.manifest.weather_cells, ...unproject(z, x + i / n, y + j / n)));
      this.weather.set(key, shares);
    }
    const ripe = new Float64Array(shares.length * 4), timing = new Float64Array(shares.length);
    shares.forEach((around, k) => {
      for (let c = 0; c < 4; c++) {
        let here = 0;
        for (const [cell, weight] of around) here += weight * grid.multiplier(cell, species, c, day);
        ripe[k * 4 + c] = ripeness(here);
        timing[k] += here / 4;
      }
    });
    return { n, ripe, timing };
  }

  /** One value per cell for the scene, or null if the tile is not here. */
  cells(z, x, y, look = this.scene.look) {
    const { species, rule, stamp } = this.scene, key = `${z}/${x}/${y}/${look}`, kept = this.fused.get(key);
    if (kept?.stamp === stamp) return kept;
    const layer = (a) => this.store.get(a, z, x, y), { meta, terrain, trees } = this.manifest.tiles.archives;
    if (!this.drawnFrom().every(layer)) return null;
    const season = this.season(z, x, y), values = kept?.values ?? new Uint32Array(SIZE * SIZE);
    fuse({ habitat: layer(this.habitatOf(species)), channel: species % 4, site: layer(meta), trail: layer(terrain), trees: layer(trees) }, season, rule, look, values);
    const entry = { stamp, values, season };
    this.fused.set(key, entry);
    return entry;
  }

  /** Eight neighbours and the tile itself, row by row. */
  around(z, x, y, pick) {
    return [-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx) => pick(z, x + dx, y + dy)));
  }

  /**
   * Which of the tile and its neighbours are here, as bits. A drawing is out of date when this
   * changes. 0 if the tile itself is missing or empty.
   */
  present(z, x, y) {
    const files = this.drawnFrom();
    const bits = this.around(z, x, y, (...at) => files.every((a) => this.store.get(a, ...at)));
    return bits[4] ? bits.reduce((sum, here, i) => sum | (here ? 1 << i : 0), 0) : 0;
  }

  /** What the GPU draws a tile from: the shown cells and the forest, both with some of the
   * neighbours. Only for tiles with `present` above 0. */
  picture(z, x, y) {
    const cells = PADDED * PADDED, own = this.cells(z, x, y);
    let field = new Uint32Array(cells);
    pad(this.around(z, x, y, (...at) => this.cells(...at)?.values ?? null), field);
    if (this.scene.look !== "cells") {
      const near = new Uint32Array(cells);
      blur(field, PADDED, PADDED, near);
      field = near;
    }
    const flags = new Uint32Array(cells);
    pad(this.around(z, x, y, (...at) => this.forestFlags(...at)), flags);
    return { field, forest: forestMask(flags, PADDED, PADDED), strength: this.strength(own.season) };
  }

  forestFlags(z, x, y) {
    const key = `${z}/${x}/${y}`;
    let flags = this.flags.get(key);
    if (flags) return flags;
    const site = this.store.get(this.manifest.tiles.archives.meta, z, x, y);
    if (!site) return null;
    flags = new Uint32Array(SIZE * SIZE);
    for (let i = 0; i < flags.length; i++) flags[i] = site[i * 4 + 3] === 0 ? 0 : 1;
    this.flags.set(key, flags);
    return flags;
  }

  /** How strongly the zones glow at each corner of the net, 0..1. */
  strength({ n, timing }) { return { n, values: Float32Array.from(timing, intensity) }; }

  // ── The view ──

  /** `{ z, west, north, east, south }` in tiles, for the part of a map view worth looking through. */
  window(zoom, [west, south, east, north]) {
    const z = dataZoom(zoom), n = 2 ** z, [x0, y0] = project(z, north, west), [x1, y1] = project(z, south, east);
    // Tilted, a map can see to the horizon. The middle is what matters.
    const reach = 3, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    return {
      z, west: Math.max(0, x0, cx - reach), east: Math.min(n, x1, cx + reach), north: Math.max(0, y0, cy - reach), south: Math.min(n, y1, cy + reach),
    };
  }

  tilesIn({ z, west, north, east, south }) {
    const out = [];
    for (let y = Math.floor(north); y < south; y++) for (let x = Math.floor(west); x < east; x++) out.push([z, x, y]);
    return out;
  }

  /** How many forest cells in the window there are of each habitat value. */
  counts(window) {
    const { species } = this.scene, channel = species % 4, counts = new Array(256).fill(0);
    this.eachRow(window, (at, i, length) => {
      const site = this.store.get(this.manifest.tiles.archives.meta, ...at), habitat = this.store.get(this.habitatOf(species), ...at);
      if (!site || !habitat) return;
      for (let k = i; k < i + length; k++) if (site[k * 4 + 3] !== 0) counts[habitat[k * 4 + channel]]++;
    });
    return counts;
  }

  /** The habitat values where the top 25, 10, 5 and 2 % of the forest in the window start, or null
   * where there is none. */
  floors(window) {
    const counts = this.counts(window);
    return counts.some((n) => n > 0) ? floorsOf(counts) : null;
  }

  /** `cells,pct25,pct5`: the forest cells in the window, and how many percent of them are in the top 25
   * and 5 % in Norway. Empty where there is too little forest to say. */
  coverage(window) {
    const counts = this.counts(window), from = (h) => counts.slice(h).reduce((a, b) => a + b, 0), total = from(0);
    if (total < ENOUGH_FOREST) return "";
    return [total, ...[NATIONAL_25, NATIONAL_5].map((h) => Math.round((from(h) / total) * 100))].join();
  }

  /** Calls `row(tile, first cell in it, length, column and row in the window)` for every run of cells. */
  eachRow(window, row) {
    const [left, top, right, bottom] = pixels(window);
    for (const [z, x, y] of this.tilesIn(window)) {
      const x0 = Math.max(left, x * SIZE), x1 = Math.min(right, (x + 1) * SIZE);
      if (x1 <= x0) continue;
      for (let py = Math.max(top, y * SIZE); py < Math.min(bottom, (y + 1) * SIZE); py++) {
        row([z, x, y], (py - y * SIZE) * SIZE + x0 - x * SIZE, x1 - x0, x0 - left, py - top);
      }
    }
  }

  /** The best patches in the window as `lat,lon,daa,habitat,trail_m` joined by `|`. */
  patches(window, count) {
    const [left, top, right, bottom] = pixels(window), width = right - left, height = bottom - top;
    if (width < 1 || height < 1) return "";
    const { species } = this.scene, channel = species % 4, { terrain } = this.manifest.tiles.archives;
    const cells = new Uint32Array(width * height), near = new Uint32Array(cells.length);
    const habitat = new Uint8Array(cells.length), trail = new Uint8Array(cells.length);
    this.eachRow(window, (at, i, length, col, row) => {
      const values = this.cells(...at, "smooth")?.values;
      if (!values) return;
      const worth = this.store.get(this.habitatOf(species), ...at), far = this.store.get(terrain, ...at), to = row * width + col;
      cells.set(values.subarray(i, i + length), to);
      for (let k = 0; k < length; k++) { habitat[to + k] = worth[(i + k) * 4 + channel]; trail[to + k] = far ? far[(i + k) * 4] : 255; }
    });
    blur(cells, width, height, near);
    const { z } = window, [lat] = unproject(z, 0, (top + bottom) / 2 / SIZE);
    return hotspots({ width, height, cell: metresPerPixel(z, lat) }, habitat, cells, near, count).map(({ i, daa }) => {
      const at = unproject(z, (left + (i % width) + 0.5) / SIZE, (top + Math.floor(i / width) + 0.5) / SIZE);
      return [at[0].toFixed(6), at[1].toFixed(6), Math.max(1, Math.round(daa)), percent(habitat[i]), trail[i] * 10].join(",");
    }).join("|");
  }

  // ── One point ──

  /**
   * What is known about a point, at full detail. Answers at once for the chosen species, and `again`
   * is called when the others are here. The report can do without the trees.
   */
  async describe(species, lat, lon, signal, again) {
    const { hab, meta, extra, terrain, trees } = this.manifest.tiles.archives, [at, i] = cellAt(MAX_Z, lat, lon);
    const text = () => {
      const [site, more, land] = [meta, extra, terrain].map((a) => this.store.get(a, ...at));
      return describePoint({ site: more && land ? site : null, extra: more, terrain: land, trees: this.store.get(trees, ...at), habitat: hab.map((a) => this.store.get(a, ...at)) }, i, this.manifest.species.length, lat, lon);
    };
    const mix = trees ? this.load([trees], [at], signal).catch(() => {}) : null;
    await this.load([meta, extra, terrain, this.habitatOf(species)], [at], signal);
    await mix;
    const first = text();
    if (!first.endsWith(",0") || first.split(",").length > 3) this.load(hab, [at], signal).then(() => again(text()), () => {});
    return first;
  }

  /** The best cell that is shown inside a cell of the zoom the map is at. A patch found from far out
   * is one big cell, and most of it can be water. */
  async refine(lat, lon, zoom, signal) {
    const z = dataZoom(zoom);
    if (z === MAX_Z) return [lat, lon];
    const [[, x, y], i] = cellAt(z, lat, lon), side = 2 ** (MAX_Z - z);
    const left = (x * SIZE + (i % SIZE)) * side, top = (y * SIZE + Math.floor(i / SIZE)) * side;
    const at = [MAX_Z, Math.floor(left / SIZE), Math.floor(top / SIZE)]; // big cells never straddle two tiles
    await this.load(this.drawnFrom(), [at], signal);
    const values = this.cells(...at, "smooth")?.values;
    let best = 0, found = null;
    for (let py = top; values && py < top + side; py++) for (let px = left; px < left + side; px++) {
      const value = values[(py % SIZE) * SIZE + (px % SIZE)];
      if (value > best) { best = value; found = unproject(MAX_Z, (px + 0.5) / SIZE, (py + 0.5) / SIZE); }
    }
    return found ?? [lat, lon];
  }
}

/** The zoom in the archives whose cells come closest to two screen pixels. */
export const dataZoom = (mapZoom) => Math.max(MIN_Z, Math.min(MAX_Z, Math.round(mapZoom)));

/** The tile a position is in, and which cell of it. */
export function cellAt(z, lat, lon) {
  const [x, y] = project(z, lat, lon), side = (v) => Math.floor((v - Math.floor(v)) * SIZE);
  return [[z, Math.floor(x), Math.floor(y)], side(y) * SIZE + side(x)];
}

/** A window's edges in whole cells. */
const pixels = ({ west, north, east, south }) => [Math.floor(west * SIZE), Math.floor(north * SIZE), Math.ceil(east * SIZE), Math.ceil(south * SIZE)];

/** The rule for `data-sopp-filter`, ranked within the view if it asks for that and `floors` are known. */
export function ruleFor(attr, floors) {
  const rule = parseRule(attr);
  return rule.relative && floors ? withFloors(rule, floors) : rule;
}
