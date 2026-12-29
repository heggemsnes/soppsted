// The national data: the manifest, the weather grids, and which weather counts where. No DOM in here.
// core/national.blood owns the formats and formulas; verify.test.mjs compares the two.

export const CLASSES = 4;
const MAGIC = 0x47544353; // "SCTG"
const HEADER = 24;
const WEATHER = 8; // bytes of weather per cell and day
const MULT_SCALE = 40;
const BLEND_CELLS = 6;
const KM_PER_DEGREE = 111.2;
const RAD = Math.PI / 180;

// ── The manifest ─────────────────────────────────────────────────────────────

/** Nothing under `base` changes name, so ask whether the manifest is new each time. */
async function fetchManifest(url, ms) {
  const res = await fetch(url, { cache: "no-cache", signal: AbortSignal.timeout(ms) });
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const text = await res.text();
  return { text, manifest: JSON.parse(text) };
}

/**
 * The manifest as text and as an object. The forecast changes daily without the site being rebuilt,
 * so the live one goes first, and the copy on this site is for when it cannot be reached.
 */
export async function loadManifest(base, copy) {
  try {
    return await fetchManifest(`${base}/norway_manifest.json`, 8000);
  } catch (err) {
    console.warn("the live manifest is not available, using the copy", err);
    return fetchManifest(copy, 20000);
  }
}

/** The file and the dates of a run: a year, such as "2026", or one of the timelines, such as "live_9d". */
export const runOf = (manifest, run) => manifest.daily_seasons?.[run] ?? manifest.timelines[run];

/** The address changes with every export, so a cache can never pair new dates with an old forecast. */
export const timingUrl = (manifest, run) =>
  `${manifest.base_url}/${runOf(manifest, run).file}?v=${encodeURIComponent(manifest.generated_at)}`;

// ── The grids ────────────────────────────────────────────────────────────────

/** One run in every weather cell. Refuses a file that is not the one the manifest describes. */
export function parseGrid(buffer, manifest, run) {
  const view = new DataView(buffer), bytes = new Uint8Array(buffer);
  const head = (i) => view.getUint32(i * 4, true);
  if (bytes.length < HEADER || head(0) !== MAGIC || head(1) !== 1) throw new Error("not a timing grid");
  const cells = head(2), species = head(3), days = head(5);
  if (head(4) !== CLASSES || cells !== manifest.weather_cells.id.length || species !== manifest.species.length
    || days !== runOf(manifest, run).dates.length || bytes.length !== HEADER + cells * days * (species * CLASSES + WEATHER)) {
    throw new Error(`the timing grid for ${run} does not fit the manifest`);
  }
  const curves = species * CLASSES * days;
  return {
    cells, species, days,
    /** The conditions against an average day of the species' season in that cell, which is 1. */
    multiplier: (cell, sp, cls, day) => bytes[HEADER + ((cell * species + sp) * CLASSES + cls) * days + day] / MULT_SCALE,
    /** Everything about one cell, as `Series.encode` in the core writes it, without the run. */
    slice(cell) {
      const first = HEADER + cell * curves, second = HEADER + cells * curves + cell * days * WEATHER;
      return `${cell}=${hex(bytes.subarray(first, first + curves))}${hex(bytes.subarray(second, second + days * WEATHER))}`;
    },
  };
}

const HEX = Array.from({ length: 256 }, (_, i) => i.toString(16).padStart(2, "0"));
const hex = (bytes) => Array.from(bytes, (b) => HEX[b]).join("");

// ── Which weather counts where ───────────────────────────────────────────────

/** Squared distance in km on a flat map around `lat`. Ranks what is within a few hundred km right. */
function squareKm(cells, i, lat, lon, shrink) {
  const north = (cells.lat[i] - lat) * KM_PER_DEGREE, east = (cells.lon[i] - lon) * KM_PER_DEGREE * shrink;
  return north * north + east * east;
}

export function nearestCell(cells, lat, lon) {
  const shrink = Math.cos(lat * RAD);
  let best = 0, least = Infinity;
  for (let i = 0; i < cells.lat.length; i++) {
    const d = squareKm(cells, i, lat, lon, shrink);
    if (d < least) { least = d; best = i; }
  }
  return best;
}

/**
 * The cells around a position and how much each counts, as `[cell, weight]`, adding up to 1. Weather
 * is known at 626 points. With the closest one alone, the map would jump at the lines halfway between
 * them, so it fades from one to the next. At a cell only that cell counts.
 */
export function blend(cells, lat, lon) {
  const shrink = Math.cos(lat * RAD), near = [];
  for (let i = 0; i < cells.lat.length; i++) {
    const d = squareKm(cells, i, lat, lon, shrink);
    if (near.length > BLEND_CELLS) {
      if (d >= near[BLEND_CELLS][1]) continue;
      near.pop();
    }
    let k = near.length;
    while (k > 0 && d < near[k - 1][1]) k--;
    near.splice(k, 0, [i, d]);
  }
  if (near.length <= BLEND_CELLS || near[0][1] < 1e-9) return near.slice(0, 1).map(([cell]) => [cell, 1]);
  const reach = Math.sqrt(near[BLEND_CELLS][1]);
  const shares = near.slice(0, BLEND_CELLS).map(([cell, d]) => [cell, (1 / Math.sqrt(d) - 1 / reach) ** 2]);
  const total = shares.reduce((sum, [, w]) => sum + w, 0);
  return total > 0 ? shares.map(([cell, w]) => [cell, w / total]) : [[near[0][0], 1]];
}

// ── Web map tiles ────────────────────────────────────────────────────────────

/** Fractional tile column and row of a position at zoom `z`. */
export function project(z, lat, lon) {
  const n = 2 ** z;
  return [((lon + 180) / 360) * n, ((1 - Math.asinh(Math.tan(lat * RAD)) / Math.PI) / 2) * n];
}

/** [lat, lon] of a fractional tile column and row. */
export function unproject(z, x, y) {
  const n = 2 ** z;
  return [Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / n))) / RAD, (x / n) * 360 - 180];
}

/** Metres on the ground per pixel in a tile of 256. */
export const metresPerPixel = (z, lat) => (40075016.686 * Math.cos(lat * RAD)) / (256 * 2 ** z);

export function kmBetween([lat1, lon1], [lat2, lon2]) {
  return Math.hypot((lat1 - lat2) * KM_PER_DEGREE, (lon1 - lon2) * KM_PER_DEGREE * Math.cos(lat2 * RAD));
}
