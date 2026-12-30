// The forest rasters: decoding, which cells the map shows, and what it says about them. No DOM in
// here, so verify.test.mjs runs all of it and compares the formulas with the Blood core.

/** Side of a raster tile, in cells. */
export const SIZE = 256;

// ── PNG ──────────────────────────────────────────────────────────────────────

/**
 * Decodes an 8-bit RGBA PNG without going through a canvas. The habitat images store a fourth
 * species in the alpha channel, and a canvas premultiplies alpha, which destroys the other three.
 */
export async function decodePng(buffer) {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  if (view.getUint32(0) !== 0x89504e47) throw new Error("not a PNG");
  let width = 0, height = 0;
  const idat = [];
  for (let p = 8; p < bytes.length;) {
    const len = view.getUint32(p);
    const type = String.fromCharCode(...bytes.subarray(p + 4, p + 8));
    const at = p + 8;
    if (type === "IHDR") {
      width = view.getUint32(at);
      height = view.getUint32(at + 4);
      const [depth, color, , , interlace] = bytes.subarray(at + 8, at + 13);
      if (depth !== 8 || color !== 6 || interlace !== 0) throw new Error("expected 8-bit RGBA");
    } else if (type === "IDAT") {
      idat.push(bytes.subarray(at, at + len));
    } else if (type === "IEND") break;
    p = at + len + 4;
  }
  const stream = new Blob(idat).stream().pipeThrough(new DecompressionStream("deflate"));
  const raw = new Uint8Array(await new Response(stream).arrayBuffer());
  return { width, height, data: unfilter(raw, width * 4, height) };
}

/** One loop per filter type: this is most of the time it takes to show a tile. */
function unfilter(raw, stride, height) {
  if (raw.length !== (stride + 1) * height) throw new Error("truncated PNG");
  const out = new Uint8Array(stride * height);
  const blank = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const at = y * (stride + 1);
    const src = raw.subarray(at + 1, at + 1 + stride);
    const row = out.subarray(y * stride, (y + 1) * stride);
    const up = y > 0 ? out.subarray((y - 1) * stride, y * stride) : blank;
    const filter = raw[at];
    if (filter === 0) row.set(src);
    else if (filter === 2) for (let x = 0; x < stride; x++) row[x] = src[x] + up[x];
    else {
      for (let x = 0; x < 4; x++) row[x] = src[x] + (filter === 1 ? 0 : filter === 3 ? up[x] >> 1 : up[x]);
      if (filter === 1) for (let x = 4; x < stride; x++) row[x] = src[x] + row[x - 4];
      else if (filter === 3) for (let x = 4; x < stride; x++) row[x] = src[x] + ((row[x - 4] + up[x]) >> 1);
      else {
        for (let x = 4; x < stride; x++) {
          const a = row[x - 4], b = up[x], c = up[x - 4];
          const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c);
          row[x] = src[x] + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c);
        }
      }
    }
  }
  return out;
}

/** Habitat archives hold four species each, in manifest order. */
export const habitatGroup = (species) => species >> 2;

// ── Which cells are shown ────────────────────────────────────────────────────

export const CUTOFF = 0.22; // poorer than this stays clear so the base map reads

/** What a habitat value is worth at best, before the season. */
const WORTH = Float64Array.from({ length: 256 }, (_, h) => Math.pow(h / 255, 1.35) * 1.12);

/** How far along the season is, 0..1. It levels off instead of clipping, so peak weeks still separate
 * good forest from the best. */
export const ripeness = (timing) => 1 - Math.exp(-0.95 * Math.max(0, timing));

/** Habitat × timing, 0..1. core/heatmap.blood owns this formula and the colours below. */
export const score = (habitat, timing) => Math.min(1, WORTH[habitat] * ripeness(timing));

/** Colour for a score, as [r, g, b, a]. */
function ramp(s) {
  if (s < CUTOFF) return [0, 0, 0, 0];
  const t = (s - CUTOFF) / (1 - CUTOFF);
  const [from, to, k] = t < 0.5
    ? [[234, 179, 8], [249, 115, 22], t * 2]
    : [[249, 115, 22], [220, 38, 38], (t - 0.5) * 2];
  return [...from.map((c, i) => Math.round(c + (to[i] - c) * k)), Math.round((0.32 + 0.56 * t) * 255)];
}

/** Colour for one habitat value (0..255) and timing index. */
export const heat = (habitat, timing) => ramp(score(habitat, timing));

/** `ramp` in steps too small to see, since every cell of a view can have a score of its own. */
const STEPS = 4095;
const COLOURS = Uint32Array.from({ length: STEPS + 1 }, (_, i) => {
  const [r, g, b, a] = ramp(Math.max(CUTOFF, i / STEPS));
  return r | g << 8 | b << 16 | a << 24;
});

/** `data-sopp-filter`, written by `Filter.encode_for_view` in core/filter.blood. */
export function parseRule(attr) {
  const n = (attr || "0,15,0,0,0,256,191,230,242,0,0,0,0").split(",").map(Number);
  return {
    minHabitat: n[0], classes: n[1], minBroadleaf: n[2], minSpruce: n[3], hideClearcut: n[4] === 1,
    trailBelow: n[5], floors: n.slice(6, 9), tier: n[9] ?? 0, relative: n[10] === 1, minPine: n[11] ?? 0, minDeciduous: n[12] ?? 0,
  };
}

/** Whether the rule asks for a kind of tree. Those are in an archive of their own, from NIBIO's SR16. */
export const needsTrees = (rule) => rule.minSpruce > 0 || rule.minPine > 0 || rule.minDeciduous > 0;

/** The same rule with other limits for the top 25, 10, 5 and 2 %, for ranking within the view. The first
 * three are outlined on the map. */
export const withFloors = (rule, floors) => ({ ...rule, floors: floors.slice(0, 3), minHabitat: rule.tier === 0 ? 0 : floors[rule.tier - 1] });

/** Where the top 25, 10, 5 and 2 % start, from how many cells there are of each habitat value. */
export function floorsOf(counts) {
  const total = counts.reduce((a, b) => a + b, 0);
  return [0.25, 0.1, 0.05, 0.02].map((share) => {
    let above = 0, h = 256;
    while (h > 1 && above + counts[h - 1] <= share * total) above += counts[--h];
    return Math.min(255, h);
  });
}

/** The same test as `Rule.admits` in core/filter.blood, one cell at a time. */
export function admits(rule, { habitat, moisture, broadleaf, mapped = false, spruce = 0, pine = 0, deciduous = 0, flag, trail }) {
  return flag !== 0 && habitat >= rule.minHabitat && broadleaf >= rule.minBroadleaf
    && ((rule.minBroadleaf > 0 && !mapped) || (spruce >= rule.minSpruce && pine >= rule.minPine && deciduous >= rule.minDeciduous))
    && !(rule.hideClearcut && flag === 128) && trail < rule.trailBelow && ((rule.classes >> Math.min(3, moisture)) & 1) === 1;
}

/**
 * Writes one 32-bit value per cell of a tile, 0 for cells that are not shown. What the value holds
 * depends on the style:
 *   zones   four bytes: 1 if shown, 1 if in the top 25, 10 and 5 %
 *   smooth  score (0..255) in the low half, 255 in the high half
 *   cells   the cell's colour
 * The first two are made for `blur`, which adds the lanes up without one spilling into the next.
 *
 * `season` is the ripeness at the corners of an n × n net over the tile, one value per moisture class.
 * It is drawn out in between, so the weather changes evenly across the tile and into the next.
 *
 * `trail` and `trees` are only read when the rule asks for them. Where `trees` is null, or SR16 is
 * blank, a rule for spruce, pine or broadleaves shows nothing, and edellauv goes by `site` alone.
 */
export function fuse({ habitat, channel, site, trail, trees = null }, { n, ripe }, rule, style, out) {
  const { minHabitat, classes, minBroadleaf, minSpruce, minPine, minDeciduous, hideClearcut, trailBelow, floors: [t25, t10, t5] } = rule;
  const near = trailBelow < 256 ? trail : null, byTree = needsTrees(rule);
  const blankPasses = minBroadleaf > 0;
  if (byTree && !trees && !blankPasses) { out.fill(0); return; }
  const mix = byTree ? trees : null; // pine, broadleaves, spruce, 255 if SR16 has a species
  const cells = new Uint32Array(site.buffer, site.byteOffset, out.length); // class, edellauv, unused, flag
  const bands = Uint32Array.from({ length: 256 }, (_, h) => 1 | (h >= t25) << 8 | (h >= t10) << 16 | (h >= t5) << 24);
  const step = SIZE / n, row = (n + 1) * 4, left = new Float64Array(4), rise = new Float64Array(4);
  for (let y = 0; y < SIZE; y++) {
    const j = Math.floor(y / step), v = (y + 0.5) / step - j;
    for (let i = 0; i < n; i++) {
      const k = j * row + i * 4;
      for (let c = 0; c < 4; c++) {
        left[c] = ripe[k + c] + (ripe[k + row + c] - ripe[k + c]) * v;
        rise[c] = ripe[k + 4 + c] + (ripe[k + row + 4 + c] - ripe[k + 4 + c]) * v - left[c];
      }
      for (let x = 0; x < step; x++) {
        const at = y * SIZE + i * step + x, s = cells[at], flag = s >>> 24, c = Math.min(3, s & 255);
        out[at] = 0;
        if (flag === 0 || !((classes >> c) & 1) || ((s >>> 8) & 255) < minBroadleaf
          || (hideClearcut && flag === 128) || (near !== null && near[at * 4] >= trailBelow)
          || (mix !== null && !(blankPasses && mix[at * 4 + 3] === 0)
            && (mix[at * 4] < minPine || mix[at * 4 + 1] < minDeciduous || mix[at * 4 + 2] < minSpruce))) continue;
        const h = habitat[at * 4 + channel];
        if (h < minHabitat) continue;
        const value = Math.min(1, WORTH[h] * (left[c] + rise[c] * ((x + 0.5) / step)));
        if (value < CUTOFF) continue;
        out[at] = style === "zones" ? bands[h] : style === "smooth" ? Math.round(value * 255) | 255 << 16 : COLOURS[Math.round(value * STEPS)];
      }
    }
  }
}

/** Cells borrowed from the tiles around, so that `blur` and the spline on the GPU see past the edge. */
export const PAD = 4;
export const PADDED = SIZE + 2 * PAD;

/**
 * A tile with `PAD` cells of its neighbours on each side. `around` has the nine tiles, row by row. A
 * neighbour that has not arrived is replaced by the closest cells of this one.
 */
export function pad(around, out) {
  const own = around[4];
  for (let y = 0; y < PADDED; y++) {
    const ty = y < PAD ? 0 : y < PAD + SIZE ? 1 : 2, sy = (y - PAD + SIZE) % SIZE, to = y * PADDED;
    const inside = Math.max(0, Math.min(SIZE - 1, y - PAD));
    const middle = around[ty * 3 + 1];
    const from = middle ? sy * SIZE : inside * SIZE;
    out.set((middle ?? own).subarray(from, from + SIZE), to + PAD);
    for (let k = 0; k < PAD; k++) {
      const west = around[ty * 3], east = around[ty * 3 + 2];
      out[to + k] = west ? west[sy * SIZE + SIZE - PAD + k] : out[to + PAD];
      out[to + PAD + SIZE + k] = east ? east[sy * SIZE + k] : out[to + PAD + SIZE - 1];
    }
  }
}

/** The sum of the weights in `blur`. 240 and not 256, so that a full byte lane cannot overflow. */
export const BLUR_SUM = 240;

/** Adds each cell to its neighbours two steps out: 1-4-6-4-1 along rows, 1-4-5-4-1 down columns. */
export function blur(src, width, height, out) {
  const tmp = new Uint32Array(width * (height + 4)); // two empty rows above and below
  for (let y = 0; y < height; y++) {
    const from = y * width, to = (y + 2) * width;
    let a = 0, b = 0, c = src[from], d = width > 1 ? src[from + 1] : 0;
    for (let x = 0; x < width; x++) {
      const e = x + 2 < width ? src[from + x + 2] : 0;
      tmp[to + x] = a + e + ((b + d) << 2) + (c << 2) + (c << 1);
      a = b; b = c; c = d; d = e;
    }
  }
  for (let i = 0, n = width * height; i < n; i++) {
    const c = tmp[i + 2 * width];
    out[i] = tmp[i] + tmp[i + 4 * width] + ((tmp[i + width] + tmp[i + 3 * width]) << 2) + (c << 2) + c;
  }
}

/** Two bytes per cell: how much of the surroundings is forest (0..240), and whether the cell is.
 * `flags` is 1 for forest. */
export function forestMask(flags, width, height) {
  const near = new Uint32Array(flags.length), out = new Uint8Array(flags.length * 2);
  blur(flags, width, height, near);
  for (let i = 0; i < flags.length; i++) { out[i * 2] = near[i]; out[i * 2 + 1] = flags[i] * 255; }
  return out;
}

// ── Answers for the island ───────────────────────────────────────────────────

export const percent = (x) => Math.round((x / 255) * 100);

/**
 * Everything known about cell `i` of a tile. See `parse_pick` in island/state.blood. `layers` are the
 * images of the tile, and `habitat` has null for species that have not been needed yet. The last four
 * are pine, broadleaves, spruce and whether SR16 has a species here, all -1 without `trees`.
 */
export function describePoint({ site, extra, terrain, trees, habitat }, i, speciesCount, lat, lon) {
  const at = `${lat.toFixed(6)},${lon.toFixed(6)}`, p = i * 4;
  if (!site || site[p + 3] === 0) return `${at},0`;
  const values = Array.from({ length: speciesCount }, (_, s) => {
    const image = habitat[habitatGroup(s)];
    return image ? percent(image[p + (s % 4)]) : -1;
  });
  return [
    at, site[p + 3] === 128 ? 2 : 1, Math.min(3, site[p]),
    extra[p] * 2, extra[p + 1] / 50, extra[p + 2] * 4, terrain[p] * 10, ((terrain[p + 1] * 2) / 255).toFixed(3), percent(terrain[p + 2]),
    ...values, ...(trees ? [percent(trees[p]), percent(trees[p + 1]), percent(trees[p + 2]), trees[p + 3] > 0 ? 1 : 0] : [-1, -1, -1, -1]),
  ].join(",");
}

const APART_M = 400;
const NUDGE = 2; // cells the reported point may be from the peak
const REACH_M = 400; // a patch is counted no further than this from its best cell
const CANDIDATES = 48;

/**
 * The best patches of what the map shows, best first, as `{ i, daa }` where `i` is the cell to walk
 * to. `cells` is what `fuse(…, "smooth")` wrote and `near` the same after `blur`: a cell scores by how
 * good its surroundings are, so one lucky cell does not beat a whole hillside. Seen from far away a
 * cell is hundreds of metres, and the distances grow with it.
 */
export function hotspots({ width, height, cell }, habitat, cells, near, count = 8) {
  const apart = Math.max(APART_M, 5 * cell), reach = Math.ceil(Math.max(REACH_M, 3 * cell) / cell);
  const block = Math.max(2, Math.round(apart / cell / 2));
  const peaks = [];
  for (let by = 0; by < height; by += block) {
    for (let bx = 0; bx < width; bx += block) {
      let best = 0, at = -1;
      for (let y = by; y < Math.min(by + block, height); y++) {
        for (let i = y * width + bx, end = y * width + Math.min(bx + block, width); i < end; i++) {
          const v = near[i] & 0xffff;
          if (v > best && cells[i] !== 0) { best = v; at = i; }
        }
      }
      if (at >= 0) peaks.push([best, at]);
    }
  }
  peaks.sort((a, b) => b[0] - a[0] || a[1] - b[1]);

  const claimed = new Set(), found = [];
  for (const [strength, peak] of peaks) {
    if (found.length === CANDIDATES) break;
    const col = peak % width, row = (peak - col) / width;
    if (claimed.has(peak) || found.some((f) => Math.hypot(f.col - col, f.row - row) * cell < apart + 2 * NUDGE * cell)) continue;
    // Connected forest nearly as good as the peak.
    const floor = habitat[peak] * 0.93;
    const patch = [peak];
    claimed.add(peak);
    for (let k = 0; k < patch.length; k++) {
      const i = patch[k], x = i % width, y = (i - x) / width;
      for (const [nx, ny] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
        const j = ny * width + nx;
        if (nx < 0 || ny < 0 || nx >= width || ny >= height || Math.hypot(nx - col, ny - row) > reach) continue;
        if (cells[j] === 0 || habitat[j] < floor || claimed.has(j)) continue;
        claimed.add(j);
        patch.push(j);
      }
    }
    // The point to walk to is the best cell close to the middle of it.
    let best = peak;
    for (const i of patch) {
      if (habitat[i] > habitat[best] && Math.hypot((i % width) - col, Math.floor(i / width) - row) <= NUDGE) best = i;
    }
    const daa = (patch.length * cell * cell) / 1000;
    found.push({ col, row, i: best, daa, rank: strength * Math.log(1 + Math.min(daa, 100)) });
  }
  return found.sort((a, b) => b.rank - a.rank).slice(0, count).map(({ i, daa }) => ({ i, daa }));
}
