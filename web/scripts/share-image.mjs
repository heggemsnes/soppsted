// Draws what Facebook and others show for a link: real contour lines and real kantarell forest in
// Oslomarka, from the national archives. Writes a page of 1200 × 630 px to take a picture of:
//   bun web/scripts/share-image.mjs /tmp/share/index.html
import { cellAt } from "../js/tiles.js";
import { decodePng } from "../js/rasters.js";
import { PMTiles } from "../js/vendor/pmtiles.js";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

const out = process.argv[2], EXPORT = join(import.meta.dir, "../../outputs/norway");
const [Z, LAT, LON] = [10, 60.18, 10.2], COLS = 3, ROWS = 2, SIZE = 256, W = COLS * SIZE, H = ROWS * SIZE;
const [[, X, Y]] = cellAt(Z, LAT, LON);

async function field(file, channel) {
  const blob = Bun.file(join(EXPORT, file)), values = new Float64Array(W * H);
  const archive = new PMTiles({ getKey: () => file, getBytes: async (at, n) => ({ data: await blob.slice(at, at + n).arrayBuffer() }) });
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const tile = await archive.getZxy(Z, X + c, Y + r);
    if (!tile) continue;
    const { data } = await decodePng(tile.data);
    for (let i = 0; i < SIZE * SIZE; i++) values[(r * SIZE + Math.floor(i / SIZE)) * W + c * SIZE + (i % SIZE)] = data[i * 4 + channel];
  }
  return values;
}
/** Averages over a square of `2 * reach + 1` cells, twice, which comes close to a bell curve. */
function smooth(values, reach) {
  for (let pass = 0; pass < 2; pass++) for (const [step, line, n, lines] of [[1, W, W, H], [W, 1, H, W]]) {
    const next = new Float64Array(values.length);
    for (let l = 0; l < lines; l++) for (let i = 0; i < n; i++) {
      let sum = 0, count = 0;
      for (let k = Math.max(0, i - reach); k <= Math.min(n - 1, i + reach); k++) { sum += values[l * line + k * step]; count++; }
      next[l * line + i * step] = sum / count;
    }
    values = next;
  }
  return values;
}
/** Lines where the field crosses `level`, joined end to end into one path. */
function outline(values, level) {
  const next = new Map(), at = (x, y) => values[y * W + x] - level;
  const cross = (x1, y1, x2, y2) => { const a = at(x1, y1), b = at(x2, y2), t = a / (a - b); return `${(x1 + (x2 - x1) * t).toFixed(3)} ${(y1 + (y2 - y1) * t).toFixed(3)}`; };
  for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
    const corners = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]], signs = corners.map(([a, b]) => at(a, b) >= 0), starts = [], ends = [];
    for (let k = 0; k < 4; k++) {
      const n = (k + 1) % 4;
      if (signs[k] !== signs[n]) (signs[k] ? starts : ends).push(cross(...(signs[k] ? [...corners[k], ...corners[n]] : [...corners[n], ...corners[k]])));
    }
    starts.forEach((s, i) => next.set(s, ends[i]));
  }
  const short = (p) => p.replace(/(\.\d)\d+/g, "$1"); // exact while joining, so no two crossings are mixed up
  let path = "";
  const heads = new Set(next.keys());
  for (const v of next.values()) heads.delete(v);
  for (const first of [...heads, ...next.keys()]) {
    if (!next.has(first)) continue;
    let p = first, line = `M${short(p)}`, n = 0;
    while (next.has(p)) { const q = next.get(p); next.delete(p); p = q; line += `L${short(p)}`; n++; }
    if (n > 14) path += line;
  }
  return path;
}

// Heights are only known in forest, so lakes and fields take theirs from what is around them.
const raw = await field("site_extra.pmtiles", 2), known = raw.map((h) => (h > 0 ? 1 : 0));
const [sums, counts] = [smooth(raw, 4), smooth(known, 4)], [far, farCounts] = [smooth(raw, 22), smooth(known, 22)];
const height = sums.map((h, i) => (counts[i] > 0.02 ? h / counts[i] : far[i] / Math.max(farCounts[i], 1e-6)));
const worth = await field("hab_group0.pmtiles", 0);
const share = (floor) => smooth(worth.map((h) => (h >= floor ? 1 : 0)), 5);
const top = Math.max(...height), lines = [];
for (let h = 10; h < top; h += 10) lines.push(`<path d="${outline(height, h)}" stroke-width="${h % 50 === 0 ? 1 : 0.5}"/>`); // 40 m apart
const zones = [[191, "#eab04a", 0.34], [230, "#d95f1a", 0.42], [242, "#c82c18", 0.55]].map(([floor, colour, body]) => `<path d="${outline(share(floor), 0.42)}" fill="${colour}" fill-opacity="${body}" stroke="${colour}" stroke-width="0.9"/>`);
const font = (file) => readFileSync(join(import.meta.dir, "../public/fonts", file)).toString("base64");
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, `<!doctype html><html lang="nb"><meta charset="utf-8"><title>Soppsted</title><style>
@font-face{font-family:Archivo;font-weight:400 800;src:url(data:font/woff2;base64,${font("archivo-latin-wght-normal.woff2")})}
*{margin:0;box-sizing:border-box}
body{position:relative;width:1200px;height:630px;overflow:hidden;background:#e8e6e0;color:#161618;font-family:Archivo}
.map{position:absolute;inset:0;width:1200px;height:630px;-webkit-mask:linear-gradient(100deg,#0000 40%,#000 68%)}
.map .c{fill:none;stroke:#a39e92}
.text{position:absolute;left:72px;top:0;bottom:0;width:690px;display:flex;flex-direction:column;justify-content:center}
svg.t{width:112px;height:112px;margin-left:-6px}
h1{margin-top:26px;font-size:112px;font-weight:700;letter-spacing:-.045em;line-height:1}
h2{margin-top:14px;font-size:44px;font-weight:600;letter-spacing:-.025em;line-height:1.12;text-wrap:balance}
p{margin-top:30px;font-size:25px;font-weight:500;color:#45454a}
</style><svg class="map" viewBox="0 0 ${W} ${(W * 630) / 1200}" preserveAspectRatio="xMidYMid slice"><g class="c">${lines.join("")}</g>${zones.join("")}</svg>
<div class="text"><svg class="t" viewBox="0 0 40 40"><path d="M2 18C2 9.8 9.6 5 20 5s18 4.800 18 13v2.500H2zM15 20.500h10V38H15z" fill="#dc3a1c"/></svg>
<h1>Soppsted</h1><h2>Åpent soppkart for hele Norge</h2><p>16 matsopper · åpne norske kartdata · 100 % privat dagbok</p></div></html>`);
