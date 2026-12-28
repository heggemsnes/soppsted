// Where the sheet on a phone rests, and where it goes when it is let go. Only numbers, so it can be
// tested without a page. Heights are how many pixels of the sheet are in sight, so up is more.

/** Half-way up. The map keeps the rest, which is never less than half unless the screen is tiny. */
const PEEK = 0.46;
const LIP = 48; // px of what is below the header that must show, so it is clear that there is more
/** A report has no lowest height of its own: let go of down here, it goes away. */
const REPORT_FLOOR = 172;
const FLICK = 0.35; // px per ms
const GIVE = 36; // px the sheet can be pulled past its ends
const RECENT_MS = 90;

/** How much of a map `room` px high the sheet covers at half height, when its header is `head` px. */
export const peekHeight = (room, head = 0) => Math.round(Math.min(Math.max(room * PEEK, head + LIP), Math.max(room / 2, head)));

/** The heights in `Sheet` in island/state.blood, lowest first. */
export function detents({ room, full, head, report }) {
  const peek = Math.min(full, peekHeight(room, head));
  return { compact: Math.min(report ? REPORT_FLOOR : head, peek), peek, full };
}

/** Where to go from `shown` at `speed` px per ms: a flick goes on to the next stop, otherwise the closest. */
export function snap(shown, speed, stops) {
  const names = Object.keys(stops);
  if (speed > FLICK) return names.find((n) => stops[n] > shown) ?? names.at(-1);
  if (speed < -FLICK) return names.reverse().find((n) => stops[n] < shown) ?? names.at(-1);
  return names.reduce((best, n) => (Math.abs(stops[n] - shown) < Math.abs(stops[best] - shown) ? n : best));
}

/** Follows the finger between the ends, and less and less beyond them. */
export function stretch(shown, { compact, full }) {
  const end = Math.min(full, Math.max(compact, shown)), over = shown - end;
  return end + Math.sign(over) * GIVE * (1 - Math.exp(-Math.abs(over) / (3 * GIVE)));
}

/** Speed upwards at the end of a drag, from `[ms, y]` samples. A finger that has stopped has none. */
export function speedOf(samples, now) {
  const recent = samples.filter(([t]) => now - t <= RECENT_MS);
  if (recent.length < 2) return 0;
  const [t0, y0] = recent[0], [t1, y1] = recent.at(-1);
  return t1 > t0 ? (y0 - y1) / (t1 - t0) : 0;
}
