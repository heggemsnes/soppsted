// Gestures and focus in the rail: what needs the pointer, the size of things, or the focus, which the
// island does not see. It only presses the island's own buttons, and tells it through `#sopp-sheet`
// where the sheet was let go of, so the island stays in charge.
import { detents, snap, speedOf, stretch } from "./sheet.js";

const root = document.documentElement;
const wide = matchMedia("(min-width: 960px)");
const island = () => document.querySelector(".sopp");
const inIsland = (selector) => island()?.querySelector(selector);

// ── The rail, folded away on a wide screen ───────────────────────────────────

const rail = document.getElementById("rail"), tab = document.getElementById("rail-tab");
function foldRail(folded) {
  document.body.classList.toggle("is-folded", folded);
  tab.setAttribute("aria-expanded", String(!folded));
  tab.setAttribute("aria-label", folded ? "Vis panelet" : "Skjul panelet");
  railFocus();
}
/** What is folded away must not take the focus. On a phone nothing is folded away. */
const railFocus = () => { rail.inert = wide.matches && document.body.classList.contains("is-folded"); };
tab.addEventListener("click", () => foldRail(!document.body.classList.contains("is-folded")));
wide.addEventListener("change", railFocus);

// ── The sheet on a phone ─────────────────────────────────────────────────────

// The island says how high the sheet is, and this file where that is. The sheet always has its full
// size and is only moved, with `--sheet-y`, so nothing in it is laid out again on the way.
const stage = document.getElementById("stage");
const sheet = () => inIsland(".sheet"), heightNow = () => sheet().dataset.sheet;
let watched = null, stops = null;
const sizes = new ResizeObserver(() => placeSheet());
const steps = new MutationObserver(() => {
  placeSheet();
  if (heightNow() !== "full") inIsland(".body").scrollTo({ top: 0, behavior: "smooth" });
});
function watchSheet() {
  if (sheet() === watched) return;
  sizes.disconnect();
  steps.disconnect();
  watched = sheet();
  if (!watched) return;
  sizes.observe(watched);
  steps.observe(watched, { attributeFilter: ["data-sheet", "data-show"] });
  placeSheet();
}
function measure() {
  const report = watched.dataset.show === "spot", box = watched.getBoundingClientRect();
  const safe = parseFloat(getComputedStyle(watched).paddingBottom), lowest = inIsland(report ? ".spot-acts" : ".dock").getBoundingClientRect();
  return detents({ room: document.querySelector(".app").clientHeight, full: box.height, head: Math.round(lowest.bottom - box.top + 8 + safe), report });
}
/** Shows `px` of the sheet. `--sh` lifts what is on the map with it, as far as half-way. */
function showSheet(px) {
  const veil = Math.min(1, Math.max(0, (px - stops.peek) / Math.max(1, stops.full - stops.peek))).toFixed(3);
  watched.style.setProperty("--sheet-y", `${stops.full - px}px`);
  stage.style.setProperty("--sh", `${Math.min(px, stops.peek)}px`);
  for (const el of [stage, inIsland(".scrim")]) el.style.setProperty("--veil", veil);
}
function placeSheet() {
  if (!watched || pull?.live) return; // the finger decides
  if (wide.matches) { stage.style.setProperty("--sh", "0px"); stage.style.setProperty("--veil", "0"); return; }
  stops = measure();
  showSheet(stops[heightNow()]);
}
wide.addEventListener("change", placeSheet);
addEventListener("resize", placeSheet);
document.fonts.ready.then(placeSheet);

function askFor(height) {
  const input = document.getElementById("sopp-sheet");
  input.value = height;
  input.dispatchEvent(new Event("change", { bubbles: true }));
}
/** From full height, down to where the map can be used. */
const lowerSheet = () => { if (!wide.matches && heightNow() === "full") askFor(root.hasAttribute("data-sopp-pick") ? "peek" : "compact"); };

/** Stops the click that the browser makes of a press which has already done its work. */
function swallowClick(until) {
  const stop = (click) => { if (click.isTrusted) click.stopImmediatePropagation(); };
  addEventListener("click", stop, { capture: true, once: true });
  until(() => removeEventListener("click", stop, { capture: true }));
}

const SLOP = 8; // px before a press is a drag
let pull = null, frame = 0;
const startPull = (e, y, x, inBody) => { pull = { x, y, inBody, samples: [[e.timeStamp, y]], live: false }; };
/** Follows the finger. True when the drag is the sheet's, and not a press, a scroll or a sideways move. */
function movePull(e, y, x) {
  const dx = Math.abs(x - pull.x), dy = Math.abs(y - pull.y);
  if (!pull.live) {
    if (Math.max(dx, dy) < SLOP) return false;
    if (dx > dy || (pull.inBody && heightNow() === "full" && y < pull.y)) { pull = null; return false; }
    // It may be caught on its way somewhere.
    stops = measure();
    // From where the slop ended, so a quick start leaves the sheet no further behind than a slow one.
    Object.assign(pull, { live: true, from: innerHeight - watched.getBoundingClientRect().top, y: pull.y + Math.sign(y - pull.y) * SLOP });
    document.body.classList.add("is-pulling");
    dragging = null;
  }
  pull.samples.push([e.timeStamp, y]);
  pull.shown = stretch(pull.from + pull.y - y, stops);
  frame ||= requestAnimationFrame(() => { frame = 0; if (pull?.live) showSheet(pull.shown); });
  return true;
}
function endPull(e, dropped = false) {
  const { live, shown, samples } = pull;
  pull = null;
  if (!live) return;
  cancelAnimationFrame(frame);
  frame = 0;
  showSheet(shown);
  watched.getBoundingClientRect(); // the way home starts here
  document.body.classList.remove("is-pulling");
  if (dropped) { placeSheet(); return; }
  const to = snap(shown, speedOf(samples, e.timeStamp), stops);
  if (to === heightNow()) placeSheet(); else askFor(to);
}

// The header takes any pointer, since it never scrolls (`touch-action` in styles.css).
addEventListener("pointerdown", (e) => {
  if (wide.matches || e.button !== 0 || !e.isPrimary || !e.target.closest(".sheet") || e.target.closest(".body")) return;
  startPull(e, e.clientY, e.clientX, false);
});
addEventListener("pointermove", (e) => {
  if (!pull || pull.inBody || !e.isPrimary) return;
  const before = pull.live;
  if (movePull(e, e.clientY, e.clientX) && !before) watched.setPointerCapture(e.pointerId);
});
addEventListener("pointerup", (e) => {
  if (!pull || pull.inBody || !e.isPrimary) return;
  if (pull.live) swallowClick((done) => setTimeout(done));
  endPull(e);
});
addEventListener("pointercancel", (e) => { if (pull && !pull.inBody && e.isPrimary) endPull(e, true); });

// The rest scrolls when the sheet is full, so there the browser must be told, touch by touch, that a
// pull from the top moves the sheet instead.
rail.addEventListener("touchstart", (e) => {
  const body = e.target.closest(".body");
  if (e.touches.length > 1) { if (pull?.inBody) endPull(e, true); return; }
  if (wide.matches || !body || e.target.closest("input[type=range]") || (heightNow() === "full" && body.scrollTop > 0)) return;
  startPull(e, e.touches[0].clientY, e.touches[0].clientX, true);
}, { passive: true });
rail.addEventListener("touchmove", (e) => {
  if (!pull?.inBody) return;
  const { clientX: x, clientY: y } = e.touches[0];
  // Once the browser has begun to scroll it cannot be stopped, so do not wait for the slop.
  const upright = Math.abs(y - pull.y) > Math.abs(x - pull.x) && (y > pull.y || heightNow() !== "full");
  if ((movePull(e, y, x) || upright) && e.cancelable) e.preventDefault();
}, { passive: false });
rail.addEventListener("touchend", (e) => { if (pull?.inBody) endPull(e); });
rail.addEventListener("touchcancel", (e) => { if (pull?.inBody) endPull(e, true); });

// Half-way up the lower part is below the screen. Bring it up for the wheel and the keyboard.
let wheeled = 0;
rail.addEventListener("wheel", (e) => {
  if (wide.matches || !e.target.closest(".sheet") || e.deltaY <= 0 || heightNow() === "full" || e.timeStamp - wheeled < 400) return;
  wheeled = e.timeStamp;
  askFor(heightNow() === "compact" ? "peek" : "full");
}, { passive: true });
rail.addEventListener("focusin", (e) => {
  if (!wide.matches && heightNow() === "peek" && e.target.matches(".body :focus-visible") && e.target.getBoundingClientRect().bottom > innerHeight) askFor("full");
});

// ── The season curve ─────────────────────────────────────────────────────────

/** A finger may be on its way up or down the sheet, so it must move sideways, or lift, to choose a day. */
let dragging = null, curveFrom = null;
function dragDay(e) {
  const box = dragging.querySelector("svg").getBoundingClientRect(), range = dragging.querySelector("input");
  const share = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)), day = String(Math.round(share * Number(range.max)));
  if (range.value === day) return;
  range.value = day;
  range.dispatchEvent(new Event("input", { bubbles: true }));
}
addEventListener("pointerdown", (e) => {
  const curve = e.target.closest(".curve");
  if (!curve || e.button !== 0) return;
  dragging = curve;
  curveFrom = e.pointerType === "touch" ? e.clientX : null;
  if (curveFrom !== null) return;
  curve.setPointerCapture(e.pointerId);
  dragDay(e);
});
addEventListener("pointermove", (e) => {
  if (!dragging || (curveFrom !== null && Math.abs(e.clientX - curveFrom) < SLOP)) return;
  curveFrom = null;
  dragDay(e);
});
addEventListener("pointerup", (e) => { if (dragging) dragDay(e); dragging = null; });
addEventListener("pointercancel", () => { dragging = null; });

// ── What folds out ───────────────────────────────────────────────────────────

const layers = document.getElementById("map-layers");
// On a phone there is only room for one of them.
layers.addEventListener("toggle", () => { if (layers.open) lowerSheet(); });
document.getElementById("places").addEventListener("focusin", lowerSheet);
const speciesOpen = () => inIsland("#art-button")?.getAttribute("aria-expanded") === "true";
addEventListener("pointerdown", (e) => {
  if (layers.open && !layers.contains(e.target)) {
    layers.open = false;
    // A press to put the menu away is not a press on the forest.
    if (e.target.closest("#map")) swallowClick((done) => setTimeout(() => addEventListener("pointerdown", done, { capture: true, once: true })));
  }
  if (speciesOpen() && !e.target.closest("#art-list, #art-button, .veil")) inIsland("#art-button").click();
});
addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || e.defaultPrevented) return;
  const dismiss = root.hasAttribute("data-sopp-form") && inIsland("[data-dismiss]");
  if (dismiss) dismiss.click();
  else if (speciesOpen()) { inIsland("#art-button").click(); inIsland("#art-button").focus(); }
  else if (layers.open) { layers.open = false; layers.querySelector("summary").focus(); }
  else if (root.hasAttribute("data-sopp-pick") && !e.target.closest("#places, select")) {
    inIsland("[data-clear-pick]")?.click();
    if (document.activeElement === document.body) document.querySelector("#map canvas")?.focus({ preventScroll: true });
  }
});
// A list of sixteen is quicker with the arrow keys.
addEventListener("keydown", (e) => {
  const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
  if (!step || !speciesOpen() || !e.target.closest("#art-list, #art-button")) return;
  e.preventDefault();
  const rows = [...inIsland("#art-list").querySelectorAll("button")], at = rows.indexOf(document.activeElement);
  rows[at < 0 ? rows.findIndex((b) => b.getAttribute("aria-pressed") === "true") : (at + step + rows.length) % rows.length].focus();
});

// ── The form ─────────────────────────────────────────────────────────────────

let cameFrom = null, before = null;
/** Everything but the form. Out of reach while it is open. */
const behind = () => [...document.querySelectorAll("#stage, #rail-tab, .rail__top, .skip"), ...[...(island()?.children ?? [])].filter((el) => !el.matches(".modal"))];
function showForm() {
  const now = root.getAttribute("data-sopp-form");
  if (now === before) return;
  if (before === null) cameFrom = document.activeElement;
  before = now;
  for (const el of behind()) el.inert = now === "open";
  if (now === "open") {
    const today = new Date();
    inIsland("#trip-date").max = [today.getFullYear(), today.getMonth() + 1, today.getDate()].map((n) => String(n).padStart(2, "0")).join("-");
    inIsland("#trip-dialog").focus();
  } else if (now === "pointing") {
    inIsland("[data-dismiss]").focus({ preventScroll: true });
  } else {
    (cameFrom?.isConnected && cameFrom !== document.body ? cameFrom : inIsland(".go"))?.focus({ preventScroll: true });
  }
}

// ── Following the island ─────────────────────────────────────────────────────

let page = "";
/** A new report or list starts at the top, and is never opened out of sight. */
function showPage() {
  const name = `${sheet()?.dataset.show}|${root.getAttribute("data-sopp-pick") ?? ""}`;
  if (name === page) return;
  page = name;
  inIsland(".body")?.scrollTo(0, 0);
  if (root.hasAttribute("data-sopp-pick") && root.getAttribute("data-sopp-form") !== "pointing") foldRail(false);
}
/** Taking the place out of the form takes the button that did it too. */
function keepFocus() {
  if (root.getAttribute("data-sopp-form") === "open" && document.activeElement === document.body) inIsland("#trip-dialog").focus();
}
new MutationObserver(() => { watchSheet(); showForm(); showPage(); keepFocus(); })
  .observe(root, { attributeFilter: ["data-sopp-view", "data-sopp-form", "data-sopp-pick"] });
watchSheet();
