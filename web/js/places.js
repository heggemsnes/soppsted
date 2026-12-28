// Getting around the country: well-known places, place-name search at Kartverket, the whole country
// and the visitor's own position. Kartverket is only contacted when something is typed, and the
// position never leaves the browser. The markup is static HTML from site/home.blood.

const SEARCH = "https://ws.geonorge.no/stedsnavn/v1/navn";
const WAIT_MS = 300;
const PLACE_ZOOM = 13;
/** The bookmark further out than this is the whole country. */
const COUNTRY_ZOOM = 8;

/** The service only matches whole names, so ask for everything that begins with the text. */
export const searchUrl = (text) => `${SEARCH}?${new URLSearchParams({ sok: `${text}*`, treffPerSide: 6, utkoordsys: 4258 })}`;

/** The municipality a place is in, or the county a municipality is in. */
const areaOf = (n) => (n.navneobjekttype === "Kommune" ? n.fylker?.map((f) => f.fylkesnavn) : n.kommuner?.map((k) => k.kommunenavn)) ?? [];

/** What to list from an answer: exact names first, otherwise in Kartverket's order. */
export function readPlaces(answer, text) {
  const wanted = text.trim().toLowerCase();
  return (answer.navn ?? []).filter((n) => n.representasjonspunkt).map((n) => ({
    name: n["skrivemåte"],
    detail: [n.navneobjekttype, ...areaOf(n)].filter(Boolean).join(", "),
    lat: n.representasjonspunkt.nord, lon: n.representasjonspunkt["øst"], zoom: PLACE_ZOOM,
  })).sort((a, b) => (b.name.toLowerCase() === wanted) - (a.name.toLowerCase() === wanted));
}

const POSITION_ERRORS = {
  1: "Nettleseren har ikke lov til å bruke posisjonen din. Tillat det i innstillingene, eller søk etter stedet.",
  2: "Fant ikke posisjonen din. Prøv igjen, eller søk etter stedet.",
  3: "Det tok for lang tid å finne posisjonen din. Prøv igjen.",
};

/** Where the visitor is, or an error with a message for them. */
export const findVisitor = ([west, south, east, north]) => new Promise((resolve, reject) => {
  const fail = (code) => reject(new Error(POSITION_ERRORS[code] ?? POSITION_ERRORS[2]));
  if (!navigator.geolocation) { fail(2); return; }
  navigator.geolocation.getCurrentPosition(({ coords: { latitude: lat, longitude: lon } }) => {
    if (lat >= south && lat <= north && lon >= west && lon <= east) resolve({ lat, lon });
    else reject(new Error("Du ser ut til å være utenfor Norge, og kartet dekker bare Norge."));
  }, ({ code }) => fail(code), { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 });
});

/** A typed position such as "59.98, 10.75" or "59,98 10,75", north first, or null. */
export function readPosition(text) {
  const number = String.raw`(\d{1,2}(?:[.,]\d+)?)\s*°?`;
  const found = text.trim().match(new RegExp(`^${number}\\s*N?\\s*[,;\\s]\\s*${number}\\s*[EØ]?$`, "i"));
  if (!found) return null;
  const [lat, lon] = found.slice(1).map((x) => Number(x.replace(",", ".")));
  return lat >= 57 && lat <= 72 && lon >= 4 && lon <= 32 ? { lat, lon } : null;
}

/**
 * `go({ name, lat, lon, zoom })` moves the map, `open(lat, lon)` opens the report on a typed position,
 * `here(lat, lon)` marks where the visitor is, and `button` asks for it.
 */
export function startPlaces({ go, open: openPoint, showNorway, here, bounds, button }) {
  const form = document.getElementById("places"), input = document.getElementById("place-input");
  const list = document.getElementById("place-list"), note = document.getElementById("place-note");
  const wellKnown = [...list.children].map((el) => {
    const [lon, lat, zoom] = el.dataset.at.split(",").map(Number);
    return { name: el.textContent, detail: "", lat, lon, zoom };
  });
  let shown = [], active = -1, timer = 0, running = null;
  const tellVisitor = (text) => { note.textContent = text; note.hidden = text === ""; };

  function highlight(i) {
    active = i;
    [...list.children].forEach((el, k) => el.setAttribute("aria-selected", String(k === i)));
    if (i < 0) { input.removeAttribute("aria-activedescendant"); return; }
    input.setAttribute("aria-activedescendant", list.children[i].id);
    list.children[i].scrollIntoView({ block: "nearest" });
  }
  function open(places) {
    shown = places;
    list.replaceChildren(...places.map(({ name, detail }, i) => {
      const el = document.createElement("li"), strong = document.createElement("strong"), small = document.createElement("span");
      el.id = `place-${i}`;
      el.setAttribute("role", "option");
      strong.textContent = name;
      small.textContent = detail;
      el.append(strong, ...(detail ? [small] : []));
      return el;
    }));
    list.hidden = places.length === 0;
    input.setAttribute("aria-expanded", String(!list.hidden));
    highlight(-1);
  }
  const close = () => open([]);
  function choose(place) {
    clearTimeout(timer);
    running?.abort();
    const country = place.zoom < COUNTRY_ZOOM;
    input.value = country ? "" : place.name;
    tellVisitor("");
    close();
    input.blur();
    country ? showNorway() : go(place);
  }

  async function search(text) {
    running?.abort();
    const controller = running = new AbortController();
    try {
      const res = await fetch(searchUrl(text), { signal: controller.signal });
      if (!res.ok) throw new Error(`place search: ${res.status}`);
      const places = readPlaces(await res.json(), text);
      if (controller.signal.aborted) return;
      tellVisitor(places.length === 0 ? `Ingen steder begynner på «${text}».` : "");
      if (document.activeElement === input) open(places); else shown = places;
    } catch (err) {
      if (controller.signal.aborted) return;
      console.warn(err);
      close();
      tellVisitor("Stedssøket svarte ikke. Prøv igjen om litt.");
    }
  }
  const lookUp = () => {
    clearTimeout(timer);
    running?.abort();
    tellVisitor("");
    const text = input.value.trim();
    if (text === "") open(wellKnown);
    else if (text.length < 2 || readPosition(text)) close();
    else timer = setTimeout(() => search(text), WAIT_MS);
  };

  input.addEventListener("input", lookUp);
  input.addEventListener("focus", () => { input.select(); if (input.value.trim() === "") open(wellKnown); });
  input.addEventListener("blur", close);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !list.hidden) { e.preventDefault(); close(); return; }
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    if (list.hidden) { lookUp(); return; }
    const step = e.key === "ArrowDown" ? 1 : -1;
    highlight(active < 0 && step < 0 ? shown.length - 1 : (active + step + shown.length) % shown.length);
  });
  // A press would take the focus from the field and close the list before the click arrives.
  list.addEventListener("pointerdown", (e) => e.preventDefault());
  list.addEventListener("click", (e) => {
    const i = [...list.children].indexOf(e.target.closest("li"));
    if (i >= 0) choose(shown[i]);
  });
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const position = readPosition(input.value);
    if (position) { clearTimeout(timer); tellVisitor(""); input.blur(); openPoint(position.lat, position.lon); return; }
    if (list.hidden && input.value.trim().length >= 2) { clearTimeout(timer); await search(input.value.trim()); }
    if (shown.length > 0) choose(shown[Math.max(0, active)]);
  });

  button.addEventListener("click", async () => {
    button.disabled = true;
    tellVisitor("Finner posisjonen din …");
    try {
      const { lat, lon } = await findVisitor(bounds);
      tellVisitor("");
      input.value = "";
      here(lat, lon);
      go({ name: "", lat, lon, zoom: PLACE_ZOOM });
    } catch (err) {
      tellVisitor(err.message);
    } finally {
      button.disabled = false;
    }
  });
}
