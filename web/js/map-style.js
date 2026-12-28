// How the map looks under and over the mushrooms: base maps, roads and trails. No DOM except for the
// P sign, so the tests can run the rest.
import { FONT } from "./street-map.js";

const ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services";
const ESRI_NAMES = "Navn og veier: Esri, HERE, Garmin, © OpenStreetMap-bidragsytere";
const PHOTO = "Flyfoto: Esri, Vantor, Earthstar Geographics, GIS User Community";
// No source may stop at a shallower zoom than the heights, or MapLibre cannot place what is in it on
// the 3D terrain. OpenFreeMap stops at 14, where a height pixel is 5 m wide in Oslo.
const DEM = {
  type: "raster-dem", tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
  encoding: "terrarium", tileSize: 256, maxzoom: 14, attribution: "Høyder: Terrain Tiles (Mapzen, AWS)",
};
const raster = (url, maxzoom, attribution) => ({ type: "raster", tiles: [url], tileSize: 256, maxzoom, attribution });

/**
 * The deepest zoom with real photos everywhere in the country. Past it the servers answer with a "no
 * data" picture or 404, while MapLibre enlarges the last good tile. Around Oslo there is one level more.
 */
const PHOTOS_AT = {
  satellite: { url: `${ESRI}/World_Imagery/MapServer/tile/{z}/{y}/{x}`, zoom: 18 },
  sharp: { url: "https://clarity.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", zoom: 17 },
};
const SHARPER_BOUNDS = [10.32, 59.65, 11.24, 60.22];

/** Layers for each base map, bottom first. Those of "street" arrive when it is chosen. */
export const BASEMAPS = {
  street: [],
  topo: ["topo"],
  satellite: ["satellite", "satellite-oslo"],
  sharp: ["sharp", "sharp-oslo"],
  hybrid: ["satellite", "satellite-oslo", "roads", "places"],
  norway: ["norway"],
};

/** Base maps that draw their own roads and print the names of them. */
export const HAS_ROADS = ["street", "topo"];
export const PHOTOS = ["satellite", "sharp", "hybrid", "norway"];

/**
 * Empty layers that mark a place in the stack. From the bottom: base map, hillshade, heat,
 * [streets], roads and trails, [overlay], names. What is added later goes right below its mark.
 */
export const MARKS = { ground: "hillshade", heat: "mark-streets", streets: "mark-streets", overlay: "mark-overlay", names: "roads" };
const mark = (id) => ({ id, type: "background", layout: { visibility: "none" } });

/** MapLibre only requests tiles for visible layers, so Esri and AWS see nothing until chosen. */
export function mapStyle() {
  const layer = (id, visible, paint = {}) => ({ id, type: "raster", source: id, paint, layout: { visibility: visible ? "visible" : "none" } });
  const photos = {}, photoLayers = [];
  for (const [name, { url, zoom }] of Object.entries(PHOTOS_AT)) {
    photos[name] = raster(url, zoom, PHOTO);
    photos[`${name}-oslo`] = { ...raster(url, zoom + 1, PHOTO), bounds: SHARPER_BOUNDS };
    // A tile of 256 px is asked for half a zoom level before the map gets there.
    photoLayers.push(layer(name, false), { ...layer(`${name}-oslo`, false), minzoom: zoom - 0.5 });
  }
  return {
    version: 8,
    sources: {
      topo: raster("https://cache.kartverket.no/v1/wmts/1.0.0/topo/default/webmercator/{z}/{y}/{x}.png", 18, "© Kartverket"),
      ...photos,
      roads: raster(`${ESRI}/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}`, 18, ESRI_NAMES),
      places: raster(`${ESRI}/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}`, 18, ESRI_NAMES),
      // Two copies of the same tiles: MapLibre draws both badly if terrain and hillshade share one.
      "terrain-dem": DEM,
      "hillshade-dem": DEM,
    },
    layers: [
      layer("topo", true),
      ...photoLayers,
      {
        id: "hillshade", type: "hillshade", source: "hillshade-dem", layout: { visibility: "none" },
        paint: { "hillshade-exaggeration": 0.3, "hillshade-shadow-color": "#161618", "hillshade-highlight-color": "#fff8e6" },
      },
      mark(MARKS.streets),
      mark(MARKS.overlay),
      layer("roads", false, { "raster-opacity": 0.75 }),
      layer("places", false),
    ],
  };
}

/** Norge i bilder needs a personal key, which only ever goes to its own server. */
export const norwayPhotos = (token) => raster(
  "https://tilecache.norgeibilder.no/wmts/webmercator?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=Nibcache_web_mercator_EUREF89_v2&STYLE=default&FORMAT=image/jpgpng&TILEMATRIXSET=default028mm&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}"
    + `&token=${encodeURIComponent(token)}`,
  19, "© Norge i bilder (Kartverket, NIBIO, Statens vegvesen)",
);

/** Hosts the photo servers send the browser on to. The content policy must allow them as well. */
export const REDIRECT_HOSTS = ["https://wayback.maptiles.arcgis.com"];

const zoomed = (...stops) => ["interpolate", ["linear"], ["zoom"], ...stops];
const width = (...stops) => ["interpolate", ["exponential", 1.5], ["zoom"], ...stops];

const SOURCE_LAYER = "trails";

/** Roads and trails for the whole country, in the archive's one layer. */
export const trailSource = (base, file) => ({
  type: "vector", url: `pmtiles://${base}/${file}`, attribution: "© OpenStreetMap contributors (ODbL); Turrutebasen © Kartverket",
});

/**
 * Roads, paths and parking from trails.pmtiles, bottom first, thin from afar and clear up close.
 * `metadata.shownWith` names the buttons that show a layer. `metadata.roadName` marks names that
 * some base maps already print. `metadata.onTop` marks what other icons and names give way to.
 * `onPhoto` picks colours for photos, otherwise for a light map.
 */
export function trailLayers(source, onPhoto = true) {
  const only = (kind) => ["==", ["get", "k"], kind];
  const line = (id, kind, minzoom, paint, cap = "round") => ({
    id: `${source}-${id}`, type: "line", source, "source-layer": SOURCE_LAYER, minzoom, filter: only(kind), paint,
    metadata: { shownWith: [kind.startsWith("road") ? "roads" : "trails"] },
    layout: { "line-join": "round", "line-cap": cap },
  });
  const name = (id, kind, minzoom, size, paint) => ({
    id: `${source}-${id}`, type: "symbol", source, "source-layer": SOURCE_LAYER, minzoom, filter: ["all", only(kind), ["has", "n"]],
    metadata: { shownWith: [kind.startsWith("road") ? "roads" : "trails"], roadName: kind.startsWith("road") },
    layout: {
      "symbol-placement": "line", "symbol-spacing": 420, "text-field": ["get", "n"], "text-font": FONT, "text-size": size,
      "text-max-angle": 32, "text-padding": 6,
    },
    paint: { "text-opacity": zoomed(minzoom, 0, minzoom + 0.4, 1), "text-halo-width": 1.6, ...paint },
  });
  const parking = { source, "source-layer": SOURCE_LAYER, filter: only("parking"), metadata: { shownWith: ["roads", "trails"] } };
  const dark = "#161618";
  const ink = onPhoto ? { "text-color": "#fff", "text-halo-color": dark } : { "text-color": dark, "text-halo-color": "#fff" };
  return [
    line("track-casing", "track", 11, { "line-color": "#1d1d20", "line-opacity": 0.45, "line-width": width(11, 1.6, 15, 4.6, 19, 11) }),
    line("path-casing", "path", 11.5, { "line-color": onPhoto ? "#161618" : "#fff", "line-opacity": zoomed(11.5, 0.12, 14, 0.5), "line-width": width(11.5, 1.6, 15, 3.4, 19, 8) }),
    line("local-casing", "road_local", 11, { "line-color": "#262b30", "line-opacity": zoomed(11, 0, 11.6, 0.55, 14, 0.75), "line-width": width(11, 1.2, 13, 2.6, 15, 5.8, 19, 19) }),
    line("major-casing", "road_major", 0, { "line-color": "#3b2a10", "line-opacity": 0.85, "line-width": width(7, 1.6, 11, 3.6, 15, 9, 19, 26) }),
    line("track", "track", 11, { "line-color": onPhoto ? "#d9c7a6" : "#a98f63", "line-opacity": 0.95, "line-width": width(11, 0.7, 15, 2.6, 19, 7) }),
    line("path", "path", 11.5, { "line-color": onPhoto ? "#fffbea" : "#5d5348", "line-opacity": zoomed(11.5, 0.45, 14, 0.9), "line-width": width(11.5, 0.7, 15, 1.4, 19, 3.6), "line-dasharray": [2.4, 1.8] }, "butt"),
    line("local", "road_local", 11, { "line-color": "#f4f5f6", "line-opacity": zoomed(11, 0, 11.6, 0.9), "line-width": width(11, 0.5, 13, 1.4, 15, 3.8, 19, 15) }),
    line("major", "road_major", 0, { "line-color": "#ffd98c", "line-width": width(7, 0.8, 11, 2.1, 15, 6.4, 19, 21) }),
    line("marked-casing", "marked", 10, { "line-color": onPhoto ? "#23100c" : "#fff", "line-opacity": onPhoto ? 0.6 : 0.85, "line-width": width(10, 1.4, 15, 5.4, 19, 11) }),
    line("marked", "marked", 10, { "line-color": onPhoto ? "#ff5a3d" : "#dc3a1c", "line-width": width(10, 0.7, 15, 3, 19, 6.5) }),
    line("marked-dash", "marked", 13, { "line-color": "#fff", "line-width": width(13, 0.5, 15, 1, 19, 2.2), "line-dasharray": [3, 5] }, "butt"),
    name("local-name", "road_local", 14.5, zoomed(14.5, 11, 18, 14), ink),
    name("marked-name", "marked", 14, zoomed(14, 11, 18, 13.5), onPhoto ? { "text-color": "#ffe1da", "text-halo-color": "#5a160b" } : { "text-color": "#a92813", "text-halo-color": "#fff" }),
    name("major-name", "road_major", 12, zoomed(12, 11, 18, 15), ink),
    {
      ...parking, id: `${source}-parking-dot`, type: "circle", minzoom: 11, maxzoom: 12.75,
      paint: { "circle-radius": zoomed(11, 2.5, 12.75, 5), "circle-color": "#1a63d8", "circle-stroke-color": "#fff", "circle-stroke-width": 1.25 },
    },
    {
      ...parking, id: `${source}-parking`, type: "symbol", minzoom: 12.75, metadata: { ...parking.metadata, onTop: true },
      layout: {
        "icon-image": PARKING_ICON, "icon-size": zoomed(12.75, 0.65, 14, 0.85, 17, 1), "icon-allow-overlap": true,
        // The name waits until there is room for it, and gives way before the badge does.
        "text-field": ["step", ["zoom"], "", 13.75, ["coalesce", ["get", "n"], ""]], "text-font": FONT, "text-size": 12,
        "text-anchor": "top", "text-offset": [0, 1], "text-optional": true, "text-padding": 6,
      },
      paint: { "text-halo-width": 1.6, ...ink },
    },
  ];
}

export const PARKING_ICON = "sopp-parking";

/** The P sign, 22 px wide, drawn at twice the density of the screen or more. */
export function parkingIcon() {
  const pixelRatio = Math.max(2, Math.ceil(devicePixelRatio)), size = 22 * pixelRatio;
  const canvas = Object.assign(document.createElement("canvas"), { width: size, height: size }), c = canvas.getContext("2d");
  c.scale(pixelRatio, pixelRatio);
  for (const [inset, radius, colour] of [[0, 6, "#fff"], [1.75, 4.5, "#1a63d8"]]) {
    c.fillStyle = colour;
    c.beginPath();
    c.roundRect(inset, inset, 22 - 2 * inset, 22 - 2 * inset, radius);
    c.fill();
  }
  c.fillStyle = "#fff";
  c.font = '700 15px Archivo, sans-serif';
  c.textAlign = "center";
  // Centred on the letter itself, not on the line it stands on.
  const { actualBoundingBoxAscent: up, actualBoundingBoxDescent: down } = c.measureText("P");
  c.fillText("P", 11.3, 11 + (up - down) / 2);
  return [c.getImageData(0, 0, size, size), { pixelRatio }];
}
