// Turns OpenFreeMap's Liberty style into the "Kart" base map. The style and its icons are served
// from this site (vendor/openfreemap), and names are drawn with the page's own font, so the only
// thing fetched from OpenFreeMap is the map tiles. No DOM, so the tests can run all of it.

/** MapLibre finds the newest tiles through this address. The tiles are on the same host. */
export const STREET_SOURCE = { type: "vector", url: "https://tiles.openfreemap.org/planet" };

/** MapLibre reads the weight from the first name and draws with the first font that exists. */
export const FONT = ["Semibold", "Archivo"];
const FONT_LIGHT = ["Medium", "Archivo"];

// The 3D houses would stand on top of the zones, and the rest is for low zoom or the USA.
const DROPPED = /^(natural_earth|building-3d|highway-shield-us-interstate|road_shield_us)$/;

const NAME = ["coalesce", ["get", "name:no"], ["get", "name:latin"], ["get", "name"]];

// The zones are yellow, orange and red. Liberty's roads are too, so roads turn white and blue-grey.
const COLOURS = [
  [/^background$/, { "background-color": "#f6f5f1" }],
  [/^landuse_residential$/, { "fill-color": "#eceae6", "fill-opacity": 0.8 }],
  [/^landcover_wood$/, { "fill-color": "#c4e3c1", "fill-opacity": 0.75 }],
  [/^landcover_grass$/, { "fill-color": "#d5ebc9", "fill-opacity": 0.7 }],
  [/^park$/, { "fill-color": "#c9e8c5", "fill-opacity": 0.45, "fill-outline-color": "#9fcf9d" }],
  [/^landcover_wetland$/, { "fill-opacity": 0.5 }],
  [/^water$/, { "fill-color": "#9bd0ea" }],
  [/^waterway_(tunnel|river|other)$/, { "line-color": "#86c1e0" }],
  [/^building$/, { "fill-color": "#e2dfd9", "fill-outline-color": "#cbc7bf" }],
  [/(motorway|trunk_primary)(_link)?_casing$/, { "line-color": "#6e87a6" }],
  [/(motorway|trunk_primary)(_link)?$/, { "line-color": "#a9bdd6" }],
  [/(secondary_tertiary|_link)_casing$/, { "line-color": "#9aa9bb" }],
  [/(secondary_tertiary|_link)$/, { "line-color": "#dbe4ef" }],
  [/(minor|street|service_track)_casing$/, { "line-color": "#b9c1ca" }],
  [/path_pedestrian$/, { "line-color": "#948d80" }],
  [/^highway-name-/, { "text-color": "#3f4b57", "text-halo-color": "#fff", "text-halo-width": 1.6, "text-halo-blur": 0 }],
  [/^water(way_line|_name_\w+)_label$/, { "text-color": "#1f6488", "text-halo-color": "#e9f5fb", "text-halo-width": 1.4 }],
  [/^poi_/, { "text-color": "#57575c", "text-halo-width": 1.4, "text-halo-blur": 0 }],
  [/^label_/, { "text-color": "#161618", "text-halo-color": "#fff", "text-halo-width": 1.8, "text-halo-blur": 0 }],
];

const LAYOUT = [
  [/^label_(other|village)$/, { "text-font": FONT, "text-transform": "none", "text-letter-spacing": 0, "text-size": ["interpolate", ["linear"], ["zoom"], 8, 10.5, 12, 12.5, 15, 14] }],
  [/^water(way_line|_name_\w+)_label$/, { "text-font": FONT_LIGHT, "text-letter-spacing": 0.05, "text-size": ["interpolate", ["linear"], ["zoom"], 8, 11, 14, 13] }],
];

/** Layers for paths and forest roads start with this. Our own trails replace them when shown. */
export const PATHS = "street-paths-";
const PATH_CLASSES = ["match", ["get", "class"], ["path", "track"], true, false];

/** One layer, or two where it mixes forest paths with streets, so that they can be shown apart. */
function apart(layer) {
  if (layer.id === "highway-name-path") return [{ ...layer, id: `${PATHS}${layer.id}` }];
  const id = `street-${layer.id}`;
  if (!/path_pedestrian|service_track/.test(layer.id)) return [{ ...layer, id }];
  return [
    { ...layer, id, filter: ["all", layer.filter, ["!", PATH_CLASSES]] },
    { ...layer, id: `${PATHS}${layer.id}`, filter: ["all", layer.filter, PATH_CLASSES] },
  ];
}

/**
 * The layers of the base map, bottom first, with the slot each belongs in:
 * `ground` goes under the mushroom zones, `streets` over them, and `names` over everything.
 * `icons` are the names in the sprite. Places such as gates have none.
 */
export function streetLayers(style, source, icons) {
  return style.layers.filter((l) => !DROPPED.test(l.id)).flatMap((layer) => {
    const symbol = layer.type === "symbol";
    const out = { ...layer, layout: { ...layer.layout, visibility: "none" }, paint: { ...layer.paint } };
    if (layer.source) out.source = source;
    if (layer.id === "building") delete out.maxzoom; // the 3D houses took over there
    if (layer.id === "poi_transit") out.minzoom = 15; // one icon per bus stop
    if (layer["source-layer"] === "poi") {
      const icon = layer.layout["icon-image"];
      out.layout["icon-image"] = ["case", ["in", icon, ["literal", icons]], icon, ""];
      out.filter = ["all", layer.filter, ["!=", ["get", "class"], "parking"]]; // we have our own P signs
    }
    if (layer.layout?.["text-field"]) {
      out.layout["text-font"] = FONT_LIGHT;
      if (JSON.stringify(layer.layout["text-field"]).includes("name")) out.layout["text-field"] = NAME;
      if (/^label_(town|city|country|state)/.test(layer.id)) out.layout["text-font"] = FONT;
    }
    for (const [ids, paint] of COLOURS) if (ids.test(layer.id)) { Object.assign(out.paint, paint); break; }
    for (const [ids, layout] of LAYOUT) if (ids.test(layer.id)) Object.assign(out.layout, layout);
    const over = layer.type === "line" && ["transportation", "boundary"].includes(layer["source-layer"]);
    return apart(out).map((l) => ({ slot: symbol ? "names" : over ? "streets" : "ground", layer: l }));
  });
}
