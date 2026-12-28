// Draws the shown forest as map tiles on the GPU. Each pixel reads the cells through a smooth spline,
// so outlines stay sharp at any zoom, and because they are ordinary raster tiles MapLibre lays them
// over the 3D terrain too.
import { BLUR_SUM, PAD, PADDED, SIZE } from "./rasters.js";
import { MAX_Z, MIN_Z } from "./tiles.js";

const MESH = 8; // squares per side that the strength of the season is drawn out over
const PICTURES = 48; // tiles kept on the GPU
export const STYLES = ["zones", "smooth", "cells"];

const VERTEX = `#version 300 es
in vec2 corner;
in vec2 grid;
in float strength;
out vec2 cell;
out float season; // 0..1, see intensity() in tiles.js; a normal week is 0.42
void main() { cell = grid; season = strength; gl_Position = vec4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 0.0, 1.0); }`;

const FRAGMENT = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D field;  // see fuse() and blur() in rasters.js
uniform sampler2D forest; // see forestMask()
uniform int style;
uniform float px;         // image pixels per screen pixel
in vec2 cell;
in float season;
out vec4 color;

vec4 weights(float f) {
  float g = 1.0 - f;
  return vec4(g * g * g, ((3.0 * f - 6.0) * f) * f + 4.0, ((3.0 * g - 6.0) * g) * g + 4.0, f * f * f) / 6.0;
}

// Cubic B-spline through the 16 nearest cells.
void sampleAround(vec2 p, out vec4 shown, out vec2 land) {
  p -= 0.5;
  ivec2 at = ivec2(floor(p)), last = ivec2(${PADDED - 1});
  vec4 wx = weights(fract(p.x)), wy = weights(fract(p.y));
  shown = vec4(0.0);
  land = vec2(0.0);
  for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
    ivec2 q = clamp(at + ivec2(x - 1, y - 1), ivec2(0), last);
    float w = wx[x] * wy[y];
    shown += w * texelFetch(field, q, 0);
    land += w * texelFetch(forest, q, 0).rg;
  }
}

vec3 rgb(float r, float g, float b) { return vec3(r, g, b) / 255.0; }

void over(inout vec4 under, vec3 c, float a) { under = vec4(c, 1.0) * a + under * (1.0 - a); }

float slope(float v) { return max(length(vec2(dFdx(v), dFdy(v))), 1e-4); }

float weather; // the season, with more between dry and wet when seen from far out

// Dry weeks fade towards stone, so the forest looks quiet but can still be told apart.
vec3 weathered(vec3 c) { return mix(rgb(158.0, 143.0, 116.0), c, mix(0.42, 1.0, smoothstep(0.05, 0.65, weather))); }

// The outline always follows the habitat. The weather decides how strongly it is drawn.
void zone(inout vec4 paint, float share, vec3 fill, vec3 line, float body, float zoomedIn) {
  float d = (share - 0.36) / slope(share) / px; // screen pixels inside the outline
  float heat = weather * weather;
  over(paint, weathered(fill), clamp(d * px + 0.5, 0.0, 1.0) * min(body, 0.6)); // the map must show through
  float glow = exp(-abs(d) / mix(2.5, 5.5, heat)) * (d > 0.0 ? 0.42 : 0.2) * mix(0.08, 1.25, heat);
  over(paint, mix(weathered(line), rgb(244.0, 104.0, 32.0), 0.45 * heat), glow * mix(mix(0.4, 1.0, heat), 1.0, zoomedIn));
  float clear = smoothstep(0.05, 0.72, weather);
  float width = mix(0.55, 1.15, zoomedIn) * mix(0.72, 1.1, clear);
  over(paint, weathered(line), (1.0 - smoothstep(width - 0.5, width + 0.5, abs(d))) * 0.95 * mix(0.42, 1.0, clear));
}

void main() {
  color = vec4(0.0);
  float cellPx = 1.0 / (max(length(dFdx(cell)), length(dFdy(cell))) * px); // screen pixels per cell

  if (style == 2) {
    vec4 c = texelFetch(field, ivec2(cell), 0);
    vec2 edge = min(fract(cell), 1.0 - fract(cell)) * cellPx;
    float gap = cellPx > 10.0 ? clamp(min(edge.x, edge.y) + 0.4, 0.55, 1.0) : 1.0;
    color = vec4(c.rgb, 1.0) * c.a * gap;
    return;
  }

  vec4 shown;
  vec2 land;
  sampleAround(cell, shown, land);
  float share = 255.0 / ${BLUR_SUM}.0 / max(land.r * 255.0 / ${BLUR_SUM}.0, 0.12);
  // Follows the shore and the edge of the forest.
  float mask = clamp((land.g - 0.45) / slope(land.g) + 0.5, 0.0, 1.0);
  float zoomedIn = smoothstep(1.5, 7.0, cellPx);

  if (style == 1) {
    float total = shown.b + shown.a * 256.0; // both lanes are 16 bits
    if (total <= 0.0) return;
    float s = (shown.r + shown.g * 256.0) / total;
    float t = clamp((s - 0.22) / 0.78, 0.0, 1.0);
    vec3 c = t < 0.5 ? mix(rgb(234.0, 176.0, 74.0), rgb(217.0, 95.0, 26.0), t * 2.0)
                     : mix(rgb(217.0, 95.0, 26.0), rgb(200.0, 44.0, 24.0), t * 2.0 - 1.0);
    float a = (0.32 + 0.56 * t) * smoothstep(0.08, 0.62, total / 255.0 * share) * mask;
    color = vec4(c, 1.0) * a;
    return;
  }

  // The whole country has small zones, so regions need more to tell them apart. A normal week stays put.
  weather = mix(smoothstep(0.08, 0.85, season), season, zoomedIn);

  // Share of the nearby forest that is shown, and that is in the top 25, 10 and 5 %.
  vec4 part = shown * share;
  float body = mix(1.0, 0.46, smoothstep(3.0, 26.0, cellPx)) * mix(1.0, 0.55, smoothstep(26.0, 120.0, cellPx));
  // Faint in a dry week, as it always was in a normal one, and richer in a bumper week.
  body *= weather < 0.42 ? mix(0.14, 0.85, weather / 0.42) : mix(0.85, 1.35, (weather - 0.42) / 0.58);
  vec4 paint = vec4(0.0);
  over(paint, rgb(240.0, 205.0, 130.0), smoothstep(0.15, 0.6, part.r) * 0.08 * weather);
  zone(paint, part.g, rgb(234.0, 176.0, 74.0), rgb(224.0, 158.0, 44.0), 0.17 * mix(1.0, 0.6, zoomedIn) * weather, zoomedIn);
  zone(paint, part.b, rgb(217.0, 95.0, 26.0), rgb(217.0, 95.0, 26.0), 0.36 * body, zoomedIn);
  zone(paint, part.a, rgb(200.0, 44.0, 24.0), rgb(200.0, 44.0, 24.0), 0.50 * body, zoomedIn);
  color = paint * mask;
}`;

export class HeatTiles {
  /** `size` is the side of a tile in pixels; `onRestore` runs if the browser reset the GPU. */
  constructor(size, onRestore) {
    this.size = size;
    this.canvas = Object.assign(document.createElement("canvas"), { width: size, height: size });
    this.gl = this.canvas.getContext("webgl2", { antialias: false, depth: false, preserveDrawingBuffer: true });
    if (!this.gl) throw new Error("WebGL2 is not available");
    this.forest = null; // nothing is drawn until there is data
    this.canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
    this.canvas.addEventListener("webglcontextrestored", () => { this.setUp(); onRestore(); });
    this.setUp();
  }

  setUp() {
    const { gl } = this;
    this.pictures = new Map(); // by position, least recently used first
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    gl.useProgram(program);
    this.at = Object.fromEntries(["field", "forest", "style", "px"].map((n) => [n, gl.getUniformLocation(program, n)]));
    gl.uniform1i(this.at.field, 0);
    gl.uniform1i(this.at.forest, 1);
    gl.uniform1f(this.at.px, this.size / 256);

    const side = MESH + 1, index = [];
    for (let j = 0; j < MESH; j++) for (let i = 0; i < MESH; i++) {
      const k = j * side + i;
      index.push(k, k + 1, k + side, k + 1, k + side + 1, k + side);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(index), gl.STATIC_DRAW);
    this.vertices = new Float32Array(side * side * 5);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    for (const [name, length, offset] of [["corner", 2, 0], ["grid", 2, 8], ["strength", 1, 16]]) {
      const slot = gl.getAttribLocation(program, name);
      gl.enableVertexAttribArray(slot);
      gl.vertexAttribPointer(slot, length, gl.FLOAT, false, 20, offset);
    }
    gl.viewport(0, 0, this.size, this.size);
    gl.disable(gl.BLEND);
  }

  texture(internal, format, bytes) {
    const { gl } = this, texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internal, PADDED, PADDED);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, PADDED, PADDED, format, gl.UNSIGNED_BYTE, bytes);
    return texture;
  }

  /** The textures of a data tile, made again if the scene or the tiles around it have changed. */
  picture(key, at, stamp) {
    const { gl } = this, old = this.pictures.get(key);
    this.pictures.delete(key);
    if (old?.stamp === stamp) { this.pictures.set(key, old); return old; }
    const drop = (p) => { gl.deleteTexture(p.field); gl.deleteTexture(p.land); };
    if (old) drop(old);
    const { field, forest, strength } = this.forest.picture(...at);
    gl.activeTexture(gl.TEXTURE0);
    const fresh = { stamp, strength, field: this.texture(gl.RGBA8, gl.RGBA, new Uint8Array(field.buffer)), land: this.texture(gl.RG8, gl.RG, forest) };
    this.pictures.set(key, fresh);
    if (this.pictures.size > PICTURES) {
      const [oldest, gone] = this.pictures.entries().next().value;
      this.pictures.delete(oldest);
      drop(gone);
    }
    return fresh;
  }

  /** The data tiles behind a map tile: one that covers it, or several that fill it. */
  behind({ z, x, y }) {
    // Map tiles are half the size of the data tiles, so each cell is about two screen pixels.
    const dz = Math.max(MIN_Z, Math.min(MAX_Z, z - 1));
    if (dz <= z) return [[dz, x >> (z - dz), y >> (z - dz)]];
    const side = 1 << (dz - z);
    return Array.from({ length: side * side }, (_, i) => [dz, x * side + (i % side), y * side + Math.floor(i / side)]);
  }

  /** Waits for everything a map tile is drawn from. */
  async ready(tile, signal) {
    if (this.forest?.scene) await this.forest.load(this.forest.drawnFrom(), this.behind(tile), signal);
  }

  /** Whether a tile that has been drawn lies next to this one. */
  borders(z, x, y) {
    return [-1, 0, 1].some((dy) => [-1, 0, 1].some((dx) => this.pictures.has(`${z}/${x + dx}/${y + dy}`)));
  }

  /** Differs when the tile would look different. */
  stamp(tile) {
    if (!this.forest?.scene) return "";
    return `${this.forest.scene.stamp}#${this.behind(tile).map((at) => this.forest.present(...at)).join()}`;
  }

  /** Draws one map tile and returns the canvas it is on, which the next call overwrites. */
  draw(tile) {
    const { gl } = this;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.forest?.scene) return this.canvas;
    gl.uniform1i(this.at.style, STYLES.indexOf(this.forest.scene.look));
    for (const at of this.behind(tile)) {
      const present = this.forest.present(...at);
      if (present === 0) continue;
      const { field, land, strength } = this.picture(at.join("/"), at, `${this.forest.scene.stamp}#${present}`);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, field);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, land);
      this.mesh(tile, at, strength);
      gl.bufferData(gl.ARRAY_BUFFER, this.vertices, gl.DYNAMIC_DRAW);
      gl.drawElements(gl.TRIANGLES, MESH * MESH * 6, gl.UNSIGNED_SHORT, 0);
    }
    return this.canvas;
  }

  /** Where the data tile and the map tile overlap, in the units of both. */
  mesh({ z, x, y }, [dz, dx, dy], { n, values }) {
    const scale = 2 ** (dz - z); // data tiles per map tile
    const west = Math.max(x * scale, dx), north = Math.max(y * scale, dy), side = Math.min(1, scale);
    for (let j = 0, k = 0; j <= MESH; j++) for (let i = 0; i <= MESH; i++) {
      const px = west + (i / MESH) * side, py = north + (j / MESH) * side, u = px - dx, v = py - dy;
      const a = Math.min(n - 1, Math.floor(u * n)), b = Math.min(n - 1, Math.floor(v * n)), fu = u * n - a, fv = v * n - b;
      const net = (col, row) => values[row * (n + 1) + col];
      const strength = (net(a, b) * (1 - fu) + net(a + 1, b) * fu) * (1 - fv) + (net(a, b + 1) * (1 - fu) + net(a + 1, b + 1) * fu) * fv;
      this.vertices.set([px / scale - x, py / scale - y, PAD + u * SIZE, PAD + v * SIZE, strength], k);
      k += 5;
    }
  }
}

/**
 * Registers the source type "heat" with MapLibre: raster tiles that are drawn here instead of
 * fetched. Repainting reuses the texture a tile already has, so scrubbing through days neither
 * flickers nor allocates. `watch` hears about each tile that starts (+1) and ends (-1), and errors.
 */
export async function registerHeat(maplibregl, tiles, watch) {
  maplibregl.addProtocol("heat", async ({ url }) => {
    const [z, x, y] = url.slice("heat://".length).split("/").map(Number);
    return { data: await createImageBitmap(tiles.draw({ z, x, y })) };
  });
  await maplibregl.addSourceType("heat", class extends maplibregl.RasterTileSource {
    constructor(...args) {
      super(...args);
      this.type = "raster";
    }

    paint(tile, id) {
      tile.texture.update(tiles.draw(id), { useMipmap: true });
      tile.soppStamp = tiles.stamp(id);
      tile.soppSpecies = tiles.forest?.scene?.species;
    }

    async loadTile(tile) {
      const id = tile.tileID.canonical, controller = new AbortController();
      if (tile.texture && tile.soppStamp === tiles.stamp(id)) { tile.state = "loaded"; return undefined; }
      // Another species' forest would be wrong while this one loads.
      if (tile.texture && tile.soppSpecies !== tiles.forest?.scene?.species) { this.paint(tile, id); this.map.triggerRepaint(); }
      tile.abortController = controller;
      watch(1);
      try {
        await tiles.ready(id, controller.signal);
      } catch (err) {
        if (controller.signal.aborted || tile.aborted) { tile.state = "unloaded"; return undefined; }
        watch(0, err);
        throw err;
      } finally {
        if (tile.abortController === controller) delete tile.abortController;
        watch(-1);
      }
      if (tile.aborted) { tile.state = "unloaded"; return undefined; }
      tile.texture ??= this.map.painter.getTileTexture(tiles.size);
      tile.soppStamp = tiles.stamp(id);
      tile.soppSpecies = tiles.forest?.scene?.species;
      if (!tile.texture) return super.loadTile(tile);
      this.paint(tile, id);
      tile.state = "loaded";
      return undefined;
    }
  });
  return { type: "heat", tiles: ["heat://{z}/{x}/{y}"], tileSize: 256, maxzoom: 20 };
}
