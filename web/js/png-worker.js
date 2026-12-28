// Fetches raster tiles out of the PMTiles archives and unpacks them, so the page never stalls on it.
//   in   { id, url, z, x, y }   or { abort: id }
//   out  { id, data }           the RGBA bytes, or null where the archive has no tile; or { id, error }
import { openArchive } from "./archive.js";
import { decodePng } from "./rasters.js";

const archives = new Map(), running = new Map();

async function read(url, z, x, y, signal) {
  if (!archives.has(url)) archives.set(url, openArchive(url));
  const tile = await archives.get(url).getZxy(z, x, y, signal);
  return tile ? (await decodePng(tile.data)).data : null;
}

onmessage = async ({ data: { id, url, z, x, y, abort } }) => {
  if (abort !== undefined) { running.get(abort)?.abort(); return; }
  const controller = new AbortController(), { signal } = controller;
  running.set(id, controller);
  try {
    const data = await read(url, z, x, y, signal).catch((err) => {
      if (signal.aborted) throw err;
      archives.delete(url); // it may have kept a broken directory
      return new Promise((done) => setTimeout(done, 600)).then(() => read(url, z, x, y, signal));
    });
    postMessage({ id, data }, data ? [data.buffer] : []);
  } catch (err) {
    postMessage({ id, error: String(err?.message ?? err) });
  } finally {
    running.delete(id);
  }
};
