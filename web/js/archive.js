// Opens the PMTiles archives, for both the page and the workers.
import { PMTiles, Protocol } from "./vendor/pmtiles.js";

/**
 * Reads past the browser's own cache. Chrome lets only one request at a time write to a cached file,
 * and all tiles of a layer are ranges of the same file: 16 of them took 4 s in a queue and 0.3 s
 * without. PMTiles has the switch, but only uses it on Windows. Tiles in use are kept in memory.
 */
export function openArchive(url) {
  const archive = new PMTiles(url);
  archive.source.chromeWindowsNoCache = true;
  return archive;
}

/** For MapLibre, which reads `pmtiles://<url>` through it. */
export function archiveProtocol(...urls) {
  const protocol = new Protocol();
  for (const url of urls) protocol.add(openArchive(url));
  return protocol.tile;
}
