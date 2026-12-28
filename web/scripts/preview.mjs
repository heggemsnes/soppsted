// Serves a built site on 127.0.0.1 and applies its `_headers` file, so the
// Content-Security-Policy is tested too. Text is gzipped, as Cloudflare does. Usage: bun web/scripts/preview.mjs [dir] [port]
import { join, resolve, sep } from "node:path";

/** Parses the Cloudflare/Netlify `_headers` format. */
export function parseHeaders(text) {
  const rules = [];
  for (const line of text.split("\n")) {
    if (line.trim() === "") continue;
    if (!/^\s/.test(line)) {
      const pattern = line.trim().split("*").map((s) => s.replace(/[.+?^${}()|[\]\\]/g, "\\$&").replace(/:[A-Za-z]\w*/g, "[^/]+")).join(".*");
      rules.push({ match: new RegExp(`^${pattern}$`), headers: [] });
    } else {
      const at = line.indexOf(":");
      rules.at(-1).headers.push([line.slice(0, at).trim(), line.slice(at + 1).trim()]);
    }
  }
  return rules;
}

const TEXT = /\.(html|js|css|json|geojson|svg|txt|xml|wasm)$/;

export async function serve(dir, port) {
  const root = resolve(dir);
  const rules = parseHeaders(await Bun.file(join(root, "_headers")).text());
  const zipped = new Map(); // the trails take a while to compress, so keep them until they change
  const gzip = async (file) => {
    const key = `${file.name}:${file.lastModified}`;
    if (!zipped.has(key)) zipped.set(key, Bun.gzipSync(await file.bytes()));
    return zipped.get(key);
  };
  return Bun.serve({
    hostname: "127.0.0.1",
    port,
    async fetch(req) {
      const path = decodeURIComponent(new URL(req.url).pathname);
      const target = resolve(root, `.${path}`);
      if (target !== root && !target.startsWith(root + sep)) return new Response("Bad path", { status: 400 });
      let file = Bun.file(path.endsWith("/") ? join(target, "index.html") : target);
      let status = 200;
      if (!(await file.exists())) {
        if (await Bun.file(join(target, "index.html")).exists()) return Response.redirect(`${path}/`, 308);
        file = Bun.file(join(root, "404.html"));
        status = 404;
      }
      const small = TEXT.test(file.name) && /\bgzip\b/.test(req.headers.get("accept-encoding") ?? "");
      const res = small
        ? new Response(await gzip(file), { status, headers: { "Content-Type": file.type, "Content-Encoding": "gzip", Vary: "Accept-Encoding" } })
        : new Response(file, { status });
      for (const rule of rules) {
        if (rule.match.test(path)) for (const [k, v] of rule.headers) res.headers.set(k, v);
      }
      return res;
    },
  });
}

if (import.meta.main) {
  const server = await serve(process.argv[2] ?? join(import.meta.dir, "../dist"), Number(process.argv[3] ?? 4173));
  console.log(`Soppsted: ${server.url} (Ctrl+C stops it)`);
}
