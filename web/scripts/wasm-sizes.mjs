// Prints section sizes, imports/exports and the largest functions of a .wasm file.
// Usage: bun web/scripts/wasm-sizes.mjs web/target/soppsted.wasm
import { readFileSync } from "node:fs";

const bytes = readFileSync(process.argv[2]);
const mod = new WebAssembly.Module(bytes);
let p = 8;
const leb = () => {
  let v = 0, s = 0, b;
  do { b = bytes[p++]; v |= (b & 127) << s; s += 7; } while (b & 128);
  return v >>> 0;
};
const names = { 0: "custom", 1: "type", 3: "func", 7: "export", 9: "elem", 10: "code", 11: "data" };
const sizes = [];
while (p < bytes.length) {
  const id = bytes[p++], len = leb(), end = p + len;
  console.log(`${(names[id] ?? `section ${id}`).padEnd(10)} ${len}`);
  if (id === 10) {
    const n = leb();
    for (let i = 0; i < n; i++) { const l = leb(); sizes.push([l, i]); p += l; }
  }
  p = end;
}
console.log("imports:", WebAssembly.Module.imports(mod).length);
console.log("exports:", WebAssembly.Module.exports(mod).map((e) => e.name).join(" "));
console.log("functions:", sizes.length, "largest:", sizes.sort((a, b) => b[0] - a[0]).slice(0, 14).map(([l, i]) => `#${i}:${l}`).join(" "));
