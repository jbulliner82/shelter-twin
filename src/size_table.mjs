// Size of every file a first visit downloads: raw, gzip (level 9) and brotli (quality 11). Writes results/size_table.json.
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { fileURLToPath } from "node:url";
const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url))), SITE = path.join(ROOT, "site"), V = "vendor/onnxruntime-web-1.31.1/";
const files = [["page", "index.html"], ["page", "style.css"], ["page", "app.js"], ["page", "ledger.js"], ["page", "rescuer.js"], ["page", "sw.js"], ["page", "favicon.svg"], ["page", V + "ort.wasm.min.js"],
  ["runtime", V + "ort-wasm-simd-threaded.mjs"], ["runtime", V + "ort-wasm-simd-threaded.wasm"], ["model", "model/dinov2_vits14_int8.onnx"],
  ["gallery index", "gallery/gallery.json"], ["gallery index", "prices.json"], ["gallery index", "gallery/embeddings.bin"], ["gallery index", "gallery/projection.bin"],
  ["gallery index", "gallery/petcheck.bin"], ["gallery index", "gallery/species.bin"]];
const rows = [], tot = { raw: 0, gzip: 0, brotli: 0 }, groups = {};
for (const [group, f] of files) {
  const d = fs.readFileSync(path.join(SITE, f));
  const big = d.length > 5e6;
  const r = { group, file: f, raw: d.length, gzip: zlib.gzipSync(d, { level: 9 }).length,
    brotli: zlib.brotliCompressSync(d, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: big ? 9 : 11, [zlib.constants.BROTLI_PARAM_SIZE_HINT]: d.length } }).length };
  rows.push(r);
  const g = (groups[group] ??= { raw: 0, gzip: 0, brotli: 0 });
  for (const k of ["raw", "gzip", "brotli"]) { tot[k] += r[k]; g[k] += r[k]; }
}
const photos = fs.readdirSync(path.join(SITE, "gallery", "photos")).map((f) => fs.statSync(path.join(SITE, "gallery", "photos", f)).size);
const six = Math.round(6 * photos.reduce((a, b) => a + b, 0) / photos.length);
groups["6 result photos"] = { raw: six, gzip: six, brotli: six };
for (const k of ["raw", "gzip", "brotli"]) tot[k] += six;
fs.writeFileSync(path.join(ROOT, "results", "size_table.json"), JSON.stringify({ rows, groups, total: tot, note: "brotli quality 9 for files over 5 MB, 11 otherwise" }, null, 1));
for (const r of rows) console.log(`${r.file} | ${r.raw} | ${r.gzip} | ${r.brotli}`);
for (const [g, v] of Object.entries(groups)) console.log(`GROUP ${g} | ${v.raw} | ${v.gzip} | ${v.brotli}`);
console.log(`TOTAL | ${tot.raw} | ${tot.gzip} | ${tot.brotli}`);
