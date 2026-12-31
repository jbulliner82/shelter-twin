// Measure what a first visit and a repeat visit really download, by counting the bytes the server sends.
// The local server behaves like ordinary static hosting: it sends an ETag and answers "not changed" (304) when the
// browser already has the file. It does not compress.  Usage: node src/measure_visits.mjs <pet photo>
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const SITE = path.join(ROOT, "site");
const EDGE = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const petPhoto = process.argv[2];
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json",
  ".wasm": "application/wasm", ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".onnx": "application/octet-stream", ".bin": "application/octet-stream" };

let phase = null;
const phases = {};
const count = (name, bytes, status) => {
  if (!phase || name.startsWith("/_shot/")) return;
  const p = (phases[phase] ??= { body_bytes: 0, requests: 0, not_changed_304: 0, files: {} });
  p.requests += 1; p.body_bytes += bytes; if (status === 304) p.not_changed_304 += 1;
  if (bytes) p.files[name] = (p.files[name] || 0) + bytes;
};
const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split("?")[0]);
  const file = url === "/_shot/pet.jpg" ? petPhoto : path.join(SITE, url === "/" ? "index.html" : url);
  fs.stat(file, (err, st) => {
    if (err || !st.isFile()) { count(url, 0, 404); res.writeHead(404); return res.end("not found"); }
    const etag = `"${st.size}-${Math.floor(st.mtimeMs)}"`;
    if (req.headers["if-none-match"] === etag) { count(url, 0, 304); res.writeHead(304, { ETag: etag }); return res.end(); }
    count(url, st.size, 200);
    res.writeHead(200, { "Content-Type": TYPES[path.extname(file).toLowerCase()] || "application/octet-stream", "Content-Length": st.size,
      ETag: etag, "Cache-Control": "no-cache" });
    fs.createReadStream(file).pipe(res);
  });
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}`;

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "sheltertwin_visits_"));
const edge = spawn(EDGE, ["--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions", "--remote-debugging-port=0",
  `--user-data-dir=${profile}`, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const wsUrl = await new Promise((resolve, reject) => {
  let buf = "";
  edge.stderr.on("data", (d) => { buf += d; const m = buf.match(/DevTools listening on (ws:\/\/\S+)/); if (m) resolve(m[1]); });
  setTimeout(() => reject(new Error("Edge did not report a DevTools address")), 20000);
});
const ws = new WebSocket(wsUrl);
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
let nextId = 1;
const pending = new Map();
ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.reject(new Error(JSON.stringify(m.error))) : p.resolve(m.result); } };
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => { const id = nextId++; pending.set(id, { resolve, reject }); ws.send(JSON.stringify({ id, method, params, sessionId })); });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const evaluate = async (sid, expression) => { const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sid); if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails)); return r.result.value; };
const usePhoto = `(async () => { const b = await (await fetch("/_shot/pet.jpg")).blob(); const t = performance.now();
  await window.ShelterTwin.handleFile(new File([b], "pet.jpg", { type: "image/jpeg" }));
  document.querySelectorAll("img").forEach((i) => { i.loading = "eager"; });
  await Promise.race([new Promise((r) => setTimeout(r, 8000)), Promise.all(Array.from(document.images).map((i) => i.complete ? 0 : new Promise((r) => { i.onload = i.onerror = r; })))]);
  return { cards: document.querySelectorAll("#results .card").length, seconds_to_results: (performance.now() - t) / 1000,
    sw: !!(navigator.serviceWorker && navigator.serviceWorker.controller), progress_text_seen: document.getElementById("dl-text").textContent }; })()`;

const out = { page: {} };
try {
  for (const visit of ["first visit", "repeat visit", "third visit"]) {
    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId: sid } = await send("Target.attachToTarget", { targetId, flatten: true });
    await send("Page.enable", {}, sid);
    phase = visit + ": arrive";
    await send("Page.navigate", { url: base + "/index.html" }, sid);
    await sleep(2500);
    phase = visit + ": choose a photo";
    out.page[visit] = await evaluate(sid, usePhoto);
    await sleep(1500);
    phase = null;
    await send("Target.closeTarget", { targetId });
    await sleep(500);
  }
} catch (e) { out.error = String(e && e.stack ? e.stack : e); }
out.phases = phases;
out.totals = {};
for (const visit of ["first visit", "repeat visit", "third visit"]) {
  const a = phases[visit + ": arrive"] || { body_bytes: 0, requests: 0 }, b = phases[visit + ": choose a photo"] || { body_bytes: 0, requests: 0 };
  out.totals[visit] = { arrive_bytes: a.body_bytes, photo_bytes: b.body_bytes, total_bytes: a.body_bytes + b.body_bytes, requests: a.requests + b.requests };
}
fs.writeFileSync(path.join(ROOT, "results", "visit_bytes.json"), JSON.stringify(out, null, 1));
console.log(JSON.stringify({ page: out.page, totals: out.totals, error: out.error }, null, 1));
for (const [k, v] of Object.entries(phases)) console.log(k, "->", v.requests, "requests,", v.body_bytes, "bytes,", v.not_changed_304, "x 304;", Object.entries(v.files).map(([f, n]) => `${f} ${n}`).join(", ").slice(0, 400));
ws.close();
edge.kill();
spawn("taskkill", ["/PID", String(edge.pid), "/T", "/F"], { stdio: "ignore" });
server.close();
