// Silent captioned animatic of the video: each rehearsal still is held for its time in docs/VIDEO-SCRIPT.md with the
// narration as a caption, recorded inside headless Edge (canvas + MediaRecorder), so no extra software is needed.
// Run src/video_rehearsal.mjs first. Usage: node src/video_animatic.mjs [speed]   (speed 1 = real time)
// Output: results/video-rehearsal/animatic.webm (private: it shows starter photos; nothing is published).
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const SITE = path.join(ROOT, "site");
const OUT = path.join(ROOT, "results", "video-rehearsal");
const EDGE = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json",
  ".wasm": "application/wasm", ".jpg": "image/jpeg", ".onnx": "application/octet-stream", ".bin": "application/octet-stream" };

const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split("?")[0]);
  if (url === "/") { res.writeHead(200, { "Content-Type": "text/html" }); return res.end("<!doctype html><meta charset=utf-8><canvas id=c width=1280 height=720></canvas>"); }
  const file = path.join(OUT, path.basename(url));
  fs.readFile(file, (err, data) => { if (err) { res.writeHead(404); return res.end(); } res.writeHead(200, { "Content-Type": "image/png" }); res.end(data); });
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}`;

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "sheltertwin_shots_"));
const edge = spawn(EDGE, ["--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions", "--remote-debugging-port=0",
  `--user-data-dir=${profile}`, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const wsUrl = await new Promise((resolve, reject) => {
  let buf = "";
  edge.stderr.on("data", (d) => { buf += d; const m = buf.match(/DevTools listening on (ws:\/\/\S+)/); if (m) resolve(m[1]); });
  setTimeout(() => reject(new Error("Edge did not report a DevTools address:\n" + buf)), 20000);
});

const ws = new WebSocket(wsUrl);
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
let nextId = 1;
const pending = new Map();
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { const { resolve, reject } = pending.get(m.id); pending.delete(m.id); m.error ? reject(new Error(JSON.stringify(m.error))) : resolve(m.result); }
};
const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
  const id = nextId++;
  pending.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params, sessionId }));
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function evaluate(sid, expression) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sid);
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
}

async function shot(sid, name, fullPage) {
  let clip;
  if (fullPage) {
    const m = await send("Page.getLayoutMetrics", {}, sid);
    clip = { x: 0, y: 0, width: m.cssContentSize.width, height: Math.min(m.cssContentSize.height, 6000), scale: 1 };
  }
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: !!fullPage, clip }, sid);
  fs.writeFileSync(path.join(OUT, name), Buffer.from(r.data, "base64"));
  console.log("saved", name);
}


const speed = Number(process.argv[2] || 1);
const rehearsal = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "video_rehearsal.json"), "utf8"));
const secs = (t) => { const [m, s] = t.split(":").map(Number); return m * 60 + s; };
const segs = [];
for (const line of fs.readFileSync(path.join(ROOT, "docs", "VIDEO-SCRIPT.md"), "utf8").split(/\r?\n/)) {
  const m = line.match(/^\|\s*(\d+:\d\d)-(\d+:\d\d)\s*\|(.*)\|(.*)\|\s*$/);
  if (!m) continue;
  const a = secs(m[1]), b = secs(m[2]);
  const files = rehearsal.shots.filter((s) => secs(s.time) >= a && secs(s.time) < b).map((s) => s.file);
  segs.push({ a, b, files, text: m[4].replace(/"/g, "").trim() });
}
for (let k = 0; k < segs.length; k++) if (!segs[k].files.length) segs[k].files = segs[k - 1].files.slice(-1);
const { targetId } = await send("Target.createTarget", { url: base + "/" });
const { sessionId: sid } = await send("Target.attachToTarget", { targetId, flatten: true });
for (let i = 0; i < 40; i++) { await sleep(250); if (await evaluate(sid, `!!document.getElementById("c")`).catch(() => false)) break; }   // wait until the blank canvas page is there
let out;
try {
  out = await evaluate(sid, `(async () => {
    const segs = ${JSON.stringify(segs)}, speed = ${speed};
    const c = document.getElementById("c"), g = c.getContext("2d");
    const imgs = {};
    for (const s of segs) for (const f of s.files) if (!imgs[f]) { const i = new Image(); i.src = "/" + f; await i.decode(); imgs[f] = i; }
    const wrap = (t, w) => { const out = []; let cur = ""; for (const word of t.split(" ")) { const n = cur ? cur + " " + word : word; if (g.measureText(n).width > w && cur) { out.push(cur); cur = word; } else cur = n; } if (cur) out.push(cur); return out; };
    const draw = (f, text, clock) => {
      g.fillStyle = "#fff"; g.fillRect(0, 0, 1280, 720);
      const i = imgs[f], k = Math.min(1280 / i.width, 720 / i.height), w = i.width * k, h = i.height * k;
      g.drawImage(i, (1280 - w) / 2, (720 - h) / 2, w, h);
      g.font = "26px Segoe UI, Arial"; const lines = wrap(text, 1160), bh = lines.length * 34 + 24;
      g.fillStyle = "rgba(15,18,24,.82)"; g.fillRect(0, 690 - bh - 30, 1280, bh);
      g.fillStyle = "#fff"; lines.forEach((l, n) => g.fillText(l, 60, 690 - bh - 30 + 38 + n * 34));
      g.font = "16px Segoe UI, Arial"; g.fillStyle = "rgba(15,18,24,.6)"; g.fillRect(1180, 0, 100, 28); g.fillStyle = "#fff"; g.fillText(clock, 1200, 20);
    };
    const type = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t));
    const rec = new MediaRecorder(c.captureStream(10), { mimeType: type, videoBitsPerSecond: 2500000 });
    const chunks = []; rec.ondataavailable = (e) => chunks.push(e.data);
    const total = segs[segs.length - 1].b;
    draw(segs[0].files[0], segs[0].text, "0:00");
    rec.start(1000);
    const t0 = performance.now();
    await new Promise((done) => { const tick = () => {
      const t = (performance.now() - t0) / 1000 * speed;
      if (t >= total) return done();
      const s = segs.find((x) => t < x.b) || segs[segs.length - 1];
      const f = s.files[Math.min(s.files.length - 1, Math.floor((t - s.a) / (s.b - s.a) * s.files.length))];
      draw(f, s.text, Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0"));
      setTimeout(tick, 100); }; tick(); });
    await new Promise((r) => { rec.onstop = r; rec.stop(); });
    const blob = new Blob(chunks, { type });
    const buf = new Uint8Array(await blob.arrayBuffer()); let bin = ""; for (let i = 0; i < buf.length; i += 32768) bin += String.fromCharCode.apply(null, buf.subarray(i, i + 32768));
    return { type, bytes: buf.length, wall_seconds: (performance.now() - t0) / 1000, data: btoa(bin) }; })()`);
  fs.writeFileSync(path.join(OUT, "animatic.webm"), Buffer.from(out.data, "base64"));
  delete out.data;
  console.log(JSON.stringify({ ...out, segments: segs.length, script_seconds: segs[segs.length - 1].b, speed }, null, 1));
} catch (e) { console.error(String(e && e.stack ? e.stack : e)); process.exitCode = 1; }
ws.close();
edge.kill();
spawn("taskkill", ["/PID", String(edge.pid), "/T", "/F"], { stdio: "ignore" });
server.close();
