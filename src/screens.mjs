// Screenshots of site/ in headless Edge at laptop and phone width, driven over the DevTools protocol.
// Usage: node src/screens.mjs <pet photo> <non-pet photo>
// Starts its own static server and its own Edge (throwaway profile) and stops only those.
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const SITE = path.join(ROOT, "site");
const OUT = path.join(ROOT, "results", "screens");
const EDGE = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const [petPhoto, notPetPhoto] = process.argv.slice(2);
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json",
  ".wasm": "application/wasm", ".jpg": "image/jpeg", ".onnx": "application/octet-stream", ".bin": "application/octet-stream" };

const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split("?")[0]);
  let file;
  if (url === "/_shot/pet.jpg") file = petPhoto;
  else if (url === "/_shot/notpet.jpg") file = notPetPhoto;
  else {
    file = path.join(SITE, url === "/" ? "index.html" : url);
    if (!file.startsWith(SITE)) { res.writeHead(403); return res.end(); }
  }
  fs.readFile(file, (err, data) => {
    if (err) { res.writeHead(404); return res.end("not found"); }
    res.writeHead(200, { "Content-Type": TYPES[path.extname(file).toLowerCase()] || "application/octet-stream" });
    res.end(data);
  });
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

const useFile = (url, name) => `(async () => { const b = await (await fetch("${url}")).blob();
  await window.ShelterTwin.handleFile(new File([b], "${name}", { type: "image/jpeg" }));
  document.querySelectorAll("img").forEach((i) => { i.loading = "eager"; });
  await Promise.race([new Promise((r) => setTimeout(r, 8000)),
    Promise.all(Array.from(document.images).map((i) => i.complete ? 0 : new Promise((r) => { i.onload = i.onerror = r; })))]);
  return { status: document.getElementById("status").textContent, cards: document.querySelectorAll("#results .card").length,
    petcheck: !document.getElementById("petcheck").hidden, how: document.getElementById("how").textContent,
    overflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth }; })()`;

fs.mkdirSync(OUT, { recursive: true });
for (const f of fs.readdirSync(OUT)) if (f.endsWith(".png")) fs.unlinkSync(path.join(OUT, f));
const report = { requests: {} };
const click = (sel) => `(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return "missing " + ${JSON.stringify(sel)}; e.click(); return "ok"; })()`;
try {
  for (const [label, width, height, mobile] of [["laptop", 1366, 768, false], ["phone", 390, 844, true]]) {
    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId: sid } = await send("Target.attachToTarget", { targetId, flatten: true });
    await send("Page.enable", {}, sid);
    await send("Network.enable", {}, sid);
    const seen = [];
    const prev = ws.onmessage;
    ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.sessionId === sid && m.method === "Network.requestWillBeSent") seen.push({ method: m.params.request.method, url: m.params.request.url, body: !!m.params.request.hasPostData });
      prev(ev);
    };
    await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile }, sid);
    await send("Page.navigate", { url: base + "/index.html" }, sid);
    await sleep(1500);
    await evaluate(sid, `localStorage.clear(); 1`);
    await shot(sid, `${label}_1_start.png`, true);
    const r = report[label] = {};
    r.results = await evaluate(sid, useFile("/_shot/pet.jpg", "pet.jpg"));
    await sleep(500);
    await shot(sid, `${label}_2_results.png`, true);
    // sponsor one item on the first card that has per-item Sponsor buttons (a one-line card has only the large button)
    const K = await evaluate(sid, `Array.from(document.querySelectorAll("#results .card")).findIndex((c) => c.querySelector("button.small")) + 1`);
    if (!K) throw new Error("no shown animal has more than one care line; use another pet photo for this test");
    r.card_used = K;
    r.sponsor_buttons_before = await evaluate(sid, `document.querySelectorAll("#results .card:nth-child(${K}) button.small").length`);
    await evaluate(sid, click(`#results .card:nth-child(${K}) button.small`));
    await sleep(300);
    await shot(sid, `${label}_3_checkout.png`, false);
    await evaluate(sid, click("#co-pay"));
    await sleep(300);
    r.checkout_message = await evaluate(sid, `document.getElementById("co-result").textContent`);
    await shot(sid, `${label}_4_paid.png`, false);
    await evaluate(sid, click("#co-card"));
    await sleep(500);
    r.twin_card = await evaluate(sid, `(() => { const c = document.querySelector("#twin-holder canvas"); return c ? { w: c.width, h: c.height, visible: !document.getElementById("twin-section").hidden } : null; })()`);
    await shot(sid, `${label}_5_twin_card.png`, false);
    if (label === "laptop") {
      const png = await evaluate(sid, `document.querySelector("#twin-holder canvas").toDataURL("image/png").split(",")[1]`);
      fs.writeFileSync(path.join(OUT, "twin_card_full.png"), Buffer.from(png, "base64"));
    }
    r.sponsor_buttons_after = await evaluate(sid, `document.querySelectorAll("#results .card:nth-child(${K}) button.small").length`);
    r.funded_chips = await evaluate(sid, `document.querySelectorAll("#results .card:nth-child(${K}) .chip.funded").length`);
    // abuse checks, run for real in the page
    r.abuse = await evaluate(sid, `(() => { const T = window.ShelterTwin, L = T.state.ledger, a = T.state.gallery.animals[T.state.matches[${K} - 1].i];
      const item = T.careList(a)[0].item, out = {};
      out.same_item_again = L.start([{ animalId: a.id, item }]).error;
      out.item_not_on_list = L.start([{ animalId: a.id, item: "gold_collar" }]).error;
      out.price_from_caller_ignored = (() => { const b = T.state.gallery.animals[T.state.matches[${K} % 6].i]; const c = L.start([{ animalId: b.id, item: "food", amount: 0.01 }]); return c.ok ? c.total : c.error; })();
      out.confirm_with_wrong_amount = (() => { const b = T.state.gallery.animals[T.state.matches[(${K} + 1) % 6].i]; const c = L.start([{ animalId: b.id, item: "food" }]); return c.ok ? L.confirm({ checkoutId: c.checkoutId, paid: true, amount: 1 }).error : c.error; })();
      const tries = []; for (let i = 0; i < 4; i++) tries.push(L.start([{ animalId: a.id, item: "twin_card" }]).error || "ok");
      out.attempts_after_limit = tries; return out; })()`);
    await evaluate(sid, `(() => { const c = document.querySelector("#results .card:nth-child(${K % 6 + 1})"); (c.querySelector("button.small") || c.querySelector("button.primary")).click(); return 1; })()`);
    await sleep(200);
    await evaluate(sid, click("#co-pay"));
    await sleep(200);
    r.rate_limit_message_on_screen = await evaluate(sid, `document.getElementById("co-result").textContent`);
    await shot(sid, `${label}_6_rate_limit.png`, false);
    await evaluate(sid, `document.getElementById("checkout").close(); document.querySelector("#ledger details").open = true; 1`);
    await sleep(300);
    await shot(sid, `${label}_7_after_sponsoring_and_ledger.png`, true);
    r.ledger_rows = await evaluate(sid, `document.querySelectorAll("#ledger-rows tr").length`);
    await evaluate(sid, click("#ledger-rows button.small"));          // refund the confirmed one
    await sleep(200);
    r.after_refund = await evaluate(sid, `({ funded_chips: document.querySelectorAll("#results .chip.funded").length, summary: document.getElementById("ledger-summary").textContent })`);
    await evaluate(sid, click("#ledger-reset"));
    await sleep(200);
    r.after_reset_rows = await evaluate(sid, `document.querySelectorAll("#ledger-rows tr").length`);
    r.not_pet = await evaluate(sid, useFile("/_shot/notpet.jpg", "thing.jpg"));
    await sleep(300);
    await shot(sid, `${label}_8_not_a_pet.png`, true);
    await evaluate(sid, click("#use-anyway"));
    await sleep(500);
    r.after_use_anyway = await evaluate(sid, `({ cards: document.querySelectorAll("#results .card").length, petcheck: !document.getElementById("petcheck").hidden })`);
    report.requests[label] = { total: seen.length, methods: [...new Set(seen.map((x) => x.method))], with_a_body: seen.filter((x) => x.body).length,
      other_origins: [...new Set(seen.filter((x) => !x.url.startsWith(base) && !x.url.startsWith("data:") && !x.url.startsWith("blob:") && x.url !== "about:blank").map((x) => new URL(x.url).origin))] };
    ws.onmessage = prev;
    await send("Target.closeTarget", { targetId });
  }
  // the add-on on our own example host page
  {
    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId: sid } = await send("Target.attachToTarget", { targetId, flatten: true });
    await send("Page.enable", {}, sid);
    await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 768, deviceScaleFactor: 1, mobile: false }, sid);
    await send("Page.navigate", { url: base + "/embed-example.html" }, sid);
    await sleep(2500);
    const frameHeight = `document.querySelector("#shelter-twin iframe") ? document.querySelector("#shelter-twin iframe").getBoundingClientRect().height : null`;
    report.embed = { height_before: await evaluate(sid, frameHeight) };
    report.embed.inner = await evaluate(sid, `(async () => { const w = document.querySelector("#shelter-twin iframe").contentWindow;
      const b = await (await fetch("/_shot/pet.jpg")).blob(); await w.ShelterTwin.handleFile(new File([b], "pet.jpg", { type: "image/jpeg" }));
      w.document.querySelectorAll("img").forEach((i) => { i.loading = "eager"; });
      await new Promise((r) => setTimeout(r, 2500));
      return { cards: w.document.querySelectorAll("#results .card").length, embed_class: w.document.body.classList.contains("embed") }; })()`);
    report.embed.height_after = await evaluate(sid, frameHeight);
    await shot(sid, `embed_example.png`, true);
    await send("Target.closeTarget", { targetId });
  }
} catch (e) {
  report.error = String(e && e.stack ? e.stack : e);
}
fs.writeFileSync(path.join(ROOT, "results", "site_flow_test.json"), JSON.stringify(report, null, 1));
console.log(JSON.stringify(report, null, 1));
ws.close();
edge.kill();
spawn("taskkill", ["/PID", String(edge.pid), "/T", "/F"], { stdio: "ignore" });
server.close();
