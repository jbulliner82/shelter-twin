// Video rehearsal: the shots of docs/VIDEO-SCRIPT.md as a numbered sequence of screenshots (1280x720), nothing recorded or published.
// Usage: node src/video_rehearsal.mjs <visitor photo> "<credit line for that photo>"
// The visitor photo must be one we may show (starter set or Open Images CC BY); never an Oxford-IIIT photo.
// Starts its own static server and its own Edge (throwaway profile) and stops only those.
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
const [petPhoto, petCredit] = process.argv.slice(2);
const notPetPhoto = petPhoto;
if (/oxford/i.test(petPhoto)) { console.error("Refusing: Oxford-IIIT photos are not for the video."); process.exit(2); }
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json",
  ".wasm": "application/wasm", ".jpg": "image/jpeg", ".onnx": "application/octet-stream", ".bin": "application/octet-stream" };

const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split("?")[0]);
  let file;
  if (url === "/_shot/pet.jpg") file = petPhoto;
  else if (url === "/_shot/notpet.jpg") file = notPetPhoto;
  else if (url === "/_slides.html") file = path.join(ROOT, "video", "slides.html");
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
const CREDIT = "Animal photos and records: PetFinder.my starter datasets" + (petCredit ? "  |  Visitor photo: " + petCredit : "");
const shots = [];
// A caption bar like the one the editor would add. It is drawn into the page for the still only.
const caption = (lines) => `(() => { let b = document.getElementById("_cap"); if (!b) { b = document.createElement("div"); b.id = "_cap"; document.body.appendChild(b);
  b.style.cssText = "position:fixed;left:0;right:0;bottom:0;z-index:99999;background:rgba(20,24,30,.86);color:#fff;font:15px system-ui,Segoe UI,Arial;padding:6px 14px;display:flex;justify-content:space-between;gap:20px"; }
  b.innerHTML = ""; for (const t of ${JSON.stringify(lines)}) { const s = document.createElement("span"); s.textContent = t; b.appendChild(s); } return 1; })()`;
const click = (sel) => `(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return "missing " + ${JSON.stringify(sel)}; e.click(); return "ok"; })()`;
const scrollTo = (sel, off = 0) => `(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return "missing"; window.scrollTo(0, e.getBoundingClientRect().top + window.scrollY - ${off}); return "ok"; })()`;
async function take(sid, n, time, what, extra) {
  const name = String(n).padStart(2, "0") + "_" + time.replace(/[:]/g, "") + "_" + what.replace(/[^a-z0-9]+/gi, "-").toLowerCase() + ".png";
  await sleep(250);
  await shot(sid, name, false);
  shots.push({ file: name, time, what, ...extra });
}
async function page(width, height, mobile) {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  const { sessionId: sid } = await send("Target.attachToTarget", { targetId, flatten: true });
  await send("Page.enable", {}, sid);
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile }, sid);
  return { sid, targetId };
}
const report = { visitor_photo: path.basename(petPhoto), visitor_photo_credit: petCredit || null };
try {
  // ---- laptop size, 1280 x 720 (the video's frame) ----
  let { sid, targetId } = await page(1280, 720, false);
  await send("Page.navigate", { url: base + "/index.html" }, sid);
  await sleep(1500);
  await evaluate(sid, `localStorage.clear(); 1`);
  await take(sid, 1, "0:00", "start page, before the photo is dropped");
  report.results = await evaluate(sid, useFile("/_shot/pet.jpg", "pet.jpg"));
  await evaluate(sid, caption([CREDIT]));
  await evaluate(sid, scrollTo("#drop", 20));
  await take(sid, 2, "0:04", "visitor photo in the box and the result line");
  await evaluate(sid, scrollTo("#results .card:first-child", 70));
  await take(sid, 3, "0:08", "first card: your photo beside the closest look-alike");
  report.first_cards = await evaluate(sid, `Array.from(document.querySelectorAll("#results .card")).map((c) => ({ name: (c.querySelector("h3") || {}).textContent, why: Array.from(c.querySelectorAll("p.why")).map((p) => p.textContent) }))`);
  await evaluate(sid, scrollTo("#results .card:nth-child(2)", 70));
  await take(sid, 4, "0:16", "scroll over the six cards: Why this match and Why shown");
  await evaluate(sid, scrollTo("#results .card:nth-child(4)", 70));
  await take(sid, 5, "0:23", "scroll over the six cards, further down");
  // The script shows "Vaccination RM 50": use the first card whose care list has a vaccination line with its own Sponsor button
  // (else the first card with any single-item button). The card is marked so later steps find it again.
  report.sponsor_card = await evaluate(sid, `(() => { const cards = Array.from(document.querySelectorAll("#results .card"));
    let k = cards.findIndex((c) => Array.from(c.querySelectorAll("ul.care li")).some((li) => /vaccination/i.test(li.textContent) && li.querySelector("button.small")));
    let item = "vaccination"; if (k < 0) { k = cards.findIndex((c) => c.querySelector("button.small")); item = "first single item"; }
    if (k < 0) return null; cards[k].id = "_vcard";
    const li = Array.from(cards[k].querySelectorAll("ul.care li")).find((x) => x.querySelector("button.small") && (item !== "vaccination" || /vaccination/i.test(x.textContent)));
    li.querySelector("button.small").id = "_vbtn"; return { card_position: k + 1, name: cards[k].querySelector("h3").textContent, line: li.textContent.replace(/\\s+/g, " ").trim(), item }; })()`);
  await evaluate(sid, scrollTo("#_vcard ul.care", 330));
  await take(sid, 6, "0:30", "one card's care list: each line marked estimated from the listing");
  // the simulated rescuer view: the animal's rescuer confirms the vaccination line
  const animalId = await evaluate(sid, `window.ShelterTwin.state.gallery.animals[window.ShelterTwin.state.matches[${report.sponsor_card ? report.sponsor_card.card_position - 1 : 0}].i].id`);
  await send("Page.navigate", { url: base + "/rescuer.html?animal=" + animalId }, sid);
  await sleep(1500);
  await evaluate(sid, caption([CREDIT, "Rescuer view: simulated"]));
  await take(sid, "06b", "0:34", "rescuer view (simulated): the estimated lines of this animal");
  report.rescuer_message = await evaluate(sid, `(() => { const tr = Array.from(document.querySelectorAll("#r-items tr")).find((t) => t.dataset.item === "vaccination") || document.querySelector("#r-items tr");
    tr.querySelector("button.confirm").click(); return document.getElementById("r-msg").textContent; })()`);
  await take(sid, "06c", "0:36", "rescuer view (simulated): vaccination confirmed");
  await send("Page.navigate", { url: base + "/index.html" }, sid);
  await sleep(1200);
  await evaluate(sid, useFile("/_shot/pet.jpg", "pet.jpg"));
  await evaluate(sid, caption([CREDIT]));
  await evaluate(sid, `(() => { const cards = Array.from(document.querySelectorAll("#results .card")); const c = cards[${report.sponsor_card ? report.sponsor_card.card_position - 1 : 0}]; c.id = "_vcard";
    const li = Array.from(c.querySelectorAll("ul.care li")).find((x) => x.querySelector("button.small") && /vaccination/i.test(x.textContent)) || Array.from(c.querySelectorAll("ul.care li")).find((x) => x.querySelector("button.small"));
    li.querySelector("button.small").id = "_vbtn"; return 1; })()`);
  await evaluate(sid, scrollTo("#_vcard ul.care", 330));
  await take(sid, "06d", "0:38", "back on the card: the line now reads confirmed by the rescuer (simulated)");
  await evaluate(sid, click("#_vbtn"));
  await sleep(300);
  await evaluate(sid, caption([CREDIT, "Simulated: no money moves"]));
  await take(sid, 7, "0:40", "simulated checkout dialog");
  await evaluate(sid, click("#co-pay"));
  await sleep(300);
  report.checkout_message = await evaluate(sid, `document.getElementById("co-result").textContent`);
  await take(sid, 8, "0:42", "pretend payment confirmed");
  await evaluate(sid, click("#co-card"));
  await sleep(600);
  const vsel = "#results .card:nth-child(" + report.sponsor_card.card_position + ")";   // the cards are drawn again after a payment
  report.funded_chips = await evaluate(sid, `document.querySelectorAll(${JSON.stringify(vsel + " .chip.funded")}).length`);
  await evaluate(sid, scrollTo(vsel + " ul.care", 330));
  await take(sid, 9, "0:44", "the item now shows Funded");
  await evaluate(sid, scrollTo("#twin-section", 10));
  await take(sid, 10, "0:46", "the twin card with its Demo only band");
  const png = await evaluate(sid, `document.querySelector("#twin-holder canvas").toDataURL("image/png").split(",")[1]`);
  fs.writeFileSync(path.join(OUT, "10b_twin_card_full_1080.png"), Buffer.from(png, "base64"));
  shots.push({ file: "10b_twin_card_full_1080.png", time: "0:50", what: "twin card full screen (1080 x 1080 picture as the site draws it)" });
  await evaluate(sid, `document.querySelector("details.sure").open = true; 1`);
  await evaluate(sid, scrollTo("details.sure", 120));
  await take(sid, 15, "2:00", "the How sure is this note: 16, 44, 65 in 100");
  await send("Target.closeTarget", { targetId });

  // ---- phone size ----
  ({ sid, targetId } = await page(390, 844, true));
  await send("Page.navigate", { url: base + "/index.html" }, sid);
  await sleep(1500);
  await take(sid, 11, "0:54", "phone size: Your photo stays on this device");
  await evaluate(sid, useFile("/_shot/pet.jpg", "pet.jpg"));
  await evaluate(sid, caption([CREDIT]));
  await evaluate(sid, scrollTo("#results .card:first-child", 60));
  await take(sid, 12, "1:00", "phone size: results (download cut for time)");
  await send("Target.closeTarget", { targetId });

  // ---- slides (numbers from the write-up) ----
  ({ sid, targetId } = await page(1280, 720, false));
  for (const [n, s, time, what] of [[13, 1, "1:06", "slide: why three and three"], [14, 2, "1:24", "slide: what we got wrong first"], ["14b", 3, "1:40", "slide: breed table"], [17, 4, "2:26", "slide: funds, marked as a guess"]]) {
    await send("Page.navigate", { url: base + "/_slides.html?s=" + s }, sid);
    await sleep(500);
    await take(sid, n, time, what);
  }
  // ---- the add-on on our stand-in host page ----
  await send("Page.navigate", { url: base + "/embed-example.html" }, sid);
  await sleep(2500);
  await evaluate(sid, `(async () => { const w = document.querySelector("#shelter-twin iframe").contentWindow;
    const b = await (await fetch("/_shot/pet.jpg")).blob(); await w.ShelterTwin.handleFile(new File([b], "pet.jpg", { type: "image/jpeg" }));
    w.document.querySelectorAll("img").forEach((i) => { i.loading = "eager"; }); await new Promise((r) => setTimeout(r, 2500)); return 1; })()`);
  await evaluate(sid, caption([CREDIT]));
  await take(sid, 16, "2:14", "add-on: the box inside a stand-in listing page");
  await evaluate(sid, `window.scrollTo(0, document.body.scrollHeight); 1`);
  await take(sid, "16b", "2:21", "add-on: the one line of code");
  await send("Target.closeTarget", { targetId });

  // ---- closing: back to the first pet and its twin ----
  ({ sid, targetId } = await page(1280, 720, false));
  await send("Page.navigate", { url: base + "/index.html" }, sid);
  await sleep(1200);
  await evaluate(sid, useFile("/_shot/pet.jpg", "pet.jpg"));
  await evaluate(sid, caption([CREDIT]));
  await evaluate(sid, scrollTo("#results .card:first-child", 70));
  await take(sid, 18, "2:38", "closing: the pet's first look-alike again, with the credit line");
  await send("Target.closeTarget", { targetId });
} catch (e) {
  report.error = String(e && e.stack ? e.stack : e);
}
shots.sort((a, b) => a.file.localeCompare(b.file));
report.shots = shots;

// Narration timing from the script table: words per row against the row's seconds.
const script = fs.readFileSync(path.join(ROOT, "docs", "VIDEO-SCRIPT.md"), "utf8");
const rows = [];
for (const line of script.split(/\r?\n/)) {
  const m = line.match(/^\|\s*(\d+):(\d\d)-(\d+):(\d\d)\s*\|(.*)\|(.*)\|\s*$/);
  if (!m) continue;
  const start = +m[1] * 60 + +m[2], end = +m[3] * 60 + +m[4];
  const words = m[6].replace(/["“”]/g, "").trim().split(/\s+/).filter(Boolean).length;
  rows.push({ time: `${m[1]}:${m[2]}-${m[3]}:${m[4]}`, seconds: end - start, words, words_per_minute: Math.round(words / (end - start) * 60),
    seconds_at_150_wpm: +(words / 150 * 60).toFixed(1), fits_at_150: words / 150 * 60 <= end - start });
}
const total = rows.reduce((a, r) => a + r.words, 0);
report.narration = { rows, total_words: total, total_seconds_in_script: rows.length ? rows.reduce((a, r) => a + r.seconds, 0) : 0,
  seconds_at_130_wpm: Math.round(total / 130 * 60), seconds_at_150_wpm: Math.round(total / 150 * 60), seconds_at_160_wpm: Math.round(total / 160 * 60) };
fs.writeFileSync(path.join(ROOT, "results", "video_rehearsal.json"), JSON.stringify(report, null, 1));
console.log(JSON.stringify(report, null, 1));
ws.close();
edge.kill();
spawn("taskkill", ["/PID", String(edge.pid), "/T", "/F"], { stdio: "ignore" });
server.close();
