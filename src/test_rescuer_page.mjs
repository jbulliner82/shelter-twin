// Browser test (headless Edge) of round 16: the "your photo" tile, fixed food, and the simulated rescuer view.
// Usage: node src/test_rescuer_page.mjs <pet photo>
// Starts its own static server and its own Edge (throwaway profile) and stops only those. Writes results/rescuer_page_test.json.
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
const [petPhoto] = process.argv.slice(2);
const notPetPhoto = petPhoto;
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
const report = { checks: {} };
const ok = (name, cond, detail) => { report.checks[name] = cond ? "pass" : "FAIL" + (detail !== undefined ? ": " + JSON.stringify(detail) : ""); };
const click = (sel) => `(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return "missing " + ${JSON.stringify(sel)}; e.click(); return "ok"; })()`;
try {
  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  const { sessionId: sid } = await send("Target.attachToTarget", { targetId, flatten: true });
  await send("Page.enable", {}, sid);
  await send("Network.enable", {}, sid);
  const seen = [];
  const prev = ws.onmessage;
  ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.sessionId === sid && m.method === "Network.requestWillBeSent") seen.push({ method: m.params.request.method, url: m.params.request.url, body: !!m.params.request.hasPostData }); prev(ev); };
  await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 800, deviceScaleFactor: 1, mobile: false }, sid);
  const go = async (p) => { await send("Page.navigate", { url: base + p }, sid); await sleep(1500); };
  const cards = `Array.from(document.querySelectorAll("#results .card")).map((c, k) => { const m = window.ShelterTwin.state.matches[k], a = window.ShelterTwin.state.gallery.animals[m.i];
    return { id: a.id, species: a.species, pair: c.querySelectorAll(".pair img").length, captions: Array.from(c.querySelectorAll(".pair figcaption")).map((f) => f.textContent),
      rows: Array.from(c.querySelectorAll("ul.care li")).map((li) => ({ label: li.querySelector(".label").childNodes[0].textContent, src: li.querySelector("small.src").textContent,
        price: li.querySelector(".price").textContent, button: !!li.querySelector("button.small"), funded: !!li.querySelector(".chip.funded") })) }; })`;

  // 1. visitor page: tile, estimated labels, fixed food
  await go("/index.html");
  await evaluate(sid, `localStorage.clear(); 1`);
  await evaluate(sid, useFile("/_shot/pet.jpg", "pet.jpg"));
  let c = await evaluate(sid, cards);
  if (!c.length && await evaluate(sid, `!document.getElementById("petcheck").hidden`)) {       // the pet check asked first: carry on as a visitor would
    report.pet_check_asked = true;
    await evaluate(sid, click("#use-anyway")); await sleep(800);
    c = await evaluate(sid, cards);
  }
  ok("six cards", c.length === 6, c.length);
  ok("first card shows your photo beside the closest match", c[0].pair === 2 && c[0].captions.join("|") === "Your photo|Closest look-alike", c[0]);
  ok("only the first card has the pair", c.slice(1).every((x) => x.pair === 0));
  ok("your-photo tile is the visitor's own picture kept in the page (a data: address, not a file request)", await evaluate(sid, `document.querySelector("#results .card .pair img").src.startsWith("data:image/jpeg")`));
  ok("every care line starts as 'estimated from the listing'", c.every((x) => x.rows.every((r) => r.src === "estimated from the listing")));
  const food = c.map((x) => x.rows.find((r) => r.label.startsWith("Food")));
  ok("food is 'Food for 30 days' on every card", food.every((f) => f && f.label === "Food for 30 days"), food);
  ok("food costs the same for every animal of a species (dog RM 105, cat RM 60)", c.every((x, k) => food[k].price === (x.species === "dog" ? "RM 105" : "RM 60")), food.map((f) => f.price));
  report.first_view = c.map((x) => ({ id: x.id, items: x.rows.map((r) => r.label + " " + r.price) }));
  await shot(sid, "r16_1_your_photo_tile.png", false);

  // choose a shown animal with at least three lines
  const pick = c.find((x) => x.rows.length >= 3) || c.find((x) => x.rows.length >= 2);
  ok("a shown animal has at least two care lines to test with", !!pick);
  const [confItem, rejItem] = [pick.rows[0], pick.rows[1]];
  report.animal = pick.id; report.confirm_line = confItem.label; report.reject_line = rejItem.label;
  const estPrice = Number(confItem.price.replace(/[^0-9]/g, "")), newPrice = estPrice + 15;

  // 2. rescuer view
  await go("/rescuer.html?animal=" + pick.id);
  const rrows = `Array.from(document.querySelectorAll("#r-items tr")).map((tr) => ({ item: tr.dataset.item, label: tr.children[0].textContent, estimate: tr.children[1].textContent,
    price: tr.querySelector("input").value, state: tr.querySelector(".state").textContent, locked: tr.querySelector("input").disabled, buttons: Array.from(tr.querySelectorAll("button")).map((b) => b.textContent + (b.disabled ? " (off)" : "")) }))`;
  let r = await evaluate(sid, rrows);
  ok("rescuer view lists the same lines as the visitor card", r.map((x) => x.label).join("|") === pick.rows.map((x) => x.label).join("|"), r);
  ok("rescuer view says it is simulated", await evaluate(sid, `document.querySelector(".rescuer-banner").textContent.startsWith("Simulated.")`));
  ok("every line starts as estimated", r.every((x) => x.state === "estimated from the listing"));
  await shot(sid, "r16_2_rescuer_view_before.png", false);
  // a bad price is refused and nothing is saved
  const setPrice = (k, v) => `(() => { const i = document.querySelectorAll("#r-items tr")[${k}].querySelector("input"); i.value = ${JSON.stringify(String(v))}; return 1; })()`;
  const press = (k, cls) => `(() => { document.querySelectorAll("#r-items tr")[${k}].querySelector("button.${cls}").click(); return document.getElementById("r-msg").textContent; })()`;
  await evaluate(sid, setPrice(0, 0));
  const badMsg = await evaluate(sid, press(0, "confirm"));
  ok("a price of 0 is refused with a plain message", /whole number of ringgit from 1 to 2000/.test(badMsg), badMsg);
  await evaluate(sid, setPrice(0, 999999));
  ok("a price of 999999 is refused", /whole number/.test(await evaluate(sid, press(0, "confirm"))));
  ok("nothing was saved by the refused tries", await evaluate(sid, `localStorage.getItem(ShelterRescuer.KEY)`) === null);
  // confirm line 1 at a corrected price, reject line 2
  await evaluate(sid, setPrice(0, newPrice));
  report.confirm_message = await evaluate(sid, press(0, "confirm"));
  report.reject_message = await evaluate(sid, press(1, "reject"));
  r = await evaluate(sid, rrows);
  ok("line 1 shows confirmed at the new price", r[0].state === "confirmed at RM " + newPrice, r[0]);
  ok("line 2 shows rejected", r[1].state === "rejected: hidden from sponsors", r[1]);
  ok("a decided line offers 'Back to estimate'", r[0].buttons.includes("Back to estimate"));
  await shot(sid, "r16_3_rescuer_view_after.png", false);

  // 3. visitor page again
  await go("/index.html");
  await evaluate(sid, useFile("/_shot/pet.jpg", "pet.jpg"));
  c = await evaluate(sid, cards);
  const again = c.find((x) => x.id === pick.id);
  ok("the same animal is shown again", !!again);
  const cl = again.rows.find((x) => x.label === confItem.label);
  ok("confirmed line is marked 'confirmed by the rescuer (simulated)' at the new price", cl && cl.src === "confirmed by the rescuer (simulated)" && cl.price === "RM " + newPrice, cl);
  ok("rejected line is gone from the card", !again.rows.some((x) => x.label === rejItem.label), again.rows);
  ok("the other lines are still 'estimated from the listing'", again.rows.filter((x) => x.label !== confItem.label).every((x) => x.src === "estimated from the listing"));
  ok("other animals are untouched", c.filter((x) => x.id !== pick.id).every((x) => x.rows.every((q) => q.src === "estimated from the listing")));
  const led = await evaluate(sid, `(() => { const L = window.ShelterTwin.state.ledger; const a = L.start([{ animalId: ${pick.id}, item: ${JSON.stringify("__REJ__")} }]); return a; })()`.replace('"__REJ__"', JSON.stringify(await evaluate(sid, `window.ShelterTwin.estimatedCareList(window.ShelterTwin.state.gallery.animals[${pick.id - 1}])[1].item`))));
  ok("the ledger refuses a checkout for the rejected item", led.ok === false, led);
  // sponsor the confirmed line through the page
  const pos = c.findIndex((x) => x.id === pick.id) + 1;
  // (a card left with one line has only the large button)
  await evaluate(sid, `(() => { const c = document.querySelector("#results .card:nth-child(${pos})"); (c.querySelector("ul.care li button.small") || c.querySelector("button.primary")).click(); return 1; })()`);
  await sleep(300);
  const total = await evaluate(sid, `document.getElementById("co-total").textContent`);
  ok("checkout total is the rescuer's price", total === "RM " + newPrice, total);
  await evaluate(sid, click("#co-pay"));
  await sleep(300);
  report.checkout_message = await evaluate(sid, `document.getElementById("co-result").textContent`);
  ok("simulated payment confirmed at the rescuer's price", report.checkout_message.includes("RM " + newPrice) && report.checkout_message.includes("Nothing was charged"), report.checkout_message);
  await evaluate(sid, `document.getElementById("checkout").close(); 1`);
  await evaluate(sid, `window.scrollTo(0, document.querySelector("#results .card:nth-child(${pos})").getBoundingClientRect().top + window.scrollY - 20); 1`);
  await shot(sid, "r16_4_card_after_rescuer.png", false);

  // 4. rescuer view: the funded line is locked
  await go("/rescuer.html?animal=" + pick.id);
  r = await evaluate(sid, rrows);
  ok("a funded line is locked in the rescuer view", r[0].state === "funded in this demo" && r[0].locked && r[0].buttons.every((b) => b.endsWith("(off)")), r[0]);
  // back to estimate on the rejected line restores it for sponsors
  await evaluate(sid, press(1, "undo"));
  await go("/index.html");
  await evaluate(sid, useFile("/_shot/pet.jpg", "pet.jpg"));
  c = await evaluate(sid, cards);
  ok("'Back to estimate' brings the rejected line back, marked estimated", (c.find((x) => x.id === pick.id).rows.find((x) => x.label === rejItem.label) || {}).src === "estimated from the listing");
  // out-of-range animal number
  await go("/rescuer.html?animal=99999");
  ok("an unknown animal number is refused", /Choose a number from 1 to 300/.test(await evaluate(sid, `document.getElementById("r-msg").textContent`)) && await evaluate(sid, `document.getElementById("r-animal").hidden`));
  // add-on mode hides the rescuer link
  await go("/index.html?embed=1");
  ok("the rescuer link is hidden in add-on mode", await evaluate(sid, `getComputedStyle(document.querySelector(".embed-hide")).display`) === "none");

  report.requests = { total: seen.length, methods: [...new Set(seen.map((x) => x.method))], with_a_body: seen.filter((x) => x.body).length,
    other_origins: [...new Set(seen.filter((x) => !x.url.startsWith(base) && !x.url.startsWith("data:") && !x.url.startsWith("blob:") && x.url !== "about:blank").map((x) => new URL(x.url).origin))] };
  ok("every request was a GET to this site with no body", report.requests.methods.join() === "GET" && report.requests.with_a_body === 0 && report.requests.other_origins.length === 0, report.requests);
  ws.onmessage = prev;
  await send("Target.closeTarget", { targetId });
} catch (e) {
  report.error = String(e && e.stack ? e.stack : e);
}
const vals = Object.values(report.checks);
report.passed = vals.filter((v) => v === "pass").length; report.total = vals.length;
fs.writeFileSync(path.join(ROOT, "results", "rescuer_page_test.json"), JSON.stringify(report, null, 1));
console.log(JSON.stringify(report, null, 1));
ws.close();
edge.kill();
spawn("taskkill", ["/PID", String(edge.pid), "/T", "/F"], { stdio: "ignore" });
server.close();
process.exitCode = report.error || report.passed !== report.total ? 1 : 0;
