"""The site in three browser engines (Playwright's Chromium, Firefox and WebKit builds), at laptop size and as two
emulated phones, plus a slow connection, an interrupted model download, keyboard-only use and basic screen-reader checks.

Usage:  python -I src/browser_matrix.py PET.jpg NOT_A_PET.jpg [--only chromium,firefox,webkit] [--skip slow,cut,keys,a11y]

It starts its own small server on 127.0.0.1 and its own browsers, and stops only those. Nothing is sent anywhere else.
Needs:  pip install playwright ; python -m playwright install chromium firefox webkit
        axe-core's axe.min.js (npm pack axe-core), path in AXE_JS or ../../tools/axe/package/axe.min.js
What this is NOT: real Safari, real phones, a real screen reader. WebKit stands in for Safari; phones are emulated
(screen size, touch, user agent) on this PC's processor.
"""
import argparse
import http.server
import json
import os
import re
import sys
import tempfile
import threading
import time

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")
OUT = os.path.join(ROOT, "results", "browser_matrix.json")
AXE = os.environ.get("AXE_JS") or os.path.join(os.path.dirname(os.path.dirname(ROOT)), "tools", "axe", "package", "axe.min.js")
TYPES = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json",
         ".wasm": "application/wasm", ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".onnx": "application/octet-stream",
         ".bin": "application/octet-stream"}
MODEL = "/model/dinov2_vits14_int8.onnx"


class Net:
    """What the test server should do to the connection, and what it saw."""
    def __init__(self):
        self.rate = 0            # bytes a second per connection (0 = full speed)
        self.delay = 0.0         # seconds before each answer
        self.cut_model = 0       # how many of the next model requests to break off part-way
        self.cut_at = 6_000_000
        self.log = []
        self.extra = {}

    def reset(self):
        self.rate, self.delay, self.cut_model = 0, 0.0, 0
        self.log = []


NET = Net()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def handle(self):
        try:
            super().handle()
        except (ConnectionError, OSError):               # a browser closing its side is not an error of ours
            pass

    def do_POST(self):
        NET.log.append({"method": "POST", "path": self.path, "body": True})
        self.send_response(405); self.send_header("Content-Length", "0"); self.end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        rng = self.headers.get("Range")
        entry = {"method": "GET", "path": path, "range": rng, "sent": 0, "body": bool(int(self.headers.get("Content-Length") or 0))}
        NET.log.append(entry)
        if path.startswith("/_t/"):
            file = NET.extra.get(path)
        else:
            file = os.path.normpath(os.path.join(SITE, "index.html" if path == "/" else path.lstrip("/")))
            if not file.startswith(SITE):
                file = None
        if not file or not os.path.isfile(file):
            self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers()
            return
        data = open(file, "rb").read()
        start, status = 0, 200
        m = re.fullmatch(r"bytes=(\d+)-", rng or "")
        if m and int(m.group(1)) < len(data):
            start, status = int(m.group(1)), 206
        body = data[start:]
        if NET.delay:
            time.sleep(NET.delay)
        self.send_response(status)
        self.send_header("Content-Type", TYPES.get(os.path.splitext(file)[1].lower(), "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.end_headers()
        cut = None
        if path == MODEL and NET.cut_model > 0:
            NET.cut_model -= 1
            cut = min(NET.cut_at, len(body) // 2)
            entry["cut_after"] = cut
        try:
            if not NET.rate and cut is None:
                self.wfile.write(body); entry["sent"] = len(body)
                return
            step = max(4096, (NET.rate or 4_000_000) // 20)
            at = 0
            while at < len(body):
                if cut is not None and at >= cut:
                    self.wfile.flush()
                    self.close_connection = True
                    self.connection.close()                 # the connection drops in the middle of the file
                    return
                chunk = body[at:at + step]
                self.wfile.write(chunk); at += len(chunk); entry["sent"] = at
                if NET.rate:
                    time.sleep(len(chunk) / NET.rate)
        except (ConnectionError, OSError):
            pass


class Rec:
    def __init__(self, name):
        self.name, self.checks, self.info = name, [], {}

    def ok(self, what, passed, detail=""):
        self.checks.append({"check": what, "pass": bool(passed), "detail": str(detail)[:400]})
        print(("  ok   " if passed else "  FAIL ") + what + ("" if passed else "  -> " + str(detail)[:300]), flush=True)

    def step(self, what, fn):
        try:
            return fn()
        except Exception as e:                                       # one broken step must not hide the others
            self.ok(what, False, "error: " + str(e).split("\n")[0])
            return None


CARDS = "document.querySelectorAll('#results .card').length"


def choose(page, photo, want_cards=True, timeout=240_000):
    page.set_input_files("#file", photo)
    if want_cards:
        page.wait_for_function(f"{CARDS} === 6 && !document.getElementById('results-section').hidden", timeout=timeout)


def watch(page, rec):
    errors, others = [], []
    page.on("pageerror", lambda e: errors.append("pageerror: " + str(e)))
    page.on("console", lambda m: errors.append("console: " + m.text) if m.type == "error" else None)
    page.on("request", lambda r: others.append(r.url) if not r.url.startswith(("http://127.0.0.1", "data:", "blob:", "about:")) else None)
    return errors, others


def whole_flow(page, base, pet, notpet, rec, phone):
    errors, others = watch(page, rec)
    NET.reset()
    page.goto(base + "/index.html", wait_until="load")
    rec.ok("page opens, matching engine script present", page.evaluate("typeof ort === 'object' && typeof ShelterTwin === 'object'"))
    t0 = time.time()
    rec.step("photo chosen through the real file field gives 6 animals", lambda: choose(page, pet))
    rec.info["first_photo_seconds"] = round(time.time() - t0, 1)
    page.evaluate("document.querySelectorAll('img').forEach(function (i) { i.loading = 'eager'; })")
    page.wait_for_timeout(1500)
    s = page.evaluate("""() => ({ cards: document.querySelectorAll('#results .card').length, status: document.getElementById('status').textContent,
        dl: !document.getElementById('dl').hidden, how: document.getElementById('how').textContent,
        overflowX: Math.max(document.documentElement.scrollWidth, innerWidth) - window.__W,
        pair: document.querySelectorAll('#results .card:first-child .pair img').length,
        yourPhoto: (document.querySelector('#results .pair img') || {}).naturalWidth || 0,
        broken: Array.from(document.querySelectorAll('#results img')).filter(function (i) { return !(i.complete && i.naturalWidth > 0); }).length,
        ids: ShelterTwin.state.matches.map(function (m) { return ShelterTwin.state.gallery.animals[m.i].id; }),
        species: ShelterTwin.state.lastSpecies })""")
    rec.info["animals_shown"] = s["ids"]; rec.info["species_guess"] = s["species"]
    rec.ok("6 animals, no error text, download bar gone", s["cards"] == 6 and s["status"] == "" and not s["dl"], s)
    rec.ok("no sideways scrolling", s["overflowX"] <= 0, s["overflowX"])
    rec.ok("your photo shown beside the closest match", s["pair"] == 2 and s["yourPhoto"] > 0, s)
    rec.ok("all animal photos load", s["broken"] == 0, s["broken"])
    emb = rec.step("embedding read back", lambda: page.evaluate("""async () => { const b = await (await fetch('/_t/pet.jpg')).blob();
        const r = await ShelterTwin.embedFile(ShelterTwin.state.session, new File([b], 'pet.jpg', { type: 'image/jpeg' }));
        return Array.from(r.embedding); }"""))
    rec.info["_embedding"] = emb

    # sponsor one item on a card that has per-item buttons
    K = page.evaluate("Array.from(document.querySelectorAll('#results .card')).findIndex(function (c) { return c.querySelector('button.small'); }) + 1")
    if not K:
        rec.ok("a shown animal has more than one care line", False, "use another pet photo")
        return
    A = page.evaluate(f"ShelterTwin.state.gallery.animals[ShelterTwin.state.matches[{K} - 1].i].id")
    def checkout():
        btn = page.locator(f"#results .card:nth-child({K}) button.small").first
        btn.scroll_into_view_if_needed()
        (btn.tap() if phone else btn.click())
        page.wait_for_selector("#checkout[open]", timeout=5000)
        d = page.evaluate("""() => { const r = document.getElementById('checkout').getBoundingClientRect();
            return { banner: document.querySelector('#checkout .sim-banner').textContent, inside: r.left >= 0 && r.right <= innerWidth + 1 && r.top >= 0,
              total: document.getElementById('co-total').textContent }; }""")
        rec.ok("checkout opens, says simulated, fits the screen", "Simulated checkout" in d["banner"] and d["inside"] and d["total"].startswith("RM"), d)
        pay = page.locator("#co-pay")
        (pay.tap() if phone else pay.click())
        page.wait_for_function("document.getElementById('co-result').textContent.length > 0", timeout=5000)
        msg = page.evaluate("document.getElementById('co-result').textContent")
        rec.ok("pretend payment is confirmed and says nothing was charged", "Simulated payment confirmed" in msg and "Nothing was charged" in msg, msg)
        chips = page.evaluate(f"document.querySelectorAll('#results .card:nth-child({K}) .chip.funded').length")
        rec.ok("the sponsored line shows Funded", chips == 1, chips)
    rec.step("checkout", checkout)

    def twin():
        b = page.locator("#co-card")
        (b.tap() if phone else b.click())
        page.wait_for_selector("#twin-holder canvas", timeout=5000)
        t = page.evaluate("""() => { const c = document.querySelector('#twin-holder canvas'), x = c.getContext('2d');
            const colours = new Set(), photo = new Set();
            for (let i = 0; i < 400; i++) { const p = x.getImageData((i * 53) % 1080, (i * 97) % 1080, 1, 1).data; colours.add(p[0] + ',' + p[1] + ',' + p[2]); }
            for (let i = 0; i < 100; i++) { const p = x.getImageData(90 + (i * 37) % 400, 210 + (i * 61) % 400, 1, 1).data; photo.add(p[0] + ',' + p[1] + ',' + p[2]); }
            const r = c.getBoundingClientRect();
            return { w: c.width, h: c.height, colours: colours.size, photo: photo.size, shown: !document.getElementById('twin-section').hidden,
              dialogOpen: document.getElementById('checkout').open, label: c.getAttribute('aria-label'), fits: r.right <= innerWidth + 1 }; }""")
        rec.ok("twin card drawn (1080 x 1080, visitor's photo in it, described for screen readers)",
               t["w"] == 1080 and t["h"] == 1080 and t["photo"] > 20 and t["colours"] > 8 and t["shown"] and not t["dialogOpen"] and t["label"] and t["fits"], t)
        try:
            with page.expect_download(timeout=15000) as dl:
                s = page.locator("#twin-save"); (s.tap() if phone else s.click())
            tmp = os.path.join(tempfile.mkdtemp(prefix="sheltertwin_dl_"), "card.png")
            dl.value.save_as(tmp)
            size = os.path.getsize(tmp); head = open(tmp, "rb").read(8)
            os.remove(tmp)
            rec.ok("Save the card gives a PNG file", dl.value.suggested_filename == "shelter-twin-card.png" and head[:4] == b"\x89PNG" and size > 20000,
                   f"{dl.value.suggested_filename} {size} bytes")
        except Exception as e:
            rec.ok("Save the card gives a PNG file", False, str(e).split("\n")[0])
        s = page.locator("#twin-share"); (s.tap() if phone else s.click())
        try:
            page.wait_for_function("document.getElementById('twin-note').textContent.length > 0", timeout=8000)
        except Exception:
            pass
        note = page.evaluate("document.getElementById('twin-note').textContent")
        rec.info["share_button_says"] = note
        rec.ok("Share button answers in words (real sharing cannot be tested here)", len(note) > 0, note)
    rec.step("twin card", twin)

    def ledger():
        page.evaluate("document.querySelector('#ledger details').open = true")
        rows = page.evaluate("document.querySelectorAll('#ledger-rows tr').length")
        b = page.locator("#ledger-rows button.small").first
        b.scroll_into_view_if_needed(); (b.tap() if phone else b.click())
        chips = page.evaluate("document.querySelectorAll('#results .chip.funded').length")
        over = page.evaluate("Math.max(document.documentElement.scrollWidth, innerWidth) - window.__W")
        r = page.locator("#ledger-reset"); (r.tap() if phone else r.click())
        after = page.evaluate("document.querySelectorAll('#ledger-rows tr').length")
        rec.ok("ledger lists the sponsorship; refund frees the line; reset empties it", rows >= 1 and chips == 0 and after == 0, [rows, chips, after])
        rec.ok("ledger table does not push the page sideways", over <= 0, over)
    rec.step("ledger", ledger)

    def rescuer():
        est = page.evaluate(f"ShelterTwin.estimatedCareList(ShelterTwin.state.gallery.animals[{A} - 1]).map(function (i) {{ return {{ item: i.item, label: i.label, cost: Math.round(i.cost) }}; }})")
        page.goto(base + f"/rescuer.html?animal={A}", wait_until="load")
        page.wait_for_selector("#r-items tr", timeout=10000)
        n = page.evaluate("document.querySelectorAll('#r-items tr').length")
        rec.ok("rescuer screen opens the animal with its estimated lines", n == len(est), [n, len(est)])
        first, second = est[0], est[1]
        inp = page.locator(f"#r-items tr[data-item='{first['item']}'] input")
        inp.fill(str(first["cost"] + 7))
        b = page.locator(f"#r-items tr[data-item='{first['item']}'] button.confirm"); (b.tap() if phone else b.click())
        b = page.locator(f"#r-items tr[data-item='{second['item']}'] button.reject"); (b.tap() if phone else b.click())
        st = page.evaluate("Array.from(document.querySelectorAll('#r-items td.state')).map(function (t) { return t.textContent; })")
        over = page.evaluate("Math.max(document.documentElement.scrollWidth, innerWidth) - window.__W")
        rec.ok("rescuer confirms one line at a corrected price and rejects another", st[0] == f"confirmed at RM {first['cost'] + 7}" and st[1].startswith("rejected"), st)
        rec.ok("rescuer screen: no sideways scrolling", over <= 0, over)
        page.goto(base + "/index.html", wait_until="load")
        choose(page, pet)
        c = page.evaluate(f"""() => {{ const T = ShelterTwin, a = T.state.gallery.animals[{A} - 1], list = T.careList(a);
            const k = T.state.matches.findIndex(function (m) {{ return T.state.gallery.animals[m.i].id === {A}; }});
            const card = document.querySelectorAll('#results .card')[k];
            return {{ items: list.map(function (i) {{ return [i.item, Math.round(i.cost), i.status]; }}), text: card ? card.querySelector('.care').innerText : null }}; }}""")
        want = [first["item"], first["cost"] + 7, "confirmed"]
        rec.ok("visitor page then shows the corrected, confirmed line and hides the rejected one",
               c["items"][0] == want and all(i[0] != second["item"] for i in c["items"]) and c["text"] and "confirmed by the rescuer (simulated)" in c["text"]
               and f"RM {first['cost'] + 7}" in c["text"], c)
    rec.step("rescuer screen", rescuer)

    def petcheck():
        choose(page, notpet, want_cards=False)
        page.wait_for_function("!document.getElementById('petcheck').hidden", timeout=60000)
        hidden = page.evaluate("document.getElementById('results-section').hidden")
        rec.ok("a photo that is not a pet is turned away before any match is shown", hidden, hidden)
        b = page.locator("#use-anyway"); (b.tap() if phone else b.click())
        page.wait_for_function(f"{CARDS} === 6 && !document.getElementById('results-section').hidden", timeout=20000)
        rec.ok("Use it anyway then shows 6 animals", True)
        txt = os.path.join(tempfile.mkdtemp(prefix="sheltertwin_txt_"), "notes.txt")
        open(txt, "w").write("not a picture")
        page.set_input_files("#file", txt)
        page.wait_for_function("document.getElementById('status').textContent.length > 0", timeout=5000)
        m = page.evaluate("document.getElementById('status').textContent")
        os.remove(txt)
        rec.ok("a file that is not a picture is refused in words", "not a picture" in m, m)
    rec.step("pet check", petcheck)

    def repeat():
        page.wait_for_timeout(500)
        ctl = page.evaluate("!!(navigator.serviceWorker && navigator.serviceWorker.controller)")
        before = len(NET.log)
        page.goto(base + "/index.html", wait_until="load")
        choose(page, pet)
        big = sum(e["sent"] for e in NET.log[before:] if e["path"] == MODEL or e["path"].endswith(".wasm"))
        rec.info["repeat_visit_big_file_bytes"] = big; rec.info["service_worker_in_control"] = ctl
        rec.ok("repeat visit takes the model from the device (no second 37 MB download)", big == 0, f"{big} bytes fetched again; worker in control: {ctl}")
    rec.step("repeat visit", repeat)

    site_reqs = [e for e in NET.log if not e["path"].startswith("/_t/")]
    rec.info["requests"] = len(site_reqs)
    rec.ok("every request is a GET to this site with nothing attached", all(e["method"] == "GET" and not e["body"] for e in site_reqs) and not others, others[:3])
    rec.ok("no script errors", not errors, errors[:3])


def slow_run(page, base, pet, rec):
    errors, _ = watch(page, rec)
    NET.reset(); NET.rate, NET.delay = 250_000, 0.2
    page.goto(base + "/index.html?nosw=1", wait_until="load")
    page.evaluate("""() => { window.__dl = []; const t = document.getElementById('dl-text');
        new MutationObserver(function () { window.__dl.push([Date.now(), t.textContent, !document.getElementById('dl').hidden, document.getElementById('status').textContent]); })
          .observe(t, { childList: true, characterData: true, subtree: true }); }""")
    t0 = time.time()
    rec.step("slow connection (250 KB a second per connection): 6 animals in the end", lambda: choose(page, pet, timeout=600_000))
    secs = round(time.time() - t0)
    seen = page.evaluate("window.__dl")
    texts = sorted({re.search(r"(\d+) of", s[1]).group(1) for s in seen if re.search(r"(\d+) of", s[1])}, key=int)
    rec.info["slow_seconds"] = secs; rec.info["progress_values_seen_mb"] = texts
    rec.ok("slow connection: progress bar visible and counting up, with a status line", len(texts) >= 5 and any(s[2] for s in seen) and any("Getting the matching model ready" in s[3] for s in seen),
           f"{len(texts)} values; {secs} s")
    end = page.evaluate(f"({{ cards: {CARDS}, dl: !document.getElementById('dl').hidden, status: document.getElementById('status').textContent }})")
    rec.ok("slow connection: ends with 6 animals and the bar gone", end["cards"] == 6 and not end["dl"] and end["status"] == "", end)
    rec.ok("slow connection: no script errors", not errors, errors[:3])
    NET.reset()


def cut_run(page, base, pet, rec):
    errors, _ = watch(page, rec)
    # 1. the connection drops once in the middle of the model file
    NET.reset(); NET.rate, NET.cut_model = 3_000_000, 1
    page.goto(base + "/index.html?nosw=1", wait_until="load")
    rec.step("model download broken off once: the page carries on by itself and shows 6 animals", lambda: choose(page, pet, timeout=240_000))
    model = [e for e in NET.log if e["path"] == MODEL]
    resumed = [e for e in model if e.get("range")]
    rec.info["cut_once_model_requests"] = [{"range": e.get("range"), "sent": e["sent"], "cut_after": e.get("cut_after")} for e in model]
    end = page.evaluate(f"({{ cards: {CARDS}, status: document.getElementById('status').textContent, dl: !document.getElementById('dl').hidden }})")
    rec.ok("broken off once: 6 animals, no error left on screen", end["cards"] == 6 and end["status"] == "" and not end["dl"], end)
    rec.ok("broken off once: the rest was asked for from where it stopped (not from the start)",
           len(resumed) >= 1 and all(int(re.search(r"\d+", e["range"]).group()) > 0 for e in resumed), rec.info["cut_once_model_requests"])
    # 2. it keeps dropping: the page must say so in words, and work when the visitor tries again
    NET.reset(); NET.rate, NET.cut_model = 3_000_000, 50
    page.goto(base + "/index.html?nosw=1", wait_until="load")
    choose(page, pet, want_cards=False)
    try:
        page.wait_for_function("document.getElementById('status').className === 'error'", timeout=120_000)
    except Exception:
        pass
    s = page.evaluate(f"({{ cards: {CARDS}, status: document.getElementById('status').textContent, cls: document.getElementById('status').className, dl: !document.getElementById('dl').hidden }})")
    rec.info["keeps_dropping_message"] = s["status"]
    rec.ok("keeps dropping: a plain message, no half-finished bar, no animals", s["cls"] == "error" and "Could not download" in s["status"] and not s["dl"] and s["cards"] == 0, s)
    NET.cut_model = 0
    rec.step("after the connection is back, choosing the photo again works without reloading", lambda: choose(page, pet, timeout=240_000))
    end = page.evaluate(f"({{ cards: {CARDS}, status: document.getElementById('status').textContent }})")
    rec.ok("after the connection is back: 6 animals", end["cards"] == 6 and end["status"] == "", end)
    bad = [e for e in errors if "Failed to load resource" not in e and "net::" not in e and "NetworkError" not in e and "network connection was lost" not in e]
    rec.ok("interrupted download: no script errors (other than the browser's own network notices)", not bad, bad[:3])
    NET.reset()


FOCUS = """() => { const e = document.activeElement; if (!e || e === document.body) return null;
  const r = e.getBoundingClientRect(), cs = getComputedStyle(e);
  const all = Array.from(document.querySelectorAll('*'));
  return { tag: e.tagName.toLowerCase(), id: e.id || '', text: (e.getAttribute('aria-label') || e.textContent || e.value || '').trim().slice(0, 50),
    at: all.indexOf(e), inDialog: !!e.closest('dialog'), outline: cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0,
    dropOutline: (function () { const d = document.getElementById('drop'); const c = d ? getComputedStyle(d) : null; return !!c && c.outlineStyle !== 'none' && parseFloat(c.outlineWidth) > 0; })(),
    onScreen: r.bottom > 0 && r.top < innerHeight }; }"""


def keyboard_run(page, base, pet, rec, engine):
    errors, _ = watch(page, rec)
    NET.reset()
    page.goto(base + "/index.html", wait_until="load")
    tab = "Tab"
    page.keyboard.press(tab)
    f = page.evaluate(FOCUS)
    if engine == "webkit" and not (f and f["id"] == "file"):
        rec.info["webkit_tab_note"] = "plain Tab did not reach the controls; Alt+Tab used (Safari's own default behaves this way)"
        tab = "Alt+Tab"; page.keyboard.press(tab); f = page.evaluate(FOCUS)
    rec.info["tab_key_used"] = tab
    rec.ok("keyboard: the first Tab stop is the photo field", bool(f) and f["id"] == "file", f)
    rec.ok("keyboard: the photo box shows a focus ring when the field is focused", bool(f) and f["dropOutline"], f)
    def pick():
        with page.expect_file_chooser(timeout=8000) as fc:
            page.keyboard.press("Space")
        fc.value.set_files(pet)
        page.wait_for_function(f"{CARDS} === 6", timeout=240_000)
        rec.ok("keyboard: Space on the photo field opens the file chooser; 6 animals follow", True)
    rec.step("keyboard: Space on the photo field opens the file chooser; 6 animals follow", pick)
    stops, hit = [], None
    for _ in range(60):
        page.keyboard.press(tab)
        page.wait_for_timeout(150)                       # WebKit scrolls the focused control into view a moment later
        f = page.evaluate(FOCUS)
        if not f:
            continue
        stops.append(f)
        if f["tag"] == "button" and f["text"].startswith("Sponsor ") and " for " in f["text"]:
            hit = f; break
    rec.info["tab_stops_to_first_sponsor_button"] = [s["tag"] + ("#" + s["id"] if s["id"] else "") + " " + s["text"][:30] for s in stops]
    order = [s["at"] for s in stops]
    rec.ok("keyboard: Tab reaches a Sponsor button", bool(hit), stops[-3:])
    rec.ok("keyboard: focus moves in reading order", order == sorted(order), order)
    rec.ok("keyboard: every stop shows a focus ring and is scrolled into view", all(s["outline"] and s["onScreen"] for s in stops if s["id"] != "file"),
           [s for s in stops if not (s["outline"] and s["onScreen"]) and s["id"] != "file"][:3])
    def esc():
        page.keyboard.press("Enter")
        page.wait_for_selector("#checkout[open]", timeout=5000)
        f1 = page.evaluate(FOCUS)
        rec.ok("keyboard: Enter opens the checkout and focus moves inside it", bool(f1) and f1["inDialog"], f1)
        page.keyboard.press("Escape")
        page.wait_for_function("!document.getElementById('checkout').open", timeout=5000)
        f2 = page.evaluate(FOCUS)
        rec.ok("keyboard: Escape closes it and focus returns to the same Sponsor button", bool(f2) and f2["text"] == hit["text"], f2)
        page.keyboard.press("Enter")
        page.wait_for_selector("#checkout[open]", timeout=5000)
        for _ in range(6):
            f3 = page.evaluate(FOCUS)
            if f3 and f3["id"] == "co-pay":
                break
            page.keyboard.press(tab)
        page.keyboard.press("Enter")
        page.wait_for_function("document.getElementById('co-result').textContent.length > 0", timeout=5000)
        f4 = page.evaluate(FOCUS)
        rec.ok("keyboard: after paying, focus is still inside the checkout (on the next button)", bool(f4) and f4["inDialog"], f4)
        for _ in range(6):
            f5 = page.evaluate(FOCUS)
            if f5 and f5["id"] == "co-card":
                break
            page.keyboard.press(tab)
        page.keyboard.press("Enter")
        page.wait_for_selector("#twin-holder canvas", timeout=5000)
        f6 = page.evaluate(FOCUS)
        inside = page.evaluate("!!(document.activeElement && document.activeElement.closest('#twin-section'))")
        rec.ok("keyboard: the twin card opens and focus lands in its section", inside, f6)
    rec.step("keyboard: checkout by keys", esc)
    def resc():
        page.goto(base + "/rescuer.html", wait_until="load")
        page.wait_for_function("document.getElementById('r-range').textContent.length > 0", timeout=10000)
        page.keyboard.press(tab)
        f = page.evaluate(FOCUS)
        rec.ok("keyboard: rescuer screen, first stop is the animal number", bool(f) and f["id"] == "r-id", f)
        page.keyboard.type("5"); page.keyboard.press("Enter")
        page.wait_for_selector("#r-items tr", timeout=5000)
        seen = []
        for _ in range(12):
            page.keyboard.press(tab)
            f = page.evaluate(FOCUS)
            if f:
                seen.append(f)
            if f and f["tag"] == "button" and f["text"] == "Confirm":
                break
        page.keyboard.press("Enter")
        page.wait_for_timeout(300)
        msg = page.evaluate("document.getElementById('r-msg').textContent")
        f = page.evaluate(FOCUS)
        rec.ok("keyboard: rescuer can confirm a line by keys", msg.startswith("Saved:"), msg)
        rec.ok("keyboard: focus stays on that line after confirming (the table is redrawn)", bool(f) and f["tag"] in ("button", "input"), f)
    rec.step("keyboard: rescuer screen", resc)
    rec.ok("keyboard run: no script errors", not errors, errors[:3])


AXE_RUN = """async () => { const r = await axe.run(document, { runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'best-practice'] } });
  return { violations: r.violations.map(function (v) { return { id: v.id, impact: v.impact, help: v.help, nodes: v.nodes.length,
      first: v.nodes[0].target.join(' '), why: (v.nodes[0].failureSummary || '').slice(0, 300) }; }),
    passes: r.passes.length, incomplete: r.incomplete.map(function (v) { return { id: v.id, nodes: v.nodes.length }; }) }; }"""

BASICS = """() => { const q = function (s) { return Array.from(document.querySelectorAll(s)); };
  const vis = function (e) { return !!(e.offsetWidth || e.offsetHeight || e.getClientRects().length); };
  const name = function (e) { return (e.getAttribute('aria-label') || e.textContent || '').trim(); };
  const hs = q('h1,h2,h3,h4').filter(function (h) { return vis(h) || h.classList.contains('visually-hidden'); }).map(function (h) { return +h.tagName[1]; });
  let jumps = 0; for (let i = 1; i < hs.length; i++) { if (hs[i] - hs[i - 1] > 1) jumps++; }
  return { lang: document.documentElement.lang, title: document.title.length > 0,
    imgs_without_alt: q('img').filter(function (i) { return !i.hasAttribute('alt'); }).length,
    shown_imgs_with_empty_alt: q('img').filter(function (i) { return vis(i) && i.getAttribute('alt') === ''; }).length,
    buttons_without_name: q('button').filter(function (b) { return vis(b) && !name(b); }).length,
    fields_without_label: q('input,select,textarea').filter(function (f) { return !(f.labels && f.labels.length) && !f.getAttribute('aria-label') && !f.getAttribute('aria-labelledby'); }).length,
    h1: q('h1').length, heading_jumps: jumps,
    live_regions: q('[role=status],[role=alert],[aria-live]').length,
    dialog_named: q('dialog').every(function (d) { const id = d.getAttribute('aria-labelledby'); return id && document.getElementById(id); }),
    canvas_named: q('canvas').filter(vis).every(function (c) { return c.getAttribute('role') === 'img' && c.getAttribute('aria-label'); }),
    small_targets: q('button, a, summary').filter(function (e) { if (!vis(e)) return false; const r = e.getBoundingClientRect(); return r.height < 24 || r.width < 24; })
      .map(function (e) { const r = e.getBoundingClientRect(); return name(e).slice(0, 25) + ' ' + Math.round(r.width) + 'x' + Math.round(r.height); }) }; }"""


def a11y_run(page, base, pet, rec, engine):
    NET.reset()
    axe = open(AXE, encoding="utf-8").read()
    states = {}
    def scan(label):
        page.evaluate(axe)
        r = page.evaluate(AXE_RUN)
        b = page.evaluate(BASICS)
        states[label] = {"axe_rules_passed": r["passes"], "axe_violations": r["violations"], "axe_needs_a_person": r["incomplete"], "basics": b}
        rec.ok(f"axe-core, {label}: no WCAG 2.1 A/AA or best-practice violations", not r["violations"],
               "; ".join(f"{v['id']} x{v['nodes']} ({v['first']})" for v in r["violations"]))
        okb = (b["lang"] == "en" and b["title"] and b["imgs_without_alt"] == 0 and b["shown_imgs_with_empty_alt"] == 0 and b["buttons_without_name"] == 0
               and b["fields_without_label"] == 0 and b["h1"] == 1 and b["heading_jumps"] == 0 and b["dialog_named"] and b["canvas_named"])
        rec.ok(f"labels and structure, {label}: language set, one main heading, no heading jumps, every picture, button and field named", okb, b)
        rec.ok(f"touch and click targets at least 24 px, {label}", not b["small_targets"], b["small_targets"][:6])
    page.goto(base + "/index.html", wait_until="load")
    rec.step("a11y start", lambda: scan("start page"))
    choose(page, pet)
    page.evaluate("document.querySelectorAll('img').forEach(function (i) { i.loading = 'eager'; }); document.querySelector('details.sure').open = true")
    page.wait_for_timeout(800)
    rec.step("a11y results", lambda: scan("results"))
    live = page.evaluate("""() => ({ status: document.getElementById('status').getAttribute('role'), petcheck: document.getElementById('petcheck').getAttribute('role'),
        co: document.getElementById('co-result').getAttribute('role') })""")
    rec.ok("status line, pet-check warning and payment result are announced (live regions)", live == {"status": "status", "petcheck": "alert", "co": "status"}, live)
    page.locator("#results .card button.small").first.click()
    page.wait_for_selector("#checkout[open]")
    rec.step("a11y checkout", lambda: scan("checkout open"))
    page.locator("#co-pay").click()
    page.locator("#co-card").click()
    page.wait_for_selector("#twin-holder canvas")
    page.evaluate("document.querySelector('#ledger details').open = true")
    rec.step("a11y twin", lambda: scan("after sponsoring: twin card and ledger"))
    if engine == "chromium":
        try:
            rec.info["what_a_screen_reader_is_told_first_card"] = page.locator("#results .card").first.aria_snapshot()
        except Exception as e:
            rec.info["aria_snapshot_error"] = str(e).split("\n")[0]
    page.goto(base + "/rescuer.html?animal=5", wait_until="load")
    page.wait_for_selector("#r-items tr")
    rec.step("a11y rescuer", lambda: scan("rescuer screen"))
    rec.info["a11y_states"] = states


def cosine(a, b):
    import math
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pet"); ap.add_argument("notpet")
    ap.add_argument("--only", default="chromium,firefox,webkit")
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--merge", nargs="*", help="join the result files of separate runs into --out (the two photo arguments are ignored)")
    a = ap.parse_args()
    if a.merge:
        parts = [json.load(open(f, encoding="utf-8")) for f in a.merge]
        out = parts[0]
        for q in parts[1:]:
            out["playwright_builds"].update(q["playwright_builds"]); out["table"] += q["table"]; out["runs"] += q["runs"]
            out["animals_shown_by_engine"].update(q["animals_shown_by_engine"])
        order = ["whole flow", "model download interrupted", "slow connection", "keyboard only", "screen-reader basics"]
        out["table"].sort(key=lambda t: (order.index(t["what"]), "phone" if "emulated" in t["screen"] else "", t["engine"]))
        out["checks_passed"] = sum(t["passed"] for t in out["table"]); out["checks_total"] = sum(t["checks"] for t in out["table"])
        ref = next((r["info"].get("embedding") for r in out["runs"] if r["engine"] == "chromium" and "laptop" in r["screen"] and r["info"].get("embedding")), None)
        for r in out["runs"]:
            e = r["info"].pop("embedding", None)
            if e and ref:
                r["info"]["cosine_with_chromium_laptop"] = round(cosine(e, ref), 4)
        json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
        print("\n".join(f"{t['passed']:>3}/{t['checks']:<3} {t['engine']:<9} {t['screen']:<22} {t['what']}" + ("   FAILED: " + "; ".join(t["failed"]) if t["failed"] else "") for t in out["table"]))
        print(out["checks_passed"], "of", out["checks_total"]); print(json.dumps(out["animals_shown_by_engine"]))
        print({f"{r['engine']} {r['screen']}": r["info"].get("cosine_with_chromium_laptop") for r in out["runs"] if r["what"] == "whole flow"})
        return 0
    engines, skip = a.only.split(","), set(filter(None, a.skip.split(",")))
    pet, notpet = os.path.abspath(a.pet), os.path.abspath(a.notpet)
    if "oxford" in pet.lower() or "oxford" in notpet.lower():
        sys.exit("Oxford photos are not used as visitor photos.")
    NET.extra["/_t/pet.jpg"] = pet
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    runs, versions = [], {}
    with sync_playwright() as p:
        plans = []
        for e in engines:
            plans.append((e, "laptop 1366 x 768", {"viewport": {"width": 1366, "height": 768}}, False))
        if "webkit" in engines:
            plans.append(("webkit", "iPhone 15 (emulated)", dict(p.devices["iPhone 15"]), True))
        if "chromium" in engines:
            plans.append(("chromium", "Pixel 7 (emulated)", dict(p.devices["Pixel 7"]), True))
        browsers = {e: getattr(p, e).launch() for e in engines}
        for e, b in browsers.items():
            versions[e] = b.version
        def run(engine, label, opts, what, fn):
            rec = Rec(f"{engine} | {label} | {what}")
            print(f"\n== {rec.name}", flush=True)
            ctx = browsers[engine].new_context(accept_downloads=True, **opts)
            ctx.add_init_script(f"window.__W = {opts['viewport']['width']};")       # the device's own width, for the sideways-scroll checks
            page = ctx.new_page()
            page.set_default_timeout(30000)
            try:
                fn(page, rec)
            except Exception as ex:
                rec.ok("run finished", False, "error: " + str(ex).split("\n")[0])
            finally:
                ctx.close()
            runs.append({"engine": engine, "screen": label, "what": what, "checks": rec.checks, "info": rec.info})
            return rec
        for engine, label, opts, phone in ([] if "flow" in skip else plans):
            run(engine, label, opts, "whole flow", lambda page, rec: whole_flow(page, base, pet, notpet, rec, phone))
        lap = {"viewport": {"width": 1366, "height": 768}}
        for engine in engines:
            if "cut" not in skip:
                run(engine, "laptop 1366 x 768", lap, "model download interrupted", lambda page, rec: cut_run(page, base, pet, rec))
            if "keys" not in skip:
                run(engine, "laptop 1366 x 768", lap, "keyboard only", lambda page, rec: keyboard_run(page, base, pet, rec, engine))
            if "a11y" not in skip:
                run(engine, "laptop 1366 x 768", lap, "screen-reader basics", lambda page, rec: a11y_run(page, base, pet, rec, engine))
        if "a11y" not in skip:
            if "webkit" in engines:
                run("webkit", "iPhone 15 (emulated)", dict(p.devices["iPhone 15"]), "screen-reader basics", lambda page, rec: a11y_run(page, base, pet, rec, "webkit"))
            if "chromium" in engines:
                run("chromium", "Pixel 7 (emulated)", dict(p.devices["Pixel 7"]), "screen-reader basics", lambda page, rec: a11y_run(page, base, pet, rec, "chromium-phone"))
        if "slow" not in skip:
            for engine in engines:
                run(engine, "laptop 1366 x 768", lap, "slow connection", lambda page, rec: slow_run(page, base, pet, rec))
        for b in browsers.values():
            b.close()
    srv.shutdown()

    # the same photo, embedded by each engine
    same = {}
    for r in runs:
        e = r["info"].pop("_embedding", None)
        if e:
            r["info"]["embedding"] = [round(x, 6) for x in e]      # compared across engines by --merge, then dropped
        if r["what"] == "whole flow":
            same[f"{r['engine']} | {r['screen']}"] = r["info"].get("animals_shown")
    table = [{"engine": r["engine"], "screen": r["screen"], "what": r["what"], "passed": sum(c["pass"] for c in r["checks"]), "checks": len(r["checks"]),
              "failed": [c["check"] for c in r["checks"] if not c["pass"]]} for r in runs]
    out = {"when": time.strftime("%Y-%m-%d"), "playwright_builds": versions, "axe_core": "4.14.1", "photo": os.path.basename(pet),
           "not_a_pet_photo": os.path.basename(notpet), "table": table, "animals_shown_by_engine": same, "runs": runs,
           "not_tested": ["real Safari on a Mac or iPhone (WebKit build on Windows stands in)", "real phones and tablets (emulated screen, touch and user agent only)",
                          "a real screen reader (NVDA, VoiceOver, TalkBack)", "the phone's own Share sheet", "old browser versions"]}
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print("\n" + "\n".join(f"{t['passed']:>3}/{t['checks']:<3} {t['engine']:<9} {t['screen']:<22} {t['what']}" + ("   FAILED: " + "; ".join(t["failed"]) if t["failed"] else "") for t in table))
    print("animals shown:", json.dumps(same))
    return 0


if __name__ == "__main__":
    sys.exit(main())
